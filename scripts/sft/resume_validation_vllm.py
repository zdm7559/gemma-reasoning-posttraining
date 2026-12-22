"""One ordered mixed journal per adapter, shared by all selected devices."""
from contextlib import contextmanager
import multiprocessing
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep, time

import sys

if __package__:
    from . import evaluate_base as base
    from .vllm_support import PROCESS_TITLE, WORKER_EXTENSION, enqueue_rows, verify_adapter
else:
    import evaluate_base as base
    from vllm_support import PROCESS_TITLE, WORKER_EXTENSION, enqueue_rows, verify_adapter

TRAIN = base.ROOT
LORA_10000_OUT = TRAIN / "evaluations/checkpoint-10000"


def load_inputs():
    """Load the frozen 1,424 validation inputs and verify all pinned hashes."""
    frozen = base.READ(base.CONFIG)
    identity = base.READ(base.OUT / "generation_config.json")["merged_mixed"]["identity"]
    base.CHECK(base.DIGEST(base.INPUTS) == frozen["validation_inputs_sha256"] == identity["inputs_sha256"]
               and base.DIGEST(base.CONFIG) == identity["config_sha256"]
               and base.DIGEST(base.previous.NOTEBOOK) == frozen["scoring"]["notebook_sha256"]
               and base.DIGEST(base.previous.VAL) == frozen["validation_sha256"]
               and frozen["revision"] == base.REVISION and not frozen["do_sample"], "Frozen inputs changed")
    rows = base.previous.read_jsonl(base.INPUTS)
    base.CHECK(len(rows) == len({r["order"] for r in rows}) == len({r["sample_id"] for r in rows}) == base.EXPECTED
               and all(base.previous.input_hash(r["input_ids"]) == r["input_sha256"] for r in rows), "Input mismatch")
    return sorted(rows, key=lambda r: r["order"])


def validate(row, expected):
    """Check one prediction row against the frozen input and decoding limits."""
    frozen = expected.get(row["order"])
    base.CHECK(frozen and all(row[k] == frozen[k] for k in ("sample_id", "input_sha256"))
               and 0 < len(row["generated_ids"]) == row["generated_tokens"] <= frozen["max_new_tokens"]
               and isinstance(row["notebook_correct"], bool), "Incomplete or mismatched prediction")


def read_predictions(path, expected):
    """Yield validated prediction rows from a JSONL journal."""
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            validate(row, expected)
            yield row


class Journal:
    """Durable append-only prediction journal shared by all workers.

    Each successful row is appended under an exclusive lock and immediately
    fsync'd; readers replay the file from a saved offset and reject truncated
    or duplicate records.  The separate question-lock file prevents two GPUs
    from generating the same order concurrently.
    """

    def __init__(self, file, rows):
        self.file = file
        self.expected = {r["order"]: r for r in rows}
        self.saved = {}
        self.offset = 0

    @contextmanager
    def locked(self):
        fcntl.flock(self.file, fcntl.LOCK_EX)
        try:
            self.file.seek(self.offset)
            while line := self.file.readline():
                if not line.endswith(b"\n"):
                    self.file.truncate(self.offset)
                    break
                row = json.loads(line)
                validate(row, self.expected)
                base.CHECK(row["order"] not in self.saved, "Duplicate prediction")
                self.saved[row["order"]] = row
                self.offset += len(line)
            yield
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def refresh(self):
        with self.locked():
            return self.saved

    def append(self, row):
        with self.locked():
            validate(row, self.expected)
            base.CHECK(row["order"] not in self.saved, "Duplicate commit")
            line = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
            self.file.write(line)
            self.file.flush()
            os.fsync(self.file.fileno())
            self.offset += len(line)
            self.saved[row["order"]] = row


def generate(rows, refresh, stream, lock, adapter_path, max_seqs, publish):
    """Generate missing mixed queries with vLLM and append them to the shared journal."""
    import vllm
    base.CHECK(vllm.__version__.split("+")[0] == "0.32.0", "Expected vLLM 0.32.0")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(base.SNAPSHOT, local_files_only=True)
    parser = base.Gemma4Parser.from_snapshot(tokenizer, base.SNAPSHOT)
    extract, verify = base.previous.load_notebook_metric()
    frozen = base.READ(base.CONFIG)["generation_config"]
    suppressed = set(frozen["suppress_tokens"])
    bad_words = tokenizer.convert_ids_to_tokens(sorted(suppressed))
    lora_args = {"enable_lora": True, "max_lora_rank": 32} if adapter_path else {}
    llm = LLM(model=str(base.SNAPSHOT), dtype="bfloat16", generation_config="vllm", kv_cache_dtype="auto",
              max_model_len=base.previous.LIMIT, max_num_seqs=max_seqs,
              gpu_memory_utilization=0.90, quantization="bitsandbytes", enforce_eager=True,
              disable_log_stats=False, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
              worker_extension_cls=WORKER_EXTENSION, **lora_args)
    llm.collective_rpc("set_validation_process_title", args=(PROCESS_TITLE,))
    suppression_check = SamplingParams(bad_words=bad_words)
    suppression_check.update_from_tokenizer(llm.get_tokenizer())
    base.CHECK({tuple(ids) for ids in suppression_check.bad_words_token_ids} == {(i,) for i in suppressed},
               "vLLM suppression differs from the frozen settings")
    adapter = LoRARequest(adapter_path.name, 1, str(adapter_path)) if adapter_path else None
    known = dict(refresh())
    pending = {}
    admitted = {}
    generated = 0
    publish("running", completed=len(known), generated=generated)
    while len(known) < len(rows) or pending:
        available = max_seqs + 8 - len(pending)
        if available > 0 and len(known) + len(pending) < len(rows):
            if lock is not None:
                known.update(refresh())
            batch = []
            for row in rows:
                order = row["order"]
                if order in known or order in admitted:
                    continue
                if lock is not None:
                    try:
                        fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, order)
                    except BlockingIOError:
                        continue
                batch.append(row)
                if len(batch) == available:
                    break
            if batch and lock is not None:
                # Another worker could have finished between refreshing and taking the lock.
                known.update(refresh())
                for row in batch:
                    if row["order"] in known:
                        fcntl.lockf(lock, fcntl.LOCK_UN, 1, row["order"])
                batch = [row for row in batch if row["order"] not in known]
            if batch:
                prompts = [{"prompt_token_ids": row["input_ids"]} for row in batch]
                params = [SamplingParams(temperature=0, stop_token_ids=frozen["eos_token_id"],
                                         max_tokens=row["max_new_tokens"], detokenize=False,
                                         bad_words=bad_words) for row in batch]
                began = perf_counter()
                pending.update(enqueue_rows(llm, batch, prompts, params, adapter))
                admitted.update((row["order"], began) for row in batch)
                print(f"Queued {len(batch)} missing questions from order {batch[0]['order']} to {batch[-1]['order']} "
                      f"({len(pending)} in engine)", flush=True)
        if not pending:
            if len(known) < len(rows):
                sleep(2)
            continue
        outputs = llm.llm_engine.step()
        now = perf_counter()
        for output in outputs:
            if not output.finished:
                continue
            row = pending.pop(output.request_id)
            order = row["order"]
            completion = output.outputs[0]
            ids = list(completion.token_ids)
            base.CHECK(list(output.prompt_token_ids) == row["input_ids"] and suppressed.isdisjoint(ids),
                       f"Unexpected input or generated tokens at order {order}")
            prediction = base.score_row(row, ids, tokenizer, parser, extract, verify, now - admitted.pop(order))
            prediction.update(evaluation_backend="vllm", vllm_finish_reason=completion.finish_reason,
                              vllm_stop_reason=completion.stop_reason, vllm_preemptions=output.metrics.num_preemptions)
            stream.append(prediction)
            known[order] = prediction
            if lock is not None:
                fcntl.lockf(lock, fcntl.LOCK_UN, 1, order)
            generated += 1
            publish("running", completed=len(known), generated=generated)
            print(f"order={order} completed={len(known)}/{len(rows)} tokens={len(ids)} "
                  f"correct={prediction['notebook_correct']}", flush=True)


def smi(device, query):
    """Query one nvidia-smi field for a device selector."""
    return subprocess.check_output(["nvidia-smi", "-i", device, "--query-" + query,
                                    "--format=csv,noheader,nounits"], text=True).strip()


def worker(device, parent, adapter, max_seqs):
    """Worker entry point: own one GPU, a shared journal and a per-question lock file."""
    os.environ.update(CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    rows = load_inputs()
    verified = False

    def publish(phase, **info):
        nonlocal verified
        if not verified:
            base.CHECK(smi(device, "compute-apps=process_name") == PROCESS_TITLE, "Wrong worker title")
            verified = True

    with (parent / ".partial.jsonl").open("a+b") as file, (parent / ".questions.lock").open("a+b") as lock:
        journal = Journal(file, rows)
        if len(journal.refresh()) < len(rows):
            generate(rows, journal.refresh, journal, lock, adapter, max_seqs, publish)


def evaluate(parent, adapter, identity, devices, max_seqs=48, check=False):
    """Create or verify a completed per-adapter evaluation and its summary."""
    rows = load_inputs()
    expected = {r["order"]: r for r in rows}
    cfg = parent / "generation_config.json"
    target = parent / "predictions.jsonl"
    status = parent / "status.json"
    if cfg.exists() or (parent / "audit.json").exists():
        meta = base.READ(cfg)["merged_mixed"] if cfg.exists() else base.READ(parent / "audit.json")
        stored = meta["identity"].copy()
        if (adapter and adapter.parent.name == "checkpoints"
                and stored.get("adapter_files_sha256") == identity.get("adapter_files_sha256")
                and Path(stored["adapter_path"]).name == adapter.name):
            stored["adapter_path"] = str(adapter)
        base.CHECK(stored == identity, "Different adapter or decoding configuration")
        if meta.get("predictions_sha256") or meta.get("prediction_sha"):
            base.CHECK(base.DIGEST(target) == (meta.get("predictions_sha256") or meta.get("prediction_sha")),
                       "Prediction checksum mismatch")
            hits = 0
            for r, pred in zip(rows, read_predictions(target, expected), strict=True):
                base.CHECK(r["order"] == pred["order"], "Missing or duplicate question")
                hits += int(pred["notebook_correct"])
            base.CHECK(hits == base.READ(parent / "evaluation_results.json")["official_accuracy"]["count"]
                       and base.READ(parent / "evaluation_results.json")["state"] == "completed"
                       and (not status.exists() or base.READ(status)["state"] == "completed"), "Summary mismatch")
            print(parent.name, hits, "/", len(rows), parent)
            return
    base.CHECK(not check, "No verified completed result")
    base.CHECK(devices and len(set(devices)) == len(devices) and max_seqs > 0, "Invalid GPU list or concurrency")
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / ".session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = parent / ".partial.jsonl"
        if not cfg.exists():
            base.CHECK(not journal.exists() and not target.exists() and not status.exists(), "Unidentified prior run")
            base.WRITE(cfg, base.READ(base.CONFIG) | {"merged_mixed": {"identity": identity}})
        meta = base.READ(cfg)["merged_mixed"]
        base.CHECK(meta == {"identity": identity}, "Run changed during startup")
        start = time()
        with journal.open("a+b") as file:
            todo = len(rows) - len(Journal(file, rows).refresh())
        if todo:
            uuids = [smi(str(i), "gpu=uuid") for i in devices]
            for gpu in uuids:
                base.CHECK(gpu.startswith("GPU-") and not smi(gpu, "compute-apps=pid"), f"GPU busy: {gpu}")
            procs = []
            try:
                for gpu in uuids:
                    proc = multiprocessing.get_context("spawn").Process(target=worker, args=(gpu, parent, adapter, max_seqs))
                    proc.start()
                    procs.append(proc)
                while any(p.is_alive() for p in procs):
                    base.CHECK(all(p.exitcode in (None, 0) for p in procs), "Worker failed")
                    sleep(1)
                base.CHECK(all(p.exitcode == 0 for p in procs), "Worker failed")
            finally:
                for proc in procs:
                    if proc.is_alive():
                        proc.terminate()
                    proc.join()
        with journal.open("a+b") as file:
            saved = Journal(file, rows).refresh()
        merged = [saved[r["order"]] for r in rows]
        with TemporaryDirectory(dir=parent) as tmp:
            staged = Path(tmp) / target.name
            base.previous.write_jsonl(staged, merged)
            if target.exists():
                base.CHECK(base.DIGEST(target) == base.DIGEST(staged), "Existing result differs")
            else:
                os.link(staged, target)
        base.summarize(merged, Counter(r["problem_type"] for r in rows), True, time()-start,
                       output=parent, title_prefix=(adapter.name if adapter else "Base") + " · mixed")
        base.WRITE(status, dict(state="completed", completed=len(rows), finished_at=base.NOW(), gpus=devices))
        meta["predictions_sha256"] = base.DIGEST(target)
        base.WRITE(cfg, base.READ(base.CONFIG) | {"merged_mixed": meta})
        journal.unlink()


def main():
    """CLI entry point for base or adapter evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="base")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpus", default=os.getenv("GEMMA_RL_TRAIN_GPUS", "0,1,2,3"))
    parser.add_argument("--max-seqs", type=int, default=48)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    ident = dict(inputs_sha256=base.DIGEST(base.INPUTS), config_sha256=base.DIGEST(base.CONFIG))
    adapter, parent = None, base.OUT
    if a.adapter:
        base.CHECK(a.output and a.model == "base", "Custom adapter requires --output only")
        adapter = a.adapter.resolve()
        config = base.READ(adapter / "adapter_config.json")
        base.CHECK(config["r"] == 32 and config.get("revision") in (None, base.REVISION)
                   and config["base_model_name_or_path"] == base.MODEL, "Unexpected adapter")
        ident.update(adapter_path=str(adapter), adapter_files_sha256={
            k: base.DIGEST(adapter / k) for k in ("adapter_model.safetensors", "adapter_config.json")})
    elif a.model != "base":
        base.CHECK(a.model.startswith("lora") and a.model[4:].isdigit(), "Expected base or loraSTEP")
        step = int(a.model[4:])
        adapter = TRAIN / f"checkpoints/checkpoint-{step}"
        ident.update(verify_adapter(adapter, step))
        parent = TRAIN / "evaluations" / f"checkpoint-{step}"
    evaluate(a.output or parent, adapter, ident, [int(i) for i in a.gpus.split(",")], a.max_seqs, a.check)


if __name__ == "__main__":
    main()

__all__ = [
    "Journal",
    "evaluate",
    "generate",
    "load_inputs",
    "main",
    "read_predictions",
    "validate",
    "worker",
]
