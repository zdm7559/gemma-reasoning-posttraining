"""One independent vLLM process per physical card.

Design constraints that shaped this file:

* **24 GB cards shared by 12B NF4 training and vLLM**: the engine is launched
  with a conservative ``gpu_memory_utilization`` and can be released completely
  (``close``/reload) between sampling and training.  vLLM sleep mode retained
  about 6 GiB on the observed setup, so safe teardown + adapter reload was used
  instead of sleep for the training rounds.
* **FP8 KV cache** roughly halves KV memory, allowing more concurrent sequences;
  a calibration pass checks per-token drift against auto KV and the coordinator
  falls back to auto KV when it exceeds bounds.
* **Compact CUDA graphs** capture only the measured batch sizes
  (1, 8, 16, 32, 48) so a 4-GPU run can sustain high concurrency without
  reserving graph memory for every scheduler bucket.
* **Multi-round training**: the process is reused while the engine can be
  woken; otherwise the adapter is reloaded and verified by SHA-256 before any
  new request is admitted.
"""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import sys
import time
from multiprocessing.connection import Connection
from scripts.rlvr.runtime import c, read, sha, now
from scripts.rlvr.sampling.queueing import outputs, checked, signature
from scripts.rlvr.timing import EngineStats


def init(config):
    """Build the vLLM engine and verify every frozen-context assumption."""
    import vllm
    import evaluate_base as base
    from transformers import AutoTokenizer
    from vllm_support import WORKER_EXTENSION

    assert vllm.__version__.startswith("0.32.0")
    cfg = read(base.CONFIG)
    assert base.REVISION == cfg["revision"] == read(c.BASE / "configs/training_config.json")["revision"]
    assert (base.SNAPSHOT / "model.safetensors").resolve().name == read(c.BASE / "configs/training_config.json")[
        "base_weights_sha256"
    ]
    for k, v in cfg["tokenizer_sha256"].items():
        assert sha(base.SNAPSHOT / k) == v
    tok = AutoTokenizer.from_pretrained(base.SNAPSHOT, local_files_only=True)
    parser = base.Gemma4Parser.from_snapshot(tok, base.SNAPSHOT)
    frozen = cfg["generation_config"]
    bad = tok.convert_ids_to_tokens(sorted(frozen["suppress_tokens"]))
    c.check_gpu()
    kw = dict(config)
    for k in ("adaptive", "group_requests", "limit_mib"):
        kw.pop(k)
    # Only capture the batch sizes that the scheduler actually reaches.  The
    # full 1..128 list costs graph memory that the training side needs.
    compact = kw.pop("compact_graph", False)
    compact_sizes = (1, 8, 16, 32, 48)
    if kw.pop("compact_graph_56", False):
        compact_sizes += (56,)
    extra = kw.pop("compact_graph_extra", ())
    if extra:
        assert compact and all(n in (52, 56, 60, 64) for n in extra)
        compact_sizes += tuple(extra)
    if not kw["enforce_eager"]:
        kw["compilation_config"] = {
            "cudagraph_capture_sizes": [
                n
                for n in sorted({1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 128, *extra})
                if n <= kw["max_num_seqs"] and (not compact or n in compact_sizes)
            ]
        }
    llm = vllm.LLM(
        model=str(base.SNAPSHOT),
        dtype="bfloat16",
        quantization="bitsandbytes",
        max_model_len=8704,
        generation_config="vllm",
        enable_lora=True,
        max_lora_rank=32,
        worker_extension_cls=WORKER_EXTENSION,
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
        logprobs_mode="processed_logprobs",
        seed=42,
        **kw,
    )
    engine = llm.llm_engine
    llm.collective_rpc("set_validation_process_title", args=(c.TITLE,))
    check = vllm.SamplingParams(bad_words=bad)
    check.update_from_tokenizer(llm.get_tokenizer())
    assert {tuple(x) for x in check.bad_words_token_ids} == {(i,) for i in frozen["suppress_tokens"]}
    mode = str(engine.vllm_config.compilation_config.cudagraph_mode)
    if not config["enforce_eager"] and "NONE" in mode.upper():
        raise RuntimeError(f"graph disabled: {mode}")
    cache = engine.vllm_config.cache_config
    # Never silently run BF16 KV after a caller asked for FP8; the run.py
    # calibration loop relies on this assertion to record the effective dtype.
    if config["kv_cache_dtype"] == "fp8" and "fp8" not in str(cache.cache_dtype):
        raise RuntimeError("fp8 cache unavailable")
    c.log("effective config", mode, cache.cache_dtype)
    return llm, (parser, frozen, bad, base.STOP_REASONS)


def profile_engine(llm, started):
    """Wrap the engine logger to collect scheduler/preemption statistics."""
    eng = llm.llm_engine
    if not hasattr(eng, "original_record"):
        eng.original_record = eng.logger_manager.record
    eng.logger_manager.record = eng.original_record
    return EngineStats(eng, started)


def generate(llm, tools, conn, job, started):
    """Serve one sampling job over the private connection.

    The loop refills the engine while it has room, respects adaptive sequence
    limits and preemption feedback, and holds a per-question lock until every
    requested slot is durably written.  ``finish_reason`` and the final token
    id decide whether an answer is truncated."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.lora.request import LoRARequest

    parser, frozen, bad, reasons = tools
    folder, meta, adapter_path, adapter_id = job
    config = meta["engine"]
    eng = llm.llm_engine
    g = meta["group"]
    assert sha(adapter_path / "adapter_model.safetensors") == meta["policy"]
    adapter = LoRARequest(f"p{adapter_id}-{meta['policy'][:12]}", adapter_id, str(adapter_path))
    if config["enable_sleep_mode"]:
        # Waking an engine keeps old LoRA modules; drop every other adapter so
        # the next request cannot accidentally sample from the previous policy.
        for old in list(eng.list_loras()):
            if old != adapter_id:
                assert eng.remove_lora(old)
        if adapter_id not in eng.list_loras():
            assert eng.add_lora(adapter)
        assert adapter_id in eng.list_loras()
    names = c.smi("compute-apps=process_name").splitlines()
    assert names == [c.TITLE], names
    c.log("verified name", names, meta["policy"])
    stats = profile_engine(llm, started)
    conn.send(("ready", c.GPU, stats.ready))
    tag, initial = conn.recv()
    assert tag == "start"
    stats.ready = now()
    pending = {}
    held = {}
    cap = config["max_num_seqs"]
    limit = cap
    previous = last_change = 0
    draining = False
    refill = 0.0
    count = tokens = 0
    last_work = now()
    while True:
        if conn.poll():
            msg = conn.recv()
            assert msg == "stop", msg
            break
        if stats.preempted > previous and config["adaptive"]:
            limit = max(g, limit - g, cap // 3)
            last_change = stats.steps
            c.log("preemption", stats.preempted, "limit", limit)
            previous = stats.preempted
        if config["adaptive"] and stats.steps - last_change >= 512 and stats.cache_usage < 0.72:
            limit = min(cap, limit + g)
            last_change = stats.steps
        room = eng.get_num_unfinished_requests() + g <= limit
        if pending and config["adaptive"] and stats.cache_usage > 0.94:
            room = False
        if draining and not pending:
            break
        if not draining and room and now() >= refill:
            if initial is not None:
                msg, initial = initial, None
            else:
                conn.send(("take",))
                msg = conn.recv()
            if msg == "stop":
                break
            if msg == "drain":
                draining = True
                continue
            if msg is None:
                refill = now() + 0.15
            else:
                idx, row = msg
                # Lock before rechecking identities and hold through the last durable slot.
                handle = c.lock(folder / "locks" / str(row["order"]), wait=False)
                saved = outputs(folder, row, meta)
                slots = [i for i, x in enumerate(saved) if x is None]
                if not slots:
                    handle.close()
                    conn.send(("finish", idx))
                    continue
                held[idx] = [handle, len(slots)]
                groups = [slots] if len(slots) == g and config["group_requests"] else [[i] for i in slots]
                for group in groups:
                    rid = f"{adapter_id}-{idx}-{group[0]}"
                    params = SamplingParams(
                        n=len(group),
                        temperature=meta["temperature"],
                        seed=c.key(row, group[0], meta)["seed"],
                        max_tokens=row["max_new_tokens"],
                        stop_token_ids=frozen["eos_token_id"],
                        logprobs=0 if meta["temperature"] else None,
                        detokenize=False,
                        bad_words=bad,
                        output_kind=RequestOutputKind.FINAL_ONLY,
                    )
                    eng.add_request(
                        rid, {"prompt_token_ids": row["input_ids"]}, params, lora_request=adapter
                    )
                    pending[rid] = (idx, row, group)
                continue
        if not pending:
            time.sleep(0.02)
            continue
        for out in eng.step():
            if not out.finished:
                continue
            idx, row, slots = pending.pop(out.request_id)
            assert list(out.prompt_token_ids) == row["input_ids"]
            assert sorted(o.index for o in out.outputs) == list(range(len(slots)))
            for o in out.outputs:
                slot = slots[o.index]
                ids = list(o.token_ids)
                assert ids and set(frozen["suppress_tokens"]).isdisjoint(ids)
                parsed = parser.parse_ids(
                    ids,
                    max_new_tokens=row["max_new_tokens"],
                    finish_reason=reasons.get(ids[-1], "length_limit"),
                )
                cut = o.finish_reason == "length" or ids[-1] != 106
                score = c.reward(parsed["protocol_status"], parsed["final_text"], not cut, row["answer"])
                lp = (
                    [float(d[t].logprob) for d, t in zip(o.logprobs, ids, strict=True)]
                    if meta["temperature"]
                    else []
                )
                x = dict(
                    key=c.key(row, slot, meta),
                    gpu=c.GPU,
                    ids=ids,
                    length=len(ids),
                    lp=lp,
                    finish_reason=o.finish_reason,
                    final=parsed["final_text"],
                    status=parsed["protocol_status"],
                    reward=score,
                    truncated=cut,
                )
                path = folder / f"{row['order']}-{slot}.json"
                c.write(path, dict(x, checksum=signature(x)))
                assert checked(folder, row, slot, meta)
                count += 1
                tokens += len(ids)
                held[idx][1] -= 1
            if not held[idx][1]:
                held.pop(idx)[0].close()
                conn.send(("finish", idx))
        last_work = now()
    outstanding = eng.get_num_unfinished_requests()
    if pending:
        eng.abort_request(list(pending))
    for handle, _ in held.values():
        handle.close()
    result = dict(
        stats.summary(),
        last=last_work,
        answers=count,
        completed_tokens=tokens,
        cancelled=outstanding,
        final_limit=limit,
        rollout_prefill_and_decode_sec=last_work - stats.ready,
    )
    c.log(result)
    return result


def worker():
    """Receive jobs until asked to exit, optionally sleeping/reloading the engine."""
    started = now()
    c.setup()
    c.check_gpu()
    conn = Connection(int(sys.argv[1]))
    llm = None
    while True:
        job = conn.recv()
        if job is None:
            return
        share = len(job) == 5 and job[4] == "eval_pool"
        if share:
            job = job[:4]
            assert job[1]["phase"] in ("dev", "greedy", "probe")
        cfg = job[1]["engine"]
        if llm is None:
            llm, tools = init(cfg)
            original = (cfg, job[1]["policy"], job[3])
        else:
            started = now()
            if share:
                assert original == (cfg, job[1]["policy"], job[3])
                assert not llm.llm_engine.get_num_unfinished_requests()
            elif not llm.wake_up():
                raise RuntimeError("vLLM wake_up failed")
            if not share:
                assert llm.reset_prefix_cache()
        result = generate(llm, tools, conn, job, started)
        if cfg["enable_sleep_mode"]:
            before = now()
            llm.sleep(level=1)
            result["sleep_sec"] = now() - before
            result["sleep_pid"] = c.smi("compute-apps=pid")
            result["sleep_mib"] = int(c.smi("gpu=memory.used"))
            if result["sleep_mib"] > 1800:
                raise RuntimeError(f"sleep retained {result['sleep_mib']} MiB, unsafe")
        conn.send(("done", result))
        if not share and not cfg["enable_sleep_mode"]:
            return


if __name__ == "__main__":
    worker()

__all__ = [
    "generate",
    "init",
    "profile_engine",
    "worker",
]
