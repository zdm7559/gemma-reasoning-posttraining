"""Resumable HF NF4 + PEFT batched greedy inference runner for SFT supplementary experiments.

Matches the frozen QLoRA training and Base evaluation stack in
outputs/data/generation_config.json (4-bit NF4 double-quant, bfloat16 compute,
SDPA attention, greedy decoding, 8704 total token budget, stop tokens [1,106,50],
suppressed tokens [258882,258883]). Uses DynamicCache.batch_select_indices to
drop finished sequences immediately and fsync every completed item for clean
resume.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.sft.supplementary_analysis import (
    GEN_CONFIG,
    SNAPSHOT,
    extract_final_answer,
    verify,
)
from scripts.sft.verifier import Gemma4Parser, STOP_REASONS


def check_gpu_available(gpu_id: int, min_free_mib: int = 15000, require_no_apps: bool = False) -> str:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_id),
            "--query-gpu=uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, free_str = [x.strip() for x in raw.split(",")]
    busy = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_id),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if (require_no_apps and busy) or int(free_str) < min_free_mib:
        raise RuntimeError(f"GPU {gpu_id} ({uuid}) busy or low memory: free={free_str} MiB, pids={busy!r}")
    return uuid


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["item_id"])
            except json.JSONDecodeError:
                break
    return done


def score_output(
    item: dict[str, Any],
    ids: list[int],
    elapsed_sec: float,
    tokenizer,
    parser: Gemma4Parser,
) -> dict[str, Any]:
    budget = item["max_new_tokens"]
    ref = str(item["reference_answer"])
    terminal = ids[-1] if ids and ids[-1] in STOP_REASONS else None
    finish_reason = STOP_REASONS.get(terminal, "length_limit" if len(ids) == budget else "other_stop")
    engine_fr = "stop" if terminal is not None else "length"

    full_clean = tokenizer.decode(ids, skip_special_tokens=True)
    pred_a = extract_final_answer(full_clean)
    ok_a = verify(ref, pred_a)

    proto = parser.parse_ids(ids, max_new_tokens=budget, finish_reason=finish_reason, sample_id=item["item_id"])
    valid_proto = proto["protocol_status"] == "VALID"
    turn_end = terminal == 106
    final_text = proto["final_text"]

    if valid_proto and turn_end and final_text is not None:
        pred_b = extract_final_answer(final_text)
        ok_b = pred_b != "NOT_FOUND" and verify(ref, pred_b)
    else:
        pred_b = None
        ok_b = False

    ok_c = bool(valid_proto and turn_end and (final_text or "").strip() == f"\\boxed{{{ref}}}")

    return {
        "item_id": item["item_id"],
        "problem_type": item["problem_type"],
        "reference_answer": ref,
        "input_tokens": item["input_tokens"],
        "max_new_tokens": budget,
        "generated_tokens": len(ids),
        "generated_ids": ids,
        "terminal_token_id": terminal,
        "stop_reason": finish_reason,
        "vllm_finish_reason": engine_fr,
        "vllm_stop_reason": terminal,
        "hit_token_limit": finish_reason == "length_limit",
        "protocol_status": proto["protocol_status"],
        "thinking_closed": proto["thinking_closed"],
        "final_text": final_text,
        "pred_a": pred_a,
        "ok_a": ok_a,
        "pred_b": pred_b,
        "ok_b": ok_b,
        "ok_c": ok_c,
        "seconds": round(elapsed_sec, 3),
    }


def generate_batch_dynamic(
    model,
    batch_items: list[dict[str, Any]],
    pad_token_id: int,
    stop_ids: set[int],
    suppress_ids: list[int],
    on_finish,
) -> None:
    """Greedy decode a batch with DynamicCache shrinking as soon as any sequence stops."""
    import torch

    device = torch.device("cuda:0")
    t_batch0 = time.perf_counter()
    active_items = list(batch_items)
    max_in = max(len(x["input_ids"]) for x in active_items)
    padded = [[pad_token_id] * (max_in - len(x["input_ids"])) + x["input_ids"] for x in active_items]
    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    attn_mask = (input_ids != pad_token_id).long()
    # Explicit position_ids for left-padded sequences so position 0 starts at first real token
    pos_ids = attn_mask.cumsum(dim=1) - 1
    pos_ids.masked_fill_(attn_mask == 0, 0)

    generated: list[list[int]] = [[] for _ in active_items]
    budgets: list[int] = [int(x["max_new_tokens"]) for x in active_items]
    suppress_t = torch.tensor(suppress_ids, dtype=torch.long, device=device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=True,
        )
        pkv = out.past_key_values
        logits = out.logits[:, -1, :]
        logits.index_fill_(1, suppress_t, float("-inf"))
        next_tokens = logits.argmax(dim=-1)
        cur_pos = pos_ids[:, -1:] + 1

        while active_items:
            tok_list = next_tokens.tolist()
            keep_indices = []
            now = time.perf_counter()
            for idx, (item, tok, gen, bud) in enumerate(
                zip(active_items, tok_list, generated, budgets, strict=True)
            ):
                gen.append(tok)
                if tok in stop_ids or len(gen) >= bud:
                    on_finish(item, gen, now - t_batch0)
                else:
                    keep_indices.append(idx)

            if not keep_indices:
                break

            if len(keep_indices) < len(active_items):
                keep_t = torch.tensor(keep_indices, dtype=torch.long, device=device)
                pkv.batch_select_indices(keep_t)
                next_tokens = next_tokens.index_select(0, keep_t)
                attn_mask = attn_mask.index_select(0, keep_t)
                cur_pos = cur_pos.index_select(0, keep_t)
                active_items = [active_items[i] for i in keep_indices]
                generated = [generated[i] for i in keep_indices]
                budgets = [budgets[i] for i in keep_indices]

            attn_mask = torch.cat(
                [attn_mask, torch.ones((len(active_items), 1), dtype=attn_mask.dtype, device=device)],
                dim=1,
            )
            out = model(
                input_ids=next_tokens.unsqueeze(1),
                attention_mask=attn_mask,
                position_ids=cur_pos,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = out.past_key_values
            logits = out.logits[:, -1, :]
            logits.index_fill_(1, suppress_t, float("-inf"))
            next_tokens = logits.argmax(dim=-1)
            cur_pos = cur_pos + 1

    del pkv, attn_mask, input_ids, pos_ids
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", action="append", required=True, help="dataset_path:output_path (repeatable)")
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--long-batch-size", type=int, default=12)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--skip-variants", default="", help="Comma-separated variant names to skip (e.g. A_orig)")
    ap.add_argument("--allow-shared-gpu", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    assert 0 <= args.shard_index < args.num_shards

    skip_variants = {v.strip() for v in args.skip_variants.split(",") if v.strip()}
    jobs: list[tuple[Path, Path, list[dict[str, Any]]]] = []
    for spec in args.job:
        ds_str, out_str = spec.split(":", 1)
        ds_path, out_path = Path(ds_str), Path(out_str)
        items = sorted(load_jsonl(ds_path), key=lambda x: (x["problem_type"], x["item_id"]))
        done = load_done_ids(out_path)
        # Assign deterministic shard BEFORE filtering done so resuming preserves disjoint ownership
        owned = items[args.shard_index :: args.num_shards]
        todo = [
            it
            for it in owned
            if it["item_id"] not in done and it.get("variant") not in skip_variants
        ]
        if args.limit > 0:
            todo = todo[: args.limit]
        print(
            f"[shard {args.shard_index}/{args.num_shards} gpu={args.gpu}] "
            f"Dataset={ds_path.name}: owned={len(owned)}/{len(items)} done_global={len(done)} todo={len(todo)}",
            flush=True,
        )
        if todo:
            jobs.append((ds_path, out_path, todo))
    if not jobs:
        print("All jobs already completed.", flush=True)
        return

    uuid = check_gpu_available(
        args.gpu, min_free_mib=15000 if args.allow_shared_gpu else 22000, require_no_apps=not args.allow_shared_gpu
    )
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t_init0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    gemma_parser = Gemma4Parser.from_snapshot(tokenizer, SNAPSHOT)
    frozen = json.loads(GEN_CONFIG.read_bytes())["generation_config"]
    stop_ids = set(frozen["eos_token_id"])
    suppress_ids = sorted(frozen["suppress_tokens"])
    pad_id = int(frozen["pad_token_id"])

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"Loading HF NF4 Gemma-4-12B-IT on GPU {args.gpu} ({uuid}), adapter={args.adapter}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAPSHOT,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    init_sec = time.perf_counter() - t_init0
    print(
        f"Model ready in {init_sec:.1f}s, alloc={torch.cuda.memory_allocated()/2**30:.2f} GiB",
        flush=True,
    )

    long_tasks = {"bit_manipulation", "equation_transformation"}
    for ds_path, out_path, todo in jobs:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Group by problem_type (shortest tasks first) to minimize padding & surface quick signal
        task_priority = {
            "numeral_system": 0,
            "text_cipher": 1,
            "unit_conversion": 2,
            "physics_gravity": 3,
            "equation_transformation": 4,
            "bit_manipulation": 5,
        }
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in todo:
            grouped[it["problem_type"]].append(it)

        t_gen0 = time.perf_counter()
        finished_count = 0
        total_gen_tokens = 0
        hits_a = 0
        print(f"--- Starting {ds_path.name} -> {out_path.name} ({len(todo)} items) ---", flush=True)

        with out_path.open("a", encoding="utf-8") as out_f:
            def on_finish(item: dict[str, Any], gen_ids: list[int], sec: float) -> None:
                nonlocal finished_count, total_gen_tokens, hits_a
                rec = score_output(item, gen_ids, sec, tokenizer, gemma_parser)
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                fcntl.flock(out_f.fileno(), fcntl.LOCK_EX)
                try:
                    out_f.seek(0, os.SEEK_END)
                    out_f.write(line)
                    out_f.flush()
                    os.fsync(out_f.fileno())
                finally:
                    fcntl.flock(out_f.fileno(), fcntl.LOCK_UN)
                finished_count += 1
                total_gen_tokens += len(gen_ids)
                hits_a += int(rec["ok_a"])
                if finished_count % 5 == 0 or finished_count == len(todo):
                    dt = time.perf_counter() - t_gen0
                    tps = total_gen_tokens / max(dt, 1e-6)
                    print(
                        f"[gpu={args.gpu} {out_path.stem} {finished_count}/{len(todo)}] hits_A={hits_a}/{finished_count} "
                        f"({hits_a/finished_count*100:.1f}%) toks={total_gen_tokens} "
                        f"avg_tok={total_gen_tokens/finished_count:.0f} tps={tps:.1f} wall={dt:.1f}s",
                        flush=True,
                    )

            for task in sorted(grouped.keys(), key=lambda t: task_priority.get(t, 99)):
                task_items = grouped[task]
                bs = args.long_batch_size if task in long_tasks else args.batch_size
                print(f"  Task {task}: {len(task_items)} items, batch_size={bs}", flush=True)
                i = 0
                while i < len(task_items):
                    chunk = task_items[i : i + bs]
                    try:
                        generate_batch_dynamic(model, chunk, pad_id, stop_ids, suppress_ids, on_finish)
                        i += len(chunk)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if bs <= 2:
                            raise
                        bs = max(2, bs // 2)
                        # Reload done set so partially completed items from OOM batch aren't duplicated
                        done_now = load_done_ids(out_path)
                        task_items = [x for x in task_items[i:] if x["item_id"] not in done_now]
                        i = 0
                        print(f"  OOM -> reducing batch_size to {bs}, remaining={len(task_items)}", flush=True)

        total_wall = time.perf_counter() - t_gen0
        meta_path = out_path.with_suffix(".timing.json")
        lock_path = out_path.with_suffix(".timing.lock")
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                prev_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
                prev_meta["runs"].append(
                    {
                        "gpu": args.gpu,
                        "shard": f"{args.shard_index}/{args.num_shards}",
                        "gpu_uuid": uuid,
                        "backend": "transformers-nf4-peft",
                        "adapter": str(args.adapter) if args.adapter else None,
                        "batch_size": args.batch_size,
                        "long_batch_size": args.long_batch_size,
                        "items_generated": finished_count,
                        "tokens_generated": total_gen_tokens,
                        "init_sec": round(init_sec, 2),
                        "decode_wall_sec": round(total_wall, 2),
                        "tokens_per_sec": round(total_gen_tokens / max(total_wall, 1e-6), 1),
                    }
                )
                meta_path.write_text(json.dumps(prev_meta, indent=2), encoding="utf-8")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        print(f"DONE [gpu={args.gpu}] {out_path.name}: {finished_count} items, {total_gen_tokens} toks in {total_wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()

__all__ = [
    "check_gpu_available",
    "generate_batch_dynamic",
    "main",
    "score_output",
]
