"""Command-line schema, defaults and safety validation for RLVR runs.

Defaults reproduce the frozen continuation experiments (group size 4, 16 valid
groups, filter/soft overlong policy, TIS bounds [0.5, 2.0], PPO clip [0.8, 1.28],
compact graph off by default).  ``parse`` validates cross-field constraints such as
group count divisibility and memory/scheduler bounds so an invalid run cannot
start.
"""

import argparse
import re
from math import isfinite


TRUNC_DEFAULTS = dict(trunc_warn_threshold=0.65, trunc_kill_threshold=0.80, trunc_patience=3)


def compatible_config(saved):
    # Only add missing defaults in memory. Existing config hashes remain valid.
    return {"min_free_mib": 300, "compact_graph": False, "balance_eval": False, **TRUNC_DEFAULTS, **saved}


def parser():
    p = argparse.ArgumentParser(description="Gemma 4 continuation-only online experiments", epilog="run.py --gpus 0,1,2,3 (default) or e.g. --gpus 1,2")

    def arg(name, default, choices=None):
        p.add_argument("--" + name, default=default, type=type(default), choices=choices)

    def flag(name, default):
        p.add_argument("--" + name, default=default, action=argparse.BooleanOptionalAction)

    p.add_argument("--run", required=True)
    arg("mode", "rl", ["rl"])
    arg("rounds", 2)
    arg("num_mini_batches", 4)
    arg("ppo_epochs", 1, [1, 2])
    arg("clip_ratio_low", 0.20)
    arg("clip_ratio_high", 0.28)
    arg("tis_min", 0.5)
    arg("tis_max", 2.0)
    arg("advantage_norm", "none", ["none", "pstdev"])
    arg("overlong_mode", "filter", ["none", "filter", "soft"])
    arg("overlong_buffer_len", 2048)
    arg("overlong_penalty_factor", 1.0)
    arg("lr", 5e-6)
    arg("warmup_steps", 10)
    arg("lr_scheduler", "constant_with_warmup", ["constant_with_warmup", "cosine"])
    arg("adam_beta1", 0.9)
    arg("adam_beta2", 0.99)
    arg("weight_decay", 0.0)
    arg("sampling_order_mode", "preset_order", ["preset_order", "first_finished"])
    arg("oversample_factor", 1.5)
    arg("group_size", 4, [4, 8])
    arg("target_valid_groups", 16)
    arg("chunk_size", 256)
    arg("old_logp_batch_size", 1)
    arg("old_logp_batch_tokens", 12288)
    flag("snake", True)
    arg("vllm_kv_cache_dtype", "auto", ["auto", "fp8"])
    arg("max_num_batched_tokens", 16384)
    arg("max_num_seqs", 64)
    arg("gpu_memory_utilization", 0.90)
    arg("gpu_limit_mib", 23552)  # warning only
    arg("min_free_mib", 300)
    flag("compact_graph", False)
    flag("balance_eval", False)
    flag("cuda_graph", True)
    flag("prefix_caching", True)
    flag("chunked_prefill", True)
    flag("group_requests", True)
    flag("adaptive_seqs", True)
    flag("vllm_keep_alive", False)
    flag("pinned_offload", False)
    arg("tis_drift_limit", 0.03)
    arg("format_threshold", 0.90)
    for name, default in TRUNC_DEFAULTS.items():
        arg(name, default)
    arg("clip_threshold", 0.25)
    arg("patience", 3)
    arg("eval_every", 0)
    p.add_argument("--eval_rounds", type=int, nargs="+", default=argparse.SUPPRESS)
    flag("probe", True)
    flag("dev", True)
    arg("seed", 42)
    arg("start_cursor", 1039)
    arg("direction", "forward", ["forward"])
    arg("timeout_sec", 7200)
    return p


def should_evaluate(a, step):
    return (step == a.rounds or step in getattr(a, "eval_rounds", ())
            or (a.eval_every > 0 and step % a.eval_every == 0))


def parse(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", a.run) or a.run == "legacy":
        p.error("invalid or reserved run")
    n = a.group_size * a.target_valid_groups
    if (
        not all(isfinite(x) for x in vars(a).values() if isinstance(x, float))
        or min(
            a.num_mini_batches,
            a.rounds,
            a.target_valid_groups,
            a.chunk_size,
            a.old_logp_batch_size,
            a.patience,
            a.trunc_patience,
            a.timeout_sec,
            a.old_logp_batch_tokens,
        )
        <= 0
        or n % a.num_mini_batches
        or n // a.num_mini_batches < 4
        or not 0 < a.tis_min <= 1 <= a.tis_max
        or not 0 < a.clip_ratio_low < 1
        or a.clip_ratio_high <= 0
        or a.lr <= 0
        or a.weight_decay < 0
        or not 0 <= a.adam_beta1 < 1
        or not 0 <= a.adam_beta2 < 1
        or not 0 <= a.start_cursor < 36880
        or a.warmup_steps < 0
        or a.eval_every < 0
        or any(not 1 <= step <= a.rounds for step in getattr(a, "eval_rounds", ()))
        or not 0 < a.overlong_buffer_len <= 8704
        or a.overlong_penalty_factor < 0
        or a.oversample_factor < 1
        or not 0.5 <= a.gpu_memory_utilization <= 0.95
        or a.max_num_seqs < max(a.group_size, 4)
        or not 0 < a.gpu_limit_mib <= 24576
        or not 0 < a.min_free_mib < 23400
        or a.max_num_batched_tokens < a.max_num_seqs
        or not 0 < a.tis_drift_limit <= 1
        or not 0 <= a.trunc_warn_threshold <= a.trunc_kill_threshold <= 1
        or not 0 <= a.format_threshold <= 1
        or not 0 <= a.clip_threshold <= 1
    ):
        p.error("invalid batch, scheduler, loss or safety configuration")
    return a

__all__ = [
    "TRUNC_DEFAULTS",
    "compatible_config",
    "parse",
    "parser",
    "should_evaluate",
]
