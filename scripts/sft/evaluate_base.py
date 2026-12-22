"""Frozen full mixed-validation evaluation path.

The scoring helpers and the Thinking/Final state-machine parser came from the
local 100-step trial archive.  That archive is not part of the public release,
so those modules are resolved lazily and raise a clear error when a scoring or
parsing function is actually used without them.  The data/configuration paths
and the summary/report plumbing stay importable.
"""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
ROOT = Path(os.environ.get("GEMMA_SFT_ROOT", REPO_ROOT / "outputs/sft"))
OUT = ROOT / "evaluations/base"
TRIAL = Path(
    os.environ.get(
        "GEMMA_SFT_TRIAL_DIR",
        REPO_ROOT / "outputs/archive/early_experiments/mixed_trial_100steps",
    )
)
HISTORY = TRIAL / "generation_eval_60"
sys.path[:0] = [str(HISTORY), str(TRIAL / "structure_parser_audit/scripts")]

MODEL = "google/gemma-4-12B-it"
REVISION = os.environ.get(
    "GEMMA_MODEL_REVISION", "43c9d014b231474fa7212dbb48a762566c2b255d"
)
SNAPSHOT = Path(
    os.environ.get(
        "GEMMA_MODEL_SNAPSHOT",
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots"
        / REVISION,
    )
)
EXPECTED = 1424
PREDICTIONS = OUT / "predictions.jsonl"
INPUTS = ROOT.parent / "data/validation_inputs.jsonl"
CONFIG = ROOT.parent / "data/generation_config.json"

_ARCHIVE_MESSAGE = (
    "The frozen 100-step trial archive is not distributed with the public repository. "
    f"Expected run_eval.py / thinking_final_parser.py under {TRIAL}; set "
    "GEMMA_SFT_TRIAL_DIR to that archive directory to enable scoring and parsing."
)


class _LazyModule:
    """Import an archive module only when one of its attributes is requested."""

    def __init__(self, loader):
        self._loader = loader
        self._module = None

    def _load(self):
        if self._module is None:
            try:
                self._module = self._loader()
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(_ARCHIVE_MESSAGE) from exc
        return self._module

    def __getattr__(self, name):
        return getattr(self._load(), name)


def _load_previous():
    import run_eval

    return run_eval


def _load_parser():
    """Keep the archived parser as default. Never silently change an experiment."""
    if os.environ.get("GEMMA_PUBLIC_VERIFIER") == "1":
        if __package__:
            from . import verifier
        else:
            import verifier
        return verifier
    import thinking_final_parser

    return thinking_final_parser


previous = _LazyModule(_load_previous)
_parser_module = _LazyModule(_load_parser)


def _stop_reasons():
    return _parser_module.STOP_REASONS


def __getattr__(name):
    # PEP 562: keep Gemma4Parser importable through evaluate_base without
    # importing the archive parser at module import time.
    if name == "Gemma4Parser":
        return _parser_module.Gemma4Parser
    if name == "STOP_REASONS":
        return _parser_module.STOP_REASONS
    raise AttributeError(name)


def CHECK(condition, message):
    return previous.check(condition, message)


def READ(path):
    return previous.read_json(path)


def WRITE(path, obj):
    return previous.write_json(path, obj)


def DIGEST(path):
    return previous.digest(path)


def NOW():
    return previous.now()


def decoded_thinking(parser, ids, protocol):
    """Decode the Thought channel up to a verified closure or stop event."""
    openings = [event for event in protocol["state_transitions"] if event["event"] == "thought_open"]
    if not openings:
        return ""
    first = openings[0]["position"]
    # For malformed nesting, retain all emitted thought text up to verified closure or stop.
    boundary = next((event["position"] for event in protocol["state_transitions"]
                     if event["position"] > first and
                     (event["event"] in _stop_reasons().values()
                      or event["event"] == "thought_close" and event["to"] == "FINAL")), len(ids))
    return parser.decode(ids[first:boundary]).removeprefix("<|channel>thought\n")


def score_row(frozen, ids, tokenizer, parser, extract, verify, seconds):
    """Combine frozen notebook-style scoring with the strict protocol diagnostics."""
    maximum = frozen["max_new_tokens"]
    CHECK(0 < len(ids) <= maximum, "Empty generation or over budget")
    terminal = ids[-1] if ids[-1] in _stop_reasons() else None
    reason = _stop_reasons().get(terminal, "length_limit" if len(ids) == maximum else "other_stop")
    record = {key: value for key, value in frozen.items() if key != "input_ids"} | {
        "raw_generation": parser.decode(ids), "generated_ids": ids, "generated_tokens": len(ids),
        "terminal_token_id": terminal, "stop_reason": reason, "seconds": seconds,
        "hit_token_limit": reason == "length_limit", "ended_at_token_budget": len(ids) == maximum,
        "assistant_turn_end": terminal == 106,
    }
    scored = previous.score_prediction(tokenizer, record, frozen["reference_answer"], extract, verify)
    protocol = parser.parse_ids(ids, sample_id=frozen["sample_id"], max_new_tokens=maximum, finish_reason=reason)
    record |= scored | {
        "protocol_status": protocol["protocol_status"],
        "thinking_content": decoded_thinking(parser, ids, protocol),
        "thinking_closed": protocol["thinking_closed"],
        "structural_final_content": protocol["final_text"],
        "strict_final_boxed_answers": protocol["strict_final_boxed_answers"],
        "protocol_errors": protocol["protocol_errors"],
    }
    return record


def metrics(rows):
    """Aggregate accuracy, delivery, closure and token statistics."""
    n = len(rows)

    def rate(field):
        count = sum(bool(row[field]) for row in rows)
        return {"count": count, "denominator": n, "rate": count / n if n else None}

    return {
        "samples": n, "official_accuracy": rate("notebook_correct"),
        "thinking_closed": rate("thinking_closed"), "hit_token_limit": rate("hit_token_limit"),
        "assistant_turn_end": rate("assistant_turn_end"), "final_extracted": rate("boxed_extracted"),
        "strict_final_boxed_present": rate("strict_final_boxed_answers"),
        "protocol_counts": dict(Counter(row["protocol_status"] for row in rows)),
        "finish_reason_counts": dict(Counter(row["stop_reason"] for row in rows)),
        "generated_tokens": sum(row["generated_tokens"] for row in rows),
        "generation_seconds": sum(row["seconds"] for row in rows),
    }


def summarize(rows, expected_counts, completed, wall, output=OUT, title_prefix="Gemma 4 Base · mixed 全量验证"):
    """Write per-category metrics, overall statistics and the Markdown summary."""
    grouped = {kind: metrics([row for row in rows if row["problem_type"] == kind]) for kind in previous.KINDS}
    if completed:
        CHECK(len(rows) == EXPECTED and Counter(row["problem_type"] for row in rows) == expected_counts,
              "Refusing to mark incomplete validation as completed")
    total = metrics(rows)
    WRITE(output / "per_category_metrics.json", grouped)
    WRITE(output / "evaluation_results.json", total | {
        "state": "completed" if completed else "partial", "target_samples": EXPECTED,
        "evaluation_wall_seconds_this_process": wall, "predictions_path": str(output / "predictions.jsonl"),
        "scoring": "Unmodified frozen evaluation extract_final_answer and verify, applied to the entire decoded assistant output.",
    })
    title = "完成" if completed else "未完成"
    lines = [f"# {title_prefix} · {title}", "",
             f"有效输出 {len(rows)}/{EXPECTED}。累计生成 {total['generation_seconds']:.2f} 秒，"
             f"当前进程总耗时 {wall:.2f} 秒。预测详情见 [predictions.jsonl](predictions.jsonl)。",
             "", "| 题型 | 已完成 | 冻结评测判对 | 准确率 | Thinking 闭合 | 触顶 | Turn End | Final 提取 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, item in [("合计", total), *zip(previous.LABELS, grouped.values(), strict=True)]:
        correct = item["official_accuracy"]
        accuracy = f"{correct['rate']:.2%}" if correct["rate"] is not None else "—"
        lines.append(f"| {label} | {item['samples']} | {correct['count']} | {accuracy} | "
                     f"{item['thinking_closed']['count']} | {item['hit_token_limit']['count']} | "
                     f"{item['assistant_turn_end']['count']} | {item['final_extracted']['count']} |")
    input_link, config_link = (os.path.relpath(path, output) for path in (INPUTS, CONFIG))
    lines.extend(["", "冻结全文评测使用冻结评测函数，输入为去除特殊 Token 的完整生成正文。",
                  "Final 提取采用历史 60 题的项目提取规则。状态机严格 Final 与 Thought 闭合是额外诊断。",
                  f"比较使用冻结的 [验证输入]({input_link}) 与 [生成配置]({config_link})。"])
    previous.write_text(output / "summary.md", "\n".join(lines) + "\n")

__all__ = [
    "CONFIG",
    "DIGEST",
    "EXPECTED",
    "INPUTS",
    "MODEL",
    "OUT",
    "PREDICTIONS",
    "REVISION",
    "ROOT",
    "SNAPSHOT",
    "TRIAL",
    "CHECK",
    "NOW",
    "READ",
    "WRITE",
    "decoded_thinking",
    "metrics",
    "score_row",
    "summarize",
]
