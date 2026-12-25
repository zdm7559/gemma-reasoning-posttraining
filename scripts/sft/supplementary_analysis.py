"""Offline CPU analysis and counterfactual dataset/scoring utilities for SFT supplementary experiments.

Covers:
  - Exp 1: Per-task breakdown of Base -> S0 (checkpoint-10000) gain on 1,424 mixed val samples
  - Exp 2: Full-text (A) vs strict-Token-Final (B) vs strict-RLVR-format (C) scoring audit
  - Exp 3: Hidden-rule counterfactual paired dataset builder & post-inference scorer
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.sft.verifier import Gemma4Parser, STOP_REASONS

SNAPSHOT = Path(
    os.environ.get(
        "GEMMA_MODEL_SNAPSHOT",
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots/"
        "43c9d014b231474fa7212dbb48a762566c2b255d",
    )
)
BASE_PREDS = REPO_ROOT / "outputs/sft/evaluations/base/predictions.jsonl"
S0_PREDS = REPO_ROOT / "outputs/sft/evaluations/checkpoint-10000/predictions.jsonl"
VAL_INPUTS = REPO_ROOT / "outputs/data/validation_inputs.jsonl"
GEN_CONFIG = REPO_ROOT / "outputs/data/generation_config.json"
OUT_DIR = REPO_ROOT / "outputs/sft/evaluations/supplementary"

TASK_ORDER = [
    "bit_manipulation",
    "equation_transformation",
    "numeral_system",
    "physics_gravity",
    "text_cipher",
    "unit_conversion",
]

FORMAT_INSTRUCTION = (
    "Please put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
)


# ---------------------------------------------------------------------------
# Frozen full-text metric functions (matching the frozen evaluation rubric)
# ---------------------------------------------------------------------------


def extract_final_answer(text: str | None) -> str:
    if text is None:
        return "NOT_FOUND"
    boxed_starts = list(re.finditer(r"\\boxed\{", text))
    matches = []
    for i, m in enumerate(boxed_starts):
        start = m.end()
        end = boxed_starts[i + 1].start() if i + 1 < len(boxed_starts) else len(text)
        segment = text[start:end]
        last_brace = segment.rfind("}")
        matches.append(segment[:last_brace] if last_brace != -1 else segment)
    if matches:
        non_empty = [m.strip() for m in matches if m.strip()]
        if non_empty:
            return non_empty[-1]
        return matches[-1].strip()

    patterns = [
        r"The final answer is:\s*([^\n]+)",
        r"Final answer is:\s*([^\n]+)",
        r"Final answer\s*[:：]\s*([^\n]+)",
        r"final answer\s*[:：]\s*([^\n]+)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if matches:
        return matches[-1]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "NOT_FOUND"


def verify(stored_answer: str, predicted: str) -> bool:
    stored_answer = stored_answer.strip()
    predicted = predicted.strip()
    if re.fullmatch(r"[01]+", stored_answer):
        return predicted.lower() == stored_answer.lower()
    try:
        stored_num = float(stored_answer)
        predicted_num = float(predicted)
        return math.isclose(stored_num, predicted_num, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted.lower() == stored_answer.lower()


# ---------------------------------------------------------------------------
# Statistical helpers (Paired Bootstrap 95% CI + Exact Two-Sided McNemar)
# ---------------------------------------------------------------------------


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log2n = n * math.log(2.0)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2n) for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def paired_bootstrap_diff_ci(
    a_bools: list[int], b_bools: list[int], n_boot: int = 10000, seed: int = 42
) -> dict[str, float]:
    import numpy as np

    n = len(a_bools)
    if n == 0:
        return {"diff_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0}
    diffs = np.asarray([b - a for a, b in zip(a_bools, b_bools)], dtype=np.int8)
    obs = float(diffs.mean() * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff_pp": obs, "ci_low_pp": float(lo), "ci_high_pp": float(hi)}


def rate_bootstrap_ci(vals: list[int], n_boot: int = 10000, seed: int = 42) -> dict[str, float]:
    import numpy as np

    n = len(vals)
    if n == 0:
        return {"rate_pct": 0.0, "ci_low_pct": 0.0, "ci_high_pct": 0.0}
    arr = np.asarray(vals, dtype=np.int8)
    obs = float(arr.mean() * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"rate_pct": obs, "ci_low_pct": float(lo), "ci_high_pct": float(hi)}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_aligned_predictions() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base_rows = sorted(load_jsonl(BASE_PREDS), key=lambda r: r["order"])
    s0_rows = sorted(load_jsonl(S0_PREDS), key=lambda r: r["order"])
    assert len(base_rows) == len(s0_rows) == 1424
    for b, s in zip(base_rows, s0_rows, strict=True):
        assert (
            b["order"] == s["order"]
            and b["sample_id"] == s["sample_id"]
            and b["input_sha256"] == s["input_sha256"]
            and b["problem_type"] == s["problem_type"]
            and b["source_file"] == s["source_file"]
            and b["reference_answer"] == s["reference_answer"]
        ), f"Alignment mismatch at order {b['order']}"
    return base_rows, s0_rows


# ---------------------------------------------------------------------------
# Exp 1: Per-task breakdown of Base -> S0 gain
# ---------------------------------------------------------------------------


def run_exp01(base_rows: list[dict[str, Any]], s0_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_n = len(base_rows)
    base_hits = sum(int(r["notebook_correct"]) for r in base_rows)
    s0_hits = sum(int(r["notebook_correct"]) for r in s0_rows)
    assert total_n == 1424 and base_hits == 47 and s0_hits == 1293

    def summarize_group(pairs: list[tuple[dict[str, Any], dict[str, Any]]], name: str) -> dict[str, Any]:
        n = len(pairs)
        rr = wr = rw = ww = 0
        a_vec, b_vec = [], []
        for b, s in pairs:
            bc = int(bool(b["notebook_correct"]))
            sc = int(bool(s["notebook_correct"]))
            a_vec.append(bc)
            b_vec.append(sc)
            if bc and sc:
                rr += 1
            elif (not bc) and sc:
                wr += 1
            elif bc and (not sc):
                rw += 1
            else:
                ww += 1
        bc_sum = rr + rw
        sc_sum = rr + wr
        net = wr - rw
        boot = paired_bootstrap_diff_ci(a_vec, b_vec, n_boot=10000, seed=42)
        return {
            "group": name,
            "n": n,
            "base_correct": bc_sum,
            "base_acc_pct": round(bc_sum / n * 100.0, 2),
            "s0_correct": sc_sum,
            "s0_acc_pct": round(sc_sum / n * 100.0, 2),
            "delta_pp": round((sc_sum - bc_sum) / n * 100.0, 2),
            "delta_ci95_pp": [round(boot["ci_low_pp"], 2), round(boot["ci_high_pp"], 2)],
            "mcnemar_p": exact_mcnemar_p(wr, rw),
            "both_right": rr,
            "wrong_to_right": wr,
            "right_to_wrong": rw,
            "both_wrong": ww,
            "net_gain": net,
            "contribution_pp": round(net / total_n * 100.0, 4),
            "share_of_total_gain_pct": round(net / (s0_hits - base_hits) * 100.0, 2),
            "base_mean_tokens": round(statistics.mean(b["generated_tokens"] for b, _ in pairs), 1),
            "s0_mean_tokens": round(statistics.mean(s["generated_tokens"] for _, s in pairs), 1),
            "base_hit_limit": sum(int(b["hit_token_limit"]) for b, _ in pairs),
            "s0_hit_limit": sum(int(s["hit_token_limit"]) for _, s in pairs),
        }

    all_pairs = list(zip(base_rows, s0_rows, strict=True))
    overall = summarize_group(all_pairs, "overall")
    by_task = [
        summarize_group([(b, s) for b, s in all_pairs if b["problem_type"] == t], t)
        for t in TASK_ORDER
    ]
    eq_subtypes = [
        summarize_group([(b, s) for b, s in all_pairs if b["source_file"] == sf], label)
        for sf, label in [
            ("02_equation_numeric.jsonl", "equation_numeric24"),
            ("03_pure_symbol.jsonl", "equation_pure_symbol"),
        ]
    ]

    assert sum(x["n"] for x in by_task) == 1424
    assert sum(x["base_correct"] for x in by_task) == 47
    assert sum(x["s0_correct"] for x in by_task) == 1293
    assert sum(x["net_gain"] for x in by_task) == 1246
    assert abs(sum(x["contribution_pp"] for x in by_task) - 87.5) < 1e-3

    wr_pairs = [(b, s) for b, s in all_pairs if (not b["notebook_correct"]) and s["notebook_correct"]]
    primary_counts = Counter()
    primary_by_task: dict[str, Counter] = defaultdict(Counter)
    secondary_counts = Counter()
    cases_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for b, s in wr_pairs:
        hit_limit = bool(b["hit_token_limit"])
        nb_pred = b.get("notebook_prediction")
        has_valid_extract = nb_pred is not None and nb_pred != "NOT_FOUND" and str(nb_pred).strip() != ""
        has_boxed = bool(b.get("all_boxed_candidates"))
        if hit_limit:
            cat = "hit_token_limit"
            if b["thinking_closed"]:
                sub = "hit_limit_after_thought_closed"
            elif has_boxed:
                sub = "hit_limit_thought_unclosed_with_boxed_in_thought"
            else:
                sub = "hit_limit_thought_unclosed_no_boxed"
        elif not has_valid_extract:
            cat = "not_truncated_no_valid_answer"
            sub = "not_truncated_no_valid_answer"
        else:
            cat = "not_truncated_wrong_answer"
            sub = "normal_submit_boxed_wrong" if (has_boxed and b["thinking_closed"]) else "not_truncated_fallback_wrong"

        primary_counts[cat] += 1
        primary_by_task[b["problem_type"]][cat] += 1
        secondary_counts[sub] += 1
        if len(cases_by_cat[cat]) < 15:
            tail = (b["raw_generation"] or "")[-360:].replace("\n", "\\n")
            cases_by_cat[cat].append(
                {
                    "order": b["order"],
                    "sample_id": b["sample_id"],
                    "problem_type": b["problem_type"],
                    "source_file": b["source_file"],
                    "reference_answer": b["reference_answer"],
                    "base_tokens": b["generated_tokens"],
                    "base_budget": b["max_new_tokens"],
                    "base_stop_reason": b["stop_reason"],
                    "base_thinking_closed": b["thinking_closed"],
                    "base_notebook_prediction": b["notebook_prediction"],
                    "base_tail_excerpt": tail,
                    "s0_tokens": s["generated_tokens"],
                    "s0_final": (s.get("structural_final_content") or s.get("final_content") or "")[:120],
                    "sub_category": sub,
                }
            )

    selected_cases: dict[str, list[dict[str, Any]]] = {}
    for cat, pool in cases_by_cat.items():
        chosen = []
        seen_tasks = set()
        for item in pool:
            if item["problem_type"] not in seen_tasks:
                chosen.append(item)
                seen_tasks.add(item["problem_type"])
            if len(chosen) == 5:
                break
        for item in pool:
            if len(chosen) == 5:
                break
            if item not in chosen:
                chosen.append(item)
        selected_cases[cat] = chosen

    return {
        "overall": overall,
        "by_task": by_task,
        "equation_subtypes": eq_subtypes,
        "wrong_to_right_total": len(wr_pairs),
        "base_failure_primary": dict(primary_counts),
        "base_failure_primary_by_task": {t: dict(primary_by_task[t]) for t in TASK_ORDER},
        "base_failure_secondary": dict(secondary_counts),
        "representative_cases": selected_cases,
    }


# ---------------------------------------------------------------------------
# Exp 2: Full-text vs Strict Token-ID Final vs Strict RLVR Format
# ---------------------------------------------------------------------------


def run_exp02(base_rows: list[dict[str, Any]], s0_rows: list[dict[str, Any]], tokenizer, parser: Gemma4Parser) -> dict[str, Any]:
    def score_model(rows: list[dict[str, Any]], name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        per_row = []
        a_mismatch = 0
        for r in rows:
            ids = r["generated_ids"]
            budget = r["max_new_tokens"]
            ref = str(r["reference_answer"])
            terminal = ids[-1] if ids and ids[-1] in STOP_REASONS else None
            finish_reason = STOP_REASONS.get(terminal, "length_limit" if len(ids) == budget else "other_stop")

            full_clean = tokenizer.decode(ids, skip_special_tokens=True)
            pred_a = extract_final_answer(full_clean)
            ok_a = verify(ref, pred_a)
            if ok_a != bool(r["notebook_correct"]):
                a_mismatch += 1

            proto = parser.parse_ids(ids, max_new_tokens=budget, finish_reason=finish_reason, sample_id=r["sample_id"])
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

            thought_text = r.get("thinking_content") or ""
            thought_pred = extract_final_answer(thought_text) if thought_text else "NOT_FOUND"
            thought_correct = thought_pred != "NOT_FOUND" and verify(ref, thought_pred)

            b_ok_c_bad_reason = None
            if ok_b and not ok_c:
                b_ok_c_bad_reason = (
                    "numeric_or_case_equiv_diff_string"
                    if proto["strict_final_boxed_answers"]
                    else "format_not_exact_boxed"
                )

            per_row.append(
                {
                    "order": r["order"],
                    "sample_id": r["sample_id"],
                    "problem_type": r["problem_type"],
                    "reference_answer": ref,
                    "generated_tokens": len(ids),
                    "hit_token_limit": finish_reason == "length_limit",
                    "finish_reason": finish_reason,
                    "protocol_status": proto["protocol_status"],
                    "pred_a": pred_a,
                    "ok_a": ok_a,
                    "pred_b": pred_b,
                    "ok_b": ok_b,
                    "ok_c": ok_c,
                    "final_text": final_text,
                    "thought_correct": thought_correct,
                    "b_ok_c_bad_reason": b_ok_c_bad_reason,
                }
            )

        n = len(per_row)
        c_a = sum(x["ok_a"] for x in per_row)
        c_b = sum(x["ok_b"] for x in per_row)
        c_c = sum(x["ok_c"] for x in per_row)
        a1_b0 = [x for x in per_row if x["ok_a"] and not x["ok_b"]]
        a0_b1 = [x for x in per_row if (not x["ok_a"]) and x["ok_b"]]
        b1_c0 = [x for x in per_row if x["ok_b"] and not x["ok_c"]]
        b0_c1 = [x for x in per_row if (not x["ok_b"]) and x["ok_c"]]
        thought_ok_final_wrong = [
            x for x in per_row if x["protocol_status"] == "VALID" and (not x["ok_b"]) and x["thought_correct"]
        ]
        thought_ok_not_submitted = [
            x for x in per_row if x["protocol_status"] != "VALID" and (x["thought_correct"] or x["ok_a"])
        ]
        num_equiv = [x for x in b1_c0 if x["b_ok_c_bad_reason"] == "numeric_or_case_equiv_diff_string"]
        fmt_bad = [x for x in b1_c0 if x["b_ok_c_bad_reason"] == "format_not_exact_boxed"]

        by_task = {}
        for t in TASK_ORDER:
            sub = [x for x in per_row if x["problem_type"] == t]
            tn = len(sub)
            by_task[t] = {
                "n": tn,
                "A": sum(x["ok_a"] for x in sub),
                "A_pct": round(sum(x["ok_a"] for x in sub) / tn * 100.0, 2),
                "B": sum(x["ok_b"] for x in sub),
                "B_pct": round(sum(x["ok_b"] for x in sub) / tn * 100.0, 2),
                "C": sum(x["ok_c"] for x in sub),
                "C_pct": round(sum(x["ok_c"] for x in sub) / tn * 100.0, 2),
            }

        def brief(xs: list[dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
            return [
                {
                    "order": x["order"],
                    "sample_id": x["sample_id"],
                    "problem_type": x["problem_type"],
                    "ref": x["reference_answer"],
                    "pred_a": x["pred_a"],
                    "pred_b": x["pred_b"],
                    "final_text": (x["final_text"] or "")[:120],
                    "protocol_status": x["protocol_status"],
                    "finish_reason": x["finish_reason"],
                    "tokens": x["generated_tokens"],
                }
                for x in xs[:k]
            ]

        ab_boot = paired_bootstrap_diff_ci([int(x["ok_a"]) for x in per_row], [int(x["ok_b"]) for x in per_row])
        bc_boot = paired_bootstrap_diff_ci([int(x["ok_b"]) for x in per_row], [int(x["ok_c"]) for x in per_row])
        return (
            {
                "model": name,
                "n": n,
                "historical_notebook_correct_mismatches": a_mismatch,
                "rubric_A": {"count": c_a, "pct": round(c_a / n * 100.0, 2)},
                "rubric_B": {"count": c_b, "pct": round(c_b / n * 100.0, 2)},
                "rubric_C": {"count": c_c, "pct": round(c_c / n * 100.0, 2)},
                "delta_B_minus_A_pp": round(ab_boot["diff_pp"], 2),
                "delta_B_minus_A_ci95_pp": [round(ab_boot["ci_low_pp"], 2), round(ab_boot["ci_high_pp"], 2)],
                "mcnemar_A_vs_B_p": exact_mcnemar_p(len(a1_b0), len(a0_b1)),
                "delta_C_minus_B_pp": round(bc_boot["diff_pp"], 2),
                "delta_C_minus_B_ci95_pp": [round(bc_boot["ci_low_pp"], 2), round(bc_boot["ci_high_pp"], 2)],
                "mcnemar_B_vs_C_p": exact_mcnemar_p(len(b1_c0), len(b0_c1)),
                "A_right_B_wrong": len(a1_b0),
                "A_wrong_B_right": len(a0_b1),
                "B_right_C_wrong": len(b1_c0),
                "B_wrong_C_right": len(b0_c1),
                "thought_correct_final_wrong": len(thought_ok_final_wrong),
                "thought_correct_not_submitted": len(thought_ok_not_submitted),
                "numeric_or_case_equiv_diff_string": len(num_equiv),
                "right_answer_format_not_exact_boxed": len(fmt_bad),
                "all_hit_token_limit": sum(x["hit_token_limit"] for x in per_row),
                "wrong_and_hit_limit_A": sum((not x["ok_a"]) and x["hit_token_limit"] for x in per_row),
                "wrong_and_hit_limit_B": sum((not x["ok_b"]) and x["hit_token_limit"] for x in per_row),
                "wrong_and_hit_limit_C": sum((not x["ok_c"]) and x["hit_token_limit"] for x in per_row),
                "by_task": by_task,
                "cases": {
                    "A_right_B_wrong": brief(a1_b0, 5),
                    "B_right_C_wrong_num_equiv": brief(num_equiv, 6),
                    "B_right_C_wrong_fmt_bad": brief(fmt_bad, 6),
                },
            },
            per_row,
        )

    base_sum, base_detail = score_model(base_rows, "Base")
    s0_sum, s0_detail = score_model(s0_rows, "S0")
    sft_gains = {}
    for key, label in [("ok_a", "A"), ("ok_b", "B"), ("ok_c", "C")]:
        bv = [int(x[key]) for x in base_detail]
        sv = [int(x[key]) for x in s0_detail]
        wr = sum((not b) and s for b, s in zip(bv, sv))
        rw = sum(b and (not s) for b, s in zip(bv, sv))
        boot = paired_bootstrap_diff_ci(bv, sv)
        sft_gains[label] = {
            "base_pct": round(sum(bv) / len(bv) * 100.0, 2),
            "s0_pct": round(sum(sv) / len(sv) * 100.0, 2),
            "gain_pp": round(boot["diff_pp"], 2),
            "ci95_pp": [round(boot["ci_low_pp"], 2), round(boot["ci_high_pp"], 2)],
            "mcnemar_p": exact_mcnemar_p(wr, rw),
        }
    return {"Base": base_sum, "S0": s0_sum, "sft_gains": sft_gains}


# ---------------------------------------------------------------------------
# Exp 3 (Counterfactual): 50 unit_conversion + 50 numeric24 pairs (200 items)
# ---------------------------------------------------------------------------


def format_gemma4_prompt(tokenizer, user_text: str) -> tuple[str, list[int]]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    return text, ids


def build_counterfactual_dataset(tokenizer) -> list[dict[str, Any]]:
    from gemma_reasoning.solver.numeric.expression_rules import evaluate_numeric_dsl_combo
    from gemma_reasoning.solver.numeric.number_expressions import analyze_numeric_dsl_prompt
    from gemma_reasoning.solver.quantity.quantity_traces import build_unit_conversion_reasoning_details

    rng = random.Random(42)
    items = []

    unit_pairs = 0
    while unit_pairs < 50:
        xs = [round(rng.uniform(8.0, 55.0), rng.choice([1, 2])) for _ in range(4)]
        if len(set(xs)) < 4:
            continue
        k_a = round(rng.uniform(0.45, 3.60), 3)
        k_b = round(rng.uniform(0.45, 3.60), 3)
        if abs(k_a - k_b) / max(k_a, k_b) < 0.25:
            continue

        def make_unit_prompt(k_val: float) -> tuple[str, str]:
            ex_lines = [f"{x} m becomes {round(x * k_val, 2)}" for x in xs[:3]]
            user = (
                "In Alice's Wonderland, a secret unit conversion is applied to measurements. For example:\n"
                + "\n".join(ex_lines)
                + f"\nNow, convert the following measurement: {xs[3]} m\n{FORMAT_INSTRUCTION}"
            )
            ans = f"{round(xs[3] * k_val, 3):.3f}".rstrip("0").rstrip(".")
            return user, ans

        u_a, ans_a = make_unit_prompt(k_a)
        u_b, ans_b = make_unit_prompt(k_b)
        if verify(ans_a, ans_b) or verify(ans_b, ans_a):
            continue
        det_a = build_unit_conversion_reasoning_details(u_a)
        det_b = build_unit_conversion_reasoning_details(u_b)
        if det_a is None or det_b is None:
            continue
        if not (
            math.isclose(float(det_a.prediction), float(ans_a), rel_tol=3e-3, abs_tol=1e-3)
            and math.isclose(float(det_b.prediction), float(ans_b), rel_tol=3e-3, abs_tol=1e-3)
        ):
            continue

        unit_pairs += 1
        pid = f"cf_unit_{unit_pairs:02d}"
        for ver, u_txt, ans, c_ans, k_val, det in [
            ("A", u_a, ans_a, ans_b, k_a, det_a),
            ("B", u_b, ans_b, ans_a, k_b, det_b),
        ]:
            p_txt, p_ids = format_gemma4_prompt(tokenizer, u_txt)
            items.append(
                {
                    "item_id": f"{pid}_{ver}",
                    "pair_id": pid,
                    "version": ver,
                    "problem_type": "unit_conversion",
                    "hidden_rule": f"factor={k_val}",
                    "solver_prediction": det.prediction,
                    "unambiguous_solution_count": 1,
                    "reference_answer": ans,
                    "counterpart_answer": c_ans,
                    "user_content": u_txt,
                    "prompt": p_txt,
                    "input_ids": p_ids,
                    "input_tokens": len(p_ids),
                    "max_new_tokens": 8704 - len(p_ids),
                }
            )

    candidate_rules = [
        ("AB_CD", "add", "raw"),
        ("AB_CD", "add_p1", "raw"),
        ("AB_CD", "add_m1", "raw"),
        ("AB_CD", "sub_lr", "raw"),
        ("AB_CD", "sub_rl", "raw"),
        ("AB_CD", "abs_sub", "raw"),
        ("AB_CD", "mul", "raw"),
        ("AB_CD", "mul_p1", "raw"),
        ("AB_CD", "mul_m1", "raw"),
        ("AB_CD", "concat_lr", "raw"),
        ("AB_CD", "concat_rl", "raw"),
        ("AB_CD", "max_mod_min", "raw"),
        ("BA_DC", "add", "rev"),
        ("BA_DC", "abs_sub", "rev"),
        ("BA_DC", "mul", "rev"),
        ("BA_DC", "add_p1", "rev"),
        ("BA_DC", "sub_lr", "sign_prefix_rev"),
        ("AB_CD", "add", "rev"),
        ("AB_CD", "abs_sub", "rev"),
        ("BA_DC", "add", "raw"),
    ]
    operators = ["+", "-", "*", "/", "|", "\\", "[", "]", ":", "&", "?", "!"]

    eq_pairs = 0
    seen_expr_sets = set()
    while eq_pairs < 50:
        op = rng.choice(operators)
        exprs = []
        used_pairs = set()
        for _ in range(5):
            a = rng.randint(12, 98)
            b = rng.randint(12, 98)
            if a == b or str(a) == str(a)[::-1] or str(b) == str(b)[::-1] or a % 10 == 0 or b % 10 == 0:
                break
            if (a, b) in used_pairs:
                break
            used_pairs.add((a, b))
            exprs.append(f"{a}{op}{b}")
        if len(exprs) != 5:
            continue
        expr_sig = tuple(exprs)
        if expr_sig in seen_expr_sets:
            continue
        r_a, r_b = rng.sample(candidate_rules, 2)

        def render_eq(rule: tuple[str, str, str]) -> tuple[str, str] | None:
            p_name, o_name, f_name = rule
            outs = []
            for e in exprs:
                val = evaluate_numeric_dsl_combo(e, parse_name=p_name, operation_name=o_name, format_name=f_name)
                if val is None:
                    return None
                outs.append(val)
            ex_lines = [f"{e} = {o}" for e, o in zip(exprs[:4], outs[:4], strict=True)]
            user = (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                + "\n".join(ex_lines)
                + f"\nNow, determine the result for: {exprs[4]}\n{FORMAT_INSTRUCTION}"
            )
            return user, outs[4]

        built_a, built_b = render_eq(r_a), render_eq(r_b)
        if built_a is None or built_b is None:
            continue
        u_a, ans_a = built_a
        u_b, ans_b = built_b
        if ans_a == ans_b or verify(ans_a, ans_b) or verify(ans_b, ans_a):
            continue
        an_a = analyze_numeric_dsl_prompt(u_a, answer=None)
        an_b = analyze_numeric_dsl_prompt(u_b, answer=None)
        if {s.query_output for s in an_a.solutions} != {ans_a} or {s.query_output for s in an_b.solutions} != {ans_b}:
            continue

        seen_expr_sets.add(expr_sig)
        eq_pairs += 1
        pid = f"cf_numeq_{eq_pairs:02d}"
        for ver, u_txt, ans, c_ans, rule, an in [
            ("A", u_a, ans_a, ans_b, r_a, an_a),
            ("B", u_b, ans_b, ans_a, r_b, an_b),
        ]:
            p_txt, p_ids = format_gemma4_prompt(tokenizer, u_txt)
            items.append(
                {
                    "item_id": f"{pid}_{ver}",
                    "pair_id": pid,
                    "version": ver,
                    "problem_type": "equation_transformation",
                    "hidden_rule": "|".join(rule),
                    "solver_prediction": ans,
                    "unambiguous_solution_count": len(an.solutions),
                    "reference_answer": ans,
                    "counterpart_answer": c_ans,
                    "user_content": u_txt,
                    "prompt": p_txt,
                    "input_ids": p_ids,
                    "input_tokens": len(p_ids),
                    "max_new_tokens": 8704 - len(p_ids),
                }
            )

    rng.shuffle(items)
    for idx, it in enumerate(items, start=1):
        it["eval_order"] = idx
    assert len(items) == 200
    return items


def score_counterfactual(pred_path: Path, dataset_path: Path) -> dict[str, Any]:
    ds = {r["item_id"]: r for r in load_jsonl(dataset_path)}
    preds = {r["item_id"]: r for r in load_jsonl(pred_path)}
    assert set(ds.keys()) <= set(preds.keys())

    by_pair: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(dict)
    for iid, drow in ds.items():
        by_pair[drow["pair_id"]][drow["version"]] = (drow, preds[iid])

    def summarize_pairs(pair_ids: list[str], label: str) -> dict[str, Any]:
        n = len(pair_ids)
        a_ok = b_ok = both_ok = only_a = only_b = both_wrong = 0
        both_ok_b_rubric = both_ok_c_rubric = 0
        same_valid_ans = 0
        unextractable_items = 0
        adaptive_change_ok = 0
        pair_vec = []
        fail_cases = []

        for pid in pair_ids:
            da, pa = by_pair[pid]["A"]
            db, pb = by_pair[pid]["B"]
            oka, okb = int(bool(pa["ok_a"])), int(bool(pb["ok_a"]))
            pair_vec.append(int(oka and okb))
            a_ok += oka
            b_ok += okb
            both_ok += int(oka and okb)
            only_a += int(oka and not okb)
            only_b += int((not oka) and okb)
            both_wrong += int((not oka) and (not okb))
            both_ok_b_rubric += int(bool(pa["ok_b"]) and bool(pb["ok_b"]))
            both_ok_c_rubric += int(bool(pa["ok_c"]) and bool(pb["ok_c"]))

            pa_val = str(pa.get("pred_a") or "NOT_FOUND")
            pb_val = str(pb.get("pred_a") or "NOT_FOUND")
            valid_a = pa_val != "NOT_FOUND" and pa_val.strip() != ""
            valid_b = pb_val != "NOT_FOUND" and pb_val.strip() != ""
            unextractable_items += int(not valid_a) + int(not valid_b)
            if valid_a and valid_b and (pa_val == pb_val or verify(pa_val, pb_val)):
                same_valid_ans += 1
            if oka and okb and valid_a and valid_b and not verify(pa_val, pb_val):
                adaptive_change_ok += 1

            if not (oka and okb) and len(fail_cases) < 6:
                mode = (
                    "same_answer_ignoring_rule_change"
                    if (valid_a and valid_b and (pa_val == pb_val or verify(pa_val, pb_val)))
                    else "different_answers_wrong_rule_or_calc"
                )
                fail_cases.append(
                    {
                        "pair_id": pid,
                        "task": da["problem_type"],
                        "rule_A": da["hidden_rule"],
                        "ref_A": da["reference_answer"],
                        "pred_A": pa_val,
                        "ok_A": bool(oka),
                        "rule_B": db["hidden_rule"],
                        "ref_B": db["reference_answer"],
                        "pred_B": pb_val,
                        "ok_B": bool(okb),
                        "failure_mode": mode,
                    }
                )

        pair_ci = rate_bootstrap_ci(pair_vec)
        return {
            "group": label,
            "n_pairs": n,
            "n_items": 2 * n,
            "A_acc_cnt": a_ok,
            "A_acc_pct": round(a_ok / n * 100.0, 2),
            "B_acc_cnt": b_ok,
            "B_acc_pct": round(b_ok / n * 100.0, 2),
            "A_vs_B_mcnemar_p": exact_mcnemar_p(only_b, only_a),
            "both_right_pairs": both_ok,
            "paired_acc_A_pct": round(both_ok / n * 100.0, 2),
            "paired_acc_ci95_pct": [round(pair_ci["ci_low_pct"], 2), round(pair_ci["ci_high_pct"], 2)],
            "paired_acc_B_rubric_cnt": both_ok_b_rubric,
            "paired_acc_B_rubric_pct": round(both_ok_b_rubric / n * 100.0, 2),
            "paired_acc_C_rubric_cnt": both_ok_c_rubric,
            "paired_acc_C_rubric_pct": round(both_ok_c_rubric / n * 100.0, 2),
            "only_A_cnt": only_a,
            "only_B_cnt": only_b,
            "both_wrong_cnt": both_wrong,
            "same_valid_answer_pairs": same_valid_ans,
            "same_valid_answer_pct": round(same_valid_ans / n * 100.0, 2),
            "unextractable_items": unextractable_items,
            "unextractable_item_pct": round(unextractable_items / (2 * n) * 100.0, 2),
            "adaptive_correct_change_pairs": adaptive_change_ok,
            "adaptive_correct_change_pct": round(adaptive_change_ok / n * 100.0, 2),
            "failure_cases": fail_cases,
        }

    all_pids = sorted(by_pair.keys())
    unit_pids = [p for p in all_pids if by_pair[p]["A"][0]["problem_type"] == "unit_conversion"]
    eq_pids = [p for p in all_pids if by_pair[p]["A"][0]["problem_type"] == "equation_transformation"]
    return {
        "overall": summarize_pairs(all_pids, "overall"),
        "unit_conversion": summarize_pairs(unit_pids, "unit_conversion"),
        "equation_numeric24": summarize_pairs(eq_pids, "equation_numeric24"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["cpu", "build_datasets", "score_gpu"])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.cmd == "cpu":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
        gemma_parser = Gemma4Parser.from_snapshot(tokenizer, SNAPSHOT)
        base_rows, s0_rows = load_aligned_predictions()
        res = {
            "sft_gain_breakdown": run_exp01(base_rows, s0_rows),
            "scoring_rubric_audit": run_exp02(base_rows, s0_rows, tokenizer, gemma_parser),
        }
        out_path = OUT_DIR / "cpu_analysis.json"
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {out_path}")

    elif args.cmd == "build_datasets":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
        items = build_counterfactual_dataset(tokenizer)
        write_jsonl(OUT_DIR / "counterfactual_dataset.jsonl", items)
        print("Counterfactual dataset built:", len(items))

    elif args.cmd == "score_gpu":
        res = {
            "counterfactual_s0": score_counterfactual(
                OUT_DIR / "counterfactual_s0_predictions.jsonl", OUT_DIR / "counterfactual_dataset.jsonl"
            )
        }
        out_path = OUT_DIR / "gpu_analysis.json"
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

__all__ = [
    "GEN_CONFIG",
    "SNAPSHOT",
    "build_counterfactual_dataset",
    "extract_final_answer",
    "main",
    "run_exp01",
    "run_exp02",
    "score_counterfactual",
    "verify",
]
