"""Offline CPU analysis for RLVR supplementary verification experiments.

Covers:
  - Offline advantage-reversal, std-normalization, and truncation-filter verification
    on Exp4's actually chosen training groups (Rounds 1-20 & 1-40), verified to
    0.000000 discrepancy against logs/steps.jsonl.
  - Granular truncation-reason & Token-ID protocol audit across all 8 dev_256 models.
"""

from __future__ import annotations

import gzip
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.rlvr.training.objective import masses, targets
from scripts.sft.verifier import Gemma4Parser, STOP_REASONS

RLVR_ROOT = REPO_ROOT / "outputs/rl/v3"
RUNS_ROOT = RLVR_ROOT / "runs"
BANK_ROOT = RLVR_ROOT / "bank"
OUT_DIR = RUNS_ROOT / "supplementary"
SNAPSHOT = Path(
    os.environ.get(
        "GEMMA_MODEL_SNAPSHOT",
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots/"
        "43c9d014b231474fa7212dbb48a762566c2b255d",
    )
)

DEV_MODELS = [
    ("S0", RUNS_ROOT / "baseline_s0/evaluations/policy-000/dev"),
    ("Exp1 (3e-6, none)", RUNS_ROOT / "exp1_3e-6/evaluations/policy-020/dev"),
    ("Exp2 (filter)", RUNS_ROOT / "exp2_filter/evaluations/policy-020/dev"),
    ("Exp2 (Soft=1.0, G=4)", RUNS_ROOT / "exp2_soft/evaluations/policy-020/dev"),
    ("Exp3 (Soft=1.0, G=8)", RUNS_ROOT / "exp3_g8/evaluations/policy-020/dev"),
    ("Exp4 (Soft=0.5, R20)", RUNS_ROOT / "exp4_soft05_g4_40r/evaluations/policy-020/dev"),
    ("Exp4 (Soft=0.5, R30)", RUNS_ROOT / "exp4_soft05_g4_40r/evaluations/policy-030/dev"),
    ("Exp4 (Soft=0.5, R40)", RUNS_ROOT / "exp4_soft05_g4_40r/evaluations/policy-040/dev"),
]


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def read_gz_records(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            env = json.loads(line)
            out[env["filename"]] = env["record"]
    return out


def group_bootstrap_rate_ci(
    group_numer: list[float], group_denom: list[float], n_boot: int = 10000, seed: int = 42
) -> dict[str, float]:
    num = np.asarray(group_numer, dtype=np.float64)
    den = np.asarray(group_denom, dtype=np.float64)
    n = len(num)
    obs = float(num.sum() / den.sum() * 100.0) if den.sum() > 0 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    s_num = num[idx].sum(axis=1)
    s_den = den[idx].sum(axis=1)
    valid = s_den > 0
    rates = np.where(valid, s_num / np.where(valid, s_den, 1.0) * 100.0, 0.0)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return {"rate_pct": round(obs, 2), "ci_low_pct": round(float(lo), 2), "ci_high_pct": round(float(hi), 2)}


def run_reward_and_advantage_audit() -> dict[str, Any]:
    exp4_root = RUNS_ROOT / "exp4_soft05_g4_40r"
    train_bank = read_json(BANK_ROOT / "train.json")
    steps_log = [json.loads(ln) for ln in (exp4_root / "logs/steps.jsonl").read_text().splitlines() if ln.strip()]

    rounds_groups: list[dict[str, Any]] = []
    verification_diffs = []

    for r_idx in range(1, 41):
        r_dir = exp4_root / f"rollouts/round-{r_idx:03d}"
        summary = read_json(r_dir / "summary.json")
        meta = read_json(r_dir / "queue.json")["meta"]
        cursor = meta["cursor"]
        chosen = summary["chosen"]
        assert len(chosen) == 16 and meta["group"] == 4
        recs = read_gz_records(r_dir / "rollouts.jsonl.gz")

        round_group_list = []
        for rel_i in chosen:
            row = train_bank[cursor + rel_i]
            grp = []
            for slot in range(4):
                fn = f"{row['order']}-{slot}.json"
                rec = recs[fn]
                assert rec["key"]["sample_id"] == row["sample_id"]
                grp.append(
                    {
                        "round": r_idx,
                        "sample_id": row["sample_id"],
                        "slot": slot,
                        "ids": rec["ids"],
                        "length": rec["length"],
                        "budget": row["max_new_tokens"],
                        "finish_reason": rec["finish_reason"],
                        "reward": int(rec["reward"]),
                        "truncated": bool(rec["truncated"]),
                    }
                )
            n_correct = sum(x["reward"] for x in grp)
            assert 0 < n_correct < 4
            round_group_list.append(
                {
                    "round": r_idx,
                    "sample_id": row["sample_id"],
                    "budget": row["max_new_tokens"],
                    "n_correct": n_correct,
                    "items": grp,
                }
            )

        a_verify = SimpleNamespace(
            overlong_mode="soft",
            overlong_buffer_len=2048,
            overlong_penalty_factor=0.5,
            advantage_norm="none",
        )
        check_items = []
        for g in round_group_list:
            copied = [dict(x) for x in g["items"]]
            targets(copied, g["budget"], a_verify)
            check_items.extend(copied)
        m = masses(check_items)
        round_steps = [s for s in steps_log if s["round"] == r_idx]
        assert sum(x["length"] for x in check_items) == sum(s["global_valid_tokens"] for s in round_steps)
        verification_diffs.append(
            {
                "round": r_idx,
                "pos_err": abs(m["pos_adv_token_mass"] - sum(s["pos_adv_token_mass"] for s in round_steps)),
                "neg_err": abs(m["neg_adv_token_mass"] - sum(s["neg_adv_token_mass"] for s in round_steps)),
            }
        )
        rounds_groups.extend(round_group_list)

    def analyze_window(groups: list[dict[str, Any]], window_name: str) -> dict[str, Any]:
        penalty_results = {}
        for pen in (0.0, 0.5, 1.0):
            mode = "none" if pen == 0.0 else "soft"
            a = SimpleNamespace(
                overlong_mode=mode,
                overlong_buffer_len=2048,
                overlong_penalty_factor=pen,
                advantage_norm="none",
            )
            all_items = []
            g_c_neg_num, g_c_den, g_w_pos_num, g_w_den = [], [], [], []
            by_k = {1: [], 2: [], 3: []}
            by_round: dict[int, list[dict[str, Any]]] = defaultdict(list)

            for g in groups:
                copied = [dict(x) for x in g["items"]]
                targets(copied, g["budget"], a)
                all_items.extend(copied)
                by_k[g["n_correct"]].extend(copied)
                by_round[g["round"]].extend(copied)
                c_in_g = [x for x in copied if x["reward"] == 1]
                w_in_g = [x for x in copied if x["reward"] == 0]
                g_c_neg_num.append(sum(1 for x in c_in_g if x["adv"] < -1e-12))
                g_c_den.append(len(c_in_g))
                g_w_pos_num.append(sum(1 for x in w_in_g if x["adv"] > 1e-12))
                g_w_den.append(len(w_in_g))

            def summarize_items(xs: list[dict[str, Any]]) -> dict[str, Any]:
                cor = [x for x in xs if x["reward"] == 1]
                wrg = [x for x in xs if x["reward"] == 0]
                c_neg = [x for x in cor if x["adv"] < -1e-12]
                c_zero = [x for x in cor if abs(x["adv"]) <= 1e-12]
                w_pos = [x for x in wrg if x["adv"] > 1e-12]
                w_zero = [x for x in wrg if abs(x["adv"]) <= 1e-12]
                cor_toks = sum(x["length"] for x in cor)
                c_neg_toks = sum(x["length"] for x in c_neg)
                wrg_toks = sum(x["length"] for x in wrg)
                w_pos_toks = sum(x["length"] for x in w_pos)
                m = masses(xs)
                c_advs = np.asarray([x["adv"] for x in cor], dtype=np.float64) if cor else np.asarray([0.0])
                w_advs = np.asarray([x["adv"] for x in wrg], dtype=np.float64) if wrg else np.asarray([0.0])
                return {
                    "total_responses": len(xs),
                    "correct_count": len(cor),
                    "wrong_count": len(wrg),
                    "correct_neg_adv_cnt": len(c_neg),
                    "correct_neg_adv_pct": round(len(c_neg) / len(cor) * 100.0, 2) if cor else 0.0,
                    "correct_zero_adv_cnt": len(c_zero),
                    "wrong_pos_adv_cnt": len(w_pos),
                    "wrong_pos_adv_pct": round(len(w_pos) / len(wrg) * 100.0, 2) if wrg else 0.0,
                    "wrong_zero_adv_cnt": len(w_zero),
                    "correct_neg_adv_tokens": c_neg_toks,
                    "correct_neg_adv_token_share_pct": round(c_neg_toks / cor_toks * 100.0, 2) if cor_toks else 0.0,
                    "wrong_pos_adv_tokens": w_pos_toks,
                    "wrong_pos_adv_token_share_pct": round(w_pos_toks / wrg_toks * 100.0, 2) if wrg_toks else 0.0,
                    "neg_pos_mass_ratio": round(m["neg_pos_mass_ratio"], 4) if m["neg_pos_mass_ratio"] is not None else None,
                    "correct_adv_stats": {
                        "mean": round(float(c_advs.mean()), 4),
                        "p10": round(float(np.percentile(c_advs, 10)), 4),
                        "p90": round(float(np.percentile(c_advs, 90)), 4),
                    },
                    "wrong_adv_stats": {
                        "mean": round(float(w_advs.mean()), 4),
                        "p10": round(float(np.percentile(w_advs, 10)), 4),
                        "p90": round(float(np.percentile(w_advs, 90)), 4),
                    },
                }

            buckets = [("<0.50", 0.0, 0.50), ("0.50-0.75", 0.50, 0.75), ("0.75-0.85", 0.75, 0.85), ("0.85-0.95", 0.85, 0.95), (">=0.95", 0.95, 1.01)]
            by_bucket = {}
            for bname, lo, hi in buckets:
                bxs = [x for x in all_items if lo <= x["length"] / x["budget"] < hi]
                cor = [x for x in bxs if x["reward"] == 1]
                wrg = [x for x in bxs if x["reward"] == 0]
                by_bucket[bname] = {
                    "n": len(bxs),
                    "correct_n": len(cor),
                    "correct_neg_cnt": sum(1 for x in cor if x["adv"] < -1e-12),
                    "wrong_n": len(wrg),
                    "wrong_pos_cnt": sum(1 for x in wrg if x["adv"] > 1e-12),
                }

            penalty_results[f"penalty_{pen:.1f}"] = {
                "overall": summarize_items(all_items),
                "correct_neg_adv_group_boot_ci95": group_bootstrap_rate_ci(g_c_neg_num, g_c_den),
                "wrong_pos_adv_group_boot_ci95": group_bootstrap_rate_ci(g_w_pos_num, g_w_den),
                "by_group_correctness": {f"{k}/4": summarize_items(by_k[k]) for k in (1, 2, 3)},
                "by_length_budget_bucket": by_bucket,
            }

        std_ablation = {}
        for pen in (0.0, 0.5, 1.0):
            mode = "none" if pen == 0.0 else "soft"
            a_none = SimpleNamespace(overlong_mode=mode, overlong_buffer_len=2048, overlong_penalty_factor=pen, advantage_norm="none")
            a_std = SimpleNamespace(overlong_mode=mode, overlong_buffer_len=2048, overlong_penalty_factor=pen, advantage_norm="pstdev")
            items_none, items_std, group_amps = [], [], []
            group_amps_by_k: dict[int, list[float]] = {1: [], 2: [], 3: []}
            sign_match = total_resp = 0

            for g in groups:
                c0 = [dict(x) for x in g["items"]]
                c1 = [dict(x) for x in g["items"]]
                targets(c0, g["budget"], a_none)
                targets(c1, g["budget"], a_std)
                sd = statistics.pstdev([x["shaped_reward"] for x in c0])
                amp = (1.0 / sd) if sd > 0 else 1.0
                group_amps.append(amp)
                group_amps_by_k[g["n_correct"]].append(amp)
                for x0, x1 in zip(c0, c1, strict=True):
                    total_resp += 1
                    s0_sign = 1 if x0["adv"] > 1e-12 else (-1 if x0["adv"] < -1e-12 else 0)
                    s1_sign = 1 if x1["adv"] > 1e-12 else (-1 if x1["adv"] < -1e-12 else 0)
                    if s0_sign == s1_sign:
                        sign_match += 1
                items_none.extend(c0)
                items_std.extend(c1)

            m0, m1 = masses(items_none), masses(items_std)
            amps_arr = np.asarray(group_amps, dtype=np.float64)
            std_ablation[f"penalty_{pen:.1f}"] = {
                "sign_preservation_pct": round(sign_match / total_resp * 100.0, 2),
                "A_none": {
                    "mean_abs_adv": round(statistics.mean(abs(x["adv"]) for x in items_none), 4),
                    "max_abs_adv": round(max(abs(x["adv"]) for x in items_none), 4),
                    "neg_pos_mass_ratio": round(m0["neg_pos_mass_ratio"], 4),
                },
                "B_pstdev": {
                    "mean_abs_adv": round(statistics.mean(abs(x["adv"]) for x in items_std), 4),
                    "max_abs_adv": round(max(abs(x["adv"]) for x in items_std), 4),
                    "neg_pos_mass_ratio": round(m1["neg_pos_mass_ratio"], 4),
                },
                "group_amp_stats": {
                    "mean": round(float(amps_arr.mean()), 3),
                    "median": round(float(np.median(amps_arr)), 3),
                    "p95": round(float(np.percentile(amps_arr, 95)), 3),
                    "max": round(float(amps_arr.max()), 3),
                    "by_k_mean": {f"{k}/4": round(statistics.mean(v), 3) for k, v in group_amps_by_k.items() if v},
                },
            }

        filter_cmp = {}
        for label, mode, pen in [
            ("none_no_filter", "none", 0.0),
            ("truncation_filter", "filter", 0.0),
            ("soft_0.5", "soft", 0.5),
            ("soft_1.0", "soft", 1.0),
        ]:
            a = SimpleNamespace(overlong_mode=mode, overlong_buffer_len=2048, overlong_penalty_factor=pen, advantage_norm="none")
            flat = []
            no_neg_feedback_groups = 0
            for g in groups:
                copied = [dict(x) for x in g["items"]]
                targets(copied, g["budget"], a)
                flat.extend(copied)
                if not any(x["loss_mask"] and x["adv"] < -1e-12 for x in copied):
                    no_neg_feedback_groups += 1
            m = masses(flat)
            total_toks = sum(x["length"] for x in flat)
            filter_cmp[label] = {
                "retained_responses": len(flat) - m["truncated_filtered_count"],
                "filtered_responses": m["truncated_filtered_count"],
                "retained_tokens": total_toks - m["filtered_tokens"],
                "filtered_token_pct": round(m["filtered_token_frac"] * 100.0, 2),
                "pos_adv_token_mass": round(m["pos_adv_token_mass"], 2),
                "neg_adv_token_mass": round(m["neg_adv_token_mass"], 2),
                "neg_pos_mass_ratio": round(m["neg_pos_mass_ratio"], 4),
                "groups_with_zero_neg_feedback": no_neg_feedback_groups,
                "groups_with_zero_neg_feedback_pct": round(no_neg_feedback_groups / len(groups) * 100.0, 2),
            }

        return {
            "window": window_name,
            "n_groups": len(groups),
            "n_responses": len(groups) * 4,
            "group_correctness_counts": dict(Counter(f"{g['n_correct']}/4" for g in groups)),
            "penalty_recomputation": penalty_results,
            "std_norm_ablation": std_ablation,
            "truncation_filter_ablation": filter_cmp,
        }

    return {
        "steps_log_verification": {
            "rounds_checked": 40,
            "max_abs_pos_mass_diff": max(d["pos_err"] for d in verification_diffs),
            "max_abs_neg_mass_diff": max(d["neg_err"] for d in verification_diffs),
        },
        "rounds_1_20": analyze_window([g for g in rounds_groups if g["round"] <= 20], "rounds_1_20"),
        "rounds_1_40": analyze_window(rounds_groups, "rounds_1_40"),
    }


def run_truncation_reason_audit(parser: Gemma4Parser) -> dict[str, Any]:
    dev_bank = read_json(BANK_ROOT / "dev_256.json")
    assert len(dev_bank) == 256
    bank_by_key = {(r["sample_id"], r["input_sha256"]): r for r in dev_bank}
    ordered_keys = [(r["sample_id"], r["input_sha256"]) for r in dev_bank]

    models_out = []
    for label, folder in DEV_MODELS:
        recs = {
            (r["key"]["sample_id"], r["key"]["input_sha256"]): r
            for r in read_gz_records(folder / "predictions.jsonl.gz").values()
        }
        assert len(recs) == 256
        c_len = c_other = c_norm = orig_trunc = 0
        ind = Counter()
        lengths, budgets, ratios = [], [], []
        for k in ordered_keys:
            rec = recs[k]
            row = bank_by_key[k]
            ids = rec["ids"]
            budget = row["max_new_tokens"]
            fr_engine = rec.get("finish_reason")
            term = ids[-1] if ids else None
            orig_trunc += int(bool(rec["truncated"]))

            if fr_engine == "length":
                c_len += 1
            elif term != 106:
                c_other += 1
            else:
                c_norm += 1

            fr_parse = STOP_REASONS.get(term, "length_limit" if len(ids) == budget else "other_stop")
            parsed = parser.parse_ids(ids, max_new_tokens=budget, finish_reason=fr_parse, sample_id=row["sample_id"])
            events = parsed["state_transitions"]
            thought_opened = any(e["event"] == "thought_open" for e in events)
            thought_closed = bool(parsed["thinking_closed"])
            entered_final = any(e["to"] == "FINAL" for e in events)
            dup_tags = any(err.startswith("unexpected_channel_control") for err in parsed["protocol_errors"])
            valid_proto = parsed["protocol_status"] == "VALID"
            strict_fmt = valid_proto and len(parsed["strict_final_boxed_answers"]) == 1

            ind["thought_opened"] += int(thought_opened)
            ind["thought_closed"] += int(thought_closed)
            ind["thought_unclosed"] += int(not thought_closed)
            ind["entered_final"] += int(entered_final)
            ind["duplicate_channel_tags"] += int(dup_tags)
            ind["strict_format_ok"] += int(strict_fmt)
            ind["final_format_fail_among_normal_end"] += int(term == 106 and fr_engine != "length" and not strict_fmt)
            ind["normal_submit_wrong"] += int(valid_proto and term == 106 and strict_fmt and not rec["reward"])
            lengths.append(len(ids))
            budgets.append(budget)
            ratios.append(len(ids) / budget)

        assert c_len + c_other + c_norm == 256
        models_out.append(
            {
                "model": label,
                "n": 256,
                "original_project_trunc_cnt": orig_trunc,
                "original_project_trunc_pct": round(orig_trunc / 256 * 100.0, 2),
                "class1_engine_length_cnt": c_len,
                "class1_engine_length_pct": round(c_len / 256 * 100.0, 2),
                "class2_non_length_missing_106_cnt": c_other,
                "class3_normal_turn_end_cnt": c_norm,
                "class3_normal_turn_end_pct": round(c_norm / 256 * 100.0, 2),
                "thought_opened_cnt": ind["thought_opened"],
                "thought_closed_cnt": ind["thought_closed"],
                "thought_unclosed_cnt": ind["thought_unclosed"],
                "entered_final_cnt": ind["entered_final"],
                "duplicate_channel_tags_cnt": ind["duplicate_channel_tags"],
                "strict_format_ok_cnt": ind["strict_format_ok"],
                "final_format_fail_cnt": ind["final_format_fail_among_normal_end"],
                "normal_submit_wrong_cnt": ind["normal_submit_wrong"],
                "mean_length": round(statistics.mean(lengths), 1),
                "mean_budget": round(statistics.mean(budgets), 1),
                "mean_length_budget_ratio": round(statistics.mean(ratios), 4),
            }
        )
    return {"models": models_out}


def main() -> None:
    from transformers import AutoTokenizer

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    parser = Gemma4Parser.from_snapshot(tokenizer, SNAPSHOT)

    out = {
        "reward_and_advantage_audit": run_reward_and_advantage_audit(),
        "truncation_reason_audit": run_truncation_reason_audit(parser),
    }
    out_path = OUT_DIR / "rlvr_analysis.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

__all__ = [
    "SNAPSHOT",
    "main",
    "run_reward_and_advantage_audit",
    "run_truncation_reason_audit",
]
