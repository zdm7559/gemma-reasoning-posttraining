"""Evaluation metrics, paired-output comparison and FP8 drift checks.

``dev_metrics`` separates correct, truncated and non-truncated wrong answers;
``compare`` reports how often a policy changed its output and at which first
token; ``drift`` turns TIS calibration diagnostics into a fallback decision.
"""

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import statistics
from scripts.rlvr.runtime import read
from scripts.rlvr.sampling.queueing import ordered, records


def drift(ref, new, a):
    """Trigger fallback from FP8 to auto KV if clip fraction, mean |delta logp|, or P99 exceeds thresholds."""
    return (
        new["tis_clamped_frac"] > a.tis_drift_limit
        or new["tis_abs_delta_mean"] > max(0.02, 2 * ref["tis_abs_delta_mean"])
        or new["tis_abs_delta_p99"] > max(0.10, 2 * ref["tis_abs_delta_p99"])
    )


def load(folder):
    meta = read(folder / "queue.json")["meta"]
    rows = ordered(meta)
    return records(folder, rows, meta, range(len(rows)))


def dev_metrics(items):
    ok = [x for x in items if x["reward"]]
    bad = [x for x in items if not x["reward"]]
    cut = sum(x["truncated"] for x in bad)

    def avg(xs):
        return statistics.mean(x["length"] for x in xs) if xs else None

    return dict(
        n=len(items),
        correct_count=len(ok),
        truncated_fail_count=cut,
        non_truncated_wrong_count=len(bad) - cut,
        correct_mean_length=avg(ok),
        wrong_mean_length=avg(bad),
    )


def compare(before, after):
    assert len(before) == len(after)
    diff = []
    for x, y in zip(before, after, strict=True):
        assert x["key"]["input_sha256"] == y["key"]["input_sha256"]
        a, b = x["ids"], y["ids"]
        if a != b:
            diff.append(next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), min(len(a), len(b))))
    return dict(
        changed_output_ratio=len(diff) / len(after),
        first_divergent_token_idx=statistics.mean(diff) if diff else None,
    )


def probe_metrics(folder):
    info = read(folder / "summary.json")
    assert info["completed"] == 32
    return dict(
        read(folder / "entropy.json"),
        pass_at_4=1 - info["histogram"][0] / 32,
        mixed_rate=sum(info["histogram"][1:4]) / 32,
        truncated=info["truncated"],
    )

__all__ = [
    "compare",
    "dev_metrics",
    "drift",
    "load",
    "probe_metrics",
]
