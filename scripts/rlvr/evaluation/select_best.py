"""Rank completed dev runs by accuracy, errors, answer length, LR and mode priority."""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


from scripts.rlvr.bank import RUNS, read
import sys


MODE_PRIORITY = {"none": 0, "soft": 1, "filter": 2}


def best(which):
    options = []
    if which == "exp1":
        candidates = {lr: f"exp1_{lr}" for lr in ("3e-6", "5e-6", "1e-5")}
    elif which == "exp2":
        lr = best("exp1")
        candidates = {"none": f"exp1_{lr}", "filter": "exp2_filter", "soft": "exp2_soft"}
    else:
        raise ValueError(which)
    for label, directory in candidates.items():
        root = RUNS / directory
        ck = read(root / "checkpoints/policy-020/checkpoint.json")
        cfg = read(root / "configs/config.json")
        assert cfg["rounds"] == 20 and ck["updates"] == 80
        if which == "exp2":
            assert cfg["lr"] == float(lr) and cfg["overlong_mode"] == label, directory
        assert read(root / "logs/status.json")["phase"] == "complete"
        dev = read(root / "evaluations/policy-020/summary.json")["dev_256"]
        assert dev["n"] == 256
        key = (
            -dev["correct_count"],
            dev["non_truncated_wrong_count"],
            dev["correct_mean_length"] or float("inf"),
            cfg["lr"],
            MODE_PRIORITY[cfg["overlong_mode"]],
        )
        options.append((key, label))
    return min(options, key=lambda entry: entry[0])[1]


if __name__ == "__main__":
    print(best(sys.argv[1]))

__all__ = [
    "MODE_PRIORITY",
    "best",
]
