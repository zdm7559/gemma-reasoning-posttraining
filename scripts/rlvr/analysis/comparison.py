"""Offline comparison keyed by monotonic engine timestamps, without mixing attempts."""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import re
import time
from datetime import datetime
from scripts.rlvr.bank import read


def kv(root, rank, ready):
    import zipfile
    archived = root / "logs/workers.zip"
    if archived.exists():
        with zipfile.ZipFile(archived) as pack:
            key = next(k for k in pack.namelist() if k.endswith(f"/gpu{rank}.log"))
            log = pack.read(key).decode(errors="replace")
    else:
        # Shared stdout is not a reliable source for per-device capacity.
        return None
    matches = re.findall(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d).*?GPU KV cache size: ([0-9,]+) tokens", log)
    wall = ready + time.time() - time.monotonic()
    candidates = [
        int(k.replace(",", ""))
        for t, k in matches
        if -2
        < wall
        - datetime.strptime(
            str(datetime.fromtimestamp(wall).year) + "-" + t, "%Y-%m-%d %H:%M:%S"
        ).timestamp()
        < 120
    ]
    return candidates[-1] if candidates else None


def row(root, profile, info, samples, util):
    folder = profile.parent
    if root == folder:
        folder = root / "rollouts/round-001"
        label = "BF16+Eager"
    else:
        cfg = read(folder / "queue.json")["meta"]["engine"]
        label = cfg["kv_cache_dtype"] + (" + Eager" if cfg["enforce_eager"] else " + Graph")
        label += f" ({cfg['gpu_memory_utilization']}, {cfg['max_num_seqs']})"
    t0 = min(r["ready"] for r in info["cards"])
    t1 = max(r["last"] for r in info["cards"])
    start = min(r["start"] for r in info["cards"])
    peaks = [max(m for t, r, m, _ in samples if start <= t <= t1 and r == i) for i in sorted({i for _, i, _, _ in samples})]
    capacity = [kv(root, i, r["ready"]) for i, r in enumerate(info["cards"])]
    preempt = sum(r["preempted_seqs"] for r in info["cards"])
    p = folder / "tis.json"
    tis = read(p) if p.exists() else {}
    return [
        label,
        info["tokens_per_sec"],
        util,
        peaks,
        capacity,
        preempt,
        t1 - t0,
        t1 - start,
        *[tis.get(k) for k in ("tis_abs_delta_mean", "tis_abs_delta_p99", "tis_clamped_frac")],
    ]
