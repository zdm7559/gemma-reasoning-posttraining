"""VRAM policy is independent of the frozen data, objective and optimizer."""

import json
import subprocess
from scripts.rlvr.runtime import c, append, now


def read_memory(devices=(0, 1, 2, 3)):
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            ",".join(map(str, devices)),
            "--query-gpu=index,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [tuple(map(int, s.split(","))) for s in raw.splitlines()]
    assert [x[0] for x in rows] == list(devices)
    return [x[1] for x in rows], [x[2] for x in rows]


def pressure(reason):
    return any(
        word in reason.lower()
        for word in (
            "out of memory",
            "outofmemory",
            "cuda oom",
            "memoryerror",
            "free memory on device",
            "insufficient kv cache",
            "no available memory",
            "not enough kv cache",
            "cuda_error_out_of_memory",
            "free_vram_below_reserve",
        )
    )


def lower(cfg):
    # Never raise a smaller user-supplied limit. Keep dtype unchanged.
    for key, values in (
        ("gpu_memory_utilization", (0.88, 0.85)),
        ("max_num_seqs", (56, 48)),
        ("max_num_batched_tokens", (8192,)),
    ):
        for target in values:
            if cfg[key] > target:
                return dict(cfg, **{key: target})
    if not cfg["enforce_eager"]:
        if not cfg.get("compact_graph"):
            return dict(cfg, compact_graph=True)
        return dict(cfg, enforce_eager=True)
    for n in (40, 32, 24, 16, 8):
        if cfg["max_num_seqs"] > n:
            return dict(cfg, max_num_seqs=n)
    raise MemoryError("Exhausted safe engine settings")


class Guard:
    def __init__(self, root, phase, warning, reserve, record=True, devices=(0, 1, 2, 3)):
        self.record = record
        self.root = root
        self.phase = phase
        self.warning = warning
        self.reserve = reserve
        self.devices = devices
        self.peak = [0] * len(devices)
        self.low = [99999] * len(devices)
        self.warned = set()

    def check(self, used, free):
        record = dict(time=now(), phase=self.phase, used_mib=used, free_mib=free)
        self.peak = list(map(max, used, self.peak))
        self.low = list(map(min, free, self.low))
        warn = {self.devices[i] for i, u in enumerate(used) if u > self.warning}
        if self.record and warn - self.warned:
            c.log("VRAM warning, continue", record)
            append(self.root / "logs/memory_events.jsonl", dict(record, event="warning", gpus=sorted(warn)))
        self.warned = warn
        if min(free) < self.reserve:
            if self.record:
                append(self.root / "logs/memory_events.jsonl", dict(record, event="degrade"))
            raise MemoryError(f"free_vram_below_reserve {self.reserve} MiB: {record}")

    def finish(self, cfg):
        append(
            self.root / "logs/memory_events.jsonl",
            dict(
                phase=self.phase,
                event="peak",
                devices=self.devices,
                time=now(),
                peak_mib=self.peak,
                min_free_mib=self.low,
                engine=cfg,
            ),
        )


def restore(root, cfg, a):
    """One-time transition from the previous used-memory hard stop."""
    path = root / "logs/fallback.jsonl"
    if not a.cuda_graph or not cfg["enforce_eager"] or not path.exists():
        return cfg
    events = [json.loads(line) for line in path.read_text().splitlines()]
    last = events[-1] if events else {}
    if "MemoryError: rollout VRAM" not in last.get("reason", "") or last.get("next") != cfg:
        return cfg
    updated = dict(cfg, enforce_eager=False)
    c.write(root / "configs/effective.json", updated)
    append(
        path,
        dict(
            phase="resume",
            reason="replace old 23 GiB hard stop with free-memory reserve",
            attempt=cfg,
            next=updated,
        ),
    )
    return updated

__all__ = [
    "Guard",
    "lower",
    "pressure",
    "read_memory",
    "restore",
]
