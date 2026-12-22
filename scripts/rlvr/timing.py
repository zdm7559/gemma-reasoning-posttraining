"""Use a common host clock across processes, not summed rank durations."""

import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

now = time.monotonic


def append(path, record):
    data = (json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n").encode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("ab", buffering=0) as f:
        assert f.write(data) == len(data)
        os.fsync(f.fileno())


@contextmanager
def timed(metrics, key, sync=None):
    if sync:
        sync()
    start = now()
    try:
        yield
    finally:
        if sync:
            sync()
        metrics[key] = metrics.get(key, 0.0) + now() - start
        print(key, metrics[key], flush=True)


class EngineStats:
    def __init__(self, engine, started):
        self.start = started
        self.ready = now()
        self.last = self.ready
        self.tokens = self.preempted = self.peak = self.steps = self.running = 0
        self.cache_usage = self.max_cache = 0.0
        self.swap = None
        manager = engine.logger_manager
        original = manager.record

        def record(*args, **kw):
            sched = kw["scheduler_stats"]
            it = kw.get("iteration_stats")
            self.running += sched.num_running_reqs
            self.steps += 1
            self.cache_usage = sched.kv_cache_usage
            self.max_cache = max(self.max_cache, self.cache_usage)
            self.peak = max(self.peak, sched.num_running_reqs)
            if hasattr(sched, "num_swapped_reqs"):
                self.swap = max(self.swap or 0, sched.num_swapped_reqs)
            if it:
                self.tokens += it.num_generation_tokens
                self.preempted += it.num_preempted_reqs
            if sched.num_running_reqs or it:
                self.last = now()
            return original(*args, **kw)

        manager.record = record

    def summary(self):
        return dict(
            start=self.start,
            ready=self.ready,
            last=self.last,
            end=now(),
            vllm_init_or_wake_sec=self.ready - self.start,
            rollout_prefill_and_decode_sec=self.last - self.ready,
            tokens=self.tokens,
            running_seqs_mean=self.running / max(1, self.steps),
            running_seqs_peak=self.peak,
            preempted_seqs=self.preempted,
            swapped_seqs=self.swap,
            kv_cache_peak=self.max_cache,
        )


def monitor(folder, devices="0,1,2,3"):
    dest = folder / "logs/gpu.jsonl"
    cmd = [
        "nvidia-smi",
        "-i",
        devices,
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
        "-lms",
        "500",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:
            gpu, mem, util = map(int, line.split(","))
            append(dest, [now(), gpu, mem, util])
    finally:
        proc.terminate()
        proc.wait()


def aggregate(cards):
    last = max(c["last"] for c in cards)
    delta = last - min(c["ready"] for c in cards)
    result = dict(
        cards=cards,
        vllm_init_or_wake_sec=max(c["vllm_init_or_wake_sec"] for c in cards),
        rollout_prefill_and_decode_sec=delta,
        rollout_tail_idle_sec=last - min(c["last"] for c in cards),
        tokens_per_sec=sum(c["tokens"] for c in cards) / max(delta, 1e-9),
    )
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    import sys

    monitor(Path(sys.argv[1]), *sys.argv[2:])

__all__ = [
    "EngineStats",
    "aggregate",
    "append",
    "monitor",
    "now",
    "timed",
]
