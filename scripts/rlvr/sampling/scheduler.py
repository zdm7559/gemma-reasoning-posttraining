"""Coordinator for vLLM sampling workers and evaluation pools.

The coordinator owns the queue; workers own one physical GPU each and hold a
per-question lock from before the identity check until the last slot is written.
On any OOM or engine error, ``fallback`` walks a conservative ladder (memory
utilization, sequence budget, batched tokens, graph mode, eager mode, then KV
dtype) instead of retrying the same allocation.  This is the mechanism behind
the "safe release / reload / drift fallback" behaviour described in the README.
"""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import json
import os
import signal
import subprocess
import traceback
from multiprocessing import Pipe
from multiprocessing.connection import wait
from scripts.rlvr.runtime import c, HERE, TRAIN_IDS, env_for, ready, append, now
from scripts.rlvr.sampling.queueing import Coordinator, plan, policy
from scripts.rlvr.timing import aggregate
from scripts.rlvr.protection import Guard, read_memory, lower, pressure


def config(a, safe=False):
    """Build the frozen engine configuration from parsed CLI options."""
    return dict(
        kv_cache_dtype="auto" if safe else a.vllm_kv_cache_dtype,
        max_num_seqs=40 if safe else a.max_num_seqs,
        max_num_batched_tokens=8192 if safe else a.max_num_batched_tokens,
        gpu_memory_utilization=0.90 if safe else a.gpu_memory_utilization,
        enforce_eager=safe or not a.cuda_graph,
        enable_prefix_caching=safe or a.prefix_caching,
        enable_chunked_prefill=safe or a.chunked_prefill,
        enable_sleep_mode=not safe and a.vllm_keep_alive,
        group_requests=not safe and a.group_requests,
        adaptive=not safe and a.adaptive_seqs,
        limit_mib=a.gpu_limit_mib,
        **({"compact_graph": True} if a.compact_graph else {}),
    )


def graph_cap(cfg, cap):
    """Return a distinct engine identity for the matched compact capture sizes."""
    if cap not in (48, 52, 56, 60, 64) or not cfg.get("compact_graph"):
        raise ValueError("Expected compact graph with a measured sequence cap")
    result = dict(cfg, max_num_seqs=cap)
    result.pop("compact_graph_56", None)
    result.pop("compact_graph_extra", None)
    if cap == 56:
        result["compact_graph_56"] = True
    elif cap > 48:
        result["compact_graph_extra"] = [n for n in (56, 64) if n < cap] + [cap]
    return result


def sampling_config(root, cfg, step):
    """Apply the optional rollout schedule only until the first safety fallback."""
    path = root / "sampling_cap.json"
    if not path.exists() or (root / "logs/fallback.jsonl").exists():
        return cfg
    schedule = c.read(path)
    if step + 1 < schedule["from_round"] or cfg["enforce_eager"] or cfg["kv_cache_dtype"] != "fp8":
        return cfg
    return graph_cap(cfg, schedule["max_num_seqs"])


def initial_quota(q, cfg, count=4):
    """Distribute the initial balanced-evaluation wave across cards."""
    if not q.meta.get("balance_eval"):
        return [0] * count
    remaining = len(q.rows) - len(q.done)
    per_gpu = cfg["max_num_seqs"] // q.meta["group"]
    return [min(per_gpu, (remaining + count - 1 - i) // count) for i in range(count)]


class Engines:
    """Own the sampling worker processes and the engine fallback ladder."""

    def __init__(self, root, a, devices=TRAIN_IDS):
        self.devices = devices
        self.root, self.a = root, a
        self.procs = {}
        self.active = None
        self.sleeping = None
        self.serial = 0
        self.offset = 0
        self.cfg = config(a)

    def launch(self, cfg):
        if self.active == cfg and self.procs:
            return
        self.close()
        ready(self.devices)
        self.offset = (self.root / "logs/workers.log").stat().st_size if (self.root / "logs/workers.log").exists() else 0
        for rank in self.devices:
            parent, child = Pipe()
            with (self.root / "logs/workers.log").open("a") as log:
                p = subprocess.Popen(
                    [str(c.VP), "-Bu", str(HERE / "sampling/engine.py"), str(child.fileno())],
                    env=env_for(rank),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                )
            child.close()
            self.procs[parent] = (p, rank)
        self.active = cfg

    def close(self, force=False):
        """Signal current-round workers to exit and reap only process groups spawned by this scheduler."""
        for conn, (p, rank) in self.procs.items():
            if p.poll() is None and not force:
                try:
                    conn.send(None)
                except OSError:
                    pass
            conn.close()
            if force and p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p, _ in self.procs.values():
            try:
                p.wait(timeout=35)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        self.sleeping = None
        self.procs.clear()
        self.active = None

    def serve(self, q, root, step, cfg):
        guard = Guard(root, q.folder.name, self.a.gpu_limit_mib, self.a.min_free_mib, devices=self.devices)
        try:
            self.work(q, root, step, cfg, guard)
        finally:
            guard.finish(cfg)

    def work(self, q, root, step, cfg, guard):
        """Dispatch whole questions according to free worker capacity, passing the round LoRA path and step."""
        self.launch(cfg)
        self.serial += 1
        for conn in self.procs:
            conn.send((q.folder, q.meta, policy(root, step), self.serial))
        cards = {}
        live = set(self.procs)
        started = set()
        quota = initial_quota(q, cfg, len(self.devices)) if self.devices == TRAIN_IDS else []

        def supply(channel):
            i = self.devices.index(self.procs[channel][1])
            if any(quota):
                if not quota[i]:
                    return None
                quota[i] -= 1
            return q.take()

        stopping = False
        begin = now()
        lastcheck = 0.0
        while live:
            if now() - begin > self.a.timeout_sec:
                raise TimeoutError(str(q.folder))
            if now() - lastcheck >= 0.5:
                guard.check(*read_memory(self.devices))
                lastcheck = now()
            deadline = getattr(q, "probe_deadline", None)
            if deadline is not None and not stopping and now() >= deadline:
                stopping = True
                for ch in live:
                    ch.send("stop")
            for conn in wait(live, timeout=0.25):
                p, rank = self.procs[conn]
                try:
                    msg = conn.recv()
                except EOFError:
                    raise RuntimeError(f"worker GPU{rank} exited {p.poll()}, see workers.log")
                kind = msg[0]
                if kind == "ready":
                    started.add(conn)
                    if len(started) == len(self.devices):
                        # Reserve one initial task per GPU, then let workers steal freely.
                        for ch in self.procs:
                            ch.send(("start", supply(ch)))
                elif kind == "take" and not stopping:
                    conn.send(supply(conn))
                elif kind == "finish":
                    q.finish(msg[1])
                elif kind == "done":
                    assert stopping
                    cards[rank] = dict(msg[1], gpu=rank)
                    live.remove(conn)
                elif kind != "take":
                    raise RuntimeError(msg)
                if q.stop and not stopping:
                    stopping = True
                    for ch in live:
                        ch.send("stop")
        if not cfg["enable_sleep_mode"]:
            self.close()
        result = aggregate([cards[i] for i in self.devices])
        c.write(q.folder / "profile.json", result)
        if cfg["enable_sleep_mode"]:
            self.sleeping = [r["sleep_pid"] for r in result["cards"]]

    def failure_details(self):
        log = self.root / "logs/workers.log"
        if not log.exists():
            return ""
        with log.open("rb") as stream:
            stream.seek(self.offset)
            return "".join(line[:1000] + "\n" for line in stream.read().decode(errors="replace").splitlines()
                           if pressure(line) or "sleep retained" in line or "Error:" in line)

    def stage(self, step, phase, cursor=0):
        while True:
            cfg = self.cfg.copy()
            if phase == "sample":
                cfg = sampling_config(self.root, cfg, step)
            if phase in ("dev", "probe", "greedy"):
                cfg["kv_cache_dtype"] = "auto"
            spec = plan(self.root, step, phase, self.a, cfg, cursor)
            q = Coordinator(spec)
            c.log("stage", q.folder)
            if not q.stop:
                try:
                    self.serve(q, self.root, step, cfg)
                except (AssertionError, ValueError, KeyError):
                    self.close(True)
                    raise
                except Exception:
                    self.close(True)
                    trace = traceback.format_exc()
                    trace += self.failure_details()
                    self.fallback(trace, phase, cfg)
                    continue
            info = q.summary()
            if phase == "sample":
                self.hard(q, info)
            return q.folder

    def hard(self, q, info):
        path = self.root / "logs/hard.jsonl"
        seen = (
            {tuple(json.loads(l)[k] for k in ("policy", "sample_id")) for l in path.open()}
            if path.exists()
            else set()
        )
        for key in info["all_wrong"]:
            if (q.meta["policy"], key) not in seen:
                append(
                    path,
                    dict(
                        policy=q.meta["policy"],
                        step=q.meta["step"],
                        sample_id=key,
                        group_size=q.meta["group"],
                    ),
                )

    def fallback(self, reason, phase, attempt):
        """Degrade one resource axis and persist the effective engine config.

        The order matters: lower memory utilization and concurrency first,
        disable graph capture only after those are exhausted, and switch FP8 KV
        back to auto only when eager mode is already active.  A caller that
        still cannot run raises after every safe option is exhausted.
        """
        c.log("fallback", reason)
        self.close(True)
        if pressure(reason) and "sleep retained" not in reason:
            try:
                new = lower(attempt)
            except MemoryError:
                append(
                    self.root / "logs/fallback.jsonl",
                    dict(phase=phase, attempt=attempt, reason=reason, next=None),
                )
                raise
            self.cfg.update({k: v for k, v in new.items() if attempt.get(k) != v})
        elif attempt["enable_sleep_mode"]:
            self.cfg["enable_sleep_mode"] = False
        elif not attempt["enforce_eager"]:
            self.cfg["enforce_eager"] = True
        elif attempt["kv_cache_dtype"] == "fp8":
            self.cfg["kv_cache_dtype"] = "auto"
        elif attempt != config(self.a, True):
            self.cfg = config(self.a, True)
        else:
            raise RuntimeError(reason)
        if phase != "calibrate" and self.devices == TRAIN_IDS:
            c.write(self.root / "configs/effective.json", self.cfg)
        append(
            self.root / "logs/fallback.jsonl", dict(phase=phase, attempt=attempt, reason=reason, next=self.cfg)
        )


def next_eval_queue(queues, preferred=None):
    """Only the coordinator owns the queue. Never reassign an in-flight group."""
    for name in dict.fromkeys((preferred, "probe", "dev", "greedy")):
        if name not in queues:
            continue
        q = queues[name]
        if not q.stop and (q.todo or q.state["issued"] < len(q.rows)):
            return name
    return None


class EvalPool(Engines):
    """Hand an idle engine a new task with the same model, adapter and KV configuration."""

    def evaluate_all(self, step, initial, on_complete):
        cfg = dict(self.cfg, kv_cache_dtype="auto")
        assert not cfg["enable_sleep_mode"]
        queues = {name: Coordinator(plan(self.root, step, name, self.a, cfg)) for name in initial}
        assert len({q.meta["policy"] for q in queues.values()}) == 1
        for name, q in queues.items():
            c.log("eval queue", name, q.folder, "reused", len(q.done))
            if q.stop:
                on_complete(name, q)
        if all(q.stop for q in queues.values()):
            return queues
        guard = Guard(self.root, f"eval-pool-{step:03}", self.a.gpu_limit_mib,
                      self.a.min_free_mib, devices=self.devices)
        try:
            self.launch(cfg)
            self.dispatch(queues, step, initial, guard, on_complete)
        finally:
            guard.finish(cfg)
        return queues

    def dispatch(self, queues, step, initial, guard, on_complete):
        active, first, owners, cards = {}, {}, {}, {}
        start = now()
        lastcheck = 0.0

        def assign(ch, preferred=None):
            rank = self.procs[ch][1]
            name = next_eval_queue(queues, preferred)
            if name is None:
                ch.send(None)
                return
            q = queues[name]
            first[ch] = q.take()
            assert first[ch] is not None
            active[ch] = name
            owners.setdefault(name, []).append(rank)
            c.log("eval assign", rank, name, "first", first[ch][0], "completed", len(q.done))
            ch.send((q.folder, q.meta, policy(self.root, step), 1, "eval_pool"))

        for ch, (_, rank) in self.procs.items():
            assign(ch, next(k for k, ids in initial.items() if rank in ids))
        while active:
            if now() - start > self.a.timeout_sec:
                raise TimeoutError("evaluation workers")
            if now() - lastcheck >= 0.5:
                guard.check(*read_memory(self.devices))
                lastcheck = now()
            for ch in wait(list(active), timeout=0.25):
                proc, rank = self.procs[ch]
                name = active[ch]
                q = queues[name]
                try:
                    msg = ch.recv()
                except EOFError as exc:
                    raise RuntimeError(f"GPU {rank} exited {proc.poll()} during {name}") from exc
                kind = msg[0]
                if kind == "ready":
                    assert msg[1] == rank
                    ch.send(("start", first.pop(ch)))
                elif kind == "take":
                    ch.send(q.take() or "drain")
                elif kind == "finish":
                    q.finish(msg[1])
                    if q.stop:
                        on_complete(name, q)
                elif kind == "done":
                    assert not msg[1]["cancelled"]
                    cards[name, rank] = dict(msg[1], gpu=rank)
                    del active[ch]
                    if name not in active.values():
                        assert q.stop
                        c.write(q.folder / "profile.json", aggregate([cards[name, i] for i in owners[name]]))
                    assign(ch)
                else:
                    raise RuntimeError(msg)
        assert all(q.stop for q in queues.values())
        self.close()

__all__ = [
    "Engines",
    "EvalPool",
    "config",
    "graph_cap",
    "initial_quota",
    "next_eval_queue",
    "sampling_config",
]
