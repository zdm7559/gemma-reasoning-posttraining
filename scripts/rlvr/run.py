"""Bounded RLVR runs only; the frozen evaluation notebook is not launched here.

The coordinator alternates sampling, token-level policy updates, and optional
development-set evaluation.  Each run is identified by a frozen ``config.json``
under the run root; restarting with a different CLI configuration is rejected.
"""

import traceback
import argparse
import os
import sys

if __name__ == "__main__":
    from pathlib import Path
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    # Device placement is a launch option, independent of the frozen experiment.
    devices = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    devices.add_argument("--gpus")
    launch, sys.argv[1:] = devices.parse_known_args()
    if launch.gpus is not None:
        os.environ["GEMMA_RL_TRAIN_GPUS"] = launch.gpus

from scripts.rlvr.bank import rollout_path
from scripts.rlvr.runtime import c, RUNS, TRAIN_IDS, read, sha, append, monitored, torchrun
from scripts.rlvr.options import compatible_config, parse, should_evaluate
from scripts.rlvr.sampling.scheduler import Engines
from scripts.rlvr.sampling.queueing import policy, identity
from scripts.rlvr.evaluation.checks import load, compare, dev_metrics, probe_metrics, drift


def state(root, phase, step, **kw):
    record = dict(phase=phase, round=step, at=c.time.strftime("%F %T"), **kw)
    c.write(root / "logs/status.json", record)
    c.log(record)


def train(engines, step, task, *folders, devices=TRAIN_IDS):
    root = engines.root
    from scripts.rlvr.protection import pressure

    log = root / "logs/update.log"
    while True:
        offset = log.stat().st_size if log.exists() else 0
        try:
            torchrun("trainer.py", [root, step, task, *folders], root, engines.sleeping, devices=devices)
            return
        except Exception:
            if (root / "halt.json").exists() or (task == "train" and policy(root, step + 1).exists()):
                raise
            if engines.sleeping:
                engines.fallback(traceback.format_exc(), task, engines.active)
                continue
            if not log.exists():
                raise
            with log.open("rb") as f:
                f.seek(offset)
                errors = [
                    l.decode(errors="replace").strip() for l in f if pressure(l.decode(errors="replace"))
                ]
            if not errors:
                raise
            settings = root / "configs/training_memory.json"
            cfg = (
                read(settings)
                if settings.exists()
                else dict(
                    chunk_size=engines.a.chunk_size, old_logp_batch_size=engines.a.old_logp_batch_size
                )
            )
            if cfg["old_logp_batch_size"] > 1:
                cfg["old_logp_batch_size"] = 1
            elif cfg["chunk_size"] > 32:
                cfg["chunk_size"] = max(32, cfg["chunk_size"] // 2)
            else:
                raise
            append(
                root / "logs/fallback.jsonl",
                dict(phase=task, reason=traceback.format_exc(), errors=errors, next=cfg),
            )
            c.write(settings, cfg)


def calibrate(e):
    """Align auto-KV and FP8-KV TIS statistics under the same policy and persist the effective KV config."""
    a = e.a
    path = e.root / "configs/calibration.json"
    if path.exists():
        e.cfg = read(path)["effective"]
        return
    trials = {}
    for dtype in ("auto", "fp8"):
        e.cfg = dict(e.cfg, kv_cache_dtype=dtype)
        folder = e.stage(0, "calibrate")
        actual = read(folder / "queue.json")["meta"]["engine"]["kv_cache_dtype"]
        trials.setdefault(actual, folder)
        if actual != dtype:
            break
    if any(not (f / "tis.json").exists() for f in trials.values()):
        train(e, 0, "check", *trials.values())
    data = {k: read(f / "tis.json") for k, f in trials.items()}
    c.write(e.root / "configs/auto_tis.json", data["auto"])
    if "fp8" in data and drift(data["auto"], data["fp8"], a):
        append(e.root / "logs/fallback.jsonl", dict(phase="calibration", reason="FP8 TIS drift", values=data))
        e.close()
        e.cfg["kv_cache_dtype"] = "auto"
    data["effective"] = e.cfg
    c.write(path, data)
    c.log("calibration", data)


def evaluate(e, step):
    """Evaluate the same policy on the sampled probe and greedy dev split without touching the sealed test set."""
    a = e.a
    result = {}
    if a.probe:
        start = e.stage(0, "greedy")
        end = e.stage(step, "greedy")
        result.update(compare(load(start), load(end)))
        folder = e.stage(step, "probe")
        if not (folder / "entropy.json").exists():
            train(e, step, "entropy", folder)
        result.update(probe_metrics(folder))
        c.log("probe", result)
    if a.dev:
        folder = e.stage(step, "dev")
        result["dev_256"] = dev_metrics(load(folder))
        assert result["dev_256"]["n"] == 256
        c.log("dev_256", result["dev_256"])
    c.write(e.root / f"evaluations/policy-{step:03}/summary.json", result)


def run(root, a, e):
    """Advance the training cursor from a verified checkpoint; resample on FP8 drift without consuming an update."""
    cursor = a.start_cursor
    if a.vllm_kv_cache_dtype == "fp8":
        state(root, "calibrate", 0)
        calibrate(e)
    if (root / "configs/effective.json").exists():
        from scripts.rlvr.protection import restore

        e.cfg = restore(root, read(root / "configs/effective.json"), a)
    for step in range(a.rounds):
        dest = policy(root, step + 1)
        while not dest.exists():
            state(root, "sample", step, cursor=cursor)
            folder = e.stage(step, "sample", cursor)
            state(root, "train", step, source=folder.name)
            train(e, step, "train", folder)
            if not dest.exists():
                assert e.cfg["kv_cache_dtype"] == "fp8" and (folder / "tis.json").exists()
                assert drift(read(root / "configs/auto_tis.json"), read(folder / "tis.json"), a)
                append(
                    root / "logs/fallback.jsonl",
                    dict(phase="train", reason="full-batch FP8 drift", folder=folder.name),
                )
                e.close()
                e.cfg["kv_cache_dtype"] = "auto"
            c.write(root / "configs/effective.json", e.cfg)
        ck = read(dest / "checkpoint.json")
        assert ck["config_sha"] == sha(root / "configs/config.json")
        assert ck["parent"] == identity(root, step) and ck["parent"] != identity(root, step + 1)
        assert sha(dest / "optimizer.pt") == ck["files"]["optimizer.pt"]
        assert ck["updates"] == (step + 1) * a.num_mini_batches * a.ppo_epochs
        summary = read(rollout_path(root, ck["sampling"]) / "summary.json")
        assert ck["cursor"] == cursor + summary["consumed"]
        cursor = ck["cursor"]
        state(root, "verified", step + 1, updates=ck["updates"], cursor=cursor)
        if should_evaluate(a, step + 1):
            state(root, "evaluate", step + 1)
            evaluate(e, step + 1)
    state(root, "complete", a.rounds)


def main():
    a = parse()
    root = RUNS / a.run
    c.setup()
    _guard = c.lock(RUNS / ".gpu-job")
    _guard2 = c.lock(root / ".job")
    path = root / "configs/config.json"
    if path.exists():
        frozen = compatible_config(read(path))
        assert frozen == vars(a), "frozen config differs; choose a different --run"
    else:
        c.write(path, vars(a))
    if (root / "halt.json").exists():
        raise RuntimeError("halted run: review snapshot before a new experiment")
    e = Engines(root, a, devices=TRAIN_IDS)
    try:
        with monitored(root):
            try:
                run(root, a, e)
            finally:
                e.close(force=True)
    except BaseException:
        append(root / "logs/errors.jsonl", dict(trace=traceback.format_exc(), time=c.time.time()))
        raise


if __name__ == "__main__":
    main()

__all__ = [
    "evaluate",
    "main",
    "run",
    "state",
    "train",
]
