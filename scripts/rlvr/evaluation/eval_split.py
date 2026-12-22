"""Evaluate a saved policy with shared dev and probe queues."""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from types import SimpleNamespace
import traceback

from scripts.rlvr.evaluation.checks import compare, dev_metrics, load, probe_metrics
from scripts.rlvr.options import compatible_config
from scripts.rlvr.sampling.queueing import identity
from scripts.rlvr.run import train
from scripts.rlvr.runtime import RUNS, TRAIN_IDS, c, monitored, read, sha
from scripts.rlvr.sampling.scheduler import EvalPool, Engines
import argparse


def finished(name, q):
    q.summary()
    if name == "dev":
        data = dev_metrics(load(q.folder))
        assert data["n"] == 256
        c.write(q.folder / "dev_metrics.json", data)
        c.log("dev_256", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--step", required=True, type=int)
    selected = parser.parse_args()
    root = RUNS / selected.run
    assert root.resolve().parent == RUNS.resolve() and selected.step > 0
    step = selected.step
    c.setup()
    with c.lock(RUNS / ".gpu-job"), c.lock(root / ".job"):
        args = SimpleNamespace(**compatible_config(read(root / "configs/config.json")))
        ck = read(root / f"checkpoints/policy-{step:03d}/checkpoint.json")
        assert ck["config_sha"] == sha(root / "configs/config.json")
        assert identity(root, step) == ck["files"]["adapter_model.safetensors"]
        assert not (root / "halt.json").exists()
        if (root / f"evaluations/policy-{step:03d}/summary.json").exists():
            assert read(root / f"evaluations/policy-{step:03d}/summary.json")["dev_256"]["n"] == 256
            return
        cfg = read(root / "configs/effective.json")
        assert not cfg["enable_sleep_mode"] and args.probe and args.dev
        initial = Engines(root, args)
        initial.cfg = dict(cfg, kv_cache_dtype="auto")
        try:
            start = initial.stage(0, "greedy")
        finally:
            initial.close(force=True)
        devices = dict(dev=TRAIN_IDS[:-2] or TRAIN_IDS[:1], greedy=(), probe=())
        if len(TRAIN_IDS) > 1:
            devices["probe"] = TRAIN_IDS[-1:]
        if len(TRAIN_IDS) > 2:
            devices["greedy"] = TRAIN_IDS[-2:-1]
        engine = EvalPool(root, args, TRAIN_IDS)
        engine.cfg = cfg.copy()
        c.log("evaluate", step, devices)
        with monitored(root, TRAIN_IDS):
            while True:
                try:
                    queues = engine.evaluate_all(step, devices, finished)
                    break
                except (MemoryError, RuntimeError):
                    from scripts.rlvr.protection import pressure

                    engine.close(force=True)
                    trace = traceback.format_exc()
                    trace += engine.failure_details()
                    if not pressure(trace):
                        raise
                    engine.fallback(trace, "dev", dict(engine.cfg, kv_cache_dtype="auto"))
                    c.write(root / "configs/effective.json", engine.cfg)
                finally:
                    engine.close(force=True)
            result = compare(load(start), load(queues["greedy"].folder))
            probe = queues["probe"].folder
            if not (probe / "entropy.json").exists():
                train(engine, step, "entropy", probe)
            result.update(probe_metrics(probe))
            result["dev_256"] = read(queues["dev"].folder / "dev_metrics.json")
            c.write(root / f"evaluations/policy-{step:03d}/summary.json", result)
            c.log("combined evaluation", result)
        c.log("evaluation complete", step)


if __name__ == "__main__":
    main()

__all__ = [
    "finished",
    "main",
]
