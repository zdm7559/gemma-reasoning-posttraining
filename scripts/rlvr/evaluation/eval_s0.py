"""Evaluate only checkpoint-10000 on the frozen continuation development split."""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.rlvr.options import compatible_config, parse
from scripts.rlvr.run import evaluate, state
from scripts.rlvr.runtime import RUNS, c, monitored, read
from scripts.rlvr.sampling.scheduler import Engines


def main():
    a = parse(["--run", "baseline_s0", "--balance_eval", "--no-probe"])
    c.setup()
    root = RUNS / a.run
    with c.lock(RUNS / ".gpu-job"), c.lock(root / ".job"):
        path = root / "configs/config.json"
        if path.exists():
            assert compatible_config(read(path)) == vars(a)
        else:
            c.write(path, vars(a))
        engines = Engines(root, a)
        if (root / "configs/effective.json").exists():
            engines.cfg = read(root / "configs/effective.json")
        with monitored(root):
            state(root, "evaluate", 0)
            try:
                evaluate(engines, 0)
            finally:
                engines.close(force=True)
            state(root, "complete", 0)


if __name__ == "__main__":
    main()

__all__ = [
    "main",
]
