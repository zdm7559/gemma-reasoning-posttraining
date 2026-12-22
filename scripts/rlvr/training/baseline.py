"""One bounded legacy round with instrumentation. No writes to legacy roots.

This replay script is kept for audit history.  It drives the RL v2 sampling and
update modules, which are not part of the public release; the legacy modules are
imported lazily so the rest of the RLVR code stays importable.  Point
``GEMMA_RL_LEGACY_V2_ROOT`` at a local RL v2 checkout to run it.
"""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import os
import subprocess
import sys

from scripts.rlvr.runtime import (
    BANK,
    RUNS,
    TRAIN_IDS,
    V2,
    c,
    env_for,
    monitored,
    ready,
    read,
    sha,
    torchrun,
)
from scripts.rlvr.timing import EngineStats, aggregate, append, now

ROOT = RUNS / "legacy"
F = ROOT / "rollouts/round-001"


def spec(step, phase):
    """Frozen one-round sampling specification used by the legacy replay."""
    assert step == 0 and phase == "sample"
    manifest = read(BANK / "manifest.json")
    assert sha(BANK / "train.json") == manifest["train"]["sha"]
    rows = read(BANK / "train.json")[1039:]
    return (
        F,
        rows,
        dict(
            phase=phase,
            step=1,
            policy=c.identity(0),
            revision=manifest["revision"],
            pool_sha=manifest["train"]["sha"],
            config=manifest["config"],
            temperature=1.0,
            group=4,
            arm="legacy-profile",
            max_length=8704,
            base_seed=42,
            top_p=1.0,
            backend="vllm-0.32.0",
        ),
    )


def _legacy():
    """Import the undistributed RL v2 modules and attach the frozen spec."""
    if V2.is_dir():
        sys.path.insert(0, str(V2 / "scripts"))
    v1_sampling = V2.parent / "v1/sampling_v2"
    if (v1_sampling / "policy_loss.py").is_file():
        sys.path.insert(0, str(v1_sampling))
    try:
        import dispatch
        import policy_loss
        import rollout
        import update_ddp
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "baseline.py replays the RL v2 one-round profile and needs the local RL v2 "
            "modules (dispatch, rollout, update_ddp) plus policy_loss. They live in the "
            "historical RL v1/v2 directories and are not part of the public release. "
            "Set GEMMA_RL_LEGACY_V2_ROOT to that checkout before running the replay."
        ) from exc
    update_ddp.ROOT = ROOT
    rollout.specs = update_ddp.specs = spec
    return dispatch, policy_loss, rollout, update_ddp


def worker():
    c.setup()
    started = now()
    import vllm

    _, _, rollout, _ = _legacy()
    original = vllm.LLM

    def measured(*args, **kwargs):
        global stats
        llm = original(*args, **kwargs)
        stats = EngineStats(llm.llm_engine, started)
        return llm

    vllm.LLM = measured
    rollout.run(0, "sample")
    append(F / "timings.jsonl", dict(stats.summary(), gpu=c.GPU))


def train():
    _, policy_loss, _, update_ddp = _legacy()
    # The v2 entropy reader resolves frozen anchor files relative to its root.
    os.chdir(V2)
    c.setup()
    metrics = dict(old_logp_forward_sec=0)
    start = now()
    import torch

    original = policy_loss.backward_batch
    save = update_ddp.save

    def before(*args, **kwargs):
        torch.cuda.synchronize()
        metrics["train_load_sec"] = now() - start
        return original(*args, **kwargs)

    def after(*args, **kwargs):
        torch.cuda.synchronize()
        t = now()
        metrics["train_backward_step_sec"] = t - start - metrics["train_load_sec"]
        save(*args, **kwargs)
        metrics["save_ckpt_sec"] = now() - t
        print(metrics, flush=True)
        c.write(ROOT / "train.json", metrics)

    policy_loss.backward_batch = before
    update_ddp.save = after
    update_ddp.update(0)


def main():
    c.setup()
    dispatch, _, _, _ = _legacy()
    _guard = c.lock(ROOT / ".job")
    queue = dispatch.Queue(spec(0, "sample"))
    with monitored(ROOT):
        if not (F / "summary.json").exists():
            ready()
            procs = []
            if not queue.stopped():
                for rank in TRAIN_IDS:
                    with (ROOT / "logs/workers.log").open("a") as out:
                        procs.append(
                            subprocess.Popen(
                                [str(c.VP), "-Bu", __file__, "worker"],
                                env=env_for(rank),
                                stdout=out,
                                stderr=subprocess.STDOUT,
                            )
                        )
                codes = [p.wait() for p in procs]
                assert not any(codes), codes
            c.write(F / "summary.json", dispatch.summarize(queue))
            import json

            times = F / "timings.jsonl"
            cards = {
                row["gpu"]: row
                for row in map(json.loads, times.read_text().splitlines())
            }
            c.write(ROOT / "rollout.json", aggregate([cards[i] for i in TRAIN_IDS]))
        if not (ROOT / "checkpoints/policy-001").exists():
            torchrun("baseline.py", ["train"], ROOT)
        print("legacy complete", c.identity(1))


if __name__ == "__main__":
    c.ROOT = ROOT
    {"worker": worker, "train": train, "main": main}[
        sys.argv[1] if len(sys.argv) > 1 else "main"
    ]()

__all__ = [
    "F",
    "ROOT",
    "main",
    "spec",
    "train",
    "worker",
]
