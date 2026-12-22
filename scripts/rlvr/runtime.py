"""Process, GPU and monitoring helpers for one RLVR coordinator.

The original release imported ``common`` from RL v2 and its ``launch.ready``
supervisor.  Both lived outside this public package, so the subset needed here
is implemented locally while preserving the experiment-time conventions:
one process per physical GPU, CUDA visibility pinned by GPU UUID, and all
training processes launched through ``torch.distributed.run``.
"""

from __future__ import annotations

import os
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from scripts.rlvr import compat as c
from scripts.rlvr.bank import BANK, HERE, RUNS, V2, read, sha
from scripts.rlvr.timing import append, now

__all__ = [
    "BANK",
    "DEVICE_UUIDS",
    "HERE",
    "RUNS",
    "TRAIN_IDS",
    "V2",
    "append",
    "check_available",
    "c",
    "env_for",
    "monitored",
    "now",
    "read",
    "ready",
    "sha",
    "torchrun",
]

TRAIN_IDS = c.IDS
DEVICE_UUIDS = c.DEVICE_UUIDS

# Minimum free memory (MiB) required before a coordinator may claim a card.
# This was the measured safe threshold for the NF4 + vLLM co-location setup.
READY_FREE_MIB = int(os.environ.get("GEMMA_RL_READY_FREE_MIB", "23400"))


def check_available(devices: tuple[int, ...]) -> None:
    """Raise unless every requested GPU is idle and has enough free memory."""
    for index in devices:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        uuid, free = raw.split(",")
        busy = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        if uuid != DEVICE_UUIDS[index] or int(free) < READY_FREE_MIB or busy:
            raise RuntimeError(f"GPU {index} unavailable, leaving existing processes alone")


def ready(devices: tuple[int, ...] = TRAIN_IDS) -> None:
    """Wait for the selected cards to become free without disturbing other jobs.

    ``GEMMA_RL_WAIT_FREE=1`` switches from the bounded retry used by most runs to
    the patient loop used by the long Exp4 job.
    """
    if devices != TRAIN_IDS:
        assert devices and set(devices) <= set(TRAIN_IDS)
        check_available(devices)
        return
    if os.environ.get("GEMMA_RL_WAIT_FREE") == "1":
        while True:
            try:
                check_available(devices)
                return
            except RuntimeError as exc:
                if "unavailable, leaving existing processes alone" not in str(exc):
                    raise
                c.log("Waiting for free GPUs without changing engine configuration", devices)
                c.time.sleep(10)
    for _ in range(20):
        try:
            check_available(devices)
            return
        except RuntimeError:
            c.time.sleep(2)
    raise RuntimeError("GPU occupancy conflict; no other tasks interrupted")


@contextmanager
def monitored(folder: Path, devices: tuple[int, ...] = TRAIN_IDS):
    """Run the NVML monitor for the duration of a coordinator block."""
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [
            str(c.TP),
            "-B",
            str(HERE / "timing.py"),
            str(folder),
            ",".join(map(str, devices)),
        ],
        start_new_session=True,
    )
    try:
        yield
    finally:
        import signal

        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait()


def env_for(rank: int) -> dict[str, str]:
    """Environment for one sampling worker bound to a physical GPU id."""
    assert rank in TRAIN_IDS
    return dict(
        os.environ, RL_GPU=str(rank), CUDA_VISIBLE_DEVICES=DEVICE_UUIDS[rank]
    )


def torchrun(
    script: str,
    args: list[Any],
    folder: Path,
    sleeping: list[str] | None = None,
    devices: tuple[int, ...] = TRAIN_IDS,
) -> None:
    """Launch one DDP training/evaluation invocation for the selected devices.

    ``sleeping`` is the legacy vLLM sleep-mode list: when provided, the launcher
    verifies that the sleeping engine still owns each card and has enough free
    memory before the trainer starts.  The default public path (no sleep mode)
    waits for fully free cards instead.
    """
    assert devices == TRAIN_IDS
    if sleeping:
        for index, pid in zip(devices, sleeping, strict=True):
            current = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(index),
                    "--query-compute-apps=pid",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
            assert (
                current == pid
                and int(
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            str(index),
                            "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    )
                )
                >= 22600
            )
    else:
        ready(devices)
    env = dict(
        os.environ,
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES=",".join(DEVICE_UUIDS[index] for index in devices),
    )
    env.pop("RL_GPU", None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        str(c.TP),
        "-sBu",
        "-m",
        "torch.distributed.run",
        "--master-addr=127.0.0.1",
        f"--master-port={port}",
        f"--nproc-per-node={len(devices)}",
        str(HERE / "training" / script),
        *map(str, args),
    ]
    with (folder / "logs/update.log").open("a") as out:
        subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
