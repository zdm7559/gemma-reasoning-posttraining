"""Small compatibility layer shared by the public RLVR release.

The experiment-time code imported a monolithic ``common`` module from RL v2.
That module also imported ``rollouts.lookup`` from an archive directory which is
not part of this public release, hard-coded GPU UUIDs, conda / vLLM interpreter
paths and a local output layout.  RLVR v3 only needs a small subset of those
helpers, so they live here with explicit environment overrides.

Experiment convention (kept configurable, never hard-coded):
    * ``GEMMA_RL_TRAIN_GPUS``    physical GPU ids, default ``0,1,2,3``
    * ``GEMMA_RL_GPU_UUIDS``     four comma-separated GPU UUIDs; if unset the
                                 UUIDs are queried from ``nvidia-smi`` once and
                                 otherwise fall back to placeholders
    * ``GEMMA_RL_PYTHON``        Python used for training / monitoring
    * ``GEMMA_RL_VLLM_PYTHON``   Python used for the vLLM sampling processes
    * ``GEMMA_RL_DATA``          directory holding frozen RL data
    * ``GEMMA_SFT_ROOT``         local SFT artefact root (checkpoint / configs)
    * ``GEMMA_SFT_SCRIPTS``      directory containing ``evaluate_base.py``
    * ``GEMMA_RL_RUNS_ROOT``     root containing one directory per run
    * ``GEMMA_RL_BANK``          frozen ``train/dev_256/probe`` split directory
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CODE_ROOT.parents[1]


def _env_path(name: str, default: Path) -> Path:
    """Return ``$name`` as a path, or ``default`` when it is unset/blank."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


SFT_ROOT = _env_path("GEMMA_SFT_ROOT", REPO_ROOT / "outputs/sft")
SFT_SCRIPTS = _env_path("GEMMA_SFT_SCRIPTS", CODE_ROOT.parent / "sft")
BASE = SFT_ROOT
S0 = BASE / "checkpoints/checkpoint-10000"
SFT_DATA = _env_path("GEMMA_SFT_DATA", SFT_ROOT.parent / "data")
DATA = _env_path("GEMMA_RL_DATA", SFT_DATA)
VAL = _env_path("GEMMA_RL_VAL", SFT_DATA)
OUT = REPO_ROOT / "outputs"
RUNS = _env_path("GEMMA_RL_RUNS_ROOT", REPO_ROOT / "runs/rlvr")
BANK = _env_path("GEMMA_RL_BANK", CODE_ROOT / "bank")
ROOT = RUNS

# Make both the released SFT modules and the frozen generation configuration
# importable by the sampling worker (``engine.py`` imports ``evaluate_base``).
sys.path.insert(0, str(SFT_SCRIPTS))


def _detect_device_uuids() -> tuple[str, ...]:
    """Best-effort UUID lookup; CPU-only imports must still succeed."""
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", "0,1,2,3", "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
            timeout=2,
        )
        uuids = tuple(line.strip() for line in raw.splitlines() if line.strip())
        if len(uuids) == 4:
            return uuids
    except (OSError, subprocess.SubprocessError):
        pass
    return tuple(f"GPU-{index}" for index in range(4))


DEVICE_UUIDS: tuple[str, ...] = tuple(
    item.strip() for item in os.environ.get("GEMMA_RL_GPU_UUIDS", "").split(",") if item.strip()
)
if len(DEVICE_UUIDS) != 4:
    DEVICE_UUIDS = _detect_device_uuids()

IDS: tuple[int, ...] = tuple(
    map(int, os.environ.get("GEMMA_RL_TRAIN_GPUS", "0,1,2,3").split(","))
)
if not IDS or len(set(IDS)) != len(IDS) or not set(IDS) <= set(range(len(DEVICE_UUIDS))):
    raise ValueError("Select unique GPU IDs from 0,1,2,3")
# ``GEMMA_RL_TRAIN_GPUS`` selects a subset; DEVICE_UUIDS remains indexed by the
# physical id and ``GPUS`` is the selected subset in the same order.
GPUS = tuple(DEVICE_UUIDS[index] for index in IDS)
GPU = int(os.getenv("RL_GPU", os.getenv("LOCAL_RANK", "0")))
UUID = DEVICE_UUIDS[GPU] if "RL_GPU" in os.environ else GPUS[GPU]
TARGET = 16
LIMIT = 100
EVAL = (10, 20, 40, 60, 80, 100)
TITLE = os.environ.get("GEMMA_RL_PROCESS_TITLE", "11111111111111")

# Original experiment convention: a conda environment for PyTorch training and
# a separate environment containing the vLLM build.  Both are overridable.
TP = _env_path("GEMMA_RL_PYTHON", Path(sys.executable))
VP = _env_path("GEMMA_RL_VLLM_PYTHON", TP)


def read(path: str | os.PathLike[str]) -> Any:
    """Read and parse a JSON document."""
    return json.loads(Path(path).read_bytes())


def digest(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 hex digest of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: str | os.PathLike[str], obj: Any) -> None:
    """Atomically write JSON so readers never observe a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def lock(path: str | os.PathLike[str], wait: bool = False):
    """Take an exclusive adaptive lock; the returned file object owns it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    return handle


def log(*args: Any) -> None:
    """Print one timestamped coordinator log line."""
    print(time.strftime("%F %T"), *args, flush=True)


def smi(query: str) -> str:
    """Query one nvidia-smi field for the physical GPU selected for this process."""
    return subprocess.check_output(
        ["nvidia-smi", "-i", UUID, "--query-" + query, "--format=csv,noheader,nounits"],
        text=True,
    ).strip()


def check_gpu() -> None:
    """Verify the worker sees the UUID selected by the launcher and no foreign work."""
    assert os.getenv("CUDA_VISIBLE_DEVICES") == UUID
    info = smi("gpu=uuid,memory.free")
    assert info.split(",")[0] == UUID
    assert int(info.split(",")[1]) > 23400 and not smi("compute-apps=pid"), info
    log("GPU", GPU, "available", info)


def setup() -> None:
    """Apply the offline, deterministic runtime environment for GPU workers."""
    os.environ.update(
        CUDA_VISIBLE_DEVICES=UUID,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        PYTHONPATH=os.pathsep.join((str(REPO_ROOT), str(SFT_SCRIPTS))),
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        NCCL_P2P_DISABLE="1",
        NCCL_IB_DISABLE="1",
        OMP_NUM_THREADS="4",
        TZ="Asia/Shanghai",
    )


def reward(status: str, final: str | None, turn: bool, answer: str) -> int:
    """Strict 0/1 reward: legal channel + normal turn end + exact final boxed answer."""
    return int(
        status == "VALID" and turn and (final or "").strip() == "\\boxed{" + answer + "}"
    )


def policy(step: int) -> Path:
    """Resolve a policy id, skipping checkpoints that were deliberately not saved."""
    while step > 0 and (ROOT / f"skip-{step:03d}.json").is_file():
        step -= 1
    return S0 if step == 0 else ROOT / f"checkpoints/policy-{step:03d}"


def identity(step: int) -> str:
    """Return the adapter SHA-256 that identifies a policy version."""
    path = policy(step)
    manifest = read(path / "checkpoint.json")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        assert digest(path / name) == manifest["files"][name]
    assert manifest["revision"] == read(VAL / "generation_config.json")["revision"]
    return manifest["files"]["adapter_model.safetensors"]


def key(row: dict[str, Any], slot: int, meta: dict[str, Any]) -> dict[str, Any]:
    """Deterministic sampling identity: weights, prompt hash, slot and seed."""
    return dict(
        sample_id=row["sample_id"],
        input_sha256=row["input_sha256"],
        slot=slot,
        seed=meta["base_seed"] + row["order"] * 8 + slot,
        **meta,
    )


def lookup(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Load a completed per-answer record, returning ``None`` when it does not exist.

    The original helper lived in the undistributed ``rollouts`` archive.  Writes
    are atomic, so a present file is expected to be complete; malformed JSON is
    deliberately allowed to raise instead of being silently skipped.
    """
    path = Path(path)
    if not path.exists():
        return None
    return read(path)


def result(
    path: str | os.PathLike[str], row: dict[str, Any], slot: int, meta: dict[str, Any]
) -> dict[str, Any] | None:
    """Validate a complete answer record against its immutable sampling identity."""
    item = lookup(path)
    if item is None:
        return None
    assert item["key"] == key(row, slot, meta), path
    ids = item["ids"]
    assert 0 < len(ids) <= row["max_new_tokens"]
    assert ids[-1] in [1, 50, 106] or len(ids) == row["max_new_tokens"]
    assert item["reward"] == reward(
        item["status"], item["final"], ids[-1] == 106, row["answer"]
    )
    if meta["temperature"]:
        assert len(item["lp"]) == len(ids)
    assert item["length"] == len(ids) and item["truncated"] == (ids[-1] not in [1, 50, 106])
    assert all(-float("inf") < p <= 1e-4 for p in item["lp"])
    return item


__all__ = [
    "BASE",
    "BANK",
    "CODE_ROOT",
    "DATA",
    "DEVICE_UUIDS",
    "EVAL",
    "GPU",
    "GPUS",
    "IDS",
    "LIMIT",
    "OUT",
    "REPO_ROOT",
    "ROOT",
    "RUNS",
    "S0",
    "SFT_ROOT",
    "SFT_SCRIPTS",
    "TARGET",
    "TITLE",
    "TP",
    "UUID",
    "VAL",
    "VP",
    "check_gpu",
    "digest",
    "identity",
    "key",
    "lock",
    "log",
    "lookup",
    "policy",
    "read",
    "result",
    "reward",
    "setup",
    "smi",
    "time",
    "write",
]
