"""Immutable split and run-record helpers for the continuation RLVR pool.

The four splits (``train`` 36,880 / ``dev_256`` 256 / ``probe`` 32 / sealed
``test`` 256) were built from the already deduplicated RL v2 arithmetic pool.
The split files are large and are intentionally not committed; point
``GEMMA_RL_BANK`` at a local frozen copy when running the GPU pipeline or the
offline analysis scripts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.rlvr.compat import BANK, CODE_ROOT, REPO_ROOT, RUNS, read, digest as sha

HERE = CODE_ROOT
V2 = Path(os.environ.get("GEMMA_RL_LEGACY_V2_ROOT", REPO_ROOT / "outputs/rl/v2"))
ARCHIVE = Path(
    os.environ.get(
        "GEMMA_RL_LEGACY_ARCHIVE", REPO_ROOT / "outputs/archive/pruned-policy-metadata.zip"
    )
)


def build() -> None:
    """Rebuild the four v3 splits from the local RL v2 pool (provenance tool).

    This is a one-off migration script rather than a training dependency.  It
    requires the local RL v2 bank and the v2 ``policy-020`` checkpoint metadata,
    which are not part of the public release.
    """
    source = V2 / "bank/pool.json"
    manifest = read(V2 / "bank/manifest.json")
    assert sha(source) == manifest["pool_sha"]
    pool = read(source)
    cursor = read(V2 / "checkpoints/policy-020/checkpoint.json")["cursor"]
    assert cursor == 1039
    assert len({x["structure"] for group in pool.values() for x in group}) == 37424
    assert len({x["source_line"] for group in pool.values() for x in group}) == 37424
    for key in ("sample_id", "input_sha256"):
        assert len({x[key] for group in pool.values() for x in group}) == 37424
    # Already shuffled proportionally. Avoid all previously issued prompts for dev.
    pool["dev_256"] = pool["train"][-256:]
    pool["train"] = pool["train"][:-256]
    assert len(pool["train"]) == 36880 and len(pool["probe"]) == 32 and len(pool["test"]) == 256
    BANK.mkdir(exist_ok=True)
    meta = dict(
        source_sha=sha(source),
        revision=manifest["revision"],
        previous_cursor=cursor,
        config=manifest["sources"]["config"],
        train_sha=manifest["sources"]["continuation_train"],
    )
    for name, rows in pool.items():
        if name == "test":
            continue
        path = BANK / (name + ".json")
        data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
        if path.exists():
            assert path.read_bytes() == data
        else:
            path.write_bytes(data)
        meta[name] = dict(n=len(rows), sha=sha(path))
    p = BANK / "manifest.json"
    if p.exists():
        assert read(p) == meta
    else:
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


def rollout_path(root: Path, name: str) -> Path:
    """Resolve legacy zero-based sampling IDs without editing frozen records."""
    path = root / "rollouts" / name
    match = re.fullmatch(r"(?:sample|sft)-([0-9]+)(?:-([a-f0-9]{16}))?", name)
    if not match:
        return path
    folder = root / "rollouts" / f"round-{int(match[1]) + 1:03d}"
    if match[2]:
        meta = read(folder / "queue.json")["meta"]
        digest = hashlib.sha256(
            json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if not digest.startswith(match[2]):
            raise ValueError(f"Sampling configuration mismatch in {folder}")
    return folder


def checkpoint_record(root: Path, step: int) -> dict[str, Any]:
    """Read an active or archived checkpoint manifest for offline analysis.

    Archived checkpoints were moved into a local zip after the experiment; set
    ``GEMMA_RL_LEGACY_ARCHIVE`` if your copy lives elsewhere.
    """
    rel = f"policy-{step:03d}/checkpoint.json"
    path = root / "checkpoints" / rel
    if path.exists():
        record = read(path)
    else:
        if root.resolve().parent != RUNS:
            raise FileNotFoundError(path)
        if not ARCHIVE.is_file():
            raise FileNotFoundError(
                f"{path} is not present and the local legacy archive {ARCHIVE} was not found; "
                "set GEMMA_RL_LEGACY_ARCHIVE to the archive zip from the original experiment."
            )
        with zipfile.ZipFile(ARCHIVE) as archive:
            record = json.loads(
                archive.read(f"gemma4_symbol_rl_v3/runs/{root.name}/{rel}")
            )
    if record["round"] != step or record["config_sha"] != sha(root / "configs/config.json"):
        raise ValueError(f"Checkpoint metadata mismatch at {path}")
    return record


if __name__ == "__main__":
    build()


__all__ = [
    "ARCHIVE",
    "BANK",
    "HERE",
    "RUNS",
    "V2",
    "build",
    "checkpoint_record",
    "read",
    "rollout_path",
    "sha",
]
