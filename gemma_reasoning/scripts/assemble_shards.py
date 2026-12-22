"""Stream each named source into its split and record the resulting counts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

Record = dict[str, Any]


@dataclass(frozen=True)
class SftJsonlSource:
    name: str
    path: Path


def _read_jsonl(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _write_jsonl(path: Path, records: Iterable[Record]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        pending = Path(stream.name)
        try:
            for count, row in enumerate(records, 1):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not count:
                stream.write("\n")
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return count


def _prefix_sample_id(record: Record, source_name: str) -> Record:
    local_id = str(record.get("sample_id", record.get("id", "")))
    provenance = dict(record.get("metadata", {}))
    provenance.update(merged_source_name=source_name, merged_source_sample_id=local_id)
    return {**record, "sample_id": f"{source_name}_{local_id}", "metadata": provenance}


def _parse_source_spec(value: str) -> SftJsonlSource:
    parts = value.split("=", 1)
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"source must be specified in name=path format: {value}")
    return SftJsonlSource(parts[0], Path(parts[1]))


def _write_sources(*, split_name: str, output_root: Path, sources: list[SftJsonlSource]) -> Record:
    manifest = {}
    for source in sources:
        target = output_root / split_name / f"{source.name}.jsonl"
        rows = (_prefix_sample_id(row, source.name) for row in _read_jsonl(source.path))
        manifest[str(target)] = dict(
            source=str(source.path), count=_write_jsonl(target, rows), sample_id_prefix=source.name
        )
    return manifest


def merge_sft_jsonl_sources(
    *, output_root: Path, train_sources: list[SftJsonlSource], val_sources: list[SftJsonlSource]
) -> Record:
    summary: Record = {"name": output_root.name}
    splits = {"train": train_sources, "val": val_sources}
    for split, sources in splits.items():
        summary[f"{split}_files"] = _write_sources(split_name=split, output_root=output_root, sources=sources)
    for split in splits:
        summary[f"{split}_count"] = sum(entry["count"] for entry in summary[f"{split}_files"].values())
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "metadata.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-root", type=Path, required=True)
    for split in ("train", "val"):
        cli.add_argument(
            f"--{split}-source", type=_parse_source_spec, action="append", default=[], metavar="NAME=PATH"
        )
    options = cli.parse_args()
    result = merge_sft_jsonl_sources(
        output_root=options.output_root, train_sources=options.train_source, val_sources=options.val_source
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["SftJsonlSource", "merge_sft_jsonl_sources"]
