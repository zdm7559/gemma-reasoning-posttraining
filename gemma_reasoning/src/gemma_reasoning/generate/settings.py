"""Configuration dataclasses for prompt generation and Long-CoT synthesis."""

from __future__ import annotations

from collections.abc import Mapping, MutableSequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

DEFAULT_GENERATE_PROMPT_TEMPLATE = """{{ prompt }}
Please put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"""

DEFAULT_GENERATE_ANSWER_TEMPLATE = """{{ '\\\\boxed{' ~ answer ~ '}' }}"""


@dataclass(slots=True)
class ProblemTypeConfig:
    problem_type: str
    template_path: str | None = None
    reasoning_mode: str | None = None
    reasoning_builder_key: str | None = None
    numeric24_priority_profile: str | None = None
    structured_failure_mode_train: str | None = None
    structured_failure_mode_val: str | None = None
    subtype_template_paths: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.template_path = _normalize_optional_string(self.template_path)
        self.reasoning_mode = _normalize_optional_string(self.reasoning_mode)
        self.reasoning_builder_key = _normalize_optional_string(self.reasoning_builder_key)
        self.numeric24_priority_profile = _normalize_optional_string(self.numeric24_priority_profile)
        self.structured_failure_mode_train = _normalize_optional_string(self.structured_failure_mode_train)
        self.structured_failure_mode_val = _normalize_optional_string(self.structured_failure_mode_val)
        self.subtype_template_paths = dict(_to_plain_python(self.subtype_template_paths))


@dataclass(slots=True)
class GenerateExperimentConfig:
    name: str
    dataset_output_dir: str
    runtime_output_dir: str
    schema_version: str
    template_name: str
    problem_file: str | None = None
    source_split_dir: str | None = "data/splits/001_stratified"
    source_split_names: list[str] | None = None
    extra_train_problem_files: list[str] = field(default_factory=list)
    problem_file_limit: int | None = None
    extra_train_problem_limit: int | None = None
    reasoning_mode: str = "structured"
    simple_template_path: str | None = None
    n_jobs: int = 1
    max_completion_tokens: int | None = None
    min_completion_tokens_train: int | None = None
    min_completion_tokens_val: int | None = None
    max_written_records_train: int | None = None
    max_written_records_val: int | None = None
    token_overflow_mode_train: str | None = None
    token_overflow_mode_val: str | None = None
    metadata_quota_slot_train: str | None = None
    metadata_quota_slot_val: str | None = None
    metadata_quota_train: dict[str, int] = field(default_factory=dict)
    metadata_quota_val: dict[str, int] = field(default_factory=dict)
    incremental_record_write: bool = False
    progress_interval_records: int = 100
    prompt_template: str = DEFAULT_GENERATE_PROMPT_TEMPLATE
    answer_template: str = DEFAULT_GENERATE_ANSWER_TEMPLATE
    problem_type_order: list[str] = field(default_factory=list)
    problem_types: dict[str, ProblemTypeConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.problem_file = _normalize_optional_string(self.problem_file)
        self.source_split_dir = _normalize_optional_string(self.source_split_dir)
        self.source_split_names = _normalize_source_split_names(self.source_split_names)
        self.extra_train_problem_files = [
            str(path) for path in _to_plain_python(self.extra_train_problem_files)
        ]
        self.problem_file_limit = _normalize_optional_positive_int(
            self.problem_file_limit,
            name="problem_file_limit",
        )
        self.extra_train_problem_limit = _normalize_optional_positive_int(
            self.extra_train_problem_limit,
            name="extra_train_problem_limit",
        )
        self.problem_type_order = list(_to_plain_python(self.problem_type_order))
        self.simple_template_path = (
            None if self.simple_template_path is None else str(self.simple_template_path)
        )
        self.n_jobs = int(self.n_jobs)
        if self.n_jobs == 0:
            raise ValueError("n_jobs cannot be 0.")
        if self.max_completion_tokens is not None:
            self.max_completion_tokens = int(self.max_completion_tokens)
        if self.min_completion_tokens_train is not None:
            self.min_completion_tokens_train = int(self.min_completion_tokens_train)
        if self.min_completion_tokens_val is not None:
            self.min_completion_tokens_val = int(self.min_completion_tokens_val)
        self.max_written_records_train = _normalize_optional_positive_int(
            self.max_written_records_train,
            name="max_written_records_train",
        )
        self.max_written_records_val = _normalize_optional_positive_int(
            self.max_written_records_val,
            name="max_written_records_val",
        )
        self.token_overflow_mode_train = _normalize_optional_string(self.token_overflow_mode_train)
        self.token_overflow_mode_val = _normalize_optional_string(self.token_overflow_mode_val)
        self.metadata_quota_slot_train = _normalize_optional_string(self.metadata_quota_slot_train)
        self.metadata_quota_slot_val = _normalize_optional_string(self.metadata_quota_slot_val)
        self.metadata_quota_train = _normalize_metadata_quota(
            self.metadata_quota_train, name="metadata_quota_train"
        )
        self.metadata_quota_val = _normalize_metadata_quota(
            self.metadata_quota_val, name="metadata_quota_val"
        )
        self.incremental_record_write = _normalize_bool(self.incremental_record_write)
        self.progress_interval_records = int(self.progress_interval_records)
        if self.progress_interval_records < 1:
            raise ValueError("progress_interval_records must be at least 1.")
        raw_problem_types = _to_plain_python(self.problem_types)
        self.problem_types = {
            key: value if isinstance(value, ProblemTypeConfig) else ProblemTypeConfig(**value)
            for key, value in raw_problem_types.items()
        }


def _normalize_generate_split(split: str | None) -> str:
    normalized = str(split or "train").strip()
    if normalized == "fit":
        return "train"
    if normalized in {"train", "val"}:
        return normalized
    raise ValueError(f"Invalid generate split: {split!r}")


def _normalize_source_split_names(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    normalized = [_normalize_generate_split(str(item)) for item in _to_plain_python(value)]
    if not normalized:
        raise ValueError("source_split_names cannot be empty.")
    return list(dict.fromkeys(normalized))


def _resolve_present_splits(frame: pd.DataFrame) -> list[str]:
    present = set(frame["split"].tolist())
    return [split_name for split_name in ("train", "val") if split_name in present]


def _split_setting(config: ProblemTypeConfig | GenerateExperimentConfig, key: str, split: str) -> Any:
    if split not in ("train", "val"):
        raise ValueError(f"Unsupported split: {split}")
    return getattr(config, f"{key}_{split}")


def _resolve_structured_failure_mode_for_split(
    problem_type_config: ProblemTypeConfig,
    *,
    split: str,
) -> str | None:
    return _split_setting(problem_type_config, "structured_failure_mode", split)


def _resolve_token_overflow_mode_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> str | None:
    return _split_setting(experiment, "token_overflow_mode", split)


def _resolve_min_completion_tokens_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> int | None:
    return _split_setting(experiment, "min_completion_tokens", split)


def _resolve_max_written_records_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> int | None:
    return _split_setting(experiment, "max_written_records", split)


def _resolve_metadata_quota_slot_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> str | None:
    return _split_setting(experiment, "metadata_quota_slot", split)


def _resolve_metadata_quota_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> dict[str, int]:
    return _split_setting(experiment, "metadata_quota", split)


def _normalize_optional_string(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped or None


def _normalize_optional_positive_int(value: Any, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    normalized = int(value)
    if normalized < 1:
        raise ValueError(f"{name} must be at least 1.")
    return normalized


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def _normalize_metadata_quota(value: Any, *, name: str) -> dict[str, int]:
    plain = _to_plain_python(value)
    if plain is None:
        return {}
    if not isinstance(plain, dict):
        raise TypeError(f"{name} must be a dict.")
    normalized: dict[str, int] = {}
    for key, count in plain.items():
        normalized_key = str(key)
        normalized_count = int(count)
        if normalized_count < 1:
            raise ValueError(f"{name}.{normalized_key} must be at least 1.")
        normalized[normalized_key] = normalized_count
    return normalized


def _to_plain_python(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _to_plain_python(item) for key, item in value.items()}
    if isinstance(value, MutableSequence) and not isinstance(value, bytearray):
        return [_to_plain_python(item) for item in value]
    return value

__all__ = [
    "GenerateExperimentConfig",
    "ProblemTypeConfig",
]
