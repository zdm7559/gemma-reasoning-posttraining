"""Long-CoT synthesis pipeline for the six reasoning-task families.

For a prompt/answer pair, the pipeline:

1. classifies the puzzle from its prompt text;
2. runs the matching deterministic solver (bit, numeric24, pure-symbol V8,
   Roman numeral, unit conversion, gravity or substitution cipher);
3. renders the solver's structured trace through a Jinja2 template;
4. wraps prompt + Reasoning + ``\boxed{answer}`` into the chat ``messages``
   format consumed by the SFT scripts.

The solver is the source of truth.  Template rendering never invents a target
answer, and a structured solver failure can be configured to skip the record or
fall back to a "simple" trace for diagnostics.  Because every step is
programmatic, the generated supervision can be replayed against the solver.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, StrictUndefined
from joblib import Parallel, delayed
from gemma_reasoning.solver.bit.bit_solver import solve_bit_manipulation
from gemma_reasoning.solver.symbol.equations import (
    solve_equation_transformation_pure_join_only_details,
)
from gemma_reasoning.solver.prompt_rows import QUERY_PREFIX
from gemma_reasoning.solver.quantity.quantity_traces import (
    PHYSICS_QUERY_PATTERN,
    ROMAN_QUERY_PATTERN,
    UNIT_QUERY_PATTERN,
    build_gravity_reasoning_details,
    build_numeral_reasoning_details,
    build_unit_conversion_reasoning_details,
)
from gemma_reasoning.solver.numeric.rule_ranking import (
    build_numeric24_prior_mode_reasoning_payload,
    build_numeric24_reasoning_payload,
    configure_numeric24_priority_profile,
)
from gemma_reasoning.solver.symbol.symbol_search import (
    PureSymbolSmallRowResidualConfig,
    build_pure_symbol_small_row_residual_template_variables,
    solve_equation_transformation_pure_symbol_small_row_residual_result,
)
from gemma_reasoning.solver.text.text_cipher import solve_text_cipher
from tqdm.auto import tqdm

from .settings import (
    DEFAULT_GENERATE_ANSWER_TEMPLATE as DEFAULT_GENERATE_ANSWER_TEMPLATE,
)
from .settings import (
    DEFAULT_GENERATE_PROMPT_TEMPLATE as DEFAULT_GENERATE_PROMPT_TEMPLATE,
)
from .settings import GenerateExperimentConfig as GenerateExperimentConfig
from .settings import ProblemTypeConfig as ProblemTypeConfig
from .settings import (
    _normalize_generate_split,
    _resolve_max_written_records_for_split,
    _resolve_metadata_quota_for_split,
    _resolve_metadata_quota_slot_for_split,
    _resolve_min_completion_tokens_for_split,
    _resolve_present_splits,
    _resolve_structured_failure_mode_for_split,
    _resolve_token_overflow_mode_for_split,
)

BOXED_USER_INSTRUCTION = (
    "Please put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
)

BOXED_ANSWER_PATTERN = re.compile(r"^\\boxed\{(?P<answer>.*)\}$", re.DOTALL)

TOKEN_OVERFLOW_CHAR_GUARD_FACTOR = 16

REPO_ROOT = Path(__file__).resolve().parents[3]
# Optional local Gemma tokenizer used only for length accounting.  It is not
# redistributed; when missing, count_text_tokens falls back to whitespace words.
LOCAL_TOKENIZER_PATH = Path(
    os.environ.get(
        "GEMMA_TOKENIZER_PATH",
        REPO_ROOT.parent / "outputs/sft/tokenizer/tokenizer.json",
    )
)


def _classify_puzzle(prompt: str) -> str:
    text = str(prompt)
    if ROMAN_QUERY_PATTERN.search(text):
        return "numeral_system"
    if UNIT_QUERY_PATTERN.search(text):
        return "unit_conversion"
    if PHYSICS_QUERY_PATTERN.search(text):
        return "physics_gravity"
    if QUERY_PREFIX in text:
        return "equation_transformation"
    if re.search(r"\b[01]{8}\b", text):
        return "bit_manipulation"
    return "text_cipher"


def build_easy_reasoning_record(
    *,
    problem_type: str,
    question: str,
    raw_answer: str,
    source_id: str,
    schema_version: str,
    template_name: str,
    template_path: Path | None = None,
    subtype_template_paths: dict[str, Path] | None = None,
    reasoning_mode: str = "structured",
    reasoning_builder_key: str | None = None,
    numeric24_priority_profile: str | None = None,
    structured_failure_mode: str | None = None,
    simple_template_path: Path | None = None,
    split: str = "train",
    prompt_template: str = DEFAULT_GENERATE_PROMPT_TEMPLATE,
    answer_template: str = DEFAULT_GENERATE_ANSWER_TEMPLATE,
) -> dict[str, Any] | None:
    """Build one chat-format SFT record from a verifiable prompt/answer pair.

    Returns ``None`` when the configured structured-failure policy skips the
    record.  ``reasoning_mode="structured"`` renders the solver trace; other
    modes exist for diagnostics.  ``raw_answer`` may be bare or already wrapped
    in ``\\boxed{...}``; the pipeline normalises it before templating.
    """
    record, _generation_kind = _build_easy_reasoning_record_with_status(
        problem_type=problem_type,
        question=question,
        raw_answer=raw_answer,
        source_id=source_id,
        schema_version=schema_version,
        template_name=template_name,
        template_path=template_path,
        subtype_template_paths=subtype_template_paths,
        reasoning_mode=reasoning_mode,
        reasoning_builder_key=reasoning_builder_key,
        numeric24_priority_profile=numeric24_priority_profile,
        structured_failure_mode=structured_failure_mode,
        simple_template_path=simple_template_path,
        split=split,
        prompt_template=prompt_template,
        answer_template=answer_template,
    )
    return record


def _build_easy_reasoning_record_with_status(
    *,
    problem_type: str,
    question: str,
    raw_answer: str,
    source_id: str,
    schema_version: str,
    template_name: str,
    template_path: Path | None = None,
    subtype_template_paths: dict[str, Path] | None = None,
    reasoning_mode: str = "structured",
    reasoning_builder_key: str | None = None,
    numeric24_priority_profile: str | None = None,
    structured_failure_mode: str | None = None,
    simple_template_path: Path | None = None,
    split: str = "train",
    prompt_template: str = DEFAULT_GENERATE_PROMPT_TEMPLATE,
    answer_template: str = DEFAULT_GENERATE_ANSWER_TEMPLATE,
) -> tuple[dict[str, Any] | None, str]:
    normalized_split = _normalize_generate_split(split)
    normalized_question = str(question).rstrip()
    normalized_answer = _strip_boxed_answer(raw_answer)
    payload = _build_reasoning_payload(
        problem_type=problem_type,
        question=normalized_question,
        raw_answer=normalized_answer,
        reasoning_mode=reasoning_mode,
        reasoning_builder_key=reasoning_builder_key,
        numeric24_priority_profile=numeric24_priority_profile,
        structured_failure_mode=structured_failure_mode,
        simple_template_path=simple_template_path,
        template_path=template_path,
        subtype_template_paths=subtype_template_paths,
    )
    if payload.get("skip_record"):
        return None, str(payload.get("generation_kind", "skipped"))
    payload_answer = payload.get("answer")
    if payload_answer is None and structured_failure_mode == "trace_anyway":
        slots = payload.get("slots", {})
        solver_prediction = slots.get("solver_prediction")
        if slots.get("answer_matches_solver_prediction") is False and solver_prediction is not None:
            payload_answer = solver_prediction
    effective_answer = str(payload_answer if payload_answer is not None else normalized_answer)
    effective_reasoning_mode = payload.get("reasoning_mode", reasoning_mode)
    template_variables = {
        "problem_type": problem_type,
        **payload["template_variables"],
        "raw_answer": effective_answer,
    }
    reasoning = _render_reasoning(
        reasoning_mode=effective_reasoning_mode,
        template_variables=template_variables,
        template_path=template_path,
        subtype_template_paths=subtype_template_paths,
        subtype=payload.get("subtype"),
        simple_template_path=simple_template_path,
    )
    rendered_question = _render_generate_prompt(
        prompt=normalized_question,
        prompt_template=prompt_template,
        source_id=source_id,
        answer=effective_answer,
    )
    rendered_answer = _render_generate_answer(
        answer=effective_answer,
        answer_template=answer_template,
        prompt=normalized_question,
        source_id=source_id,
    )
    messages = _build_sft_messages(
        question=rendered_question,
        reasoning=reasoning,
        answer=rendered_answer,
    )
    return {
        "schema_version": schema_version,
        "sample_id": f"{normalized_split}_{source_id}",
        "problem_type": problem_type,
        "messages": messages,
        "metadata": {
            "source_id": source_id,
            "template": template_name,
            "slots": payload["slots"],
        },
    }, str(payload.get("generation_kind", "direct"))


def _empty_generation_stats() -> dict[str, int]:
    return {
        "written": 0,
        "trace": 0,
        "fallback_simple": 0,
        "skipped": 0,
        "trace_error_skipped": 0,
        "trace_error_fallback_simple": 0,
        "token_underflow_skipped": 0,
        "token_overflow_skipped": 0,
        "token_overflow_fallback_simple": 0,
        "metadata_quota_skipped": 0,
        "capped_after_write": 0,
    }


def write_easy_reasoning_dataset(
    frame: pd.DataFrame,
    experiment: GenerateExperimentConfig,
) -> dict[str, Path | dict[str, Path]]:
    """Render a problem dataframe into per-split/per-type JSONL SFT files.

    ``frame`` needs the problem type, question, raw answer and source id columns
    expected by the experiment configuration.  The function clears stale
    generated files for the target directory, processes each present split, and
    returns a manifest mapping split/type to the written paths plus the summary
    JSON.  Per-type quotas and token-overflow policies are applied while
    iterating so a 120K/40K corpus can be rebuilt in a stable order.
    """
    dataset_output_dir = Path(experiment.dataset_output_dir)
    runtime_output_dir = Path(experiment.runtime_output_dir)
    dataset_output_dir.mkdir(parents=True, exist_ok=True)
    runtime_output_dir.mkdir(parents=True, exist_ok=True)
    _clear_existing_generate_outputs(dataset_output_dir)
    prepared = _prepare_generate_frame(frame)

    artifact_paths: dict[str, Path | dict[str, Path]] = {}
    counts: dict[str, dict[str, int]] = {}
    generation_stats: dict[str, dict[str, dict[str, int]]] = {}
    for split_name in _resolve_present_splits(prepared):
        split_paths, split_counts, split_generation_stats = _process_generate_split(
            prepared=prepared,
            split_name=split_name,
            dataset_output_dir=dataset_output_dir,
            experiment=experiment,
        )
        if split_paths:
            artifact_paths[split_name] = split_paths
        if split_counts:
            counts[split_name] = split_counts
        if split_generation_stats:
            generation_stats[split_name] = split_generation_stats

    summary_path = _write_generate_summary(
        runtime_output_dir=runtime_output_dir,
        experiment=experiment,
        counts=counts,
        generation_stats=generation_stats,
    )
    artifact_paths["summary"] = summary_path
    return artifact_paths


def _clear_existing_generate_outputs(dataset_output_dir: Path) -> None:
    stale_summary_path = dataset_output_dir / "summary.json"
    if stale_summary_path.exists():
        stale_summary_path.unlink()
    for stale_pattern in ("*.jsonl", "*.jsonl.partial", "*.jsonl.progress.json"):
        for stale_path in dataset_output_dir.glob(stale_pattern):
            stale_path.unlink()
    for split_name in ("train", "val"):
        split_output_dir = dataset_output_dir / split_name
        if not split_output_dir.exists():
            continue
        for stale_pattern in ("*.jsonl", "*.jsonl.partial", "*.jsonl.progress.json"):
            for stale_path in split_output_dir.glob(stale_pattern):
                stale_path.unlink()


def _prepare_generate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    if "puzzle_type" not in prepared.columns:
        prepared["puzzle_type"] = prepared["prompt"].map(_classify_puzzle)
    if "split" not in prepared.columns:
        prepared["split"] = "train"
    prepared["split"] = prepared["split"].map(_normalize_generate_split)
    return prepared


def _process_generate_split(
    *,
    prepared: pd.DataFrame,
    split_name: str,
    dataset_output_dir: Path,
    experiment: GenerateExperimentConfig,
) -> tuple[dict[str, Path], dict[str, int], dict[str, dict[str, int]]]:
    split_subset = prepared[prepared["split"] == split_name]
    split_output_dir = dataset_output_dir / split_name
    split_output_dir.mkdir(parents=True, exist_ok=True)
    split_paths: dict[str, Path] = {}
    split_counts: dict[str, int] = {}
    split_generation_stats: dict[str, dict[str, int]] = {}
    for problem_type in experiment.problem_type_order:
        problem_type_config = experiment.problem_types[problem_type]
        subset = split_subset[split_subset["puzzle_type"] == problem_type]
        if subset.empty:
            continue
        if experiment.incremental_record_write:
            output_path, written_count, problem_generation_stats = (
                _build_and_write_records_for_problem_type_incremental(
                    subset=subset,
                    problem_type=problem_type,
                    problem_type_config=problem_type_config,
                    experiment=experiment,
                    split_name=split_name,
                    split_output_dir=split_output_dir,
                )
            )
            if any(value > 0 for value in problem_generation_stats.values()):
                split_generation_stats[problem_type] = problem_generation_stats
            if output_path is None:
                continue
            split_paths[problem_type] = output_path
            split_counts[problem_type] = written_count
            continue
        records, problem_generation_stats = _build_records_for_problem_type(
            subset=subset,
            problem_type=problem_type,
            problem_type_config=problem_type_config,
            experiment=experiment,
            split_name=split_name,
        )
        if any(value > 0 for value in problem_generation_stats.values()):
            split_generation_stats[problem_type] = problem_generation_stats
        if not records:
            continue
        output_path = _write_jsonl_records(
            split_output_dir=split_output_dir,
            problem_type=problem_type,
            records=records,
        )
        split_paths[problem_type] = output_path
        split_counts[problem_type] = len(records)
    return split_paths, split_counts, split_generation_stats


def _write_generate_summary(
    *,
    runtime_output_dir: Path,
    experiment: GenerateExperimentConfig,
    counts: dict[str, dict[str, int]],
    generation_stats: dict[str, dict[str, dict[str, int]]],
) -> Path:
    summary_path = runtime_output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "name": experiment.name,
                "schema_version": experiment.schema_version,
                "template": experiment.template_name,
                "reasoning_mode": experiment.reasoning_mode,
                "counts": counts,
                "generation_stats": generation_stats,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary_path


def _build_records_for_problem_type(
    *,
    subset: pd.DataFrame,
    problem_type: str,
    problem_type_config: ProblemTypeConfig,
    experiment: GenerateExperimentConfig,
    split_name: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    problem_generation_stats = _empty_generation_stats()
    build_kwargs_list = [
        _build_record_kwargs_for_row(
            row=row,
            problem_type=problem_type,
            problem_type_config=problem_type_config,
            experiment=experiment,
            split_name=split_name,
        )
        for row in subset.itertuples(index=False)
    ]
    if experiment.n_jobs == 1 or len(build_kwargs_list) <= 1:
        build_results = [
            _build_single_record_for_problem_type(
                build_kwargs=build_kwargs,
                split_name=split_name,
                experiment=experiment,
            )
            for build_kwargs in build_kwargs_list
        ]
    else:
        build_results = Parallel(n_jobs=experiment.n_jobs, prefer="processes", batch_size="auto")(
            delayed(_build_single_record_for_problem_type)(
                build_kwargs=build_kwargs,
                split_name=split_name,
                experiment=experiment,
            )
            for build_kwargs in build_kwargs_list
        )

    records: list[dict[str, Any]] = []
    for record, row_stats in build_results:
        _merge_generation_stats(problem_generation_stats, row_stats)
        if record is not None:
            records.append(record)
    records, metadata_quota_skipped = _apply_metadata_slot_quota(
        records,
        experiment=experiment,
        split_name=split_name,
    )
    if metadata_quota_skipped:
        problem_generation_stats["metadata_quota_skipped"] += metadata_quota_skipped
        problem_generation_stats["written"] = len(records)
    max_written_records = _resolve_max_written_records_for_split(experiment, split=split_name)
    if max_written_records is not None and len(records) > max_written_records:
        capped_count = len(records) - max_written_records
        records = records[:max_written_records]
        problem_generation_stats["written"] = len(records)
        problem_generation_stats["capped_after_write"] += capped_count
    return records, problem_generation_stats


def _build_and_write_records_for_problem_type_incremental(
    *,
    subset: pd.DataFrame,
    problem_type: str,
    problem_type_config: ProblemTypeConfig,
    experiment: GenerateExperimentConfig,
    split_name: str,
    split_output_dir: Path,
) -> tuple[Path | None, int, dict[str, int]]:
    problem_generation_stats = _empty_generation_stats()
    final_path = split_output_dir / f"{problem_type}.jsonl"
    partial_path = final_path.with_suffix(final_path.suffix + ".partial")
    progress_path = final_path.with_suffix(final_path.suffix + ".progress.json")
    partial_path.unlink(missing_ok=True)
    progress_path.unlink(missing_ok=True)

    quota_slot = _resolve_metadata_quota_slot_for_split(experiment, split=split_name)
    quota = _resolve_metadata_quota_for_split(experiment, split=split_name)
    quota_counts = {key: 0 for key in quota}
    max_written_records = _resolve_max_written_records_for_split(experiment, split=split_name)
    total_count = len(subset)
    processed_count = 0
    written_count = 0

    _write_incremental_progress(
        progress_path=progress_path,
        status="running",
        split_name=split_name,
        problem_type=problem_type,
        processed_count=processed_count,
        total_count=total_count,
        written_count=written_count,
        target_written_count=max_written_records,
        problem_generation_stats=problem_generation_stats,
        quota_counts=quota_counts,
        partial_path=partial_path,
        final_path=final_path,
    )
    try:
        with partial_path.open("w", encoding="utf-8", buffering=1) as partial_file:
            build_results = _iter_build_results_for_problem_type(
                subset=subset,
                problem_type=problem_type,
                problem_type_config=problem_type_config,
                experiment=experiment,
                split_name=split_name,
            )
            with tqdm(
                build_results,
                total=total_count,
                desc=f"{split_name}/{problem_type}",
                unit="row",
                dynamic_ncols=True,
            ) as progress:
                _set_incremental_tqdm_postfix(
                    progress=progress,
                    written_count=written_count,
                    problem_generation_stats=problem_generation_stats,
                )
                for record, row_stats in progress:
                    processed_count += 1
                    _merge_generation_stats(problem_generation_stats, row_stats)
                    if record is not None:
                        quota_value = (
                            _record_metadata_slot(record, quota_slot) if quota_slot is not None else None
                        )
                        if quota and (
                            quota_value not in quota or quota_counts[quota_value] >= quota[quota_value]
                        ):
                            problem_generation_stats["metadata_quota_skipped"] += 1
                            problem_generation_stats["written"] -= 1
                        elif max_written_records is not None and written_count >= max_written_records:
                            problem_generation_stats["capped_after_write"] += 1
                            problem_generation_stats["written"] -= 1
                        else:
                            if quota and quota_value is not None:
                                quota_counts[quota_value] += 1
                            partial_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                            written_count += 1
                            if max_written_records is not None and written_count >= max_written_records:
                                break

                    if processed_count % experiment.progress_interval_records == 0:
                        _flush_incremental_file(partial_file)
                        _write_incremental_progress(
                            progress_path=progress_path,
                            status="running",
                            split_name=split_name,
                            problem_type=problem_type,
                            processed_count=processed_count,
                            total_count=total_count,
                            written_count=written_count,
                            target_written_count=max_written_records,
                            problem_generation_stats=problem_generation_stats,
                            quota_counts=quota_counts,
                            partial_path=partial_path,
                            final_path=final_path,
                        )
                        _set_incremental_tqdm_postfix(
                            progress=progress,
                            written_count=written_count,
                            problem_generation_stats=problem_generation_stats,
                        )
                _set_incremental_tqdm_postfix(
                    progress=progress,
                    written_count=written_count,
                    problem_generation_stats=problem_generation_stats,
                )

            _flush_incremental_file(partial_file)
    except Exception:
        _write_incremental_progress(
            progress_path=progress_path,
            status="failed",
            split_name=split_name,
            problem_type=problem_type,
            processed_count=processed_count,
            total_count=total_count,
            written_count=written_count,
            target_written_count=max_written_records,
            problem_generation_stats=problem_generation_stats,
            quota_counts=quota_counts,
            partial_path=partial_path,
            final_path=final_path,
        )
        raise

    if written_count:
        partial_path.replace(final_path)
    else:
        partial_path.unlink(missing_ok=True)
    _write_incremental_progress(
        progress_path=progress_path,
        status="complete",
        split_name=split_name,
        problem_type=problem_type,
        processed_count=processed_count,
        total_count=total_count,
        written_count=written_count,
        target_written_count=max_written_records,
        problem_generation_stats=problem_generation_stats,
        quota_counts=quota_counts,
        partial_path=partial_path,
        final_path=final_path,
    )
    return (final_path if written_count else None), written_count, problem_generation_stats


def _iter_build_results_for_problem_type(
    *,
    subset: pd.DataFrame,
    problem_type: str,
    problem_type_config: ProblemTypeConfig,
    experiment: GenerateExperimentConfig,
    split_name: str,
) -> Any:
    build_kwargs_iter = (
        _build_record_kwargs_for_row(
            row=row,
            problem_type=problem_type,
            problem_type_config=problem_type_config,
            experiment=experiment,
            split_name=split_name,
        )
        for row in subset.itertuples(index=False)
    )
    if experiment.n_jobs == 1 or len(subset) <= 1:
        for build_kwargs in build_kwargs_iter:
            yield _build_single_record_for_problem_type(
                build_kwargs=build_kwargs,
                split_name=split_name,
                experiment=experiment,
            )
        return

    build_results = Parallel(
        n_jobs=experiment.n_jobs,
        prefer="processes",
        batch_size="auto",
        return_as="generator",
    )(
        delayed(_build_single_record_for_problem_type)(
            build_kwargs=build_kwargs,
            split_name=split_name,
            experiment=experiment,
        )
        for build_kwargs in build_kwargs_iter
    )
    yield from build_results


def _flush_incremental_file(partial_file: Any) -> None:
    partial_file.flush()
    os.fsync(partial_file.fileno())


def _set_incremental_tqdm_postfix(
    *,
    progress: Any,
    written_count: int,
    problem_generation_stats: dict[str, int],
) -> None:
    progress.set_postfix(
        written=written_count,
        trace=problem_generation_stats["trace"],
        skipped=problem_generation_stats["skipped"],
    )


def _write_incremental_progress(
    *,
    progress_path: Path,
    status: str,
    split_name: str,
    problem_type: str,
    processed_count: int,
    total_count: int,
    written_count: int,
    target_written_count: int | None,
    problem_generation_stats: dict[str, int],
    quota_counts: dict[str, int],
    partial_path: Path,
    final_path: Path,
) -> None:
    payload = {
        "status": status,
        "split": split_name,
        "problem_type": problem_type,
        "processed": processed_count,
        "total": total_count,
        "written": written_count,
        "target_written": target_written_count,
        "generation_stats": problem_generation_stats,
        "quota_counts": quota_counts,
        "partial_path": str(partial_path),
        "final_path": str(final_path),
    }
    tmp_path = progress_path.with_suffix(progress_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(progress_path)


def _apply_metadata_slot_quota(
    records: list[dict[str, Any]],
    *,
    experiment: GenerateExperimentConfig,
    split_name: str,
) -> tuple[list[dict[str, Any]], int]:
    slot = _resolve_metadata_quota_slot_for_split(experiment, split=split_name)
    remaining = dict(_resolve_metadata_quota_for_split(experiment, split=split_name) or {})
    if slot is None or not remaining:
        return records, 0
    selected = []
    for record in records:
        key = _record_metadata_slot(record, slot)
        if key in remaining and remaining[key] > 0:
            selected.append(record)
            remaining[key] -= 1
    return selected, len(records) - len(selected)


def _record_metadata_slot(record: dict[str, Any], slot_name: str) -> str | None:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        return None
    slots = metadata.get("slots")
    if not isinstance(slots, dict):
        return None
    value = slots.get(slot_name)
    return None if value is None else str(value)


def _build_single_record_for_problem_type(
    *,
    build_kwargs: dict[str, Any],
    split_name: str,
    experiment: GenerateExperimentConfig,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Build one record for a single problem type row."""
    problem_generation_stats = _empty_generation_stats()
    record, generation_kind = _build_record_with_trace_error_policy(
        build_kwargs=build_kwargs,
        split_name=split_name,
        experiment=experiment,
        problem_generation_stats=problem_generation_stats,
    )
    record, generation_kind = _apply_completion_token_policy(
        record=record,
        generation_kind=generation_kind,
        build_kwargs=build_kwargs,
        split_name=split_name,
        experiment=experiment,
        problem_generation_stats=problem_generation_stats,
    )
    if generation_kind in problem_generation_stats:
        problem_generation_stats[generation_kind] += 1
    if record is not None:
        problem_generation_stats["written"] += 1
    return record, problem_generation_stats


def _merge_generation_stats(target: dict[str, int], source: dict[str, int]) -> None:
    for key, value in source.items():
        target[key] = target.get(key, 0) + value


def _build_record_kwargs_for_row(
    *,
    row: object,
    problem_type: str,
    problem_type_config: ProblemTypeConfig,
    experiment: GenerateExperimentConfig,
    split_name: str,
) -> dict[str, Any]:
    return {
        "problem_type": problem_type,
        "question": str(getattr(row, "prompt")),
        "raw_answer": str(getattr(row, "answer")),
        "source_id": str(getattr(row, "id")),
        "schema_version": experiment.schema_version,
        "template_name": experiment.template_name,
        "template_path": (
            Path(problem_type_config.template_path) if problem_type_config.template_path is not None else None
        ),
        "subtype_template_paths": {
            key: Path(value) for key, value in problem_type_config.subtype_template_paths.items()
        },
        "reasoning_mode": problem_type_config.reasoning_mode or experiment.reasoning_mode,
        "reasoning_builder_key": problem_type_config.reasoning_builder_key,
        "numeric24_priority_profile": problem_type_config.numeric24_priority_profile,
        "structured_failure_mode": _resolve_structured_failure_mode_for_split(
            problem_type_config,
            split=split_name,
        ),
        "simple_template_path": (
            Path(experiment.simple_template_path) if experiment.simple_template_path is not None else None
        ),
        "split": split_name,
        "prompt_template": experiment.prompt_template,
        "answer_template": experiment.answer_template,
    }


def _build_record_with_trace_error_policy(
    *,
    build_kwargs: dict[str, Any],
    split_name: str,
    experiment: GenerateExperimentConfig,
    problem_generation_stats: dict[str, int],
) -> tuple[dict[str, Any] | None, str]:
    try:
        return _build_easy_reasoning_record_with_status(**build_kwargs)
    except Exception:
        overflow_mode = _resolve_token_overflow_mode_for_split(experiment, split=split_name)
        if overflow_mode == "simple":
            problem_generation_stats["trace_error_fallback_simple"] += 1
            return _build_simple_fallback_record(build_kwargs)
        if overflow_mode == "skip":
            problem_generation_stats["trace_error_skipped"] += 1
            return None, "skipped"
        raise


def _apply_completion_token_policy(
    *,
    record: dict[str, Any] | None,
    generation_kind: str,
    build_kwargs: dict[str, Any],
    split_name: str,
    experiment: GenerateExperimentConfig,
    problem_generation_stats: dict[str, int],
) -> tuple[dict[str, Any] | None, str]:
    if record is None:
        return record, generation_kind
    assistant_output = _assistant_output_text(record)
    overflow_mode = _resolve_token_overflow_mode_for_split(experiment, split=split_name)
    if (
        experiment.max_completion_tokens is not None
        and overflow_mode is not None
        and _is_obviously_over_completion_token_limit(
            assistant_output,
            max_completion_tokens=experiment.max_completion_tokens,
        )
    ):
        return _apply_completion_token_overflow_mode(
            build_kwargs=build_kwargs,
            overflow_mode=overflow_mode,
            problem_generation_stats=problem_generation_stats,
        )

    completion_tokens = count_text_tokens(assistant_output)
    _annotate_completion_token_count(record, completion_tokens)
    min_completion_tokens = _resolve_min_completion_tokens_for_split(experiment, split=split_name)
    if min_completion_tokens is not None and completion_tokens < min_completion_tokens:
        problem_generation_stats["token_underflow_skipped"] += 1
        return None, "skipped"
    if experiment.max_completion_tokens is None:
        return record, generation_kind
    if completion_tokens <= experiment.max_completion_tokens:
        return record, generation_kind

    if overflow_mode is None:
        return record, generation_kind
    return _apply_completion_token_overflow_mode(
        build_kwargs=build_kwargs,
        overflow_mode=overflow_mode,
        problem_generation_stats=problem_generation_stats,
        completion_tokens=completion_tokens,
        max_completion_tokens=experiment.max_completion_tokens,
    )


def _is_obviously_over_completion_token_limit(text: str, *, max_completion_tokens: int) -> bool:
    return len(text) > max_completion_tokens * TOKEN_OVERFLOW_CHAR_GUARD_FACTOR


def _apply_completion_token_overflow_mode(
    *,
    build_kwargs: dict[str, Any],
    overflow_mode: str,
    problem_generation_stats: dict[str, int],
    completion_tokens: int | None = None,
    max_completion_tokens: int | None = None,
) -> tuple[dict[str, Any] | None, str]:
    if overflow_mode == "skip":
        problem_generation_stats["token_overflow_skipped"] += 1
        return None, "skipped"
    if overflow_mode == "simple":
        problem_generation_stats["token_overflow_fallback_simple"] += 1
        fallback_record, fallback_kind = _build_simple_fallback_record(build_kwargs)
        if fallback_record is not None:
            _annotate_completion_token_count(
                fallback_record, count_text_tokens(_assistant_output_text(fallback_record))
            )
            _annotate_fallback_reason(fallback_record, "token_overflow")
        return fallback_record, fallback_kind
    if overflow_mode == "error":
        if completion_tokens is None or max_completion_tokens is None:
            raise ValueError("completion token count exceeds limit")
        raise ValueError(
            f"completion token count exceeds limit: {completion_tokens} > {max_completion_tokens}"
        )
    raise ValueError(f"Unsupported token_overflow_mode: {overflow_mode}")


def _build_simple_fallback_record(build_kwargs: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    fallback_kwargs = dict(build_kwargs)
    fallback_kwargs["reasoning_mode"] = "simple"
    fallback_kwargs["reasoning_builder_key"] = None
    fallback_kwargs["structured_failure_mode"] = None
    fallback_kwargs["template_path"] = None
    return _build_easy_reasoning_record_with_status(**fallback_kwargs)


def _assistant_output_text(record: dict[str, Any]) -> str:
    messages = record.get("messages", [])
    if not isinstance(messages, list) or len(messages) < 2:
        return ""
    assistant = messages[1]
    if not isinstance(assistant, dict):
        return ""
    return f"{assistant.get('reasoning_content', '')}\n{assistant.get('content', '')}".strip()


def _annotate_completion_token_count(record: dict[str, Any], completion_tokens: int) -> None:
    metadata = record.setdefault("metadata", {})
    if isinstance(metadata, dict):
        metadata["completion_token_count"] = completion_tokens


def _annotate_fallback_reason(record: dict[str, Any], reason: str) -> None:
    metadata = record.setdefault("metadata", {})
    if isinstance(metadata, dict):
        metadata["fallback_reason"] = reason


def _write_jsonl_records(
    *,
    split_output_dir: Path,
    problem_type: str,
    records: list[dict[str, Any]],
) -> Path:
    output_path = split_output_dir / f"{problem_type}.jsonl"
    output_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    return output_path


def render_reasoning_template(template_path: Path, variables: dict[str, Any]) -> str:
    """Render one Jinja2 trace template with strict undefined-variable checks.

    ``keep_trailing_newline`` and the explicit strip keep trace boundaries
    deterministic.  The two prior-mode numeric templates additionally collapse
    runs of blank lines produced by optional sections.
    """
    environment = Environment(
        autoescape=False,
        extensions=["jinja2.ext.do"],
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    template = environment.from_string(template_path.read_text(encoding="utf-8"))
    rendered = template.render(**variables).strip()
    if template_path.name in {
        "trace_reasoning_numeric24_prior_mode_en_v1.j2",
        "trace_reasoning_numeric24_prior_mode_refresh_en_v1.j2",
    }:
        rendered = re.sub(r"\n{3,}", "\n\n", rendered)
    return rendered


def render_inline_template(template_text: str, variables: dict[str, Any]) -> str:
    """Render a template supplied as text (used for config-provided prompts)."""
    environment = Environment(
        autoescape=False,
        extensions=["jinja2.ext.do"],
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    return environment.from_string(template_text).render(**variables)


def _build_numeral_system_payload(*, question: str, raw_answer: str) -> dict[str, Any]:
    details = build_numeral_reasoning_details(question)
    if details is None:
        raise ValueError("Could not extract query number for numeral_system.")
    return {
        "generation_kind": "trace",
        "answer": details.prediction,
        "template_variables": asdict(details),
        "slots": {
            "query_number": details.query_number,
        },
    }


def _build_reasoning_payload(
    *,
    problem_type: str,
    question: str,
    raw_answer: str,
    reasoning_mode: str,
    reasoning_builder_key: str | None,
    numeric24_priority_profile: str | None,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
    template_path: Path | None,
    subtype_template_paths: dict[str, Path] | None,
) -> dict[str, Any]:
    """Dispatch the task family to its solver payload builder."""
    if reasoning_mode in {"none", "simple"}:
        return {
            "generation_kind": "direct",
            "template_variables": {
                "raw_answer": raw_answer,
            },
            "slots": {},
        }

    builders = {
        "bit_manipulation": _build_bit_manipulation_payload,
        "numeral_system": _build_numeral_system_payload,
        "equation_transformation": _build_equation_transformation_payload,
        "text_cipher": _build_text_cipher_payload,
        "unit_conversion": _build_unit_conversion_payload,
        "physics_gravity": _build_physics_gravity_payload,
    }
    builder = builders.get(problem_type)
    if builder is None:
        if simple_template_path is not None:
            return {
                "generation_kind": "direct",
                "reasoning_mode": "simple",
                "template_variables": {
                    "raw_answer": raw_answer,
                },
                "slots": {},
            }
        raise ValueError(f"Unsupported problem_type: {problem_type}")
    if problem_type == "equation_transformation":
        return builder(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=reasoning_builder_key,
            numeric24_priority_profile=numeric24_priority_profile,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    return builder(question=question, raw_answer=raw_answer)


def _build_bit_manipulation_payload(*, question: str, raw_answer: str) -> dict[str, Any]:
    result = solve_bit_manipulation(question)
    if result is None or result.prediction is None:
        raise ValueError("Could not solve bit_manipulation prompt.")
    return {
        "generation_kind": "trace",
        "answer": result.prediction,
        "template_variables": asdict(result),
        "slots": {
            "solver_key": "bit_manipulation",
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": result.prediction == raw_answer,
            "selected_rule_name": "rule_vector("
            + ", ".join(f"o{m.output_bit}={m.rule_name}" for m in result.rule_matches)
            + ")",
        },
    }


def _build_text_cipher_payload(*, question: str, raw_answer: str) -> dict[str, Any]:
    result = solve_text_cipher(question)
    if result is None or result.prediction is None:
        raise ValueError("Could not solve text_cipher prompt.")
    return {
        "generation_kind": "trace",
        "answer": result.prediction,
        "template_variables": asdict(result),
        "slots": {
            "solver_key": "text_cipher",
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": result.prediction == raw_answer,
        },
    }


def _build_structured_failure_payload(
    *,
    raw_answer: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any] | None:
    if structured_failure_mode is None:
        if simple_template_path is None:
            return None
        return {
            "generation_kind": "fallback_simple",
            "reasoning_mode": "simple",
            "template_variables": {
                "raw_answer": raw_answer,
            },
            "slots": {},
        }
    if structured_failure_mode in {"simple", "trace_anyway"}:
        if simple_template_path is None:
            raise ValueError("simple_template_path is required when structured_failure_mode is simple.")
        return {
            "generation_kind": "fallback_simple",
            "reasoning_mode": "simple",
            "template_variables": {
                "raw_answer": raw_answer,
            },
            "slots": {},
        }
    if structured_failure_mode == "skip":
        return {
            "generation_kind": "skipped",
            "skip_record": True,
        }
    if structured_failure_mode == "error":
        return None
    raise ValueError(f"Unsupported structured_failure_mode: {structured_failure_mode}")


def _build_equation_transformation_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str | None,
    numeric24_priority_profile: str | None,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    configure_numeric24_priority_profile(numeric24_priority_profile)

    effective_builder_key = reasoning_builder_key or "numeric24_trace"
    if effective_builder_key not in {
        "numeric24_trace",
        "numeric24_prior_mode",
        "pure_join_only",
        "symbolic_reducer",
        "symbolic_reducer_exhaustive_upto4",
        "symbolic_reducer_prefix",
        "symbolic_reducer_search_order_tuple_state",
        "pure_symbol_small_row_residual",
        "pure_symbol_small_row_residual_v4",
        "pure_symbol_small_row_residual_v5",
        "pure_symbol_small_row_residual_v6",
        "pure_symbol_small_row_residual_v7",
        "pure_symbol_small_row_residual_v8",
        "symbolic_reducer_forced_flip_sub_prefix_once",
        "symbolic_reducer_forced_flip_sub_prefix_tuple_state_once",
        "symbolic_reducer_forced_flip_sub_prefix_tuple_state_step2_status",
    }:
        raise ValueError(
            f"Unknown equation_transformation reasoning_builder_key: {effective_builder_key}"
        )

    if effective_builder_key == "pure_join_only":
        return _build_equation_transformation_pure_join_only_payload(
            question=question,
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    if effective_builder_key in {
        "pure_symbol_small_row_residual",
        "pure_symbol_small_row_residual_v4",
        "pure_symbol_small_row_residual_v5",
        "pure_symbol_small_row_residual_v6",
        "pure_symbol_small_row_residual_v7",
        "pure_symbol_small_row_residual_v8",
    }:
        return _build_equation_transformation_pure_symbol_small_row_residual_payload(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=effective_builder_key,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    if effective_builder_key == "numeric24_prior_mode":
        payload = build_numeric24_prior_mode_reasoning_payload(
            question,
            raw_answer,
            allow_answer_mismatch=structured_failure_mode == "trace_anyway",
        )
    else:
        payload = build_numeric24_reasoning_payload(question, raw_answer)
    if payload is None:
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError(
            "Could not align equation_transformation structured reasoning with expected answer."
        )

    return {
        "generation_kind": "trace",
        "template_variables": payload,
        "slots": {
            "reasoning_builder_key": effective_builder_key,
            "solver_key": "equation_transformation_numeric24",
            "selected_rule_name": payload["selected_rule_name"],
            "selected_mode_name": payload["selected_mode_name"],
            "solver_prediction": payload.get("solver_prediction"),
            "answer_matches_solver_prediction": payload.get("answer_matches_solver_prediction", True),
        },
    }


def _build_equation_transformation_pure_symbol_small_row_residual_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    version = reasoning_builder_key.removeprefix("pure_symbol_small_row_residual_")
    solve = solve_equation_transformation_pure_symbol_small_row_residual_result
    if version in {"v4", "v5", "v6", "v7", "v8"}:
        options = {} if version == "v4" else {"trace_variant": version}
        result = solve(
            question, config=PureSymbolSmallRowResidualConfig(branch_residual_valids=True, **options)
        )
    else:
        result = solve(question)
    answer_matches_solver_prediction = result.prediction == raw_answer
    if result.trace_kind == "message":
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError(
            "equation_transformation pure_symbol_small_row_residual trace returned a message."
        )
    if not answer_matches_solver_prediction and structured_failure_mode != "trace_anyway":
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError(
            "Could not align equation_transformation pure_symbol_small_row_residual trace with expected answer."
        )

    return {
        "generation_kind": "trace",
        "template_variables": build_pure_symbol_small_row_residual_template_variables(result),
        "slots": {
            "reasoning_builder_key": reasoning_builder_key,
            "solver_key": "equation_transformation_pure_symbol_small_row_residual",
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": answer_matches_solver_prediction,
            "pure_symbol_small_row_residual_trace_kind": result.trace_kind,
            "pure_symbol_small_row_residual_answer_family": (
                "join_answer" if result.trace_kind == "direct_join" else "non_join_answer"
            ),
        },
    }


def _build_equation_transformation_pure_join_only_payload(
    *,
    question: str,
    raw_answer: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    result = solve_equation_transformation_pure_join_only_details(question)
    answer_matches_solver_prediction = result.prediction == raw_answer
    if not answer_matches_solver_prediction and structured_failure_mode != "trace_anyway":
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("Could not align equation_transformation pure_join_only trace with expected answer.")

    return {
        "generation_kind": "trace",
        "template_variables": {
            "trace_lines": list(result.trace_lines),
        },
        "slots": {
            "reasoning_builder_key": "pure_join_only",
            "solver_key": "equation_transformation_pure_join_only",
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": answer_matches_solver_prediction,
        },
    }


def _build_unit_conversion_payload(*, question: str, raw_answer: str) -> dict[str, Any]:
    details = build_unit_conversion_reasoning_details(question)
    if details is None:
        raise ValueError("Could not extract unit_conversion observation or query.")
    return {
        "generation_kind": "trace",
        "answer": details.prediction,
        "template_variables": asdict(details),
        "slots": {
            "query_value": float(details.query_value_text),
            "factor": float(details.median_factor_text),
        },
    }


def _build_physics_gravity_payload(*, question: str, raw_answer: str) -> dict[str, Any]:
    details = build_gravity_reasoning_details(question)
    if details is None:
        raise ValueError("Could not extract physics_gravity observation or query.")
    return {
        "generation_kind": "trace",
        "answer": details.prediction,
        "template_variables": asdict(details),
        "slots": {
            "query_time_sec": float(details.query_time_text),
            "gravity": float(details.median_k_text),
            "k": float(details.median_k_text),
        },
    }


def _render_generate_prompt(
    *,
    prompt: str,
    prompt_template: str,
    source_id: str,
    answer: str,
) -> str:
    stripped_prompt = str(prompt).rstrip()
    if BOXED_USER_INSTRUCTION in stripped_prompt:
        return stripped_prompt
    return render_inline_template(
        prompt_template,
        {
            "prompt": stripped_prompt,
            "answer": answer,
            "id": source_id,
        },
    ).rstrip()


def _render_generate_answer(
    *,
    answer: str,
    answer_template: str,
    prompt: str,
    source_id: str,
) -> str:
    return render_inline_template(
        answer_template,
        {
            "answer": answer,
            "prompt": prompt,
            "id": source_id,
        },
    ).strip()


def _build_sft_messages(*, question: str, reasoning: str, answer: str) -> list[dict[str, str]]:
    """Keep reasoning and answer fields separate so the chat template inserts channel boundaries cleanly."""
    return [
        {
            "role": "user",
            "content": str(question),
        },
        {
            "role": "assistant",
            "reasoning_content": str(reasoning),
            "content": str(answer),
        },
    ]


def _strip_boxed_answer(answer: str) -> str:
    stripped_answer = str(answer).strip()
    match = BOXED_ANSWER_PATTERN.fullmatch(stripped_answer)
    if match is None:
        return stripped_answer
    return match.group("answer").strip()


def _render_reasoning(
    *,
    reasoning_mode: str,
    template_variables: dict[str, Any],
    template_path: Path | None,
    subtype_template_paths: dict[str, Path] | None,
    subtype: str | None,
    simple_template_path: Path | None,
) -> str:
    if reasoning_mode == "none":
        return ""
    if reasoning_mode == "simple":
        if simple_template_path is None:
            raise ValueError("simple_template_path is required for simple reasoning mode.")
        return render_reasoning_template(simple_template_path, template_variables)
    if reasoning_mode == "structured":
        effective_template_path = _resolve_template_path(
            template_path=template_path,
            subtype_template_paths=subtype_template_paths,
            subtype=subtype,
        )
        return render_reasoning_template(effective_template_path, template_variables)
    raise ValueError(f"Unsupported reasoning_mode: {reasoning_mode}")


def _resolve_template_path(
    *,
    template_path: Path | None,
    subtype_template_paths: dict[str, Path] | None,
    subtype: str | None,
) -> Path:
    if subtype is not None and subtype_template_paths:
        resolved = subtype_template_paths.get(subtype)
        if resolved is not None:
            return resolved
    if template_path is None:
        raise ValueError("Could not resolve template path.")
    return template_path


@lru_cache(maxsize=1)
def _load_local_tokenizer():
    if not LOCAL_TOKENIZER_PATH.is_file():
        return None
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(LOCAL_TOKENIZER_PATH))


def count_text_tokens(text: str) -> int:
    """Count Gemma tokens when the local tokenizer exists, else whitespace words."""
    tokenizer = _load_local_tokenizer()
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    return len(text.split())

__all__ = [
    "BOXED_ANSWER_PATTERN",
    "BOXED_USER_INSTRUCTION",
    "GenerateExperimentConfig",
    "ProblemTypeConfig",
    "build_easy_reasoning_record",
    "count_text_tokens",
    "render_inline_template",
    "render_reasoning_template",
    "write_easy_reasoning_dataset",
]
