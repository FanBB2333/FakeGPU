from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ._calibration_cuda import (
    build_cuda_serving_sample,
    measure_transformers_serving_sample,
)
from ._calibration_protocol import (
    CalibrationError,
    SERVING_SAMPLE_SCHEMA_VERSION,
    _SERVING_SAMPLE_MARKER,
    _normalize_runner_command,
    _parse_peak_samples,
    _parse_serving_runner_sample,
    _phase_set_mismatch,
    _runner_diagnostic,
    _serving_plan_observation_context,
    _serving_sample_plan_path,
    _target_memory_bytes,
    _validate_serving_runner_sample,
)
from ._cli import (
    add_json_path_argument,
    add_strict_argument,
    command_prog,
    emit_json_report,
    usage_error,
)
from .structured_io import load_mapping, write_json


COMPARISON_SCHEMA_VERSION = "fakegpu.calibration_comparison.v1"
BUNDLE_SCHEMA_VERSION = "fakegpu.workload_calibration_bundle.v1"
VERIFICATION_SCHEMA_VERSION = "fakegpu.calibration_verification.v1"
SERVING_OBSERVATION_SCHEMA_VERSION = (
    "fakegpu.serving_memory_observation.v1"
)
SERVING_LATENCY_COMPARISON_SCHEMA_VERSION = (
    "fakegpu.serving_latency_comparison.v1"
)
SERVING_LATENCY_VERIFICATION_SCHEMA_VERSION = (
    "fakegpu.serving_latency_verification.v1"
)
def compare_memory_reports(
    prediction: Mapping[str, Any],
    observation: Mapping[str, Any],
    *,
    workload: str | None = None,
) -> dict[str, Any]:
    """Compare phase-aware memory predictions with observed peaks.

    The extractor accepts FakeGPU static/LLM/preflight reports, real-GPU
    calibration reports and bundles, and a small generic ``memory_timeline``
    contract. Matching is exact by phase first and falls back to each report's
    canonical peak when the schemas expose different phase names.
    """

    predicted = _memory_points(prediction, role="prediction", workload=workload)
    observed = _memory_points(observation, role="observation", workload=workload)
    pairs = _match_points(predicted, observed)
    if not pairs:
        raise CalibrationError(
            "prediction and observation contain no comparable memory peaks"
        )

    comparisons = []
    absolute_errors: list[int] = []
    signed_errors: list[int] = []
    mape_values: list[float] = []
    underestimates_percent: list[float] = []
    interval_results: list[bool] = []
    ratios: list[float] = []
    for phase, predicted_point, observed_point in pairs:
        predicted_bytes = int(predicted_point["bytes"])
        observed_bytes = int(observed_point["bytes"])
        signed_error = predicted_bytes - observed_bytes
        absolute_error = abs(signed_error)
        interval = predicted_point.get("interval")
        within_interval = None
        if isinstance(interval, Mapping):
            lower = interval.get("lower")
            upper = interval.get("upper")
            if lower is not None and upper is not None:
                within_interval = int(lower) <= observed_bytes <= int(upper)
        signed_errors.append(signed_error)
        absolute_errors.append(absolute_error)
        if observed_bytes > 0:
            mape_values.append(absolute_error / observed_bytes)
            underestimates_percent.append(
                max(0.0, (observed_bytes - predicted_bytes) / observed_bytes * 100)
            )
        if within_interval is not None:
            interval_results.append(within_interval)
        if predicted_bytes > 0:
            ratios.append(observed_bytes / predicted_bytes)
        comparisons.append(
            {
                "phase": phase,
                "predicted_bytes": predicted_bytes,
                "observed_bytes": observed_bytes,
                "signed_error_bytes": signed_error,
                "absolute_error_bytes": absolute_error,
                "absolute_percentage_error": (
                    absolute_error / observed_bytes
                    if observed_bytes > 0
                    else None
                ),
                "prediction_to_observation_ratio": (
                    predicted_bytes / observed_bytes
                    if observed_bytes > 0
                    else None
                ),
                "prediction_source": predicted_point["source"],
                "observation_source": observed_point["source"],
                "prediction_interval_bytes": (
                    dict(interval) if isinstance(interval, Mapping) else None
                ),
                "observation_within_prediction_interval": within_interval,
            }
        )

    recommended_margin = max(0, max(-value for value in signed_errors))
    recommended_factor = max([1.0, *ratios])
    attribution = _attribute_error(
        prediction=prediction,
        observation=observation,
        comparisons=comparisons,
    )
    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "workload": workload,
        "prediction_schema_version": prediction.get("schema_version"),
        "observation_schema_version": observation.get("schema_version"),
        "dimensions": {
            "prediction": _report_dimensions(prediction),
            "observation": _report_dimensions(observation),
        },
        "comparisons": comparisons,
        "summary": {
            "phase_count": len(comparisons),
            "mean_absolute_error_bytes": int(
                round(statistics.fmean(absolute_errors))
            ),
            "max_absolute_error_bytes": max(absolute_errors),
            "mean_absolute_percentage_error": (
                statistics.fmean(mape_values) if mape_values else None
            ),
            "median_absolute_percentage_error_percent": (
                statistics.median(mape_values) * 100
                if mape_values
                else None
            ),
            "p95_absolute_percentage_error_percent": (
                _percentile(mape_values, 0.95) * 100
                if mape_values
                else None
            ),
            "max_absolute_percentage_error_percent": (
                max(mape_values) * 100 if mape_values else None
            ),
            "max_underestimate_percent": max(
                underestimates_percent,
                default=0.0,
            ),
            "prediction_interval_coverage_percent": (
                sum(interval_results) / len(interval_results) * 100
                if interval_results
                else None
            ),
            "worst_phase": max(
                comparisons,
                key=lambda item: int(item["absolute_error_bytes"]),
            )["phase"],
            "underprediction_phase_count": sum(
                value < 0 for value in signed_errors
            ),
            "overprediction_phase_count": sum(
                value > 0 for value in signed_errors
            ),
            "recommended_memory_safety_margin_bytes": recommended_margin,
            "recommended_memory_safety_factor": recommended_factor,
        },
        "error_attribution": attribution,
        "calibration_application": {
            "preflight_flags": [
                "--memory-safety-margin",
                str(recommended_margin),
                "--memory-safety-factor",
                f"{recommended_factor:.9g}",
            ],
            "scope": (
                "Apply only to the same workload signature, software stack, "
                "dtype, shapes, and GPU profile."
            ),
        },
    }


def build_serving_memory_observation(
    plan: Mapping[str, Any],
    *,
    phase_samples: Mapping[str, Sequence[int]],
    minimum_samples_per_phase: int = 5,
    source: str = "real_cuda_process_peak",
) -> dict[str, Any]:
    """Build phase-aware serving evidence from repeated real-GPU peaks."""

    context = _serving_plan_observation_context(plan)
    schema = str(context["schema_version"])
    workload_signature = str(context["workload_signature"])
    inputs = context["inputs"]
    profile = context["profile"]
    compute_capability = str(context["compute_capability"])
    planned_phases = list(context["planned_phases"])
    if (
        not isinstance(minimum_samples_per_phase, int)
        or isinstance(minimum_samples_per_phase, bool)
        or minimum_samples_per_phase <= 0
    ):
        raise CalibrationError(
            "minimum_samples_per_phase must be a positive integer"
        )
    source = str(source).strip()
    if not source:
        raise CalibrationError("source must be a non-empty string")
    normalized_phase_samples: dict[str, Sequence[int]] = {}
    for name, samples in phase_samples.items():
        normalized_name = str(name)
        if normalized_name in normalized_phase_samples:
            raise CalibrationError(
                f"duplicate observation phase {normalized_name!r}"
            )
        normalized_phase_samples[normalized_name] = samples
    mismatch = _phase_set_mismatch(
        set(planned_phases),
        set(normalized_phase_samples),
    )
    if mismatch:
        raise CalibrationError(mismatch)

    observed_phases: list[dict[str, Any]] = []
    phase_sample_counts: dict[str, int] = {}
    insufficient_phases: list[str] = []
    for phase in planned_phases:
        raw_samples = normalized_phase_samples[phase]
        if isinstance(raw_samples, (str, bytes)) or not isinstance(
            raw_samples,
            Sequence,
        ):
            raise CalibrationError(
                f"{phase} samples must be a non-empty sequence"
            )
        samples = []
        for index, value in enumerate(raw_samples):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise CalibrationError(
                    f"{phase} samples[{index}] must be a positive integer"
                )
            samples.append(int(value))
        if not samples:
            raise CalibrationError(
                f"{phase} samples must be a non-empty sequence"
            )
        sample_count = len(samples)
        phase_sample_counts[phase] = sample_count
        if sample_count < minimum_samples_per_phase:
            insufficient_phases.append(phase)
        observed_phases.append(
            {
                "phase": phase,
                "peak_bytes": max(samples),
                "sample_count": sample_count,
                "samples_bytes": samples,
                "minimum_bytes": min(samples),
                "median_bytes": statistics.median(samples),
                "maximum_bytes": max(samples),
                "aggregation": "maximum",
            }
        )

    peak_phase_report = max(
        observed_phases,
        key=lambda item: int(item["peak_bytes"]),
    )
    evidence_status = (
        "ready_for_comparison"
        if not insufficient_phases
        else "insufficient_samples"
    )
    observation_inputs = {"dtype": inputs["dtype"]}
    for key in ("batch_size", "prompt_tokens", "shape"):
        if inputs.get(key) is not None:
            observation_inputs[key] = inputs[key]
    return {
        "schema_version": SERVING_OBSERVATION_SCHEMA_VERSION,
        "evidence_status": evidence_status,
        "source_plan_schema_version": schema,
        "source_plan_method": plan.get("method"),
        "workload_signature": workload_signature,
        "profile": str(profile["id"]),
        "compute_capability": str(compute_capability),
        "inputs": observation_inputs,
        "measurement": {
            "source": source,
            "metric": "process_peak_memory_bytes",
            "aggregation": "maximum_of_isolated_runs",
            "minimum_samples_per_phase": minimum_samples_per_phase,
            "phase_sample_counts": phase_sample_counts,
            "insufficient_phases": insufficient_phases,
            "complete_phase_coverage": True,
        },
        "memory_timeline": {
            "unit": "bytes",
            "source": source,
            "phases": observed_phases,
            "peak_bytes": int(peak_phase_report["peak_bytes"]),
            "peak_phase": peak_phase_report["phase"],
        },
        "notes": [
            (
                "Each phase uses the maximum repeated peak as a "
                "conservative observation."
            ),
            (
                "ready_for_comparison records sample sufficiency only; "
                "GPU-validated status still requires calibration gates."
            ),
        ],
    }


def collect_serving_memory_observation(
    plan: Mapping[str, Any],
    *,
    command: Sequence[str],
    repetitions: int = 5,
    minimum_samples_per_phase: int = 5,
    timeout_seconds: float = 600.0,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Collect serving peaks by repeatedly invoking a JSON sample runner."""

    context = _serving_plan_observation_context(plan)
    normalized_command = _normalize_runner_command(command)
    if (
        not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions <= 0
    ):
        raise CalibrationError("repetitions must be a positive integer")
    if (
        not isinstance(minimum_samples_per_phase, int)
        or isinstance(minimum_samples_per_phase, bool)
        or minimum_samples_per_phase <= 0
    ):
        raise CalibrationError(
            "minimum_samples_per_phase must be a positive integer"
        )
    if (
        not isinstance(timeout_seconds, (int, float))
        or isinstance(timeout_seconds, bool)
        or not math.isfinite(float(timeout_seconds))
        or float(timeout_seconds) <= 0
    ):
        raise CalibrationError("timeout_seconds must be finite and positive")
    if source is not None and (
        not isinstance(source, str) or not source.strip()
    ):
        raise CalibrationError("source must be a non-empty string")
    _target_memory_bytes(context)

    working_directory = Path(cwd or os.getcwd()).expanduser().resolve()
    if not working_directory.is_dir():
        raise CalibrationError(
            f"runner working directory does not exist: {working_directory}"
        )
    child_environment = dict(os.environ)
    if env is not None:
        if not isinstance(env, Mapping):
            raise CalibrationError("env must be a string mapping")
        for key, value in env.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise CalibrationError("env must be a string mapping")
            child_environment[key] = value

    planned_phases = list(context["planned_phases"])
    phase_samples: dict[str, list[int]] = {
        phase: [] for phase in planned_phases
    }
    common_environment: dict[str, Any] | None = None
    reported_metric: str | None = None
    run_reports: list[dict[str, Any]] = []
    for run_index in range(1, repetitions + 1):
        run_environment = dict(child_environment)
        run_environment.update(
            {
                "FAKEGPU_SERVING_RUN_INDEX": str(run_index),
                "FAKEGPU_SERVING_RUN_COUNT": str(repetitions),
                "FAKEGPU_SERVING_SAMPLE_SCHEMA": (
                    SERVING_SAMPLE_SCHEMA_VERSION
                ),
                "FAKEGPU_SERVING_PLAN_SCHEMA": str(
                    context["schema_version"]
                ),
                "FAKEGPU_SERVING_WORKLOAD_SIGNATURE": str(
                    context["workload_signature"]
                ),
                "FAKEGPU_SERVING_TARGET_PROFILE": str(
                    context["profile"]["id"]
                ),
                "FAKEGPU_SERVING_COMPUTE_CAPABILITY": str(
                    context["compute_capability"]
                ),
            }
        )
        started = time.monotonic()
        try:
            completed = subprocess.run(
                normalized_command,
                cwd=working_directory,
                env=run_environment,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=float(timeout_seconds),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CalibrationError(
                f"serving runner timed out on repetition {run_index} "
                f"after {float(timeout_seconds):.3f}s"
            ) from exc
        except (OSError, ValueError) as exc:
            raise CalibrationError(
                f"serving runner could not start on repetition "
                f"{run_index}: {exc}"
            ) from exc
        duration_seconds = time.monotonic() - started
        if completed.returncode != 0:
            diagnostic = _runner_diagnostic(
                completed.stderr or completed.stdout
            )
            suffix = f": {diagnostic}" if diagnostic else ""
            raise CalibrationError(
                f"serving runner failed on repetition {run_index} with "
                f"status {completed.returncode}{suffix}"
            )

        sample = _parse_serving_runner_sample(
            completed.stdout,
            run_index=run_index,
        )
        peaks, sample_environment, metric = _validate_serving_runner_sample(
            sample,
            context=context,
            run_index=run_index,
        )
        if reported_metric is None:
            reported_metric = metric
        elif metric != reported_metric:
            raise CalibrationError(
                f"serving runner repetition {run_index} changed metric "
                f"from {reported_metric!r} to {metric!r}"
            )
        if common_environment is None:
            common_environment = sample_environment
        elif sample_environment != common_environment:
            raise CalibrationError(
                f"serving runner repetition {run_index} changed its "
                "GPU or software environment"
            )
        for phase in planned_phases:
            phase_samples[phase].append(peaks[phase])
        run_reports.append(
            {
                "run_index": run_index,
                "duration_seconds": round(duration_seconds, 6),
                "phase_peaks_bytes": peaks,
            }
        )

    observation = build_serving_memory_observation(
        plan,
        phase_samples=phase_samples,
        minimum_samples_per_phase=minimum_samples_per_phase,
        source=source or reported_metric,
    )
    command_digest = hashlib.sha256(
        b"\0".join(
            item.encode("utf-8", errors="surrogatepass")
            for item in normalized_command
        )
    ).hexdigest()
    observation["measurement"].update(
        {
            "reported_metric": reported_metric,
            "environment": common_environment,
            "runner": {
                "protocol": SERVING_SAMPLE_SCHEMA_VERSION,
                "repetitions": repetitions,
                "successful_runs": repetitions,
                "timeout_seconds": float(timeout_seconds),
                "executable": Path(normalized_command[0]).name,
                "command_fingerprint": f"sha256:{command_digest}",
                "runs": run_reports,
            },
        }
    )
    observation["notes"].append(
        "Runner GPU and software metadata matched across all repetitions."
    )
    return observation


def verify_calibration_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    labels: Sequence[str] | None = None,
    max_underestimate_percent: float = 5.0,
    max_absolute_percentage_error_percent: float | None = None,
    min_interval_coverage_percent: float | None = None,
    capacity_bytes: int | None = None,
    max_false_safe_count: int = 0,
    min_comparisons: int = 1,
    require_matching_dimensions: bool = True,
) -> dict[str, Any]:
    """Evaluate comparison reports against publication and OOM-risk gates."""

    if not reports:
        raise CalibrationError("at least one comparison report is required")
    if labels is not None and len(labels) != len(reports):
        raise CalibrationError("labels and reports must have the same length")
    _validate_percentage(
        "max_underestimate_percent",
        max_underestimate_percent,
    )
    if max_absolute_percentage_error_percent is not None:
        _validate_percentage(
            "max_absolute_percentage_error_percent",
            max_absolute_percentage_error_percent,
        )
    if min_interval_coverage_percent is not None:
        _validate_percentage(
            "min_interval_coverage_percent",
            min_interval_coverage_percent,
            bounded=True,
        )
    if (
        capacity_bytes is not None
        and (
            not isinstance(capacity_bytes, int)
            or isinstance(capacity_bytes, bool)
            or capacity_bytes <= 0
        )
    ):
        raise CalibrationError("capacity_bytes must be a positive integer")
    if (
        not isinstance(max_false_safe_count, int)
        or isinstance(max_false_safe_count, bool)
        or max_false_safe_count < 0
    ):
        raise CalibrationError(
            "max_false_safe_count must be a non-negative integer"
        )
    if (
        not isinstance(min_comparisons, int)
        or isinstance(min_comparisons, bool)
        or min_comparisons <= 0
    ):
        raise CalibrationError("min_comparisons must be a positive integer")

    absolute_percentage_errors: list[float] = []
    underestimates: list[float] = []
    interval_results: list[bool] = []
    false_safe_events: list[dict[str, Any]] = []
    report_results: list[dict[str, Any]] = []
    dimension_mismatch_count = 0

    for index, report in enumerate(reports):
        label = str(labels[index]) if labels is not None else f"report_{index}"
        if report.get("schema_version") != COMPARISON_SCHEMA_VERSION:
            raise CalibrationError(
                f"{label}: expected schema_version "
                f"{COMPARISON_SCHEMA_VERSION!r}"
            )
        raw_comparisons = report.get("comparisons")
        if not isinstance(raw_comparisons, list) or not raw_comparisons:
            raise CalibrationError(f"{label}: comparison report is empty")

        dimension_mismatches = _dimension_mismatches(
            report.get("dimensions")
        )
        dimension_mismatch_count += len(dimension_mismatches)
        for item in raw_comparisons:
            if not isinstance(item, Mapping):
                raise CalibrationError(
                    f"{label}: comparison entries must be objects"
                )
            predicted_bytes = _required_non_negative_integer(
                item,
                "predicted_bytes",
                label=label,
            )
            observed_bytes = _required_non_negative_integer(
                item,
                "observed_bytes",
                label=label,
            )
            if observed_bytes > 0:
                absolute_percentage_errors.append(
                    abs(predicted_bytes - observed_bytes)
                    / observed_bytes
                    * 100
                )
                underestimates.append(
                    max(
                        0.0,
                        (observed_bytes - predicted_bytes)
                        / observed_bytes
                        * 100,
                    )
                )
            within_interval = item.get(
                "observation_within_prediction_interval"
            )
            if isinstance(within_interval, bool):
                interval_results.append(within_interval)
            if (
                capacity_bytes is not None
                and predicted_bytes <= capacity_bytes < observed_bytes
            ):
                false_safe_events.append(
                    {
                        "report": label,
                        "phase": str(item.get("phase") or "unknown"),
                        "predicted_bytes": predicted_bytes,
                        "observed_bytes": observed_bytes,
                        "capacity_bytes": capacity_bytes,
                    }
                )
        report_results.append(
            {
                "id": label,
                "workload": report.get("workload"),
                "comparison_count": len(raw_comparisons),
                "dimension_mismatches": dimension_mismatches,
            }
        )

    comparison_count = sum(
        int(item["comparison_count"]) for item in report_results
    )
    max_underestimate = max(underestimates, default=0.0)
    maximum_ape = max(absolute_percentage_errors, default=None)
    interval_coverage = (
        sum(interval_results) / len(interval_results) * 100
        if interval_results
        else None
    )
    failures: list[dict[str, Any]] = []
    if comparison_count < min_comparisons:
        failures.append(
            {
                "gate": "minimum_comparisons",
                "actual": comparison_count,
                "required": min_comparisons,
            }
        )
    if not absolute_percentage_errors:
        failures.append(
            {
                "gate": "positive_observation_count",
                "actual": 0,
                "minimum": 1,
            }
        )
    elif max_underestimate > max_underestimate_percent:
        failures.append(
            {
                "gate": "maximum_underestimate_percent",
                "actual": max_underestimate,
                "maximum": max_underestimate_percent,
            }
        )
    if (
        max_absolute_percentage_error_percent is not None
        and maximum_ape is not None
        and maximum_ape > max_absolute_percentage_error_percent
    ):
        failures.append(
            {
                "gate": "maximum_absolute_percentage_error_percent",
                "actual": maximum_ape,
                "maximum": max_absolute_percentage_error_percent,
            }
        )
    if min_interval_coverage_percent is not None:
        if interval_coverage is None:
            failures.append(
                {
                    "gate": "minimum_prediction_interval_coverage_percent",
                    "actual": None,
                    "minimum": min_interval_coverage_percent,
                    "reason": "no prediction intervals were reported",
                }
            )
        elif interval_coverage < min_interval_coverage_percent:
            failures.append(
                {
                    "gate": "minimum_prediction_interval_coverage_percent",
                    "actual": interval_coverage,
                    "minimum": min_interval_coverage_percent,
                }
            )
    if (
        capacity_bytes is not None
        and len(false_safe_events) > max_false_safe_count
    ):
        failures.append(
            {
                "gate": "maximum_false_safe_count",
                "actual": len(false_safe_events),
                "maximum": max_false_safe_count,
            }
        )
    if require_matching_dimensions and dimension_mismatch_count:
        failures.append(
            {
                "gate": "matching_workload_dimensions",
                "actual": dimension_mismatch_count,
                "maximum": 0,
            }
        )

    return {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "status": "passed" if not failures else "failed",
        "report_count": len(reports),
        "comparison_count": comparison_count,
        "thresholds": {
            "max_underestimate_percent": max_underestimate_percent,
            "max_absolute_percentage_error_percent": (
                max_absolute_percentage_error_percent
            ),
            "min_interval_coverage_percent": (
                min_interval_coverage_percent
            ),
            "capacity_bytes": capacity_bytes,
            "max_false_safe_count": max_false_safe_count,
            "min_comparisons": min_comparisons,
            "require_matching_dimensions": require_matching_dimensions,
        },
        "metrics": {
            "positive_observation_count": len(
                absolute_percentage_errors
            ),
            "maximum_underestimate_percent": max_underestimate,
            "median_absolute_percentage_error_percent": (
                statistics.median(absolute_percentage_errors)
                if absolute_percentage_errors
                else None
            ),
            "p95_absolute_percentage_error_percent": (
                _percentile(absolute_percentage_errors, 0.95)
                if absolute_percentage_errors
                else None
            ),
            "maximum_absolute_percentage_error_percent": maximum_ape,
            "prediction_interval_count": len(interval_results),
            "prediction_interval_coverage_percent": interval_coverage,
            "false_safe_count": (
                len(false_safe_events)
                if capacity_bytes is not None
                else None
            ),
            "dimension_mismatch_count": dimension_mismatch_count,
        },
        "false_safe_events": false_safe_events,
        "reports": report_results,
        "failures": failures,
    }


def build_workload_calibration_bundle(
    reports: Sequence[Mapping[str, Any]],
    *,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create a reusable bundle from comparison or raw calibration reports."""

    if not reports:
        raise CalibrationError("at least one calibration report is required")
    if labels is not None and len(labels) != len(reports):
        raise CalibrationError("labels and reports must have the same length")

    entries: list[dict[str, Any]] = []
    for index, report in enumerate(reports):
        label = (
            str(labels[index])
            if labels is not None
            else f"report_{index}"
        )
        schema = str(report.get("schema_version") or "")
        if schema == COMPARISON_SCHEMA_VERSION:
            comparisons = report.get("comparisons")
            if not isinstance(comparisons, list):
                raise CalibrationError(
                    f"{label}: comparison report has no comparisons"
                )
            entries.append(
                {
                    "id": label,
                    "workload": report.get("workload"),
                    "prediction_schema_version": report.get(
                        "prediction_schema_version"
                    ),
                    "observation_schema_version": report.get(
                        "observation_schema_version"
                    ),
                    "dimensions": dict(report.get("dimensions") or {}),
                    "comparisons": [
                        dict(item)
                        for item in comparisons
                        if isinstance(item, Mapping)
                    ],
                    "recommendation": dict(report.get("summary") or {}),
                }
            )
            continue

        points = _memory_points(report, role="observation", workload=None)
        entries.append(
            {
                "id": label,
                "workload": report.get("workload"),
                "source_schema_version": report.get("schema_version"),
                "dimensions": _report_dimensions(report),
                "observations": [
                    {
                        "phase": phase,
                        "bytes": int(point["bytes"]),
                        "source": point["source"],
                    }
                    for phase, point in sorted(points.items())
                ],
            }
        )

    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "created_at_unix": int(time.time()),
        "entries": entries,
        "index_dimensions": [
            "workload",
            "gpu_profile",
            "compute_capability",
            "torch_version",
            "cuda_version",
            "dtype",
            "shape",
        ],
        "notes": [
            "Entries are exact-scope evidence, not universal correction factors.",
            "A consumer should reject mismatched workload, stack, dtype, shape, or profile dimensions.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return _dispatch(args, parser)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=command_prog(__name__),
        description=(
            "Collect serving observations, compare memory predictions, "
            "or bundle calibration evidence."
        ),
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    from .phase_memory_cli import configure
    configure(subparsers)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare one predicted report with one observed report.",
    )
    compare_parser.add_argument("prediction")
    compare_parser.add_argument("observation")
    compare_parser.add_argument("--workload")
    add_json_path_argument(compare_parser)

    observe_parser = subparsers.add_parser(
        "observe-serving",
        help=(
            "Build a phase-aware observation from repeated serving peaks."
        ),
    )
    observe_parser.add_argument("plan")
    observe_parser.add_argument(
        "--prefill-peak-bytes",
        action="append",
        required=True,
        metavar="BYTES[,BYTES...]",
        help=(
            "One or more isolated prefill process peaks in bytes; repeat "
            "the flag or provide comma-separated values."
        ),
    )
    observe_parser.add_argument(
        "--decode-peak-bytes",
        action="append",
        required=True,
        metavar="BYTES[,BYTES...]",
        help=(
            "One or more isolated decode process peaks in bytes; repeat "
            "the flag or provide comma-separated values."
        ),
    )
    observe_parser.add_argument(
        "--minimum-samples-per-phase",
        type=int,
        default=5,
    )
    observe_parser.add_argument(
        "--source",
        default="real_cuda_process_peak",
        help="Measurement source recorded in the observation report.",
    )
    add_strict_argument(
        observe_parser,
        help="Return status 1 when either phase has too few samples.",
    )
    add_json_path_argument(observe_parser)

    sample_transformers_parser = subparsers.add_parser(
        "sample-transformers",
        help=(
            "Measure one homogeneous Transformers serving sample on CUDA."
        ),
    )
    sample_transformers_parser.add_argument(
        "plan",
        nargs="?",
        help=(
            "Serving plan path; defaults to "
            "$FAKEGPU_SERVING_PLAN_PATH under collect-serving."
        ),
    )
    sample_transformers_parser.add_argument(
        "--model-dir",
        help="Relocated local checkpoint directory (default: plan model path).",
    )
    sample_transformers_parser.add_argument(
        "--metric",
        choices=("allocated", "reserved"),
        default="reserved",
    )
    sample_transformers_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow code shipped by the local model directory.",
    )
    sample_transformers_parser.add_argument("--run-index", type=int)

    emit_sample_parser = subparsers.add_parser(
        "emit-serving-sample",
        help=(
            "Wrap vLLM or custom phase peaks in the serving sample protocol."
        ),
    )
    emit_sample_parser.add_argument(
        "plan",
        nargs="?",
        help=(
            "Serving plan path; defaults to "
            "$FAKEGPU_SERVING_PLAN_PATH under collect-serving."
        ),
    )
    emit_sample_parser.add_argument(
        "--prefill-peak-bytes",
        type=int,
        required=True,
    )
    emit_sample_parser.add_argument(
        "--decode-peak-bytes",
        type=int,
        required=True,
    )
    emit_sample_parser.add_argument("--metric", required=True)
    emit_sample_parser.add_argument("--framework", required=True)
    emit_sample_parser.add_argument("--framework-version", required=True)
    emit_sample_parser.add_argument("--run-index", type=int)

    collect_parser = subparsers.add_parser(
        "collect-serving",
        help="Repeat a JSON sample runner and build a serving observation.",
    )
    collect_parser.add_argument("plan")
    collect_parser.add_argument("--repetitions", type=int, default=5)
    collect_parser.add_argument(
        "--minimum-samples-per-phase",
        type=int,
        default=5,
    )
    collect_parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=600.0,
    )
    collect_parser.add_argument("--cwd")
    collect_parser.add_argument(
        "--source",
        help=(
            "Override the metric name reported by the sample runner in "
            "the observation source field."
        ),
    )
    add_strict_argument(
        collect_parser,
        help="Return status 1 when either phase has too few samples.",
    )
    add_json_path_argument(collect_parser)
    collect_parser.add_argument(
        "command",
        nargs="+",
        help="Sample runner command after --.",
    )

    bundle_parser = subparsers.add_parser(
        "bundle",
        help="Build an indexed workload calibration bundle.",
    )
    bundle_parser.add_argument("reports", nargs="+")
    bundle_parser.add_argument("--output", required=True)

    verify_parser = subparsers.add_parser(
        "verify",
        help="Apply reliability and OOM-risk gates to comparison reports.",
    )
    verify_parser.add_argument("reports", nargs="+")
    verify_parser.add_argument(
        "--max-underestimate-percent",
        type=float,
        default=5.0,
    )
    verify_parser.add_argument(
        "--max-absolute-percentage-error-percent",
        type=float,
    )
    verify_parser.add_argument(
        "--min-interval-coverage-percent",
        type=float,
    )
    verify_parser.add_argument("--capacity-bytes", type=int)
    verify_parser.add_argument(
        "--max-false-safe-count",
        type=int,
        default=0,
    )
    verify_parser.add_argument(
        "--min-comparisons",
        type=int,
        default=1,
    )
    verify_parser.add_argument(
        "--allow-dimension-mismatch",
        action="store_true",
    )
    add_json_path_argument(verify_parser)

    microbench_parser = subparsers.add_parser(
        "microbench",
        help=(
            "Collect a privacy-redacted hardware microbench calibration profile "
            "(or build a synthetic baseline with --synthetic)."
        ),
    )
    microbench_parser.add_argument(
        "--target-profile",
        required=True,
        help="Target FakeGPU profile ID (e.g. a100, h100, b200).",
    )
    microbench_parser.add_argument(
        "--dtypes",
        default="bf16,fp16,fp32,fp8",
        help="Comma-separated precision list (default: bf16,fp16,fp32,fp8).",
    )
    microbench_parser.add_argument(
        "--include-comm",
        action="store_true",
        help="Include distributed collective bus-bandwidth curves.",
    )
    microbench_parser.add_argument(
        "--repetitions",
        type=int,
        default=5,
        help="Timed repetitions per microbenchmark point (default: 5).",
    )
    microbench_parser.add_argument(
        "--synthetic",
        action="store_true",
        help=(
            "Generate an offline modeled baseline profile without CUDA "
            "(explicitly tagged synthetic_profile_baseline)."
        ),
    )
    add_json_path_argument(microbench_parser)

    compare_lat_parser = subparsers.add_parser(
        "compare-serving-latency",
        help=(
            "Compare a plan-serving --simulate-schedule report against a "
            "benchmark-serving report."
        ),
    )
    compare_lat_parser.add_argument("prediction")
    compare_lat_parser.add_argument("observation")
    compare_lat_parser.add_argument(
        "--ttft-sla-ms",
        type=float,
        help="Optional TTFT SLA threshold in milliseconds for false-safe check.",
    )
    compare_lat_parser.add_argument(
        "--tpot-sla-ms",
        type=float,
        help="Optional TPOT SLA threshold in milliseconds for false-safe check.",
    )
    add_json_path_argument(compare_lat_parser)

    verify_lat_parser = subparsers.add_parser(
        "verify-serving-latency",
        help=(
            "Apply relative-error and SLA false-safe gates to serving latency "
            "comparison reports (or a prediction/observation pair)."
        ),
    )
    verify_lat_parser.add_argument("reports", nargs="+")
    verify_lat_parser.add_argument(
        "--max-ttft-error-percent",
        type=float,
        default=30.0,
        help="Maximum allowed P50/P95 TTFT relative error percent (default: 30).",
    )
    verify_lat_parser.add_argument(
        "--max-tpot-error-percent",
        type=float,
        default=30.0,
        help="Maximum allowed P50/P95 TPOT relative error percent (default: 30).",
    )
    verify_lat_parser.add_argument(
        "--max-throughput-error-percent",
        type=float,
        default=30.0,
        help="Maximum allowed throughput relative error percent (default: 30).",
    )
    verify_lat_parser.add_argument(
        "--ttft-sla-ms",
        type=float,
        help="Optional TTFT SLA threshold in milliseconds for false-safe check.",
    )
    verify_lat_parser.add_argument(
        "--tpot-sla-ms",
        type=float,
        help="Optional TPOT SLA threshold in milliseconds for false-safe check.",
    )
    verify_lat_parser.add_argument(
        "--max-false-safe-count",
        type=int,
        default=0,
        help="Maximum allowed SLA false-safe violations (default: 0).",
    )
    add_json_path_argument(verify_lat_parser)

    return parser


def _emit(
    args: argparse.Namespace,
    report: Mapping[str, Any],
    label: str,
    printer: Callable[[Mapping[str, Any]], None],
) -> None:
    if args.json_path:
        emit_json_report(args.json_path, report, label)
    else:
        printer(report)


def _load_reports(
    values: Sequence[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    paths = [Path(value).expanduser().resolve() for value in values]
    return [load_mapping(path) for path in paths], [path.stem for path in paths]


def _dispatch(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> int:
    try:
        from .phase_memory_cli import ACTIONS, dispatch
        if args.action in ACTIONS:
            return dispatch(args)
        if args.action == "microbench":
            from .microbench import run_microbench

            report = run_microbench(
                target_profile=args.target_profile,
                dtypes=args.dtypes,
                include_comm=args.include_comm,
                repetitions=args.repetitions,
                synthetic=args.synthetic,
            )
            _emit(args, report, "Microbench profile", _print_microbench_profile)
            return 0
        if args.action == "sample-transformers":
            plan_path = _serving_sample_plan_path(args.plan)
            plan = load_mapping(plan_path)
            sample = measure_transformers_serving_sample(
                plan,
                model_dir=args.model_dir,
                metric=args.metric,
                trust_remote_code=args.trust_remote_code,
                run_index=args.run_index,
            )
            print(
                _SERVING_SAMPLE_MARKER
                + json.dumps(sample, sort_keys=True)
            )
            return 0

        if args.action == "emit-serving-sample":
            plan_path = _serving_sample_plan_path(args.plan)
            plan = load_mapping(plan_path)
            sample = build_cuda_serving_sample(
                plan,
                phase_peaks={
                    "prefill": args.prefill_peak_bytes,
                    "decode": args.decode_peak_bytes,
                },
                metric=args.metric,
                framework=args.framework,
                framework_version=args.framework_version,
                run_index=args.run_index,
                software={
                    "runner": "fakegpu.calibrate.emit-serving-sample",
                },
            )
            print(
                _SERVING_SAMPLE_MARKER
                + json.dumps(sample, sort_keys=True)
            )
            return 0

        if args.action == "collect-serving":
            plan_path = Path(args.plan).expanduser().resolve()
            plan = load_mapping(plan_path)
            command = list(args.command)
            if command and command[0] == "--":
                command = command[1:]
            report = collect_serving_memory_observation(
                plan,
                command=command,
                repetitions=args.repetitions,
                minimum_samples_per_phase=(
                    args.minimum_samples_per_phase
                ),
                timeout_seconds=args.timeout_seconds,
                cwd=args.cwd,
                env={"FAKEGPU_SERVING_PLAN_PATH": str(plan_path)},
                source=args.source,
            )
            _emit(args, report, "Serving observation", _print_serving_observation)
            if (
                args.strict
                and report["evidence_status"] != "ready_for_comparison"
            ):
                return 1
            return 0

        if args.action == "observe-serving":
            plan = load_mapping(args.plan)
            report = build_serving_memory_observation(
                plan,
                phase_samples={
                    "prefill": _parse_peak_samples(
                        args.prefill_peak_bytes,
                        label="prefill",
                    ),
                    "decode": _parse_peak_samples(
                        args.decode_peak_bytes,
                        label="decode",
                    ),
                },
                minimum_samples_per_phase=(
                    args.minimum_samples_per_phase
                ),
                source=args.source,
            )
            _emit(args, report, "Serving observation", _print_serving_observation)
            if (
                args.strict
                and report["evidence_status"] != "ready_for_comparison"
            ):
                return 1
            return 0

        if args.action == "compare":
            prediction = load_mapping(args.prediction)
            observation = load_mapping(args.observation)
            report = compare_memory_reports(
                prediction,
                observation,
                workload=args.workload,
            )
            _emit(args, report, "Calibration comparison", _print_comparison)
            return 0

        if args.action == "verify":
            reports, labels = _load_reports(args.reports)
            report = verify_calibration_reports(
                reports,
                labels=labels,
                max_underestimate_percent=args.max_underestimate_percent,
                max_absolute_percentage_error_percent=(
                    args.max_absolute_percentage_error_percent
                ),
                min_interval_coverage_percent=(
                    args.min_interval_coverage_percent
                ),
                capacity_bytes=args.capacity_bytes,
                max_false_safe_count=args.max_false_safe_count,
                min_comparisons=args.min_comparisons,
                require_matching_dimensions=(
                    not args.allow_dimension_mismatch
                ),
            )
            _emit(args, report, "Calibration verification", _print_verification)
            return 0 if report["status"] == "passed" else 1

        if args.action == "compare-serving-latency":
            prediction = load_mapping(args.prediction)
            observation = load_mapping(args.observation)
            report = compare_serving_latency_reports(
                prediction,
                observation,
                ttft_sla_ms=args.ttft_sla_ms,
                tpot_sla_ms=args.tpot_sla_ms,
            )
            _emit(
                args,
                report,
                "Serving latency comparison",
                _print_serving_latency_comparison,
            )
            return 0

        if args.action == "verify-serving-latency":
            loaded_reports, labels = _load_reports(args.reports)
            if (
                len(loaded_reports) == 2
                and loaded_reports[0].get("schema_version")
                != SERVING_LATENCY_COMPARISON_SCHEMA_VERSION
                and loaded_reports[1].get("schema_version")
                != SERVING_LATENCY_COMPARISON_SCHEMA_VERSION
            ):
                comp = compare_serving_latency_reports(
                    loaded_reports[0],
                    loaded_reports[1],
                    ttft_sla_ms=args.ttft_sla_ms,
                    tpot_sla_ms=args.tpot_sla_ms,
                )
                loaded_reports = [comp]
                labels = [f"{labels[0]}_vs_{labels[1]}"]
            report = verify_serving_latency_reports(
                loaded_reports,
                labels=labels,
                max_ttft_error_percent=args.max_ttft_error_percent,
                max_tpot_error_percent=args.max_tpot_error_percent,
                max_throughput_error_percent=args.max_throughput_error_percent,
                ttft_sla_ms=args.ttft_sla_ms,
                tpot_sla_ms=args.tpot_sla_ms,
                max_false_safe_count=args.max_false_safe_count,
            )
            _emit(
                args,
                report,
                "Serving latency verification",
                _print_serving_latency_verification,
            )
            return 0 if report["status"] == "passed" else 1

        reports, labels = _load_reports(args.reports)
        bundle = build_workload_calibration_bundle(reports, labels=labels)
        output = write_json(args.output, bundle)
        print(f"Calibration bundle: {output}")
        return 0
    except (
            OSError,
            ValueError,
           ) as exc:
        usage_error(parser, exc)

def _memory_points(
    report: Mapping[str, Any],
    *,
    role: str,
    workload: str | None,
) -> dict[str, dict[str, Any]]:
    schema = str(report.get("schema_version") or "")
    if schema == "real_gpu_calibration_bundle.v1":
        return _bundle_points(report, workload=workload)
    if schema in {"real_gpu_calibration.v1", "rtx3090ti_calibration.v1"}:
        return _real_calibration_points(report, workload=workload)

    timeline = report.get("memory_timeline")
    if isinstance(timeline, Mapping):
        phases = timeline.get("phases")
        if isinstance(phases, list):
            points = {}
            for item in phases:
                if not isinstance(item, Mapping):
                    continue
                phase = str(item.get("phase") or item.get("name") or "")
                value = _first_integer(
                    item,
                    (
                        "process_peak_bytes",
                        "peak_bytes",
                        "allocated_bytes",
                        "bytes",
                    ),
                )
                if phase and value is not None:
                    point: dict[str, Any] = {
                        "bytes": value,
                        "source": f"memory_timeline.{phase}",
                    }
                    interval = item.get("interval_bytes")
                    if isinstance(interval, Mapping):
                        point["interval"] = dict(interval)
                    points[phase] = point
            if points:
                return points

    if schema == "static_memory_estimate.v1":
        return _static_memory_points(report)
    if schema == "fakegpu.llm_inference_estimate.v1":
        return _llm_memory_points(report)

    devices = report.get("devices")
    if isinstance(devices, list):
        points = {}
        for index, item in enumerate(devices):
            if not isinstance(item, Mapping):
                continue
            device = item.get("index", index)
            value = _first_integer(
                item,
                (
                    "peak_memory",
                    "peak_memory_bytes",
                    "empirical_calibration_peak_memory",
                ),
            )
            if value is not None:
                points[f"device_{device}"] = {
                    "bytes": value,
                    "source": f"devices[{index}]",
                }
        if points:
            return points

    value = _first_integer(
        report,
        (
            "estimated_process_peak_bytes",
            "estimated_peak_bytes",
            "peak_memory",
            "peak_memory_bytes",
            "observed_peak_bytes",
        ),
    )
    if value is not None:
        return {
            "peak": {
                "bytes": value,
                "source": f"{role}.canonical_peak",
            }
        }
    raise CalibrationError(
        f"unsupported {role} memory report schema {schema!r}"
    )


def _static_memory_points(
    report: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    points: dict[str, dict[str, Any]] = {}
    for phase, field, interval_field in (
        (
            "first_step",
            "first_step_estimated_peak_bytes",
            "first_step_estimated_peak_interval_bytes",
        ),
        (
            "steady_state",
            "steady_state_estimated_peak_bytes",
            "estimated_peak_interval_bytes",
        ),
        ("graph", "graph_phase_peak_bytes", "graph_phase_peak_interval_bytes"),
        ("optimizer", "optimizer_phase_peak_bytes", None),
    ):
        value = report.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            point: dict[str, Any] = {
                "bytes": value,
                "source": field,
            }
            interval = (
                report.get(interval_field) if interval_field is not None else None
            )
            if isinstance(interval, Mapping):
                point["interval"] = dict(interval)
            points[phase] = point
    return points


def _llm_memory_points(
    report: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    memory = report.get("memory")
    if not isinstance(memory, Mapping):
        raise CalibrationError("LLM estimate has no memory section")
    overhead = int(memory.get("runtime_overhead_bytes", 0) or 0)
    result = {}
    for phase, field in (
        ("prefill", "estimated_prefill_tensor_peak_bytes"),
        ("decode", "estimated_decode_tensor_peak_bytes"),
    ):
        value = memory.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            result[phase] = {
                "bytes": value + overhead,
                "source": f"memory.{field}+runtime_overhead_bytes",
            }
    process_peak = memory.get("estimated_process_peak_bytes")
    if isinstance(process_peak, int) and not isinstance(process_peak, bool):
        result["peak"] = {
            "bytes": process_peak,
            "source": "memory.estimated_process_peak_bytes",
        }
    return result


def _select_calibration_workload(
    report: Mapping[str, Any],
    workload: str | None,
    *,
    no_workloads: str,
    multiple: str,
) -> Mapping[str, Any]:
    workloads = report.get("workloads")
    if not isinstance(workloads, list):
        raise CalibrationError(no_workloads)
    selected = [
        item
        for item in workloads
        if isinstance(item, Mapping)
        and (
            workload is None
            or workload
            in {
                str(item.get("name") or ""),
                str(item.get("workload_signature") or ""),
            }
        )
    ]
    if workload is None and len(selected) != 1:
        raise CalibrationError(multiple)
    if len(selected) != 1:
        raise CalibrationError(f"workload {workload!r} was not found uniquely")
    return selected[0]


def _real_calibration_points(
    report: Mapping[str, Any],
    *,
    workload: str | None,
) -> dict[str, dict[str, Any]]:
    selected = _select_calibration_workload(
        report,
        workload,
        no_workloads="real-GPU calibration report has no workloads",
        multiple="calibration report contains multiple workloads; pass --workload",
    )
    real = selected.get("real_cuda")
    if not isinstance(real, Mapping):
        raise CalibrationError("selected workload has no real_cuda section")

    points: dict[str, dict[str, Any]] = {}
    for phase, field in (
        ("forward", "forward_peak_memory"),
        ("backward", "backward_peak_memory"),
        ("optimizer", "optimizer_peak_memory"),
        ("peak", "peak_memory"),
    ):
        values = _numeric_samples(real, field)
        if values:
            points[phase] = {
                "bytes": max(values),
                "source": f"real_cuda.{field}.max",
            }
    if not points:
        raise CalibrationError("selected workload has no positive peak samples")
    return points


def _bundle_points(
    report: Mapping[str, Any],
    *,
    workload: str | None,
) -> dict[str, dict[str, Any]]:
    selected = _select_calibration_workload(
        report,
        workload,
        no_workloads="calibration bundle has no workloads",
        multiple="calibration bundle contains multiple workloads; pass --workload",
    )
    observations = selected.get("observations")
    if not isinstance(observations, list):
        raise CalibrationError("bundle workload has no observations")
    values = [
        int(item["empirical_physical_peak_upper_bound_bytes"])
        for item in observations
        if isinstance(item, Mapping)
        and isinstance(
            item.get("empirical_physical_peak_upper_bound_bytes"),
            int,
        )
        and not isinstance(
            item.get("empirical_physical_peak_upper_bound_bytes"),
            bool,
        )
    ]
    if not values:
        raise CalibrationError("bundle workload has no physical peak")
    return {
        "peak": {
            "bytes": max(values),
            "source": "observations.empirical_physical_peak_upper_bound_bytes.max",
        }
    }


def _match_points(
    predicted: Mapping[str, Mapping[str, Any]],
    observed: Mapping[str, Mapping[str, Any]],
) -> list[tuple[str, Mapping[str, Any], Mapping[str, Any]]]:
    common = sorted(set(predicted) & set(observed))
    if common:
        return [(phase, predicted[phase], observed[phase]) for phase in common]
    predicted_peak = _canonical_point(predicted)
    observed_peak = _canonical_point(observed)
    if predicted_peak is None or observed_peak is None:
        return []
    return [("peak", predicted_peak, observed_peak)]


def _canonical_point(
    points: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    for name in ("peak", "steady_state", "first_step"):
        if name in points:
            return points[name]
    return (
        max(points.values(), key=lambda item: int(item["bytes"]))
        if points
        else None
    )


def _attribute_error(
    *,
    prediction: Mapping[str, Any],
    observation: Mapping[str, Any],
    comparisons: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    causes: list[dict[str, Any]] = []
    underprediction = any(
        int(item["signed_error_bytes"]) < 0 for item in comparisons
    )
    unmodeled = prediction.get("unmodeled_components")
    if underprediction and isinstance(unmodeled, list):
        for component in unmodeled:
            causes.append(
                {
                    "component": str(component),
                    "evidence": "declared_unmodeled_component",
                    "direction": "possible_underprediction",
                }
            )
    workspace = prediction.get("workspace_estimate")
    if isinstance(workspace, Mapping):
        coverage = workspace.get("coverage")
        if isinstance(coverage, Mapping) and not bool(
            coverage.get("upper_bound_complete", True)
        ):
            causes.append(
                {
                    "component": "unprofiled_operator_workspace",
                    "evidence": "workspace_upper_bound_incomplete",
                    "direction": "possible_underprediction",
                }
            )

    reserved = _find_numeric_key(observation, "peak_reserved_memory")
    allocated = _find_numeric_key(observation, "peak_memory")
    if reserved is not None and allocated is not None and reserved > allocated:
        causes.append(
            {
                "component": "allocator_reservation_and_fragmentation",
                "evidence": {
                    "reserved_minus_allocated_bytes": reserved - allocated,
                },
                "direction": "physical_process_peak_above_allocated_peak",
            }
        )
    if not causes:
        causes.append(
            {
                "component": "unattributed",
                "evidence": "reports_do_not_expose_component_breakdown",
                "direction": "unknown",
            }
        )
    return causes


def _report_dimensions(report: Mapping[str, Any]) -> dict[str, Any]:
    dimensions: dict[str, Any] = {}
    for source in (
        report,
        report.get("inputs"),
        report.get("model"),
        report.get("calibration_gpu"),
        report.get("software"),
    ):
        if not isinstance(source, Mapping):
            continue
        for key in (
            "workload_signature",
            "profile",
            "target_profile",
            "compute_capability",
            "torch_version",
            "cuda_version",
            "dtype",
            "shape",
            "batch_size",
            "prompt_tokens",
        ):
            if key in source and source[key] is not None:
                normalized_key = (
                    "gpu_profile"
                    if key in {"profile", "target_profile"}
                    else key
                )
                dimensions[normalized_key] = source[key]
    target = report.get("target")
    if isinstance(target, Mapping):
        profile = target.get("profile")
        if isinstance(profile, Mapping):
            if profile.get("id") is not None:
                dimensions["gpu_profile"] = profile["id"]
            if profile.get("compute_capability") is not None:
                dimensions["compute_capability"] = profile[
                    "compute_capability"
                ]
    return dimensions


def _numeric_samples(payload: Mapping[str, Any], field: str) -> list[int]:
    value = payload.get(field)
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if isinstance(value, Mapping):
        return [
            int(candidate)
            for key in ("max", "median", "expected", "value")
            if isinstance((candidate := value.get(key)), int)
            and not isinstance(candidate, bool)
        ][:1]
    trials = payload.get("trials")
    if isinstance(trials, list):
        return [
            int(item[field])
            for item in trials
            if isinstance(item, Mapping)
            and isinstance(item.get(field), int)
            and not isinstance(item.get(field), bool)
        ]
    return []


def _first_integer(
    payload: Mapping[str, Any],
    keys: Sequence[str],
) -> int | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _find_numeric_key(payload: Any, key: str) -> int | None:
    if isinstance(payload, Mapping):
        value = payload.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, Mapping):
            for candidate_key in ("max", "median", "value"):
                candidate = value.get(candidate_key)
                if isinstance(candidate, int) and not isinstance(candidate, bool):
                    return candidate
        for nested in payload.values():
            result = _find_numeric_key(nested, key)
            if result is not None:
                return result
    elif isinstance(payload, list):
        for nested in payload:
            result = _find_numeric_key(nested, key)
            if result is not None:
                return result
    return None


def _validate_percentage(
    name: str,
    value: float,
    *,
    bounded: bool = False,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or (bounded and value > 100)
    ):
        suffix = " between 0 and 100" if bounded else " non-negative"
        raise CalibrationError(f"{name} must be finite and{suffix}")


def _required_non_negative_integer(
    payload: Mapping[str, Any],
    key: str,
    *,
    label: str,
) -> int:
    value = payload.get(key)
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise CalibrationError(
            f"{label}: {key} must be a non-negative integer"
        )
    return value


def _dimension_mismatches(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, Mapping):
        return [
            {
                "dimension": "dimensions",
                "prediction": None,
                "observation": None,
                "reason": "comparison report has no dimensions object",
            }
        ]
    prediction = payload.get("prediction")
    observation = payload.get("observation")
    if not isinstance(prediction, Mapping) or not isinstance(
        observation,
        Mapping,
    ):
        return [
            {
                "dimension": "dimensions",
                "prediction": None,
                "observation": None,
                "reason": "prediction and observation dimensions are required",
            }
        ]
    return [
        {
            "dimension": key,
            "prediction": prediction.get(key),
            "observation": observation.get(key),
        }
        for key in sorted(set(prediction) | set(observation))
        if prediction.get(key) != observation.get(key)
    ]


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = (len(ordered) - 1) * quantile
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return (
        ordered[lower_index] * (1 - fraction)
        + ordered[upper_index] * fraction
    )


def _print_serving_observation(report: Mapping[str, Any]) -> None:
    measurement = report["measurement"]
    print("FakeGPU serving memory observation")
    print(f"  evidence status: {report['evidence_status']}")
    print(f"  workload signature: {report['workload_signature']}")
    print(f"  profile: {report['profile']}")
    for phase in report["memory_timeline"]["phases"]:
        print(
            f"  {phase['phase']}: {phase['sample_count']} samples, "
            f"maximum {int(phase['peak_bytes']) / 2**20:.2f} MiB"
        )
    print(
        "  minimum samples per phase: "
        f"{measurement['minimum_samples_per_phase']}"
    )


def _print_comparison(report: Mapping[str, Any]) -> None:
    summary = report["summary"]
    print("FakeGPU memory calibration comparison")
    print(f"  phases: {summary['phase_count']}")
    print(
        "  mean absolute error: "
        f"{int(summary['mean_absolute_error_bytes']) / 2**20:.2f} MiB"
    )
    mape = summary["mean_absolute_percentage_error"]
    print(f"  mean absolute percentage error: {mape * 100:.2f}%" if mape is not None else "  mean absolute percentage error: n/a")
    print(
        "  recommended safety margin: "
        f"{int(summary['recommended_memory_safety_margin_bytes']) / 2**20:.2f} MiB"
    )
    print(
        "  recommended safety factor: "
        f"{float(summary['recommended_memory_safety_factor']):.6g}"
    )


def _print_verification(report: Mapping[str, Any]) -> None:
    metrics = report["metrics"]
    print(f"FakeGPU calibration verification: {report['status']}")
    print(f"  comparisons: {report['comparison_count']}")
    print(
        "  maximum underestimate: "
        f"{float(metrics['maximum_underestimate_percent']):.3f}%"
    )
    maximum_ape = metrics["maximum_absolute_percentage_error_percent"]
    print(
        f"  maximum absolute percentage error: {float(maximum_ape):.3f}%"
        if maximum_ape is not None
        else "  maximum absolute percentage error: n/a"
    )
    interval_coverage = metrics["prediction_interval_coverage_percent"]
    print(
        f"  prediction interval coverage: {float(interval_coverage):.3f}%"
        if interval_coverage is not None
        else "  prediction interval coverage: n/a"
    )
    for failure in report["failures"]:
        print(f"  failed gate: {failure['gate']}")


def _print_microbench_profile(report: Mapping[str, Any]) -> None:
    hw = report["hardware_identity"]
    launch = report["kernel_launch_overhead_us"]
    prov = report["provenance"]
    peak_hbm = max(
        (float(item["effective_gbps"]) for item in report["hbm_bandwidth_curve"]),
        default=0.0,
    )
    dtypes = sorted(report["gemm_efficiency_grid"].keys())
    print("FakeGPU hardware microbench profile")
    print(f"  target profile: {hw['target_profile']} ({hw['architecture']})")
    print(
        f"  compute capability: {hw['compute_capability'][0]}.{hw['compute_capability'][1]}"
    )
    print(f"  calibration mode: {prov['calibration_mode']}")
    print(f"  reliability: {prov['reliability_label']}")
    print(
        f"  launch overhead: eager={launch['eager_median']:.2f} us, "
        f"cudagraph={launch['cudagraph_median']:.2f} us"
    )
    print(f"  saturated HBM bandwidth: {peak_hbm:.1f} GB/s")
    print(f"  GEMM dtypes: {', '.join(dtypes)}")


def _positive_float_or_none(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise CalibrationError(f"{name} must be finite and positive")
    return float(value)


def _finite_number(value: Any) -> float | None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        return None
    return float(value)


def _extract_predicted_serving_latency(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract normalized serving latency metrics from a plan-serving/simulation report."""

    summary: Mapping[str, Any] | None = None
    reliability = None
    source_schema = str(report.get("schema_version") or "")

    sim = report.get("simulation")
    if isinstance(sim, Mapping) and isinstance(sim.get("summary"), Mapping):
        summary = sim["summary"]
        reliability = sim.get("reliability") or summary.get("reliability")
    elif source_schema == "fakegpu.serving_simulation.v1" and isinstance(
        report.get("summary"), Mapping
    ):
        summary = report["summary"]
        reliability = report.get("reliability") or summary.get("reliability")

    if summary is not None:
        ttft = summary.get("ttft_ms")
        tpot = summary.get("tpot_ms")
        metrics: dict[str, float] = {}
        if isinstance(ttft, Mapping):
            for q in ("p50", "p95", "mean"):
                val = _finite_number(ttft.get(q))
                if val is not None:
                    metrics[f"ttft_{q}_ms"] = val
        if isinstance(tpot, Mapping):
            for q in ("p50", "p95", "mean"):
                val = _finite_number(tpot.get(q))
                if val is not None:
                    metrics[f"tpot_{q}_ms"] = val
        for key in ("output_tokens_per_second", "requests_per_second"):
            val = _finite_number(summary.get(key))
            if val is not None:
                metrics[key] = val
        if metrics:
            return {
                "schema_version": source_schema,
                "reliability": reliability,
                "metrics": metrics,
            }

    lat = report.get("latency")
    if isinstance(lat, Mapping):
        metrics = {}
        ttft_val = _finite_number(lat.get("ttft_ms"))
        if ttft_val is not None:
            metrics["ttft_p50_ms"] = ttft_val
            metrics["ttft_p95_ms"] = ttft_val
        tpot_val = _finite_number(lat.get("tpot_ms"))
        if tpot_val is not None:
            metrics["tpot_p50_ms"] = tpot_val
            metrics["tpot_p95_ms"] = tpot_val
        tp_sec = lat.get("throughput")
        if isinstance(tp_sec, Mapping):
            for key in ("output_tokens_per_second", "requests_per_second"):
                val = _finite_number(tp_sec.get(key))
                if val is not None:
                    metrics[key] = val
        if metrics:
            return {
                "schema_version": source_schema,
                "reliability": lat.get("reliability"),
                "metrics": metrics,
            }

    raise CalibrationError(
        "prediction report contains no serving simulation or latency metrics"
    )


def _extract_observed_serving_latency(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract observed TTFT, TPOT, and throughput from benchmark-serving JSON."""

    source_schema = str(report.get("schema_version") or "")
    metrics: dict[str, float] = {}

    rounds = report.get("rounds")
    if isinstance(rounds, list) and rounds:
        ttft_samples_ms: list[float] = []
        tpot_samples_ms: list[float] = []
        out_tps_samples: list[float] = []
        rps_samples: list[float] = []
        round_ttft_p50: list[float] = []
        round_ttft_p95: list[float] = []

        for rnd in rounds:
            if not isinstance(rnd, Mapping):
                continue
            wall = _finite_number(rnd.get("wall_seconds"))
            succeeded = _finite_number(rnd.get("succeeded"))
            out_tps = _finite_number(
                rnd.get("successful_completion_tokens_per_wall_second")
            )
            if out_tps is not None and out_tps > 0:
                out_tps_samples.append(out_tps)
            if wall is not None and wall > 0 and succeeded is not None and succeeded > 0:
                rps_samples.append(succeeded / wall)

            first_dist = rnd.get("first_nonempty_text_seconds")
            if isinstance(first_dist, Mapping):
                p50 = _finite_number(first_dist.get("p50"))
                p95 = _finite_number(first_dist.get("p95"))
                if p50 is not None:
                    round_ttft_p50.append(p50 * 1_000.0)
                if p95 is not None:
                    round_ttft_p95.append(p95 * 1_000.0)

            reqs = rnd.get("requests")
            if isinstance(reqs, list):
                for row in reqs:
                    if not isinstance(row, Mapping):
                        continue
                    if row.get("status") not in (None, "succeeded"):
                        continue
                    first_s = _finite_number(
                        row.get("first_nonempty_text_seconds")
                    )
                    e2e_s = _finite_number(row.get("end_to_end_seconds"))
                    if first_s is not None:
                        ttft_samples_ms.append(first_s * 1_000.0)
                    explicit_tpot = _finite_number(row.get("tpot_ms"))
                    if explicit_tpot is not None:
                        tpot_samples_ms.append(explicit_tpot)
                    elif first_s is not None and e2e_s is not None:
                        usage = row.get("usage")
                        comp_tokens = (
                            _finite_number(usage.get("completion_tokens"))
                            if isinstance(usage, Mapping)
                            else _finite_number(
                                row.get("completion_tokens_requested")
                            )
                        )
                        if comp_tokens is not None and comp_tokens > 1:
                            decode_s = max(0.0, e2e_s - first_s)
                            tpot_samples_ms.append(
                                (decode_s / (comp_tokens - 1.0)) * 1_000.0
                            )

        if ttft_samples_ms:
            metrics["ttft_p50_ms"] = _percentile(ttft_samples_ms, 0.50)
            metrics["ttft_p95_ms"] = _percentile(ttft_samples_ms, 0.95)
            metrics["ttft_mean_ms"] = statistics.fmean(ttft_samples_ms)
        elif round_ttft_p50:
            metrics["ttft_p50_ms"] = statistics.fmean(round_ttft_p50)
            if round_ttft_p95:
                metrics["ttft_p95_ms"] = statistics.fmean(round_ttft_p95)

        if tpot_samples_ms:
            metrics["tpot_p50_ms"] = _percentile(tpot_samples_ms, 0.50)
            metrics["tpot_p95_ms"] = _percentile(tpot_samples_ms, 0.95)
            metrics["tpot_mean_ms"] = statistics.fmean(tpot_samples_ms)

        if out_tps_samples:
            metrics["output_tokens_per_second"] = statistics.fmean(
                out_tps_samples
            )
        if rps_samples:
            metrics["requests_per_second"] = statistics.fmean(rps_samples)

    if not metrics:
        # Fallback for direct observed summary reports.
        src = (
            report["summary"]
            if isinstance(report.get("summary"), Mapping)
            else report
        )
        ttft = src.get("ttft_ms")
        if isinstance(ttft, Mapping):
            for q in ("p50", "p95", "mean"):
                val = _finite_number(ttft.get(q))
                if val is not None:
                    metrics[f"ttft_{q}_ms"] = val
        tpot = src.get("tpot_ms")
        if isinstance(tpot, Mapping):
            for q in ("p50", "p95", "mean"):
                val = _finite_number(tpot.get(q))
                if val is not None:
                    metrics[f"tpot_{q}_ms"] = val
        for key in ("output_tokens_per_second", "requests_per_second"):
            val = _finite_number(src.get(key))
            if val is not None:
                metrics[key] = val

    if not metrics:
        raise CalibrationError(
            "observation report contains no comparable serving latency metrics"
        )
    return {
        "schema_version": source_schema,
        "metrics": metrics,
    }


def _evaluate_sla_checks(
    comparisons_by_metric: Mapping[str, Mapping[str, Any]],
    *,
    ttft_sla_ms: float | None,
    tpot_sla_ms: float | None,
    report_label: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sla_checks: dict[str, Any] = {}
    false_safe_events: list[dict[str, Any]] = []

    for sla_name, sla_limit, candidates in (
        ("ttft", ttft_sla_ms, ("ttft_p95_ms", "ttft_p50_ms")),
        ("tpot", tpot_sla_ms, ("tpot_p95_ms", "tpot_p50_ms")),
    ):
        if sla_limit is None:
            continue
        chosen = next(
            (comparisons_by_metric[k] for k in candidates if k in comparisons_by_metric),
            None,
        )
        if chosen is None:
            sla_checks[sla_name] = {
                "sla_ms": sla_limit,
                "metric": None,
                "status": "metric_unavailable",
                "false_safe": False,
            }
            continue
        pred = float(chosen["predicted"])
        obs = float(chosen["observed"])
        pred_meets = pred <= sla_limit
        obs_meets = obs <= sla_limit
        is_false_safe = pred_meets and not obs_meets
        entry = {
            "sla_ms": sla_limit,
            "metric": chosen["metric"],
            "predicted_ms": pred,
            "observed_ms": obs,
            "predicted_meets_sla": pred_meets,
            "observed_meets_sla": obs_meets,
            "false_safe": is_false_safe,
            "status": (
                "false_safe"
                if is_false_safe
                else ("both_meet_sla" if (pred_meets and obs_meets) else "safe_or_conservative")
            ),
        }
        sla_checks[sla_name] = entry
        if is_false_safe:
            event = {
                "sla": sla_name,
                "metric": chosen["metric"],
                "sla_ms": sla_limit,
                "predicted_ms": pred,
                "observed_ms": obs,
            }
            if report_label is not None:
                event["report"] = report_label
            false_safe_events.append(event)

    return sla_checks, false_safe_events


def compare_serving_latency_reports(
    prediction: Mapping[str, Any],
    observation: Mapping[str, Any],
    *,
    ttft_sla_ms: float | None = None,
    tpot_sla_ms: float | None = None,
) -> dict[str, Any]:
    """Compare a serving schedule/latency prediction with a benchmark-serving report."""

    ttft_sla = _positive_float_or_none("ttft_sla_ms", ttft_sla_ms)
    tpot_sla = _positive_float_or_none("tpot_sla_ms", tpot_sla_ms)

    pred_info = _extract_predicted_serving_latency(prediction)
    obs_info = _extract_observed_serving_latency(observation)
    pred_metrics = pred_info["metrics"]
    obs_metrics = obs_info["metrics"]

    metric_specs = (
        ("ttft_p50_ms", "ms"),
        ("ttft_p95_ms", "ms"),
        ("tpot_p50_ms", "ms"),
        ("tpot_p95_ms", "ms"),
        ("output_tokens_per_second", "tokens/s"),
        ("requests_per_second", "req/s"),
    )
    comparisons: list[dict[str, Any]] = []
    by_metric: dict[str, dict[str, Any]] = {}
    for metric_name, unit in metric_specs:
        if metric_name not in pred_metrics or metric_name not in obs_metrics:
            continue
        p_val = float(pred_metrics[metric_name])
        o_val = float(obs_metrics[metric_name])
        signed_err = p_val - o_val
        abs_err = abs(signed_err)
        rel_err_pct = (abs_err / o_val * 100.0) if o_val > 0 else None
        signed_rel_pct = (signed_err / o_val * 100.0) if o_val > 0 else None
        row = {
            "metric": metric_name,
            "unit": unit,
            "predicted": round(p_val, 6),
            "observed": round(o_val, 6),
            "signed_error": round(signed_err, 6),
            "absolute_error": round(abs_err, 6),
            "relative_error_percent": (
                round(rel_err_pct, 4) if rel_err_pct is not None else None
            ),
            "signed_relative_error_percent": (
                round(signed_rel_pct, 4) if signed_rel_pct is not None else None
            ),
        }
        comparisons.append(row)
        by_metric[metric_name] = row

    if not comparisons:
        raise CalibrationError(
            "prediction and observation share no comparable serving latency metrics"
        )

    def _err(key: str) -> float | None:
        item = by_metric.get(key)
        return (
            float(item["relative_error_percent"])
            if item is not None and item["relative_error_percent"] is not None
            else None
        )

    ttft_errs = [e for e in (_err("ttft_p50_ms"), _err("ttft_p95_ms")) if e is not None]
    tpot_errs = [e for e in (_err("tpot_p50_ms"), _err("tpot_p95_ms")) if e is not None]
    tp_errs = [
        e
        for e in (_err("output_tokens_per_second"), _err("requests_per_second"))
        if e is not None
    ]
    all_errs = [
        float(c["relative_error_percent"])
        for c in comparisons
        if c["relative_error_percent"] is not None
    ]

    sla_checks, false_safe_events = _evaluate_sla_checks(
        by_metric,
        ttft_sla_ms=ttft_sla,
        tpot_sla_ms=tpot_sla,
    )

    return {
        "schema_version": SERVING_LATENCY_COMPARISON_SCHEMA_VERSION,
        "prediction_schema_version": pred_info["schema_version"],
        "observation_schema_version": obs_info["schema_version"],
        "prediction_reliability": pred_info["reliability"],
        "comparisons": comparisons,
        "summary": {
            "metric_count": len(comparisons),
            "ttft_p50_error_percent": _err("ttft_p50_ms"),
            "ttft_p95_error_percent": _err("ttft_p95_ms"),
            "max_ttft_error_percent": max(ttft_errs) if ttft_errs else None,
            "tpot_p50_error_percent": _err("tpot_p50_ms"),
            "tpot_p95_error_percent": _err("tpot_p95_ms"),
            "max_tpot_error_percent": max(tpot_errs) if tpot_errs else None,
            "output_tokens_per_second_error_percent": _err(
                "output_tokens_per_second"
            ),
            "requests_per_second_error_percent": _err("requests_per_second"),
            "max_throughput_error_percent": max(tp_errs) if tp_errs else None,
            "max_relative_error_percent": max(all_errs) if all_errs else None,
            "false_safe_count": len(false_safe_events),
        },
        "sla_checks": sla_checks,
        "false_safe_events": false_safe_events,
    }


def verify_serving_latency_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    labels: Sequence[str] | None = None,
    max_ttft_error_percent: float = 30.0,
    max_tpot_error_percent: float = 30.0,
    max_throughput_error_percent: float = 30.0,
    ttft_sla_ms: float | None = None,
    tpot_sla_ms: float | None = None,
    max_false_safe_count: int = 0,
) -> dict[str, Any]:
    """Verify serving latency comparison reports against error and SLA gates."""

    if not reports:
        raise CalibrationError("at least one serving latency comparison report is required")
    if labels is not None and len(labels) != len(reports):
        raise CalibrationError("labels and reports must have the same length")
    _validate_percentage("max_ttft_error_percent", max_ttft_error_percent)
    _validate_percentage("max_tpot_error_percent", max_tpot_error_percent)
    _validate_percentage(
        "max_throughput_error_percent", max_throughput_error_percent
    )
    ttft_sla = _positive_float_or_none("ttft_sla_ms", ttft_sla_ms)
    tpot_sla = _positive_float_or_none("tpot_sla_ms", tpot_sla_ms)
    if (
        not isinstance(max_false_safe_count, int)
        or isinstance(max_false_safe_count, bool)
        or max_false_safe_count < 0
    ):
        raise CalibrationError(
            "max_false_safe_count must be a non-negative integer"
        )

    ttft_errors: list[float] = []
    tpot_errors: list[float] = []
    throughput_errors: list[float] = []
    false_safe_events: list[dict[str, Any]] = []
    report_results: list[dict[str, Any]] = []

    for index, report in enumerate(reports):
        label = str(labels[index]) if labels is not None else f"report_{index}"
        if report.get("schema_version") != SERVING_LATENCY_COMPARISON_SCHEMA_VERSION:
            raise CalibrationError(
                f"{label}: expected schema_version "
                f"{SERVING_LATENCY_COMPARISON_SCHEMA_VERSION!r}"
            )
        raw_comps = report.get("comparisons")
        if not isinstance(raw_comps, list) or not raw_comps:
            raise CalibrationError(f"{label}: comparison report is empty")

        by_metric = {
            str(item["metric"]): item
            for item in raw_comps
            if isinstance(item, Mapping) and item.get("metric")
        }
        for key in ("ttft_p50_ms", "ttft_p95_ms"):
            if key in by_metric and by_metric[key].get("relative_error_percent") is not None:
                ttft_errors.append(float(by_metric[key]["relative_error_percent"]))
        for key in ("tpot_p50_ms", "tpot_p95_ms"):
            if key in by_metric and by_metric[key].get("relative_error_percent") is not None:
                tpot_errors.append(float(by_metric[key]["relative_error_percent"]))
        for key in ("output_tokens_per_second", "requests_per_second"):
            if key in by_metric and by_metric[key].get("relative_error_percent") is not None:
                throughput_errors.append(
                    float(by_metric[key]["relative_error_percent"])
                )

        if ttft_sla is not None or tpot_sla is not None:
            _, sla_events = _evaluate_sla_checks(
                by_metric,
                ttft_sla_ms=ttft_sla,
                tpot_sla_ms=tpot_sla,
                report_label=label,
            )
            false_safe_events.extend(sla_events)
        else:
            existing_fs = report.get("false_safe_events")
            if isinstance(existing_fs, list):
                for ev in existing_fs:
                    if isinstance(ev, Mapping):
                        false_safe_events.append({"report": label, **ev})

        report_results.append(
            {
                "id": label,
                "metric_count": len(raw_comps),
                "prediction_reliability": report.get("prediction_reliability"),
            }
        )

    max_ttft = max(ttft_errors) if ttft_errors else None
    max_tpot = max(tpot_errors) if tpot_errors else None
    max_tp = max(throughput_errors) if throughput_errors else None

    failures: list[dict[str, Any]] = []
    if max_ttft is not None and max_ttft > max_ttft_error_percent:
        failures.append(
            {
                "gate": "max_ttft_error_percent",
                "actual": max_ttft,
                "maximum": max_ttft_error_percent,
            }
        )
    if max_tpot is not None and max_tpot > max_tpot_error_percent:
        failures.append(
            {
                "gate": "max_tpot_error_percent",
                "actual": max_tpot,
                "maximum": max_tpot_error_percent,
            }
        )
    if max_tp is not None and max_tp > max_throughput_error_percent:
        failures.append(
            {
                "gate": "max_throughput_error_percent",
                "actual": max_tp,
                "maximum": max_throughput_error_percent,
            }
        )
    if len(false_safe_events) > max_false_safe_count:
        failures.append(
            {
                "gate": "max_false_safe_count",
                "actual": len(false_safe_events),
                "maximum": max_false_safe_count,
            }
        )

    return {
        "schema_version": SERVING_LATENCY_VERIFICATION_SCHEMA_VERSION,
        "status": "passed" if not failures else "failed",
        "report_count": len(reports),
        "thresholds": {
            "max_ttft_error_percent": max_ttft_error_percent,
            "max_tpot_error_percent": max_tpot_error_percent,
            "max_throughput_error_percent": max_throughput_error_percent,
            "ttft_sla_ms": ttft_sla,
            "tpot_sla_ms": tpot_sla,
            "max_false_safe_count": max_false_safe_count,
        },
        "metrics": {
            "max_ttft_error_percent": max_ttft,
            "max_tpot_error_percent": max_tpot,
            "max_throughput_error_percent": max_tp,
            "false_safe_count": len(false_safe_events),
        },
        "false_safe_events": false_safe_events,
        "reports": report_results,
        "failures": failures,
    }


def _print_serving_latency_comparison(report: Mapping[str, Any]) -> None:
    summary = report["summary"]
    print("FakeGPU serving latency calibration comparison")
    print(f"  metrics compared: {summary['metric_count']}")
    for row in report["comparisons"]:
        err = row["relative_error_percent"]
        err_text = f"{err:.2f}%" if err is not None else "n/a"
        print(
            f"  {row['metric']}: predicted={row['predicted']:.3f} {row['unit']}, "
            f"observed={row['observed']:.3f} {row['unit']} (error={err_text})"
        )
    if summary["false_safe_count"]:
        print(f"  SLA false-safe violations: {summary['false_safe_count']}")


def _print_serving_latency_verification(report: Mapping[str, Any]) -> None:
    metrics = report["metrics"]
    print(f"FakeGPU serving latency verification: {report['status']}")
    for key, label in (
        ("max_ttft_error_percent", "max TTFT error"),
        ("max_tpot_error_percent", "max TPOT error"),
        ("max_throughput_error_percent", "max throughput error"),
    ):
        val = metrics.get(key)
        print(
            f"  {label}: {val:.2f}%" if val is not None else f"  {label}: n/a"
        )
    print(f"  SLA false-safe count: {metrics['false_safe_count']}")
    for failure in report["failures"]:
        print(f"  failed gate: {failure['gate']}")


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "COMPARISON_SCHEMA_VERSION",
    "SERVING_LATENCY_COMPARISON_SCHEMA_VERSION",
    "SERVING_LATENCY_VERIFICATION_SCHEMA_VERSION",
    "VERIFICATION_SCHEMA_VERSION",
    "CalibrationError",
    "build_workload_calibration_bundle",
    "compare_memory_reports",
    "compare_serving_latency_reports",
    "main",
    "verify_calibration_reports",
    "verify_serving_latency_reports",
]
