"""Hardware microbench calibration profiles and schema validation.

Produces and validates ``fakegpu.microbench_profile.v1`` calibration profiles
describing hardware/software performance surfaces (kernel launch overhead,
HBM bandwidth saturation curve, GEMM efficiency grid, SDPA attention
efficiency, and collective bus-bandwidth curves).

Privacy compliance (AGENTS.md):
Publicly exported microbench profiles identify hardware strictly by
``target_profile`` and ``architecture`` (for example ``Ampere``, ``Hopper``,
``Blackwell``). Physical GPU model names, UUIDs, serial numbers, PCI bus IDs,
and hostnames are redacted and rejected by schema validation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .performance_model import profile_roofline
from .profile_catalog import architecture_for_compute_capability, get_profile
from .structured_io import canonical_sha256, load_mapping


SCHEMA_VERSION = "fakegpu.microbench_profile.v1"

CALIBRATION_MODES = ("measured_cuda", "synthetic_profile_baseline")
SUPPORTED_MICROBENCH_DTYPES = ("bf16", "fp16", "fp32", "tf32", "fp8", "fp4", "int8")
DEFAULT_MICROBENCH_DTYPES = ("bf16", "fp16", "fp32", "fp8")

DTYPE_ELEMENT_BYTES: dict[str, float] = {
    "fp64": 8.0,
    "fp32": 4.0,
    "tf32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "fp4": 0.5,
    "int4": 0.5,
}

# Keys that must never appear in a public microbench profile (AGENTS.md).
FORBIDDEN_PRIVACY_KEYS = frozenset(
    {
        "gpu_uuid",
        "uuid",
        "serial",
        "serial_number",
        "hostname",
        "host_name",
        "machine_name",
        "machine_id",
        "physical_gpu_name",
        "physical_model",
        "gpu_name",
        "device_name",
        "pci_bus_id",
    }
)

REDACTED_HARDWARE_FIELDS = (
    "physical_gpu_name",
    "gpu_uuid",
    "serial_number",
    "hostname",
    "pci_bus_id",
)

_GPU_UUID_PATTERN = re.compile(
    r"(?:GPU|MIG)-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_RFC4122_UUID_PATTERN = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

DEFAULT_HBM_SWEEP_BYTES = (
    65_536,
    262_144,
    1_048_576,
    4_194_304,
    16_777_216,
    67_108_864,
    268_435_456,
)

DEFAULT_GEMM_SHAPES: tuple[tuple[int, int, int], ...] = (
    (16, 1024, 1024),
    (64, 1024, 1024),
    (256, 1024, 1024),
    (1024, 1024, 1024),
    (16, 4096, 4096),
    (64, 4096, 4096),
    (128, 4096, 4096),
    (512, 4096, 4096),
    (2048, 4096, 4096),
    (4096, 4096, 4096),
    (128, 4096, 11008),
    (2048, 4096, 11008),
)

DEFAULT_COMM_SWEEP_BYTES = (
    65_536,
    1_048_576,
    16_777_216,
    134_217_728,
)

_ARCHITECTURE_LAUNCH_US: dict[str, tuple[float, float]] = {
    "blackwell": (5.4, 0.9),
    "hopper": (5.8, 1.0),
    "ada": (6.2, 1.1),
    "ampere": (6.4, 1.1),
    "turing": (7.2, 1.4),
    "volta": (7.5, 1.5),
    "pascal": (8.5, 2.0),
    "maxwell": (9.5, 2.5),
}


class MicrobenchError(ValueError):
    """Raised when microbench calibration or profile validation fails."""


def normalize_architecture_label(architecture: str) -> str:
    """Return a title-cased architecture label such as ``Ampere`` or ``Blackwell``."""

    cleaned = str(architecture or "").strip()
    if not cleaned:
        raise MicrobenchError("architecture must be a non-empty string")
    return cleaned.lower().title()


def redact_hardware_metadata(
    raw_metadata: Mapping[str, Any],
    *,
    target_profile: str,
) -> dict[str, Any]:
    """Build a privacy-redacted ``hardware_identity`` from raw host/CUDA metadata.

    Strips physical GPU model strings, UUIDs, serial numbers, PCI bus IDs,
    and hostnames, preserving only ``target_profile``, ``architecture``,
    ``compute_capability``, and ``total_memory_bytes``.
    """

    profile = get_profile(target_profile)
    capability = raw_metadata.get("compute_capability")
    if (
        isinstance(capability, Sequence)
        and not isinstance(capability, (str, bytes))
        and len(capability) == 2
        and all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for value in capability
        )
    ):
        cc = [int(capability[0]), int(capability[1])]
        arch_from_cc = architecture_for_compute_capability(cc[0], cc[1])
        arch = (
            arch_from_cc
            if arch_from_cc != "unknown"
            else profile.architecture
        )
    else:
        cc = [int(profile.compute_major), int(profile.compute_minor)]
        arch = profile.architecture

    raw_total_mem = raw_metadata.get("total_memory_bytes")
    if (
        isinstance(raw_total_mem, int)
        and not isinstance(raw_total_mem, bool)
        and raw_total_mem > 0
    ):
        total_memory_bytes = int(raw_total_mem)
    else:
        total_memory_bytes = int(profile.device_memory_bytes)

    return {
        "target_profile": profile.id,
        "architecture": normalize_architecture_label(arch),
        "compute_capability": cc,
        "total_memory_bytes": total_memory_bytes,
    }


def _check_privacy_clean(payload: Any, *, path: str = "$") -> None:
    if isinstance(payload, Mapping):
        for raw_key, value in payload.items():
            key = str(raw_key)
            if key.lower() in FORBIDDEN_PRIVACY_KEYS:
                raise MicrobenchError(
                    f"microbench profile contains forbidden hardware-identifying "
                    f"field {path}.{key}"
                )
            _check_privacy_clean(value, path=f"{path}.{key}")
    elif isinstance(payload, list):
        for index, item in enumerate(payload):
            _check_privacy_clean(item, path=f"{path}[{index}]")
    elif isinstance(payload, str):
        if _GPU_UUID_PATTERN.search(payload) or _RFC4122_UUID_PATTERN.search(payload):
            raise MicrobenchError(
                f"microbench profile contains unredacted UUID-like value at {path}"
            )


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise MicrobenchError(f"{name} must be a positive integer")
    return int(value)


def _positive_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise MicrobenchError(f"{name} must be a finite positive number")
    return float(value)


def _nonnegative_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise MicrobenchError(f"{name} must be a finite non-negative number")
    return float(value)


def _nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MicrobenchError(f"{name} must be a non-empty string")
    return value.strip()


def validate_microbench_profile(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate a ``fakegpu.microbench_profile.v1`` mapping."""

    if not isinstance(payload, Mapping):
        raise MicrobenchError("microbench profile must be a mapping")

    if payload.get("schema_version") != SCHEMA_VERSION:
        raise MicrobenchError(
            f"unsupported microbench schema_version {payload.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION!r}"
        )

    _check_privacy_clean(payload)

    # 1. hardware_identity
    hw = payload.get("hardware_identity")
    if not isinstance(hw, Mapping):
        raise MicrobenchError("hardware_identity must be an object")
    target_profile = _nonempty_str(hw.get("target_profile"), "hardware_identity.target_profile")
    architecture = normalize_architecture_label(
        _nonempty_str(hw.get("architecture"), "hardware_identity.architecture")
    )
    cc_raw = hw.get("compute_capability")
    if (
        not isinstance(cc_raw, Sequence)
        or isinstance(cc_raw, (str, bytes))
        or len(cc_raw) != 2
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item < 0
            for item in cc_raw
        )
    ):
        raise MicrobenchError(
            "hardware_identity.compute_capability must be a 2-element non-negative integer list"
        )
    total_memory_bytes = _positive_int(
        hw.get("total_memory_bytes"),
        "hardware_identity.total_memory_bytes",
    )

    # 2. software_stack
    stack_raw = payload.get("software_stack")
    if not isinstance(stack_raw, Mapping):
        raise MicrobenchError("software_stack must be an object")
    software_stack: dict[str, str] = {}
    for required_key in ("torch_version", "cuda_version", "cublas_version", "nccl_version"):
        if required_key not in stack_raw:
            raise MicrobenchError(f"software_stack.{required_key} is required")
    for key, value in stack_raw.items():
        software_stack[_nonempty_str(str(key), "software_stack key")] = _nonempty_str(
            value, f"software_stack.{key}"
        )

    # 3. kernel_launch_overhead_us
    launch_raw = payload.get("kernel_launch_overhead_us")
    if not isinstance(launch_raw, Mapping):
        raise MicrobenchError("kernel_launch_overhead_us must be an object")
    kernel_launch = {
        "eager_median": _positive_float(
            launch_raw.get("eager_median"),
            "kernel_launch_overhead_us.eager_median",
        ),
        "cudagraph_median": _positive_float(
            launch_raw.get("cudagraph_median"),
            "kernel_launch_overhead_us.cudagraph_median",
        ),
    }

    # 4. hbm_bandwidth_curve
    hbm_raw = payload.get("hbm_bandwidth_curve")
    if not isinstance(hbm_raw, list) or not hbm_raw:
        raise MicrobenchError("hbm_bandwidth_curve must be a non-empty list")
    hbm_curve: list[dict[str, Any]] = []
    for index, entry in enumerate(hbm_raw):
        if not isinstance(entry, Mapping):
            raise MicrobenchError(f"hbm_bandwidth_curve[{index}] must be an object")
        hbm_curve.append(
            {
                "bytes": _positive_int(entry.get("bytes"), f"hbm_bandwidth_curve[{index}].bytes"),
                "effective_gbps": _positive_float(
                    entry.get("effective_gbps"),
                    f"hbm_bandwidth_curve[{index}].effective_gbps",
                ),
                "tier": _nonempty_str(entry.get("tier"), f"hbm_bandwidth_curve[{index}].tier"),
            }
        )
    hbm_curve.sort(key=lambda item: item["bytes"])

    # 5. gemm_efficiency_grid
    gemm_raw = payload.get("gemm_efficiency_grid")
    if not isinstance(gemm_raw, Mapping) or not gemm_raw:
        raise MicrobenchError("gemm_efficiency_grid must be a non-empty object")
    gemm_grid: dict[str, list[dict[str, Any]]] = {}
    for dtype_key, points_raw in gemm_raw.items():
        dtype = _nonempty_str(str(dtype_key), "gemm_efficiency_grid dtype").lower()
        if not isinstance(points_raw, list) or not points_raw:
            raise MicrobenchError(
                f"gemm_efficiency_grid.{dtype} must be a non-empty list"
            )
        parsed_points: list[dict[str, Any]] = []
        for idx, pt in enumerate(points_raw):
            if not isinstance(pt, Mapping):
                raise MicrobenchError(
                    f"gemm_efficiency_grid.{dtype}[{idx}] must be an object"
                )
            parsed_points.append(
                {
                    "m": _positive_int(pt.get("m"), f"gemm_efficiency_grid.{dtype}[{idx}].m"),
                    "n": _positive_int(pt.get("n"), f"gemm_efficiency_grid.{dtype}[{idx}].n"),
                    "k": _positive_int(pt.get("k"), f"gemm_efficiency_grid.{dtype}[{idx}].k"),
                    "achieved_tflops": _positive_float(
                        pt.get("achieved_tflops"),
                        f"gemm_efficiency_grid.{dtype}[{idx}].achieved_tflops",
                    ),
                    "time_us": _positive_float(
                        pt.get("time_us"),
                        f"gemm_efficiency_grid.{dtype}[{idx}].time_us",
                    ),
                }
            )
        gemm_grid[dtype] = parsed_points

    # 6. attention_efficiency
    attn_raw = payload.get("attention_efficiency")
    if not isinstance(attn_raw, Mapping) or not attn_raw:
        raise MicrobenchError("attention_efficiency must be a non-empty object")
    attention_efficiency: dict[str, dict[str, float]] = {}
    for attn_key, spec in attn_raw.items():
        key = _nonempty_str(str(attn_key), "attention_efficiency key")
        if not isinstance(spec, Mapping):
            raise MicrobenchError(f"attention_efficiency.{key} must be an object")
        entry: dict[str, float] = {
            "overhead_us": _nonnegative_float(
                spec.get("overhead_us"), f"attention_efficiency.{key}.overhead_us"
            ),
        }
        has_eff = False
        if "compute_efficiency" in spec and spec["compute_efficiency"] is not None:
            eff = _positive_float(
                spec["compute_efficiency"],
                f"attention_efficiency.{key}.compute_efficiency",
            )
            if eff > 1.0:
                raise MicrobenchError(
                    f"attention_efficiency.{key}.compute_efficiency must be <= 1.0"
                )
            entry["compute_efficiency"] = eff
            has_eff = True
        if "bandwidth_efficiency" in spec and spec["bandwidth_efficiency"] is not None:
            eff = _positive_float(
                spec["bandwidth_efficiency"],
                f"attention_efficiency.{key}.bandwidth_efficiency",
            )
            if eff > 1.0:
                raise MicrobenchError(
                    f"attention_efficiency.{key}.bandwidth_efficiency must be <= 1.0"
                )
            entry["bandwidth_efficiency"] = eff
            has_eff = True
        if not has_eff:
            raise MicrobenchError(
                f"attention_efficiency.{key} must define compute_efficiency or bandwidth_efficiency"
            )
        attention_efficiency[key] = entry

    # 7. collective_busbw_curves
    comm_raw = payload.get("collective_busbw_curves")
    if not isinstance(comm_raw, Mapping):
        raise MicrobenchError("collective_busbw_curves must be an object")
    collective_curves: dict[str, list[dict[str, Any]]] = {}
    for op_key, points_raw in comm_raw.items():
        op_name = _nonempty_str(str(op_key), "collective_busbw_curves op").lower()
        if not isinstance(points_raw, list):
            raise MicrobenchError(
                f"collective_busbw_curves.{op_name} must be a list"
            )
        parsed_comm: list[dict[str, Any]] = []
        for idx, pt in enumerate(points_raw):
            if not isinstance(pt, Mapping):
                raise MicrobenchError(
                    f"collective_busbw_curves.{op_name}[{idx}] must be an object"
                )
            ws = _positive_int(
                pt.get("world_size"),
                f"collective_busbw_curves.{op_name}[{idx}].world_size",
            )
            if ws < 2:
                raise MicrobenchError(
                    f"collective_busbw_curves.{op_name}[{idx}].world_size must be >= 2"
                )
            parsed_comm.append(
                {
                    "world_size": ws,
                    "bytes": _positive_int(
                        pt.get("bytes"),
                        f"collective_busbw_curves.{op_name}[{idx}].bytes",
                    ),
                    "latency_us": _nonnegative_float(
                        pt.get("latency_us"),
                        f"collective_busbw_curves.{op_name}[{idx}].latency_us",
                    ),
                    "busbw_gbps": _positive_float(
                        pt.get("busbw_gbps"),
                        f"collective_busbw_curves.{op_name}[{idx}].busbw_gbps",
                    ),
                }
            )
        parsed_comm.sort(key=lambda item: (item["world_size"], item["bytes"]))
        collective_curves[op_name] = parsed_comm

    # 8. provenance
    prov_raw = payload.get("provenance")
    if not isinstance(prov_raw, Mapping):
        raise MicrobenchError("provenance must be an object")
    calibration_mode = _nonempty_str(
        prov_raw.get("calibration_mode"),
        "provenance.calibration_mode",
    )
    if calibration_mode not in CALIBRATION_MODES:
        raise MicrobenchError(
            f"provenance.calibration_mode must be one of {', '.join(CALIBRATION_MODES)}"
        )
    repetitions = _positive_int(
        prov_raw.get("repetitions", 1),
        "provenance.repetitions",
    )
    reliability_label = (
        "Calibrated (microbench)"
        if calibration_mode == "measured_cuda"
        else "Modeled (synthetic_profile_baseline)"
    )
    provenance = dict(prov_raw)
    provenance["calibration_mode"] = calibration_mode
    provenance["reliability_label"] = str(
        prov_raw.get("reliability_label") or reliability_label
    )
    provenance["repetitions"] = repetitions
    provenance["privacy_redacted"] = bool(prov_raw.get("privacy_redacted", True))

    result = {
        "schema_version": SCHEMA_VERSION,
        "hardware_identity": {
            "target_profile": target_profile,
            "architecture": architecture,
            "compute_capability": [int(cc_raw[0]), int(cc_raw[1])],
            "total_memory_bytes": total_memory_bytes,
        },
        "software_stack": software_stack,
        "kernel_launch_overhead_us": kernel_launch,
        "hbm_bandwidth_curve": hbm_curve,
        "gemm_efficiency_grid": gemm_grid,
        "attention_efficiency": attention_efficiency,
        "collective_busbw_curves": collective_curves,
        "provenance": provenance,
    }
    return result


def load_microbench_profile(path: str | Path) -> dict[str, Any]:
    """Load and strictly validate a microbench calibration profile from disk."""

    raw = load_mapping(path)
    return validate_microbench_profile(raw)


def _peak_tflops_for_dtype(
    hardware: Mapping[str, Any],
    dtype: str,
) -> float | None:
    peaks = hardware["peak_throughput"]
    candidates = {
        "bf16": ("tensor_bf16", "bf16"),
        "fp16": ("tensor_fp16", "fp16"),
        "fp32": ("fp32",),
        "tf32": ("tensor_tf32", "fp32"),
        "fp8": ("tensor_fp8",),
        "fp4": ("tensor_fp4",),
        "int8": ("tensor_int8",),
    }.get(dtype, ())
    for key in candidates:
        entry = peaks.get(key)
        if entry is not None and entry["operations_per_second"] > 0:
            return float(entry["operations_per_second"]) / 1e12
    return None


def _classify_hbm_tier(size_bytes: int) -> str:
    if size_bytes <= 262_144:
        return "l2_or_launch"
    if size_bytes <= 33_554_432:
        return "hbm_ramp"
    return "hbm_saturated"


def _parse_dtypes(
    dtypes: Sequence[str] | str | None,
    hardware: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    if dtypes is None:
        requested = list(DEFAULT_MICROBENCH_DTYPES)
    elif isinstance(dtypes, str):
        requested = [part.strip().lower() for part in dtypes.split(",") if part.strip()]
    else:
        requested = [str(part).strip().lower() for part in dtypes if str(part).strip()]

    if not requested:
        raise MicrobenchError("at least one dtype must be specified")

    deduped: list[str] = []
    for item in requested:
        if item not in SUPPORTED_MICROBENCH_DTYPES:
            raise MicrobenchError(
                f"unsupported dtype {item!r}; supported dtypes: "
                f"{', '.join(SUPPORTED_MICROBENCH_DTYPES)}"
            )
        if item not in deduped:
            deduped.append(item)

    supported: list[str] = []
    skipped: list[str] = []
    for item in deduped:
        if _peak_tflops_for_dtype(hardware, item) is not None:
            supported.append(item)
        else:
            skipped.append(item)

    if not supported:
        raise MicrobenchError(
            f"profile {hardware['profile_id']!r} has no peak throughput for any "
            f"requested dtype ({', '.join(deduped)})"
        )
    return supported, skipped


def build_synthetic_microbench_profile(
    profile_id: str,
    *,
    dtypes: Sequence[str] | str | None = None,
    include_comm: bool = False,
    repetitions: int = 1,
    world_sizes: Sequence[int] = (2, 4, 8),
) -> dict[str, Any]:
    """Generate a deterministic synthetic baseline microbench profile offline.

    Explicitly tagged ``calibration_mode="synthetic_profile_baseline"`` and
    ``reliability_label="Modeled (synthetic_profile_baseline)"`` so it is
    never confused with measured physical GPU calibration data.
    """

    repetitions = _positive_int(repetitions, "repetitions")
    profile = get_profile(profile_id)
    hardware = profile_roofline(profile.id)
    selected_dtypes, skipped_dtypes = _parse_dtypes(dtypes, hardware)

    sm_count = max(1, int(hardware["sm_count"]))
    peak_hbm_gbps = float(hardware["profile_memory_bandwidth_bytes_per_second"]) / 1e9
    arch_lower = profile.architecture.lower()
    eager_us, cudagraph_us = _ARCHITECTURE_LAUNCH_US.get(arch_lower, (6.5, 1.2))

    # Synthetic HBM bandwidth curve: launch/L2 dominated at small sizes,
    # saturating near ~82% of theoretical HBM peak at large sizes.
    hbm_curve: list[dict[str, Any]] = []
    saturated_gbps = peak_hbm_gbps * 0.82
    for size_bytes in DEFAULT_HBM_SWEEP_BYTES:
        # Smooth saturation model: time = launch_us + 2*bytes / saturated_bps
        transfer_bytes = 2.0 * size_bytes
        ideal_us = (transfer_bytes / (saturated_gbps * 1e9)) * 1e6
        effective_us = eager_us * 0.65 + ideal_us * (1.0 + 0.35 / (1.0 + size_bytes / 4_194_304.0))
        eff_gbps = round(transfer_bytes / (effective_us * 1e3), 2)
        hbm_curve.append(
            {
                "bytes": int(size_bytes),
                "effective_gbps": eff_gbps,
                "tier": _classify_hbm_tier(size_bytes),
            }
        )

    # Synthetic GEMM efficiency grid using wave quantization + HBM roof.
    gemm_grid: dict[str, list[dict[str, Any]]] = {}
    for dtype in selected_dtypes:
        peak_tflops = _peak_tflops_for_dtype(hardware, dtype)
        assert peak_tflops is not None
        elem_bytes = DTYPE_ELEMENT_BYTES[dtype]
        tile_m, tile_n = (64, 64) if dtype == "fp32" else (128, 128)
        eta_tc = 0.78 if dtype != "fp32" else 0.72
        points: list[dict[str, Any]] = []
        for m, n, k in DEFAULT_GEMM_SHAPES:
            flops = 2.0 * m * n * k
            tiles = math.ceil(m / tile_m) * math.ceil(n / tile_n)
            waves = math.ceil(tiles / sm_count)
            wave_eff = tiles / (waves * sm_count)
            k_factor = min(1.0, (k / 256.0) ** 0.25)
            compute_us = (flops / (peak_tflops * 1e12 * eta_tc * wave_eff * k_factor)) * 1e6
            total_bytes = (m * k + k * n + m * n) * elem_bytes
            mem_us = (total_bytes / (saturated_gbps * 1e9)) * 1e6
            time_us = eager_us + max(compute_us, mem_us)
            achieved_tflops = flops / (time_us * 1e6)
            points.append(
                {
                    "m": int(m),
                    "n": int(n),
                    "k": int(k),
                    "achieved_tflops": round(achieved_tflops, 4),
                    "time_us": round(time_us, 4),
                }
            )
        gemm_grid[dtype] = points

    # Synthetic SDPA attention efficiency
    attention_efficiency: dict[str, dict[str, float]] = {}
    for dtype in selected_dtypes:
        prefill_eff = 0.62 if dtype in {"bf16", "fp16", "fp8"} else 0.48
        decode_eff = 0.74 if dtype in {"bf16", "fp16", "fp8"} else 0.68
        attention_efficiency[f"sdpa_prefill_{dtype}"] = {
            "compute_efficiency": prefill_eff,
            "overhead_us": round(eager_us * 1.8, 2),
        }
        attention_efficiency[f"sdpa_decode_{dtype}"] = {
            "bandwidth_efficiency": decode_eff,
            "overhead_us": round(eager_us * 1.5, 2),
        }

    # Optional synthetic collective busbw curves
    collective_curves: dict[str, list[dict[str, Any]]] = {}
    if include_comm:
        # Profile NVLink bandwidth is bidirectional GB/s -> unidirectional = / 2.
        if profile.nvlink_bandwidth_gbps and profile.nvlink_bandwidth_gbps > 0:
            unidir_gbps = float(profile.nvlink_bandwidth_gbps) / 2.0
            base_alpha_us = 2.0
            bus_efficiency = 0.86
        else:
            # PCIe fallback (e.g. Gen4 x16 ~ 25 GB/s, Gen5 x16 ~ 50 GB/s)
            pcie_gen = profile.pcie_generation or 4
            unidir_gbps = 50.0 if pcie_gen >= 5 else 25.0
            base_alpha_us = 6.0
            bus_efficiency = 0.78

        peak_busbw_gbps = unidir_gbps * bus_efficiency
        normalized_ws = sorted({int(w) for w in world_sizes if int(w) >= 2})
        if not normalized_ws:
            normalized_ws = [8]

        for op_name in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
            entries: list[dict[str, Any]] = []
            for ws in normalized_ws:
                if op_name == "all_reduce":
                    factor = 2.0 * (ws - 1) / ws
                    hop_alpha = 2.0 * (ws - 1) * base_alpha_us
                else:
                    factor = (ws - 1) / ws
                    hop_alpha = (ws - 1) * base_alpha_us
                for size_bytes in DEFAULT_COMM_SWEEP_BYTES:
                    transfer_us = (size_bytes * factor) / (peak_busbw_gbps * 1e3)
                    latency_us = hop_alpha + transfer_us
                    busbw_gbps = (size_bytes * factor) / (latency_us * 1e3)
                    entries.append(
                        {
                            "world_size": ws,
                            "bytes": int(size_bytes),
                            "latency_us": round(latency_us, 4),
                            "busbw_gbps": round(busbw_gbps, 4),
                        }
                    )
            collective_curves[op_name] = entries

    hardware_identity = redact_hardware_metadata(
        {
            "compute_capability": [profile.compute_major, profile.compute_minor],
            "total_memory_bytes": profile.device_memory_bytes,
        },
        target_profile=profile.id,
    )

    core_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "hardware_identity": hardware_identity,
        "software_stack": {
            "torch_version": "synthetic",
            "cuda_version": "synthetic",
            "cublas_version": "synthetic",
            "nccl_version": "synthetic",
        },
        "kernel_launch_overhead_us": {
            "eager_median": round(eager_us, 4),
            "cudagraph_median": round(cudagraph_us, 4),
        },
        "hbm_bandwidth_curve": hbm_curve,
        "gemm_efficiency_grid": gemm_grid,
        "attention_efficiency": attention_efficiency,
        "collective_busbw_curves": collective_curves,
    }
    digest = canonical_sha256(core_payload)
    notes = [
        "Synthetic baseline generated analytically from profile specifications; not measured on a physical GPU.",
        "Use 'fakegpu calibrate microbench' on a physical CUDA host (without --synthetic) for measured calibration.",
    ]
    if skipped_dtypes:
        notes.append(
            "Skipped dtypes without peak throughput on this profile: "
            + ", ".join(skipped_dtypes)
        )

    core_payload["provenance"] = {
        "calibration_mode": "synthetic_profile_baseline",
        "reliability_label": "Modeled (synthetic_profile_baseline)",
        "repetitions": repetitions,
        "privacy_redacted": True,
        "redacted_fields": list(REDACTED_HARDWARE_FIELDS),
        "skipped_dtypes": skipped_dtypes,
        "profile_digest": f"sha256:{digest}",
        "notes": notes,
    }
    return validate_microbench_profile(core_payload)


def run_microbench(
    *,
    target_profile: str,
    dtypes: Sequence[str] | str | None = None,
    include_comm: bool = False,
    repetitions: int = 5,
    synthetic: bool = False,
    world_sizes: Sequence[int] = (2, 4, 8),
) -> dict[str, Any]:
    """Run either a synthetic baseline or a real CUDA microbench calibration."""

    if synthetic:
        return build_synthetic_microbench_profile(
            target_profile,
            dtypes=dtypes,
            include_comm=include_comm,
            repetitions=repetitions,
            world_sizes=world_sizes,
        )
    from ._microbench_cuda import run_cuda_microbench

    return run_cuda_microbench(
        target_profile=target_profile,
        dtypes=dtypes,
        include_comm=include_comm,
        repetitions=repetitions,
    )


__all__ = [
    "CALIBRATION_MODES",
    "DEFAULT_COMM_SWEEP_BYTES",
    "DEFAULT_GEMM_SHAPES",
    "DEFAULT_HBM_SWEEP_BYTES",
    "DEFAULT_MICROBENCH_DTYPES",
    "DTYPE_ELEMENT_BYTES",
    "FORBIDDEN_PRIVACY_KEYS",
    "MicrobenchError",
    "REDACTED_HARDWARE_FIELDS",
    "SCHEMA_VERSION",
    "SUPPORTED_MICROBENCH_DTYPES",
    "build_synthetic_microbench_profile",
    "load_microbench_profile",
    "normalize_architecture_label",
    "redact_hardware_metadata",
    "run_microbench",
    "validate_microbench_profile",
]
