"""Operator-level GPU performance model (GEMM, Attention, Fused Memory, Collectives).

Implements ``fakegpu.op_perf_estimate.v1`` dual-track estimation:
- Analytical microarchitecture formulas (``Modeled (analytical)``) when no
  hardware microbench profile is provided.
- Log-space interpolation over measured microbench curves
  (``Calibrated (microbench)``) with explicit convex/bounding-box hull checks
  and automatic downgrade to ``Modeled (extrapolated)`` outside the measured
  grid hull or across mismatched profiles.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .microbench import (
    DTYPE_ELEMENT_BYTES,
    validate_microbench_profile,
)
from .performance_model import PerformanceModelError, profile_roofline
from .topology import Topology, simulate_collective


SCHEMA_VERSION = "fakegpu.op_perf_estimate.v1"

DEFAULT_EAGER_LAUNCH_US = 6.5
DEFAULT_CUDAGRAPH_LAUNCH_US = 1.5
DEFAULT_COLLECTIVE_BANDWIDTH_GBPS = 300.0
DEFAULT_COLLECTIVE_LATENCY_US = 2.0

_RELIABILITY_INTERVALS: dict[str, tuple[float, float]] = {
    "Calibrated (microbench)": (0.88, 1.15),
    "Modeled (synthetic_profile_baseline)": (0.78, 1.35),
    "Modeled (analytical)": (0.75, 1.45),
    "Modeled (extrapolated)": (0.65, 1.65),
}

_ATTENTION_BACKENDS = ("sdpa", "flash_attn", "flash_attn_2", "flash_attn_3", "math", "triton")
_ATTENTION_LAYOUTS = ("mha", "gqa", "mqa", "mla", "mla_latent", "mla_decompressed")
_FUSION_MODES = ("eager", "torch_compile", "vllm_fused")
_COLLECTIVE_OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "broadcast")
_COLLECTIVE_ALGORITHMS = ("auto", "ring", "tree", "nvls", "hierarchical")


class OpPerfModelError(PerformanceModelError):
    """Raised when an operator performance specification is invalid."""


def _pos_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise OpPerfModelError(f"{name} must be a positive integer")
    return int(value)


def _nonneg_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise OpPerfModelError(f"{name} must be a non-negative integer")
    return int(value)


def _pos_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise OpPerfModelError(f"{name} must be a finite positive number")
    return float(value)


def _nonneg_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise OpPerfModelError(f"{name} must be a finite non-negative number")
    return float(value)


def _normalize_dtype(dtype: str) -> str:
    cleaned = str(dtype or "").strip().lower()
    aliases = {
        "bfloat16": "bf16",
        "float16": "fp16",
        "half": "fp16",
        "float32": "fp32",
        "float": "fp32",
        "float64": "fp64",
        "double": "fp64",
        "float8": "fp8",
        "float8_e4m3fn": "fp8",
        "float8_e5m2": "fp8",
        "float4": "fp4",
    }
    normalized = aliases.get(cleaned, cleaned)
    if normalized not in DTYPE_ELEMENT_BYTES:
        raise OpPerfModelError(
            f"unsupported dtype {dtype!r}; supported: {', '.join(sorted(DTYPE_ELEMENT_BYTES))}"
        )
    return normalized


def _dtype_peak_flops(hardware: Mapping[str, Any], dtype: str) -> tuple[float, str]:
    peaks = hardware["peak_throughput"]
    candidates = {
        "bf16": ("tensor_bf16", "bf16"),
        "fp16": ("tensor_fp16", "fp16"),
        "fp32": ("fp32",),
        "tf32": ("tensor_tf32", "fp32"),
        "fp64": ("tensor_fp64", "fp64"),
        "fp8": ("tensor_fp8",),
        "fp4": ("tensor_fp4",),
        "int8": ("tensor_int8",),
        "int4": ("tensor_int4",),
    }.get(dtype, ())
    for key in candidates:
        entry = peaks.get(key)
        if entry is not None and entry["operations_per_second"] > 0:
            return float(entry["operations_per_second"]), key
    raise OpPerfModelError(
        f"profile {hardware['profile_id']!r} has no peak throughput for dtype {dtype!r}"
    )


def _gemm_tile_shape(dtype: str) -> tuple[int, int]:
    if dtype in {"fp32", "fp64"}:
        return (64, 64)
    return (128, 128)


def _validate_optional_microbench(
    microbench: Mapping[str, Any] | None,
    *,
    profile_id: str | None = None,
) -> tuple[dict[str, Any] | None, list[str], bool]:
    if microbench is None:
        return None, [], False
    validated = validate_microbench_profile(microbench)
    warnings: list[str] = []
    profile_mismatch = False
    if profile_id is not None:
        mb_profile = validated["hardware_identity"]["target_profile"]
        if mb_profile != profile_id:
            profile_mismatch = True
            warnings.append(
                f"Microbench profile target_profile ({mb_profile!r}) differs from "
                f"requested profile ({profile_id!r}); treating estimate as extrapolated."
            )
    return validated, warnings, profile_mismatch


def _reliability_for(
    microbench: Mapping[str, Any] | None,
    *,
    extrapolated: bool,
) -> str:
    if microbench is None:
        return "Modeled (analytical)"
    if extrapolated:
        return "Modeled (extrapolated)"
    mode = microbench["provenance"]["calibration_mode"]
    if mode == "measured_cuda":
        return "Calibrated (microbench)"
    return "Modeled (synthetic_profile_baseline)"


def _time_interval(expected_us: float, reliability_label: str) -> dict[str, float]:
    lo_mult, hi_mult = _RELIABILITY_INTERVALS.get(reliability_label, (0.75, 1.45))
    return {
        "lower": round(expected_us * lo_mult, 4),
        "expected": round(expected_us, 4),
        "upper": round(expected_us * hi_mult, 4),
    }


def _launch_overhead_us(
    microbench: Mapping[str, Any] | None,
    *,
    cudagraph: bool = False,
) -> float:
    if microbench is not None:
        key = "cudagraph_median" if cudagraph else "eager_median"
        return float(microbench["kernel_launch_overhead_us"][key])
    return DEFAULT_CUDAGRAPH_LAUNCH_US if cudagraph else DEFAULT_EAGER_LAUNCH_US


def _interpolate_log_1d(
    xs: Sequence[float],
    ys: Sequence[float],
    target_x: float,
) -> tuple[float, bool]:
    """Log-log piecewise linear interpolation with boundary clamping and hull flag."""

    if not xs or len(xs) != len(ys):
        raise OpPerfModelError("interpolation curve must be non-empty")
    pairs = sorted(zip(xs, ys), key=lambda item: item[0])
    min_x, min_y = pairs[0]
    max_x, max_y = pairs[-1]

    if target_x <= min_x:
        return float(min_y), math.isclose(target_x, min_x, rel_tol=1e-9)
    if target_x >= max_x:
        return float(max_y), math.isclose(target_x, max_x, rel_tol=1e-9)

    log_target = math.log(target_x)
    for idx in range(len(pairs) - 1):
        x0, y0 = pairs[idx]
        x1, y1 = pairs[idx + 1]
        if x0 <= target_x <= x1:
            if math.isclose(x0, x1, rel_tol=1e-12):
                return float(y0), True
            t = (log_target - math.log(x0)) / (math.log(x1) - math.log(x0))
            log_y = math.log(y0) * (1.0 - t) + math.log(y1) * t
            return float(math.exp(log_y)), True
    return float(max_y), False


def _effective_hbm_bandwidth_bps(
    hardware: Mapping[str, Any],
    transfer_bytes: int,
    *,
    microbench: Mapping[str, Any] | None,
    analytical_efficiency: float = 0.78,
) -> tuple[float, bool | None, bool, list[str]]:
    peak_bps = float(hardware["profile_memory_bandwidth_bytes_per_second"])
    if microbench is None:
        # Smooth analytical ramp for small transfers below ~4 MiB
        ramp = 1.0 / (1.0 + 0.35 / (1.0 + max(1, transfer_bytes) / 4_194_304.0))
        return peak_bps * analytical_efficiency * ramp, None, False, []

    curve = microbench["hbm_bandwidth_curve"]
    xs = [float(pt["bytes"]) for pt in curve]
    ys = [float(pt["effective_gbps"]) for pt in curve]
    # Microbench sweep measures single buffer size (read+write = 2*bytes),
    # compare transfer_bytes / 2 against curve["bytes"].
    query_bytes = max(1.0, float(transfer_bytes) / 2.0)
    gbps, in_hull = _interpolate_log_1d(xs, ys, query_bytes)
    warnings: list[str] = []
    if not in_hull:
        warnings.append(
            f"HBM transfer footprint ({transfer_bytes} bytes) is outside microbench "
            f"bandwidth curve range [{int(xs[0] * 2)}, {int(xs[-1] * 2)}] bytes."
        )
    return gbps * 1e9, in_hull, not in_hull, warnings


def _interpolate_gemm_grid(
    grid: Sequence[Mapping[str, Any]],
    *,
    m: int,
    n: int,
    k: int,
) -> tuple[float, float | None, bool]:
    """Log-space IDW interpolation over ``(m, n, k)`` returning ``(tflops, exact_time_us, in_hull)``."""

    ms = [int(pt["m"]) for pt in grid]
    ns = [int(pt["n"]) for pt in grid]
    ks = [int(pt["k"]) for pt in grid]
    in_hull = (
        min(ms) <= m <= max(ms)
        and min(ns) <= n <= max(ns)
        and min(ks) <= k <= max(ks)
    )

    lm, ln, lk = math.log(m), math.log(n), math.log(k)
    distances: list[tuple[float, Mapping[str, Any]]] = []
    for pt in grid:
        dm = lm - math.log(int(pt["m"]))
        dn = ln - math.log(int(pt["n"]))
        dk = lk - math.log(int(pt["k"]))
        dist = math.sqrt(dm * dm + dn * dn + dk * dk)
        if dist < 1e-12:
            return float(pt["achieved_tflops"]), float(pt["time_us"]), True
        distances.append((dist, pt))

    distances.sort(key=lambda item: item[0])
    neighbors = distances[: min(8, len(distances))]
    weight_sum = 0.0
    log_tflops_sum = 0.0
    for dist, pt in neighbors:
        weight = 1.0 / (dist * dist)
        weight_sum += weight
        log_tflops_sum += weight * math.log(float(pt["achieved_tflops"]))
    interp_tflops = math.exp(log_tflops_sum / weight_sum)
    return interp_tflops, None, in_hull


def estimate_gemm_op(
    profile_id: str,
    *,
    m: int,
    n: int,
    k: int,
    batch: int = 1,
    dtype: str = "bf16",
    grouped_experts: int = 1,
    microbench: Mapping[str, Any] | None = None,
    cudagraph: bool = False,
) -> dict[str, Any]:
    """Estimate latency for GEMM / BMM / GroupedGEMM."""

    m = _pos_int(m, "m")
    n = _pos_int(n, "n")
    k = _pos_int(k, "k")
    batch = _pos_int(batch, "batch")
    grouped_experts = _pos_int(grouped_experts, "grouped_experts")
    norm_dtype = _normalize_dtype(dtype)

    hardware = profile_roofline(profile_id)
    sm_count = int(hardware["sm_count"])
    if sm_count <= 0:
        raise OpPerfModelError(
            f"profile {profile_id!r} has no verified sm_count for wave quantization"
        )
    peak_flops, precision_key = _dtype_peak_flops(hardware, norm_dtype)
    peak_tflops = peak_flops / 1e12

    mb, warnings, profile_mismatch = _validate_optional_microbench(
        microbench, profile_id=hardware["profile_id"]
    )

    total_groups = batch * grouped_experts
    flops = 2 * total_groups * m * n * k
    elem_bytes = DTYPE_ELEMENT_BYTES[norm_dtype]
    bytes_a = int(math.ceil(total_groups * m * k * elem_bytes))
    bytes_b = int(math.ceil(total_groups * k * n * elem_bytes))
    bytes_c = int(math.ceil(total_groups * m * n * elem_bytes))
    total_bytes = bytes_a + bytes_b + bytes_c
    arithmetic_intensity = flops / total_bytes if total_bytes > 0 else 0.0

    tile_m, tile_n = _gemm_tile_shape(norm_dtype)
    tiles = math.ceil(m / tile_m) * math.ceil(n / tile_n) * total_groups
    waves = math.ceil(tiles / sm_count)
    wave_efficiency = tiles / (waves * sm_count)

    # Analytical compute & memory time
    eta_tc = 0.72 if norm_dtype in {"fp32", "fp64"} else 0.80
    k_factor = min(1.0, (k / 256.0) ** 0.25)
    analytical_compute_us = (
        flops / (peak_flops * eta_tc * wave_efficiency * k_factor)
    ) * 1e6
    hbm_bw_bps, _, _, _ = _effective_hbm_bandwidth_bps(
        hardware, total_bytes, microbench=mb, analytical_efficiency=0.80
    )
    memory_time_us = (total_bytes / hbm_bw_bps) * 1e6
    launch_us = _launch_overhead_us(mb, cudagraph=cudagraph)
    analytical_time_us = launch_us + max(analytical_compute_us, memory_time_us)

    in_hull: bool | None = None
    extrapolated = profile_mismatch
    estimation_mode = "analytical"
    estimated_time_us = analytical_time_us
    compute_time_us = analytical_compute_us

    if mb is not None:
        grid = mb["gemm_efficiency_grid"].get(norm_dtype)
        if grid:
            interp_tflops, exact_time_us, grid_in_hull = _interpolate_gemm_grid(
                grid, m=m, n=n, k=k
            )
            in_hull = grid_in_hull and not profile_mismatch
            if not grid_in_hull:
                extrapolated = True
                ms = [int(pt["m"]) for pt in grid]
                ns = [int(pt["n"]) for pt in grid]
                ks = [int(pt["k"]) for pt in grid]
                warnings.append(
                    f"GEMM shape (m={m}, n={n}, k={k}) for dtype={norm_dtype} is outside "
                    f"microbench grid hull m=[{min(ms)}, {max(ms)}], "
                    f"n=[{min(ns)}, {max(ns)}], k=[{min(ks)}, {max(ks)}]."
                )
            if exact_time_us is not None and total_groups == 1 and not cudagraph:
                estimated_time_us = exact_time_us
                compute_time_us = max(0.0, exact_time_us - launch_us)
            else:
                if not grid_in_hull:
                    # Blend interpolated TFLOPS with analytical wave/memory scaling
                    # when extrapolating outside measured hull.
                    analytical_tflops = flops / (analytical_time_us * 1e6)
                    blended_tflops = math.sqrt(max(1e-6, interp_tflops * analytical_tflops))
                    clamped_tflops = max(0.01 * peak_tflops, min(0.98 * peak_tflops, blended_tflops))
                    kernel_us = (flops / (clamped_tflops * 1e12)) * 1e6
                else:
                    clamped_tflops = max(0.01 * peak_tflops, min(0.98 * peak_tflops, interp_tflops))
                    kernel_us = (flops / (clamped_tflops * 1e12)) * 1e6
                if cudagraph:
                    # Subtract eager-vs-cudagraph launch savings when replaying under graph
                    eager_us = _launch_overhead_us(mb, cudagraph=False)
                    kernel_us = max(launch_us, kernel_us - max(0.0, eager_us - launch_us))
                estimated_time_us = max(launch_us, kernel_us)
                compute_time_us = max(0.0, estimated_time_us - launch_us)
            estimation_mode = "microbench_grid_interpolation"
        else:
            in_hull = False
            extrapolated = True
            warnings.append(
                f"Microbench profile has no GEMM grid for dtype={norm_dtype!r}; "
                "falling back to analytical GEMM model."
            )
            estimation_mode = "analytical_fallback"

    achieved_tflops = (flops / (estimated_time_us * 1e6)) if estimated_time_us > 0 else 0.0
    if launch_us > max(compute_time_us, memory_time_us):
        bottleneck = "launch"
    elif compute_time_us > memory_time_us * 1.05:
        bottleneck = "compute"
    elif memory_time_us > compute_time_us * 1.05:
        bottleneck = "memory"
    else:
        bottleneck = "balanced"

    reliability_label = _reliability_for(mb, extrapolated=extrapolated)

    return {
        "schema_version": SCHEMA_VERSION,
        "op_type": "gemm",
        "profile_id": hardware["profile_id"],
        "architecture": hardware["architecture"].title(),
        "estimation_mode": estimation_mode,
        "estimated_time_us": round(estimated_time_us, 4),
        "time_interval_us": _time_interval(estimated_time_us, reliability_label),
        "breakdown_us": {
            "compute_us": round(compute_time_us, 4),
            "memory_us": round(memory_time_us, 4),
            "communication_us": 0.0,
            "launch_us": round(launch_us, 4),
        },
        "bottleneck": bottleneck,
        "reliability_label": reliability_label,
        "in_hull": in_hull,
        "extrapolated": extrapolated,
        "warnings": warnings,
        "metrics": {
            "m": m,
            "n": n,
            "k": k,
            "batch": batch,
            "grouped_experts": grouped_experts,
            "dtype": norm_dtype,
            "precision_key": precision_key,
            "flops": flops,
            "bytes_a": bytes_a,
            "bytes_b": bytes_b,
            "bytes_c": bytes_c,
            "total_bytes": total_bytes,
            "arithmetic_intensity_flops_per_byte": round(arithmetic_intensity, 4),
            "peak_tflops": round(peak_tflops, 4),
            "achieved_tflops": round(achieved_tflops, 4),
            "tile_shape": [tile_m, tile_n],
            "tiles": tiles,
            "waves": waves,
            "sm_count": sm_count,
            "wave_efficiency": round(wave_efficiency, 6),
        },
    }


def estimate_attention_op(
    profile_id: str,
    *,
    phase: str,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: str = "bf16",
    layout: str = "gqa",
    mla_latent_dim: int | None = None,
    mla_rope_dim: int | None = None,
    mla_mode: str = "latent",
    causal: bool = True,
    sliding_window: int | None = None,
    backend: str = "sdpa",
    microbench: Mapping[str, Any] | None = None,
    cudagraph: bool = False,
) -> dict[str, Any]:
    """Estimate latency for Attention (Prefill/Decode; MHA/GQA/MQA/MLA)."""

    norm_phase = str(phase or "").strip().lower()
    if norm_phase not in {"prefill", "decode"}:
        raise OpPerfModelError("phase must be 'prefill' or 'decode'")
    batch = _pos_int(batch, "batch")
    seq_q = _pos_int(seq_q, "seq_q")
    seq_kv = _pos_int(seq_kv, "seq_kv")
    num_heads = _pos_int(num_heads, "num_heads")
    num_kv_heads = _pos_int(num_kv_heads, "num_kv_heads")
    head_dim = _pos_int(head_dim, "head_dim")
    if num_kv_heads > num_heads:
        raise OpPerfModelError("num_kv_heads cannot exceed num_heads")

    norm_dtype = _normalize_dtype(dtype)
    norm_layout = str(layout or "").strip().lower()
    if norm_layout not in _ATTENTION_LAYOUTS:
        raise OpPerfModelError(
            f"layout must be one of {', '.join(_ATTENTION_LAYOUTS)}"
        )
    norm_backend = str(backend or "sdpa").strip().lower()
    if norm_backend not in _ATTENTION_BACKENDS:
        raise OpPerfModelError(
            f"backend must be one of {', '.join(_ATTENTION_BACKENDS)}"
        )

    effective_mla_mode: str | None = None
    if norm_layout in {"mla", "mla_latent", "mla_decompressed"}:
        if mla_latent_dim is None:
            raise OpPerfModelError(
                "mla_latent_dim is required when layout is MLA"
            )
        d_c = _pos_int(mla_latent_dim, "mla_latent_dim")
        d_rope = _nonneg_int(mla_rope_dim if mla_rope_dim is not None else 0, "mla_rope_dim")
        if norm_layout == "mla_latent":
            effective_mla_mode = "latent"
        elif norm_layout == "mla_decompressed":
            effective_mla_mode = "decompressed"
        else:
            effective_mla_mode = str(mla_mode or "latent").strip().lower()
            if effective_mla_mode not in {"latent", "decompressed"}:
                raise OpPerfModelError("mla_mode must be 'latent' or 'decompressed'")
    else:
        d_c = 0
        d_rope = 0

    eff_seq_kv = seq_kv
    if sliding_window is not None:
        window = _pos_int(sliding_window, "sliding_window")
        eff_seq_kv = min(seq_kv, window)

    hardware = profile_roofline(profile_id)
    sm_count = max(1, int(hardware["sm_count"]))
    peak_flops, precision_key = _dtype_peak_flops(hardware, norm_dtype)
    elem_bytes = DTYPE_ELEMENT_BYTES[norm_dtype]

    mb, warnings, profile_mismatch = _validate_optional_microbench(
        microbench, profile_id=hardware["profile_id"]
    )

    # Causal factor: 0.5 for causal prefill when window covers full sequence
    causal_factor = 0.5 if (norm_phase == "prefill" and causal and eff_seq_kv >= seq_q) else 1.0

    # FLOPs and HBM bytes
    if effective_mla_mode == "latent":
        # Matrix-absorbed MLA: QK^T over (d_c + d_rope), PV over d_c;
        # KV cache reads compressed latent vector once per token across all heads.
        flops = int(
            round(
                2 * batch * num_heads * seq_q * eff_seq_kv * (2 * d_c + d_rope) * causal_factor
            )
        )
        q_bytes = int(math.ceil(batch * num_heads * seq_q * (d_c + d_rope) * elem_bytes))
        o_bytes = int(math.ceil(batch * num_heads * seq_q * d_c * elem_bytes))
        kv_bytes_per_token = int(math.ceil((d_c + d_rope) * elem_bytes))
        kv_bytes = batch * eff_seq_kv * kv_bytes_per_token
    elif effective_mla_mode == "decompressed":
        # Decompressed MLA materializes full K and V across all num_heads.
        flops = int(
            round(4 * batch * num_heads * seq_q * eff_seq_kv * head_dim * causal_factor)
        )
        q_bytes = int(math.ceil(batch * num_heads * seq_q * head_dim * elem_bytes))
        o_bytes = q_bytes
        kv_bytes_per_token = int(math.ceil(2 * num_heads * head_dim * elem_bytes))
        kv_bytes = batch * eff_seq_kv * kv_bytes_per_token
    else:
        effective_kv_heads = (
            1
            if norm_layout == "mqa"
            else (num_heads if norm_layout == "mha" else num_kv_heads)
        )
        flops = int(
            round(4 * batch * num_heads * seq_q * eff_seq_kv * head_dim * causal_factor)
        )
        q_bytes = int(math.ceil(batch * num_heads * seq_q * head_dim * elem_bytes))
        o_bytes = q_bytes
        kv_bytes_per_token = int(math.ceil(2 * effective_kv_heads * head_dim * elem_bytes))
        kv_bytes = batch * eff_seq_kv * kv_bytes_per_token

    hbm_bytes = q_bytes + o_bytes + kv_bytes
    # Informational SRAM/FlashAttention tile traffic estimate (Q/K/V tiled in SRAM)
    tile_br = min(128, seq_q)
    tile_bc = min(128, eff_seq_kv)
    num_q_tiles = math.ceil(seq_q / tile_br)
    num_kv_tiles = math.ceil(eff_seq_kv / tile_bc)
    sram_tile_bytes = int(
        math.ceil(
            batch
            * num_heads
            * num_q_tiles
            * num_kv_tiles
            * (tile_br * tile_bc * 2.0)
            * elem_bytes
            * causal_factor
        )
    )

    hbm_bw_bps, hbm_in_hull, hbm_extrap, hbm_warnings = _effective_hbm_bandwidth_bps(
        hardware, hbm_bytes, microbench=mb, analytical_efficiency=0.76
    )
    warnings.extend(hbm_warnings)

    in_hull: bool | None = None
    extrapolated = profile_mismatch or hbm_extrap
    estimation_mode = "analytical"

    # Analytical baseline efficiencies
    backend_compute_eff = {
        "flash_attn_3": 0.72,
        "flash_attn_2": 0.65,
        "flash_attn": 0.65,
        "sdpa": 0.60,
        "triton": 0.52,
        "math": 0.35,
    }[norm_backend]
    compute_eff = backend_compute_eff if norm_phase == "prefill" else 0.38
    bw_eff = 0.74 if norm_phase == "decode" else 0.72
    overhead_us = _launch_overhead_us(mb, cudagraph=cudagraph) + (4.0 if norm_phase == "prefill" else 3.0)

    if mb is not None:
        attn_table = mb["attention_efficiency"]
        exact_key = f"{norm_backend}_{norm_phase}_{norm_dtype}"
        fallback_key = f"sdpa_{norm_phase}_{norm_dtype}"
        entry = attn_table.get(exact_key)
        matched_key = exact_key if entry is not None else None
        if entry is None:
            entry = attn_table.get(fallback_key)
            if entry is not None:
                matched_key = fallback_key
                if norm_backend != "sdpa":
                    warnings.append(
                        f"Microbench attention_efficiency lacks {exact_key!r}; "
                        f"using {fallback_key!r} as baseline."
                    )
                    extrapolated = True

        if entry is not None:
            if "compute_efficiency" in entry:
                compute_eff = float(entry["compute_efficiency"])
            if "bandwidth_efficiency" in entry:
                bw_eff = float(entry["bandwidth_efficiency"])
            overhead_us = float(entry["overhead_us"])
            if cudagraph:
                eager_us = _launch_overhead_us(mb, cudagraph=False)
                cg_us = _launch_overhead_us(mb, cudagraph=True)
                overhead_us = max(cg_us, overhead_us - max(0.0, eager_us - cg_us))
            estimation_mode = f"microbench_attention:{matched_key}"
            in_hull = (hbm_in_hull is not False) and not extrapolated
        else:
            in_hull = False
            extrapolated = True
            warnings.append(
                f"Microbench attention_efficiency has no entry for phase={norm_phase!r}, "
                f"dtype={norm_dtype!r}; falling back to analytical attention model."
            )
            estimation_mode = "analytical_fallback"

    # Mild SM occupancy scaling for very small decode batches
    if norm_phase == "decode":
        kv_splits = max(1, math.ceil(eff_seq_kv / 512))
        work_blocks = batch * num_kv_heads * kv_splits
        sm_util = max(0.20, min(1.0, work_blocks / sm_count))
        effective_bw_bps = (
            (float(hardware["profile_memory_bandwidth_bytes_per_second"]) * bw_eff * sm_util)
            if mb is None
            else min(hbm_bw_bps, float(hardware["profile_memory_bandwidth_bytes_per_second"]) * bw_eff) * (0.5 + 0.5 * sm_util)
        )
    else:
        effective_bw_bps = hbm_bw_bps if mb is not None else (
            float(hardware["profile_memory_bandwidth_bytes_per_second"]) * bw_eff
        )

    compute_time_us = (flops / (peak_flops * compute_eff)) * 1e6
    memory_time_us = (hbm_bytes / effective_bw_bps) * 1e6
    estimated_time_us = overhead_us + max(compute_time_us, memory_time_us)

    if overhead_us > max(compute_time_us, memory_time_us):
        bottleneck = "launch"
    elif compute_time_us > memory_time_us * 1.05:
        bottleneck = "compute"
    elif memory_time_us > compute_time_us * 1.05:
        bottleneck = "memory"
    else:
        bottleneck = "balanced"

    reliability_label = _reliability_for(mb, extrapolated=extrapolated)

    return {
        "schema_version": SCHEMA_VERSION,
        "op_type": "attention",
        "profile_id": hardware["profile_id"],
        "architecture": hardware["architecture"].title(),
        "estimation_mode": estimation_mode,
        "estimated_time_us": round(estimated_time_us, 4),
        "time_interval_us": _time_interval(estimated_time_us, reliability_label),
        "breakdown_us": {
            "compute_us": round(compute_time_us, 4),
            "memory_us": round(memory_time_us, 4),
            "communication_us": 0.0,
            "launch_us": round(overhead_us, 4),
        },
        "bottleneck": bottleneck,
        "reliability_label": reliability_label,
        "in_hull": in_hull,
        "extrapolated": extrapolated,
        "warnings": warnings,
        "metrics": {
            "phase": norm_phase,
            "layout": norm_layout,
            "mla_mode": effective_mla_mode,
            "backend": norm_backend,
            "causal": bool(causal),
            "causal_factor": causal_factor,
            "sliding_window": sliding_window,
            "batch": batch,
            "seq_q": seq_q,
            "seq_kv": seq_kv,
            "effective_seq_kv": eff_seq_kv,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "mla_latent_dim": mla_latent_dim,
            "mla_rope_dim": mla_rope_dim,
            "dtype": norm_dtype,
            "precision_key": precision_key,
            "flops": flops,
            "q_bytes": q_bytes,
            "o_bytes": o_bytes,
            "kv_bytes": kv_bytes,
            "kv_bytes_per_token": kv_bytes_per_token,
            "hbm_bytes": hbm_bytes,
            "sram_tile_bytes": sram_tile_bytes,
            "arithmetic_intensity_flops_per_byte": round(
                flops / hbm_bytes if hbm_bytes > 0 else 0.0, 4
            ),
            "compute_efficiency": round(compute_eff, 4),
            "bandwidth_efficiency": round(bw_eff, 4),
        },
    }


def estimate_memory_op(
    profile_id: str,
    *,
    ops: Sequence[str],
    total_input_bytes: int,
    total_output_bytes: int,
    intermediate_bytes: int = 0,
    fusion_mode: str = "eager",
    flops: int = 0,
    dtype: str = "bf16",
    microbench: Mapping[str, Any] | None = None,
    cudagraph: bool = False,
) -> dict[str, Any]:
    """Estimate latency for memory-bound elementwise/norm/activation op groups."""

    if isinstance(ops, (str, bytes)) or not isinstance(ops, Sequence) or not ops:
        raise OpPerfModelError("ops must be a non-empty sequence of operator names")
    normalized_ops = [str(op).strip() for op in ops if str(op).strip()]
    if not normalized_ops:
        raise OpPerfModelError("ops must contain at least one non-empty operator name")

    total_input_bytes = _nonneg_int(total_input_bytes, "total_input_bytes")
    total_output_bytes = _nonneg_int(total_output_bytes, "total_output_bytes")
    intermediate_bytes = _nonneg_int(intermediate_bytes, "intermediate_bytes")
    flops = _nonneg_int(flops, "flops")
    if total_input_bytes + total_output_bytes <= 0:
        raise OpPerfModelError("total_input_bytes + total_output_bytes must be positive")

    norm_fusion = str(fusion_mode or "eager").strip().lower()
    if norm_fusion not in _FUSION_MODES:
        raise OpPerfModelError(
            f"fusion_mode must be one of {', '.join(_FUSION_MODES)}"
        )
    norm_dtype = _normalize_dtype(dtype)

    hardware = profile_roofline(profile_id)
    mb, warnings, profile_mismatch = _validate_optional_microbench(
        microbench, profile_id=hardware["profile_id"]
    )

    if norm_fusion == "eager":
        # Each intermediate tensor is written by producer and read back by consumer
        effective_hbm_bytes = total_input_bytes + total_output_bytes + 2 * intermediate_bytes
        eliminated_bytes = 0
        launch_count = len(normalized_ops)
        analytical_bw_eff = 0.72
    elif norm_fusion == "torch_compile":
        effective_hbm_bytes = total_input_bytes + total_output_bytes
        eliminated_bytes = 2 * intermediate_bytes
        launch_count = 1
        analytical_bw_eff = 0.78
    else:  # vllm_fused
        effective_hbm_bytes = total_input_bytes + total_output_bytes
        eliminated_bytes = 2 * intermediate_bytes
        launch_count = 1
        analytical_bw_eff = 0.84

    per_kernel_bytes = max(1, effective_hbm_bytes // max(1, launch_count))
    hbm_bw_bps, hbm_in_hull, hbm_extrap, hbm_warnings = _effective_hbm_bandwidth_bps(
        hardware,
        per_kernel_bytes,
        microbench=mb,
        analytical_efficiency=analytical_bw_eff,
    )
    if mb is not None and norm_fusion == "vllm_fused":
        # Hand-tuned fused CUDA kernels slightly outperform generic copy baseline up to HBM peak
        peak_bps = float(hardware["profile_memory_bandwidth_bytes_per_second"])
        hbm_bw_bps = min(peak_bps * 0.90, hbm_bw_bps * 1.05)

    warnings.extend(hbm_warnings)
    extrapolated = profile_mismatch or hbm_extrap
    in_hull = None if mb is None else (bool(hbm_in_hull) and not profile_mismatch)

    per_launch_us = _launch_overhead_us(mb, cudagraph=cudagraph)
    launch_time_us = launch_count * per_launch_us
    memory_time_us = (effective_hbm_bytes / hbm_bw_bps) * 1e6

    compute_time_us = 0.0
    if flops > 0:
        peak_flops = float(hardware["scalar_fp32_peak_flops_per_second"])
        compute_time_us = (flops / (peak_flops * 0.50)) * 1e6

    estimated_time_us = launch_time_us + max(memory_time_us, compute_time_us)

    if launch_time_us > max(memory_time_us, compute_time_us):
        bottleneck = "launch"
    elif compute_time_us > memory_time_us * 1.05:
        bottleneck = "compute"
    else:
        bottleneck = "memory"

    reliability_label = _reliability_for(mb, extrapolated=extrapolated)

    return {
        "schema_version": SCHEMA_VERSION,
        "op_type": "memory",
        "profile_id": hardware["profile_id"],
        "architecture": hardware["architecture"].title(),
        "estimation_mode": "microbench_hbm_curve" if mb is not None else "analytical",
        "estimated_time_us": round(estimated_time_us, 4),
        "time_interval_us": _time_interval(estimated_time_us, reliability_label),
        "breakdown_us": {
            "compute_us": round(compute_time_us, 4),
            "memory_us": round(memory_time_us, 4),
            "communication_us": 0.0,
            "launch_us": round(launch_time_us, 4),
        },
        "bottleneck": bottleneck,
        "reliability_label": reliability_label,
        "in_hull": in_hull,
        "extrapolated": extrapolated,
        "warnings": warnings,
        "metrics": {
            "ops": normalized_ops,
            "op_count": len(normalized_ops),
            "fusion_mode": norm_fusion,
            "dtype": norm_dtype,
            "total_input_bytes": total_input_bytes,
            "total_output_bytes": total_output_bytes,
            "intermediate_bytes": intermediate_bytes,
            "effective_hbm_bytes": effective_hbm_bytes,
            "eliminated_intermediate_bytes": eliminated_bytes,
            "launch_count": launch_count,
            "eliminated_launches": len(normalized_ops) - launch_count,
            "effective_bandwidth_gbps": round(hbm_bw_bps / 1e9, 4),
        },
    }


def _topology_effective_link_params(
    topology: Topology,
) -> tuple[float, float, bool]:
    """Return ``(bandwidth_GBps, latency_us, has_nvlink)`` derived from a ``Topology``."""

    nvlink_links = [link for link in topology.links if link.scope == "nvlink_domain"]
    node_count = len(set(topology.rank_nodes.values()))
    if node_count <= 1 and nvlink_links:
        # Topology Link.bandwidth_gbps is Gbit/s per direction -> divide by 8 for GB/s.
        bw_gbps = min(link.bandwidth_gbps for link in nvlink_links) / 8.0
        lat_us = max(link.latency_us for link in nvlink_links)
        return bw_gbps, lat_us, True

    # Multi-node or PCIe-only topology: bottleneck is host_to_leaf / fabric NIC links
    fabric_links = [
        link
        for link in topology.links
        if link.scope not in {"nvlink_domain", "gpu_to_nic"}
    ]
    selected = fabric_links or list(topology.links)
    bw_gbps = min(link.bandwidth_gbps for link in selected) / 8.0
    lat_us = sum(
        sorted(link.latency_us for link in selected)[: min(2, len(selected))]
    )
    return bw_gbps, lat_us, bool(nvlink_links)


def _simulate_topology_all_to_all(
    topology: Topology,
    *,
    payload_bytes: int,
    moe_imbalance_factor: float,
) -> tuple[float, list[dict[str, Any]]]:
    """Route AllToAll shift rounds across ``topology`` with link contention."""

    ranks = sorted(topology.ranks)
    n = len(ranks)
    chunk_bytes = math.ceil(payload_bytes / n)
    total_us = 0.0
    link_service: dict[str, float] = defaultdict(float)

    for step in range(1, n):
        round_link_bytes: dict[str, int] = defaultdict(int)
        link_objs: dict[str, Any] = {}
        max_ideal = 0.0
        for idx, src in enumerate(ranks):
            dst = ranks[(idx + step) % n]
            path = topology.route(
                src,
                dst,
                chunk_bytes,
                flow_id=f"all_to_all:{step}:{src}->{dst}",
            )
            ideal = sum(link.transfer_time_us(chunk_bytes) for link in path)
            max_ideal = max(max_ideal, ideal)
            for link in path:
                round_link_bytes[link.id] += chunk_bytes
                link_objs[link.id] = link

        round_dur = max_ideal
        for link_id, total_link_bytes in round_link_bytes.items():
            svc = link_objs[link_id].transfer_time_us(total_link_bytes)
            link_service[link_id] += svc
            round_dur = max(round_dur, svc)
        total_us += round_dur

    total_us *= moe_imbalance_factor
    critical = [
        {"id": lid, "service_time_us": round(svc * moe_imbalance_factor, 4)}
        for lid, svc in sorted(link_service.items(), key=lambda item: (-item[1], item[0]))[:5]
    ]
    return total_us, critical


def _collective_busbw_factor(op: str, world_size: int) -> float:
    if op == "all_reduce":
        return 2.0 * (world_size - 1) / world_size
    if op in {"all_gather", "reduce_scatter", "all_to_all"}:
        return (world_size - 1) / world_size
    return 1.0


def _alpha_beta_collective_us(
    *,
    op: str,
    payload_bytes: int,
    world_size: int,
    bandwidth_gbps: float,
    latency_us: float,
    algorithm: str,
    moe_imbalance_factor: float,
) -> tuple[float, float, float]:
    """Return ``(total_us, bandwidth_term_us, latency_term_us)``."""

    bw_bps = bandwidth_gbps * 1e9
    n = world_size
    s = float(payload_bytes)

    if op == "all_reduce":
        if algorithm == "tree":
            # Tree has O(log N) latency and slightly lower sustained pipelined BW than ring
            bw_us = (2.0 * s / (bw_bps * 0.90)) * 1e6
            lat_us = 2.0 * math.ceil(math.log2(n)) * latency_us
        elif algorithm == "nvls":
            # NVSwitch multicast + in-switch reduction accelerates effective bandwidth & hops
            nvls_multicast_gain = 1.60
            bw_us = (2.0 * s / (bw_bps * nvls_multicast_gain)) * 1e6
            lat_us = 2.0 * latency_us
        else:  # ring / hierarchical
            bw_us = (2.0 * ((n - 1) / n) * s / bw_bps) * 1e6
            lat_us = 2.0 * (n - 1) * latency_us
    elif op in {"all_gather", "reduce_scatter"}:
        if algorithm == "tree":
            bw_us = (s / (bw_bps * 0.90)) * 1e6
            lat_us = math.ceil(math.log2(n)) * latency_us
        elif algorithm == "nvls":
            bw_us = (((n - 1) / n) * s / (bw_bps * 1.50)) * 1e6
            lat_us = 2.0 * latency_us
        else:
            bw_us = (((n - 1) / n) * s / bw_bps) * 1e6
            lat_us = (n - 1) * latency_us
    elif op == "all_to_all":
        bw_us = moe_imbalance_factor * (((n - 1) / n) * s / bw_bps) * 1e6
        lat_us = (n - 1) * latency_us
    else:  # broadcast
        bw_us = (s / bw_bps) * 1e6
        lat_us = math.ceil(math.log2(n)) * latency_us

    return bw_us + lat_us, bw_us, lat_us


def estimate_collective_op(
    *,
    op: str,
    payload_bytes: int,
    world_size: int,
    topology: Topology | None = None,
    bandwidth_gbps: float | None = None,
    latency_us: float | None = None,
    algorithm: str = "auto",
    moe_imbalance_factor: float = 1.0,
    microbench: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate collective communication latency (Ring/Tree/NVLS/AllToAll + Topology)."""

    norm_op = str(op or "").strip().lower().replace("-", "_")
    if norm_op not in _COLLECTIVE_OPS:
        raise OpPerfModelError(
            f"unsupported collective op {op!r}; expected one of {', '.join(_COLLECTIVE_OPS)}"
        )
    payload_bytes = _nonneg_int(payload_bytes, "payload_bytes")
    world_size = _pos_int(world_size, "world_size")
    norm_alg = str(algorithm or "auto").strip().lower().replace("-", "_")
    if norm_alg not in _COLLECTIVE_ALGORITHMS:
        raise OpPerfModelError(
            f"unsupported algorithm {algorithm!r}; expected one of {', '.join(_COLLECTIVE_ALGORITHMS)}"
        )
    moe_imbalance_factor = _pos_float(moe_imbalance_factor, "moe_imbalance_factor")
    if moe_imbalance_factor < 1.0:
        raise OpPerfModelError("moe_imbalance_factor must be >= 1.0")
    if bandwidth_gbps is not None:
        bandwidth_gbps = _pos_float(bandwidth_gbps, "bandwidth_gbps")
    if latency_us is not None:
        latency_us = _nonneg_float(latency_us, "latency_us")

    mb, warnings, _ = _validate_optional_microbench(microbench, profile_id=None)

    if world_size == 1 or payload_bytes == 0:
        reliability = _reliability_for(mb, extrapolated=False)
        return {
            "schema_version": SCHEMA_VERSION,
            "op_type": "collective",
            "profile_id": (
                mb["hardware_identity"]["target_profile"] if mb is not None else None
            ),
            "architecture": (
                mb["hardware_identity"]["architecture"] if mb is not None else None
            ),
            "estimation_mode": "trivial_zero",
            "estimated_time_us": 0.0,
            "time_interval_us": {"lower": 0.0, "expected": 0.0, "upper": 0.0},
            "breakdown_us": {
                "compute_us": 0.0,
                "memory_us": 0.0,
                "communication_us": 0.0,
                "launch_us": 0.0,
            },
            "bottleneck": "balanced",
            "reliability_label": reliability,
            "in_hull": True if mb is not None else None,
            "extrapolated": False,
            "warnings": warnings,
            "metrics": {
                "op": norm_op,
                "algorithm": norm_alg,
                "world_size": world_size,
                "payload_bytes": payload_bytes,
                "moe_imbalance_factor": moe_imbalance_factor,
                "effective_busbw_gbps": 0.0,
                "topology_simulated": False,
            },
        }

    # Resolve algorithm for "auto"
    multi_node_topo = (
        topology is not None and len(set(topology.rank_nodes.values())) > 1
    )
    if norm_alg == "auto":
        if norm_op == "all_to_all":
            resolved_alg = "ring"
        elif norm_op == "broadcast":
            resolved_alg = "tree"
        elif multi_node_topo:
            resolved_alg = "hierarchical"
        elif norm_op == "all_reduce" and payload_bytes < 512 * 1024:
            resolved_alg = "tree"
        else:
            resolved_alg = "ring"
    else:
        resolved_alg = norm_alg

    in_hull: bool | None = None
    extrapolated = False
    topology_simulated = False
    critical_links: list[dict[str, Any]] = []
    estimation_mode = "analytical_alpha_beta"

    # 1. Try microbench collective busbw curve if present
    used_microbench_curve = False
    if mb is not None:
        curves = mb["collective_busbw_curves"].get(norm_op)
        if curves:
            ws_matches = [pt for pt in curves if int(pt["world_size"]) == world_size]
            if ws_matches:
                selected_curve = ws_matches
            else:
                # Nearest world_size in curve -> extrapolate with warning
                available_ws = sorted({int(pt["world_size"]) for pt in curves})
                nearest_ws = min(available_ws, key=lambda w: abs(w - world_size))
                selected_curve = [
                    pt for pt in curves if int(pt["world_size"]) == nearest_ws
                ]
                extrapolated = True
                warnings.append(
                    f"Microbench collective curve for {norm_op!r} has world_size "
                    f"{available_ws}; extrapolating from world_size={nearest_ws} "
                    f"to world_size={world_size}."
                )

            xs = [float(pt["bytes"]) for pt in selected_curve]
            ys_busbw = [float(pt["busbw_gbps"]) for pt in selected_curve]
            interp_busbw_gbps, bytes_in_hull = _interpolate_log_1d(
                xs, ys_busbw, float(payload_bytes)
            )
            if not bytes_in_hull:
                extrapolated = True
                warnings.append(
                    f"Collective payload ({payload_bytes} bytes) is outside microbench "
                    f"{norm_op!r} curve range [{int(xs[0])}, {int(xs[-1])}] bytes."
                )
            in_hull = bytes_in_hull and bool(ws_matches)
            factor = _collective_busbw_factor(norm_op, world_size)
            estimated_time_us = (payload_bytes * factor) / (interp_busbw_gbps * 1e3)
            if norm_op == "all_to_all":
                estimated_time_us *= moe_imbalance_factor
            bw_term_us = estimated_time_us
            lat_term_us = 0.0
            eff_bw_gbps = interp_busbw_gbps
            estimation_mode = "microbench_collective_curve"
            used_microbench_curve = True
        else:
            in_hull = False
            extrapolated = True
            warnings.append(
                f"Microbench profile has no collective_busbw_curves entry for {norm_op!r}; "
                "falling back to analytical/topology collective model."
            )

    # 2. Topology-routed or alpha-beta analytical model
    if not used_microbench_curve:
        if topology is not None:
            topo_bw_gbps, topo_lat_us, _has_nvlink = _topology_effective_link_params(topology)
            eff_input_bw = bandwidth_gbps if bandwidth_gbps is not None else topo_bw_gbps
            eff_input_lat = latency_us if latency_us is not None else topo_lat_us
            if (
                len(topology.ranks) == world_size
                and bandwidth_gbps is None
                and latency_us is None
            ):
                if norm_op == "all_to_all":
                    estimated_time_us, critical_links = _simulate_topology_all_to_all(
                        topology,
                        payload_bytes=payload_bytes,
                        moe_imbalance_factor=moe_imbalance_factor,
                    )
                    bw_term_us = estimated_time_us
                    lat_term_us = 0.0
                    topology_simulated = True
                    estimation_mode = "topology_routed_simulation"
                elif resolved_alg in {"ring", "tree", "hierarchical"}:
                    sim = simulate_collective(
                        topology,
                        collective=norm_op,
                        payload_bytes_per_rank=payload_bytes,
                        algorithm=resolved_alg,
                    )
                    estimated_time_us = float(sim["summary"]["estimated_time_us"])
                    critical_links = list(sim["summary"]["critical_links"])
                    bw_term_us = estimated_time_us
                    lat_term_us = 0.0
                    topology_simulated = True
                    estimation_mode = "topology_routed_simulation"
                else:
                    estimated_time_us, bw_term_us, lat_term_us = _alpha_beta_collective_us(
                        op=norm_op,
                        payload_bytes=payload_bytes,
                        world_size=world_size,
                        bandwidth_gbps=eff_input_bw,
                        latency_us=eff_input_lat,
                        algorithm=resolved_alg,
                        moe_imbalance_factor=moe_imbalance_factor,
                    )
                    estimation_mode = "topology_alpha_beta"
            else:
                estimated_time_us, bw_term_us, lat_term_us = _alpha_beta_collective_us(
                    op=norm_op,
                    payload_bytes=payload_bytes,
                    world_size=world_size,
                    bandwidth_gbps=eff_input_bw,
                    latency_us=eff_input_lat,
                    algorithm=resolved_alg,
                    moe_imbalance_factor=moe_imbalance_factor,
                )
                estimation_mode = "topology_alpha_beta"
        else:
            eff_input_bw = (
                bandwidth_gbps
                if bandwidth_gbps is not None
                else DEFAULT_COLLECTIVE_BANDWIDTH_GBPS
            )
            eff_input_lat = (
                latency_us if latency_us is not None else DEFAULT_COLLECTIVE_LATENCY_US
            )
            estimated_time_us, bw_term_us, lat_term_us = _alpha_beta_collective_us(
                op=norm_op,
                payload_bytes=payload_bytes,
                world_size=world_size,
                bandwidth_gbps=eff_input_bw,
                latency_us=eff_input_lat,
                algorithm=resolved_alg,
                moe_imbalance_factor=moe_imbalance_factor,
            )

        factor = _collective_busbw_factor(norm_op, world_size)
        eff_bw_gbps = (
            (payload_bytes * factor) / (estimated_time_us * 1e3)
            if estimated_time_us > 0
            else 0.0
        )

    reliability_label = _reliability_for(mb, extrapolated=extrapolated)

    return {
        "schema_version": SCHEMA_VERSION,
        "op_type": "collective",
        "profile_id": (
            mb["hardware_identity"]["target_profile"] if mb is not None else None
        ),
        "architecture": (
            mb["hardware_identity"]["architecture"] if mb is not None else None
        ),
        "estimation_mode": estimation_mode,
        "estimated_time_us": round(estimated_time_us, 4),
        "time_interval_us": _time_interval(estimated_time_us, reliability_label),
        "breakdown_us": {
            "compute_us": 0.0,
            "memory_us": 0.0,
            "communication_us": round(estimated_time_us, 4),
            "launch_us": round(lat_term_us, 4),
        },
        "bottleneck": "communication",
        "reliability_label": reliability_label,
        "in_hull": in_hull,
        "extrapolated": extrapolated,
        "warnings": warnings,
        "metrics": {
            "op": norm_op,
            "algorithm": resolved_alg,
            "requested_algorithm": norm_alg,
            "world_size": world_size,
            "payload_bytes": payload_bytes,
            "moe_imbalance_factor": moe_imbalance_factor,
            "bandwidth_term_us": round(bw_term_us, 4),
            "latency_term_us": round(lat_term_us, 4),
            "effective_busbw_gbps": round(eff_bw_gbps, 4),
            "topology_simulated": topology_simulated,
            "critical_links": critical_links,
        },
    }


def _dispatch_single_op_spec(
    profile_id: str,
    spec: Mapping[str, Any],
    *,
    index: int,
    topology: Topology | None,
    microbench: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(spec, Mapping):
        raise OpPerfModelError(f"op_specs[{index}] must be a mapping")
    raw_type = str(
        spec.get("op_type") or spec.get("type") or spec.get("kind") or ""
    ).strip().lower()
    if not raw_type:
        raise OpPerfModelError(f"op_specs[{index}] requires 'op_type'")

    if raw_type in {"gemm", "bmm", "grouped_gemm", "matmul"}:
        return estimate_gemm_op(
            profile_id,
            m=spec.get("m"),
            n=spec.get("n"),
            k=spec.get("k"),
            batch=spec.get("batch", 1),
            dtype=spec.get("dtype", "bf16"),
            grouped_experts=spec.get("grouped_experts", 1),
            microbench=microbench,
            cudagraph=bool(spec.get("cudagraph", False)),
        )
    if raw_type in {"attention", "sdpa", "flash_attn"}:
        return estimate_attention_op(
            profile_id,
            phase=spec.get("phase"),
            batch=spec.get("batch"),
            seq_q=spec.get("seq_q"),
            seq_kv=spec.get("seq_kv"),
            num_heads=spec.get("num_heads"),
            num_kv_heads=spec.get("num_kv_heads"),
            head_dim=spec.get("head_dim"),
            dtype=spec.get("dtype", "bf16"),
            layout=spec.get("layout", "gqa"),
            mla_latent_dim=spec.get("mla_latent_dim"),
            mla_rope_dim=spec.get("mla_rope_dim"),
            mla_mode=spec.get("mla_mode", "latent"),
            causal=bool(spec.get("causal", True)),
            sliding_window=spec.get("sliding_window"),
            backend=spec.get("backend", "sdpa"),
            microbench=microbench,
            cudagraph=bool(spec.get("cudagraph", False)),
        )
    if raw_type in {"memory", "elementwise", "fused_memory", "norm"}:
        return estimate_memory_op(
            profile_id,
            ops=spec.get("ops"),
            total_input_bytes=spec.get("total_input_bytes"),
            total_output_bytes=spec.get("total_output_bytes"),
            intermediate_bytes=spec.get("intermediate_bytes", 0),
            fusion_mode=spec.get("fusion_mode", "eager"),
            flops=spec.get("flops", 0),
            dtype=spec.get("dtype", "bf16"),
            microbench=microbench,
            cudagraph=bool(spec.get("cudagraph", False)),
        )
    if raw_type in {"collective", "comm"}:
        return estimate_collective_op(
            op=spec.get("op"),
            payload_bytes=spec.get("payload_bytes"),
            world_size=spec.get("world_size"),
            topology=topology,
            bandwidth_gbps=spec.get("bandwidth_gbps"),
            latency_us=spec.get("latency_us"),
            algorithm=spec.get("algorithm", "auto"),
            moe_imbalance_factor=spec.get("moe_imbalance_factor", 1.0),
            microbench=microbench,
        )
    raise OpPerfModelError(
        f"op_specs[{index}] has unsupported op_type {raw_type!r}"
    )


def estimate_op_graph(
    profile_id: str,
    op_specs: Sequence[Mapping[str, Any]],
    *,
    topology: Topology | None = None,
    microbench: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate a sequence of operator specs into a graph-level latency estimate."""

    if isinstance(op_specs, (str, bytes)) or not isinstance(op_specs, Sequence) or not op_specs:
        raise OpPerfModelError("op_specs must be a non-empty sequence of operator specs")

    hardware = profile_roofline(profile_id)
    validated_mb, base_warnings, _ = _validate_optional_microbench(
        microbench, profile_id=hardware["profile_id"]
    )

    op_results: list[dict[str, Any]] = []
    category_breakdown_us: dict[str, float] = {
        "gemm": 0.0,
        "attention": 0.0,
        "memory": 0.0,
        "collective": 0.0,
    }
    bottleneck_time_us: dict[str, float] = {
        "compute": 0.0,
        "memory": 0.0,
        "communication": 0.0,
        "launch": 0.0,
    }
    total_time_us = 0.0
    total_lower_us = 0.0
    total_upper_us = 0.0
    all_warnings: list[str] = list(base_warnings)
    seen_warnings: set[str] = set(base_warnings)
    labels: list[str] = []
    hull_flags: list[bool] = []
    any_extrapolated = False

    for index, spec in enumerate(op_specs):
        count = _pos_int(spec.get("count", 1), f"op_specs[{index}].count") if isinstance(spec, Mapping) else 1
        name = (
            str(spec.get("name") or f"op_{index}")
            if isinstance(spec, Mapping)
            else f"op_{index}"
        )
        result = _dispatch_single_op_spec(
            hardware["profile_id"],
            spec,
            index=index,
            topology=topology,
            microbench=validated_mb,
        )
        scaled_time = float(result["estimated_time_us"]) * count
        interval = result["time_interval_us"]
        total_time_us += scaled_time
        total_lower_us += float(interval["lower"]) * count
        total_upper_us += float(interval["upper"]) * count
        category_breakdown_us[result["op_type"]] += scaled_time

        bn = result["bottleneck"]
        if bn in bottleneck_time_us:
            bottleneck_time_us[bn] += scaled_time
        elif bn == "balanced":
            bottleneck_time_us["compute"] += scaled_time * 0.5
            bottleneck_time_us["memory"] += scaled_time * 0.5

        labels.append(result["reliability_label"])
        if result["in_hull"] is not None:
            hull_flags.append(bool(result["in_hull"]))
        if result["extrapolated"]:
            any_extrapolated = True
        for warning in result["warnings"]:
            if warning not in seen_warnings:
                seen_warnings.add(warning)
                all_warnings.append(warning)

        op_results.append(
            {
                "name": name,
                "count": count,
                "total_time_us": round(scaled_time, 4),
                **result,
            }
        )

    # Worst-case reliability label across graph
    if "Modeled (extrapolated)" in labels:
        graph_reliability = "Modeled (extrapolated)"
    elif all(label == "Calibrated (microbench)" for label in labels):
        graph_reliability = "Calibrated (microbench)"
    elif "Modeled (synthetic_profile_baseline)" in labels:
        graph_reliability = "Modeled (synthetic_profile_baseline)"
    else:
        graph_reliability = "Modeled (analytical)"

    dominant_bottleneck = max(
        bottleneck_time_us.items(),
        key=lambda item: (item[1], item[0]),
    )[0]
    in_hull_graph: bool | None = (
        all(hull_flags) if hull_flags else None
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "op_type": "graph",
        "profile_id": hardware["profile_id"],
        "architecture": hardware["architecture"].title(),
        "op_count": len(op_results),
        "total_time_us": round(total_time_us, 4),
        "total_time_ms": round(total_time_us / 1_000.0, 6),
        "time_interval_us": {
            "lower": round(total_lower_us, 4),
            "expected": round(total_time_us, 4),
            "upper": round(total_upper_us, 4),
        },
        "category_breakdown_us": {
            key: round(val, 4) for key, val in category_breakdown_us.items()
        },
        "bottleneck_breakdown_us": {
            key: round(val, 4) for key, val in bottleneck_time_us.items()
        },
        "dominant_bottleneck": dominant_bottleneck,
        "reliability_label": graph_reliability,
        "in_hull": in_hull_graph,
        "extrapolated": any_extrapolated,
        "warnings": all_warnings,
        "ops": op_results,
    }


__all__ = [
    "OpPerfModelError",
    "SCHEMA_VERSION",
    "estimate_attention_op",
    "estimate_collective_op",
    "estimate_gemm_op",
    "estimate_memory_op",
    "estimate_op_graph",
]
