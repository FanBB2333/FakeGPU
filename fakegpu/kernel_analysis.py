from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._cli import (
    add_json_path_argument,
    command_prog,
    emit_json_report,
    usage_error,
)
from .performance_model import profile_roofline
from .profile_catalog import get_profile


SCHEMA_VERSION = "fakegpu.kernel_static_analysis.v1"
DYNAMIC_SCHEMA_VERSION = "fakegpu.kernel_dynamic_profile.v1"
DIAGNOSIS_SCHEMA_VERSION = "fakegpu.kernel_bottleneck_diagnosis.v1"

BOTTLENECK_COMPUTE = "Compute-Bound (Tensor/FP32)"
BOTTLENECK_HBM = "HBM-Bandwidth-Bound"
BOTTLENECK_SMEM_L2 = "L2/SMEM-Bank-Conflict-Bound"
BOTTLENECK_DIVERGENCE = "Warp-Divergence-Bound"
BOTTLENECK_OCCUPANCY = "Low-Occupancy-Latency-Bound"

BOTTLENECK_CATEGORIES = (
    BOTTLENECK_COMPUTE,
    BOTTLENECK_HBM,
    BOTTLENECK_SMEM_L2,
    BOTTLENECK_DIVERGENCE,
    BOTTLENECK_OCCUPANCY,
)

INSTRUCTION_MIX_KEYS = (
    "fp32_fma",
    "fp16_hma",
    "bf16",
    "fp64",
    "tensor_mma",
    "int32",
    "sfu",
    "ld_global",
    "st_global",
    "ld_shared",
    "st_shared",
    "atomic",
    "barrier",
    "branch",
    "other",
)

_WARP_SIZE = 32
_LATENCY_HIDING_OCCUPANCY_THRESHOLD = 0.35


class KernelAnalysisError(ValueError):
    pass


def analyze_kernel_file(
    path: str | Path,
    *,
    profile_id: str | None = None,
    threads_per_block: int = 256,
) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"kernel file not found: {resolved}")
    if threads_per_block <= 0:
        raise KernelAnalysisError("threads_per_block must be greater than zero")
    suffix = resolved.suffix.lower()
    try:
        text = resolved.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise KernelAnalysisError(
            f"kernel static analysis requires text input: {resolved}"
        ) from exc
    if suffix == ".ptx":
        analysis = analyze_ptx(text)
        kind = "ptx"
    elif suffix in {".sass", ".disasm"}:
        analysis = analyze_sass(text)
        kind = "sass"
    elif suffix in {".cu", ".cuh"}:
        analysis = analyze_cuda_source(text)
        kind = "cuda_source"
    else:
        raise KernelAnalysisError(
            "supported kernel text suffixes are .ptx, .sass, .disasm, .cu, and .cuh"
        )

    occupancy = None
    if profile_id and kind == "ptx":
        occupancy = estimate_occupancy(
            analysis,
            profile_id=profile_id,
            threads_per_block=threads_per_block,
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "path": str(resolved),
        "kind": kind,
        "analysis": analysis,
        "occupancy": occupancy,
        "limitations": [
            "Instruction counts are static text counts and do not include dynamic branch or loop trip counts.",
            "FLOP counts cover recognized arithmetic opcodes only.",
            "Occupancy is a resource ceiling, not achieved utilization or latency.",
        ],
    }


def analyze_ptx(text: str) -> dict[str, Any]:
    cleaned = _strip_comments(text)
    targets = sorted(
        set(re.findall(r"\.target\s+([A-Za-z0-9_]+)", cleaned))
    )
    entries = re.findall(
        r"(?:\.visible\s+)?\.entry\s+([A-Za-z_$][\w$]*)",
        cleaned,
    )
    registers_by_type: Counter[str] = Counter()
    for declaration in re.finditer(
        r"\.reg\s+\.(\w+)\s+([^;]+);",
        cleaned,
    ):
        type_name = declaration.group(1)
        body = declaration.group(2)
        vector_counts = [
            int(value) for value in re.findall(r"<(\d+)>", body)
        ]
        if vector_counts:
            count = sum(vector_counts)
        else:
            count = len([value for value in body.split(",") if value.strip()])
        registers_by_type[type_name] += max(1, count)

    shared_bytes = 0
    shared_objects = []
    for match in re.finditer(
        r"\.shared(?:\s+\.align\s+\d+)?\s+\.(\w+)\s+"
        r"([A-Za-z_$][\w$]*)(?:\[(\d+)\])?\s*;",
        cleaned,
    ):
        type_name, name, count_raw = match.groups()
        count = int(count_raw or 1)
        element_bytes = _ptx_type_bytes(type_name)
        size = count * element_bytes
        shared_bytes += size
        shared_objects.append(
            {
                "name": name,
                "type": type_name,
                "elements": count,
                "bytes": size,
            }
        )

    instruction_counts: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    estimated_flops = 0
    tensor_core_flops_per_issue = 0
    pending_instruction = ""
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not pending_instruction and (
            line.startswith(".")
            or line.endswith(":")
            or line in {"{", "}"}
        ):
            continue
        pending_instruction = (
            f"{pending_instruction} {line}".strip()
            if pending_instruction
            else line
        )
        if not line.endswith(";"):
            continue
        statement = re.sub(
            r"^@!?%[\w$]+\s+",
            "",
            pending_instruction,
        )
        pending_instruction = ""
        opcode = statement.split(None, 1)[0].rstrip(";")
        if re.match(r"[A-Za-z]", opcode):
            instruction_counts[opcode] += 1
            instruction_class = _ptx_instruction_class(opcode)
            classes[instruction_class] += 1
            flops = _ptx_flops(opcode)
            estimated_flops += flops
            if opcode.startswith(("mma.", "wgmma.")):
                tensor_core_flops_per_issue += flops

    register_count = sum(registers_by_type.values())
    return {
        "targets": targets,
        "entry_points": sorted(set(entries)),
        "entry_point_count": len(set(entries)),
        "instruction_count": sum(instruction_counts.values()),
        "instruction_counts": dict(sorted(instruction_counts.items())),
        "instruction_classes": dict(sorted(classes.items())),
        "register_declarations": dict(sorted(registers_by_type.items())),
        "declared_register_count": register_count,
        "static_shared_memory_bytes": shared_bytes,
        "shared_objects": shared_objects,
        "recognized_flops_per_static_issue": estimated_flops,
        "recognized_tensor_core_flops_per_static_issue": (
            tensor_core_flops_per_issue
        ),
    }


def analyze_sass(text: str) -> dict[str, Any]:
    cleaned = _strip_comments(text, preserve_sass_addresses=True)
    opcodes: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    estimated_flops = 0
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if re.match(r"^(?:Function|Header|Code|Section)\s*:", line, re.IGNORECASE):
            continue
        line = re.sub(r"^@!?[A-Z][A-Z0-9]*\s+", "", line)
        match = re.search(
            r"(?:/\*[0-9A-Fa-f]+\*/\s*)?([A-Z][A-Z0-9_.]+)"
            r"(?:\s|;|$)",
            line,
        )
        if not match:
            continue
        opcode = match.group(1)
        opcodes[opcode] += 1
        instruction_class = _sass_instruction_class(opcode)
        classes[instruction_class] += 1
        estimated_flops += _sass_flops(opcode)
    register_hints = [
        int(value)
        for value in re.findall(
            r"(?:REG(?:ISTERS)?|registers?)\s*[:=]\s*(\d+)",
            text,
            flags=re.IGNORECASE,
        )
    ]
    return {
        "instruction_count": sum(opcodes.values()),
        "instruction_counts": dict(sorted(opcodes.items())),
        "instruction_classes": dict(sorted(classes.items())),
        "register_count_hint": max(register_hints) if register_hints else None,
        "recognized_flops_per_static_issue": estimated_flops,
    }


def analyze_cuda_source(text: str) -> dict[str, Any]:
    cleaned = _strip_comments(text)
    kernels = re.findall(
        r"__global__\s+(?:[\w:<>]+\s+)+([A-Za-z_]\w*)\s*\(",
        cleaned,
    )
    launches = re.findall(r"([A-Za-z_]\w*)\s*<<<", cleaned)
    shared_static = re.findall(
        r"__shared__\s+[\w:<>]+\s+([A-Za-z_]\w*)\s*(?:\[(\d+)\])?",
        cleaned,
    )
    runtime_generation = [
        marker
        for marker in (
            "nvrtcCreateProgram",
            "nvrtcCompileProgram",
            "cuModuleLoadData",
            "cuModuleLoadDataEx",
        )
        if marker in cleaned
    ]
    return {
        "kernel_definitions": sorted(set(kernels)),
        "kernel_definition_count": len(kernels),
        "kernel_launches": dict(sorted(Counter(launches).items())),
        "kernel_launch_count": len(launches),
        "static_shared_declarations": [
            {"name": name, "elements": int(count or 1)}
            for name, count in shared_static
        ],
        "dynamic_shared_declaration_count": len(
            re.findall(r"extern\s+__shared__", cleaned)
        ),
        "runtime_generation_markers": runtime_generation,
    }


def estimate_occupancy(
    ptx_analysis: Mapping[str, Any],
    *,
    profile_id: str,
    threads_per_block: int,
) -> dict[str, Any]:
    profile = get_profile(profile_id)
    registers_per_thread = int(
        ptx_analysis.get("declared_register_count", 0) or 0
    )
    shared_per_block = int(
        ptx_analysis.get("static_shared_memory_bytes", 0) or 0
    )
    block_limits = {
        "architectural_block_limit": profile.max_blocks_per_multiprocessor,
        "threads": profile.max_threads_per_multiprocessor // threads_per_block,
        "registers": (
            profile.regs_per_multiprocessor
            // (registers_per_thread * threads_per_block)
            if registers_per_thread > 0
            else profile.max_blocks_per_multiprocessor
        ),
        "shared_memory": (
            profile.shared_mem_per_sm // shared_per_block
            if shared_per_block > 0
            else profile.max_blocks_per_multiprocessor
        ),
    }
    resident_blocks = min(block_limits.values())
    active_threads = resident_blocks * threads_per_block
    limiting = sorted(
        name for name, value in block_limits.items() if value == resident_blocks
    )
    return {
        "profile_id": profile.id,
        "compute_capability": profile.compute_capability_text,
        "threads_per_block": threads_per_block,
        "registers_per_thread_upper_bound": registers_per_thread,
        "static_shared_memory_per_block_bytes": shared_per_block,
        "resident_blocks_per_sm_upper_bound": max(0, resident_blocks),
        "active_threads_per_sm_upper_bound": max(0, active_threads),
        "occupancy_upper_bound": (
            min(
                1.0,
                active_threads / profile.max_threads_per_multiprocessor,
            )
            if profile.max_threads_per_multiprocessor > 0
            else 0.0
        ),
        "block_limits": block_limits,
        "limiting_resources": limiting,
    }


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise KernelAnalysisError(f"{field_name} must be a non-negative integer")
    return value


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise KernelAnalysisError(f"{field_name} must be a positive integer")
    return value


def _require_dim3(value: Any, field_name: str) -> tuple[int, int, int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise KernelAnalysisError(f"{field_name} must be a 3-element integer sequence")
    dims = tuple(_require_positive_int(item, f"{field_name}[{idx}]") for idx, item in enumerate(value))
    return (dims[0], dims[1], dims[2])


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KernelAnalysisError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise KernelAnalysisError(f"{field_name} must be a finite number")
    return result


def _validate_dynamic_kernel_record(record: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise KernelAnalysisError("dynamic kernel record must be a JSON object")

    kernel_name = record.get("kernel_name")
    if not isinstance(kernel_name, str) or not kernel_name.strip():
        raise KernelAnalysisError("kernel_name must be a non-empty string")

    grid_dim = _require_dim3(record.get("grid_dim"), "grid_dim")
    block_dim = _require_dim3(record.get("block_dim"), "block_dim")
    shared_mem_bytes = _require_non_negative_int(
        record.get("shared_mem_bytes", 0), "shared_mem_bytes"
    )
    registers_per_thread = _require_non_negative_int(
        record.get("registers_per_thread", 0), "registers_per_thread"
    )
    device_index = _require_non_negative_int(
        record.get("device_index", 0), "device_index"
    )

    raw_profile_id = record.get("profile_id")
    if raw_profile_id is not None and not isinstance(raw_profile_id, str):
        raise KernelAnalysisError("profile_id must be a string when provided")
    profile_id = raw_profile_id.strip() if isinstance(raw_profile_id, str) and raw_profile_id.strip() else None

    raw_arch = record.get("architecture")
    if raw_arch is not None and not isinstance(raw_arch, str):
        raise KernelAnalysisError("architecture must be a string when provided")
    architecture = raw_arch.strip() if isinstance(raw_arch, str) and raw_arch.strip() else None

    raw_mix = record.get("instruction_mix")
    if not isinstance(raw_mix, Mapping):
        raise KernelAnalysisError("instruction_mix must be a JSON object")
    unknown_keys = sorted(set(raw_mix.keys()) - set(INSTRUCTION_MIX_KEYS))
    if unknown_keys:
        raise KernelAnalysisError(
            f"instruction_mix contains unsupported keys: {', '.join(unknown_keys)}"
        )
    instruction_mix: dict[str, int] = {}
    for key in INSTRUCTION_MIX_KEYS:
        instruction_mix[key] = _require_non_negative_int(
            raw_mix.get(key, 0), f"instruction_mix.{key}"
        )

    active_lane_efficiency = _require_finite_float(
        record.get("active_lane_efficiency", 1.0), "active_lane_efficiency"
    )
    if not (0.0 < active_lane_efficiency <= 1.0):
        raise KernelAnalysisError("active_lane_efficiency must be in (0.0, 1.0]")

    if "divergence_rate" in record and record["divergence_rate"] is not None:
        divergence_rate = _require_finite_float(
            record["divergence_rate"], "divergence_rate"
        )
    else:
        divergence_rate = max(0.0, 1.0 - active_lane_efficiency)
    if not (0.0 <= divergence_rate < 1.0):
        raise KernelAnalysisError("divergence_rate must be in [0.0, 1.0)")

    global_tx = _require_finite_float(
        record.get("global_transactions_per_request", 1.0),
        "global_transactions_per_request",
    )
    if global_tx < 1.0:
        raise KernelAnalysisError("global_transactions_per_request must be >= 1.0")

    smem_conflict = _require_finite_float(
        record.get("smem_bank_conflict_factor", 1.0),
        "smem_bank_conflict_factor",
    )
    if smem_conflict < 1.0:
        raise KernelAnalysisError("smem_bank_conflict_factor must be >= 1.0")

    mix_total = sum(instruction_mix.values())
    if "dynamic_warp_instructions" in record and record["dynamic_warp_instructions"] is not None:
        dynamic_warp_instructions = _require_non_negative_int(
            record["dynamic_warp_instructions"], "dynamic_warp_instructions"
        )
        if dynamic_warp_instructions == 0 and mix_total > 0:
            dynamic_warp_instructions = mix_total
    else:
        dynamic_warp_instructions = mix_total

    global_access_bytes = _require_finite_float(
        record.get("global_access_bytes_per_thread", 4.0),
        "global_access_bytes_per_thread",
    )
    if global_access_bytes <= 0.0:
        raise KernelAnalysisError("global_access_bytes_per_thread must be positive")

    shared_access_bytes = _require_finite_float(
        record.get("shared_access_bytes_per_thread", 4.0),
        "shared_access_bytes_per_thread",
    )
    if shared_access_bytes <= 0.0:
        raise KernelAnalysisError("shared_access_bytes_per_thread must be positive")

    tensor_mma_flops = _require_positive_int(
        record.get("tensor_mma_flops_per_warp_issue", 4096),
        "tensor_mma_flops_per_warp_issue",
    )

    reliability = record.get("reliability")
    if reliability is not None and not isinstance(reliability, str):
        raise KernelAnalysisError("reliability must be a string when provided")

    return {
        "kernel_name": kernel_name.strip(),
        "grid_dim": list(grid_dim),
        "block_dim": list(block_dim),
        "shared_mem_bytes": shared_mem_bytes,
        "registers_per_thread": registers_per_thread,
        "device_index": device_index,
        "profile_id": profile_id,
        "architecture": architecture,
        "instruction_mix": instruction_mix,
        "active_lane_efficiency": active_lane_efficiency,
        "divergence_rate": divergence_rate,
        "global_transactions_per_request": global_tx,
        "smem_bank_conflict_factor": smem_conflict,
        "dynamic_warp_instructions": dynamic_warp_instructions,
        "global_access_bytes_per_thread": global_access_bytes,
        "shared_access_bytes_per_thread": shared_access_bytes,
        "tensor_mma_flops_per_warp_issue": tensor_mma_flops,
        "reliability": reliability or "Modeled (dynamic_microarch)",
    }


def load_dynamic_kernel_profile(path: str | Path) -> dict[str, Any]:
    """Load and strictly validate a ``fakegpu.kernel_dynamic_profile.v1`` file.

    Accepts either a multi-launch profile object with a ``kernels`` list or a
    single dynamic kernel profile object directly.
    """
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"dynamic kernel profile not found: {resolved}")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KernelAnalysisError(
            f"invalid dynamic kernel profile JSON: {resolved}: {exc}"
        ) from exc
    if not isinstance(raw, Mapping):
        raise KernelAnalysisError("dynamic kernel profile root must be a JSON object")

    schema_version = raw.get("schema_version")
    if schema_version != DYNAMIC_SCHEMA_VERSION:
        raise KernelAnalysisError(
            f"unsupported dynamic kernel profile schema_version {schema_version!r}; "
            f"expected {DYNAMIC_SCHEMA_VERSION!r}"
        )

    if "kernels" in raw:
        raw_kernels = raw["kernels"]
        if not isinstance(raw_kernels, list) or not raw_kernels:
            raise KernelAnalysisError(
                "dynamic kernel profile 'kernels' must be a non-empty list"
            )
        kernels = [_validate_dynamic_kernel_record(item) for item in raw_kernels]
        source = raw.get("source") if isinstance(raw.get("source"), str) else "dynamic_profile"
    else:
        kernels = [_validate_dynamic_kernel_record(raw)]
        source = raw.get("source") if isinstance(raw.get("source"), str) else "dynamic_profile_single"

    return {
        "schema_version": DYNAMIC_SCHEMA_VERSION,
        "path": str(resolved),
        "source": source,
        "launch_count": len(kernels),
        "kernels": kernels,
    }


def _effective_clock_hz(profile: Any, roofline: Mapping[str, Any]) -> float:
    if profile.core_clock_mhz > 0:
        return float(profile.core_clock_mhz) * 1e6
    fp32_cores = roofline.get("fp32_cores_per_sm") or 128
    fp32_peak = float(roofline["scalar_fp32_peak_flops_per_second"])
    sm_count = max(1, int(profile.sm_count))
    derived = fp32_peak / (sm_count * float(fp32_cores) * 2.0)
    return derived if math.isfinite(derived) and derived > 0 else 1.8e9


def _optimization_hints(
    *,
    dominant_bottleneck: str,
    occupancy: Mapping[str, Any],
    record: Mapping[str, Any],
    flops_by_precision: Mapping[str, float],
) -> list[str]:
    hints: list[str] = []
    mix = record["instruction_mix"]
    if dominant_bottleneck == BOTTLENECK_COMPUTE:
        if flops_by_precision["tensor_mma"] == 0 and flops_by_precision["fp32"] > 0:
            hints.append(
                "Kernel is FP32 compute-bound; evaluate mixed-precision FP16/BF16 Tensor Core MMA where numerical accuracy permits."
            )
        else:
            hints.append(
                "Kernel is near compute peak; focus on higher instruction-level parallelism, unrolling, or algorithmic FLOP reduction."
            )
    elif dominant_bottleneck == BOTTLENECK_HBM:
        tx = float(record["global_transactions_per_request"])
        if tx > 1.25:
            hints.append(
                f"Uncoalesced global memory traffic ({tx:.2f} transactions/request); reorganize tensors to contiguous/SoA layouts and use 128B-aligned vectorized loads (ld.global.v4)."
            )
        hints.append(
            "Increase arithmetic intensity via shared-memory tiling, operator fusion, or narrower memory formats (FP16/BF16/FP8)."
        )
    elif dominant_bottleneck == BOTTLENECK_SMEM_L2:
        conflict = float(record["smem_bank_conflict_factor"])
        if conflict > 1.25:
            hints.append(
                f"Severe shared-memory bank conflicts ({conflict:.2f}x replay factor); pad shared-memory tiles (+1/+4 elements) or apply XOR swizzled layouts."
            )
        if mix["atomic"] > 0 or mix["barrier"] > 0:
            hints.append(
                "Reduce barrier/atomic contention by using warp-level shuffle reductions (shfl.sync) before shared/global aggregation."
            )
    elif dominant_bottleneck == BOTTLENECK_DIVERGENCE:
        eff = float(record["active_lane_efficiency"])
        div = float(record["divergence_rate"])
        hints.append(
            f"Severe warp divergence (active lane efficiency {eff:.1%}, divergence rate {div:.1%}); restructure control flow for warp-uniform branches, use predication, or bucket work items by execution path."
        )
        threads = (
            record["block_dim"][0] * record["block_dim"][1] * record["block_dim"][2]
        )
        if threads % _WARP_SIZE != 0:
            hints.append(
                f"Block size ({threads}) is not a multiple of warp size (32); pad block dimensions to eliminate tail-warp inactive lanes."
            )
    elif dominant_bottleneck == BOTTLENECK_OCCUPANCY:
        limiting = occupancy["limiting_resource"]
        occ_pct = occupancy["achieved_occupancy"] * 100.0
        if limiting == "registers":
            hints.append(
                f"Low occupancy ({occ_pct:.1f}%) limited by registers/thread ({record['registers_per_thread']}); apply __launch_bounds__ or -maxrregcount to increase active warps per SM."
            )
        elif limiting == "shared_memory":
            hints.append(
                f"Low occupancy ({occ_pct:.1f}%) limited by shared memory/block ({record['shared_mem_bytes']} B); shrink or double-buffer shared-memory tiles to fit more resident blocks per SM."
            )
        else:
            hints.append(
                f"Low occupancy ({occ_pct:.1f}%) limited by {limiting}; tune grid/block dimensions to keep at least 24 active warps per SM."
            )

    if occupancy.get("exceeds_sm_resources"):
        hints.append(
            "Requested per-block register or shared-memory footprint exceeds SM capacity on this target profile; launch configuration requires retuning."
        )
    return hints


def diagnose_dynamic_kernel(
    kernel_record: Mapping[str, Any],
    *,
    profile_id: str,
) -> dict[str, Any]:
    """Attribute microarchitectural bottlenecks and predict latency on ``profile_id``."""
    record = _validate_dynamic_kernel_record(kernel_record)
    profile = get_profile(profile_id)
    roofline = profile_roofline(profile_id)

    grid_dim = record["grid_dim"]
    block_dim = record["block_dim"]
    total_blocks = grid_dim[0] * grid_dim[1] * grid_dim[2]
    threads_per_block = block_dim[0] * block_dim[1] * block_dim[2]
    warps_per_block = math.ceil(threads_per_block / _WARP_SIZE)
    total_warps = total_blocks * warps_per_block

    sm_count = max(1, int(profile.sm_count))
    max_threads_per_sm = max(_WARP_SIZE, int(profile.max_threads_per_multiprocessor))
    max_warps_per_sm = max(1, max_threads_per_sm // _WARP_SIZE)
    max_blocks_per_sm = max(1, int(profile.max_blocks_per_multiprocessor))
    regs_per_sm = max(1, int(profile.regs_per_multiprocessor))
    smem_per_sm = max(1, int(profile.shared_mem_per_sm))

    regs_per_thread = record["registers_per_thread"]
    shared_mem_bytes = record["shared_mem_bytes"]

    block_limits = {
        "blocks_per_sm": max_blocks_per_sm,
        "threads_per_sm": max_threads_per_sm // threads_per_block,
        "registers": (
            regs_per_sm // (regs_per_thread * threads_per_block)
            if regs_per_thread > 0
            else max_blocks_per_sm
        ),
        "shared_memory": (
            smem_per_sm // shared_mem_bytes
            if shared_mem_bytes > 0
            else max_blocks_per_sm
        ),
    }
    resident_blocks_per_sm = max(0, min(block_limits.values()))
    exceeds_sm_resources = resident_blocks_per_sm == 0
    limiting_resources = sorted(
        name for name, val in block_limits.items() if val == min(block_limits.values())
    )
    # Deterministic priority when tied: registers > shared_memory > threads_per_sm > blocks_per_sm
    for candidate in ("registers", "shared_memory", "threads_per_sm", "blocks_per_sm"):
        if candidate in limiting_resources:
            primary_limiting = candidate
            break
    else:
        primary_limiting = limiting_resources[0]

    theoretical_active_warps_per_sm = resident_blocks_per_sm * warps_per_block
    theoretical_occupancy = min(1.0, theoretical_active_warps_per_sm / max_warps_per_sm)

    blocks_per_sm_grid = min(
        resident_blocks_per_sm,
        max(1, math.ceil(total_blocks / sm_count)),
    )
    sm_utilization = min(1.0, total_blocks / sm_count)
    achieved_active_warps_per_sm = blocks_per_sm_grid * warps_per_block
    achieved_occupancy = min(
        1.0,
        (achieved_active_warps_per_sm / max_warps_per_sm) * sm_utilization,
    )
    if achieved_occupancy >= _LATENCY_HIDING_OCCUPANCY_THRESHOLD:
        latency_hiding_efficiency = 1.0
    else:
        latency_hiding_efficiency = max(
            0.05,
            achieved_occupancy / _LATENCY_HIDING_OCCUPANCY_THRESHOLD,
        )

    # Hardware peaks
    peaks = roofline["peak_throughput"]
    fp32_peak = float(peaks["fp32"]["operations_per_second"])
    fp64_peak = (
        float(peaks["fp64"]["operations_per_second"])
        if "fp64" in peaks
        else fp32_peak / max(1, profile.single_to_double_precision_perf_ratio or 32)
    )
    fp16_peak = (
        float(peaks["fp16"]["operations_per_second"])
        if "fp16" in peaks
        else fp32_peak * 2.0
    )
    bf16_peak = (
        float(peaks["bf16"]["operations_per_second"])
        if "bf16" in peaks
        else fp16_peak
    )
    tensor_peak_entry = (
        peaks.get("tensor_fp16")
        or peaks.get("tensor_bf16")
        or peaks.get("tensor_tf32")
        or peaks["fp32"]
    )
    tensor_peak = float(tensor_peak_entry["operations_per_second"])
    int32_peak = fp32_peak * 0.5
    sfu_peak = fp32_peak * 0.25

    hbm_bw_bps = float(roofline["profile_memory_bandwidth_bytes_per_second"])
    clock_hz = _effective_clock_hz(profile, roofline)
    # 32 banks * 4 bytes/cycle per SM -> 128 B/cycle/SM shared-memory ceiling
    smem_bw_bps = sm_count * 128.0 * clock_hz
    warp_issue_rate = sm_count * 4.0 * clock_hz

    mix = record["instruction_mix"]
    flops_fp32 = float(mix["fp32_fma"] * _WARP_SIZE * 2)
    flops_fp16 = float(mix["fp16_hma"] * _WARP_SIZE * 2)
    flops_bf16 = float(mix["bf16"] * _WARP_SIZE * 2)
    flops_fp64 = float(mix["fp64"] * _WARP_SIZE * 2)
    flops_tensor = float(mix["tensor_mma"] * record["tensor_mma_flops_per_warp_issue"])
    total_flops = flops_fp32 + flops_fp16 + flops_bf16 + flops_fp64 + flops_tensor

    ops_int32 = float(mix["int32"] * _WARP_SIZE)
    ops_sfu = float(mix["sfu"] * _WARP_SIZE)

    global_ops = mix["ld_global"] + mix["st_global"]
    ideal_global_bytes = float(global_ops) * _WARP_SIZE * record["global_access_bytes_per_thread"]
    effective_global_bytes = ideal_global_bytes * record["global_transactions_per_request"]

    shared_ops = mix["ld_shared"] + mix["st_shared"]
    ideal_shared_bytes = float(shared_ops) * _WARP_SIZE * record["shared_access_bytes_per_thread"]
    effective_shared_bytes = ideal_shared_bytes * record["smem_bank_conflict_factor"]

    ideal_ai = (total_flops / ideal_global_bytes) if ideal_global_bytes > 0 else None
    effective_ai = (
        (total_flops / effective_global_bytes) if effective_global_bytes > 0 else None
    )

    sm_scale = 1.0 / max(1.0 / sm_count, sm_utilization)
    hbm_sm_scale = 1.0 / max(0.25, sm_utilization)

    t_compute_ideal_s = (
        (flops_fp32 / fp32_peak)
        + (flops_fp16 / fp16_peak)
        + (flops_bf16 / bf16_peak)
        + (flops_fp64 / fp64_peak)
        + (flops_tensor / tensor_peak)
        + (ops_int32 / int32_peak)
        + (ops_sfu / sfu_peak)
    ) * sm_scale
    t_hbm_effective_s = (effective_global_bytes / hbm_bw_bps) * hbm_sm_scale
    t_smem_effective_s = (effective_shared_bytes / smem_bw_bps) * sm_scale
    t_sync_atomic_s = (
        (mix["barrier"] * 24.0 + mix["atomic"] * 40.0) / warp_issue_rate
    ) * sm_scale
    t_smem_l2_s = t_smem_effective_s + t_sync_atomic_s

    t_issue_base_s = (float(record["dynamic_warp_instructions"]) / warp_issue_rate) * sm_scale

    eff_lane = min(
        record["active_lane_efficiency"],
        max(1.0 / _WARP_SIZE, 1.0 - record["divergence_rate"]),
    )
    div_factor = (1.0 / eff_lane) - 1.0
    t_divergence_s = (
        div_factor * max(t_compute_ideal_s, t_issue_base_s, 0.5 * t_hbm_effective_s, 0.5 * t_smem_l2_s)
        + (mix["branch"] * record["divergence_rate"] * 8.0 / warp_issue_rate) * sm_scale
    )

    if latency_hiding_efficiency < 1.0:
        occ_penalty = (1.0 / latency_hiding_efficiency) - 1.0
        t_occupancy_latency_s = occ_penalty * max(
            t_compute_ideal_s,
            t_hbm_effective_s * 0.75,
            t_smem_l2_s * 0.75,
            t_issue_base_s,
        )
    else:
        t_occupancy_latency_s = 0.0

    compute_us = t_compute_ideal_s * 1e6
    hbm_us = t_hbm_effective_s * 1e6
    smem_l2_us = t_smem_l2_s * 1e6
    divergence_us = t_divergence_s * 1e6
    occupancy_latency_us = t_occupancy_latency_s * 1e6
    issue_base_us = t_issue_base_s * 1e6

    component_times_us = {
        BOTTLENECK_COMPUTE: round(compute_us, 6),
        BOTTLENECK_HBM: round(hbm_us, 6),
        BOTTLENECK_SMEM_L2: round(smem_l2_us, 6),
        BOTTLENECK_DIVERGENCE: round(divergence_us, 6),
        BOTTLENECK_OCCUPANCY: round(occupancy_latency_us, 6),
    }
    raw_components = {
        BOTTLENECK_COMPUTE: compute_us,
        BOTTLENECK_HBM: hbm_us,
        BOTTLENECK_SMEM_L2: smem_l2_us,
        BOTTLENECK_DIVERGENCE: divergence_us,
        BOTTLENECK_OCCUPANCY: occupancy_latency_us,
    }
    total_component_us = sum(raw_components.values())
    if total_component_us > 0.0:
        dominant_bottleneck = max(raw_components.items(), key=lambda item: item[1])[0]
        component_shares = {
            name: round(value / total_component_us, 6)
            for name, value in raw_components.items()
        }
    else:
        dominant_bottleneck = (
            BOTTLENECK_OCCUPANCY
            if achieved_occupancy < _LATENCY_HIDING_OCCUPANCY_THRESHOLD
            else BOTTLENECK_COMPUTE
        )
        component_shares = {
            name: (1.0 if name == dominant_bottleneck else 0.0)
            for name in BOTTLENECK_CATEGORIES
        }

    # Predicted latency interval (us)
    primary_unit_us = max(compute_us, hbm_us, smem_l2_us, issue_base_us)
    secondary_units_us = (compute_us + hbm_us + smem_l2_us) - max(
        compute_us, hbm_us, smem_l2_us
    )
    body_lower_us = primary_unit_us * 0.85 + 0.65 * (divergence_us + occupancy_latency_us)
    body_expected_us = (
        (primary_unit_us + 0.20 * max(0.0, secondary_units_us)) / 0.78
        + divergence_us
        + occupancy_latency_us
    )
    body_upper_us = (
        (compute_us + hbm_us + smem_l2_us + issue_base_us * 0.25) / 0.60
        + 1.35 * (divergence_us + occupancy_latency_us)
    )
    lower_us = max(0.5, body_lower_us + 1.5)
    expected_us = max(lower_us, body_expected_us + 3.5)
    upper_us = max(expected_us * 1.15, body_upper_us + 6.5)

    effective_compute_tflops = (
        (total_flops / (expected_us * 1e-6)) / 1e12 if total_flops > 0 else 0.0
    )
    effective_hbm_gbps = (
        (effective_global_bytes / (expected_us * 1e-6)) / 1e9
        if effective_global_bytes > 0
        else 0.0
    )
    effective_compute_efficiency = eff_lane * latency_hiding_efficiency

    occupancy_payload = {
        "theoretical_occupancy": round(theoretical_occupancy, 6),
        "achieved_occupancy": round(achieved_occupancy, 6),
        "theoretical_active_warps_per_sm": theoretical_active_warps_per_sm,
        "achieved_active_warps_per_sm": achieved_active_warps_per_sm,
        "max_warps_per_sm": max_warps_per_sm,
        "resident_blocks_per_sm": resident_blocks_per_sm,
        "block_limits": block_limits,
        "limiting_resource": primary_limiting,
        "limiting_resources": limiting_resources,
        "latency_hiding_efficiency": round(latency_hiding_efficiency, 6),
        "exceeds_sm_resources": exceeds_sm_resources,
    }
    flops_by_precision = {
        "fp32": int(flops_fp32),
        "fp16": int(flops_fp16),
        "bf16": int(flops_bf16),
        "fp64": int(flops_fp64),
        "tensor_mma": int(flops_tensor),
    }
    hints = _optimization_hints(
        dominant_bottleneck=dominant_bottleneck,
        occupancy=occupancy_payload,
        record=record,
        flops_by_precision=flops_by_precision,
    )

    reliability = record["reliability"]
    limitations = [
        "Latency and bottleneck shares are analytical microarchitectural estimates, not hardware counter measurements.",
        "L1/L2 cache hit rates are approximated via coalescing transaction inflation and SMEM bank-conflict factors.",
    ]
    if reliability == "Modeled (static_unit_trip)":
        limitations.insert(
            0,
            "Derived from static PTX text with unit-trip assumptions; dynamic loop counts, branch divergence, and coalescing penalties are not observed.",
        )

    return {
        "schema_version": DIAGNOSIS_SCHEMA_VERSION,
        "reliability": reliability,
        "kernel_name": record["kernel_name"],
        "target_profile": {
            "profile_id": profile.id,
            "architecture": profile.architecture,
            "compute_capability": profile.compute_capability_text,
            "sm_count": profile.sm_count,
        },
        "launch_config": {
            "grid_dim": list(grid_dim),
            "block_dim": list(block_dim),
            "total_blocks": total_blocks,
            "threads_per_block": threads_per_block,
            "warps_per_block": warps_per_block,
            "total_warps": total_warps,
            "shared_mem_bytes": shared_mem_bytes,
            "registers_per_thread": regs_per_thread,
        },
        "occupancy": occupancy_payload,
        "compute_and_memory": {
            "flops_by_precision": flops_by_precision,
            "total_flops": int(total_flops),
            "ideal_global_bytes": int(round(ideal_global_bytes)),
            "effective_global_bytes": int(round(effective_global_bytes)),
            "ideal_shared_bytes": int(round(ideal_shared_bytes)),
            "effective_shared_bytes": int(round(effective_shared_bytes)),
            "ideal_arithmetic_intensity_flops_per_byte": (
                round(ideal_ai, 6) if ideal_ai is not None else None
            ),
            "effective_arithmetic_intensity_flops_per_byte": (
                round(effective_ai, 6) if effective_ai is not None else None
            ),
            "effective_compute_efficiency": round(effective_compute_efficiency, 6),
            "effective_compute_tflops": round(effective_compute_tflops, 6),
            "effective_hbm_bandwidth_gbps": round(effective_hbm_gbps, 6),
            "active_lane_efficiency": round(record["active_lane_efficiency"], 6),
            "divergence_rate": round(record["divergence_rate"], 6),
            "global_transactions_per_request": round(
                record["global_transactions_per_request"], 6
            ),
            "smem_bank_conflict_factor": round(
                record["smem_bank_conflict_factor"], 6
            ),
            "dynamic_warp_instructions": record["dynamic_warp_instructions"],
        },
        "dominant_bottleneck": dominant_bottleneck,
        "bottleneck": {
            "dominant": dominant_bottleneck,
            "component_times_us": component_times_us,
            "component_shares": component_shares,
        },
        "latency_us": {
            "lower_us": round(lower_us, 4),
            "expected_us": round(expected_us, 4),
            "upper_us": round(upper_us, 4),
        },
        "optimization_hints": hints,
        "limitations": limitations,
    }


def compare_kernel_across_profiles(
    kernel_record: Mapping[str, Any],
    profile_ids: Sequence[str],
) -> dict[str, Any]:
    """Project a dynamic kernel profile across multiple target GPU profiles."""
    cleaned_ids = [pid.strip() for pid in profile_ids if isinstance(pid, str) and pid.strip()]
    if not cleaned_ids:
        raise KernelAnalysisError("profile_ids must contain at least one profile ID")

    diagnoses = [
        diagnose_dynamic_kernel(kernel_record, profile_id=pid) for pid in cleaned_ids
    ]
    baseline = diagnoses[0]
    baseline_profile_id = baseline["target_profile"]["profile_id"]
    baseline_expected_us = float(baseline["latency_us"]["expected_us"])
    baseline_bottleneck = baseline["dominant_bottleneck"]

    profile_summaries: list[dict[str, Any]] = []
    bottleneck_shifts: list[dict[str, Any]] = []
    for diag in diagnoses:
        pid = diag["target_profile"]["profile_id"]
        expected_us = float(diag["latency_us"]["expected_us"])
        speedup = baseline_expected_us / expected_us if expected_us > 0 else 1.0
        dominant = diag["dominant_bottleneck"]
        shifted = dominant != baseline_bottleneck
        transition = (
            f"{baseline_bottleneck} -> {dominant}" if shifted else dominant
        )
        if shifted:
            bottleneck_shifts.append(
                {
                    "from_profile": baseline_profile_id,
                    "to_profile": pid,
                    "from_bottleneck": baseline_bottleneck,
                    "to_bottleneck": dominant,
                    "transition": transition,
                }
            )
        profile_summaries.append(
            {
                "profile_id": pid,
                "architecture": diag["target_profile"]["architecture"],
                "compute_capability": diag["target_profile"]["compute_capability"],
                "latency_us": diag["latency_us"],
                "speedup_vs_baseline": round(speedup, 4),
                "achieved_occupancy": diag["occupancy"]["achieved_occupancy"],
                "limiting_resource": diag["occupancy"]["limiting_resource"],
                "dominant_bottleneck": dominant,
                "bottleneck_shifted": shifted,
                "bottleneck_transition": transition,
                "diagnosis": diag,
            }
        )

    return {
        "schema_version": DIAGNOSIS_SCHEMA_VERSION,
        "reliability": baseline["reliability"],
        "kernel_name": baseline["kernel_name"],
        "baseline_profile_id": baseline_profile_id,
        "baseline_bottleneck": baseline_bottleneck,
        "profiles": profile_summaries,
        "bottleneck_shifts": bottleneck_shifts,
    }


def _classify_ptx_opcode_dynamic(opcode: str) -> str:
    base = opcode.split(".", 1)[0]
    if base in {"mma", "wgmma"}:
        return "tensor_mma"
    if base in {"ld", "ldu"}:
        if ".shared" in opcode:
            return "ld_shared"
        if ".global" in opcode or (
            ".param" not in opcode
            and ".local" not in opcode
            and ".const" not in opcode
        ):
            return "ld_global"
        return "other"
    if base == "st":
        if ".shared" in opcode:
            return "st_shared"
        if ".global" in opcode or (
            ".param" not in opcode and ".local" not in opcode
        ):
            return "st_global"
        return "other"
    if base in {"atom", "red"}:
        return "atomic"
    if base in {"bar", "barrier", "membar"}:
        return "barrier"
    if base in {"bra", "brx", "call"}:
        return "branch"
    if base in {"sin", "cos", "ex2", "lg2", "rcp", "sqrt", "rsqrt", "tanh"}:
        return "sfu"
    if base in {"fma", "mad", "add", "sub", "mul", "div", "rem", "sad", "min", "max"}:
        if ".bf16" in opcode:
            return "bf16"
        if ".f16" in opcode:
            return "fp16_hma"
        if ".f64" in opcode:
            return "fp64"
        if ".f32" in opcode:
            return "fp32_fma"
        if any(tok in opcode for tok in (".s32", ".u32", ".s64", ".u64", ".s16", ".u16")):
            return "int32"
    return "other"


def synthesize_unit_trip_dynamic_record(
    ptx_analysis: Mapping[str, Any],
    *,
    kernel_name: str | None = None,
    grid_blocks: int = 108,
    threads_per_block: int = 256,
) -> dict[str, Any]:
    """Synthesize a unit-trip dynamic profile record from static PTX analysis."""
    if grid_blocks <= 0:
        raise KernelAnalysisError("grid_blocks must be greater than zero")
    if threads_per_block <= 0:
        raise KernelAnalysisError("threads_per_block must be greater than zero")

    warps_per_block = math.ceil(threads_per_block / _WARP_SIZE)
    total_warps = grid_blocks * warps_per_block
    mix: dict[str, int] = {key: 0 for key in INSTRUCTION_MIX_KEYS}
    tensor_flops_total = 0
    tensor_issues = 0
    for opcode, count in (ptx_analysis.get("instruction_counts") or {}).items():
        bucket = _classify_ptx_opcode_dynamic(opcode)
        mix[bucket] += int(count) * total_warps
        if bucket == "tensor_mma":
            flops = _ptx_flops(opcode) or 4096
            tensor_flops_total += flops * int(count)
            tensor_issues += int(count)

    entries = ptx_analysis.get("entry_points") or []
    resolved_name = (
        kernel_name
        or (entries[0] if entries else "static_ptx_kernel")
    )
    geometry_eff = threads_per_block / (warps_per_block * _WARP_SIZE)
    return {
        "kernel_name": resolved_name,
        "grid_dim": [grid_blocks, 1, 1],
        "block_dim": [threads_per_block, 1, 1],
        "shared_mem_bytes": int(ptx_analysis.get("static_shared_memory_bytes", 0) or 0),
        "registers_per_thread": int(ptx_analysis.get("declared_register_count", 0) or 0),
        "device_index": 0,
        "profile_id": None,
        "instruction_mix": mix,
        "active_lane_efficiency": geometry_eff,
        "divergence_rate": max(0.0, 1.0 - geometry_eff),
        "global_transactions_per_request": 1.0,
        "smem_bank_conflict_factor": 1.0,
        "dynamic_warp_instructions": sum(mix.values()),
        "tensor_mma_flops_per_warp_issue": (
            tensor_flops_total // tensor_issues if tensor_issues > 0 else 4096
        ),
        "reliability": "Modeled (static_unit_trip)",
    }


def _parse_compare_profiles(raw: str | None) -> list[str]:
    if not raw:
        return []
    profiles = [item.strip() for item in raw.split(",") if item.strip()]
    if not profiles:
        raise KernelAnalysisError(
            "--compare-profiles must contain at least one profile ID"
        )
    return profiles


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=command_prog(__name__),
        description=(
            "Statically inspect PTX, SASS text, or CUDA source, or diagnose "
            "dynamic kernel profiles with microarchitectural bottleneck attribution "
            "and cross-architecture projection."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="Path to PTX, SASS, or CUDA source file for static analysis.",
    )
    parser.add_argument(
        "--dynamic",
        metavar="PROFILE_JSON",
        help="Path to a fakegpu.kernel_dynamic_profile.v1 JSON file for dynamic analysis.",
    )
    parser.add_argument(
        "--profile",
        help="Target GPU profile ID (e.g. a100, h100, b200).",
    )
    parser.add_argument(
        "--compare-profiles",
        metavar="PROFILES",
        help="Comma-separated GPU profile IDs for cross-architecture projection (e.g. a100,h100,b200).",
    )
    parser.add_argument("--threads-per-block", type=int, default=256)
    parser.add_argument(
        "--grid-blocks",
        type=int,
        default=108,
        help="Grid block count used when projecting static PTX with --compare-profiles.",
    )
    add_json_path_argument(parser)
    args = parser.parse_args(argv)
    try:
        if args.dynamic and args.path:
            raise KernelAnalysisError(
                "specify either a static kernel path or --dynamic, not both"
            )
        if not args.dynamic and not args.path:
            raise KernelAnalysisError(
                "a kernel path or --dynamic PROFILE_JSON is required"
            )

        compare_ids = _parse_compare_profiles(args.compare_profiles)

        if args.dynamic:
            dynamic_bundle = load_dynamic_kernel_profile(args.dynamic)
            kernels = dynamic_bundle["kernels"]
            target_profile = (
                args.profile
                or (compare_ids[0] if compare_ids else None)
                or kernels[0].get("profile_id")
            )
            if not target_profile:
                raise KernelAnalysisError(
                    "--profile is required when the dynamic profile does not specify profile_id"
                )
            diagnoses = [
                diagnose_dynamic_kernel(item, profile_id=target_profile)
                for item in kernels
            ]
            report: dict[str, Any] = {
                "schema_version": DIAGNOSIS_SCHEMA_VERSION,
                "mode": "dynamic",
                "source_path": dynamic_bundle["path"],
                "profile_id": diagnoses[0]["target_profile"]["profile_id"],
                "reliability": diagnoses[0]["reliability"],
                "kernel_count": len(diagnoses),
                "kernels": diagnoses,
            }
            if len(diagnoses) == 1:
                report["diagnosis"] = diagnoses[0]
            if compare_ids:
                comparisons = [
                    compare_kernel_across_profiles(item, compare_ids)
                    for item in kernels
                ]
                report["cross_architecture_comparison"] = comparisons
                if len(comparisons) == 1:
                    report["comparison"] = comparisons[0]

            if args.json_path:
                emit_json_report(args.json_path, report, "Dynamic kernel analysis")
            else:
                _print_dynamic_report(report)
            return 0

        report = analyze_kernel_file(
            args.path,
            profile_id=args.profile,
            threads_per_block=args.threads_per_block,
        )
        if compare_ids:
            if report["kind"] != "ptx":
                raise KernelAnalysisError(
                    "--compare-profiles on static input currently requires a .ptx file"
                )
            unit_record = synthesize_unit_trip_dynamic_record(
                report["analysis"],
                kernel_name=(
                    report["analysis"]["entry_points"][0]
                    if report["analysis"].get("entry_points")
                    else Path(report["path"]).stem
                ),
                grid_blocks=args.grid_blocks,
                threads_per_block=args.threads_per_block,
            )
            report["cross_architecture_projection"] = compare_kernel_across_profiles(
                unit_record, compare_ids
            )
        if args.json_path:
            emit_json_report(args.json_path, report, "Kernel analysis")
        else:
            _print_report(report)
        return 0
    except (OSError, ValueError) as exc:
        usage_error(parser, exc)


def _strip_comments(
    text: str,
    *,
    preserve_sass_addresses: bool = False,
) -> str:
    if not preserve_sass_addresses:
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//.*$", "", text, flags=re.MULTILINE)
    return text


def _ptx_type_bytes(type_name: str) -> int:
    match = re.search(r"(\d+)$", type_name)
    return max(1, int(match.group(1)) // 8) if match else 1


def _ptx_instruction_class(opcode: str) -> str:
    base = opcode.split(".", 1)[0]
    if base in {"ld", "ldu", "prefetch"}:
        return "load"
    if base in {"st"}:
        return "store"
    if base in {"bra", "brx", "call", "ret", "exit"}:
        return "control"
    if base in {"bar", "membar", "atom", "red"}:
        return "synchronization_or_atomic"
    if base in {"mma", "wgmma"}:
        return "tensor_core"
    if base in {
        "add",
        "sub",
        "mul",
        "mad",
        "fma",
        "div",
        "sqrt",
        "rsqrt",
        "rcp",
        "sin",
        "cos",
        "ex2",
        "lg2",
    }:
        return "arithmetic"
    if base in {"cvt", "mov", "set", "setp", "selp", "shl", "shr"}:
        return "conversion_or_data_movement"
    return "other"


def _ptx_flops(opcode: str) -> int:
    if opcode.startswith(("mma.", "wgmma.")):
        match = re.search(r"m(\d+)n(\d+)k(\d+)", opcode)
        if match:
            m, n, k = (int(value) for value in match.groups())
            return 2 * m * n * k
        return 0
    base = opcode.split(".", 1)[0]
    vector_width = 2 if ".v2." in opcode else 4 if ".v4." in opcode else 1
    if base in {"fma", "mad"}:
        return 2 * vector_width
    if base in {"add", "sub", "mul", "div", "sqrt", "rsqrt", "rcp"}:
        return vector_width
    return 0


def _sass_instruction_class(opcode: str) -> str:
    if opcode.startswith(("LD", "LDC")):
        return "load"
    if opcode.startswith("ST"):
        return "store"
    if opcode.startswith(("BRA", "BRX", "CALL", "RET", "EXIT")):
        return "control"
    if opcode.startswith(("HMMA", "IMMA", "DMMA", "MMA")):
        return "tensor_core"
    if opcode.startswith(("F", "D", "H")):
        return "arithmetic"
    return "other"


def _sass_flops(opcode: str) -> int:
    if opcode.startswith(("HMMA", "IMMA", "DMMA", "MMA")):
        return 0
    if "FMA" in opcode or "MAD" in opcode:
        return 2
    if opcode.startswith(("FADD", "FMUL", "DADD", "DMUL", "HADD", "HMUL")):
        return 1
    return 0


def _print_report(report: Mapping[str, Any]) -> None:
    analysis = report["analysis"]
    print("FakeGPU kernel static analysis")
    print(f"  kind: {report['kind']}")
    print(f"  path: {report['path']}")
    if "instruction_count" in analysis:
        print(f"  static instructions: {analysis['instruction_count']}")
        print(
            "  recognized FLOPs/static issue: "
            f"{analysis['recognized_flops_per_static_issue']}"
        )
    if report["occupancy"] is not None:
        print(
            "  occupancy upper bound: "
            f"{report['occupancy']['occupancy_upper_bound'] * 100:.1f}%"
        )
    projection = report.get("cross_architecture_projection")
    if projection is not None:
        print(
            f"  cross-architecture projection ({projection['reliability']}):"
        )
        for item in projection["profiles"]:
            print(
                f"    {item['profile_id']} ({item['architecture']}): "
                f"{item['latency_us']['expected_us']:.2f} us "
                f"({item['speedup_vs_baseline']:.2f}x) | "
                f"occ {item['achieved_occupancy'] * 100:.1f}% | "
                f"{item['dominant_bottleneck']}"
            )


def _print_dynamic_report(report: Mapping[str, Any]) -> None:
    print("FakeGPU dynamic kernel bottleneck diagnosis")
    print(f"  source: {report['source_path']}")
    print(f"  target profile: {report['profile_id']}")
    print(f"  reliability: {report['reliability']}")
    for diag in report["kernels"]:
        lat = diag["latency_us"]
        occ = diag["occupancy"]
        print(f"  kernel: {diag['kernel_name']}")
        print(f"    dominant bottleneck: {diag['dominant_bottleneck']}")
        print(
            f"    latency (lower/expected/upper): "
            f"{lat['lower_us']:.2f} / {lat['expected_us']:.2f} / {lat['upper_us']:.2f} us"
        )
        print(
            f"    occupancy: {occ['achieved_occupancy'] * 100:.1f}% "
            f"(limiting: {occ['limiting_resource']})"
        )
    comparisons = report.get("cross_architecture_comparison") or []
    for comp in comparisons:
        print(
            f"  cross-architecture comparison ({comp['kernel_name']}, "
            f"baseline={comp['baseline_profile_id']}):"
        )
        for item in comp["profiles"]:
            print(
                f"    {item['profile_id']} ({item['architecture']}): "
                f"{item['latency_us']['expected_us']:.2f} us "
                f"({item['speedup_vs_baseline']:.2f}x) | "
                f"occ {item['achieved_occupancy'] * 100:.1f}% | "
                f"{item['bottleneck_transition']}"
            )


__all__ = [
    "BOTTLENECK_CATEGORIES",
    "BOTTLENECK_COMPUTE",
    "BOTTLENECK_DIVERGENCE",
    "BOTTLENECK_HBM",
    "BOTTLENECK_OCCUPANCY",
    "BOTTLENECK_SMEM_L2",
    "DIAGNOSIS_SCHEMA_VERSION",
    "DYNAMIC_SCHEMA_VERSION",
    "INSTRUCTION_MIX_KEYS",
    "KernelAnalysisError",
    "SCHEMA_VERSION",
    "analyze_cuda_source",
    "analyze_kernel_file",
    "analyze_ptx",
    "analyze_sass",
    "compare_kernel_across_profiles",
    "diagnose_dynamic_kernel",
    "estimate_occupancy",
    "load_dynamic_kernel_profile",
    "main",
    "synthesize_unit_trip_dynamic_record",
]
