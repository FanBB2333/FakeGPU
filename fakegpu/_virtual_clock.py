"""Opt-in Virtual GPU Clock and non-intrusive performance trace generator.

Implements ``fakegpu.virtual_trace.v1`` (Section 6.1):

- Per-device, per-stream virtual nanosecond cursors ``stream_time_ns[(device, stream_id)]``
- Per-event virtual timestamps ``event_time_ns[event_id]``
- Cross-stream event barriers (``record_event`` / ``wait_event`` / ``synchronize_device``)
- Operator duration lookup via ``fakegpu.op_perf_model`` (analytical or calibrated
  microbench profile from ``FAKEGPU_MICROBENCH_PROFILE``)
- Bounded ring buffer of trace events exportable to Perfetto / Chrome Trace Event
  JSON compatible with ``fakegpu.trace_replay.replay_trace``

All timestamps and durations are explicitly marked as modeled (``[modeled-clock]``,
``modeled: true``) and never represent physical GPU wall-clock measurements.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import threading
from typing import Any
import warnings

from .microbench import load_microbench_profile, validate_microbench_profile
from .op_perf_model import (
    OpPerfModelError,
    estimate_attention_op,
    estimate_collective_op,
    estimate_gemm_op,
    estimate_memory_op,
)

SCHEMA_VERSION = "fakegpu.virtual_trace.v1"
DEFAULT_MAX_EVENTS = 100_000
DEFAULT_PROFILE_ID = "a100"

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})

# Zero-cost metadata / view operations that do not launch a GPU kernel.
_ZERO_COST_OPS = frozenset(
    {
        "view",
        "_unsafe_view",
        "reshape",
        "_reshape_alias",
        "transpose",
        "t",
        "permute",
        "detach",
        "detach_",
        "alias",
        "slice",
        "select",
        "unsqueeze",
        "unsqueeze_",
        "squeeze",
        "squeeze_",
        "expand",
        "expand_as",
        "as_strided",
        "narrow",
        "split",
        "split_with_sizes",
        "tensor_split",
        "chunk",
        "unbind",
        "flatten",
        "unflatten",
        "movedim",
        "moveaxis",
        "swapaxes",
        "swapdims",
        "diagonal",
        "view_as",
        "view_as_real",
        "view_as_complex",
        "broadcast_to",
        "__get__",
        "size",
        "dim",
        "ndimension",
        "stride",
        "storage_offset",
        "is_contiguous",
        "numel",
        "nelement",
        "element_size",
        "dtype",
        "shape",
        "device",
        "requires_grad",
        "requires_grad_",
        "grad_fn",
        "data_ptr",
        "is_cuda",
        "is_floating_point",
        "is_complex",
        "is_leaf",
        "empty",
        "empty_strided",
        "empty_like",
        "new_empty",
        "new_empty_strided",
        "untyped_storage",
        "storage",
        "record_stream",
        "share_memory_",
    }
)

_GEMM_OPS = frozenset(
    {
        "linear",
        "mm",
        "matmul",
        "addmm",
        "bmm",
        "baddbmm",
        "mv",
        "addmv",
        "_scaled_mm",
    }
)

_ATTENTION_OPS = frozenset(
    {
        "scaled_dot_product_attention",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_attention_math",
    }
)

_CONV_OPS = frozenset({"conv1d", "conv2d", "conv3d", "convolution", "_convolution"})

_COLLECTIVE_OP_ALIASES: dict[str, str] = {
    "all_reduce": "all_reduce",
    "allreduce": "all_reduce",
    "all_gather": "all_gather",
    "allgather": "all_gather",
    "all_gather_into_tensor": "all_gather",
    "_all_gather_base": "all_gather",
    "reduce_scatter": "reduce_scatter",
    "reducescatter": "reduce_scatter",
    "reduce_scatter_tensor": "reduce_scatter",
    "_reduce_scatter_base": "reduce_scatter",
    "all_to_all": "all_to_all",
    "alltoall": "all_to_all",
    "all_to_all_single": "all_to_all",
    "broadcast": "broadcast",
}

_DTYPE_FALLBACK_CHAIN: dict[str, tuple[str, ...]] = {
    "fp4": ("fp4", "fp8", "bf16", "fp16", "fp32"),
    "fp8": ("fp8", "bf16", "fp16", "fp32"),
    "bf16": ("bf16", "fp16", "fp32"),
    "fp16": ("fp16", "bf16", "fp32"),
    "tf32": ("tf32", "fp32"),
    "fp32": ("fp32", "fp16"),
    "fp64": ("fp64", "fp32"),
    "int8": ("int8", "fp16", "fp32"),
    "int4": ("int4", "int8", "fp16", "fp32"),
}


def is_virtual_clock_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when the opt-in virtual GPU clock is enabled via environment."""
    source = os.environ if env is None else env
    raw_flag = str(source.get("FAKEGPU_VIRTUAL_CLOCK", "")).strip().lower()
    if raw_flag in _TRUTHY_VALUES:
        return True
    trace_path = str(source.get("FAKEGPU_PERF_TRACE", "")).strip()
    return bool(trace_path)


def configured_perf_trace_path(env: Mapping[str, str] | None = None) -> Path | None:
    """Return the configured ``FAKEGPU_PERF_TRACE`` output path, if any."""
    source = os.environ if env is None else env
    raw = str(source.get("FAKEGPU_PERF_TRACE", "")).strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def load_configured_microbench(
    env: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Load an optional microbench profile from ``FAKEGPU_MICROBENCH_PROFILE``."""
    source = os.environ if env is None else env
    raw = str(source.get("FAKEGPU_MICROBENCH_PROFILE", "")).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    try:
        return load_microbench_profile(path)
    except (OSError, ValueError) as exc:
        warnings.warn(
            f"fakegpu._virtual_clock: ignoring invalid FAKEGPU_MICROBENCH_PROFILE "
            f"({path}): {exc}",
            stacklevel=2,
        )
        return None


def _normalize_func_name(func_or_name: Any) -> str:
    """Extract the canonical short operator name from a torch callable or string."""
    if isinstance(func_or_name, str):
        raw = func_or_name.strip()
    else:
        raw = getattr(func_or_name, "__name__", None) or str(func_or_name)
    if not raw:
        return "unknown"
    # Strip leading module / namespace prefixes (e.g. "aten::addmm", "aten.mm.default")
    if "::" in raw:
        raw = raw.split("::")[-1]
    if raw.startswith("aten."):
        raw = raw[len("aten.") :]
    # Strip ATen overload suffix such as ".default", ".Tensor", ".Scalar", ".out"
    if "." in raw:
        parts = raw.split(".")
        # Pick last meaningful segment unless it looks like an ATen overload
        if len(parts) >= 2 and parts[-1] in {
            "default",
            "Tensor",
            "Scalar",
            "out",
            "int",
            "dim",
            "Dimname",
            "MemoryFormat",
            "dtype",
            "other",
            "self",
            "start",
            "vec",
            "matrix",
            "Tensor_out",
            "Scalar_out",
        }:
            raw = parts[-2]
        else:
            raw = parts[-1]
    return raw


def _is_tensor_like(obj: Any) -> bool:
    return (
        hasattr(obj, "shape")
        and hasattr(obj, "numel")
        and hasattr(obj, "element_size")
        and hasattr(obj, "dtype")
        and callable(obj.numel)
        and callable(obj.element_size)
    )


def _unwrap_raw_tensor(obj: Any) -> Any:
    raw = getattr(obj, "raw_data", None)
    if raw is not None and _is_tensor_like(raw):
        return raw
    return obj


def _collect_tensors(obj: Any, out: list[Any]) -> None:
    if obj is None or isinstance(obj, (int, float, bool, str, bytes)):
        return
    if _is_tensor_like(obj):
        out.append(_unwrap_raw_tensor(obj))
        return
    if isinstance(obj, (tuple, list)):
        for item in obj:
            _collect_tensors(item, out)
    elif isinstance(obj, Mapping):
        for item in obj.values():
            _collect_tensors(item, out)


def _tensor_nbytes(tensor: Any) -> int:
    try:
        return max(0, int(tensor.numel()) * int(tensor.element_size()))
    except Exception:
        return 0


def _tensor_shape(tensor: Any) -> tuple[int, ...]:
    try:
        return tuple(int(d) for d in tensor.shape)
    except Exception:
        return ()


def _normalize_torch_dtype(dtype: Any) -> str:
    text = str(dtype or "fp32").strip().lower()
    if text.startswith("torch."):
        text = text[len("torch.") :]
    mapping = {
        "bfloat16": "bf16",
        "bf16": "bf16",
        "float16": "fp16",
        "half": "fp16",
        "fp16": "fp16",
        "float32": "fp32",
        "float": "fp32",
        "fp32": "fp32",
        "float64": "fp64",
        "double": "fp64",
        "fp64": "fp64",
        "tf32": "tf32",
        "float8_e4m3fn": "fp8",
        "float8_e5m2": "fp8",
        "float8": "fp8",
        "fp8": "fp8",
        "float4": "fp4",
        "fp4": "fp4",
        "int8": "int8",
        "qint8": "int8",
        "uint8": "int8",
        "int4": "int4",
    }
    return mapping.get(text, "fp32")


def _infer_dtype(tensors: Sequence[Any], kwargs: Mapping[str, Any]) -> str:
    if "dtype" in kwargs and kwargs["dtype"] is not None:
        return _normalize_torch_dtype(kwargs["dtype"])
    for tensor in tensors:
        dtype = getattr(tensor, "dtype", None)
        if dtype is not None:
            return _normalize_torch_dtype(dtype)
    return "fp32"


def _extract_gemm_params(
    op_name: str,
    input_tensors: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> tuple[int, int, int, int] | None:
    """Return ``(m, n, k, batch)`` for GEMM-like ops, or ``None`` if not extractable."""
    if op_name == "linear":
        if len(input_tensors) < 2:
            return None
        x_shape = _tensor_shape(input_tensors[0])
        w_shape = _tensor_shape(input_tensors[1])
        if not x_shape or len(w_shape) < 2:
            return None
        k = x_shape[-1]
        m = math.prod(x_shape[:-1]) if len(x_shape) > 1 else 1
        n = w_shape[0]
        if m > 0 and n > 0 and k > 0:
            return (m, n, k, 1)
        return None

    if op_name in {"addmm", "baddbmm"}:
        if len(input_tensors) < 3:
            return None
        a_shape = _tensor_shape(input_tensors[1])
        b_shape = _tensor_shape(input_tensors[2])
        if op_name == "baddbmm" and len(a_shape) == 3 and len(b_shape) == 3:
            batch, m, k = a_shape
            n = b_shape[2]
            if batch > 0 and m > 0 and n > 0 and k > 0:
                return (m, n, k, batch)
        if len(a_shape) == 2 and len(b_shape) == 2:
            m, k = a_shape
            n = b_shape[1]
            if m > 0 and n > 0 and k > 0:
                return (m, n, k, 1)
        return None

    if op_name in {"mm", "_scaled_mm"}:
        if len(input_tensors) < 2:
            return None
        a_shape = _tensor_shape(input_tensors[0])
        b_shape = _tensor_shape(input_tensors[1])
        if len(a_shape) == 2 and len(b_shape) == 2:
            m, k = a_shape
            n = b_shape[1]
            if m > 0 and n > 0 and k > 0:
                return (m, n, k, 1)
        return None

    if op_name == "bmm":
        if len(input_tensors) < 2:
            return None
        a_shape = _tensor_shape(input_tensors[0])
        b_shape = _tensor_shape(input_tensors[1])
        if len(a_shape) == 3 and len(b_shape) == 3:
            batch, m, k = a_shape
            n = b_shape[2]
            if batch > 0 and m > 0 and n > 0 and k > 0:
                return (m, n, k, batch)
        return None

    if op_name in {"mv", "addmv"}:
        offset = 1 if op_name == "addmv" else 0
        if len(input_tensors) < offset + 2:
            return None
        a_shape = _tensor_shape(input_tensors[offset])
        if len(a_shape) == 2 and a_shape[0] > 0 and a_shape[1] > 0:
            return (a_shape[0], 1, a_shape[1], 1)
        return None

    if op_name == "matmul":
        if len(input_tensors) < 2:
            return None
        a_shape = _tensor_shape(input_tensors[0])
        b_shape = _tensor_shape(input_tensors[1])
        if not a_shape or not b_shape:
            return None
        if len(a_shape) == 1 and len(b_shape) == 1:
            k = a_shape[0]
            return (1, 1, k, 1) if k > 0 else None
        if len(a_shape) == 2 and len(b_shape) == 2:
            m, k = a_shape
            n = b_shape[1]
            return (m, n, k, 1) if (m > 0 and n > 0 and k > 0) else None
        if len(a_shape) >= 2 and len(b_shape) == 1:
            batch = math.prod(a_shape[:-2]) if len(a_shape) > 2 else 1
            m, k = a_shape[-2], a_shape[-1]
            return (m, 1, k, batch) if (batch > 0 and m > 0 and k > 0) else None
        if len(a_shape) == 1 and len(b_shape) >= 2:
            batch = math.prod(b_shape[:-2]) if len(b_shape) > 2 else 1
            k, n = b_shape[-2], b_shape[-1]
            return (1, n, k, batch) if (batch > 0 and n > 0 and k > 0) else None
        # General batched matmul with broadcasting on leading dimensions
        a_batch = a_shape[:-2]
        b_batch = b_shape[:-2]
        max_len = max(len(a_batch), len(b_batch))
        a_pad = (1,) * (max_len - len(a_batch)) + a_batch
        b_pad = (1,) * (max_len - len(b_batch)) + b_batch
        batch = 1
        for da, db in zip(a_pad, b_pad):
            batch *= max(da, db)
        m, k = a_shape[-2], a_shape[-1]
        n = b_shape[-1]
        if batch > 0 and m > 0 and n > 0 and k > 0:
            return (m, n, k, batch)
        return None

    return None


def _extract_conv_gemm_params(
    input_tensors: Sequence[Any],
    output_tensors: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> tuple[int, int, int, int] | None:
    """Convert a Conv1D/2D/3D invocation into implicit GEMM ``(m, n, k, batch)``."""
    if len(input_tensors) < 2 or not output_tensors:
        return None
    w_shape = _tensor_shape(input_tensors[1])
    out_shape = _tensor_shape(output_tensors[0])
    if len(w_shape) < 3 or len(out_shape) < 3:
        return None
    groups = int(kwargs.get("groups", 1) or 1)
    groups = max(1, groups)
    c_out = w_shape[0]
    k = math.prod(w_shape[1:])
    batch_size = out_shape[0]
    spatial_out = math.prod(out_shape[2:])
    m = batch_size * spatial_out
    n = max(1, c_out // groups)
    if m > 0 and n > 0 and k > 0:
        return (m, n, k, groups)
    return None


def _extract_attention_params(
    input_tensors: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> dict[str, Any] | None:
    if len(input_tensors) < 3:
        return None
    q_shape = _tensor_shape(input_tensors[0])
    k_shape = _tensor_shape(input_tensors[1])
    if len(q_shape) == 4 and len(k_shape) == 4:
        batch, num_heads, seq_q, head_dim = q_shape
        num_kv_heads = k_shape[1]
        seq_kv = k_shape[2]
    elif len(q_shape) == 3 and len(k_shape) == 3:
        batch = 1
        num_heads, seq_q, head_dim = q_shape
        num_kv_heads = k_shape[0]
        seq_kv = k_shape[1]
    else:
        return None
    if min(batch, num_heads, num_kv_heads, seq_q, seq_kv, head_dim) <= 0:
        return None
    num_kv_heads = min(num_kv_heads, num_heads)
    if num_kv_heads == num_heads:
        layout = "mha"
    elif num_kv_heads == 1:
        layout = "mqa"
    else:
        layout = "gqa"
    phase = "decode" if (seq_q == 1 and seq_kv > 1) else "prefill"
    causal = bool(kwargs.get("is_causal", False))
    return {
        "phase": phase,
        "batch": batch,
        "seq_q": seq_q,
        "seq_kv": seq_kv,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "layout": layout,
        "causal": causal,
    }


def _estimate_gemm_with_fallback(
    profile_id: str,
    *,
    m: int,
    n: int,
    k: int,
    batch: int,
    dtype: str,
    microbench: Mapping[str, Any] | None,
    cudagraph: bool,
) -> dict[str, Any]:
    candidates = _DTYPE_FALLBACK_CHAIN.get(dtype, (dtype, "fp32"))
    last_exc: Exception | None = None
    for cand in candidates:
        try:
            return estimate_gemm_op(
                profile_id,
                m=m,
                n=n,
                k=k,
                batch=batch,
                dtype=cand,
                microbench=microbench,
                cudagraph=cudagraph,
            )
        except OpPerfModelError as exc:
            last_exc = exc
            continue
    assert last_exc is not None
    raise last_exc


def _estimate_attention_with_fallback(
    profile_id: str,
    *,
    params: Mapping[str, Any],
    dtype: str,
    microbench: Mapping[str, Any] | None,
    cudagraph: bool,
) -> dict[str, Any]:
    candidates = _DTYPE_FALLBACK_CHAIN.get(dtype, (dtype, "fp32"))
    last_exc: Exception | None = None
    for cand in candidates:
        try:
            return estimate_attention_op(
                profile_id,
                phase=params["phase"],
                batch=params["batch"],
                seq_q=params["seq_q"],
                seq_kv=params["seq_kv"],
                num_heads=params["num_heads"],
                num_kv_heads=params["num_kv_heads"],
                head_dim=params["head_dim"],
                dtype=cand,
                layout=params["layout"],
                causal=params["causal"],
                microbench=microbench,
                cudagraph=cudagraph,
            )
        except OpPerfModelError as exc:
            last_exc = exc
            continue
    assert last_exc is not None
    raise last_exc


def _infer_world_size(kwargs: Mapping[str, Any]) -> int:
    explicit = kwargs.get("world_size")
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit > 0:
        return int(explicit)
    group = kwargs.get("group")
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return max(1, int(dist.get_world_size(group=group)))
    except Exception:
        pass
    env_ws = os.environ.get("WORLD_SIZE", "").strip()
    if env_ws.isdigit() and int(env_ws) > 0:
        return int(env_ws)
    return 2


def estimate_aten_op_duration_ns(
    profile_id: str,
    func_name: Any,
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
    result: Any = None,
    microbench: Mapping[str, Any] | None = None,
    *,
    cudagraph: bool = False,
) -> tuple[int, str, dict[str, Any]]:
    """Estimate modeled GPU execution duration in nanoseconds for a PyTorch op.

    Returns ``(duration_ns, category, op_args)``. Zero-cost view/metadata ops
    return ``(0, "skip", {})``.
    """
    call_kwargs = kwargs or {}
    op_name = _normalize_func_name(func_name)
    op_lower = op_name.lower()

    if op_name in _ZERO_COST_OPS or op_lower in _ZERO_COST_OPS:
        return (0, "skip", {})

    input_tensors: list[Any] = []
    _collect_tensors(args, input_tensors)
    _collect_tensors(call_kwargs, input_tensors)

    if op_lower == "contiguous":
        if input_tensors:
            first = input_tensors[0]
            try:
                if bool(first.is_contiguous()):
                    return (0, "skip", {})
            except Exception:
                pass
        else:
            return (0, "skip", {})

    output_tensors: list[Any] = []
    _collect_tensors(result, output_tensors)

    # 1. Collective communication ops
    coll_op = _COLLECTIVE_OP_ALIASES.get(op_lower)
    if coll_op is not None:
        payload_bytes = call_kwargs.get("payload_bytes")
        if not isinstance(payload_bytes, int) or payload_bytes <= 0:
            payload_bytes = sum(_tensor_nbytes(t) for t in input_tensors)
            if payload_bytes <= 0:
                payload_bytes = sum(_tensor_nbytes(t) for t in output_tensors)
        world_size = _infer_world_size(call_kwargs)
        if payload_bytes <= 0:
            return (0, "skip", {})
        est = estimate_collective_op(
            op=coll_op,
            payload_bytes=int(payload_bytes),
            world_size=int(world_size),
            microbench=microbench,
        )
        duration_ns = max(1, int(round(float(est["estimated_time_us"]) * 1000.0)))
        return (
            duration_ns,
            "communication",
            {
                "op_type": "collective",
                "collective_op": coll_op,
                "bytes": int(payload_bytes),
                "world_size": int(world_size),
                "estimation_mode": est["estimation_mode"],
                "reliability": est["reliability_label"],
            },
        )

    dtype = _infer_dtype(input_tensors or output_tensors, call_kwargs)

    # 2. Scaled dot-product attention
    if op_lower in _ATTENTION_OPS:
        attn_params = _extract_attention_params(input_tensors, call_kwargs)
        if attn_params is not None:
            try:
                est = _estimate_attention_with_fallback(
                    profile_id,
                    params=attn_params,
                    dtype=dtype,
                    microbench=microbench,
                    cudagraph=cudagraph,
                )
                duration_ns = max(
                    1, int(round(float(est["estimated_time_us"]) * 1000.0))
                )
                return (
                    duration_ns,
                    "compute",
                    {
                        "op_type": "attention",
                        "phase": attn_params["phase"],
                        "batch": attn_params["batch"],
                        "seq_q": attn_params["seq_q"],
                        "seq_kv": attn_params["seq_kv"],
                        "num_heads": attn_params["num_heads"],
                        "num_kv_heads": attn_params["num_kv_heads"],
                        "head_dim": attn_params["head_dim"],
                        "dtype": est["metrics"]["dtype"],
                        "flops": est["metrics"]["flops"],
                        "bytes": est["metrics"]["hbm_bytes"],
                        "bottleneck": est["bottleneck"],
                        "reliability": est["reliability_label"],
                    },
                )
            except OpPerfModelError:
                pass

    # 3. GEMM / Linear / Matmul / BMM / Addmm / Conv (implicit GEMM)
    gemm_dims: tuple[int, int, int, int] | None = None
    if op_lower in _GEMM_OPS:
        gemm_dims = _extract_gemm_params(op_lower, input_tensors, call_kwargs)
    elif op_lower in _CONV_OPS:
        gemm_dims = _extract_conv_gemm_params(
            input_tensors, output_tensors, call_kwargs
        )

    if gemm_dims is not None:
        m, n, k, batch = gemm_dims
        try:
            est = _estimate_gemm_with_fallback(
                profile_id,
                m=m,
                n=n,
                k=k,
                batch=batch,
                dtype=dtype,
                microbench=microbench,
                cudagraph=cudagraph,
            )
            duration_ns = max(
                1, int(round(float(est["estimated_time_us"]) * 1000.0))
            )
            return (
                duration_ns,
                "compute",
                {
                    "op_type": "gemm",
                    "m": m,
                    "n": n,
                    "k": k,
                    "batch": batch,
                    "dtype": est["metrics"]["dtype"],
                    "flops": est["metrics"]["flops"],
                    "bytes": est["metrics"]["total_bytes"],
                    "bottleneck": est["bottleneck"],
                    "reliability": est["reliability_label"],
                },
            )
        except OpPerfModelError:
            pass

    # 4. Memory-bound / elementwise / norm / softmax / activation / copy ops
    input_bytes = sum(_tensor_nbytes(t) for t in input_tensors)
    output_bytes = sum(_tensor_nbytes(t) for t in output_tensors)
    if input_bytes + output_bytes <= 0:
        return (0, "skip", {})

    # Estimate simple FLOPs proxy for elementwise/norm ops (1 FLOP per output element)
    out_numel = 0
    for t in output_tensors:
        try:
            out_numel += max(0, int(t.numel()))
        except Exception:
            pass
    try:
        est = estimate_memory_op(
            profile_id,
            ops=[op_name],
            total_input_bytes=input_bytes,
            total_output_bytes=output_bytes,
            flops=out_numel,
            dtype=dtype,
            microbench=microbench,
            cudagraph=cudagraph,
        )
    except OpPerfModelError:
        est = estimate_memory_op(
            profile_id,
            ops=[op_name],
            total_input_bytes=input_bytes,
            total_output_bytes=output_bytes,
            flops=out_numel,
            dtype="fp32",
            microbench=microbench,
            cudagraph=cudagraph,
        )

    duration_ns = max(1, int(round(float(est["estimated_time_us"]) * 1000.0)))
    return (
        duration_ns,
        "compute",
        {
            "op_type": "memory",
            "dtype": est["metrics"]["dtype"],
            "bytes": est["metrics"]["effective_hbm_bytes"],
            "bottleneck": est["bottleneck"],
            "reliability": est["reliability_label"],
        },
    )


def _merge_interval(
    intervals: list[tuple[int, int]], start_ns: int, end_ns: int
) -> None:
    """Insert ``[start_ns, end_ns]`` into a sorted disjoint interval list."""
    if end_ns <= start_ns:
        return
    if not intervals or start_ns > intervals[-1][1]:
        intervals.append((start_ns, end_ns))
        return
    if start_ns >= intervals[-1][0]:
        intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end_ns))
        return
    # General merge (rare: out-of-order concurrent stream writes)
    merged: list[tuple[int, int]] = []
    inserted = False
    for s, e in intervals:
        if not inserted and start_ns < s:
            if merged and start_ns <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end_ns))
            else:
                merged.append((start_ns, end_ns))
            inserted = True
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    if not inserted:
        if merged and start_ns <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_ns))
        else:
            merged.append((start_ns, end_ns))
    intervals[:] = merged


class _DeviceAccumulator:
    __slots__ = (
        "op_count",
        "compute_ns",
        "communication_ns",
        "overhead_ns",
        "wait_ns",
        "busy_intervals",
    )

    def __init__(self) -> None:
        self.op_count = 0
        self.compute_ns = 0
        self.communication_ns = 0
        self.overhead_ns = 0
        self.wait_ns = 0
        self.busy_intervals: list[tuple[int, int]] = []

    def busy_ns(self) -> int:
        return sum(end - start for start, end in self.busy_intervals)


class VirtualGPUClock:
    """Thread-safe virtual GPU timeline clock with per-device/per-stream cursors."""

    def __init__(
        self,
        *,
        device_profiles: Sequence[Mapping[str, Any] | str] | None = None,
        default_profile: str = DEFAULT_PROFILE_ID,
        microbench: Mapping[str, Any] | None = None,
        max_events: int = DEFAULT_MAX_EVENTS,
        rank: int | None = None,
    ) -> None:
        if max_events < 0:
            raise ValueError("max_events must be non-negative")
        self._lock = threading.RLock()
        self._max_events = int(max_events)
        self._default_profile = str(default_profile or DEFAULT_PROFILE_ID).strip().lower()
        self._device_profiles: list[str] = []
        if device_profiles:
            for item in device_profiles:
                if isinstance(item, Mapping):
                    pid = str(item.get("profile_id") or self._default_profile).strip().lower()
                else:
                    pid = str(item or self._default_profile).strip().lower()
                self._device_profiles.append(pid or self._default_profile)

        self._microbench: dict[str, Any] | None = None
        if microbench is not None:
            self._microbench = validate_microbench_profile(microbench)

        self._rank = rank
        self.stream_time_ns: dict[tuple[int, int], int] = {}
        self.event_time_ns: dict[int, int] = {}
        self._event_device: dict[int, int] = {}
        self._events: deque[dict[str, Any]] = deque(
            maxlen=self._max_events if self._max_events > 0 else 0
        )
        self._dropped_events = 0
        self._device_stats: dict[int, _DeviceAccumulator] = {}

    @property
    def max_events(self) -> int:
        return self._max_events

    @property
    def reliability(self) -> str:
        if self._microbench is not None:
            mode = self._microbench.get("provenance", {}).get("calibration_mode")
            if mode == "measured_cuda":
                mb_profile = self._microbench.get("hardware_identity", {}).get(
                    "target_profile"
                )
                if not self._device_profiles or all(
                    p == mb_profile for p in self._device_profiles
                ):
                    return "Calibrated (microbench)"
        return "Modeled (virtual_clock)"

    def profile_for_device(self, device: int) -> str:
        idx = int(device)
        if 0 <= idx < len(self._device_profiles):
            return self._device_profiles[idx]
        return self._default_profile

    def _stats_for(self, device: int) -> _DeviceAccumulator:
        acc = self._device_stats.get(device)
        if acc is None:
            acc = _DeviceAccumulator()
            self._device_stats[device] = acc
        return acc

    def _append_event(self, event: dict[str, Any]) -> None:
        if self._max_events == 0:
            self._dropped_events += 1
            return
        if len(self._events) >= self._max_events:
            self._dropped_events += 1
        self._events.append(event)

    def stream_now_ns(self, device: int, stream_id: int = 0) -> int:
        with self._lock:
            return self.stream_time_ns.get((int(device), int(stream_id)), 0)

    def record_op(
        self,
        device: int,
        stream_id: int,
        *,
        name: str,
        category: str = "compute",
        duration_ns: int,
        args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Advance ``stream_time_ns[(device, stream_id)]`` and append a trace event."""
        dev = int(device)
        sid = int(stream_id)
        dur = max(0, int(duration_ns))
        cat = str(category or "compute").strip().lower()
        event_args = dict(args) if args else {}
        event_args.setdefault("device", dev)
        event_args.setdefault("rank", self._rank if self._rank is not None else dev)
        event_args.setdefault("stream", str(sid))
        event_args.setdefault("profile_id", self.profile_for_device(dev))
        event_args["modeled"] = True

        with self._lock:
            key = (dev, sid)
            start_ns = self.stream_time_ns.get(key, 0)
            end_ns = start_ns + dur
            self.stream_time_ns[key] = end_ns

            acc = self._stats_for(dev)
            acc.op_count += 1
            if cat == "communication":
                acc.communication_ns += dur
            elif cat in {"overhead", "launch", "host"}:
                acc.overhead_ns += dur
            elif cat in {"wait", "sync"}:
                acc.wait_ns += dur
            else:
                acc.compute_ns += dur

            if dur > 0 and cat not in {"wait", "sync"}:
                _merge_interval(acc.busy_intervals, start_ns, end_ns)

            record = {
                "name": str(name),
                "category": cat,
                "device": dev,
                "stream_id": sid,
                "start_ns": start_ns,
                "duration_ns": dur,
                "args": event_args,
            }
            self._append_event(record)
            return record

    def record_event(self, event_id: int, device: int, stream_id: int = 0) -> int:
        """Snapshot the current virtual cursor of ``(device, stream_id)`` into ``event_id``."""
        ev_id = int(event_id)
        dev = int(device)
        sid = int(stream_id)
        with self._lock:
            key = (dev, sid)
            ts_ns = self.stream_time_ns.get(key, 0)
            self.stream_time_ns.setdefault(key, ts_ns)
            self.event_time_ns[ev_id] = ts_ns
            self._event_device[ev_id] = dev
            self._stats_for(dev)
            self._append_event(
                {
                    "name": "cudaEventRecord",
                    "category": "wait",
                    "device": dev,
                    "stream_id": sid,
                    "start_ns": ts_ns,
                    "duration_ns": 0,
                    "args": {
                        "device": dev,
                        "rank": self._rank if self._rank is not None else dev,
                        "stream": str(sid),
                        "event_id": str(ev_id),
                        "record_event_id": str(ev_id),
                        "profile_id": self.profile_for_device(dev),
                        "modeled": True,
                    },
                }
            )
            return ts_ns

    def wait_event(self, event_id: int, device: int, stream_id: int = 0) -> int:
        """Advance ``(device, stream_id)`` to at least ``event_time_ns[event_id]``."""
        ev_id = int(event_id)
        dev = int(device)
        sid = int(stream_id)
        with self._lock:
            key = (dev, sid)
            cur_ns = self.stream_time_ns.get(key, 0)
            ev_ns = self.event_time_ns.get(ev_id, 0)
            new_ns = max(cur_ns, ev_ns)
            wait_ns = new_ns - cur_ns
            self.stream_time_ns[key] = new_ns
            acc = self._stats_for(dev)
            acc.wait_ns += wait_ns
            self._append_event(
                {
                    "name": "cudaStreamWaitEvent",
                    "category": "wait",
                    "device": dev,
                    "stream_id": sid,
                    "start_ns": new_ns,
                    "duration_ns": 0,
                    "args": {
                        "device": dev,
                        "rank": self._rank if self._rank is not None else dev,
                        "stream": str(sid),
                        "event_id": str(ev_id),
                        "wait_event_id": str(ev_id),
                        "wait_ns": wait_ns,
                        "profile_id": self.profile_for_device(dev),
                        "modeled": True,
                    },
                }
            )
            return new_ns

    def wait_stream(
        self,
        device: int,
        stream_id: int,
        src_device: int,
        src_stream_id: int,
    ) -> int:
        """Advance ``(device, stream_id)`` to at least ``(src_device, src_stream_id)``."""
        dev = int(device)
        sid = int(stream_id)
        sdev = int(src_device)
        ssid = int(src_stream_id)
        with self._lock:
            cur_ns = self.stream_time_ns.get((dev, sid), 0)
            src_ns = self.stream_time_ns.get((sdev, ssid), 0)
            new_ns = max(cur_ns, src_ns)
            wait_ns = new_ns - cur_ns
            self.stream_time_ns[(dev, sid)] = new_ns
            acc = self._stats_for(dev)
            acc.wait_ns += wait_ns
            self._append_event(
                {
                    "name": "cudaStreamWaitEvent",
                    "category": "wait",
                    "device": dev,
                    "stream_id": sid,
                    "start_ns": new_ns,
                    "duration_ns": 0,
                    "args": {
                        "device": dev,
                        "rank": self._rank if self._rank is not None else dev,
                        "stream": str(sid),
                        "src_device": sdev,
                        "src_stream": str(ssid),
                        "wait_ns": wait_ns,
                        "profile_id": self.profile_for_device(dev),
                        "modeled": True,
                    },
                }
            )
            return new_ns

    def synchronize_stream(self, device: int, stream_id: int = 0) -> int:
        """Return the virtual completion timestamp of ``(device, stream_id)``."""
        with self._lock:
            return self.stream_time_ns.get((int(device), int(stream_id)), 0)

    def synchronize_device(self, device: int) -> int:
        """Align all streams on ``device`` to ``max(stream_time_ns on device)``."""
        dev = int(device)
        with self._lock:
            device_keys = [k for k in self.stream_time_ns if k[0] == dev]
            if not device_keys:
                return 0
            max_ns = max(self.stream_time_ns[k] for k in device_keys)
            acc = self._stats_for(dev)
            for key in device_keys:
                cur_ns = self.stream_time_ns[key]
                if cur_ns < max_ns:
                    acc.wait_ns += max_ns - cur_ns
                    self.stream_time_ns[key] = max_ns
            self._append_event(
                {
                    "name": "device_sync_barrier",
                    "category": "wait",
                    "device": dev,
                    "stream_id": 0,
                    "start_ns": max_ns,
                    "duration_ns": 0,
                    "args": {
                        "device": dev,
                        "rank": self._rank if self._rank is not None else dev,
                        "stream": "0",
                        "profile_id": self.profile_for_device(dev),
                        "modeled": True,
                    },
                }
            )
            return max_ns

    def elapsed_ms(self, start_event_id: int, end_event_id: int) -> float:
        """Return modeled elapsed milliseconds between two recorded events."""
        with self._lock:
            start_ns = self.event_time_ns.get(int(start_event_id), 0)
            end_ns = self.event_time_ns.get(int(end_event_id), 0)
            return (end_ns - start_ns) / 1e6

    def record_aten_op(
        self,
        device: int,
        stream_id: int,
        func: Any,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        result: Any = None,
        *,
        cudagraph: bool = False,
    ) -> dict[str, Any] | None:
        """Estimate and record a PyTorch ATen/functional op on ``(device, stream_id)``."""
        dev = int(device)
        profile_id = self.profile_for_device(dev)
        duration_ns, category, op_args = estimate_aten_op_duration_ns(
            profile_id,
            func,
            args,
            kwargs,
            result,
            microbench=self._microbench,
            cudagraph=cudagraph,
        )
        if duration_ns <= 0 or category == "skip":
            return None
        op_name = _normalize_func_name(func)
        return self.record_op(
            dev,
            int(stream_id),
            name=op_name,
            category=category,
            duration_ns=duration_ns,
            args=op_args,
        )

    def reset(self) -> None:
        with self._lock:
            self.stream_time_ns.clear()
            self.event_time_ns.clear()
            self._event_device.clear()
            self._events.clear()
            self._dropped_events = 0
            self._device_stats.clear()

    def summary(self) -> dict[str, Any]:
        """Return per-device and aggregate modeled virtual-clock metrics."""
        with self._lock:
            devices_seen = sorted(
                set(self._device_stats.keys())
                | {dev for dev, _ in self.stream_time_ns.keys()}
            )
            device_rows: list[dict[str, Any]] = []
            max_makespan_ns = 0
            total_compute_ns = 0
            total_comm_ns = 0
            total_overhead_ns = 0
            total_wait_ns = 0
            total_ops = 0

            for dev in devices_seen:
                acc = self._device_stats.get(dev) or _DeviceAccumulator()
                stream_times = [
                    t for (d, _), t in self.stream_time_ns.items() if d == dev
                ]
                makespan_ns = max(stream_times, default=0)
                busy_ns = min(makespan_ns, acc.busy_ns()) if makespan_ns > 0 else 0
                util = (busy_ns / makespan_ns) if makespan_ns > 0 else 0.0

                max_makespan_ns = max(max_makespan_ns, makespan_ns)
                total_compute_ns += acc.compute_ns
                total_comm_ns += acc.communication_ns
                total_overhead_ns += acc.overhead_ns
                total_wait_ns += acc.wait_ns
                total_ops += acc.op_count

                device_rows.append(
                    {
                        "device": dev,
                        "profile_id": self.profile_for_device(dev),
                        "total_virtual_ms": round(makespan_ns / 1e6, 6),
                        "makespan_ns": makespan_ns,
                        "compute_ms": round(acc.compute_ns / 1e6, 6),
                        "communication_ms": round(acc.communication_ns / 1e6, 6),
                        "overhead_ms": round(acc.overhead_ns / 1e6, 6),
                        "wait_ms": round(acc.wait_ns / 1e6, 6),
                        "busy_ns": busy_ns,
                        "op_count": acc.op_count,
                        "stream_count": len(stream_times),
                        "modeled_utilization": round(util, 6),
                    }
                )

            return {
                "schema_version": SCHEMA_VERSION,
                "modeled": True,
                "tag": "[modeled-clock]",
                "reliability": self.reliability,
                "total_virtual_ms": round(max_makespan_ns / 1e6, 6),
                "compute_ms": round(total_compute_ns / 1e6, 6),
                "communication_ms": round(total_comm_ns / 1e6, 6),
                "overhead_ms": round(total_overhead_ns / 1e6, 6),
                "wait_ms": round(total_wait_ns / 1e6, 6),
                "op_count": total_ops,
                "recorded_events": len(self._events),
                "dropped_events": self._dropped_events,
                "devices": device_rows,
            }

    def to_chrome_trace(self) -> dict[str, Any]:
        """Build a Perfetto / Chrome Trace Event JSON payload."""
        with self._lock:
            snap_summary = self.summary()
            chrome_events: list[dict[str, Any]] = []
            for ev in self._events:
                chrome_events.append(
                    {
                        "name": ev["name"],
                        "cat": ev["category"],
                        "ph": "X",
                        "ts": round(ev["start_ns"] / 1000.0, 4),
                        "dur": round(ev["duration_ns"] / 1000.0, 4),
                        "pid": ev["device"],
                        "tid": ev["stream_id"],
                        "args": dict(ev["args"]),
                    }
                )
            return {
                "schema_version": SCHEMA_VERSION,
                "modeled": True,
                "reliability": self.reliability,
                "displayTimeUnit": "ms",
                "summary": snap_summary,
                "traceEvents": chrome_events,
            }

    def export_chrome_trace(self, path: str | Path) -> Path:
        """Write Perfetto / Chrome Trace Event JSON to ``path`` and return it."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_chrome_trace()
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp_path.write_text(
            json.dumps(payload, indent=2, sort_keys=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, target)
        return target

    def format_summary_line(self, trace_path: Path | str | None = None) -> str:
        """Format a single-line ``[modeled-clock]`` stderr summary."""
        return format_virtual_clock_summary(self.summary(), trace_path=trace_path)


def format_virtual_clock_summary(
    summary: Mapping[str, Any],
    *,
    trace_path: Path | str | None = None,
) -> str:
    """Format a concise ``[modeled-clock]`` summary line from a summary dict."""
    total_ms = float(summary.get("total_virtual_ms", 0.0))
    compute_ms = float(summary.get("compute_ms", 0.0))
    comm_ms = float(summary.get("communication_ms", 0.0))
    op_count = int(summary.get("op_count", 0))
    reliability = str(summary.get("reliability") or "Modeled (virtual_clock)")
    denom = compute_ms + comm_ms
    if denom > 0.0:
        comp_pct = 100.0 * compute_ms / denom
        comm_pct = 100.0 * comm_ms / denom
    else:
        comp_pct = 0.0
        comm_pct = 0.0
    parts = [
        "[modeled-clock]",
        f"predicted_gpu_time={total_ms:.3f}ms",
        f"compute={compute_ms:.3f}ms ({comp_pct:.1f}%)",
        f"comm={comm_ms:.3f}ms ({comm_pct:.1f}%)",
        f"ops={op_count}",
        f"reliability={reliability!r}",
    ]
    if trace_path is not None:
        parts.append(f"trace={trace_path}")
    return " ".join(parts)
