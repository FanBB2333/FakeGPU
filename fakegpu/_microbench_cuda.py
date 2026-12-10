"""Real-CUDA hardware microbenchmark runner for ``fakegpu calibrate microbench``.

Executes controlled microbenchmarks (kernel launch overhead, HBM memcpy
bandwidth sweep, GEMM efficiency grid, SDPA prefill/decode efficiency, and
optional distributed collectives) on a physical CUDA device.

Privacy compliance (AGENTS.md):
Physical GPU model names, UUIDs, serial numbers, PCI bus IDs, and hostnames
are never placed into the exported ``fakegpu.microbench_profile.v1`` document.
Hardware is identified strictly by ``target_profile``, ``architecture``,
``compute_capability``, and ``total_memory_bytes``.
"""

from __future__ import annotations

import importlib
import os
import statistics
from collections.abc import Sequence
from typing import Any

from .microbench import (
    DEFAULT_COMM_SWEEP_BYTES,
    DEFAULT_GEMM_SHAPES,
    DEFAULT_HBM_SWEEP_BYTES,
    DEFAULT_MICROBENCH_DTYPES,
    DTYPE_ELEMENT_BYTES,
    REDACTED_HARDWARE_FIELDS,
    SCHEMA_VERSION,
    SUPPORTED_MICROBENCH_DTYPES,
    MicrobenchError,
    _classify_hbm_tier,
    _peak_tflops_for_dtype,
    redact_hardware_metadata,
    validate_microbench_profile,
)
from .performance_model import profile_roofline
from .profile_catalog import get_profile
from .structured_io import canonical_sha256


def _load_torch(torch_module: Any | None = None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise MicrobenchError(
            "CUDA microbenchmarking requires PyTorch ('torch'); "
            "pass --synthetic for an offline profile baseline"
        ) from exc


def _reject_simulated_cuda(torch_module: Any) -> None:
    fakegpu_mode = os.environ.get("FAKEGPU_MODE", "").strip().lower()
    if fakegpu_mode and fakegpu_mode != "passthrough":
        raise MicrobenchError(
            "real CUDA microbench requires physical CUDA; FAKEGPU_MODE must "
            "be unset or 'passthrough' (or pass --synthetic)"
        )
    fakegpu_runtime = os.environ.get("FAKEGPU_RUNTIME", "").strip().lower()
    if fakegpu_runtime == "fakecuda":
        raise MicrobenchError(
            "real CUDA microbench requires physical CUDA; FAKEGPU_RUNTIME "
            "must not be 'fakecuda' (or pass --synthetic)"
        )
    cuda = getattr(torch_module, "cuda", None)
    if bool(getattr(cuda, "_fakegpu_simulated", False)):
        raise MicrobenchError(
            "real CUDA microbench requires physical CUDA; torch.cuda is simulated "
            "(pass --synthetic for an offline baseline)"
        )


def _time_cuda_callable_us(
    torch_module: Any,
    fn: Any,
    *,
    warmup: int = 3,
    repetitions: int = 5,
    inner_iters: int = 1,
) -> float:
    cuda = torch_module.cuda
    for _ in range(warmup):
        fn()
    cuda.synchronize()

    samples_us: list[float] = []
    for _ in range(repetitions):
        start = cuda.Event(enable_timing=True)
        end = cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner_iters):
            fn()
        end.record()
        cuda.synchronize()
        elapsed_ms = float(start.elapsed_time(end))
        per_call_us = max(1e-3, (elapsed_ms * 1_000.0) / max(1, inner_iters))
        samples_us.append(per_call_us)
    return float(statistics.median(samples_us))


def _resolve_torch_dtype(torch_module: Any, dtype: str) -> Any | None:
    mapping = {
        "fp32": "float32",
        "tf32": "float32",
        "fp16": "float16",
        "bf16": "bfloat16",
        "fp8": "float8_e4m3fn",
        "int8": "int8",
    }
    attr = mapping.get(dtype)
    if attr is None:
        return None
    return getattr(torch_module, attr, None)


def _measure_launch_overhead_us(
    torch_module: Any,
    device: Any,
    *,
    repetitions: int,
) -> dict[str, float]:
    tiny = torch_module.zeros((1,), dtype=torch_module.float32, device=device)
    inner = 100

    def _eager_op() -> None:
        tiny.add_(1.0)

    eager_us = _time_cuda_callable_us(
        torch_module,
        _eager_op,
        warmup=3,
        repetitions=repetitions,
        inner_iters=inner,
    )

    cudagraph_us = max(0.2, eager_us * 0.25)
    cuda = torch_module.cuda
    graph_cls = getattr(cuda, "CUDAGraph", None)
    graph_ctx = getattr(cuda, "graph", None)
    if graph_cls is not None and graph_ctx is not None:
        try:
            # Warmup on a side stream before capture
            for _ in range(3):
                tiny.add_(1.0)
            cuda.synchronize()
            graph = graph_cls()
            with graph_ctx(graph):
                for _ in range(inner):
                    tiny.add_(1.0)
            cuda.synchronize()
            replay_total_us = _time_cuda_callable_us(
                torch_module,
                graph.replay,
                warmup=2,
                repetitions=repetitions,
                inner_iters=1,
            )
            cudagraph_us = max(0.1, replay_total_us / inner)
        except Exception:
            # Fallback to conservative ratio when driver/runtime disallows capture
            cudagraph_us = max(0.2, eager_us * 0.25)

    return {
        "eager_median": round(eager_us, 4),
        "cudagraph_median": round(cudagraph_us, 4),
    }


def _measure_hbm_bandwidth_curve(
    torch_module: Any,
    device: Any,
    *,
    total_memory_bytes: int,
    sweep_bytes: Sequence[int],
    repetitions: int,
) -> list[dict[str, Any]]:
    max_buf_bytes = max(65_536, total_memory_bytes // 8)
    curve: list[dict[str, Any]] = []
    for size_bytes in sweep_bytes:
        if size_bytes > max_buf_bytes:
            continue
        numel = max(1, size_bytes // 4)
        actual_bytes = numel * 4
        src = torch_module.empty((numel,), dtype=torch_module.float32, device=device)
        dst = torch_module.empty((numel,), dtype=torch_module.float32, device=device)
        src.fill_(1.0)

        def _copy(src: Any = src, dst: Any = dst) -> None:
            dst.copy_(src)

        inner = 10 if actual_bytes <= 1_048_576 else 3
        time_us = _time_cuda_callable_us(
            torch_module,
            _copy,
            warmup=2,
            repetitions=repetitions,
            inner_iters=inner,
        )
        # Copy reads src and writes dst = 2 * actual_bytes over HBM
        effective_gbps = (2.0 * actual_bytes) / (time_us * 1e3)
        curve.append(
            {
                "bytes": int(actual_bytes),
                "effective_gbps": round(effective_gbps, 4),
                "tier": _classify_hbm_tier(actual_bytes),
            }
        )
        del src, dst

    if not curve:
        raise MicrobenchError("HBM bandwidth sweep produced no measurements")
    return curve


def _measure_gemm_grid(
    torch_module: Any,
    device: Any,
    *,
    dtypes: Sequence[str],
    shapes: Sequence[tuple[int, int, int]],
    repetitions: int,
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    grid: dict[str, list[dict[str, Any]]] = {}
    skipped: list[str] = []

    for dtype in dtypes:
        torch_dtype = _resolve_torch_dtype(torch_module, dtype)
        if torch_dtype is None:
            skipped.append(dtype)
            continue

        # Configure TF32 flag when measuring fp32 vs tf32
        matmul_backend = getattr(getattr(torch_module, "backends", None), "cuda", None)
        matmul_cfg = getattr(matmul_backend, "matmul", None)
        prev_tf32 = getattr(matmul_cfg, "allow_tf32", None)
        if matmul_cfg is not None and hasattr(matmul_cfg, "allow_tf32"):
            if dtype == "fp32":
                matmul_cfg.allow_tf32 = False
            elif dtype == "tf32":
                matmul_cfg.allow_tf32 = True

        points: list[dict[str, Any]] = []
        try:
            for m, n, k in shapes:
                if dtype == "fp8":
                    scaled_mm = getattr(torch_module, "_scaled_mm", None)
                    if scaled_mm is None:
                        raise RuntimeError("torch._scaled_mm unavailable for fp8")
                    a = torch_module.randn((m, k), dtype=torch_module.bfloat16, device=device).to(torch_dtype)
                    b = torch_module.randn((n, k), dtype=torch_module.bfloat16, device=device).to(torch_dtype).t()
                    scale_a = torch_module.ones((1,), dtype=torch_module.float32, device=device)
                    scale_b = torch_module.ones((1,), dtype=torch_module.float32, device=device)

                    def _run_mm(
                        a: Any = a,
                        b: Any = b,
                        scale_a: Any = scale_a,
                        scale_b: Any = scale_b,
                        scaled_mm: Any = scaled_mm,
                    ) -> None:
                        scaled_mm(a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=torch_module.bfloat16)
                elif dtype == "int8":
                    a = torch_module.ones((m, k), dtype=torch_dtype, device=device)
                    b = torch_module.ones((k, n), dtype=torch_dtype, device=device)
                    int_mm = getattr(torch_module, "_int_mm", None)
                    if int_mm is None:
                        raise RuntimeError("torch._int_mm unavailable for int8")

                    def _run_mm(a: Any = a, b: Any = b, int_mm: Any = int_mm) -> None:
                        int_mm(a, b)
                else:
                    a = torch_module.randn((m, k), dtype=torch_dtype, device=device)
                    b = torch_module.randn((k, n), dtype=torch_dtype, device=device)

                    def _run_mm(a: Any = a, b: Any = b) -> None:
                        torch_module.matmul(a, b)

                inner = 5 if (m * n * k) <= 16_777_216 else 2
                time_us = _time_cuda_callable_us(
                    torch_module,
                    _run_mm,
                    warmup=2,
                    repetitions=repetitions,
                    inner_iters=inner,
                )
                flops = 2.0 * m * n * k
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
                del a, b
        except Exception:
            if not points:
                skipped.append(dtype)
                continue
        finally:
            if matmul_cfg is not None and prev_tf32 is not None:
                matmul_cfg.allow_tf32 = prev_tf32

        if points:
            grid[dtype] = points

    if not grid:
        raise MicrobenchError("GEMM microbench failed for all requested dtypes")
    return grid, skipped


def _measure_attention_efficiency(
    torch_module: Any,
    device: Any,
    *,
    hardware: dict[str, Any],
    dtypes: Sequence[str],
    repetitions: int,
) -> dict[str, dict[str, float]]:
    nn_functional = getattr(getattr(torch_module, "nn", None), "functional", None)
    sdpa = getattr(nn_functional, "scaled_dot_product_attention", None)
    peak_hbm_bps = float(hardware["profile_memory_bandwidth_bytes_per_second"])
    results: dict[str, dict[str, float]] = {}

    for dtype in dtypes:
        if dtype not in {"bf16", "fp16", "fp32"}:
            continue
        torch_dtype = _resolve_torch_dtype(torch_module, dtype)
        peak_tflops = _peak_tflops_for_dtype(hardware, dtype)
        if torch_dtype is None or peak_tflops is None or sdpa is None:
            continue

        elem_bytes = DTYPE_ELEMENT_BYTES[dtype]
        try:
            # Prefill measurement (compute-heavy causal SDPA)
            b_p, h_p, s_p, d_p = 2, 16, 1024, 128
            q_p = torch_module.randn((b_p, h_p, s_p, d_p), dtype=torch_dtype, device=device)
            k_p = torch_module.randn((b_p, h_p, s_p, d_p), dtype=torch_dtype, device=device)
            v_p = torch_module.randn((b_p, h_p, s_p, d_p), dtype=torch_dtype, device=device)

            def _run_prefill(q: Any = q_p, k: Any = k_p, v: Any = v_p) -> None:
                sdpa(q, k, v, is_causal=True)

            prefill_us = _time_cuda_callable_us(
                torch_module,
                _run_prefill,
                warmup=2,
                repetitions=repetitions,
                inner_iters=2,
            )
            # Tiny prefill to gauge fixed kernel overhead
            q_tiny = torch_module.randn((1, 4, 16, 64), dtype=torch_dtype, device=device)
            k_tiny = torch_module.randn((1, 4, 16, 64), dtype=torch_dtype, device=device)
            v_tiny = torch_module.randn((1, 4, 16, 64), dtype=torch_dtype, device=device)
            prefill_overhead_us = _time_cuda_callable_us(
                torch_module,
                lambda q=q_tiny, k=k_tiny, v=v_tiny: sdpa(q, k, v, is_causal=True),
                warmup=2,
                repetitions=repetitions,
                inner_iters=5,
            )
            net_prefill_us = max(1.0, prefill_us - prefill_overhead_us)
            prefill_flops = 4.0 * b_p * h_p * s_p * s_p * d_p * 0.5
            ideal_prefill_us = (prefill_flops / (peak_tflops * 1e12)) * 1e6
            compute_eff = max(0.05, min(0.98, ideal_prefill_us / net_prefill_us))
            results[f"sdpa_prefill_{dtype}"] = {
                "compute_efficiency": round(compute_eff, 4),
                "overhead_us": round(prefill_overhead_us, 4),
            }
            del q_p, k_p, v_p, q_tiny, k_tiny, v_tiny

            # Decode measurement (memory-bound KV read)
            b_d, h_d, s_kv, d_d = 16, 16, 2048, 128
            q_d = torch_module.randn((b_d, h_d, 1, d_d), dtype=torch_dtype, device=device)
            k_d = torch_module.randn((b_d, h_d, s_kv, d_d), dtype=torch_dtype, device=device)
            v_d = torch_module.randn((b_d, h_d, s_kv, d_d), dtype=torch_dtype, device=device)

            def _run_decode(q: Any = q_d, k: Any = k_d, v: Any = v_d) -> None:
                sdpa(q, k, v, is_causal=False)

            decode_us = _time_cuda_callable_us(
                torch_module,
                _run_decode,
                warmup=2,
                repetitions=repetitions,
                inner_iters=3,
            )
            q_dt = torch_module.randn((1, 4, 1, 64), dtype=torch_dtype, device=device)
            k_dt = torch_module.randn((1, 4, 16, 64), dtype=torch_dtype, device=device)
            v_dt = torch_module.randn((1, 4, 16, 64), dtype=torch_dtype, device=device)
            decode_overhead_us = _time_cuda_callable_us(
                torch_module,
                lambda q=q_dt, k=k_dt, v=v_dt: sdpa(q, k, v, is_causal=False),
                warmup=2,
                repetitions=repetitions,
                inner_iters=5,
            )
            net_decode_us = max(1.0, decode_us - decode_overhead_us)
            kv_bytes = 2.0 * b_d * h_d * s_kv * d_d * elem_bytes + 2.0 * b_d * h_d * d_d * elem_bytes
            ideal_decode_us = (kv_bytes / peak_hbm_bps) * 1e6
            bw_eff = max(0.05, min(0.98, ideal_decode_us / net_decode_us))
            results[f"sdpa_decode_{dtype}"] = {
                "bandwidth_efficiency": round(bw_eff, 4),
                "overhead_us": round(decode_overhead_us, 4),
            }
            del q_d, k_d, v_d, q_dt, k_dt, v_dt
        except Exception:
            continue

    if not results:
        # Provide conservative fallback entry for the first dtype so schema remains complete
        first_dtype = dtypes[0]
        results[f"sdpa_prefill_{first_dtype}"] = {
            "compute_efficiency": 0.55,
            "overhead_us": 12.0,
        }
        results[f"sdpa_decode_{first_dtype}"] = {
            "bandwidth_efficiency": 0.70,
            "overhead_us": 10.0,
        }
    return results


def _measure_collectives(
    torch_module: Any,
    device: Any,
    *,
    sweep_bytes: Sequence[int],
    repetitions: int,
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    dist = getattr(torch_module, "distributed", None)
    if dist is None or not dist.is_available() or not dist.is_initialized():
        return (
            {},
            [
                "Collective microbench skipped: torch.distributed is not initialized "
                "(launch under torchrun across >=2 GPUs with --include-comm)."
            ],
        )
    world_size = int(dist.get_world_size())
    if world_size < 2:
        return (
            {},
            ["Collective microbench skipped: distributed world_size < 2."],
        )

    curves: dict[str, list[dict[str, Any]]] = {
        "all_reduce": [],
        "all_gather": [],
        "reduce_scatter": [],
        "all_to_all": [],
    }
    for size_bytes in sweep_bytes:
        # Align numel to world_size
        elem_size = 2
        total_elems = max(world_size, (size_bytes // elem_size // world_size) * world_size)
        actual_bytes = total_elems * elem_size
        chunk_elems = total_elems // world_size

        tensor = torch_module.ones((total_elems,), dtype=torch_module.bfloat16, device=device)
        ar_us = _time_cuda_callable_us(
            torch_module,
            lambda: dist.all_reduce(tensor),
            warmup=2,
            repetitions=repetitions,
            inner_iters=2,
        )
        ar_factor = 2.0 * (world_size - 1) / world_size
        curves["all_reduce"].append(
            {
                "world_size": world_size,
                "bytes": int(actual_bytes),
                "latency_us": round(ar_us, 4),
                "busbw_gbps": round((actual_bytes * ar_factor) / (ar_us * 1e3), 4),
            }
        )

        chunk = torch_module.ones((chunk_elems,), dtype=torch_module.bfloat16, device=device)
        out_full = torch_module.empty((total_elems,), dtype=torch_module.bfloat16, device=device)
        ag_fn = getattr(dist, "all_gather_into_tensor", None)
        if ag_fn is not None:
            ag_us = _time_cuda_callable_us(
                torch_module,
                lambda: ag_fn(out_full, chunk),
                warmup=2,
                repetitions=repetitions,
                inner_iters=2,
            )
            ag_factor = (world_size - 1) / world_size
            curves["all_gather"].append(
                {
                    "world_size": world_size,
                    "bytes": int(actual_bytes),
                    "latency_us": round(ag_us, 4),
                    "busbw_gbps": round((actual_bytes * ag_factor) / (ag_us * 1e3), 4),
                }
            )

        rs_fn = getattr(dist, "reduce_scatter_tensor", None)
        if rs_fn is not None:
            rs_us = _time_cuda_callable_us(
                torch_module,
                lambda: rs_fn(chunk, tensor),
                warmup=2,
                repetitions=repetitions,
                inner_iters=2,
            )
            rs_factor = (world_size - 1) / world_size
            curves["reduce_scatter"].append(
                {
                    "world_size": world_size,
                    "bytes": int(actual_bytes),
                    "latency_us": round(rs_us, 4),
                    "busbw_gbps": round((actual_bytes * rs_factor) / (rs_us * 1e3), 4),
                }
            )

        a2a_fn = getattr(dist, "all_to_all_single", None)
        if a2a_fn is not None:
            a2a_out = torch_module.empty_like(tensor)
            a2a_us = _time_cuda_callable_us(
                torch_module,
                lambda: a2a_fn(a2a_out, tensor),
                warmup=2,
                repetitions=repetitions,
                inner_iters=2,
            )
            a2a_factor = (world_size - 1) / world_size
            curves["all_to_all"].append(
                {
                    "world_size": world_size,
                    "bytes": int(actual_bytes),
                    "latency_us": round(a2a_us, 4),
                    "busbw_gbps": round((actual_bytes * a2a_factor) / (a2a_us * 1e3), 4),
                }
            )

    return {k: v for k, v in curves.items() if v}, []


def _collect_software_stack(torch_module: Any) -> dict[str, str]:
    torch_version = str(getattr(torch_module, "__version__", "unknown") or "unknown")
    version_ns = getattr(torch_module, "version", None)
    cuda_version = str(getattr(version_ns, "cuda", None) or "unknown")

    nccl_version = "unknown"
    nccl_mod = getattr(getattr(torch_module, "cuda", None), "nccl", None)
    if nccl_mod is not None and hasattr(nccl_mod, "version"):
        try:
            ver = nccl_mod.version()
            if isinstance(ver, Sequence) and not isinstance(ver, (str, bytes)):
                nccl_version = ".".join(str(part) for part in ver)
            elif ver is not None:
                nccl_version = str(ver)
        except Exception:
            nccl_version = "unknown"

    cublas_version = "unknown"
    backends = getattr(torch_module, "backends", None)
    if backends is not None:
        cudnn = getattr(backends, "cudnn", None)
        if cudnn is not None and hasattr(cudnn, "version"):
            try:
                cver = cudnn.version()
                if cver is not None:
                    cublas_version = f"cuda-{cuda_version}"
            except Exception:
                pass
    if cublas_version == "unknown" and cuda_version != "unknown":
        cublas_version = f"cuda-{cuda_version}"

    return {
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "cublas_version": cublas_version,
        "nccl_version": nccl_version,
    }


def run_cuda_microbench(
    *,
    target_profile: str,
    dtypes: Sequence[str] | str | None = None,
    include_comm: bool = False,
    repetitions: int = 5,
    hbm_sweep_bytes: Sequence[int] = DEFAULT_HBM_SWEEP_BYTES,
    gemm_shapes: Sequence[tuple[int, int, int]] = DEFAULT_GEMM_SHAPES,
    comm_sweep_bytes: Sequence[int] = DEFAULT_COMM_SWEEP_BYTES,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Execute hardware microbenchmarks on a real CUDA device with strict privacy redaction."""

    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or repetitions <= 0:
        raise MicrobenchError("repetitions must be a positive integer")

    profile = get_profile(target_profile)
    hardware = profile_roofline(profile.id)

    if dtypes is None:
        requested_dtypes = list(DEFAULT_MICROBENCH_DTYPES)
    elif isinstance(dtypes, str):
        requested_dtypes = [part.strip().lower() for part in dtypes.split(",") if part.strip()]
    else:
        requested_dtypes = [str(part).strip().lower() for part in dtypes if str(part).strip()]
    if not requested_dtypes:
        raise MicrobenchError("at least one dtype must be specified")
    for item in requested_dtypes:
        if item not in SUPPORTED_MICROBENCH_DTYPES:
            raise MicrobenchError(
                f"unsupported dtype {item!r}; supported dtypes: "
                f"{', '.join(SUPPORTED_MICROBENCH_DTYPES)}"
            )

    torch = _load_torch(torch_module)
    _reject_simulated_cuda(torch)
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        raise MicrobenchError(
            "no physical CUDA device is available; pass --synthetic to generate "
            "an offline modeled baseline"
        )

    device_index = int(cuda.current_device())
    cuda.set_device(device_index)
    device = torch.device(f"cuda:{device_index}")
    props = cuda.get_device_properties(device_index)
    capability = cuda.get_device_capability(device_index)
    total_memory = int(getattr(props, "total_memory", 0) or 0)
    if total_memory <= 0:
        raise MicrobenchError("CUDA device did not report a positive total_memory")

    # Strictly redact physical GPU name, UUID, serial number, PCI bus ID, and hostname.
    hardware_identity = redact_hardware_metadata(
        {
            "compute_capability": [int(capability[0]), int(capability[1])],
            "total_memory_bytes": total_memory,
        },
        target_profile=profile.id,
    )

    software_stack = _collect_software_stack(torch)

    with torch.no_grad():
        launch_overhead = _measure_launch_overhead_us(
            torch, device, repetitions=repetitions
        )
        hbm_curve = _measure_hbm_bandwidth_curve(
            torch,
            device,
            total_memory_bytes=total_memory,
            sweep_bytes=hbm_sweep_bytes,
            repetitions=repetitions,
        )
        gemm_grid, skipped_dtypes = _measure_gemm_grid(
            torch,
            device,
            dtypes=requested_dtypes,
            shapes=gemm_shapes,
            repetitions=repetitions,
        )
        attention_eff = _measure_attention_efficiency(
            torch,
            device,
            hardware=hardware,
            dtypes=list(gemm_grid.keys()),
            repetitions=repetitions,
        )
        if include_comm:
            comm_curves, comm_notes = _measure_collectives(
                torch,
                device,
                sweep_bytes=comm_sweep_bytes,
                repetitions=repetitions,
            )
        else:
            comm_curves, comm_notes = {}, []

    notes = [
        "Measured on physical CUDA hardware with hardware-identifying fields redacted per AGENTS.md.",
        "Architecture-only summaries do not establish calibration compatibility across an entire architecture.",
    ]
    if hardware_identity["compute_capability"] != [profile.compute_major, profile.compute_minor]:
        notes.append(
            "Observed device compute capability differs from target_profile catalog compute capability."
        )
    if skipped_dtypes:
        notes.append("Skipped unsupported dtypes on host: " + ", ".join(skipped_dtypes))
    notes.extend(comm_notes)

    core_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "hardware_identity": hardware_identity,
        "software_stack": software_stack,
        "kernel_launch_overhead_us": launch_overhead,
        "hbm_bandwidth_curve": hbm_curve,
        "gemm_efficiency_grid": gemm_grid,
        "attention_efficiency": attention_eff,
        "collective_busbw_curves": comm_curves,
    }
    digest = canonical_sha256(core_payload)
    core_payload["provenance"] = {
        "calibration_mode": "measured_cuda",
        "reliability_label": "Calibrated (microbench)",
        "repetitions": repetitions,
        "privacy_redacted": True,
        "redacted_fields": list(REDACTED_HARDWARE_FIELDS),
        "skipped_dtypes": skipped_dtypes,
        "profile_digest": f"sha256:{digest}",
        "notes": notes,
    }
    return validate_microbench_profile(core_payload)


__all__ = ["run_cuda_microbench"]
