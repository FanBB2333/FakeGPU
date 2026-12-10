from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fakegpu._microbench_cuda import run_cuda_microbench
from fakegpu.microbench import (
    FORBIDDEN_PRIVACY_KEYS,
    SCHEMA_VERSION as MICROBENCH_SCHEMA_VERSION,
    MicrobenchError,
    build_synthetic_microbench_profile,
    load_microbench_profile,
    redact_hardware_metadata,
    validate_microbench_profile,
)
from fakegpu.op_perf_model import (
    SCHEMA_VERSION as OP_PERF_SCHEMA_VERSION,
    OpPerfModelError,
    estimate_attention_op,
    estimate_collective_op,
    estimate_gemm_op,
    estimate_memory_op,
    estimate_op_graph,
)
from fakegpu.performance_model import (
    SCHEMA_VERSION as ROOFLINE_SCHEMA_VERSION,
    estimate_roofline,
)
from fakegpu.topology import Topology


ROOT = Path(__file__).resolve().parents[1]


def _run_fakegpu(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        str(ROOT)
        if not env.get("PYTHONPATH")
        else str(ROOT) + os.pathsep + env["PYTHONPATH"]
    )
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return subprocess.run(
        [sys.executable, "-m", "fakegpu", *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
    )


def _measured_microbench_fixture(
    profile_id: str = "a100",
    *,
    include_comm: bool = True,
) -> dict[str, Any]:
    """Build a synthetic test fixture tagged ``measured_cuda`` for calibration unit tests."""

    base = build_synthetic_microbench_profile(
        profile_id,
        dtypes=("bf16", "fp16", "fp32"),
        include_comm=include_comm,
        repetitions=5,
        world_sizes=(2, 4, 8),
    )
    base["software_stack"] = {
        "torch_version": "2.9.1",
        "cuda_version": "12.8",
        "cublas_version": "cuda-12.8",
        "nccl_version": "2.25.1",
    }
    base["provenance"]["calibration_mode"] = "measured_cuda"
    base["provenance"]["reliability_label"] = "Calibrated (microbench)"
    return validate_microbench_profile(base)


def _multi_node_topology() -> Topology:
    return Topology.from_mapping(
        {
            "ecmp": True,
            "nodes": [
                {
                    "id": "node0",
                    "rack": "rack0",
                    "nics": [
                        {"id": "node0.nic0", "switch": "leaf0", "bandwidth_gbps": 200, "latency_us": 2.0}
                    ],
                },
                {
                    "id": "node1",
                    "rack": "rack0",
                    "nics": [
                        {"id": "node1.nic0", "switch": "leaf0", "bandwidth_gbps": 200, "latency_us": 2.0}
                    ],
                },
            ],
            "ranks": [
                {"rank": 0, "node": "node0", "nvlink_domain": "node0"},
                {"rank": 1, "node": "node0", "nvlink_domain": "node0"},
                {"rank": 2, "node": "node1", "nvlink_domain": "node1"},
                {"rank": 3, "node": "node1", "nvlink_domain": "node1"},
            ],
            "nvlink_bandwidth_gbps": 2400,
            "nvlink_latency_us": 0.25,
        }
    )


def _single_node_nvlink_topology(world_size: int = 4) -> Topology:
    return Topology.from_mapping(
        {
            "ecmp": True,
            "nodes": [
                {
                    "id": "node0",
                    "rack": "rack0",
                    "nics": [
                        {"id": "node0.nic0", "switch": "leaf0", "bandwidth_gbps": 200, "latency_us": 2.0}
                    ],
                }
            ],
            "ranks": [
                {"rank": idx, "node": "node0", "nvlink_domain": "node0"}
                for idx in range(world_size)
            ],
            "nvlink_bandwidth_gbps": 2400,
            "nvlink_latency_us": 0.25,
        }
    )


# ---------------------------------------------------------------------------
# 1. Microbench schema validation & privacy redaction
# ---------------------------------------------------------------------------


def test_synthetic_microbench_schema_and_roundtrip(tmp_path: Path) -> None:
    profile = build_synthetic_microbench_profile(
        "a100",
        dtypes=("bf16", "fp16", "fp32", "fp8"),
        include_comm=True,
        repetitions=3,
    )
    assert profile["schema_version"] == MICROBENCH_SCHEMA_VERSION
    assert profile["hardware_identity"] == {
        "target_profile": "a100",
        "architecture": "Ampere",
        "compute_capability": [8, 0],
        "total_memory_bytes": 85_899_345_920,
    }
    assert profile["provenance"]["calibration_mode"] == "synthetic_profile_baseline"
    assert profile["provenance"]["reliability_label"] == "Modeled (synthetic_profile_baseline)"
    assert profile["provenance"]["privacy_redacted"] is True
    assert "fp8" in profile["provenance"]["skipped_dtypes"]
    assert set(profile["gemm_efficiency_grid"]) == {"bf16", "fp16", "fp32"}
    assert "sdpa_prefill_bf16" in profile["attention_efficiency"]
    assert "sdpa_decode_bf16" in profile["attention_efficiency"]
    assert "all_reduce" in profile["collective_busbw_curves"]
    assert "all_to_all" in profile["collective_busbw_curves"]

    out_path = tmp_path / "microbench.json"
    out_path.write_text(json.dumps(profile), encoding="utf-8")
    loaded = load_microbench_profile(out_path)
    assert loaded == profile


def test_microbench_schema_validation_rejects_bad_inputs() -> None:
    valid = build_synthetic_microbench_profile("h100", dtypes=("bf16", "fp8"))
    assert "fp8" in valid["gemm_efficiency_grid"]
    assert valid["hardware_identity"]["architecture"] == "Hopper"

    bad_schema = copy.deepcopy(valid)
    bad_schema["schema_version"] = "fakegpu.microbench_profile.v999"
    with pytest.raises(MicrobenchError, match="schema_version"):
        validate_microbench_profile(bad_schema)

    bad_mode = copy.deepcopy(valid)
    bad_mode["provenance"]["calibration_mode"] = "unverified_mode"
    with pytest.raises(MicrobenchError, match="calibration_mode"):
        validate_microbench_profile(bad_mode)

    empty_grid = copy.deepcopy(valid)
    empty_grid["gemm_efficiency_grid"] = {}
    with pytest.raises(MicrobenchError, match="gemm_efficiency_grid"):
        validate_microbench_profile(empty_grid)

    with pytest.raises(MicrobenchError, match="unsupported dtype"):
        build_synthetic_microbench_profile("h100", dtypes=("fp99",))


def test_microbench_privacy_redaction_blocks_uuids_and_hostnames() -> None:
    raw_metadata = {
        "gpu_name": "SYNTHETIC-PHYSICAL-GPU-MODEL",
        "gpu_uuid": "GPU-12345678-1234-1234-1234-1234567890ab",
        "serial_number": "SN-0000000001",
        "hostname": "private-build-host.internal",
        "pci_bus_id": "0000:01:00.0",
        "compute_capability": [10, 0],
        "total_memory_bytes": 193_273_528_320,
    }
    redacted = redact_hardware_metadata(raw_metadata, target_profile="b200")
    assert set(redacted.keys()) == {
        "target_profile",
        "architecture",
        "compute_capability",
        "total_memory_bytes",
    }
    assert redacted["architecture"] == "Blackwell"
    serialized = json.dumps(redacted)
    assert "SYNTHETIC-PHYSICAL-GPU-MODEL" not in serialized
    assert "GPU-12345678" not in serialized
    assert "private-build-host" not in serialized

    # Validator rejects forbidden privacy keys anywhere in payload
    for key in ("gpu_uuid", "hostname", "serial_number", "physical_gpu_name", "gpu_name"):
        assert key in FORBIDDEN_PRIVACY_KEYS
        tampered = build_synthetic_microbench_profile("a100", dtypes=("bf16",))
        tampered["hardware_identity"][key] = "leaked-value"
        with pytest.raises(MicrobenchError, match="forbidden hardware-identifying field"):
            validate_microbench_profile(tampered)

    # Validator also rejects raw UUID values hidden inside benign keys
    uuid_leak = build_synthetic_microbench_profile("a100", dtypes=("bf16",))
    uuid_leak["provenance"]["notes"].append("GPU-12345678-1234-1234-1234-1234567890ab")
    with pytest.raises(MicrobenchError, match="UUID"):
        validate_microbench_profile(uuid_leak)


def test_run_cuda_microbench_redacts_device_metadata_and_rejects_fakecuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def add_(self, _val: float) -> "_FakeTensor":
            return self

        def fill_(self, _val: float) -> "_FakeTensor":
            return self

        def copy_(self, _other: Any) -> "_FakeTensor":
            return self

        def to(self, _dtype: Any) -> "_FakeTensor":
            return self

        def t(self) -> "_FakeTensor":
            return self

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, _end: Any) -> float:
            return 0.25  # 250 us

    fake_props = SimpleNamespace(
        name="SYNTHETIC-SECRET-CARD-9999",
        uuid="GPU-abcdef01-2345-6789-abcd-ef0123456789",
        total_memory=85_899_345_920,
    )

    fake_cuda = SimpleNamespace(
        _fakegpu_simulated=False,
        is_available=lambda: True,
        current_device=lambda: 0,
        set_device=lambda _idx: None,
        get_device_properties=lambda _idx: fake_props,
        get_device_capability=lambda _idx: (9, 0),
        synchronize=lambda: None,
        Event=_FakeEvent,
        nccl=SimpleNamespace(version=lambda: (2, 24, 3)),
    )

    fake_torch = SimpleNamespace(
        __version__="2.9.1",
        version=SimpleNamespace(cuda="12.8"),
        float32="fp32",
        bfloat16="bf16",
        float16="fp16",
        device=lambda spec: spec,
        no_grad=nullcontext,
        zeros=lambda shape, **_kw: _FakeTensor(shape),
        empty=lambda shape, **_kw: _FakeTensor(shape),
        randn=lambda shape, **_kw: _FakeTensor(shape),
        matmul=lambda a, b: _FakeTensor((a.shape[0], b.shape[1])),
        nn=SimpleNamespace(
            functional=SimpleNamespace(
                scaled_dot_product_attention=lambda q, k, v, **_kw: q
            )
        ),
        cuda=fake_cuda,
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(version=lambda: 90100),
        ),
    )

    # Simulated FakeGPU environment must be rejected
    monkeypatch.setenv("FAKEGPU_MODE", "simulate")
    with pytest.raises(MicrobenchError, match="FAKEGPU_MODE"):
        run_cuda_microbench(
            target_profile="h100",
            dtypes=("bf16",),
            repetitions=2,
            hbm_sweep_bytes=(65_536, 1_048_576),
            gemm_shapes=((64, 1024, 1024), (512, 4096, 4096)),
            torch_module=fake_torch,
        )
    monkeypatch.delenv("FAKEGPU_MODE", raising=False)

    fake_cuda._fakegpu_simulated = True
    with pytest.raises(MicrobenchError, match="simulated"):
        run_cuda_microbench(
            target_profile="h100",
            dtypes=("bf16",),
            repetitions=2,
            torch_module=fake_torch,
        )
    fake_cuda._fakegpu_simulated = False

    # Real CUDA run succeeds and strictly redacts secret card name & UUID
    report = run_cuda_microbench(
        target_profile="h100",
        dtypes=("bf16",),
        repetitions=2,
        hbm_sweep_bytes=(65_536, 1_048_576),
        gemm_shapes=((64, 1024, 1024), (512, 4096, 4096)),
        torch_module=fake_torch,
    )
    assert report["schema_version"] == MICROBENCH_SCHEMA_VERSION
    assert report["provenance"]["calibration_mode"] == "measured_cuda"
    assert report["provenance"]["reliability_label"] == "Calibrated (microbench)"
    assert report["hardware_identity"]["architecture"] == "Hopper"
    dumped = json.dumps(report)
    assert "SYNTHETIC-SECRET-CARD-9999" not in dumped
    assert "GPU-abcdef01" not in dumped


def test_calibrate_microbench_synthetic_cli(tmp_path: Path) -> None:
    out_path = tmp_path / "mb_a100.json"
    result = _run_fakegpu(
        "calibrate",
        "microbench",
        "--target-profile",
        "a100",
        "--dtypes",
        "bf16,fp16,fp32,fp8",
        "--include-comm",
        "--repetitions",
        "3",
        "--synthetic",
        "--json",
        str(out_path),
    )
    assert result.returncode == 0, result.stderr
    assert out_path.is_file()
    loaded = load_microbench_profile(out_path)
    assert loaded["hardware_identity"]["target_profile"] == "a100"
    assert loaded["hardware_identity"]["architecture"] == "Ampere"
    assert loaded["provenance"]["calibration_mode"] == "synthetic_profile_baseline"
    assert loaded["provenance"]["repetitions"] == 3
    assert "all_reduce" in loaded["collective_busbw_curves"]

    # Also test plain text output to stdout
    text_res = _run_fakegpu(
        "calibrate",
        "microbench",
        "--target-profile",
        "h100",
        "--dtypes",
        "bf16,fp8",
        "--synthetic",
    )
    assert text_res.returncode == 0, text_res.stderr
    assert "FakeGPU hardware microbench profile" in text_res.stdout
    assert "Hopper" in text_res.stdout


# ---------------------------------------------------------------------------
# 2. GEMM wave quantization & log-space interpolation
# ---------------------------------------------------------------------------


def test_gemm_analytical_wave_quantization_and_bottleneck() -> None:
    # A100 has 108 SMs, bf16 tile is 128x128:
    # 1152 x 1536 -> 9 * 12 = 108 tiles -> 1 full wave -> wave_efficiency == 1.0
    full_wave = estimate_gemm_op(
        "a100", m=1152, n=1536, k=4096, dtype="bf16"
    )
    # 1280 x 1536 -> 10 * 12 = 120 tiles -> 2 waves -> wave_efficiency = 120 / 216
    tail_wave = estimate_gemm_op(
        "a100", m=1280, n=1536, k=4096, dtype="bf16"
    )
    assert full_wave["schema_version"] == OP_PERF_SCHEMA_VERSION
    assert full_wave["reliability_label"] == "Modeled (analytical)"
    assert full_wave["metrics"]["tiles"] == 108
    assert full_wave["metrics"]["waves"] == 1
    assert full_wave["metrics"]["wave_efficiency"] == pytest.approx(1.0)
    assert tail_wave["metrics"]["tiles"] == 120
    assert tail_wave["metrics"]["waves"] == 2
    assert tail_wave["metrics"]["wave_efficiency"] == pytest.approx(120 / 216, rel=1e-4)
    # Tail wave takes >1.6x longer despite only 11% more FLOPs
    assert tail_wave["estimated_time_us"] > full_wave["estimated_time_us"] * 1.5

    # Small M decode GEMM is memory-bound; large M prefill GEMM is compute-bound
    decode_gemm = estimate_gemm_op("a100", m=1, n=4096, k=4096, dtype="bf16")
    prefill_gemm = estimate_gemm_op("a100", m=2048, n=4096, k=4096, dtype="bf16")
    assert decode_gemm["bottleneck"] == "memory"
    assert prefill_gemm["bottleneck"] == "compute"

    # Grouped MoE GEMM scales FLOPs and tiles by grouped_experts
    single = estimate_gemm_op("a100", m=128, n=4096, k=4096, grouped_experts=1)
    moe = estimate_gemm_op("a100", m=128, n=4096, k=4096, grouped_experts=8)
    assert moe["metrics"]["flops"] == single["metrics"]["flops"] * 8
    assert moe["metrics"]["tiles"] == single["metrics"]["tiles"] * 8


def test_gemm_calibrated_log_interpolation_in_hull_vs_extrapolated() -> None:
    mb = _measured_microbench_fixture("a100")

    # Exact grid point (128, 4096, 4096)
    exact = estimate_gemm_op(
        "a100", m=128, n=4096, k=4096, dtype="bf16", microbench=mb
    )
    assert exact["in_hull"] is True
    assert exact["extrapolated"] is False
    assert exact["reliability_label"] == "Calibrated (microbench)"
    assert exact["warnings"] == []

    # In-hull non-grid point (256, 2048, 2048) -> log-space interpolated
    in_hull = estimate_gemm_op(
        "a100", m=256, n=2048, k=2048, dtype="bf16", microbench=mb
    )
    assert in_hull["in_hull"] is True
    assert in_hull["extrapolated"] is False
    assert in_hull["reliability_label"] == "Calibrated (microbench)"
    assert in_hull["estimation_mode"] == "microbench_grid_interpolation"

    # Out-of-hull shape (m=16384 > max 4096) -> extrapolated warning & downgrade
    extrap = estimate_gemm_op(
        "a100", m=16384, n=4096, k=4096, dtype="bf16", microbench=mb
    )
    assert extrap["in_hull"] is False
    assert extrap["extrapolated"] is True
    assert extrap["reliability_label"] == "Modeled (extrapolated)"
    assert any("outside microbench grid hull" in w for w in extrap["warnings"])

    # Wider relative uncertainty interval when extrapolated than when calibrated
    in_hull_rel_span = (
        in_hull["time_interval_us"]["upper"] - in_hull["time_interval_us"]["lower"]
    ) / in_hull["time_interval_us"]["expected"]
    extrap_rel_span = (
        extrap["time_interval_us"]["upper"] - extrap["time_interval_us"]["lower"]
    ) / extrap["time_interval_us"]["expected"]
    assert extrap_rel_span > in_hull_rel_span

    # Cross-profile mismatch downgrades to extrapolated
    mismatch = estimate_gemm_op(
        "h100", m=256, n=2048, k=2048, dtype="bf16", microbench=mb
    )
    assert mismatch["extrapolated"] is True
    assert mismatch["reliability_label"] == "Modeled (extrapolated)"
    assert any("differs from requested profile" in w for w in mismatch["warnings"])


# ---------------------------------------------------------------------------
# 3. Attention: prefill vs decode & MLA latent vs decompressed
# ---------------------------------------------------------------------------


def test_attention_prefill_vs_decode_and_mla_modes() -> None:
    prefill_causal = estimate_attention_op(
        "h100",
        phase="prefill",
        batch=2,
        seq_q=2048,
        seq_kv=2048,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        dtype="bf16",
        layout="gqa",
        causal=True,
    )
    prefill_full = estimate_attention_op(
        "h100",
        phase="prefill",
        batch=2,
        seq_q=2048,
        seq_kv=2048,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        dtype="bf16",
        layout="gqa",
        causal=False,
    )
    assert prefill_causal["bottleneck"] == "compute"
    assert prefill_causal["metrics"]["causal_factor"] == 0.5
    assert prefill_causal["metrics"]["flops"] * 2 == prefill_full["metrics"]["flops"]
    assert prefill_causal["estimated_time_us"] < prefill_full["estimated_time_us"]

    decode_gqa = estimate_attention_op(
        "h100",
        phase="decode",
        batch=16,
        seq_q=1,
        seq_kv=4096,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        dtype="bf16",
        layout="gqa",
    )
    decode_mha = estimate_attention_op(
        "h100",
        phase="decode",
        batch=16,
        seq_q=1,
        seq_kv=4096,
        num_heads=32,
        num_kv_heads=32,
        head_dim=128,
        dtype="bf16",
        layout="mha",
    )
    decode_mqa = estimate_attention_op(
        "h100",
        phase="decode",
        batch=16,
        seq_q=1,
        seq_kv=4096,
        num_heads=32,
        num_kv_heads=1,
        head_dim=128,
        dtype="bf16",
        layout="mqa",
    )
    assert decode_gqa["bottleneck"] == "memory"
    assert decode_mqa["metrics"]["kv_bytes"] < decode_gqa["metrics"]["kv_bytes"] < decode_mha["metrics"]["kv_bytes"]
    assert decode_mqa["estimated_time_us"] < decode_gqa["estimated_time_us"] < decode_mha["estimated_time_us"]

    # MLA latent vs decompressed (DeepSeek-style dimensions)
    mla_latent = estimate_attention_op(
        "h100",
        phase="decode",
        batch=16,
        seq_q=1,
        seq_kv=4096,
        num_heads=128,
        num_kv_heads=128,
        head_dim=128,
        dtype="bf16",
        layout="mla_latent",
        mla_latent_dim=512,
        mla_rope_dim=64,
    )
    mla_decompressed = estimate_attention_op(
        "h100",
        phase="decode",
        batch=16,
        seq_q=1,
        seq_kv=4096,
        num_heads=128,
        num_kv_heads=128,
        head_dim=128,
        dtype="bf16",
        layout="mla_decompressed",
        mla_latent_dim=512,
        mla_rope_dim=64,
    )
    assert mla_latent["metrics"]["mla_mode"] == "latent"
    assert mla_decompressed["metrics"]["mla_mode"] == "decompressed"
    # Latent KV bytes per token = (512 + 64) * 2 = 1152 vs decompressed = 2 * 128 * 128 * 2 = 65536
    assert mla_latent["metrics"]["kv_bytes_per_token"] == 1152
    assert mla_decompressed["metrics"]["kv_bytes_per_token"] == 65536
    assert mla_latent["estimated_time_us"] < mla_decompressed["estimated_time_us"] * 0.25

    # Calibrated attention with measured microbench
    mb = _measured_microbench_fixture("h100")
    cal_attn = estimate_attention_op(
        "h100",
        phase="prefill",
        batch=2,
        seq_q=2048,
        seq_kv=2048,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        dtype="bf16",
        layout="gqa",
        microbench=mb,
    )
    assert cal_attn["reliability_label"] == "Calibrated (microbench)"
    assert cal_attn["in_hull"] is True


# ---------------------------------------------------------------------------
# 4. Memory-bound eager vs fused speedup
# ---------------------------------------------------------------------------


def test_memory_op_eager_vs_fused_speedup() -> None:
    ops = ["rmsnorm", "rope", "silu", "residual_add"]
    common = dict(
        ops=ops,
        total_input_bytes=32 * 1024 * 1024,
        total_output_bytes=16 * 1024 * 1024,
        intermediate_bytes=48 * 1024 * 1024,
    )
    eager = estimate_memory_op("a100", fusion_mode="eager", **common)
    compiled = estimate_memory_op("a100", fusion_mode="torch_compile", **common)
    vllm_fused = estimate_memory_op("a100", fusion_mode="vllm_fused", **common)

    assert eager["metrics"]["launch_count"] == 4
    assert compiled["metrics"]["launch_count"] == 1
    assert vllm_fused["metrics"]["launch_count"] == 1
    assert eager["metrics"]["effective_hbm_bytes"] == (32 + 16 + 2 * 48) * 1024 * 1024
    assert compiled["metrics"]["effective_hbm_bytes"] == (32 + 16) * 1024 * 1024
    assert compiled["metrics"]["eliminated_intermediate_bytes"] == 96 * 1024 * 1024
    assert vllm_fused["estimated_time_us"] < compiled["estimated_time_us"] < eager["estimated_time_us"]

    # With measured microbench
    mb = _measured_microbench_fixture("a100")
    cal_fused = estimate_memory_op(
        "a100", fusion_mode="torch_compile", microbench=mb, **common
    )
    assert cal_fused["reliability_label"] == "Calibrated (microbench)"
    assert cal_fused["in_hull"] is True


# ---------------------------------------------------------------------------
# 5. Collective Ring / Tree / NVLS / AllToAll + Topology integration
# ---------------------------------------------------------------------------


def test_collective_ring_tree_nvls_alltoall_and_topology() -> None:
    # Small latency-bound message: Tree beats Ring (2*ceil(log2(8))*alpha vs 2*7*alpha)
    small_ring = estimate_collective_op(
        op="all_reduce",
        payload_bytes=4096,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=5.0,
        algorithm="ring",
    )
    small_tree = estimate_collective_op(
        op="all_reduce",
        payload_bytes=4096,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=5.0,
        algorithm="tree",
    )
    assert small_tree["estimated_time_us"] < small_ring["estimated_time_us"]

    # Large bandwidth-bound message: NVLS < Ring < Tree
    large_ring = estimate_collective_op(
        op="all_reduce",
        payload_bytes=64 * 1024 * 1024,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=2.0,
        algorithm="ring",
    )
    large_tree = estimate_collective_op(
        op="all_reduce",
        payload_bytes=64 * 1024 * 1024,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=2.0,
        algorithm="tree",
    )
    large_nvls = estimate_collective_op(
        op="all_reduce",
        payload_bytes=64 * 1024 * 1024,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=2.0,
        algorithm="nvls",
    )
    assert large_nvls["estimated_time_us"] < large_ring["estimated_time_us"] < large_tree["estimated_time_us"]

    # AllGather / ReduceScatter are ~half the cost of Ring AllReduce
    ag = estimate_collective_op(
        op="all_gather",
        payload_bytes=64 * 1024 * 1024,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=2.0,
        algorithm="ring",
    )
    rs = estimate_collective_op(
        op="reduce_scatter",
        payload_bytes=64 * 1024 * 1024,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=2.0,
        algorithm="ring",
    )
    assert ag["estimated_time_us"] == pytest.approx(rs["estimated_time_us"], rel=1e-6)
    assert ag["estimated_time_us"] == pytest.approx(large_ring["estimated_time_us"] / 2.0, rel=1e-3)

    # AllToAll MoE imbalance penalty
    a2a_bal = estimate_collective_op(
        op="all_to_all",
        payload_bytes=32 * 1024 * 1024,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=2.0,
        moe_imbalance_factor=1.0,
    )
    a2a_skew = estimate_collective_op(
        op="all_to_all",
        payload_bytes=32 * 1024 * 1024,
        world_size=8,
        bandwidth_gbps=300.0,
        latency_us=2.0,
        moe_imbalance_factor=1.5,
    )
    assert a2a_skew["estimated_time_us"] > a2a_bal["estimated_time_us"] * 1.4

    with pytest.raises(OpPerfModelError, match="moe_imbalance_factor"):
        estimate_collective_op(
            op="all_to_all",
            payload_bytes=1024,
            world_size=4,
            moe_imbalance_factor=0.5,
        )

    # Topology integration: multi-node NIC bottleneck is slower than single-node NVLink
    single_topo = _single_node_nvlink_topology(4)
    multi_topo = _multi_node_topology()

    ar_nvlink = estimate_collective_op(
        op="all_reduce",
        payload_bytes=16 * 1024 * 1024,
        world_size=4,
        topology=single_topo,
        algorithm="ring",
    )
    ar_multinode = estimate_collective_op(
        op="all_reduce",
        payload_bytes=16 * 1024 * 1024,
        world_size=4,
        topology=multi_topo,
        algorithm="ring",
    )
    assert ar_nvlink["metrics"]["topology_simulated"] is True
    assert ar_multinode["metrics"]["topology_simulated"] is True
    assert ar_multinode["estimated_time_us"] > ar_nvlink["estimated_time_us"] * 3.0

    a2a_topo = estimate_collective_op(
        op="all_to_all",
        payload_bytes=16 * 1024 * 1024,
        world_size=4,
        topology=multi_topo,
        moe_imbalance_factor=1.25,
    )
    assert a2a_topo["metrics"]["topology_simulated"] is True
    assert a2a_topo["metrics"]["critical_links"]

    # Calibrated collective curve
    mb = _measured_microbench_fixture("a100", include_comm=True)
    cal_comm = estimate_collective_op(
        op="all_reduce",
        payload_bytes=4 * 1024 * 1024,
        world_size=8,
        microbench=mb,
    )
    assert cal_comm["reliability_label"] == "Calibrated (microbench)"
    assert cal_comm["in_hull"] is True


# ---------------------------------------------------------------------------
# 6. Operator graph aggregation & estimate-roofline CLI integration
# ---------------------------------------------------------------------------


def test_estimate_op_graph_aggregation_and_reliability() -> None:
    mb = _measured_microbench_fixture("a100", include_comm=True)
    ops = [
        {
            "name": "qkv_proj",
            "op_type": "gemm",
            "m": 512,
            "n": 4096,
            "k": 4096,
            "dtype": "bf16",
            "count": 2,
        },
        {
            "name": "self_attn",
            "op_type": "attention",
            "phase": "prefill",
            "batch": 1,
            "seq_q": 512,
            "seq_kv": 512,
            "num_heads": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
            "dtype": "bf16",
        },
        {
            "name": "post_norm_act",
            "op_type": "memory",
            "ops": ["rmsnorm", "silu", "residual_add"],
            "total_input_bytes": 16 * 1024 * 1024,
            "total_output_bytes": 8 * 1024 * 1024,
            "intermediate_bytes": 16 * 1024 * 1024,
            "fusion_mode": "torch_compile",
        },
        {
            "name": "tp_allreduce",
            "op_type": "collective",
            "op": "all_reduce",
            "payload_bytes": 4 * 1024 * 1024,
            "world_size": 4,
        },
    ]

    analytical = estimate_op_graph("a100", ops, topology=_single_node_nvlink_topology(4))
    assert analytical["schema_version"] == OP_PERF_SCHEMA_VERSION
    assert analytical["reliability_label"] == "Modeled (analytical)"
    assert analytical["op_count"] == 4
    assert analytical["total_time_us"] == pytest.approx(
        sum(analytical["category_breakdown_us"].values()), rel=1e-4
    )

    calibrated = estimate_op_graph("a100", ops, microbench=mb)
    assert calibrated["reliability_label"] == "Calibrated (microbench)"
    assert calibrated["in_hull"] is True
    assert calibrated["extrapolated"] is False

    # Adding an out-of-hull GEMM downgrades graph reliability to Modeled (extrapolated)
    ops_extrap = list(ops) + [
        {"name": "huge_gemm", "op_type": "gemm", "m": 32768, "n": 4096, "k": 4096, "dtype": "bf16"}
    ]
    extrap_graph = estimate_op_graph("a100", ops_extrap, microbench=mb)
    assert extrap_graph["reliability_label"] == "Modeled (extrapolated)"
    assert extrap_graph["extrapolated"] is True
    assert extrap_graph["in_hull"] is False


def test_estimate_roofline_cli_with_microbench_and_op_spec(tmp_path: Path) -> None:
    mb = _measured_microbench_fixture("a100", include_comm=True)
    mb_path = tmp_path / "mb.json"
    mb_path.write_text(json.dumps(mb), encoding="utf-8")

    # 1. Backward-compatible roofline estimate with microbench
    plain = estimate_roofline(
        profile_id="a100",
        flops=10_000_000_000,
        memory_bytes=64_000_000,
        launch_count=5,
    )
    assert plain["schema_version"] == ROOFLINE_SCHEMA_VERSION
    assert plain["method"] == "profile_scalar_roofline_with_efficiency_interval"
    assert "microbench_calibration" not in plain

    cal = estimate_roofline(
        profile_id="a100",
        flops=10_000_000_000,
        memory_bytes=64_000_000,
        launch_count=5,
        microbench=mb,
    )
    assert cal["schema_version"] == ROOFLINE_SCHEMA_VERSION
    assert cal["method"] == "profile_roofline_with_microbench_calibration"
    assert cal["microbench_calibration"]["reliability_label"] == "Calibrated (microbench)"
    interval = cal["latency_interval_seconds"]
    assert 0 < interval["lower"] < interval["expected"] < interval["upper"]

    # 2. CLI standard roofline + --microbench-profile
    cli_roofline = _run_fakegpu(
        "estimate-roofline",
        "--profile",
        "a100",
        "--flops",
        "10000000000",
        "--memory-bytes",
        "64000000",
        "--microbench-profile",
        str(mb_path),
        "--json",
    )
    assert cli_roofline.returncode == 0, cli_roofline.stderr
    roof_payload = json.loads(cli_roofline.stdout)
    assert roof_payload["schema_version"] == ROOFLINE_SCHEMA_VERSION
    assert roof_payload["microbench_calibration"]["calibration_mode"] == "measured_cuda"

    # 3. CLI --op-spec + --microbench-profile
    op_spec_path = tmp_path / "ops.json"
    op_spec_path.write_text(
        json.dumps(
            {
                "ops": [
                    {
                        "name": "ffn_up",
                        "op_type": "gemm",
                        "m": 512,
                        "n": 4096,
                        "k": 4096,
                        "dtype": "bf16",
                    },
                    {
                        "name": "tp_ar",
                        "op_type": "collective",
                        "op": "all_reduce",
                        "payload_bytes": 4_194_304,
                        "world_size": 8,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    cli_op = _run_fakegpu(
        "estimate-roofline",
        "--profile",
        "a100",
        "--op-spec",
        str(op_spec_path),
        "--microbench-profile",
        str(mb_path),
        "--json",
    )
    assert cli_op.returncode == 0, cli_op.stderr
    op_payload = json.loads(cli_op.stdout)
    assert op_payload["schema_version"] == OP_PERF_SCHEMA_VERSION
    assert op_payload["reliability_label"] == "Calibrated (microbench)"
    assert op_payload["op_count"] == 2
    assert op_payload["total_time_us"] > 0

    # 4. Missing --flops/--memory-bytes without --op-spec exits with usage code 2
    bad_cli = _run_fakegpu("estimate-roofline", "--profile", "a100")
    assert bad_cli.returncode == 2
