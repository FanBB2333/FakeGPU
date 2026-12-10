from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from fakegpu.microbench import (
    SCHEMA_VERSION as MICROBENCH_SCHEMA_VERSION,
    build_synthetic_microbench_profile,
)
from fakegpu.performance_model import profile_roofline
from fakegpu.topology import Topology
from fakegpu.trace_replay import (
    PROJECTION_SCHEMA_VERSION,
    TraceReplayError,
    build_dependency_graph,
    main as replay_trace_main,
    project_trace,
    replay_trace,
)


_UUID_RE = re.compile(
    r"(?:GPU|MIG)-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def _pcie_topology_config(num_ranks: int = 4) -> dict[str, Any]:
    """Slow PCIe/Ethernet fabric (16 Gbps effective link, 15 us latency)."""

    return {
        "ecmp": False,
        "endpoint_bandwidth_gbps": 64,
        "endpoint_latency_us": 5.0,
        "switches": [{"id": "pcie_sw0"}],
        "nodes": [
            {
                "id": f"node{r}",
                "rack": "rack0",
                "nics": [
                    {
                        "id": f"node{r}.nic0",
                        "switch": "pcie_sw0",
                        "bandwidth_gbps": 16,
                        "latency_us": 15.0,
                    }
                ],
            }
            for r in range(num_ranks)
        ],
        "links": [],
        "ranks": [{"rank": r, "node": f"node{r}"} for r in range(num_ranks)],
    }


def _nvlink_topology_config(num_ranks: int = 4) -> dict[str, Any]:
    """Fast intra-node NVLink domain (3600 Gbps = 450 GB/s, 0.25 us latency)."""

    return {
        "ecmp": True,
        "nvlink_bandwidth_gbps": 3600,
        "nvlink_latency_us": 0.25,
        "switches": [{"id": "leaf0"}],
        "nodes": [
            {
                "id": "node0",
                "rack": "rack0",
                "nics": [
                    {
                        "id": "node0.nic0",
                        "switch": "leaf0",
                        "bandwidth_gbps": 400,
                        "latency_us": 1.0,
                    }
                ],
            }
        ],
        "links": [],
        "ranks": [
            {"rank": r, "node": "node0", "nvlink_domain": "nv0"}
            for r in range(num_ranks)
        ],
    }


def _make_measured_microbench(
    *,
    target_profile: str,
    architecture: str,
    cc: list[int],
    mem_bytes: int,
    gemm_tflops_bf16: float,
    hbm_gbps: float,
    attn_compute_eff: float = 0.65,
    attn_bw_eff: float = 0.75,
    eager_launch_us: float = 6.0,
) -> dict[str, Any]:
    """Build a valid measured_cuda fakegpu.microbench_profile.v1 payload."""

    shapes = [(128, 4096, 4096), (2048, 4096, 4096), (4096, 4096, 4096)]
    grid = []
    for m, n, k in shapes:
        flops = 2 * m * n * k
        time_us = (flops / (gemm_tflops_bf16 * 1e12)) * 1e6
        grid.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "achieved_tflops": gemm_tflops_bf16,
                "time_us": round(time_us, 4),
            }
        )
    return {
        "schema_version": MICROBENCH_SCHEMA_VERSION,
        "hardware_identity": {
            "target_profile": target_profile,
            "architecture": architecture,
            "compute_capability": cc,
            "total_memory_bytes": mem_bytes,
        },
        "software_stack": {
            "torch_version": "2.9.1",
            "cuda_version": "12.8",
            "cublas_version": "12.8",
            "nccl_version": "2.23",
        },
        "kernel_launch_overhead_us": {
            "eager_median": eager_launch_us,
            "cudagraph_median": 1.0,
        },
        "hbm_bandwidth_curve": [
            {"bytes": 65_536, "effective_gbps": hbm_gbps * 0.25, "tier": "l2_or_launch"},
            {"bytes": 16_777_216, "effective_gbps": hbm_gbps * 0.90, "tier": "hbm_ramp"},
            {"bytes": 268_435_456, "effective_gbps": hbm_gbps, "tier": "hbm_saturated"},
        ],
        "gemm_efficiency_grid": {"bf16": grid},
        "attention_efficiency": {
            "sdpa_prefill_bf16": {
                "compute_efficiency": attn_compute_eff,
                "overhead_us": 10.0,
            },
            "sdpa_decode_bf16": {
                "bandwidth_efficiency": attn_bw_eff,
                "overhead_us": 8.0,
            },
        },
        "collective_busbw_curves": {},
        "provenance": {
            "calibration_mode": "measured_cuda",
            "reliability_label": "Calibrated (microbench)",
            "repetitions": 5,
            "privacy_redacted": True,
        },
    }


def test_compute_acceleration_exposes_overlapped_comm_and_shifts_bottleneck() -> None:
    """Accelerating compute on a faster GPU exposes previously hidden NCCL AllReduce."""

    trace = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "cutlass_bf16_gemm_fwd",
                "cat": "kernel",
                "pid": 0,
                "tid": "stream_0",
                "ts": 0.0,
                "dur": 1000.0,
                "args": {"stream": "stream_0", "dtype": "bf16"},
            },
            {
                "ph": "X",
                "name": "ncclAllReduce",
                "cat": "communication",
                "pid": 0,
                "tid": "stream_1",
                "ts": 0.0,
                "dur": 400.0,
                "args": {
                    "stream": "stream_1",
                    "bytes": 67_108_864,
                    "record_event_id": "comm_done",
                },
            },
            {
                "ph": "X",
                "name": "cudaStreamWaitEvent",
                "cat": "sync",
                "pid": 0,
                "tid": "stream_0",
                "ts": 1000.0,
                "dur": 0.0,
                "args": {"stream": "stream_0", "wait_event_id": "comm_done"},
            },
            {
                "ph": "X",
                "name": "cutlass_bf16_gemm_tail",
                "cat": "kernel",
                "pid": 0,
                "tid": "stream_0",
                "ts": 1000.0,
                "dur": 1000.0,
                "args": {"stream": "stream_0", "dtype": "bf16"},
            },
        ]
    }

    report = replay_trace(
        trace,
        source_profile="a100",
        target_profile="b200",
        compute_precision="tensor_bf16",
    )
    proj = report["projection"]

    a100_peak = profile_roofline("a100")["peak_throughput"]["tensor_bf16"]["operations_per_second"]
    b200_peak = profile_roofline("b200")["peak_throughput"]["tensor_bf16"]["operations_per_second"]
    naive_compute_ratio = b200_peak / a100_peak
    expected_gemm = 1000.0 * (a100_peak / b200_peak)
    expected_makespan = 400.0 + expected_gemm

    assert proj["schema_version"] == PROJECTION_SCHEMA_VERSION
    assert proj["original_makespan_us"] == pytest.approx(2000.0)
    assert proj["projected_makespan_us"] == pytest.approx(expected_makespan, rel=1e-3)
    # Speedup must be strictly below naive compute peak ratio because comm is now exposed
    assert 1.0 < proj["predicted_speedup"] < naive_compute_ratio
    assert proj["original_bottleneck"] == "compute"
    assert proj["projected_bottleneck"] == "communication"
    assert proj["bottleneck_shift"] == "compute -> communication"
    assert proj["original_exposed_comm_us"] == pytest.approx(0.0)
    assert proj["projected_exposed_comm_us"] == pytest.approx(400.0 - expected_gemm, rel=1e-3)
    assert proj["exposed_comm_delta_us"] > 200.0
    assert proj["original_critical_path_breakdown"]["compute_us"] == pytest.approx(2000.0)
    assert proj["original_critical_path_breakdown"]["communication_us"] == pytest.approx(0.0)
    assert proj["projected_critical_path_breakdown"]["communication_us"] == pytest.approx(400.0)
    assert proj["projected_critical_path_breakdown"]["compute_us"] == pytest.approx(
        expected_gemm, rel=1e-3
    )
    assert proj["reliability"] == "Modeled (roofline_ratio)"

    # Privacy compliance (AGENTS.md): profile_id & architecture only, no UUIDs/physical model names
    serialized = json.dumps(proj)
    assert not _UUID_RE.search(serialized)
    assert proj["source"]["architecture"] == "Ampere"
    assert proj["target"]["architecture"] == "Blackwell"
    assert "profile_name" not in proj["source"]
    assert "profile_name" not in proj["target"]


def test_topology_upgrade_pcie_to_nvlink_shifts_bottleneck_to_compute() -> None:
    """Upgrading from slow PCIe to fast NVLink shifts the bottleneck back to compute."""

    nvlink_topo = Topology.from_mapping(_nvlink_topology_config(4))
    payload = 16 * 1024 * 1024  # 16 MiB per rank

    # Original trace recorded on slow PCIe where AllReduce dominates (2000 us vs 400 us compute)
    trace_events = []
    for rank in range(4):
        trace_events.extend(
            [
                {
                    "ph": "X",
                    "name": "matmul_layer",
                    "cat": "kernel",
                    "pid": rank,
                    "tid": "compute",
                    "ts": 0.0,
                    "dur": 400.0,
                    "args": {"stream": "compute", "dtype": "bf16"},
                },
                {
                    "ph": "X",
                    "name": "ncclAllReduce",
                    "cat": "communication",
                    "pid": rank,
                    "tid": "nccl",
                    "ts": 0.0,
                    "dur": 2000.0,
                    "args": {
                        "stream": "nccl",
                        "bytes": payload,
                        "collective_id": "ar_0",
                        "record_event_id": "ar_done",
                    },
                },
                {
                    "ph": "X",
                    "name": "cudaStreamWaitEvent",
                    "cat": "sync",
                    "pid": rank,
                    "tid": "compute",
                    "ts": 2000.0,
                    "dur": 0.0,
                    "args": {"stream": "compute", "wait_event_id": "ar_done"},
                },
                {
                    "ph": "X",
                    "name": "matmul_post",
                    "cat": "kernel",
                    "pid": rank,
                    "tid": "compute",
                    "ts": 2000.0,
                    "dur": 300.0,
                    "args": {"stream": "compute", "dtype": "bf16"},
                },
            ]
        )

    report = replay_trace(
        {"traceEvents": trace_events},
        target_topology=nvlink_topo,
    )
    proj = report["projection"]

    assert proj["original_makespan_us"] == pytest.approx(2300.0)
    assert proj["original_bottleneck"] == "communication"
    assert proj["projected_bottleneck"] == "compute"
    assert proj["bottleneck_shift"] == "communication -> compute"
    # On 3600 Gbps NVLink, 16 MiB ring AllReduce takes ~60 us (< 400 us matmul_layer),
    # so projected makespan collapses to compute path: 400 + 300 = 700 us!
    assert proj["projected_makespan_us"] == pytest.approx(700.0, rel=1e-3)
    assert proj["predicted_speedup"] == pytest.approx(2300.0 / 700.0, rel=1e-3)
    assert proj["exposed_comm_delta_us"] < -1500.0
    assert proj["reliability"] == "Modeled (topology)"


def test_topology_p2p_rerouting_and_concurrent_link_contention() -> None:
    """Two independent P2P flows sharing a PCIe switch bottleneck incur contention delay."""

    pcie_topo = Topology.from_mapping(_pcie_topology_config(4))
    payload = 4 * 1024 * 1024  # 4 MiB

    # Single P2P baseline
    single_trace = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "ncclSend",
                "cat": "communication",
                "pid": 0,
                "tid": "s0",
                "ts": 0.0,
                "dur": 100.0,
                "args": {"stream": "s0", "src_rank": 0, "dst_rank": 1, "bytes": payload},
            }
        ]
    }
    single_proj = replay_trace(single_trace, target_topology=pcie_topo)["projection"]
    assert single_proj["link_contention_applied"] is False

    # Two concurrent P2P transfers both targeting rank 1 (contending on pcie_sw0 -> node1.nic0 -> rank:1)
    contended_trace = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "ncclSend",
                "cat": "communication",
                "pid": 0,
                "tid": "s0",
                "ts": 0.0,
                "dur": 100.0,
                "args": {"stream": "s0", "src_rank": 0, "dst_rank": 1, "bytes": payload},
            },
            {
                "ph": "X",
                "name": "ncclSend",
                "cat": "communication",
                "pid": 2,
                "tid": "s0",
                "ts": 0.0,
                "dur": 100.0,
                "args": {"stream": "s0", "src_rank": 2, "dst_rank": 1, "bytes": payload},
            },
        ]
    }
    contended_proj = replay_trace(contended_trace, target_topology=pcie_topo)["projection"]
    assert contended_proj["link_contention_applied"] is True
    assert contended_proj["projected_makespan_us"] > single_proj["projected_makespan_us"]


def test_cross_stream_cuda_event_preservation_and_host_launch_bottleneck() -> None:
    """Preserves cudaEventRecord/cudaStreamWaitEvent and models host launch bottlenecks."""

    # Part A: GPU-side cross-stream cudaEventRecord -> cudaStreamWaitEvent
    sync_trace = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "cublas_gemm",
                "cat": "kernel",
                "pid": 0,
                "tid": "s1",
                "ts": 0.0,
                "dur": 500.0,
                "args": {"stream": "s1", "dtype": "bf16"},
            },
            {
                "ph": "X",
                "name": "cudaEventRecord",
                "cat": "sync",
                "pid": 0,
                "tid": "s1",
                "ts": 500.0,
                "dur": 0.0,
                "args": {"stream": "s1", "event_id": "ev_gemm"},
            },
            {
                "ph": "X",
                "name": "cudaStreamWaitEvent",
                "cat": "sync",
                "pid": 0,
                "tid": "s2",
                "ts": 500.0,
                "dur": 0.0,
                "args": {"stream": "s2", "wait_event_id": "ev_gemm"},
            },
            {
                "ph": "X",
                "name": "rmsnorm_kernel",
                "cat": "kernel",
                "pid": 0,
                "tid": "s2",
                "ts": 500.0,
                "dur": 200.0,
                "args": {"stream": "s2", "dtype": "bf16"},
            },
        ]
    }
    sync_report = replay_trace(
        sync_trace,
        source_profile="a100",
        target_profile="h100",
    )
    events_by_name = {ev["name"]: ev for ev in sync_report["events"]}
    assert sync_report["projection"]["dependency_summary"]["cuda_event"] == 1
    # rmsnorm on stream s2 must start exactly when cublas_gemm on stream s1 finishes
    assert events_by_name["rmsnorm_kernel"]["projected_start_us"] == pytest.approx(
        events_by_name["cublas_gemm"]["projected_end_us"], rel=1e-4
    )
    # Verify gemm scaled by compute ratio while rmsnorm scaled by HBM bandwidth ratio
    assert events_by_name["cublas_gemm"]["retiming_method"].startswith("roofline_compute_ratio")
    assert events_by_name["rmsnorm_kernel"]["retiming_method"] == "roofline_hbm_ratio"

    # Part B: Kineto CPU-side cudaLaunchKernel correlation + CPU-side cudaEventRecord/cudaStreamWaitEvent
    kineto_trace = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "cudaLaunchKernel",
                "cat": "cuda_runtime",
                "pid": 0,
                "tid": "cpu0",
                "ts": 0.0,
                "dur": 30.0,
                "args": {"correlation": 1},
            },
            {
                "ph": "X",
                "name": "cudaEventRecord",
                "cat": "cuda_runtime",
                "pid": 0,
                "tid": "cpu0",
                "ts": 30.0,
                "dur": 5.0,
                "args": {"stream": "7", "event_id": 99},
            },
            {
                "ph": "X",
                "name": "cudaStreamWaitEvent",
                "cat": "cuda_runtime",
                "pid": 0,
                "tid": "cpu0",
                "ts": 35.0,
                "dur": 5.0,
                "args": {"stream": "8", "event_id": 99},
            },
            {
                "ph": "X",
                "name": "cudaLaunchKernel",
                "cat": "cuda_runtime",
                "pid": 0,
                "tid": "cpu0",
                "ts": 40.0,
                "dur": 30.0,
                "args": {"correlation": 2},
            },
            {
                "ph": "X",
                "name": "cudaLaunchKernel",
                "cat": "cuda_runtime",
                "pid": 0,
                "tid": "cpu0",
                "ts": 70.0,
                "dur": 30.0,
                "args": {"correlation": 3},
            },
            {
                "ph": "X",
                "name": "gemm_k1",
                "cat": "kernel",
                "pid": 0,
                "tid": "7",
                "ts": 30.0,
                "dur": 200.0,
                "args": {"stream": "7", "correlation": 1, "dtype": "bf16"},
            },
            {
                "ph": "X",
                "name": "gemm_k2",
                "cat": "kernel",
                "pid": 0,
                "tid": "8",
                "ts": 230.0,
                "dur": 200.0,
                "args": {"stream": "8", "correlation": 2, "dtype": "bf16"},
            },
            {
                "ph": "X",
                "name": "gemm_k3",
                "cat": "kernel",
                "pid": 0,
                "tid": "8",
                "ts": 430.0,
                "dur": 200.0,
                "args": {"stream": "8", "correlation": 3, "dtype": "bf16"},
            },
        ]
    }
    kineto_report = replay_trace(
        kineto_trace,
        source_profile="a100",
        target_profile="b200",
        compute_precision="tensor_bf16",
    )
    kproj = kineto_report["projection"]
    kevents = {ev["name"]: ev for ev in kineto_report["events"]}

    assert kproj["dependency_summary"]["host_launch"] == 3
    assert kproj["dependency_summary"]["cuda_event"] == 1
    # On B200, each 200 us GEMM shrinks to ~27.7 us, faster than the 30-40 us host launch chain!
    # Therefore gemm_k2 cannot start until launch2 finishes at 70 us, and gemm_k3 waits until 100 us!
    assert kevents["gemm_k1"]["projected_start_us"] == pytest.approx(30.0)
    assert kevents["gemm_k2"]["projected_start_us"] == pytest.approx(70.0)
    assert kevents["gemm_k3"]["projected_start_us"] == pytest.approx(100.0)
    assert kproj["original_bottleneck"] == "compute"
    assert kproj["projected_bottleneck"] == "host_or_wait"
    assert kproj["bottleneck_shift"] == "compute -> host_or_wait"


def test_collective_barrier_straggler_propagation() -> None:
    """Cross-rank collective barrier aligns all ranks to the straggler's arrival time."""

    # Test automatic matching by (collective_op, sequence_index) without collective_id
    trace = {
        "traceEvents": [
            # Rank 0 (fast)
            {
                "ph": "X",
                "name": "gemm_fast_r0",
                "cat": "kernel",
                "pid": 0,
                "tid": "s0",
                "ts": 0.0,
                "dur": 100.0,
                "args": {"stream": "s0", "dtype": "bf16"},
            },
            {
                "ph": "X",
                "name": "ncclAllReduce",
                "cat": "communication",
                "pid": 0,
                "tid": "s0",
                "ts": 500.0,
                "dur": 80.0,
                "args": {"stream": "s0", "bytes": 4_194_304},
            },
            {
                "ph": "X",
                "name": "gemm_post_r0",
                "cat": "kernel",
                "pid": 0,
                "tid": "s0",
                "ts": 580.0,
                "dur": 100.0,
                "args": {"stream": "s0", "dtype": "bf16"},
            },
            # Rank 1 (straggler)
            {
                "ph": "X",
                "name": "gemm_straggler_r1",
                "cat": "kernel",
                "pid": 1,
                "tid": "s0",
                "ts": 0.0,
                "dur": 500.0,
                "args": {"stream": "s0", "dtype": "bf16"},
            },
            {
                "ph": "X",
                "name": "ncclAllReduce",
                "cat": "communication",
                "pid": 1,
                "tid": "s0",
                "ts": 500.0,
                "dur": 80.0,
                "args": {"stream": "s0", "bytes": 4_194_304},
            },
            {
                "ph": "X",
                "name": "gemm_post_r1",
                "cat": "kernel",
                "pid": 1,
                "tid": "s0",
                "ts": 580.0,
                "dur": 100.0,
                "args": {"stream": "s0", "dtype": "bf16"},
            },
        ]
    }

    report = replay_trace(
        trace,
        source_profile="a100",
        target_profile="h100",
        compute_precision="tensor_bf16",
    )
    proj = report["projection"]
    assert proj["dependency_summary"]["collective_groups"] == 1

    ar_r0 = next(
        ev for ev in report["events"] if ev["name"] == "ncclAllReduce" and ev["rank"] == 0
    )
    ar_r1 = next(
        ev for ev in report["events"] if ev["name"] == "ncclAllReduce" and ev["rank"] == 1
    )
    fast_r0 = next(ev for ev in report["events"] if ev["name"] == "gemm_fast_r0")
    slow_r1 = next(ev for ev in report["events"] if ev["name"] == "gemm_straggler_r1")

    # Both ranks must start the collective at the straggler's finish time
    assert ar_r0["projected_start_us"] == pytest.approx(slow_r1["projected_end_us"], rel=1e-4)
    assert ar_r1["projected_start_us"] == pytest.approx(slow_r1["projected_end_us"], rel=1e-4)
    # Rank 0 waits at the barrier; Rank 1 (straggler) has zero barrier wait
    assert ar_r0["barrier_wait_us"] == pytest.approx(
        slow_r1["projected_end_us"] - fast_r0["projected_end_us"], rel=1e-3
    )
    assert ar_r1["barrier_wait_us"] == pytest.approx(0.0)
    # Critical path must trace through the straggler on rank 1
    cp_names = [ev["name"] for ev in proj["critical_path_events"]]
    assert "gemm_straggler_r1" in cp_names
    assert "gemm_fast_r0" not in cp_names


def test_microbench_calibrated_vs_roofline_ratio_retiming(tmp_path: Path) -> None:
    """Microbench-calibrated retiming uses measured curves and tags Calibrated (microbench)."""

    src_mb = _make_measured_microbench(
        target_profile="a100",
        architecture="Ampere",
        cc=[8, 0],
        mem_bytes=80 * 2**30,
        gemm_tflops_bf16=200.0,
        hbm_gbps=1500.0,
        attn_compute_eff=0.50,
    )
    dst_mb = _make_measured_microbench(
        target_profile="h100",
        architecture="Hopper",
        cc=[9, 0],
        mem_bytes=80 * 2**30,
        gemm_tflops_bf16=800.0,  # 4.0x vs roofline's ~3.17x
        hbm_gbps=3000.0,  # 2.0x vs roofline's ~1.64x
        attn_compute_eff=0.80,
    )
    src_mb_path = tmp_path / "src_mb.json"
    dst_mb_path = tmp_path / "dst_mb.json"
    src_mb_path.write_text(json.dumps(src_mb), encoding="utf-8")
    dst_mb_path.write_text(json.dumps(dst_mb), encoding="utf-8")

    trace = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "cutlass_gemm",
                "cat": "kernel",
                "pid": 0,
                "tid": "s0",
                "ts": 0.0,
                "dur": 400.0,
                "args": {"stream": "s0", "dtype": "bf16", "m": 2048, "n": 4096, "k": 4096},
            },
            {
                "ph": "X",
                "name": "fused_attention",
                "cat": "kernel",
                "pid": 0,
                "tid": "s0",
                "ts": 400.0,
                "dur": 200.0,
                "args": {"stream": "s0", "dtype": "bf16"},
            },
            {
                "ph": "X",
                "name": "rmsnorm",
                "cat": "kernel",
                "pid": 0,
                "tid": "s0",
                "ts": 600.0,
                "dur": 100.0,
                "args": {"stream": "s0", "dtype": "bf16"},
            },
        ]
    }

    mb_report = replay_trace(
        trace,
        source_microbench=src_mb_path,
        target_microbench=dst_mb_path,
    )
    roof_report = replay_trace(
        trace,
        source_profile="a100",
        target_profile="h100",
        compute_precision="tensor_bf16",
    )

    mb_proj = mb_report["projection"]
    roof_proj = roof_report["projection"]
    assert mb_proj["reliability"] == "Calibrated (microbench)"
    assert roof_proj["reliability"] == "Modeled (roofline_ratio)"

    mb_events = {ev["name"]: ev for ev in mb_report["events"]}
    roof_events = {ev["name"]: ev for ev in roof_report["events"]}

    # GEMM: 800/200 = 4.0x -> 400 us -> 100 us
    assert mb_events["cutlass_gemm"]["projected_duration_us"] == pytest.approx(100.0, rel=1e-2)
    assert mb_events["cutlass_gemm"]["retiming_reliability"] == "Calibrated (microbench)"
    # RMSNorm (memory-bound): 3000/1500 = 2.0x -> 100 us -> 50 us
    assert mb_events["rmsnorm"]["projected_duration_us"] == pytest.approx(50.0, rel=1e-2)
    assert mb_events["rmsnorm"]["retiming_method"] == "microbench_hbm"
    # Roofline ratio gives distinct durations (312/989.4 for GEMM, 2039/3352 for HBM)
    assert roof_events["cutlass_gemm"]["projected_duration_us"] > mb_events["cutlass_gemm"]["projected_duration_us"] + 15.0
    assert roof_events["rmsnorm"]["projected_duration_us"] > mb_events["rmsnorm"]["projected_duration_us"] + 5.0
    assert mb_proj["projected_makespan_us"] != pytest.approx(roof_proj["projected_makespan_us"], rel=1e-2)

    # Synthetic microbench profiles must NOT be labeled Calibrated (microbench)
    synth_src = build_synthetic_microbench_profile("a100", dtypes=["bf16"])
    synth_dst = build_synthetic_microbench_profile("h100", dtypes=["bf16"])
    synth_report = replay_trace(
        trace,
        source_microbench=synth_src,
        target_microbench=synth_dst,
    )
    assert synth_report["projection"]["reliability"] == "Modeled (synthetic_profile_baseline)"


def test_emit_projected_trace_and_cli_roundtrip(tmp_path: Path) -> None:
    """CLI --emit-projected-trace outputs valid Chrome/Perfetto JSON with projected timestamps."""

    trace = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "matmul_0",
                "cat": "kernel",
                "pid": 0,
                "tid": "s0",
                "ts": 0.0,
                "dur": 600.0,
                "args": {"stream": "s0", "dtype": "bf16"},
            },
            {
                "ph": "X",
                "name": "ncclAllReduce",
                "cat": "communication",
                "pid": 0,
                "tid": "s1",
                "ts": 0.0,
                "dur": 300.0,
                "args": {
                    "stream": "s1",
                    "bytes": 8_388_608,
                    "world_size": 4,
                    "record_event_id": "e0",
                },
            },
            {
                "ph": "X",
                "name": "matmul_1",
                "cat": "kernel",
                "pid": 0,
                "tid": "s0",
                "ts": 600.0,
                "dur": 400.0,
                "args": {"stream": "s0", "dtype": "bf16", "wait_event_id": "e0"},
            },
        ]
    }
    trace_path = tmp_path / "input_trace.json"
    topo_path = tmp_path / "nvlink_topo.json"
    projected_trace_path = tmp_path / "projected_perfetto.json"
    report_path = tmp_path / "replay_report.json"

    trace_path.write_text(json.dumps(trace), encoding="utf-8")
    topo_path.write_text(json.dumps(_nvlink_topology_config(4)), encoding="utf-8")

    rc = replay_trace_main(
        [
            str(trace_path),
            "--source-profile",
            "a100",
            "--target-profile",
            "h100",
            "--target-topology",
            str(topo_path),
            "--compute-precision",
            "tensor_bf16",
            "--emit-projected-trace",
            str(projected_trace_path),
            "--json",
            str(report_path),
        ]
    )
    assert rc == 0
    assert report_path.is_file()
    assert projected_trace_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    proj = report["projection"]
    assert proj["projected_trace_path"] == str(projected_trace_path.resolve())
    assert proj["reliability"] == "Modeled (roofline_ratio + topology)"
    assert proj["predicted_speedup"] > 2.5

    perfetto = json.loads(projected_trace_path.read_text(encoding="utf-8"))
    assert perfetto["displayTimeUnit"] == "us"
    assert isinstance(perfetto["traceEvents"], list)
    assert len(perfetto["traceEvents"]) == 3
    for ev in perfetto["traceEvents"]:
        assert ev["ph"] == "X"
        assert isinstance(ev["ts"], (int, float))
        assert isinstance(ev["dur"], (int, float))
        assert ev["dur"] >= 0
        assert "pid" in ev
        assert "tid" in ev
        assert "projected_start_us" in ev["args"]
        assert "projected_duration_us" in ev["args"]
        assert "on_critical_path" in ev["args"]
        assert "reliability" in ev["args"]

    # Check emitted trace can itself be replayed by replay_trace!
    replayed = replay_trace(perfetto)
    assert replayed["summary"]["event_count"] == 3
    assert replayed["summary"]["elapsed_us"] == pytest.approx(
        proj["projected_makespan_us"], rel=1e-3
    )


def test_backward_compatibility_cluster_trace_and_validation() -> None:
    """Backward compatibility is preserved and invalid projection options raise TraceReplayError."""

    basic_trace = {
        "traceEvents": [
            {"ph": "X", "name": "matmul", "cat": "compute", "pid": 0, "ts": 0, "dur": 100}
        ]
    }
    v1_report = replay_trace(basic_trace)
    assert "projection" not in v1_report
    assert v1_report["summary"]["elapsed_us"] == 100.0

    # Missing paired profile or microbench raises TraceReplayError
    with pytest.raises(TraceReplayError, match="source_profile and target_profile"):
        replay_trace(basic_trace, source_profile="a100")
    with pytest.raises(TraceReplayError, match="source_profile and target_profile"):
        replay_trace(basic_trace, target_profile="h100")

    mb = build_synthetic_microbench_profile("a100", dtypes=["bf16"])
    with pytest.raises(TraceReplayError, match="source_microbench and target_microbench"):
        replay_trace(basic_trace, source_microbench=mb)

    # Native FakeGPU cluster operation_timeline works with project_trace + topology
    cluster_trace = {
        "schema_version": "cluster_report.v1",
        "operation_timeline": {
            "entries": [
                {
                    "index": 0,
                    "kind": "collective",
                    "operation": "all_reduce",
                    "data_type": "bf16",
                    "ranks": [0, 1, 2, 3],
                    "logical_payload_bytes": 16 * 1024 * 1024,
                    "execution_time_us": 1200.0,
                }
            ]
        },
    }
    nvlink = Topology.from_mapping(_nvlink_topology_config(4))
    cluster_proj = project_trace(cluster_trace, target_topology=nvlink)["projection"]
    assert cluster_proj["dependency_summary"]["collective_groups"] == 1
    assert cluster_proj["projected_makespan_us"] < 200.0
    assert cluster_proj["predicted_speedup"] > 5.0

    # Direct build_dependency_graph check
    dag = build_dependency_graph(v1_report["events"])
    assert dag["node_count"] == 1
    assert dag["dependency_summary"]["total_edges"] == 0
