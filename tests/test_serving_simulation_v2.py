"""Tests for plan-serving v2: multi-GPU parallelism, latency, simulation, and calibration."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from fakegpu._serving_latency import (
    estimate_decode_step_latency,
    estimate_prefill_step_latency,
    estimate_speculative_speedup,
    expected_speculative_accepted_tokens,
)
from fakegpu._serving_parallel import (
    build_serving_parallel_plan,
    estimate_serving_communication,
    estimate_vllm_cudagraph_memory,
)
from fakegpu._serving_simulator import (
    SCHEMA_VERSION as SIM_SCHEMA_VERSION,
    simulate_serving_schedule,
)
from fakegpu.calibration import (
    SERVING_LATENCY_COMPARISON_SCHEMA_VERSION,
    SERVING_LATENCY_VERIFICATION_SCHEMA_VERSION,
    compare_serving_latency_reports,
    main as calibrate_main,
    verify_serving_latency_reports,
)
from fakegpu.microbench import build_synthetic_microbench_profile
from fakegpu.serving_plan import (
    ServingPlanError,
    estimate_serving_plan,
    estimate_serving_request_set,
    main as serving_main,
)


GIB = 2**30


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4}
    for name, (dtype, shape) in tensors.items():
        elems = 1
        for dim in shape:
            elems *= dim
        nbytes = elems * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)


def _write_decoder_checkpoint(
    model_dir: Path,
    *,
    hidden_size: int = 1024,
    num_hidden_layers: int = 8,
    num_attention_heads: int = 16,
    num_key_value_heads: int = 4,
    intermediate_size: int = 2816,
    vocab_size: int = 32000,
    dtype: str = "bfloat16",
    num_local_experts: int = 0,
    num_experts_per_tok: int = 0,
    moe_intermediate_size: int = 0,
    shared_expert_intermediate_size: int = 0,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "model_type": "llama",
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "torch_dtype": dtype,
    }
    if num_local_experts > 0:
        config["num_local_experts"] = num_local_experts
        config["num_experts_per_tok"] = num_experts_per_tok or 2
        config["moe_intermediate_size"] = moe_intermediate_size or intermediate_size
        if shared_expert_intermediate_size > 0:
            config["shared_expert_intermediate_size"] = shared_expert_intermediate_size
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    st_dtype = {"bfloat16": "BF16", "float16": "F16", "float32": "F32"}[dtype]
    head_dim = hidden_size // num_attention_heads
    kv_dim = num_key_value_heads * head_dim
    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": (st_dtype, [vocab_size, hidden_size]),
        "lm_head.weight": (st_dtype, [vocab_size, hidden_size]),
    }
    for layer in range(num_hidden_layers):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.self_attn.q_proj.weight"] = (st_dtype, [hidden_size, hidden_size])
        tensors[f"{prefix}.self_attn.k_proj.weight"] = (st_dtype, [kv_dim, hidden_size])
        tensors[f"{prefix}.self_attn.v_proj.weight"] = (st_dtype, [kv_dim, hidden_size])
        tensors[f"{prefix}.self_attn.o_proj.weight"] = (st_dtype, [hidden_size, hidden_size])
        if num_local_experts > 0:
            tensors[f"{prefix}.mlp.gate.weight"] = (st_dtype, [num_local_experts, hidden_size])
            m_inter = moe_intermediate_size or intermediate_size
            for exp in range(num_local_experts):
                tensors[f"{prefix}.mlp.experts.{exp}.gate_proj.weight"] = (st_dtype, [m_inter, hidden_size])
                tensors[f"{prefix}.mlp.experts.{exp}.up_proj.weight"] = (st_dtype, [m_inter, hidden_size])
                tensors[f"{prefix}.mlp.experts.{exp}.down_proj.weight"] = (st_dtype, [hidden_size, m_inter])
            if shared_expert_intermediate_size > 0:
                tensors[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = (
                    st_dtype,
                    [shared_expert_intermediate_size, hidden_size],
                )
                tensors[f"{prefix}.mlp.shared_expert.up_proj.weight"] = (
                    st_dtype,
                    [shared_expert_intermediate_size, hidden_size],
                )
                tensors[f"{prefix}.mlp.shared_expert.down_proj.weight"] = (
                    st_dtype,
                    [hidden_size, shared_expert_intermediate_size],
                )
        else:
            tensors[f"{prefix}.mlp.gate_proj.weight"] = (st_dtype, [intermediate_size, hidden_size])
            tensors[f"{prefix}.mlp.up_proj.weight"] = (st_dtype, [intermediate_size, hidden_size])
            tensors[f"{prefix}.mlp.down_proj.weight"] = (st_dtype, [hidden_size, intermediate_size])

    _write_safetensors(model_dir / "model.safetensors", tensors)
    return model_dir


def _llama_7b_dims() -> dict[str, Any]:
    return {
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "attention_kind": "grouped_query",
        "kv_cache_layout": "separate_key_value",
        "kv_cache_elements_per_token_per_layer": 2 * 8 * 128,
        "intermediate_size": 14336,
        "vocab_size": 32000,
        "model_kind": "dense_decoder",
        "num_routed_experts": 0,
        "num_experts_per_token": 0,
        "moe_intermediate_size": 0,
        "shared_expert_intermediate_size": 0,
        "moe_layer_count": 0,
        "dense_layer_count": 32,
    }


def _draft_small_dims() -> dict[str, Any]:
    return {
        "hidden_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "attention_kind": "grouped_query",
        "kv_cache_layout": "separate_key_value",
        "kv_cache_elements_per_token_per_layer": 2 * 2 * 64,
        "intermediate_size": 1536,
        "vocab_size": 32000,
        "model_kind": "dense_decoder",
        "num_routed_experts": 0,
        "num_experts_per_token": 0,
        "moe_intermediate_size": 0,
        "shared_expert_intermediate_size": 0,
        "moe_layer_count": 0,
        "dense_layer_count": 4,
    }


# ---------------------------------------------------------------------------
# 1. Multi-GPU Parallelism, KV Head Replication, MoE EP, & vLLM CUDA Graphs
# ---------------------------------------------------------------------------


def test_tp_kv_head_replication_when_tp_exceeds_num_kv_heads(tmp_path: Path) -> None:
    model_dir = _write_decoder_checkpoint(
        tmp_path / "gqa_model",
        hidden_size=512,
        num_hidden_layers=8,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=1024,
        vocab_size=4096,
    )

    plan_tp1 = estimate_serving_plan(
        model_dir,
        active_sequences=4,
        prompt_tokens=128,
        generated_tokens=32,
        target_profile="a100",
    )
    plan_tp4 = estimate_serving_plan(
        model_dir,
        active_sequences=4,
        prompt_tokens=128,
        generated_tokens=32,
        target_profile="a100",
        tp=4,
    )
    plan_tp8 = estimate_serving_plan(
        model_dir,
        active_sequences=4,
        prompt_tokens=128,
        generated_tokens=32,
        target_profile="a100",
        tp=8,
    )

    # Backward compatibility: default plan has no "parallelism" key.
    assert "parallelism" not in plan_tp1
    assert "latency" not in plan_tp1
    assert "simulation" not in plan_tp1

    kv_tp1 = plan_tp1["kv_cache"]["decode"]["allocated_bytes"]
    kv_tp4 = plan_tp4["kv_cache"]["decode"]["allocated_bytes"]
    kv_tp8 = plan_tp8["kv_cache"]["decode"]["allocated_bytes"]

    # TP=4 splits 4 KV heads evenly -> 1/4 per rank, no replication.
    assert plan_tp4["parallelism"]["kv_cache_sharding"]["kv_heads_per_rank"] == 1
    assert plan_tp4["parallelism"]["kv_cache_sharding"]["kv_replicated"] is False
    assert kv_tp4 == kv_tp1 // 4

    # TP=8 exceeds 4 KV heads -> each rank still holds 1 KV head (2x replicated),
    # so per-rank KV equals TP=4 (NOT 1/8 of TP=1)!
    assert plan_tp8["parallelism"]["kv_cache_sharding"]["kv_heads_per_rank"] == 1
    assert plan_tp8["parallelism"]["kv_cache_sharding"]["kv_replicated"] is True
    assert plan_tp8["parallelism"]["kv_cache_sharding"]["kv_replication_factor"] == pytest.approx(2.0)
    assert kv_tp8 == kv_tp4
    # Meanwhile weights continue to shard further at TP=8 vs TP=4.
    assert plan_tp8["memory"]["parameter_bytes"] < plan_tp4["memory"]["parameter_bytes"]
    assert "tensor_parallel_communication_and_rank_imbalance" not in plan_tp8["unmodeled_components"]


def test_pp_and_moe_ep_sharding_and_alltoall_imbalance(tmp_path: Path) -> None:
    moe_dir = _write_decoder_checkpoint(
        tmp_path / "moe_model",
        hidden_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=4,
        intermediate_size=1024,
        vocab_size=4096,
        num_local_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
    )

    plan_base = estimate_serving_plan(
        moe_dir,
        active_sequences=2,
        prompt_tokens=64,
        generated_tokens=16,
        target_profile="h100",
    )
    plan_ep4_pp2 = estimate_serving_plan(
        moe_dir,
        active_sequences=2,
        prompt_tokens=64,
        generated_tokens=16,
        target_profile="h100",
        tp=2,
        pp=2,
        ep=4,
        dp=2,
        moe_imbalance_factor=1.5,
    )

    par = plan_ep4_pp2["parallelism"]
    assert par["tp"] == 2
    assert par["pp"] == 2
    assert par["ep"] == 4
    assert par["dp"] == 2
    assert par["gpus_per_replica"] == 8  # max(tp=2, ep=4) * pp=2
    assert par["total_gpus"] == 16
    assert par["weight_sharding"]["max_layers_per_stage"] == 4
    assert par["weight_sharding"]["routed_experts_per_rank"] == 2
    assert par["kv_cache_sharding"]["layers_per_rank"] == 4
    assert plan_ep4_pp2["memory"]["parameter_bytes"] < plan_base["memory"]["parameter_bytes"] // 4

    # Verify EP AllToAll communication scales with moe_imbalance_factor and PP P2P > 0.
    dims = plan_base["model"]
    comm_bal = estimate_serving_communication(
        dims, num_tokens=32, element_bytes=2, tp=2, pp=2, ep=4, moe_imbalance_factor=1.0
    )
    comm_skew = estimate_serving_communication(
        dims, num_tokens=32, element_bytes=2, tp=2, pp=2, ep=4, moe_imbalance_factor=2.0
    )
    assert comm_bal["tp"]["all_reduces_per_layer"] == 2
    assert comm_bal["ep"]["all_to_alls_per_moe_layer"] == 2
    assert comm_bal["pp"]["stage_handoffs"] == 1
    assert comm_bal["pp"]["total_us"] > 0.0
    assert comm_skew["ep"]["total_us"] > comm_bal["ep"]["total_us"]


def test_vllm_cudagraph_memory_deduction_and_speculative_support(tmp_path: Path) -> None:
    target_dir = _write_decoder_checkpoint(
        tmp_path / "target",
        hidden_size=512,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=4,
        intermediate_size=1024,
        vocab_size=4096,
    )
    draft_dir = _write_decoder_checkpoint(
        tmp_path / "draft",
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=512,
        vocab_size=4096,
    )

    cg = estimate_vllm_cudagraph_memory(
        {"num_hidden_layers": 6, "hidden_size": 512, "vocab_size": 4096},
        element_bytes=2,
        max_batch_size=20,
    )
    assert cg["captured_batch_sizes"] == [1, 2, 4, 8, 16]
    assert cg["total_bytes"] > 0

    plan_no_cg = estimate_serving_plan(
        target_dir,
        active_sequences=2,
        max_batch_size=32,
        prompt_tokens=64,
        generated_tokens=16,
        runtime="vllm",
        device_capacity_bytes=2 * GIB,
    )
    plan_with_cg = estimate_serving_plan(
        target_dir,
        active_sequences=2,
        max_batch_size=32,
        prompt_tokens=64,
        generated_tokens=16,
        runtime="vllm",
        device_capacity_bytes=2 * GIB,
        vllm_estimate_cudagraphs=True,
    )

    assert "vllm_cuda_graph_capture_memory" in plan_no_cg["unmodeled_components"]
    assert "vllm_cuda_graph_capture_memory" not in plan_with_cg["unmodeled_components"]
    assert plan_with_cg["runtime"]["configuration"]["estimate_cudagraphs"] is True
    cg_bytes = plan_with_cg["runtime"]["memory"]["cudagraph_memory"]["total_bytes"]
    assert cg_bytes > 0
    assert (
        plan_with_cg["runtime"]["memory"]["non_kv_cache_memory_bytes"]
        == plan_no_cg["runtime"]["memory"]["non_kv_cache_memory_bytes"] + cg_bytes
    )
    assert (
        plan_with_cg["runtime"]["kv_cache"]["num_gpu_blocks"]
        < plan_no_cg["runtime"]["kv_cache"]["num_gpu_blocks"]
    )

    # Generic runtime rejects vllm_estimate_cudagraphs.
    with pytest.raises(ServingPlanError, match="require runtime='vllm'"):
        estimate_serving_plan(
            target_dir,
            active_sequences=1,
            prompt_tokens=64,
            vllm_estimate_cudagraphs=True,
        )

    # Speculative decoding is now supported under runtime="vllm".
    plan_vllm_spec = estimate_serving_plan(
        target_dir,
        draft_model_dir=draft_dir,
        speculative_tokens=4,
        speculative_acceptance_rate=0.75,
        active_sequences=2,
        max_batch_size=32,
        prompt_tokens=64,
        generated_tokens=16,
        runtime="vllm",
        target_profile="a100",
        estimate_latency=True,
    )
    assert plan_vllm_spec["runtime"]["engine"] == "vllm"
    assert plan_vllm_spec["speculative_decoding"]["enabled"] is True
    assert plan_vllm_spec["latency"]["speculative_decoding"]["speedup"] > 0.0


# ---------------------------------------------------------------------------
# 2. Per-Iteration Latency & Speculative Speedup
# ---------------------------------------------------------------------------


def test_prefill_compute_bound_vs_decode_memory_bound_and_microbench() -> None:
    dims = _llama_7b_dims()
    prefill = estimate_prefill_step_latency(
        "a100",
        dims,
        batch_size=1,
        chunk_tokens=2048,
        kv_length=2048,
        dtype="bf16",
    )
    decode = estimate_decode_step_latency(
        "a100",
        dims,
        active_kv_lengths=[2048],
        dtype="bf16",
    )

    assert prefill["bottleneck"] == "compute"
    assert decode["bottleneck"] == "memory"
    assert prefill["reliability"] == "Modeled (analytical)"
    assert decode["reliability"] == "Modeled (analytical)"
    for key in (
        "linear_us",
        "attention_us",
        "moe_us",
        "memory_ops_us",
        "communication_us",
        "overhead_us",
    ):
        assert key in prefill["breakdown_us"]
        assert key in decode["breakdown_us"]
    assert prefill["total_time_ms"] > decode["total_time_ms"]

    # Microbench-calibrated path vs extrapolated path.
    mb_measured = build_synthetic_microbench_profile("a100", dtypes=("bf16",))
    mb_measured["provenance"]["calibration_mode"] = "measured_cuda"
    mb_measured["provenance"]["reliability_label"] = "Calibrated (microbench)"

    # In-hull prefill chunk on matching profile -> Calibrated or Extrapolated depending on shape hull.
    prefill_mb = estimate_prefill_step_latency(
        "a100",
        dims,
        batch_size=1,
        chunk_tokens=512,
        kv_length=512,
        dtype="bf16",
        microbench=mb_measured,
    )
    assert prefill_mb["reliability"] in {
        "Calibrated (microbench)",
        "Modeled (extrapolated)",
    }

    # Mismatched microbench profile (h100 microbench applied to a100) -> Modeled (extrapolated).
    mb_h100 = build_synthetic_microbench_profile("h100", dtypes=("bf16",))
    mb_h100["provenance"]["calibration_mode"] = "measured_cuda"
    decode_mismatch = estimate_decode_step_latency(
        "a100",
        dims,
        active_kv_lengths=[512],
        dtype="bf16",
        microbench=mb_h100,
    )
    assert decode_mismatch["reliability"] == "Modeled (extrapolated)"
    assert decode_mismatch["extrapolated"] is True
    assert decode_mismatch["warnings"]


def test_speculative_decoding_real_speedup_and_large_batch_degradation() -> None:
    target = _llama_7b_dims()
    draft = _draft_small_dims()

    assert expected_speculative_accepted_tokens(5, 1.0) == pytest.approx(6.0)
    assert expected_speculative_accepted_tokens(5, 0.8) == pytest.approx(
        (1.0 - 0.8**6) / (1.0 - 0.8)
    )

    # Small batch (memory-bound): strong positive speedup.
    small_batch = estimate_speculative_speedup(
        "a100",
        target,
        draft,
        batch_size=1,
        kv_length=512,
        speculative_tokens=5,
        acceptance_rate=0.85,
        target_dtype="bf16",
        draft_dtype="bf16",
    )
    assert small_batch["speedup"] > 1.5
    assert small_batch["degraded"] is False
    assert small_batch["tpot_spec_ms"] < small_batch["tpot_base_ms"]

    # Large batch (compute-bound verification) + moderate acceptance -> degradation warning!
    large_batch = estimate_speculative_speedup(
        "a100",
        target,
        draft,
        batch_size=128,
        kv_length=512,
        speculative_tokens=5,
        acceptance_rate=0.35,
        target_dtype="bf16",
        draft_dtype="bf16",
    )
    assert large_batch["speedup"] < 1.0
    assert large_batch["degraded"] is True
    assert large_batch["tpot_spec_ms"] > large_batch["tpot_base_ms"]
    assert any("degrades TPOT" in w for w in large_batch["warnings"])


# ---------------------------------------------------------------------------
# 3. Discrete-Event Continuous Batching Scheduler Simulator
# ---------------------------------------------------------------------------


def test_simulator_chunked_prefill_and_deterministic_seed() -> None:
    dims = _llama_7b_dims()
    sim_a = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=512,
        block_size=16,
        max_num_batched_tokens=128,
        max_num_seqs=16,
        arrival_rate_rps=5.0,
        num_requests=10,
        prompt_tokens=384,  # Requires 3 chunks of 128 tokens each
        generated_tokens=8,
        seed=123,
    )
    sim_b = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=512,
        block_size=16,
        max_num_batched_tokens=128,
        max_num_seqs=16,
        arrival_rate_rps=5.0,
        num_requests=10,
        prompt_tokens=384,
        generated_tokens=8,
        seed=123,
    )

    assert sim_a["schema_version"] == SIM_SCHEMA_VERSION
    assert sim_a["summary"] == sim_b["summary"]
    assert sim_a["summary"]["completed_requests"] == 10
    # 10 requests * (3 prefill chunks + 7 decode steps) => at least 20+ iterations
    assert sim_a["summary"]["total_iterations"] >= 20
    for key in ("p50", "p90", "p95", "p99", "mean"):
        assert key in sim_a["summary"]["ttft_ms"]
        assert key in sim_a["summary"]["tpot_ms"]
        assert key in sim_a["summary"]["e2e_latency_ms"]
    assert sim_a["summary"]["output_tokens_per_second"] > 0.0
    assert sim_a["summary"]["input_tokens_per_second"] > 0.0
    assert sim_a["reliability"] == "Modeled (analytical)"


def test_simulator_prefix_cache_lru_hits_and_eviction() -> None:
    dims = _llama_7b_dims()
    # Sequential requests sharing a 128-token prefix (8 full blocks of 16).
    requests_hit = [
        {
            "id": f"r{i}",
            "prompt_tokens": 160,
            "generated_tokens": 4,
            "arrival_time_ms": float(i * 500),
            "prefix_group": "sys_prompt",
            "shared_prefix_tokens": 128,
        }
        for i in range(4)
    ]
    sim_cached = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=64,
        block_size=16,
        max_num_batched_tokens=512,
        max_num_seqs=8,
        requests=requests_hit,
    )
    sim_uncached = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=64,
        block_size=16,
        max_num_batched_tokens=512,
        max_num_seqs=8,
        requests=[
            {
                "id": f"r{i}",
                "prompt_tokens": 160,
                "generated_tokens": 4,
                "arrival_time_ms": float(i * 500),
            }
            for i in range(4)
        ],
    )

    # First request populates 8 prefix blocks; next 3 requests all hit -> 24/32 = 0.75 hit rate!
    assert sim_cached["summary"]["prefix_cache_hit_rate"] == pytest.approx(0.75)
    assert sim_cached["summary"]["prefix_cache_hits"] == 24
    assert sim_cached["requests"][0]["prefix_hit_tokens"] == 0
    assert sim_cached["requests"][1]["prefix_hit_tokens"] == 128
    assert (
        sim_cached["summary"]["ttft_ms"]["p50"]
        < sim_uncached["summary"]["ttft_ms"]["p50"]
    )

    # Tight KV pool (12 blocks): r0 caches 8 prefix blocks, r1 needs 11 uncached blocks -> evicts LRU!
    requests_evict = [
        {
            "id": "p0",
            "prompt_tokens": 144,  # 9 blocks (8 prefix + 1 private)
            "generated_tokens": 2,
            "arrival_time_ms": 0.0,
            "prefix_group": "grpA",
            "shared_prefix_tokens": 128,
        },
        {
            "id": "evictor",
            "prompt_tokens": 176,  # 11 blocks, forces eviction of grpA LRU blocks
            "generated_tokens": 2,
            "arrival_time_ms": 500.0,
        },
        {
            "id": "p1",
            "prompt_tokens": 144,
            "generated_tokens": 2,
            "arrival_time_ms": 1500.0,
            "prefix_group": "grpA",
            "shared_prefix_tokens": 128,
        },
    ]
    sim_evict = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=12,
        block_size=16,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        requests=requests_evict,
    )
    assert sim_evict["summary"]["completed_requests"] == 3
    assert sim_evict["summary"]["prefix_cache_evictions"] > 0
    # Because block 0 (oldest LRU) was evicted, p1 misses prefix match.
    assert sim_evict["requests"][2]["prefix_hit_tokens"] < 128


def test_simulator_preemption_recompute_and_swap_modes() -> None:
    dims = _llama_7b_dims()
    # 4 concurrent requests arrive together: each starts with 2 blocks (32 prompt tokens)
    # = 8 blocks total (fits in 10 blocks!), then each generates 48 tokens (+3 blocks each -> 20 blocks total).
    # Forces preemption under num_gpu_blocks=10!
    tight_requests = [
        {
            "id": f"tight_{i}",
            "prompt_tokens": 32,
            "generated_tokens": 48,
            "arrival_time_ms": 0.0,
        }
        for i in range(4)
    ]

    sim_recompute = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=10,
        block_size=16,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        requests=tight_requests,
        preemption_mode="recompute",
    )
    sim_swap = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=10,
        block_size=16,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        requests=tight_requests,
        preemption_mode="swap",
    )

    assert sim_recompute["summary"]["completed_requests"] == 4
    assert sim_recompute["summary"]["preemption_count"] > 0
    assert sim_recompute["summary"]["swap_out_count"] == 0
    assert sim_recompute["summary"]["peak_kv_utilization"] == pytest.approx(1.0)

    assert sim_swap["summary"]["completed_requests"] == 4
    assert sim_swap["summary"]["preemption_count"] > 0
    assert sim_swap["summary"]["swap_out_count"] > 0
    assert sim_swap["summary"]["total_swap_time_ms"] > 0.0


def test_simulator_qps_saturation_behavior() -> None:
    dims = _llama_7b_dims()
    low_qps = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=256,
        block_size=16,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        arrival_rate_rps=0.5,
        num_requests=16,
        prompt_tokens=256,
        generated_tokens=32,
        seed=42,
    )
    high_qps = simulate_serving_schedule(
        "a100",
        dims,
        num_gpu_blocks=256,
        block_size=16,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        arrival_rate_rps=100.0,
        num_requests=24,
        prompt_tokens=256,
        generated_tokens=32,
        seed=42,
    )

    assert low_qps["summary"]["saturated"] is False
    assert high_qps["summary"]["saturated"] is True
    assert high_qps["summary"]["ttft_ms"]["p95"] > low_qps["summary"]["ttft_ms"]["p95"]
    assert high_qps["summary"]["queue_wait_ms"]["mean"] > low_qps["summary"]["queue_wait_ms"]["mean"]


# ---------------------------------------------------------------------------
# 4. plan-serving CLI & calibrate compare/verify-serving-latency
# ---------------------------------------------------------------------------


def test_plan_serving_cli_with_tp_latency_and_simulation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_dir = _write_decoder_checkpoint(
        tmp_path / "model",
        hidden_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=4,
        intermediate_size=1024,
        vocab_size=4096,
    )
    out_json = tmp_path / "plan_v2.json"

    rc = serving_main(
        [
            "--model-dir",
            str(model_dir),
            "--active-sequences",
            "4",
            "--prompt-tokens",
            "128",
            "--generated-tokens",
            "16",
            "--target-profile",
            "a100",
            "--tp",
            "2",
            "--estimate-latency",
            "--simulate-schedule",
            "--arrival-rate",
            "4.0",
            "--num-sim-requests",
            "8",
            "--preemption-mode",
            "recompute",
            "--sim-seed",
            "7",
            "--json",
            str(out_json),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "parallelism: TP=2" in stdout
    assert "latency estimate:" in stdout
    assert "schedule simulation:" in stdout

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["parallelism"]["tp"] == 2
    assert report["latency"]["ttft_ms"] > 0.0
    assert report["latency"]["tpot_ms"] > 0.0
    assert report["simulation"]["schema_version"] == SIM_SCHEMA_VERSION
    assert report["simulation"]["summary"]["completed_requests"] == 8

    # Also test --requests manifest with arrival_time_ms.
    manifest_path = tmp_path / "requests.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "fakegpu.serving_requests.v1",
                "requests": [
                    {
                        "id": "req-1",
                        "prompt_tokens": 64,
                        "generated_tokens": 8,
                        "arrival_time_ms": 0.0,
                    },
                    {
                        "id": "req-2",
                        "prompt_tokens": 96,
                        "generated_tokens": 8,
                        "arrival_time_ms": 25.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_out = tmp_path / "manifest_sim.json"
    rc2 = serving_main(
        [
            "--model-dir",
            str(model_dir),
            "--requests",
            str(manifest_path),
            "--target-profile",
            "a100",
            "--simulate-schedule",
            "--json",
            str(manifest_out),
        ]
    )
    assert rc2 == 0
    manifest_report = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert manifest_report["simulation"]["summary"]["completed_requests"] == 2
    assert manifest_report["simulation"]["requests"][1]["arrival_time_ms"] == 25.0
    capsys.readouterr()


def _synthetic_benchmark_serving_report(
    *,
    ttft_ms_values: list[float],
    tpot_ms_values: list[float],
    completion_tokens_per_req: int,
    output_tps: float,
) -> dict[str, Any]:
    reqs = []
    for idx, (ttft_ms, tpot_ms) in enumerate(zip(ttft_ms_values, tpot_ms_values)):
        first_s = ttft_ms / 1_000.0
        e2e_s = first_s + max(0, completion_tokens_per_req - 1) * (tpot_ms / 1_000.0)
        reqs.append(
            {
                "request_id": f"req_{idx:04d}",
                "status": "succeeded",
                "first_nonempty_text_seconds": first_s,
                "end_to_end_seconds": e2e_s,
                "usage": {
                    "prompt_tokens": 128,
                    "completion_tokens": completion_tokens_per_req,
                },
            }
        )
    total_tokens = len(reqs) * completion_tokens_per_req
    wall_s = total_tokens / output_tps
    return {
        "schema_version": "fakegpu.online_serving_benchmark.v1",
        "status": "complete",
        "rounds": [
            {
                "round_index": 1,
                "wall_seconds": wall_s,
                "succeeded": len(reqs),
                "failed": 0,
                "completion_tokens": total_tokens,
                "successful_completion_tokens_per_wall_second": output_tps,
                "requests": reqs,
            }
        ],
    }


def test_calibrate_compare_and_verify_serving_latency_pass_fail_and_false_safe(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_dir = _write_decoder_checkpoint(
        tmp_path / "model",
        hidden_size=512,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=4,
        intermediate_size=1024,
        vocab_size=4096,
    )
    pred = estimate_serving_plan(
        model_dir,
        active_sequences=4,
        prompt_tokens=128,
        generated_tokens=16,
        target_profile="a100",
        simulate_schedule=True,
        arrival_rate=4.0,
        num_sim_requests=8,
        sim_seed=42,
    )
    sim_sum = pred["simulation"]["summary"]
    sim_reqs = pred["simulation"]["requests"]
    pred_ttft = sim_sum["ttft_ms"]["p50"]
    pred_tpot = sim_sum["tpot_ms"]["p50"]
    pred_tps = sim_sum["output_tokens_per_second"]

    # 1. Passing observation (each request within ~4% of simulated TTFT/TPOT, meets SLA).
    obs_pass = _synthetic_benchmark_serving_report(
        ttft_ms_values=[r["ttft_ms"] * 1.04 for r in sim_reqs],
        tpot_ms_values=[r["tpot_ms"] * 1.03 for r in sim_reqs],
        completion_tokens_per_req=16,
        output_tps=pred_tps * 0.96,
    )
    pred_path = tmp_path / "pred.json"
    obs_pass_path = tmp_path / "obs_pass.json"
    comp_pass_path = tmp_path / "comp_pass.json"
    verify_pass_path = tmp_path / "verify_pass.json"
    pred_path.write_text(json.dumps(pred), encoding="utf-8")
    obs_pass_path.write_text(json.dumps(obs_pass), encoding="utf-8")

    sla_ttft_pass = pred_ttft * 2.0
    sla_tpot_pass = pred_tpot * 2.0
    assert (
        calibrate_main(
            [
                "compare-serving-latency",
                str(pred_path),
                str(obs_pass_path),
                "--ttft-sla-ms",
                str(sla_ttft_pass),
                "--tpot-sla-ms",
                str(sla_tpot_pass),
                "--json",
                str(comp_pass_path),
            ]
        )
        == 0
    )
    comp_pass = json.loads(comp_pass_path.read_text(encoding="utf-8"))
    assert comp_pass["schema_version"] == SERVING_LATENCY_COMPARISON_SCHEMA_VERSION
    assert comp_pass["summary"]["false_safe_count"] == 0
    assert comp_pass["summary"]["max_ttft_error_percent"] < 15.0

    assert (
        calibrate_main(
            [
                "verify-serving-latency",
                str(comp_pass_path),
                "--max-ttft-error-percent",
                "25",
                "--max-tpot-error-percent",
                "25",
                "--max-throughput-error-percent",
                "25",
                "--ttft-sla-ms",
                str(sla_ttft_pass),
                "--tpot-sla-ms",
                str(sla_tpot_pass),
                "--json",
                str(verify_pass_path),
            ]
        )
        == 0
    )
    verify_pass = json.loads(verify_pass_path.read_text(encoding="utf-8"))
    assert verify_pass["schema_version"] == SERVING_LATENCY_VERIFICATION_SCHEMA_VERSION
    assert verify_pass["status"] == "passed"
    assert verify_pass["metrics"]["false_safe_count"] == 0

    # 2. Failing relative-error + SLA false-safe case:
    # Predicted TTFT <= SLA, but observed TTFT is 3x higher (exceeds SLA -> false-safe!).
    obs_fail = _synthetic_benchmark_serving_report(
        ttft_ms_values=[pred_ttft * 3.0] * 8,
        tpot_ms_values=[pred_tpot * 2.5] * 8,
        completion_tokens_per_req=16,
        output_tps=pred_tps * 0.4,
    )
    obs_fail_path = tmp_path / "obs_fail.json"
    verify_fail_path = tmp_path / "verify_fail.json"
    obs_fail_path.write_text(json.dumps(obs_fail), encoding="utf-8")

    # Pass prediction + observation directly to verify-serving-latency CLI.
    sla_ttft_tight = sim_sum["ttft_ms"]["p95"] * 1.1
    sla_tpot_tight = sim_sum["tpot_ms"]["p95"] * 1.1
    rc_fail = calibrate_main(
        [
            "verify-serving-latency",
            str(pred_path),
            str(obs_fail_path),
            "--max-ttft-error-percent",
            "20",
            "--max-tpot-error-percent",
            "20",
            "--max-throughput-error-percent",
            "20",
            "--ttft-sla-ms",
            str(sla_ttft_tight),
            "--tpot-sla-ms",
            str(sla_tpot_tight),
            "--max-false-safe-count",
            "0",
            "--json",
            str(verify_fail_path),
        ]
    )
    assert rc_fail == 1
    verify_fail = json.loads(verify_fail_path.read_text(encoding="utf-8"))
    assert verify_fail["status"] == "failed"
    failed_gates = {f["gate"] for f in verify_fail["failures"]}
    assert "max_ttft_error_percent" in failed_gates
    assert "max_tpot_error_percent" in failed_gates
    assert "max_throughput_error_percent" in failed_gates
    assert "max_false_safe_count" in failed_gates
    assert verify_fail["metrics"]["false_safe_count"] == 2
    capsys.readouterr()
