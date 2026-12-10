"""Tests for 4D distributed training step-time model, overlap scheduling,
``fakegpu recommend-parallel`` Pareto search, and ``plan-training --estimate-time``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fakegpu.microbench import build_synthetic_microbench_profile
from fakegpu.parallel_search import (
    SCHEMA_VERSION as RECOMMEND_SCHEMA_VERSION,
    ParallelSearchError,
    recommend_parallel_strategies,
)
from fakegpu.performance_model import profile_roofline
from fakegpu.training_perf import (
    SCHEMA_VERSION as PERF_SCHEMA_VERSION,
    TrainingPerfError,
    estimate_training_step_performance,
)
from fakegpu.training_plan import (
    TrainingPlanError,
    estimate_training_plan,
    normalize_training_config,
)


ROOT = Path(__file__).resolve().parents[1]

LLAMA_7B_CONFIG = {
    "num_hidden_layers": 32,
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 32000,
    "tie_word_embeddings": False,
}

MOE_8X7B_CONFIG = {
    "num_hidden_layers": 32,
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "moe_intermediate_size": 14336,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 32000,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "tie_word_embeddings": False,
}


def _run_fakegpu(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        str(ROOT)
        if not env.get("PYTHONPATH")
        else str(ROOT) + os.pathsep + env["PYTHONPATH"]
    )
    env.setdefault("XONSH_HISTORY_BACKEND", "dummy")
    return subprocess.run(
        [sys.executable, "-m", "fakegpu", *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
    )


# ---------------------------------------------------------------------------
# 1. 4D Training Step-Time & Overlap Model (fakegpu/training_perf.py)
# ---------------------------------------------------------------------------


def test_training_perf_schema_breakdown_and_mfu_formula() -> None:
    report = estimate_training_step_performance(
        profile_id="a100",
        model_config=LLAMA_7B_CONFIG,
        dp=4,
        tp=2,
        pp=1,
        cp=1,
        ep=1,
        sharding_strategy="fsdp_full_shard",
        sequence_parallel=True,
        activation_checkpointing="none",
        micro_batch_size=2,
        grad_accum_steps=4,
        sequence_length=2048,
        dtype="bf16",
    )

    assert report["schema_version"] == PERF_SCHEMA_VERSION
    assert report["profile_id"] == "a100"
    assert report["architecture"] == "Ampere"
    assert report["reliability"] == "Modeled (analytical)"
    assert report["tokens_per_step"] == 4 * 2 * 4 * 2048
    assert report["tokens_per_second_total"] > 0
    assert report["tokens_per_second_per_gpu"] == pytest.approx(
        report["tokens_per_second_total"] / 8, rel=1e-3
    )

    breakdown = report["breakdown_ms"]
    expected_keys = {
        "compute_fwd",
        "compute_bwd",
        "recompute",
        "tp_comm_exposed",
        "dp_comm_exposed",
        "pp_bubble",
        "pp_p2p",
        "cp_comm_exposed",
        "ep_comm_exposed",
        "optimizer_step",
    }
    assert set(breakdown.keys()) == expected_keys
    assert sum(breakdown.values()) == pytest.approx(report["step_time_ms"], abs=0.05)

    # Verify MFU formula: 6 * active_params * tokens_per_step / (step_time_s * total_gpus * peak_flops)
    peak_flops = profile_roofline("a100")["peak_throughput"]["tensor_bf16"]["operations_per_second"]
    expected_mfu = (
        100.0
        * (6.0 * report["model"]["active_params"] * report["tokens_per_step"])
        / ((report["step_time_ms"] / 1000.0) * 8 * peak_flops)
    )
    assert report["mfu_percent"] == pytest.approx(expected_mfu, rel=1e-2)
    # Without activation checkpointing, HFU equals MFU
    assert report["hfu_percent"] == pytest.approx(report["mfu_percent"], rel=1e-4)

    # Privacy check: no physical hardware identity keys
    serialized = json.dumps(report)
    for forbidden in ("gpu_uuid", "serial_number", "hostname", "pci_bus_id"):
        assert forbidden not in serialized


def test_training_perf_fsdp_and_zero3_overlap_hides_dp_communication() -> None:
    for strategy in ("fsdp_full_shard", "zero3"):
        report = estimate_training_step_performance(
            profile_id="a100",
            model_config=LLAMA_7B_CONFIG,
            dp=8,
            tp=1,
            pp=1,
            sharding_strategy=strategy,
            micro_batch_size=2,
            grad_accum_steps=2,
            sequence_length=2048,
            dtype="bf16",
            platform="hgx-a100-8",
        )
        ov = report["overlap_summary_ms"]
        assert ov["dp_comm_unoverlapped_ms"] > 0.0
        assert ov["dp_comm_exposed_ms"] > 0.0  # first AG + tail RS are always exposed
        assert ov["dp_comm_exposed_ms"] < ov["dp_comm_unoverlapped_ms"]
        assert ov["dp_comm_hidden_ms"] > 0.0


def test_training_perf_async_tp_overlap_reduces_exposed_tp_comm() -> None:
    sync_tp = estimate_training_step_performance(
        profile_id="h100",
        model_config=LLAMA_7B_CONFIG,
        dp=1,
        tp=8,
        pp=1,
        sequence_parallel=True,
        async_tp_overlap=0.0,
        micro_batch_size=2,
        grad_accum_steps=1,
        sequence_length=2048,
        dtype="bf16",
    )
    async_tp = estimate_training_step_performance(
        profile_id="h100",
        model_config=LLAMA_7B_CONFIG,
        dp=1,
        tp=8,
        pp=1,
        sequence_parallel=True,
        async_tp_overlap=0.6,
        micro_batch_size=2,
        grad_accum_steps=1,
        sequence_length=2048,
        dtype="bf16",
    )
    assert async_tp["breakdown_ms"]["tp_comm_exposed"] < sync_tp["breakdown_ms"]["tp_comm_exposed"]
    assert async_tp["step_time_ms"] < sync_tp["step_time_ms"]
    assert async_tp["overlap_summary_ms"]["tp_comm_hidden_ms"] > 0.0


def test_training_perf_pp_schedules_reduce_bubble() -> None:
    common = dict(
        profile_id="a100",
        model_config=LLAMA_7B_CONFIG,
        dp=1,
        tp=2,
        pp=4,
        micro_batch_size=2,
        grad_accum_steps=8,
        sequence_length=2048,
        dtype="bf16",
    )
    r_1f1b = estimate_training_step_performance(**common, pp_schedule="1f1b")
    r_gpipe = estimate_training_step_performance(**common, pp_schedule="gpipe")
    r_interleaved = estimate_training_step_performance(
        **common, pp_schedule="interleaved_1f1b", pp_virtual_stages=4
    )
    r_zb = estimate_training_step_performance(**common, pp_schedule="zerobubble")

    assert r_1f1b["theoretical_pipeline_bubble_ratio"] == pytest.approx(3 / 11, rel=1e-4)
    assert r_gpipe["theoretical_pipeline_bubble_ratio"] == pytest.approx(3 / 11, rel=1e-4)
    assert r_interleaved["theoretical_pipeline_bubble_ratio"] == pytest.approx(3 / 35, rel=1e-4)
    assert r_zb["theoretical_pipeline_bubble_ratio"] == pytest.approx(3 / 27, rel=1e-4)

    assert r_interleaved["breakdown_ms"]["pp_bubble"] < r_1f1b["breakdown_ms"]["pp_bubble"]
    assert r_zb["breakdown_ms"]["pp_bubble"] < r_1f1b["breakdown_ms"]["pp_bubble"]
    assert r_interleaved["pipeline_bubble_ratio"] < r_1f1b["pipeline_bubble_ratio"]
    assert r_zb["pipeline_bubble_ratio"] < r_1f1b["pipeline_bubble_ratio"]
    assert r_1f1b["breakdown_ms"]["pp_p2p"] > 0.0


def test_training_perf_activation_checkpointing_recompute_and_hfu() -> None:
    common = dict(
        profile_id="a100",
        model_config=LLAMA_7B_CONFIG,
        dp=4,
        tp=2,
        pp=1,
        sharding_strategy="zero2",
        micro_batch_size=2,
        grad_accum_steps=2,
        sequence_length=2048,
        dtype="bf16",
    )
    r_none = estimate_training_step_performance(**common, activation_checkpointing="none")
    r_sel = estimate_training_step_performance(**common, activation_checkpointing="selective")
    r_full = estimate_training_step_performance(**common, activation_checkpointing="full")

    assert r_none["breakdown_ms"]["recompute"] == 0.0
    assert 0.0 < r_sel["breakdown_ms"]["recompute"] < r_full["breakdown_ms"]["recompute"]
    assert r_full["step_time_ms"] > r_sel["step_time_ms"] > r_none["step_time_ms"]

    # Full recompute adds ~2N FLOPs -> HFU = (8/6) * MFU > MFU
    assert r_full["hfu_percent"] > r_full["mfu_percent"]
    assert r_full["hfu_percent"] / r_full["mfu_percent"] == pytest.approx(8.0 / 6.0, rel=1e-3)
    assert r_sel["hfu_percent"] > r_sel["mfu_percent"]


def test_training_perf_cp_ring_vs_ulysses() -> None:
    common = dict(
        profile_id="h100",
        model_config=LLAMA_7B_CONFIG,
        dp=1,
        tp=2,
        pp=1,
        cp=4,
        micro_batch_size=1,
        grad_accum_steps=1,
        sequence_length=16384,
        dtype="bf16",
        platform="hgx-h100-8",
    )
    r_ring = estimate_training_step_performance(**common, cp_mode="ring")
    r_ulysses = estimate_training_step_performance(**common, cp_mode="ulysses")

    # Ring overlaps KV P2P with long-context attention compute
    assert r_ring["overlap_summary_ms"]["cp_comm_unoverlapped_ms"] > 0.0
    assert (
        r_ring["overlap_summary_ms"]["cp_comm_exposed_ms"]
        < r_ring["overlap_summary_ms"]["cp_comm_unoverlapped_ms"]
    )
    # Ulysses exposes AllToAll without overlapping attention
    assert r_ulysses["breakdown_ms"]["cp_comm_exposed"] > 0.0
    assert r_ulysses["overlap_summary_ms"]["cp_comm_exposed_ms"] == pytest.approx(
        r_ulysses["overlap_summary_ms"]["cp_comm_unoverlapped_ms"], rel=1e-4
    )
    # For long context on NVLink, Ring exposes less CP comm than Ulysses
    assert r_ring["breakdown_ms"]["cp_comm_exposed"] < r_ulysses["breakdown_ms"]["cp_comm_exposed"]


def test_training_perf_moe_ep_imbalance_increases_straggler_time() -> None:
    common = dict(
        profile_id="h100",
        model_config=MOE_8X7B_CONFIG,
        dp=4,
        tp=2,
        pp=1,
        ep=4,
        sharding_strategy="fsdp_full_shard",
        micro_batch_size=2,
        grad_accum_steps=2,
        sequence_length=2048,
        dtype="bf16",
    )
    r_balanced = estimate_training_step_performance(**common, moe_imbalance_factor=1.0)
    r_skewed = estimate_training_step_performance(**common, moe_imbalance_factor=1.6)

    assert r_balanced["breakdown_ms"]["ep_comm_exposed"] > 0.0
    assert r_skewed["breakdown_ms"]["ep_comm_exposed"] > r_balanced["breakdown_ms"]["ep_comm_exposed"]
    assert r_skewed["step_time_ms"] > r_balanced["step_time_ms"]
    assert r_skewed["mfu_percent"] < r_balanced["mfu_percent"]


def test_training_perf_loads_model_dir_and_microbench_profile(tmp_path: Path) -> None:
    model_dir = tmp_path / "llama-tiny"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(LLAMA_7B_CONFIG), encoding="utf-8")

    mb = build_synthetic_microbench_profile("a100", dtypes=("bf16",))
    mb_path = tmp_path / "mb.json"
    mb_path.write_text(json.dumps(mb), encoding="utf-8")

    report = estimate_training_step_performance(
        profile_id="a100",
        model_dir=model_dir,
        dp=4,
        tp=2,
        pp=1,
        sharding_strategy="zero2",
        micro_batch_size=2,
        grad_accum_steps=2,
        sequence_length=2048,
        dtype="bf16",
        microbench=mb_path,
    )
    assert report["model"]["num_layers"] == 32
    assert report["model"]["hidden_size"] == 4096
    assert report["reliability"] in {
        "Modeled (synthetic_profile_baseline)",
        "Modeled (extrapolated)",
    }


def test_training_perf_validation_errors() -> None:
    with pytest.raises(TrainingPerfError, match="divisible by tp"):
        estimate_training_step_performance(
            profile_id="a100",
            model_config=LLAMA_7B_CONFIG,
            tp=3,
        )
    with pytest.raises(TrainingPerfError, match="Mixture-of-Experts"):
        estimate_training_step_performance(
            profile_id="a100",
            model_config=LLAMA_7B_CONFIG,
            dp=4,
            ep=2,
        )


# ---------------------------------------------------------------------------
# 2. Parallel Strategy Search & CLI (fakegpu/parallel_search.py)
# ---------------------------------------------------------------------------


def test_recommend_parallel_filters_oom_and_returns_pareto_drafts() -> None:
    # 7B model on 8x 24GB (l4) GPUs: replicated bf16 (~112 GB states) must be filtered out as OOM,
    # while sharded/PP + checkpointing configs fit cleanly (~16 GB/GPU).
    report = recommend_parallel_strategies(
        profile_id="l4",
        gpus_per_node=8,
        nodes=1,
        model_config=LLAMA_7B_CONFIG,
        global_batch_tokens=65_536,
        sequence_length=2048,
        dtype="bf16",
        memory_headroom_ratio=0.1,
        top_k=5,
    )

    assert report["schema_version"] == RECOMMEND_SCHEMA_VERSION
    assert report["architecture"] == "Ada"
    summary = report["search_summary"]
    assert summary["candidates_evaluated"] > 0
    assert summary["oom_filtered_count"] > 0
    assert summary["feasible_count"] > 0
    assert summary["pareto_count"] >= 1
    assert 1 <= len(report["recommendations"]) <= 5

    # Every feasible recommendation fits within usable memory and has valid draft config
    usable = report["cluster"]["usable_memory_bytes"]
    for rec in report["recommendations"]:
        assert rec["memory"]["effective_peak_bytes"] <= usable
        assert rec["memory"]["headroom_ratio"] >= 0.1 - 1e-6
        p = rec["parallelism"]
        assert p["tp"] * p["pp"] * p["dp"] * p["cp"] == 8
        assert (
            p["dp"] * p["micro_batch_size"] * p["grad_accum_steps"] * 2048
            == 65_536
        )
        draft = rec["draft_config"]
        assert draft["framework"] in {"deepspeed", "fsdp2"}
        # Draft config must be directly parseable by training_plan.normalize_training_config
        normalized = normalize_training_config(draft["config"], framework=draft["framework"])
        assert normalized["world_size"] == p["dp"]

    # Pareto frontier check: sorted by descending throughput -> strictly increasing headroom
    pareto = report["pareto_frontier"]
    for left, right in zip(pareto, pareto[1:]):
        assert left["tokens_per_second_total"] >= right["tokens_per_second_total"]
        assert left["memory"]["headroom_ratio"] <= right["memory"]["headroom_ratio"]


def test_recommend_parallel_with_allocator_replay_filtering() -> None:
    report = recommend_parallel_strategies(
        profile_id="a100",
        gpus_per_node=8,
        nodes=2,
        params_billion=13.0,
        global_batch_tokens=262_144,
        sequence_length=2048,
        dtype="bf16",
        platform="hgx-a100-8",
        inter_node_bandwidth_gbps=400.0,
        memory_headroom_ratio=0.1,
        simulate_allocator=True,
        alloc_conf="expandable_segments:True",
        top_k=5,
    )

    assert report["cluster"]["simulate_allocator"] is True
    assert report["search_summary"]["feasible_count"] > 0
    for rec in report["recommendations"]:
        mem = rec["memory"]
        assert mem["allocator_simulated"] is True
        assert mem["simulated_reserved_peak_bytes"] >= mem["estimated_allocated_peak_bytes"]
        assert mem["allocator_reliability"] == "Modeled (allocator_replay)"


def test_recommend_parallel_moe_explores_ep() -> None:
    report = recommend_parallel_strategies(
        profile_id="h100",
        gpus_per_node=8,
        nodes=2,
        model_config=MOE_8X7B_CONFIG,
        global_batch_tokens=262_144,
        sequence_length=2048,
        dtype="bf16",
        moe_imbalance_factor=1.2,
        top_k=10,
    )
    assert report["model"]["model_kind"] == "mixture_of_experts"
    assert report["search_summary"]["feasible_count"] > 0
    ep_values = {rec["parallelism"]["ep"] for rec in report["recommendations"] + report["pareto_frontier"]}
    assert any(ep > 1 for ep in ep_values)


def test_recommend_parallel_cli_end_to_end(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(LLAMA_7B_CONFIG), encoding="utf-8")
    out_path = tmp_path / "recs.json"

    result = _run_fakegpu(
        "recommend-parallel",
        "--model-dir",
        str(model_dir),
        "--profile",
        "a100",
        "--gpus-per-node",
        "8",
        "--nodes",
        "2",
        "--platform",
        "hgx-a100-8gpu",
        "--inter-node-bandwidth-gbps",
        "400",
        "--global-batch-tokens",
        "262144",
        "--sequence-length",
        "4096",
        "--simulate-allocator",
        "--top-k",
        "3",
        "--json",
        str(out_path),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == RECOMMEND_SCHEMA_VERSION
    assert payload["cluster"]["total_gpus"] == 16
    assert len(payload["recommendations"]) == 3

    # Also test human-readable output mode (no --json)
    text_run = _run_fakegpu(
        "recommend-parallel",
        "--params-billion",
        "7",
        "--profile",
        "a100",
        "--gpus-per-node",
        "8",
        "--nodes",
        "1",
        "--global-batch-tokens",
        "131072",
        "--sequence-length",
        "2048",
        "--top-k",
        "2",
    )
    assert text_run.returncode == 0, text_run.stderr
    assert "FakeGPU parallel strategy recommendations" in text_run.stdout
    assert "MFU=" in text_run.stdout


# ---------------------------------------------------------------------------
# 3. plan-training --estimate-time integration (fakegpu/training_plan.py)
# ---------------------------------------------------------------------------


def test_plan_training_estimate_time_api_and_backward_compat(tmp_path: Path) -> None:
    cfg = normalize_training_config(
        {
            "framework": "fsdp2",
            "world_size": 8,
            "sharding_strategy": "FULL_SHARD",
            "mixed_precision": "bf16",
            "gradient_accumulation_steps": 4,
            "activation_checkpointing": True,
        }
    )

    # Default call: no "performance" key (100% backward compatible)
    base_plan = estimate_training_plan(
        cfg,
        parameter_bytes=14_000_000_000,
        activation_bytes=4_000_000_000,
    )
    assert "performance" not in base_plan

    # Missing profile raises TrainingPlanError
    with pytest.raises(TrainingPlanError, match="profile"):
        estimate_training_plan(
            cfg,
            parameter_bytes=14_000_000_000,
            activation_bytes=4_000_000_000,
            estimate_time=True,
        )

    # With --estimate-time and model_dir
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(LLAMA_7B_CONFIG), encoding="utf-8")

    timed_plan = estimate_training_plan(
        cfg,
        parameter_bytes=14_000_000_000,
        activation_bytes=4_000_000_000,
        estimate_time=True,
        profile="a100",
        model_dir=str(model_dir),
        tp=2,
        pp=1,
        sequence_length=2048,
        micro_batch_size=2,
    )
    assert timed_plan["estimated_rank_peak_bytes"] == base_plan["estimated_rank_peak_bytes"]
    assert "performance" in timed_plan
    perf = timed_plan["performance"]
    assert perf["schema_version"] == PERF_SCHEMA_VERSION
    assert perf["parallelism"]["dp"] == 4
    assert perf["parallelism"]["tp"] == 2
    assert perf["parallelism"]["sharding_strategy"] == "fsdp_full_shard"
    assert perf["parallelism"]["activation_checkpointing"] == "full"
    assert perf["step_time_ms"] > 0.0
    assert perf["hfu_percent"] > perf["mfu_percent"]


def test_plan_training_estimate_time_cli(tmp_path: Path) -> None:
    cfg_path = tmp_path / "ds_zero3.json"
    cfg_path.write_text(
        json.dumps(
            {
                "world_size": 8,
                "train_micro_batch_size_per_gpu": 2,
                "gradient_accumulation_steps": 4,
                "bf16": {"enabled": True},
                "zero_optimization": {"stage": 3, "overlap_comm": True},
            }
        ),
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(LLAMA_7B_CONFIG), encoding="utf-8")
    out_path = tmp_path / "plan.json"

    result = _run_fakegpu(
        "plan-training",
        str(cfg_path),
        "--parameter-bytes",
        "14000000000",
        "--activation-bytes",
        "4000000000",
        "--estimate-time",
        "--profile",
        "a100",
        "--model-dir",
        str(model_dir),
        "--tp",
        "2",
        "--pp",
        "2",
        "--pp-schedule",
        "interleaved_1f1b",
        "--pp-virtual-stages",
        "2",
        "--sequence-length",
        "2048",
        "--micro-batch-size",
        "2",
        "--grad-accum-steps",
        "4",
        "--json",
        str(out_path),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert "performance" in payload
    perf = payload["performance"]
    assert perf["schema_version"] == PERF_SCHEMA_VERSION
    assert perf["parallelism"]["dp"] == 2
    assert perf["parallelism"]["tp"] == 2
    assert perf["parallelism"]["pp"] == 2
    assert perf["parallelism"]["pp_schedule"] == "interleaved_1f1b"
    assert perf["parallelism"]["pp_virtual_stages"] == 2
    assert perf["breakdown_ms"]["pp_bubble"] > 0.0

    # Text summary output without --json
    text_res = _run_fakegpu(
        "plan-training",
        str(cfg_path),
        "--parameter-bytes",
        "14000000000",
        "--activation-bytes",
        "4000000000",
        "--estimate-time",
        "--profile",
        "a100",
    )
    assert text_res.returncode == 0, text_res.stderr
    assert "step performance:" in text_res.stdout
    assert "MFU" in text_res.stdout
