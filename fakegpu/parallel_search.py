"""Automatic 4D parallel strategy search and Pareto-optimal recommendation.

Implements ``fakegpu.parallel_recommendation.v1`` and the
``fakegpu recommend-parallel`` CLI:
- Enumerates legal ``(tp, pp, dp, cp, ep, sharding_strategy,
  activation_checkpointing, micro_batch_size)`` configurations for a target
  model, GPU profile, cluster size, and global batch token budget.
- Estimates per-rank memory using ``fakegpu.training_plan`` and optional
  ``fakegpu._allocator_replay`` reserved-peak simulation, filtering OOM configs.
- Scores feasible configs with ``fakegpu.training_perf`` to obtain step time,
  throughput, MFU/HFU, and bottleneck attribution.
- Computes the Pareto frontier (throughput / MFU vs memory headroom) and emits
  Top-K ranked recommendations with ready-to-use DeepSpeed / FSDP2 draft configs.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._cli import (
    add_json_path_argument,
    command_prog,
    emit_json_report,
    usage_error,
)
from .microbench import DTYPE_ELEMENT_BYTES
from .op_perf_model import OpPerfModelError, _normalize_dtype
from .performance_model import PerformanceModelError, profile_roofline
from .profile_catalog import get_profile
from .training_perf import (
    SUPPORTED_ACTIVATION_CHECKPOINTING,
    SUPPORTED_OPTIMIZERS,
    SUPPORTED_SHARDING_STRATEGIES,
    TrainingPerfError,
    _resolve_optional_microbench,
    _resolve_optional_topology,
    estimate_training_step_performance,
    normalize_sharding_strategy,
    resolve_model_architecture,
)
from .training_plan import estimate_training_plan


SCHEMA_VERSION = "fakegpu.parallel_recommendation.v1"


class ParallelSearchError(ValueError):
    """Raised when parallel strategy search parameters are invalid."""


def _pos_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ParallelSearchError(f"{name} must be a positive integer")
    return int(value)


def _divisors(n: int) -> list[int]:
    out: list[int] = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            out.append(i)
            if i * i != n:
                out.append(n // i)
        i += 1
    out.sort()
    return out


def _estimate_rank_stage_memory_inputs(
    arch: Mapping[str, Any],
    *,
    tp: int,
    pp: int,
    cp: int,
    ep: int,
    sequence_parallel: bool,
    activation_checkpointing: str,
    micro_batch_size: int,
    grad_accum_steps: int,
    sequence_length: int,
    elem_bytes: float,
) -> tuple[int, int]:
    """Return ``(stage_parameter_bytes, stage_activation_bytes)`` for one rank."""

    num_l = int(arch["num_layers"])
    h = int(arch["hidden_size"])
    inter = int(arch["intermediate_size"])
    vocab = int(arch["vocab_size"])
    moe_layers_total = int(arch["moe_layer_count"])
    top_k = int(arch["num_experts_per_token"])
    moe_inter = int(arch["moe_intermediate_size"])

    stage_layers = math.ceil(num_l / pp)
    if moe_layers_total > 0:
        stage_moe_layers = min(stage_layers, math.ceil(moe_layers_total / pp))
        stage_dense_layers = max(0, stage_layers - stage_moe_layers)
    else:
        stage_moe_layers = 0
        stage_dense_layers = stage_layers

    # Per-stage parameter count on worst-case PP stage (first/last holds embeddings/LM head)
    dense_p = int(arch["dense_layer_params"]) // tp
    moe_p = (
        int(arch["moe_non_routed_params"]) // tp
        + int(arch["moe_routed_expert_params_total"]) // (ep * tp)
        if stage_moe_layers > 0
        else 0
    )
    embed_p = int(arch["embedding_params"])
    lm_head_p = int(arch["lm_head_params"])
    if pp == 1:
        end_p = (embed_p + lm_head_p) // tp
    else:
        end_p = max(embed_p, lm_head_p if lm_head_p > 0 else embed_p) // tp

    stage_param_count = stage_dense_layers * dense_p + stage_moe_layers * moe_p + end_p
    stage_param_bytes = int(math.ceil(stage_param_count * elem_bytes))

    # Per-stage training activation bytes (FlashAttention / SDPA, Megatron-LM formula)
    s_local = sequence_length // cp
    t_local = micro_batch_size * s_local
    sp_div = tp if (sequence_parallel and tp > 1) else 1
    inflight_mbs = min(pp, grad_accum_steps) if pp > 1 else 1

    # Full per-layer activation bytes (without checkpointing)
    attn_act_dense = t_local * h * elem_bytes * (10.0 / sp_div if sequence_parallel else (4.0 + 6.0 / tp))
    dense_ffn_act = t_local * (2.0 * h / sp_div + 4.0 * (inter / tp)) * elem_bytes
    dense_layer_act_full = attn_act_dense + dense_ffn_act

    if stage_moe_layers > 0:
        moe_ffn_act = t_local * (2.0 * h / sp_div + 4.0 * top_k * (moe_inter / tp)) * elem_bytes
        moe_layer_act_full = attn_act_dense + moe_ffn_act
    else:
        moe_layer_act_full = dense_layer_act_full

    total_stage_act_full = (
        stage_dense_layers * dense_layer_act_full + stage_moe_layers * moe_layer_act_full
    )
    boundary_act_per_layer = (t_local * h * elem_bytes) / sp_div
    max_single_layer_act = max(dense_layer_act_full, moe_layer_act_full)

    if activation_checkpointing == "none":
        retained_layers_act = total_stage_act_full * inflight_mbs
    elif activation_checkpointing == "selective":
        # Selective checkpointing drops recomputable attention intermediates (~45% retained)
        retained_layers_act = (total_stage_act_full * 0.45) * inflight_mbs
    else:  # full
        # Retain only layer inputs across stage layers + 1 full layer working buffer during recompute
        retained_layers_act = (
            boundary_act_per_layer * stage_layers * inflight_mbs + max_single_layer_act
        )

    # Output logits & cross-entropy working buffer (FP32 logits + grad on last stage)
    logits_buf_bytes = t_local * max(1, vocab // tp) * 4
    stage_activation_bytes = int(math.ceil(retained_layers_act + logits_buf_bytes))

    return stage_param_bytes, stage_activation_bytes


def _training_plan_config_for(
    sharding_strategy: str,
    *,
    dp: int,
    shard_group_size: int,
    dtype: str,
    grad_accum_steps: int,
) -> dict[str, Any]:
    """Build a normalized ``training_plan`` config dict for memory estimation."""

    mixed_prec = dtype if dtype in {"bf16", "fp16", "fp8"} else "no"
    if sharding_strategy in {"zero1", "zero2", "zero3"}:
        stage = int(sharding_strategy[-1])
        return {
            "framework": "deepspeed",
            "source_framework": "deepspeed",
            "world_size": dp,
            "zero_stage": stage,
            "sharding_strategy": "full_shard" if stage == 3 else "replicated",
            "parameter_offload_device": "none",
            "optimizer_offload_device": "none",
            "mixed_precision": mixed_prec,
            "gradient_accumulation_steps": grad_accum_steps,
            # Retention is already folded into stage_activation_bytes
            "activation_checkpointing": False,
            "overlap_communication": True,
            "contiguous_gradients": True,
            "reduce_bucket_elements": "auto",
            "allgather_bucket_elements": "auto",
            "stage3_prefetch_bucket_elements": "auto",
            "stage3_max_live_parameters": "auto",
            "stage3_max_reuse_distance": "auto",
        }
    fsdp_map = {
        "replicated": "no_shard",
        "fsdp_full_shard": "full_shard",
        "fsdp_shard_grad_op": "shard_grad_op",
        "fsdp_hybrid_shard": "hybrid_shard",
    }
    fsdp_strategy = fsdp_map[sharding_strategy]
    return {
        "framework": "fsdp2",
        "source_framework": "fsdp2",
        "world_size": dp,
        "zero_stage": 0,
        "sharding_strategy": fsdp_strategy,
        "shard_group_size": shard_group_size if fsdp_strategy == "hybrid_shard" else dp,
        "parameter_offload_device": "none",
        "optimizer_offload_device": "none",
        "mixed_precision": mixed_prec,
        "gradient_accumulation_steps": grad_accum_steps,
        "activation_checkpointing": False,
        "overlap_communication": True,
        "reduce_bucket_bytes": 0,
        "allgather_bucket_bytes": 0,
        "forward_prefetch": True,
        "use_orig_params": True,
    }


def _build_draft_framework_config(
    *,
    sharding_strategy: str,
    dp: int,
    tp: int,
    pp: int,
    cp: int,
    ep: int,
    shard_group_size: int,
    sequence_parallel: bool,
    activation_checkpointing: str,
    pp_schedule: str,
    pp_virtual_stages: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    dtype: str,
) -> dict[str, Any]:
    """Generate a ready-to-use DeepSpeed or FSDP2 draft config dict."""

    ckpt_enabled = activation_checkpointing != "none"
    parallel_meta = {
        "dp": dp,
        "tp": tp,
        "pp": pp,
        "cp": cp,
        "ep": ep,
        "sequence_parallel": sequence_parallel,
        "pp_schedule": pp_schedule,
        "pp_virtual_stages": pp_virtual_stages,
        "activation_checkpointing": activation_checkpointing,
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
    }

    if sharding_strategy in {"zero1", "zero2", "zero3"}:
        stage = int(sharding_strategy[-1])
        zero_opt: dict[str, Any] = {
            "stage": stage,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_bucket_size": "auto",
            "allgather_bucket_size": "auto",
        }
        if stage == 3:
            zero_opt.update(
                {
                    "stage3_prefetch_bucket_size": "auto",
                    "stage3_param_persistence_threshold": "auto",
                    "stage3_max_live_parameters": 1_000_000_000,
                    "stage3_max_reuse_distance": 1_000_000_000,
                }
            )
        ds_cfg: dict[str, Any] = {
            "world_size": dp,
            "train_micro_batch_size_per_gpu": micro_batch_size,
            "gradient_accumulation_steps": grad_accum_steps,
            "zero_optimization": zero_opt,
            "gradient_checkpointing": ckpt_enabled,
        }
        if dtype == "bf16":
            ds_cfg["bf16"] = {"enabled": True}
        elif dtype == "fp16":
            ds_cfg["fp16"] = {"enabled": True}
        elif dtype == "fp8":
            ds_cfg["fp8"] = {"enabled": True}
        return {
            "framework": "deepspeed",
            "config": ds_cfg,
            "parallelism": parallel_meta,
        }

    fsdp_strategy_upper = {
        "replicated": "NO_SHARD",
        "fsdp_full_shard": "FULL_SHARD",
        "fsdp_shard_grad_op": "SHARD_GRAD_OP",
        "fsdp_hybrid_shard": "HYBRID_SHARD",
    }[sharding_strategy]
    fsdp_cfg: dict[str, Any] = {
        "framework": "fsdp2",
        "world_size": dp,
        "sharding_strategy": fsdp_strategy_upper,
        "mixed_precision": dtype if dtype in {"bf16", "fp16", "fp8"} else "no",
        "gradient_accumulation_steps": grad_accum_steps,
        "activation_checkpointing": ckpt_enabled,
        "backward_prefetch": "BACKWARD_PRE",
        "forward_prefetch": True,
        "use_orig_params": True,
    }
    if sharding_strategy == "fsdp_hybrid_shard":
        fsdp_cfg["shard_group_size"] = shard_group_size
    return {
        "framework": "fsdp2",
        "config": fsdp_cfg,
        "parallelism": parallel_meta,
    }


def _compute_pareto_indices(candidates: Sequence[Mapping[str, Any]]) -> set[int]:
    """Identify Pareto-optimal indices maximizing (tokens_per_second_total, memory_headroom_ratio)."""

    pareto: set[int] = set()
    for i, a in enumerate(candidates):
        a_tps = float(a["tokens_per_second_total"])
        a_headroom = float(a["memory"]["headroom_ratio"])
        dominated = False
        for j, b in enumerate(candidates):
            if i == j:
                continue
            b_tps = float(b["tokens_per_second_total"])
            b_headroom = float(b["memory"]["headroom_ratio"])
            if b_tps >= a_tps and b_headroom >= a_headroom and (b_tps > a_tps or b_headroom > a_headroom):
                dominated = True
                break
        if not dominated:
            pareto.add(i)
    return pareto


def recommend_parallel_strategies(
    *,
    profile_id: str,
    gpus_per_node: int = 8,
    nodes: int = 1,
    global_batch_tokens: int,
    sequence_length: int,
    model_dir: str | Path | None = None,
    model_config: Mapping[str, Any] | None = None,
    params_billion: float | None = None,
    num_layers: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    num_attention_heads: int | None = None,
    num_kv_heads: int | None = None,
    vocab_size: int | None = None,
    head_dim: int | None = None,
    num_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    moe_intermediate_size: int | None = None,
    shared_expert_intermediate_size: int | None = None,
    moe_layer_count: int | None = None,
    tie_word_embeddings: bool | None = None,
    dtype: str = "bf16",
    optimizer: str = "adamw",
    platform: str | None = None,
    topology: Any | None = None,
    inter_node_bandwidth_gbps: float | None = None,
    microbench: Mapping[str, Any] | str | Path | None = None,
    moe_imbalance_factor: float = 1.0,
    memory_headroom_ratio: float = 0.1,
    simulate_allocator: bool = False,
    alloc_conf: str | None = None,
    top_k: int = 5,
    allow_cross_node_tp: bool = False,
    sharding_strategies: Sequence[str] | None = None,
    activation_checkpointing_modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Enumerate, memory-filter, score, and Pareto-rank 4D parallel strategies."""

    gpus_per_node = _pos_int(gpus_per_node, "gpus_per_node")
    nodes = _pos_int(nodes, "nodes")
    global_batch_tokens = _pos_int(global_batch_tokens, "global_batch_tokens")
    sequence_length = _pos_int(sequence_length, "sequence_length")
    top_k = _pos_int(top_k, "top_k")

    if (
        isinstance(memory_headroom_ratio, bool)
        or not isinstance(memory_headroom_ratio, (int, float))
        or not math.isfinite(float(memory_headroom_ratio))
        or not (0.0 <= float(memory_headroom_ratio) < 0.9)
    ):
        raise ParallelSearchError("memory_headroom_ratio must be in [0.0, 0.9)")
    memory_headroom_ratio = float(memory_headroom_ratio)

    if not isinstance(simulate_allocator, bool):
        raise ParallelSearchError("simulate_allocator must be a boolean")
    if alloc_conf is not None and not isinstance(alloc_conf, str):
        raise ParallelSearchError("alloc_conf must be a string")

    if global_batch_tokens % sequence_length != 0:
        raise ParallelSearchError(
            f"global_batch_tokens ({global_batch_tokens}) must be divisible by "
            f"sequence_length ({sequence_length})"
        )
    global_batch_seqs = global_batch_tokens // sequence_length

    try:
        norm_dtype = _normalize_dtype(dtype)
        profile = get_profile(profile_id)
        hardware = profile_roofline(profile.id)
    except (OpPerfModelError, PerformanceModelError, KeyError, ValueError) as exc:
        raise ParallelSearchError(str(exc)) from exc

    norm_opt = str(optimizer or "adamw").strip().lower()
    if norm_opt not in SUPPORTED_OPTIMIZERS:
        raise ParallelSearchError(
            f"optimizer must be one of: {', '.join(SUPPORTED_OPTIMIZERS)}"
        )

    try:
        arch = resolve_model_architecture(
            model_dir=model_dir,
            model_config=model_config,
            params_billion=params_billion,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            vocab_size=vocab_size,
            head_dim=head_dim,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            moe_layer_count=moe_layer_count,
            tie_word_embeddings=tie_word_embeddings,
        )
        resolved_topo = _resolve_optional_topology(topology)
        resolved_mb = _resolve_optional_microbench(microbench)
    except (TrainingPerfError, ValueError, OSError) as exc:
        raise ParallelSearchError(str(exc)) from exc

    allowed_shardings = (
        tuple(dict.fromkeys(normalize_sharding_strategy(s) for s in sharding_strategies))
        if sharding_strategies is not None
        else SUPPORTED_SHARDING_STRATEGIES
    )
    allowed_ckpts = (
        tuple(dict.fromkeys(str(c).strip().lower() for c in activation_checkpointing_modes))
        if activation_checkpointing_modes is not None
        else SUPPORTED_ACTIVATION_CHECKPOINTING
    )
    for c in allowed_ckpts:
        if c not in SUPPORTED_ACTIVATION_CHECKPOINTING:
            raise ParallelSearchError(
                f"activation_checkpointing must be one of: {', '.join(SUPPORTED_ACTIVATION_CHECKPOINTING)}"
            )

    total_gpus = gpus_per_node * nodes
    device_memory_bytes = int(profile.memory_bytes)
    usable_memory_bytes = int(math.floor(device_memory_bytes * (1.0 - memory_headroom_ratio)))
    elem_bytes = DTYPE_ELEMENT_BYTES[norm_dtype]
    param_elem_bytes = max(1, int(round(elem_bytes)))

    num_l = int(arch["num_layers"])
    n_heads = int(arch["num_attention_heads"])
    n_experts = int(arch["num_routed_experts"])
    is_moe = n_experts > 0 and int(arch["moe_layer_count"]) > 0
    h = int(arch["hidden_size"])

    # Candidate dimension enumerators
    all_gpu_divisors = _divisors(total_gpus)
    tp_max = total_gpus if allow_cross_node_tp else min(gpus_per_node, total_gpus)
    tp_candidates = [
        d for d in all_gpu_divisors if d <= tp_max and n_heads % d == 0
    ]
    if not tp_candidates:
        tp_candidates = [1]

    candidates_evaluated = 0
    oom_filtered_count = 0
    allocator_oom_filtered_count = 0
    feasible_records: list[dict[str, Any]] = []
    lowest_infeasible: dict[str, Any] | None = None

    for tp in tp_candidates:
        rem_after_tp = total_gpus // tp
        cp_candidates = [
            d
            for d in _divisors(rem_after_tp)
            if d <= min(8, gpus_per_node, rem_after_tp)
            and sequence_length % d == 0
            and (d == 1 or (sequence_length // d) >= 256)
        ]
        for cp in cp_candidates:
            rem_after_cp = rem_after_tp // cp
            pp_candidates = [
                d for d in _divisors(rem_after_cp) if d <= num_l and num_l % d == 0
            ]
            if not pp_candidates:
                pp_candidates = [1]
            for pp in pp_candidates:
                dp = rem_after_cp // pp
                if global_batch_seqs % dp != 0:
                    continue
                seqs_per_dp = global_batch_seqs // dp

                # Legal micro_batch_sizes (powers of 2 dividing seqs_per_dp, plus seqs_per_dp if small)
                mbs_candidates: list[int] = []
                mbs = 1
                while mbs <= min(32, seqs_per_dp):
                    if seqs_per_dp % mbs == 0:
                        mbs_candidates.append(mbs)
                    mbs *= 2
                if not mbs_candidates:
                    mbs_candidates = [1]

                # Legal EP values for MoE vs Dense
                if is_moe:
                    ep_candidates = sorted(
                        {
                            d
                            for d in _divisors(n_experts)
                            if d <= dp * tp and (dp % d == 0 or (dp * tp) % d == 0)
                        }
                    )
                    if 1 not in ep_candidates:
                        ep_candidates.insert(0, 1)
                else:
                    ep_candidates = [1]

                # Legal sharding strategies for this DP degree
                if dp == 1:
                    strat_candidates = ["replicated"] if "replicated" in allowed_shardings else [allowed_shardings[0]]
                else:
                    intra_dp_group = max(1, gpus_per_node // max(1, tp * cp))
                    strat_candidates = []
                    for strat in allowed_shardings:
                        if strat == "fsdp_hybrid_shard":
                            if not (
                                nodes > 1
                                and gpus_per_node % max(1, tp * cp) == 0
                                and intra_dp_group > 1
                                and dp > intra_dp_group
                                and dp % intra_dp_group == 0
                            ):
                                continue
                        strat_candidates.append(strat)

                # PP schedule options
                pp_sched_options: list[tuple[str, int]] = [("1f1b", 1)]
                if pp >= 2 and (num_l // pp) >= 2 and (num_l // pp) % 2 == 0:
                    pp_sched_options.append(("interleaved_1f1b", 2))

                seq_parallel = tp > 1

                for ep in ep_candidates:
                    for strat in strat_candidates:
                        shard_group_size = (
                            min(dp, max(1, gpus_per_node // max(1, tp * cp)))
                            if strat == "fsdp_hybrid_shard"
                            else dp
                        )
                        for ckpt in allowed_ckpts:
                            for mbs in mbs_candidates:
                                grad_accum = seqs_per_dp // mbs
                                stage_param_bytes, stage_act_bytes = (
                                    _estimate_rank_stage_memory_inputs(
                                        arch,
                                        tp=tp,
                                        pp=pp,
                                        cp=cp,
                                        ep=ep,
                                        sequence_parallel=seq_parallel,
                                        activation_checkpointing=ckpt,
                                        micro_batch_size=mbs,
                                        grad_accum_steps=grad_accum,
                                        sequence_length=sequence_length,
                                        elem_bytes=elem_bytes,
                                    )
                                )
                                plan_cfg = _training_plan_config_for(
                                    strat,
                                    dp=dp,
                                    shard_group_size=shard_group_size,
                                    dtype=norm_dtype,
                                    grad_accum_steps=grad_accum,
                                )
                                static_plan = estimate_training_plan(
                                    plan_cfg,
                                    parameter_bytes=stage_param_bytes,
                                    activation_bytes=stage_act_bytes,
                                    world_size=dp,
                                    optimizer=norm_opt,
                                    parameter_element_bytes=param_elem_bytes,
                                    hidden_size=h,
                                    simulate_allocator=False,
                                )
                                static_peak = int(static_plan["estimated_rank_peak_bytes"])
                                peak_phase = str(static_plan["memory_timeline"]["peak_phase"])

                                # Evaluate allocator replay once per (tp, pp, dp, cp, ep, strat, ckpt, mbs)
                                alloc_sim: dict[str, Any] | None = None
                                effective_peak = static_peak
                                is_oom = static_peak > usable_memory_bytes
                                oom_from_alloc = False

                                if not is_oom and simulate_allocator:
                                    sim_plan = estimate_training_plan(
                                        plan_cfg,
                                        parameter_bytes=stage_param_bytes,
                                        activation_bytes=stage_act_bytes,
                                        world_size=dp,
                                        optimizer=norm_opt,
                                        parameter_element_bytes=param_elem_bytes,
                                        hidden_size=h,
                                        simulate_allocator=True,
                                        alloc_conf=alloc_conf,
                                        device_memory_bytes=device_memory_bytes,
                                    )
                                    alloc_sim = sim_plan["allocator_simulation"]
                                    sim_reserved = int(alloc_sim["simulated_reserved_peak_bytes"])
                                    effective_peak = max(static_peak, sim_reserved)
                                    if bool(alloc_sim["oom_triggered"]) or effective_peak > usable_memory_bytes:
                                        is_oom = True
                                        oom_from_alloc = True

                                for pp_sched, pp_v in pp_sched_options:
                                    candidates_evaluated += 1
                                    if is_oom:
                                        oom_filtered_count += 1
                                        if oom_from_alloc:
                                            allocator_oom_filtered_count += 1
                                        if lowest_infeasible is None or effective_peak < lowest_infeasible["effective_peak_bytes"]:
                                            lowest_infeasible = {
                                                "tp": tp,
                                                "pp": pp,
                                                "dp": dp,
                                                "cp": cp,
                                                "ep": ep,
                                                "sharding_strategy": strat,
                                                "activation_checkpointing": ckpt,
                                                "micro_batch_size": mbs,
                                                "grad_accum_steps": grad_accum,
                                                "effective_peak_bytes": effective_peak,
                                                "usable_memory_bytes": usable_memory_bytes,
                                                "device_memory_bytes": device_memory_bytes,
                                                "oom_from_allocator": oom_from_alloc,
                                            }
                                        continue

                                    perf = estimate_training_step_performance(
                                        profile_id=hardware["profile_id"],
                                        model_config=arch,
                                        dp=dp,
                                        tp=tp,
                                        pp=pp,
                                        cp=cp,
                                        ep=ep,
                                        sharding_strategy=strat,
                                        hybrid_shard_group_size=shard_group_size if strat == "fsdp_hybrid_shard" else None,
                                        sequence_parallel=seq_parallel,
                                        async_tp_overlap=0.0,
                                        activation_checkpointing=ckpt,
                                        pp_schedule=pp_sched,
                                        pp_virtual_stages=pp_v,
                                        cp_mode="ring",
                                        moe_imbalance_factor=moe_imbalance_factor,
                                        micro_batch_size=mbs,
                                        grad_accum_steps=grad_accum,
                                        sequence_length=sequence_length,
                                        dtype=norm_dtype,
                                        optimizer=norm_opt,
                                        gpus_per_node=gpus_per_node,
                                        topology=resolved_topo,
                                        platform=platform,
                                        inter_node_bandwidth_gbps=inter_node_bandwidth_gbps,
                                        microbench=resolved_mb,
                                    )

                                    headroom_bytes = max(0, device_memory_bytes - effective_peak)
                                    headroom_ratio = headroom_bytes / device_memory_bytes

                                    mem_block: dict[str, Any] = {
                                        "device_memory_bytes": device_memory_bytes,
                                        "usable_memory_bytes": usable_memory_bytes,
                                        "estimated_allocated_peak_bytes": static_peak,
                                        "effective_peak_bytes": effective_peak,
                                        "peak_phase": peak_phase,
                                        "headroom_bytes": headroom_bytes,
                                        "headroom_ratio": round(headroom_ratio, 6),
                                        "memory_utilization_ratio": round(
                                            effective_peak / device_memory_bytes, 6
                                        ),
                                        "allocator_simulated": simulate_allocator,
                                    }
                                    if alloc_sim is not None:
                                        mem_block["simulated_reserved_peak_bytes"] = int(
                                            alloc_sim["simulated_reserved_peak_bytes"]
                                        )
                                        mem_block["fragmentation_overhead_bytes"] = int(
                                            alloc_sim["fragmentation_overhead_bytes"]
                                        )
                                        mem_block["allocator_reliability"] = alloc_sim["reliability"]

                                    draft_config = _build_draft_framework_config(
                                        sharding_strategy=strat,
                                        dp=dp,
                                        tp=tp,
                                        pp=pp,
                                        cp=cp,
                                        ep=ep,
                                        shard_group_size=shard_group_size,
                                        sequence_parallel=seq_parallel,
                                        activation_checkpointing=ckpt,
                                        pp_schedule=pp_sched,
                                        pp_virtual_stages=pp_v,
                                        micro_batch_size=mbs,
                                        grad_accum_steps=grad_accum,
                                        dtype=norm_dtype,
                                    )

                                    feasible_records.append(
                                        {
                                            "parallelism": {
                                                "dp": dp,
                                                "tp": tp,
                                                "pp": pp,
                                                "cp": cp,
                                                "ep": ep,
                                                "sharding_strategy": strat,
                                                "shard_group_size": shard_group_size,
                                                "sequence_parallel": seq_parallel,
                                                "activation_checkpointing": ckpt,
                                                "pp_schedule": pp_sched,
                                                "pp_virtual_stages": pp_v,
                                                "micro_batch_size": mbs,
                                                "grad_accum_steps": grad_accum,
                                            },
                                            "step_time_ms": perf["step_time_ms"],
                                            "tokens_per_second_total": perf["tokens_per_second_total"],
                                            "tokens_per_second_per_gpu": perf["tokens_per_second_per_gpu"],
                                            "mfu_percent": perf["mfu_percent"],
                                            "hfu_percent": perf["hfu_percent"],
                                            "exposed_comm_ratio": perf["exposed_comm_ratio"],
                                            "pipeline_bubble_ratio": perf["pipeline_bubble_ratio"],
                                            "bottleneck": perf["bottleneck"],
                                            "reliability": perf["reliability"],
                                            "breakdown_ms": perf["breakdown_ms"],
                                            "memory": mem_block,
                                            "draft_config": draft_config,
                                        }
                                    )

    # Identify Pareto frontier maximizing (tokens_per_second_total, memory_headroom_ratio)
    pareto_indices = _compute_pareto_indices(feasible_records)
    for idx, rec in enumerate(feasible_records):
        rec["is_pareto_optimal"] = idx in pareto_indices

    pareto_frontier = sorted(
        (feasible_records[idx] for idx in pareto_indices),
        key=lambda r: (-float(r["tokens_per_second_total"]), -float(r["memory"]["headroom_ratio"])),
    )

    # Top-K ranking: Pareto-optimal strategies first (by throughput), then remaining fastest feasible
    non_pareto_sorted = sorted(
        (rec for idx, rec in enumerate(feasible_records) if idx not in pareto_indices),
        key=lambda r: (-float(r["tokens_per_second_total"]), -float(r["memory"]["headroom_ratio"])),
    )
    ranked_all = pareto_frontier + non_pareto_sorted
    recommendations: list[dict[str, Any]] = []
    for rank_idx, rec in enumerate(ranked_all[:top_k], start=1):
        recommendations.append({"rank": rank_idx, **rec})

    warnings: list[str] = []
    if not feasible_records:
        warnings.append(
            "No candidate configuration fit within the target GPU memory and headroom budget. "
            "Consider increasing nodes/GPUs, lowering sequence_length, enabling CPU offload, "
            "or lowering memory_headroom_ratio."
        )

    reliability = (
        recommendations[0]["reliability"]
        if recommendations
        else ("Modeled (analytical)" if resolved_mb is None else "Modeled (extrapolated)")
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "profile_id": hardware["profile_id"],
        "architecture": hardware["architecture"].title(),
        "cluster": {
            "gpus_per_node": gpus_per_node,
            "nodes": nodes,
            "total_gpus": total_gpus,
            "platform": platform,
            "inter_node_bandwidth_gbps": inter_node_bandwidth_gbps,
            "device_memory_bytes": device_memory_bytes,
            "memory_headroom_ratio": memory_headroom_ratio,
            "usable_memory_bytes": usable_memory_bytes,
            "simulate_allocator": simulate_allocator,
            "alloc_conf": alloc_conf,
        },
        "model": {
            "model_kind": arch["model_kind"],
            "num_layers": int(arch["num_layers"]),
            "hidden_size": int(arch["hidden_size"]),
            "intermediate_size": int(arch["intermediate_size"]),
            "num_attention_heads": int(arch["num_attention_heads"]),
            "num_kv_heads": int(arch["num_kv_heads"]),
            "vocab_size": int(arch["vocab_size"]),
            "num_routed_experts": int(arch["num_routed_experts"]),
            "num_experts_per_tok": int(arch["num_experts_per_token"]),
            "total_params": int(arch["total_params"]),
            "active_params": int(arch["active_params"]),
        },
        "workload": {
            "global_batch_tokens": global_batch_tokens,
            "sequence_length": sequence_length,
            "global_batch_seqs": global_batch_seqs,
            "dtype": norm_dtype,
            "optimizer": norm_opt,
            "moe_imbalance_factor": moe_imbalance_factor,
        },
        "search_summary": {
            "candidates_evaluated": candidates_evaluated,
            "feasible_count": len(feasible_records),
            "oom_filtered_count": oom_filtered_count,
            "allocator_oom_filtered_count": allocator_oom_filtered_count,
            "pareto_count": len(pareto_frontier),
            "top_k": top_k,
        },
        "recommendations": recommendations,
        "pareto_frontier": pareto_frontier,
        "closest_infeasible": lowest_infeasible if not feasible_records else None,
        "reliability": reliability,
        "warnings": warnings,
    }


def _print_recommendations(report: Mapping[str, Any]) -> None:
    cluster = report["cluster"]
    model = report["model"]
    summary = report["search_summary"]
    print("FakeGPU parallel strategy recommendations")
    print(
        f"  cluster: {cluster['nodes']}x{cluster['gpus_per_node']} "
        f"({cluster['total_gpus']} GPUs, profile={report['profile_id']}, "
        f"architecture={report['architecture']})"
    )
    print(
        f"  model: {model['total_params'] / 1e9:.2f}B params "
        f"(active {model['active_params'] / 1e9:.2f}B, {model['num_layers']} layers, "
        f"hidden={model['hidden_size']})"
    )
    print(
        f"  search: {summary['candidates_evaluated']} evaluated, "
        f"{summary['feasible_count']} feasible, "
        f"{summary['oom_filtered_count']} OOM filtered, "
        f"{summary['pareto_count']} Pareto-optimal "
        f"[{report['reliability']}]"
    )
    recs = report["recommendations"]
    if not recs:
        print("  no feasible parallel configuration fit in GPU memory.")
        closest = report.get("closest_infeasible")
        if closest:
            print(
                "  lowest-memory infeasible candidate: "
                f"tp={closest['tp']} pp={closest['pp']} dp={closest['dp']} "
                f"cp={closest['cp']} ep={closest['ep']} {closest['sharding_strategy']} "
                f"ckpt={closest['activation_checkpointing']} "
                f"peak={closest['effective_peak_bytes'] / 2**30:.2f} GiB "
                f"(usable {closest['usable_memory_bytes'] / 2**30:.2f} GiB)"
            )
        return

    for rec in recs:
        p = rec["parallelism"]
        mem = rec["memory"]
        pareto_tag = " [Pareto]" if rec["is_pareto_optimal"] else ""
        print(
            f"  #{rec['rank']}{pareto_tag}: "
            f"dp={p['dp']} tp={p['tp']} pp={p['pp']} cp={p['cp']} ep={p['ep']} "
            f"{p['sharding_strategy']} ckpt={p['activation_checkpointing']} "
            f"mbs={p['micro_batch_size']} ga={p['grad_accum_steps']} | "
            f"step={rec['step_time_ms']:.1f} ms, "
            f"{rec['tokens_per_second_total']:.0f} tok/s, "
            f"MFU={rec['mfu_percent']:.1f}%, "
            f"peak={mem['effective_peak_bytes'] / 2**30:.2f}/{mem['device_memory_bytes'] / 2**30:.1f} GiB "
            f"(headroom={mem['headroom_ratio'] * 100:.1f}%), "
            f"bottleneck={rec['bottleneck']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=command_prog(__name__),
        description=(
            "Search legal 4D parallel training configurations, filter OOM candidates, "
            "and emit Pareto-ranked recommendations with draft DeepSpeed/FSDP2 configs."
        ),
    )
    model_group = parser.add_argument_group("model specification")
    model_group.add_argument(
        "--model-dir",
        help="Path to a Hugging Face model directory containing config.json (and optional safetensors).",
    )
    model_group.add_argument(
        "--params-billion",
        type=float,
        help="Synthesize a dense decoder architecture matching this parameter count in billions.",
    )
    model_group.add_argument("--num-layers", type=int, help="Explicit transformer layer count.")
    model_group.add_argument("--hidden-size", type=int, help="Explicit model hidden dimension.")
    model_group.add_argument("--intermediate-size", type=int, help="Explicit FFN intermediate size.")
    model_group.add_argument("--num-attention-heads", type=int, help="Explicit query attention heads.")
    model_group.add_argument("--num-kv-heads", type=int, help="Explicit KV attention heads.")
    model_group.add_argument("--vocab-size", type=int, help="Explicit vocabulary size.")
    model_group.add_argument("--head-dim", type=int, help="Explicit per-head dimension.")
    model_group.add_argument("--num-experts", type=int, help="MoE routed expert count.")
    model_group.add_argument("--num-experts-per-tok", type=int, help="MoE active experts per token.")
    model_group.add_argument("--moe-intermediate-size", type=int, help="MoE expert intermediate size.")

    cluster_group = parser.add_argument_group("cluster and hardware")
    cluster_group.add_argument(
        "--profile",
        required=True,
        help="Target GPU profile ID (e.g. a100, h100, b200).",
    )
    cluster_group.add_argument("--gpus-per-node", type=int, default=8)
    cluster_group.add_argument("--nodes", type=int, default=1)
    cluster_group.add_argument(
        "--platform",
        help="Optional host platform ID (e.g. hgx-a100-8, hgx-h100-8, pcie-server).",
    )
    cluster_group.add_argument(
        "--topology",
        help="Optional cluster topology JSON/TOML/YAML path.",
    )
    cluster_group.add_argument(
        "--inter-node-bandwidth-gbps",
        type=float,
        help="Inter-node per-GPU link bandwidth in Gbit/s per direction (e.g. 400).",
    )

    workload_group = parser.add_argument_group("training workload")
    workload_group.add_argument(
        "--global-batch-tokens",
        type=int,
        required=True,
        help="Total tokens per optimizer step across all DP ranks and micro-batches.",
    )
    workload_group.add_argument(
        "--sequence-length",
        type=int,
        required=True,
        help="Training sequence length in tokens.",
    )
    workload_group.add_argument("--dtype", default="bf16")
    workload_group.add_argument(
        "--optimizer",
        choices=list(SUPPORTED_OPTIMIZERS),
        default="adamw",
    )
    workload_group.add_argument("--moe-imbalance-factor", type=float, default=1.0)
    workload_group.add_argument(
        "--microbench-profile",
        help="Optional fakegpu.microbench_profile.v1 JSON path for calibrated op estimates.",
    )

    search_group = parser.add_argument_group("search and memory")
    search_group.add_argument(
        "--memory-headroom-ratio",
        type=float,
        default=0.1,
        help="Fraction of GPU memory reserved as safety headroom (default: 0.1).",
    )
    search_group.add_argument(
        "--simulate-allocator",
        action="store_true",
        help="Replay lifecycle events through CUDACachingAllocator to filter fragmentation OOMs.",
    )
    search_group.add_argument(
        "--alloc-conf",
        help="PYTORCH_CUDA_ALLOC_CONF settings for allocator replay (e.g. expandable_segments:True).",
    )
    search_group.add_argument("--top-k", type=int, default=5)
    search_group.add_argument(
        "--allow-cross-node-tp",
        action="store_true",
        help="Allow TP degrees larger than --gpus-per-node.",
    )
    add_json_path_argument(parser)
    args = parser.parse_args(argv)

    try:
        report = recommend_parallel_strategies(
            profile_id=args.profile,
            gpus_per_node=args.gpus_per_node,
            nodes=args.nodes,
            global_batch_tokens=args.global_batch_tokens,
            sequence_length=args.sequence_length,
            model_dir=args.model_dir,
            params_billion=args.params_billion,
            num_layers=args.num_layers,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_attention_heads=args.num_attention_heads,
            num_kv_heads=args.num_kv_heads,
            vocab_size=args.vocab_size,
            head_dim=args.head_dim,
            num_experts=args.num_experts,
            num_experts_per_tok=args.num_experts_per_tok,
            moe_intermediate_size=args.moe_intermediate_size,
            dtype=args.dtype,
            optimizer=args.optimizer,
            platform=args.platform,
            topology=args.topology,
            inter_node_bandwidth_gbps=args.inter_node_bandwidth_gbps,
            microbench=args.microbench_profile,
            moe_imbalance_factor=args.moe_imbalance_factor,
            memory_headroom_ratio=args.memory_headroom_ratio,
            simulate_allocator=args.simulate_allocator,
            alloc_conf=args.alloc_conf,
            top_k=args.top_k,
            allow_cross_node_tp=args.allow_cross_node_tp,
        )
        if args.json_path:
            emit_json_report(args.json_path, report, "Parallel recommendations")
        else:
            _print_recommendations(report)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        usage_error(parser, exc)


__all__ = [
    "ParallelSearchError",
    "SCHEMA_VERSION",
    "main",
    "recommend_parallel_strategies",
]
