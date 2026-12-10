"""Multi-GPU serving parallelism, sharding, collectives, and vLLM CUDA graphs.

Models Tensor Parallelism (TP), Pipeline Parallelism (PP), MoE Expert
Parallelism (EP), and Data Parallelism (DP) for online LLM serving plans,
together with per-rank weight/KV sharding, per-layer communication latencies,
and vLLM CUDA Graph capture memory budgeting.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._serving_types import ServingPlanError, _positive_integer
from .link_topology import default_slot
from .op_perf_model import (
    DEFAULT_COLLECTIVE_BANDWIDTH_GBPS,
    DEFAULT_COLLECTIVE_LATENCY_US,
    estimate_collective_op,
)
from .platforms import PlatformError, resolve_platform
from .profile_catalog import get_profile
from .structured_io import load_mapping
from .topology import Topology


DEFAULT_CUDAGRAPH_CAPTURE_BATCH_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
)

# Typical fallback host-GPU PCIe bandwidth (GB/s unidirectional) when neither
# a platform nor a target GPU profile supplies an explicit host link.
DEFAULT_HOST_PCIE_BANDWIDTH_GBPS = 32.0
DEFAULT_PCIE_P2P_LATENCY_US = 6.0
DEFAULT_NVLINK_LATENCY_US = 1.5


def resolve_serving_topology(
    topology: Topology | Mapping[str, Any] | str | Path | None,
) -> Topology | None:
    """Resolve an optional ``Topology`` instance, mapping, or file path."""

    if topology is None:
        return None
    if isinstance(topology, Topology):
        return topology
    if isinstance(topology, Mapping):
        return Topology.from_mapping(topology)
    if isinstance(topology, (str, Path)):
        payload = load_mapping(topology)
        return Topology.from_mapping(payload)
    raise ServingPlanError(
        "topology must be a Topology instance, mapping, or file path"
    )


def resolve_interconnect_params(
    *,
    profile_id: str | None,
    platform: str | None,
    topology: Topology | None,
    gpus_per_replica: int,
) -> dict[str, Any]:
    """Derive peer/host bandwidths (GB/s) and base link latency (us)."""

    peer_bw_gbps = DEFAULT_COLLECTIVE_BANDWIDTH_GBPS
    peer_latency_us = DEFAULT_COLLECTIVE_LATENCY_US
    host_bw_gbps = DEFAULT_HOST_PCIE_BANDWIDTH_GBPS
    source = "default_analytical"
    platform_summary: dict[str, Any] | None = None

    if platform is not None:
        if not profile_id:
            raise ServingPlanError(
                "platform resolution requires target_profile"
            )
        gpu_count = max(1, int(gpus_per_replica))
        try:
            resolved = resolve_platform(
                [profile_id] * gpu_count,
                platform=platform,
            )
        except PlatformError as exc:
            raise ServingPlanError(str(exc)) from exc
        link_topo = resolved.topology
        host_bw = link_topo.host_bandwidth_gbps(0)
        if host_bw is not None and host_bw > 0:
            host_bw_gbps = float(host_bw)
        if gpu_count > 1:
            peer_bw = link_topo.peer_bandwidth_gbps(0, 1)
            if peer_bw is not None and peer_bw > 0:
                peer_bw_gbps = float(peer_bw)
            has_nvlink = link_topo.nvlink_links(0, 1) > 0
            peer_latency_us = (
                DEFAULT_NVLINK_LATENCY_US
                if has_nvlink
                else DEFAULT_PCIE_P2P_LATENCY_US
            )
        source = f"platform:{resolved.platform.id}"
        platform_summary = {
            "id": resolved.platform.id,
            "name": resolved.platform.name,
            "kind": resolved.platform.kind,
            "gpu_count": gpu_count,
            "peer_bandwidth_gbps": round(peer_bw_gbps, 4),
            "host_bandwidth_gbps": round(host_bw_gbps, 4),
        }
    elif profile_id is not None:
        profile = get_profile(profile_id)
        slot = default_slot(profile)
        slot_host_bw = slot.host_bandwidth_gbps
        if slot_host_bw is not None and slot_host_bw > 0:
            host_bw_gbps = float(slot_host_bw)
        if profile.nvlink_bandwidth_gbps is not None and profile.nvlink_bandwidth_gbps > 0:
            # Profile catalog stores bidirectional NVLink GB/s; convert to unidirectional.
            peer_bw_gbps = float(profile.nvlink_bandwidth_gbps) / 2.0
            peer_latency_us = DEFAULT_NVLINK_LATENCY_US
            source = "profile_nvlink"
        elif slot_host_bw is not None and slot_host_bw > 0:
            peer_bw_gbps = float(slot_host_bw)
            peer_latency_us = DEFAULT_PCIE_P2P_LATENCY_US
            source = "profile_pcie"

    if topology is not None:
        source = "explicit_topology"

    return {
        "peer_bandwidth_gbps": float(peer_bw_gbps),
        "peer_latency_us": float(peer_latency_us),
        "host_bandwidth_gbps": float(host_bw_gbps),
        "source": source,
        "platform": platform_summary,
    }


def _validate_parallel_degrees(
    *,
    tp: int,
    pp: int,
    ep: int,
    dp: int,
    dimensions: Mapping[str, Any],
    moe_imbalance_factor: float = 1.0,
) -> tuple[int, int, int, int, float]:
    tp = _positive_integer(tp, "tp")
    pp = _positive_integer(pp, "pp")
    ep = _positive_integer(ep, "ep")
    dp = _positive_integer(dp, "dp")

    if (
        isinstance(moe_imbalance_factor, bool)
        or not isinstance(moe_imbalance_factor, (int, float))
        or not math.isfinite(float(moe_imbalance_factor))
        or float(moe_imbalance_factor) < 1.0
    ):
        raise ServingPlanError(
            "moe_imbalance_factor must be a finite number >= 1.0"
        )
    imbalance = float(moe_imbalance_factor)

    layers = int(dimensions["num_hidden_layers"])
    if pp > layers:
        raise ServingPlanError(
            f"pp ({pp}) must not exceed num_hidden_layers ({layers})"
        )
    num_heads = int(dimensions["num_attention_heads"])
    if tp > num_heads:
        raise ServingPlanError(
            f"tp ({tp}) must not exceed num_attention_heads ({num_heads})"
        )
    num_routed_experts = int(dimensions.get("num_routed_experts", 0))
    if ep > 1:
        if num_routed_experts <= 0:
            raise ServingPlanError(
                "ep > 1 requires a Mixture-of-Experts model"
            )
        if ep > num_routed_experts:
            raise ServingPlanError(
                f"ep ({ep}) must not exceed num_routed_experts ({num_routed_experts})"
            )
    return tp, pp, ep, dp, imbalance


def _analytical_parameter_shares(
    dimensions: Mapping[str, Any],
) -> dict[str, int]:
    """Compute relative parameter counts per model component for sharding."""

    hidden = int(dimensions["hidden_size"])
    layers = int(dimensions["num_hidden_layers"])
    num_heads = int(dimensions["num_attention_heads"])
    num_kv_heads = int(dimensions["num_key_value_heads"])
    head_dim = int(dimensions["head_dim"])
    vocab = int(dimensions["vocab_size"])
    dense_layers = int(dimensions.get("dense_layer_count", layers))
    moe_layers = int(dimensions.get("moe_layer_count", 0))
    dense_inter = int(dimensions.get("intermediate_size", 0))
    moe_inter = int(dimensions.get("moe_intermediate_size", 0))
    shared_inter = int(dimensions.get("shared_expert_intermediate_size", 0))
    num_routed = int(dimensions.get("num_routed_experts", 0))

    embedding_params = 2 * vocab * hidden

    if dimensions.get("attention_kind") == "multi_head_latent":
        q_lora = int(dimensions.get("q_lora_rank", 0))
        kv_lora = int(dimensions.get("kv_lora_rank", 0))
        qk_nope = int(dimensions.get("qk_nope_head_dim", head_dim))
        qk_rope = int(dimensions.get("qk_rope_head_dim", 0))
        v_dim = int(dimensions.get("v_head_dim", head_dim))
        if q_lora > 0:
            q_params = hidden * q_lora + q_lora * num_heads * (qk_nope + qk_rope)
        else:
            q_params = hidden * num_heads * (qk_nope + qk_rope)
        kv_params = hidden * (kv_lora + qk_rope) + kv_lora * num_heads * (qk_nope + v_dim)
        o_params = num_heads * v_dim * hidden
        attn_per_layer = q_params + kv_params + o_params
    else:
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        attn_per_layer = hidden * (q_dim + 2 * kv_dim) + q_dim * hidden
    attention_params = layers * attn_per_layer

    # SwiGLU / gated MLP has 3 projections (gate, up, down).
    dense_mlp_params = dense_layers * (3 * hidden * dense_inter)
    shared_expert_params = moe_layers * (3 * hidden * shared_inter)
    router_params = moe_layers * (hidden * num_routed) if num_routed > 0 else 0
    routed_expert_params = (
        moe_layers * num_routed * (3 * hidden * moe_inter)
        if num_routed > 0 and moe_inter > 0
        else 0
    )
    norm_params = (2 * layers + 1) * hidden

    return {
        "embedding": embedding_params,
        "attention": attention_params,
        "dense_mlp": dense_mlp_params,
        "shared_expert": shared_expert_params,
        "router": router_params,
        "routed_expert": routed_expert_params,
        "norm": norm_params,
    }


def _pp_stage_layer_distribution(total_layers: int, pp: int) -> list[int]:
    base, rem = divmod(total_layers, pp)
    return [base + (1 if idx < rem else 0) for idx in range(pp)]


def shard_model_weights(
    dimensions: Mapping[str, Any],
    *,
    parameter_bytes: int,
    tp: int,
    pp: int,
    ep: int,
) -> dict[str, Any]:
    """Shard total model parameter bytes across TP, PP, and EP."""

    layers = int(dimensions["num_hidden_layers"])
    dense_layers = int(dimensions.get("dense_layer_count", layers))
    moe_layers = int(dimensions.get("moe_layer_count", 0))
    num_routed = int(dimensions.get("num_routed_experts", 0))

    stage_layers = _pp_stage_layer_distribution(layers, pp)
    max_layers_per_stage = max(stage_layers)
    max_dense_per_stage = (
        math.ceil(dense_layers / pp) if dense_layers > 0 else 0
    )
    max_moe_per_stage = math.ceil(moe_layers / pp) if moe_layers > 0 else 0

    if tp == 1 and pp == 1 and ep == 1:
        return {
            "total_parameter_bytes": int(parameter_bytes),
            "per_rank_parameter_bytes": int(parameter_bytes),
            "layers_per_stage_distribution": stage_layers,
            "max_layers_per_stage": max_layers_per_stage,
            "dense_layers_per_stage": max_dense_per_stage,
            "moe_layers_per_stage": max_moe_per_stage,
            "routed_experts_per_rank": num_routed,
            "component_bytes_per_rank": None,
        }

    shares = _analytical_parameter_shares(dimensions)
    total_share = sum(shares.values())
    if total_share <= 0:
        per_rank = math.ceil(parameter_bytes / (tp * pp))
        return {
            "total_parameter_bytes": int(parameter_bytes),
            "per_rank_parameter_bytes": per_rank,
            "layers_per_stage_distribution": stage_layers,
            "max_layers_per_stage": max_layers_per_stage,
            "dense_layers_per_stage": max_dense_per_stage,
            "moe_layers_per_stage": max_moe_per_stage,
            "routed_experts_per_rank": (
                math.ceil(num_routed / ep) if num_routed > 0 else 0
            ),
            "component_bytes_per_rank": None,
        }

    scale = parameter_bytes / total_share
    full_bytes = {k: v * scale for k, v in shares.items()}

    # Embeddings: input embedding on stage 0, lm_head on stage pp-1, sharded by TP.
    emb_stage_factor = 1.0 if pp == 1 else 0.5
    per_rank_emb = math.ceil(full_bytes["embedding"] * emb_stage_factor / tp)

    # Attention: sharded across TP and PP.
    layer_ratio = max_layers_per_stage / layers
    per_rank_attn = math.ceil(full_bytes["attention"] * layer_ratio / tp)

    # Dense MLP: sharded across TP and PP.
    dense_ratio = max_dense_per_stage / dense_layers if dense_layers > 0 else 0.0
    per_rank_dense = math.ceil(full_bytes["dense_mlp"] * dense_ratio / tp)

    # MoE shared experts & router: shared experts across TP and PP, router across PP.
    moe_ratio = max_moe_per_stage / moe_layers if moe_layers > 0 else 0.0
    per_rank_shared = math.ceil(full_bytes["shared_expert"] * moe_ratio / tp)
    per_rank_router = math.ceil(full_bytes["router"] * moe_ratio)

    # MoE routed experts: split across EP when ep > 1, otherwise split across TP.
    routed_divisor = ep if ep > 1 else tp
    routed_experts_per_rank = (
        math.ceil(num_routed / ep) if num_routed > 0 else 0
    )
    per_rank_routed = math.ceil(
        full_bytes["routed_expert"] * moe_ratio / routed_divisor
    )

    # Norms: replicated across TP, split across PP.
    per_rank_norm = math.ceil(full_bytes["norm"] * layer_ratio)

    components = {
        "embedding_and_head_bytes": per_rank_emb,
        "attention_bytes": per_rank_attn,
        "dense_mlp_bytes": per_rank_dense,
        "shared_expert_bytes": per_rank_shared,
        "router_bytes": per_rank_router,
        "routed_expert_bytes": per_rank_routed,
        "norm_bytes": per_rank_norm,
    }
    per_rank_total = sum(components.values())
    return {
        "total_parameter_bytes": int(parameter_bytes),
        "per_rank_parameter_bytes": int(per_rank_total),
        "layers_per_stage_distribution": stage_layers,
        "max_layers_per_stage": max_layers_per_stage,
        "dense_layers_per_stage": max_dense_per_stage,
        "moe_layers_per_stage": max_moe_per_stage,
        "routed_experts_per_rank": routed_experts_per_rank,
        "routed_expert_sharding_divisor": routed_divisor,
        "component_bytes_per_rank": components,
    }


def shard_kv_cache_dimensions(
    dimensions: Mapping[str, Any],
    *,
    tp: int,
    pp: int,
    ep: int = 1,
    mla_kv_cache_layout: str = "auto",
    kv_cache_strategy: str = "paged",
) -> dict[str, Any]:
    """Compute per-rank KV cache sharding, handling ``tp > num_kv_heads``."""

    layers = int(dimensions["num_hidden_layers"])
    num_heads = int(dimensions["num_attention_heads"])
    num_kv_heads = int(dimensions["num_key_value_heads"])
    head_dim = int(dimensions["head_dim"])
    sliding_layers = int(dimensions.get("sliding_attention_layers", 0))
    attention_kind = str(dimensions.get("attention_kind", "grouped_query"))

    layers_per_rank = math.ceil(layers / pp)
    sliding_layers_per_rank = (
        math.ceil(sliding_layers / pp) if sliding_layers > 0 else 0
    )
    q_heads_per_rank = max(1, math.ceil(num_heads / tp))

    resolved_mla_layout = None
    if attention_kind == "multi_head_latent":
        if mla_kv_cache_layout == "auto":
            resolved_mla_layout = (
                "latent" if kv_cache_strategy == "paged" else "decompressed"
            )
        else:
            resolved_mla_layout = mla_kv_cache_layout

    if attention_kind == "multi_head_latent" and resolved_mla_layout == "latent":
        # Latent KV vector is shared across all query heads and replicated across TP ranks.
        kv_heads_per_rank = num_kv_heads
        kv_replicated = tp > 1
        kv_replication_factor = float(tp)
        elements_per_token_per_layer = int(
            dimensions.get("kv_cache_elements_per_token_per_layer")
            or (
                int(dimensions.get("kv_lora_rank", 0))
                + int(dimensions.get("qk_rope_head_dim", 0))
            )
        )
    else:
        if tp > num_kv_heads:
            # When TP exceeds num_kv_heads, each rank holds 1 KV head and
            # heads are replicated across tp / num_kv_heads ranks.
            kv_heads_per_rank = 1
            kv_replicated = True
            kv_replication_factor = tp / num_kv_heads
        elif num_kv_heads % tp == 0:
            kv_heads_per_rank = num_kv_heads // tp
            kv_replicated = False
            kv_replication_factor = 1.0
        else:
            kv_heads_per_rank = math.ceil(num_kv_heads / tp)
            kv_replicated = True
            kv_replication_factor = (kv_heads_per_rank * tp) / num_kv_heads
        elements_per_token_per_layer = 2 * kv_heads_per_rank * head_dim

    dense_layers = int(dimensions.get("dense_layer_count", layers))
    moe_layers = int(dimensions.get("moe_layer_count", 0))
    num_routed = int(dimensions.get("num_routed_experts", 0))
    inter_size = int(dimensions.get("intermediate_size", 0))
    moe_inter = int(dimensions.get("moe_intermediate_size", 0))
    shared_inter = int(dimensions.get("shared_expert_intermediate_size", 0))

    sharded_dimensions = dict(dimensions)
    if tp > 1 or pp > 1 or ep > 1:
        sharded_dimensions.update(
            {
                "num_hidden_layers": layers_per_rank,
                "num_attention_heads": q_heads_per_rank,
                "num_key_value_heads": kv_heads_per_rank,
                "kv_cache_elements_per_token_per_layer": (
                    elements_per_token_per_layer
                ),
                "sliding_attention_layers": sliding_layers_per_rank,
                "intermediate_size": (
                    max(1, math.ceil(inter_size / tp)) if inter_size > 0 else 0
                ),
                "shared_expert_intermediate_size": (
                    max(1, math.ceil(shared_inter / tp))
                    if shared_inter > 0
                    else 0
                ),
                "moe_intermediate_size": (
                    moe_inter
                    if ep > 1
                    else (
                        max(1, math.ceil(moe_inter / tp))
                        if moe_inter > 0
                        else 0
                    )
                ),
                "num_routed_experts": (
                    math.ceil(num_routed / ep) if num_routed > 0 else 0
                ),
                "moe_layer_count": (
                    math.ceil(moe_layers / pp) if moe_layers > 0 else 0
                ),
                "dense_layer_count": (
                    math.ceil(dense_layers / pp) if dense_layers > 0 else 0
                ),
            }
        )

    return {
        "layers_per_rank": layers_per_rank,
        "sliding_layers_per_rank": sliding_layers_per_rank,
        "q_heads_per_rank": q_heads_per_rank,
        "kv_heads_per_rank": kv_heads_per_rank,
        "original_kv_heads": num_kv_heads,
        "kv_replicated": kv_replicated,
        "kv_replication_factor": round(kv_replication_factor, 4),
        "elements_per_token_per_layer": elements_per_token_per_layer,
        "sharded_dimensions": sharded_dimensions,
    }


def estimate_serving_communication(
    dimensions: Mapping[str, Any],
    *,
    num_tokens: int,
    element_bytes: int,
    tp: int = 1,
    pp: int = 1,
    ep: int = 1,
    moe_imbalance_factor: float = 1.0,
    topology: Topology | None = None,
    interconnect: Mapping[str, Any] | None = None,
    microbench: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate per-layer and full-pass TP/EP/PP communication volumes and times."""

    num_tokens = max(1, int(num_tokens))
    hidden = int(dimensions["hidden_size"])
    layers = int(dimensions["num_hidden_layers"])
    moe_layers = int(dimensions.get("moe_layer_count", 0))
    top_k = max(1, int(dimensions.get("num_experts_per_token", 1)))

    bw_gbps = (
        float(interconnect["peer_bandwidth_gbps"])
        if interconnect is not None
        else DEFAULT_COLLECTIVE_BANDWIDTH_GBPS
    )
    lat_us = (
        float(interconnect["peer_latency_us"])
        if interconnect is not None
        else DEFAULT_COLLECTIVE_LATENCY_US
    )
    # When topology is supplied, let op_perf_model use topology parameters directly.
    eff_bw = None if topology is not None else bw_gbps
    eff_lat = None if topology is not None else lat_us

    warnings: list[str] = []
    extrapolated = False
    reliabilities: list[str] = []

    # 1. TP AllReduce: 2 per transformer layer (attention output + MLP output).
    tp_payload_bytes = num_tokens * hidden * element_bytes
    tp_per_layer_bytes = 2 * tp_payload_bytes if tp > 1 else 0
    if tp > 1:
        tp_est = estimate_collective_op(
            op="all_reduce",
            payload_bytes=tp_payload_bytes,
            world_size=tp,
            topology=topology,
            bandwidth_gbps=eff_bw,
            latency_us=eff_lat,
            microbench=microbench,
        )
        tp_single_us = float(tp_est["estimated_time_us"])
        tp_per_layer_us = 2.0 * tp_single_us
        tp_total_us = layers * tp_per_layer_us
        reliabilities.append(str(tp_est["reliability_label"]))
        extrapolated = extrapolated or bool(tp_est["extrapolated"])
        warnings.extend(tp_est["warnings"])
    else:
        tp_single_us = 0.0
        tp_per_layer_us = 0.0
        tp_total_us = 0.0

    # 2. EP AllToAll: dispatch + combine per MoE layer.
    ep_payload_bytes = num_tokens * top_k * hidden * element_bytes
    ep_per_moe_layer_bytes = 2 * ep_payload_bytes if (ep > 1 and moe_layers > 0) else 0
    if ep > 1 and moe_layers > 0:
        ep_est = estimate_collective_op(
            op="all_to_all",
            payload_bytes=ep_payload_bytes,
            world_size=ep,
            topology=topology,
            bandwidth_gbps=eff_bw,
            latency_us=eff_lat,
            moe_imbalance_factor=moe_imbalance_factor,
            microbench=microbench,
        )
        ep_single_us = float(ep_est["estimated_time_us"])
        ep_per_moe_layer_us = 2.0 * ep_single_us
        ep_total_us = moe_layers * ep_per_moe_layer_us
        reliabilities.append(str(ep_est["reliability_label"]))
        extrapolated = extrapolated or bool(ep_est["extrapolated"])
        warnings.extend(ep_est["warnings"])
    else:
        ep_single_us = 0.0
        ep_per_moe_layer_us = 0.0
        ep_total_us = 0.0

    # 3. PP P2P activation send between adjacent pipeline stages.
    pp_payload_bytes = num_tokens * hidden * element_bytes
    pp_hops = max(0, pp - 1)
    if pp > 1:
        pp_est = estimate_collective_op(
            op="broadcast",
            payload_bytes=pp_payload_bytes,
            world_size=2,
            topology=topology,
            bandwidth_gbps=eff_bw,
            latency_us=eff_lat,
            microbench=microbench,
        )
        pp_single_hop_us = float(pp_est["estimated_time_us"])
        pp_total_us = pp_hops * pp_single_hop_us
        reliabilities.append(str(pp_est["reliability_label"]))
        extrapolated = extrapolated or bool(pp_est["extrapolated"])
        warnings.extend(pp_est["warnings"])
    else:
        pp_single_hop_us = 0.0
        pp_total_us = 0.0

    total_comm_us = tp_total_us + ep_total_us + pp_total_us
    layers_per_stage = math.ceil(layers / pp)
    moe_layers_per_stage = math.ceil(moe_layers / pp) if moe_layers > 0 else 0
    per_stage_comm_us = (
        layers_per_stage * tp_per_layer_us
        + moe_layers_per_stage * ep_per_moe_layer_us
        + (pp_single_hop_us if pp > 1 else 0.0)
    )

    if not reliabilities:
        reliability = (
            "Calibrated (microbench)"
            if microbench is not None
            and microbench.get("provenance", {}).get("calibration_mode")
            == "measured_cuda"
            else "Modeled (analytical)"
        )
    elif "Modeled (extrapolated)" in reliabilities:
        reliability = "Modeled (extrapolated)"
    elif all(r == "Calibrated (microbench)" for r in reliabilities):
        reliability = "Calibrated (microbench)"
    elif "Modeled (synthetic_profile_baseline)" in reliabilities:
        reliability = "Modeled (synthetic_profile_baseline)"
    else:
        reliability = "Modeled (analytical)"

    # Deduplicate warnings while preserving order.
    deduped_warnings = list(dict.fromkeys(warnings))
    return {
        "num_tokens": num_tokens,
        "tp": {
            "degree": tp,
            "all_reduces_per_layer": 2 if tp > 1 else 0,
            "payload_bytes_per_op": tp_payload_bytes if tp > 1 else 0,
            "per_layer_bytes": tp_per_layer_bytes,
            "per_op_us": round(tp_single_us, 4),
            "per_layer_us": round(tp_per_layer_us, 4),
            "total_us": round(tp_total_us, 4),
        },
        "ep": {
            "degree": ep,
            "moe_layers": moe_layers,
            "all_to_alls_per_moe_layer": 2 if (ep > 1 and moe_layers > 0) else 0,
            "payload_bytes_per_op": (
                ep_payload_bytes if (ep > 1 and moe_layers > 0) else 0
            ),
            "per_moe_layer_bytes": ep_per_moe_layer_bytes,
            "moe_imbalance_factor": moe_imbalance_factor,
            "per_op_us": round(ep_single_us, 4),
            "per_moe_layer_us": round(ep_per_moe_layer_us, 4),
            "total_us": round(ep_total_us, 4),
        },
        "pp": {
            "degree": pp,
            "stage_handoffs": pp_hops,
            "payload_bytes_per_handoff": pp_payload_bytes if pp > 1 else 0,
            "per_handoff_us": round(pp_single_hop_us, 4),
            "total_us": round(pp_total_us, 4),
        },
        "total_communication_us": round(total_comm_us, 4),
        "per_stage_communication_us": round(per_stage_comm_us, 4),
        "reliability": reliability,
        "extrapolated": extrapolated,
        "warnings": deduped_warnings,
    }


def estimate_vllm_cudagraph_memory(
    dimensions: Mapping[str, Any],
    *,
    element_bytes: int,
    max_batch_size: int,
    capture_batch_sizes: Sequence[int] | None = None,
    tp: int = 1,
    pp: int = 1,
) -> dict[str, Any]:
    """Estimate vLLM CUDA Graph capture memory (``VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS``).

    Budgets CUDA graph descriptor/node memory, private graph pool overhead per
    captured batch size, and static I/O activation buffers for the largest
    captured decode batch.
    """

    max_batch_size = _positive_integer(max_batch_size, "max_batch_size")
    raw_sizes = (
        DEFAULT_CUDAGRAPH_CAPTURE_BATCH_SIZES
        if capture_batch_sizes is None
        else tuple(_positive_integer(s, "capture_batch_sizes") for s in capture_batch_sizes)
    )
    captured = sorted({s for s in raw_sizes if s <= max_batch_size})
    if not captured:
        captured = [max_batch_size]

    layers = int(dimensions["num_hidden_layers"])
    layers_per_rank = math.ceil(layers / max(1, pp))
    hidden = int(dimensions["hidden_size"])
    vocab = int(dimensions["vocab_size"])
    local_vocab = math.ceil(vocab / max(1, tp))
    max_captured = max(captured)

    # Per captured graph:
    # - CUDA graph runtime & kernel-node metadata (~2 MiB base + ~128 KiB per local layer)
    # - Per-graph private memory pool retained workspace for decode batch `b`
    per_graph_base_bytes = 2 * 2**20 + layers_per_rank * 128 * 1024
    per_graph_breakdown: list[dict[str, int]] = []
    graph_metadata_total = 0
    per_graph_pool_total = 0
    for batch_size in captured:
        pool_bytes = batch_size * hidden * 4 * element_bytes
        graph_metadata_total += per_graph_base_bytes
        per_graph_pool_total += pool_bytes
        per_graph_breakdown.append(
            {
                "batch_size": batch_size,
                "metadata_bytes": per_graph_base_bytes,
                "private_pool_bytes": pool_bytes,
                "subtotal_bytes": per_graph_base_bytes + pool_bytes,
            }
        )

    # Static I/O buffers shared across graphs (sized to largest captured batch).
    shared_io_bytes = (
        max_captured * (4 * hidden + local_vocab) * element_bytes
    )
    total_bytes = graph_metadata_total + per_graph_pool_total + shared_io_bytes

    return {
        "enabled": True,
        "method": "vllm_cudagraph_capture_budget_model",
        "reliability": "Modeled (analytical)",
        "captured_batch_sizes": captured,
        "captured_graph_count": len(captured),
        "max_captured_batch_size": max_captured,
        "layers_per_rank": layers_per_rank,
        "graph_metadata_bytes": int(graph_metadata_total),
        "private_pool_workspace_bytes": int(per_graph_pool_total),
        "shared_io_buffer_bytes": int(shared_io_bytes),
        "total_bytes": int(total_bytes),
        "by_batch_size": per_graph_breakdown,
    }


def build_serving_parallel_plan(
    dimensions: Mapping[str, Any],
    *,
    parameter_bytes: int,
    element_bytes: int,
    tp: int = 1,
    pp: int = 1,
    ep: int = 1,
    dp: int = 1,
    moe_imbalance_factor: float = 1.0,
    mla_kv_cache_layout: str = "auto",
    kv_cache_strategy: str = "paged",
    profile_id: str | None = None,
    platform: str | None = None,
    topology: Topology | Mapping[str, Any] | str | Path | None = None,
    microbench: Mapping[str, Any] | None = None,
    sample_tokens: int = 1,
) -> dict[str, Any]:
    """Assemble the complete multi-GPU serving parallelism plan."""

    tp, pp, ep, dp, imbalance = _validate_parallel_degrees(
        tp=tp,
        pp=pp,
        ep=ep,
        dp=dp,
        dimensions=dimensions,
        moe_imbalance_factor=moe_imbalance_factor,
    )
    resolved_topology = resolve_serving_topology(topology)
    gpus_per_replica = max(tp, ep) * pp
    total_gpus = gpus_per_replica * dp

    interconnect = resolve_interconnect_params(
        profile_id=profile_id,
        platform=platform,
        topology=resolved_topology,
        gpus_per_replica=gpus_per_replica,
    )
    weight_sharding = shard_model_weights(
        dimensions,
        parameter_bytes=parameter_bytes,
        tp=tp,
        pp=pp,
        ep=ep,
    )
    kv_sharding = shard_kv_cache_dimensions(
        dimensions,
        tp=tp,
        pp=pp,
        ep=ep,
        mla_kv_cache_layout=mla_kv_cache_layout,
        kv_cache_strategy=kv_cache_strategy,
    )
    sample_comm = estimate_serving_communication(
        dimensions,
        num_tokens=sample_tokens,
        element_bytes=element_bytes,
        tp=tp,
        pp=pp,
        ep=ep,
        moe_imbalance_factor=imbalance,
        topology=resolved_topology,
        interconnect=interconnect,
        microbench=microbench,
    )

    return {
        "enabled": (tp > 1 or pp > 1 or ep > 1 or dp > 1),
        "tp": tp,
        "pp": pp,
        "ep": ep,
        "dp": dp,
        "moe_imbalance_factor": imbalance,
        "gpus_per_replica": gpus_per_replica,
        "total_gpus": total_gpus,
        "interconnect": interconnect,
        "weight_sharding": weight_sharding,
        "kv_cache_sharding": {
            key: value
            for key, value in kv_sharding.items()
            if key != "sharded_dimensions"
        },
        "sharded_dimensions": kv_sharding["sharded_dimensions"],
        "per_step_communication": sample_comm,
        "reliability": sample_comm["reliability"],
    }


__all__ = [
    "DEFAULT_CUDAGRAPH_CAPTURE_BATCH_SIZES",
    "DEFAULT_HOST_PCIE_BANDWIDTH_GBPS",
    "build_serving_parallel_plan",
    "estimate_serving_communication",
    "estimate_vllm_cudagraph_memory",
    "resolve_interconnect_params",
    "resolve_serving_topology",
    "shard_kv_cache_dimensions",
    "shard_model_weights",
]
