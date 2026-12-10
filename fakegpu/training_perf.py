"""4D distributed training step-time, overlap scheduling, and MFU/HFU model.

Implements ``fakegpu.training_perf.v1`` on top of ``fakegpu.op_perf_model``:
- Per-layer Forward & Backward compute (GEMM, Attention, Memory ops, MoE GroupedGEMM)
  with activation checkpointing recomputation (``none``, ``selective``, ``full``).
- Tensor Parallelism (TP) AllReduce / Sequence-Parallel AllGather+ReduceScatter with
  configurable Async TP GEMM-communication overlap.
- Data Parallelism / FSDP / ZeRO-1/2/3 compute-communication overlap:
  - Forward prefetch overlap: ``max(t_comp_fwd, t_ag_next)`` + exposed first AllGather.
  - Backward overlap: ``max(t_comp_bwd, t_rs_prev + t_ag_recomp_next)`` + exposed tail RS.
  - Bucketed DDP / ZeRO-1/2 backward ReduceScatter/AllReduce overlap + optimizer step.
- Pipeline Parallelism (PP) bubble schedules (``gpipe``, ``1f1b``,
  ``interleaved_1f1b``, ``zerobubble``) and inter-stage P2P activation transfers.
- Context Parallelism (CP): Ring Attention P2P overlap vs DeepSpeed Ulysses AllToAll.
- Expert Parallelism (EP): MoE Dispatch + Combine AllToAll scaled by
  ``moe_imbalance_factor`` straggler skew.

All outputs carry honest reliability labels (``Modeled (analytical)``,
``Calibrated (microbench)``, ``Modeled (extrapolated)``, or
``Modeled (synthetic_profile_baseline)``) and identify hardware strictly by
``profile_id`` and ``architecture`` per ``AGENTS.md``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .llm_estimator import _decoder_dimensions, _inspect_checkpoint
from .microbench import DTYPE_ELEMENT_BYTES, load_microbench_profile, validate_microbench_profile
from .op_perf_model import (
    OpPerfModelError,
    _dtype_peak_flops,
    _normalize_dtype,
    _topology_effective_link_params,
    estimate_attention_op,
    estimate_collective_op,
    estimate_gemm_op,
    estimate_memory_op,
)
from .performance_model import PerformanceModelError, profile_roofline
from .platforms import PlatformError, load_platforms, resolve_platform
from .profile_catalog import get_profile
from .structured_io import load_mapping
from .topology import Topology


SCHEMA_VERSION = "fakegpu.training_perf.v1"

SUPPORTED_SHARDING_STRATEGIES = (
    "replicated",
    "zero1",
    "zero2",
    "zero3",
    "fsdp_full_shard",
    "fsdp_shard_grad_op",
    "fsdp_hybrid_shard",
)
SUPPORTED_ACTIVATION_CHECKPOINTING = ("none", "selective", "full")
SUPPORTED_PP_SCHEDULES = ("gpipe", "1f1b", "interleaved_1f1b", "zerobubble")
SUPPORTED_CP_MODES = ("ring", "ulysses")
SUPPORTED_OPTIMIZERS = ("adam", "adamw", "sgd", "sgd_momentum")
SUPPORTED_FUSION_MODES = ("eager", "torch_compile", "vllm_fused")

_SHARDING_ALIASES: dict[str, str] = {
    "replicated": "replicated",
    "ddp": "replicated",
    "no_shard": "replicated",
    "zero0": "replicated",
    "zero_0": "replicated",
    "zero-0": "replicated",
    "zero1": "zero1",
    "zero_1": "zero1",
    "zero-1": "zero1",
    "zero2": "zero2",
    "zero_2": "zero2",
    "zero-2": "zero2",
    "zero3": "zero3",
    "zero_3": "zero3",
    "zero-3": "zero3",
    "fsdp_full_shard": "fsdp_full_shard",
    "full_shard": "fsdp_full_shard",
    "fsdp_shard_grad_op": "fsdp_shard_grad_op",
    "shard_grad_op": "fsdp_shard_grad_op",
    "fsdp_hybrid_shard": "fsdp_hybrid_shard",
    "hybrid_shard": "fsdp_hybrid_shard",
    "hybrid_shard_zero2": "fsdp_hybrid_shard",
}

_RELIABILITY_INTERVALS: dict[str, tuple[float, float]] = {
    "Calibrated (microbench)": (0.88, 1.15),
    "Modeled (synthetic_profile_baseline)": (0.78, 1.35),
    "Modeled (analytical)": (0.75, 1.45),
    "Modeled (extrapolated)": (0.65, 1.65),
}

# PCIe unidirectional per-lane GB/s (decimal) matching fakegpu/data/platforms.json.
_PCIE_GEN_LANE_GBPS: dict[int, float] = {
    1: 0.25,
    2: 0.5,
    3: 0.984615,
    4: 1.969231,
    5: 3.938462,
    6: 7.375,
}

DEFAULT_INTER_NODE_BANDWIDTH_GBPS = 200.0  # Gbit/s per direction (25 GB/s)
DEFAULT_INTER_NODE_LATENCY_US = 8.0
DEFAULT_INTRA_NODE_NVLINK_LATENCY_US = 1.5
DEFAULT_INTRA_NODE_PCIE_LATENCY_US = 5.0


class TrainingPerfError(ValueError):
    """Raised when training performance inputs or parallel settings are invalid."""


def _pos_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise TrainingPerfError(f"{name} must be a positive integer")
    return int(value)


def _pos_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise TrainingPerfError(f"{name} must be a finite positive number")
    return float(value)


def normalize_sharding_strategy(strategy: str) -> str:
    cleaned = str(strategy or "replicated").strip().lower()
    resolved = _SHARDING_ALIASES.get(cleaned)
    if resolved is None:
        raise TrainingPerfError(
            f"unsupported sharding_strategy {strategy!r}; expected one of: "
            + ", ".join(SUPPORTED_SHARDING_STRATEGIES)
        )
    return resolved


def model_dimensions_from_params_billion(
    params_billion: float,
    *,
    hidden_size: int | None = None,
    vocab_size: int = 32768,
) -> dict[str, Any]:
    """Synthesize a Llama-style dense decoder configuration for ``params_billion``."""

    pb = _pos_float(params_billion, "params_billion")
    vocab = _pos_int(vocab_size, "vocab_size")
    target_params = pb * 1e9

    if hidden_size is not None:
        h = _pos_int(hidden_size, "hidden_size")
        head_dim = 128 if h >= 2048 and h % 128 == 0 else (64 if h % 64 == 0 else max(16, h // 8))
        n_heads = max(1, h // head_dim)
        n_kv_heads = min(n_heads, 8) if n_heads >= 8 and n_heads % 8 == 0 else n_heads
        intermediate = max(h, int(round((8.0 * h / 3.0) / 256.0)) * 256)
        per_layer = (
            2 * h * h
            + 2 * h * (n_kv_heads * head_dim)
            + 3 * h * intermediate
        )
        embed = 2 * vocab * h
        n_layers = max(2, int(round(max(1.0, target_params - embed) / max(1, per_layer))))
        # Round layers to even count for clean PP divisibility
        if n_layers > 2 and n_layers % 2 == 1:
            n_layers += 1
    else:
        # Standard Llama-like aspect ratios for common parameter scales
        presets: tuple[tuple[float, int, int, int, int, int], ...] = (
            (0.5, 24, 1024, 2816, 16, 4),
            (1.5, 24, 2048, 5632, 16, 4),
            (3.0, 28, 3072, 8192, 24, 8),
            (7.0, 32, 4096, 11008, 32, 8),
            (8.0, 32, 4096, 14336, 32, 8),
            (13.0, 40, 5120, 13824, 40, 8),
            (32.0, 64, 5120, 27648, 40, 8),
            (70.0, 80, 8192, 28672, 64, 8),
            (120.0, 96, 10240, 32768, 80, 8),
            (405.0, 126, 16384, 53248, 128, 8),
        )
        # Pick nearest preset on log scale, then adjust layers to match target_params
        best = min(presets, key=lambda p: abs(math.log(pb / p[0])))
        _, base_layers, h, intermediate, n_heads, n_kv_heads = best
        head_dim = h // n_heads
        per_layer = (
            2 * h * h
            + 2 * h * (n_kv_heads * head_dim)
            + 3 * h * intermediate
        )
        embed = 2 * vocab * h
        if abs(pb - best[0]) / best[0] < 0.08:
            n_layers = base_layers
        else:
            n_layers = max(2, int(round(max(1.0, target_params - embed) / max(1, per_layer))))
            if n_layers > 4 and n_layers % 2 == 1:
                n_layers += 1

    return _decoder_dimensions(
        {
            "num_hidden_layers": n_layers,
            "hidden_size": h,
            "intermediate_size": intermediate,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "vocab_size": vocab,
            "tie_word_embeddings": False,
        }
    )


def resolve_model_architecture(
    *,
    model_dir: str | Path | None = None,
    model_config: Mapping[str, Any] | None = None,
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
    params_billion: float | None = None,
) -> dict[str, Any]:
    """Resolve decoder architecture metadata and parameter counts."""

    checkpoint_params: int | None = None
    tied_embeddings = False
    raw_cfg: dict[str, Any] = {}

    if model_dir is not None:
        root = Path(model_dir).expanduser().resolve()
        config_path = root / "config.json"
        if not config_path.is_file():
            raise TrainingPerfError(f"model config not found: {config_path}")
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise TrainingPerfError("model config must be a JSON object")
        decoder_cfg = loaded.get("text_config", loaded)
        if not isinstance(decoder_cfg, dict):
            raise TrainingPerfError("text_config must be a JSON object")
        raw_cfg = dict(decoder_cfg)
        tied_embeddings = bool(raw_cfg.get("tie_word_embeddings", loaded.get("tie_word_embeddings", False)))
        try:
            ckpt_info, _ = _inspect_checkpoint(root)
            checkpoint_params = int(ckpt_info.get("parameter_count", 0)) or None
        except (FileNotFoundError, ValueError, OSError):
            checkpoint_params = None
        dims = _decoder_dimensions(raw_cfg)
    elif model_config is not None:
        # Fast-path if caller passes an already-resolved architecture dict
        if (
            "attention_kind" in model_config
            and "total_params" in model_config
            and "dense_layer_params" in model_config
            and moe_layer_count is None
            and tie_word_embeddings is None
        ):
            return dict(model_config)
        raw_cfg = dict(model_config)
        # Strip zero-valued MLA sentinel fields produced by _decoder_dimensions
        if raw_cfg.get("kv_lora_rank") == 0:
            for mla_key in ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
                raw_cfg.pop(mla_key, None)
        # Normalize friendly aliases before passing to _decoder_dimensions
        if "num_hidden_layers" not in raw_cfg and "num_layers" in raw_cfg:
            raw_cfg["num_hidden_layers"] = raw_cfg["num_layers"]
        if "num_key_value_heads" not in raw_cfg and "num_kv_heads" in raw_cfg:
            raw_cfg["num_key_value_heads"] = raw_cfg["num_kv_heads"]
        if "num_experts" not in raw_cfg and "num_routed_experts" in raw_cfg:
            raw_cfg["num_experts"] = raw_cfg["num_routed_experts"]
        if "num_experts_per_tok" not in raw_cfg and "num_experts_per_token" in raw_cfg:
            raw_cfg["num_experts_per_tok"] = raw_cfg["num_experts_per_token"]
        tied_embeddings = bool(raw_cfg.get("tie_word_embeddings", False))
        try:
            dims = _decoder_dimensions(raw_cfg)
        except ValueError as exc:
            raise TrainingPerfError(str(exc)) from exc
    elif any(v is not None for v in (num_layers, hidden_size, intermediate_size, num_attention_heads)):
        h = _pos_int(hidden_size, "hidden_size")
        l_count = _pos_int(num_layers, "num_layers")
        n_heads = _pos_int(num_attention_heads, "num_attention_heads")
        inter = (
            _pos_int(intermediate_size, "intermediate_size")
            if intermediate_size is not None
            else max(h, int(round((8.0 * h / 3.0) / 128.0)) * 128)
        )
        kv_heads = _pos_int(num_kv_heads, "num_kv_heads") if num_kv_heads is not None else n_heads
        vocab = _pos_int(vocab_size, "vocab_size") if vocab_size is not None else 32768
        raw_cfg = {
            "num_hidden_layers": l_count,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_attention_heads": n_heads,
            "num_key_value_heads": kv_heads,
            "vocab_size": vocab,
        }
        if head_dim is not None:
            raw_cfg["head_dim"] = _pos_int(head_dim, "head_dim")
        if num_experts is not None and num_experts > 0:
            raw_cfg["num_experts"] = _pos_int(num_experts, "num_experts")
            raw_cfg["num_experts_per_tok"] = (
                _pos_int(num_experts_per_tok, "num_experts_per_tok")
                if num_experts_per_tok is not None
                else min(2, num_experts)
            )
            if moe_intermediate_size is not None:
                raw_cfg["moe_intermediate_size"] = _pos_int(
                    moe_intermediate_size, "moe_intermediate_size"
                )
            if shared_expert_intermediate_size is not None and shared_expert_intermediate_size > 0:
                raw_cfg["shared_expert_intermediate_size"] = _pos_int(
                    shared_expert_intermediate_size, "shared_expert_intermediate_size"
                )
        tied_embeddings = bool(tie_word_embeddings) if tie_word_embeddings is not None else False
        try:
            dims = _decoder_dimensions(raw_cfg)
        except ValueError as exc:
            raise TrainingPerfError(str(exc)) from exc
    elif params_billion is not None:
        dims = model_dimensions_from_params_billion(
            params_billion,
            hidden_size=hidden_size,
            vocab_size=vocab_size if vocab_size is not None else 32768,
        )
        tied_embeddings = bool(tie_word_embeddings) if tie_word_embeddings is not None else False
    else:
        raise TrainingPerfError(
            "provide model_dir, model_config, explicit architecture dims "
            "(num_layers, hidden_size, num_attention_heads), or params_billion"
        )

    # Optional explicit overrides on top of loaded/constructed dimensions
    if moe_layer_count is not None:
        if (
            not isinstance(moe_layer_count, int)
            or isinstance(moe_layer_count, bool)
            or moe_layer_count < 0
            or moe_layer_count > int(dims["num_hidden_layers"])
        ):
            raise TrainingPerfError("moe_layer_count must be between 0 and num_layers")
        dims["moe_layer_count"] = int(moe_layer_count)
        dims["dense_layer_count"] = int(dims["num_hidden_layers"]) - int(moe_layer_count)
    if tie_word_embeddings is not None:
        tied_embeddings = bool(tie_word_embeddings)

    h = int(dims["hidden_size"])
    num_l = int(dims["num_hidden_layers"])
    n_heads = int(dims["num_attention_heads"])
    n_kv = int(dims["num_key_value_heads"])
    hd = int(dims["head_dim"])
    inter = int(dims["intermediate_size"])
    vocab = int(dims["vocab_size"])
    n_experts = int(dims["num_routed_experts"])
    top_k = int(dims["num_experts_per_token"])
    moe_inter = int(dims["moe_intermediate_size"])
    shared_inter = int(dims["shared_expert_intermediate_size"])
    moe_layers = int(dims["moe_layer_count"])
    dense_layers = int(dims["dense_layer_count"])
    attn_kind = str(dims["attention_kind"])

    # Attention parameters per layer
    if attn_kind == "multi_head_latent":
        kv_lora_rank = int(dims["kv_lora_rank"])
        qk_nope = int(dims["qk_nope_head_dim"])
        qk_rope = int(dims["qk_rope_head_dim"])
        v_hd = int(dims["v_head_dim"])
        q_lora_rank = dims.get("q_lora_rank")
        if q_lora_rank:
            q_params = h * int(q_lora_rank) + int(q_lora_rank) * (n_heads * hd)
        else:
            q_params = h * (n_heads * hd)
        kv_params = h * (kv_lora_rank + qk_rope) + kv_lora_rank * (n_heads * (qk_nope + v_hd))
        o_params = (n_heads * v_hd) * h
        attn_params_per_layer = q_params + kv_params + o_params + 2 * h
    else:
        q_params = h * (n_heads * hd)
        kv_params = 2 * h * (n_kv * hd)
        o_params = (n_heads * hd) * h
        attn_params_per_layer = q_params + kv_params + o_params + 2 * h

    # FFN parameters per layer (gated SwiGLU: gate, up, down = 3 * H * I)
    dense_ffn_params = 3 * h * inter
    dense_layer_params = attn_params_per_layer + dense_ffn_params

    if n_experts > 0 and moe_layers > 0:
        router_params = h * n_experts
        single_expert_params = 3 * h * moe_inter
        routed_expert_params_total = n_experts * single_expert_params
        routed_expert_params_active = top_k * single_expert_params
        shared_expert_params = 3 * h * shared_inter
        moe_non_routed_params = attn_params_per_layer + router_params + shared_expert_params
        moe_layer_params_total = moe_non_routed_params + routed_expert_params_total
        moe_layer_params_active = moe_non_routed_params + routed_expert_params_active
    else:
        router_params = 0
        single_expert_params = 0
        routed_expert_params_total = 0
        routed_expert_params_active = 0
        shared_expert_params = 0
        moe_non_routed_params = 0
        moe_layer_params_total = 0
        moe_layer_params_active = 0

    embed_params = vocab * h
    lm_head_params = 0 if tied_embeddings else vocab * h
    final_norm_params = h

    analytical_total_params = (
        dense_layers * dense_layer_params
        + moe_layers * moe_layer_params_total
        + embed_params
        + lm_head_params
        + final_norm_params
    )
    analytical_active_params = (
        dense_layers * dense_layer_params
        + moe_layers * moe_layer_params_active
        + embed_params
        + lm_head_params
        + final_norm_params
    )

    total_params = checkpoint_params if checkpoint_params is not None else analytical_total_params
    if checkpoint_params is not None and analytical_total_params > 0:
        active_ratio = analytical_active_params / analytical_total_params
        active_params = int(round(total_params * active_ratio))
    else:
        active_params = analytical_active_params

    return {
        **dims,
        "num_layers": num_l,
        "num_kv_heads": n_kv,
        "tie_word_embeddings": tied_embeddings,
        "attn_params_per_layer": attn_params_per_layer,
        "dense_layer_params": dense_layer_params,
        "moe_non_routed_params": moe_non_routed_params,
        "moe_routed_expert_params_total": routed_expert_params_total,
        "moe_layer_params_total": moe_layer_params_total,
        "moe_layer_params_active": moe_layer_params_active,
        "embedding_params": embed_params,
        "lm_head_params": lm_head_params,
        "total_params": int(total_params),
        "active_params": int(active_params),
        "checkpoint_parameter_count": checkpoint_params,
    }


def _resolve_platform_alias(platform_id: str) -> str:
    cleaned = platform_id.strip().lower()
    platforms = load_platforms()
    if cleaned in platforms or cleaned == "auto":
        return cleaned
    # Support common documentation alias like "hgx-a100-8gpu" -> "hgx-a100-8"
    if cleaned.endswith("gpu") and cleaned[:-3] in platforms:
        return cleaned[:-3]
    return cleaned


def _resolve_optional_topology(
    topology: Topology | Mapping[str, Any] | str | Path | None,
) -> Topology | None:
    if topology is None:
        return None
    if isinstance(topology, Topology):
        return topology
    if isinstance(topology, Mapping):
        return Topology.from_mapping(topology)
    return Topology.from_mapping(load_mapping(topology))


def _resolve_optional_microbench(
    microbench: Mapping[str, Any] | str | Path | None,
) -> dict[str, Any] | None:
    if microbench is None:
        return None
    if isinstance(microbench, Mapping):
        return validate_microbench_profile(microbench)
    return load_microbench_profile(microbench)


def _resolve_interconnect(
    profile_id: str,
    *,
    gpus_per_node: int,
    total_gpus: int,
    platform: str | None,
    topology: Topology | None,
    inter_node_bandwidth_gbps: float | None,
) -> dict[str, Any]:
    """Resolve intra-node and inter-node unidirectional GB/s & latency_us."""

    profile = get_profile(profile_id)
    intra_bw_GBps: float | None = None
    intra_lat_us = DEFAULT_INTRA_NODE_NVLINK_LATENCY_US
    has_nvlink = False
    resolved_platform_id: str | None = None

    if platform is not None:
        plat_key = _resolve_platform_alias(platform)
        device_count = min(gpus_per_node, total_gpus)
        try:
            resolved = resolve_platform([profile.id] * max(1, device_count), plat_key)
            resolved_platform_id = resolved.platform.id
            nvlink_ports = resolved.topology.ports(0) if device_count > 1 else ()
            if nvlink_ports:
                intra_bw_GBps = sum(float(port.bandwidth_gbps) for port in nvlink_ports)
                intra_lat_us = DEFAULT_INTRA_NODE_NVLINK_LATENCY_US
                has_nvlink = True
            else:
                slot = resolved.topology.slots[0]
                if slot.pcie is not None:
                    intra_bw_GBps = float(slot.pcie.bandwidth_gbps)
                elif slot.host_bandwidth_gbps:
                    intra_bw_GBps = float(slot.host_bandwidth_gbps)
                intra_lat_us = DEFAULT_INTRA_NODE_PCIE_LATENCY_US
                has_nvlink = False
        except PlatformError as exc:
            raise TrainingPerfError(str(exc)) from exc

    if intra_bw_GBps is None and topology is not None:
        topo_bw_GBps, topo_lat_us, topo_nvlink = _topology_effective_link_params(topology)
        intra_bw_GBps = topo_bw_GBps
        intra_lat_us = topo_lat_us
        has_nvlink = topo_nvlink

    if intra_bw_GBps is None:
        if profile.nvlink_bandwidth_gbps and profile.nvlink_bandwidth_gbps > 0:
            # Profile records bidirectional NVLink GB/s -> halve for unidirectional rate
            intra_bw_GBps = float(profile.nvlink_bandwidth_gbps) / 2.0
            intra_lat_us = DEFAULT_INTRA_NODE_NVLINK_LATENCY_US
            has_nvlink = True
        else:
            gen = int(profile.pcie_generation or 4)
            lanes = int(profile.pcie_lanes or 16)
            lane_rate = _PCIE_GEN_LANE_GBPS.get(gen, _PCIE_GEN_LANE_GBPS[4])
            intra_bw_GBps = lane_rate * lanes
            intra_lat_us = DEFAULT_INTRA_NODE_PCIE_LATENCY_US
            has_nvlink = False

    # Inter-node link: --inter-node-bandwidth-gbps is Gbit/s per direction (e.g. 400 Gbps NDR = 50 GB/s)
    if inter_node_bandwidth_gbps is not None:
        inter_bw_gbit = _pos_float(inter_node_bandwidth_gbps, "inter_node_bandwidth_gbps")
        inter_bw_GBps = inter_bw_gbit / 8.0
        inter_lat_us = DEFAULT_INTER_NODE_LATENCY_US
    elif topology is not None and len(set(topology.rank_nodes.values())) > 1:
        inter_bw_GBps, inter_lat_us, _ = _topology_effective_link_params(topology)
    else:
        inter_bw_GBps = DEFAULT_INTER_NODE_BANDWIDTH_GBPS / 8.0
        inter_lat_us = DEFAULT_INTER_NODE_LATENCY_US

    return {
        "intra_node_bw_GBps": float(intra_bw_GBps),
        "intra_node_latency_us": float(intra_lat_us),
        "intra_node_has_nvlink": bool(has_nvlink),
        "inter_node_bw_GBps": float(inter_bw_GBps),
        "inter_node_latency_us": float(inter_lat_us),
        "platform_id": resolved_platform_id,
    }


def _combine_reliability(labels: list[str]) -> str:
    if not labels:
        return "Modeled (analytical)"
    if "Modeled (extrapolated)" in labels:
        return "Modeled (extrapolated)"
    if all(label == "Calibrated (microbench)" for label in labels):
        return "Calibrated (microbench)"
    if "Modeled (synthetic_profile_baseline)" in labels:
        return "Modeled (synthetic_profile_baseline)"
    return "Modeled (analytical)"


def _estimate_layer_compute_us(
    profile_id: str,
    arch: Mapping[str, Any],
    *,
    is_moe_layer: bool,
    micro_batch_size: int,
    sequence_length: int,
    tp: int,
    cp: int,
    ep: int,
    cp_mode: str,
    sequence_parallel: bool,
    moe_imbalance_factor: float,
    dtype: str,
    fusion_mode: str,
    microbench: Mapping[str, Any] | None,
    labels_out: list[str],
    warnings_out: list[str],
) -> dict[str, float]:
    """Estimate forward & backward compute times (us) for one transformer layer."""

    elem_bytes = DTYPE_ELEMENT_BYTES[dtype]
    h = int(arch["hidden_size"])
    n_heads = int(arch["num_attention_heads"])
    n_kv = int(arch["num_key_value_heads"])
    hd = int(arch["head_dim"])
    attn_kind = str(arch["attention_kind"])

    s_local = sequence_length // cp
    t_local = micro_batch_size * s_local
    q_heads_local = max(1, n_heads // tp)
    kv_heads_local = max(1, n_kv // tp)

    def _gemm(m: int, n: int, k: int, grouped_experts: int = 1) -> dict[str, Any]:
        res = estimate_gemm_op(
            profile_id,
            m=max(1, m),
            n=max(1, n),
            k=max(1, k),
            dtype=dtype,
            grouped_experts=max(1, grouped_experts),
            microbench=microbench,
        )
        labels_out.append(res["reliability_label"])
        warnings_out.extend(res["warnings"])
        return res

    def _gemm_fwd_bwd(m: int, n: int, k: int, grouped_experts: int = 1) -> tuple[float, float, int]:
        """Return (fwd_us, bwd_us, fwd_flops) for Y[m,n] = X[m,k] @ W[k,n]."""
        fwd = _gemm(m, n, k, grouped_experts=grouped_experts)
        # Backward: dX[m,k] = dY[m,n] @ W^T[n,k] and dW[k,n] = X^T[k,m] @ dY[m,n]
        bwd_dx = _gemm(m, k, n, grouped_experts=grouped_experts)
        bwd_dw = _gemm(k, n, m, grouped_experts=grouped_experts)
        return (
            float(fwd["estimated_time_us"]),
            float(bwd_dx["estimated_time_us"]) + float(bwd_dw["estimated_time_us"]),
            int(fwd["metrics"]["flops"]),
        )

    gemm_fwd_us = 0.0
    gemm_bwd_us = 0.0
    gemm_fwd_flops = 0

    # 1. Attention projections
    if attn_kind == "multi_head_latent":
        kv_lora = int(arch["kv_lora_rank"])
        qk_nope = int(arch["qk_nope_head_dim"])
        qk_rope = int(arch["qk_rope_head_dim"])
        v_hd = int(arch["v_head_dim"])
        q_lora = arch.get("q_lora_rank")
        if q_lora:
            f1, b1, fl1 = _gemm_fwd_bwd(t_local, int(q_lora), h)
            f2, b2, fl2 = _gemm_fwd_bwd(t_local, q_heads_local * hd, int(q_lora))
            gemm_fwd_us += f1 + f2
            gemm_bwd_us += b1 + b2
            gemm_fwd_flops += fl1 + fl2
        else:
            f1, b1, fl1 = _gemm_fwd_bwd(t_local, q_heads_local * hd, h)
            gemm_fwd_us += f1
            gemm_bwd_us += b1
            gemm_fwd_flops += fl1
        f3, b3, fl3 = _gemm_fwd_bwd(t_local, kv_lora + qk_rope, h)
        f4, b4, fl4 = _gemm_fwd_bwd(t_local, q_heads_local * (qk_nope + v_hd), kv_lora)
        f5, b5, fl5 = _gemm_fwd_bwd(t_local, h, q_heads_local * v_hd)
        gemm_fwd_us += f3 + f4 + f5
        gemm_bwd_us += b3 + b4 + b5
        gemm_fwd_flops += fl3 + fl4 + fl5
    else:
        qkv_n = (q_heads_local + 2 * kv_heads_local) * hd
        f_qkv, b_qkv, fl_qkv = _gemm_fwd_bwd(t_local, qkv_n, h)
        f_o, b_o, fl_o = _gemm_fwd_bwd(t_local, h, q_heads_local * hd)
        gemm_fwd_us += f_qkv + f_o
        gemm_bwd_us += b_qkv + b_o
        gemm_fwd_flops += fl_qkv + fl_o

    # 2. Core Attention (Prefill-style full sequence training attention)
    if cp > 1 and cp_mode == "ulysses":
        attn_seq_q = sequence_length
        attn_seq_kv = sequence_length
        attn_heads = max(1, q_heads_local // cp)
        attn_kv_heads = max(1, kv_heads_local // cp)
    else:
        attn_seq_q = s_local
        attn_seq_kv = sequence_length
        attn_heads = q_heads_local
        attn_kv_heads = kv_heads_local

    if attn_kind == "multi_head_latent":
        attn_layout = "mla_decompressed"
        mla_kwargs: dict[str, Any] = {
            "mla_latent_dim": int(arch["kv_lora_rank"]),
            "mla_rope_dim": int(arch["qk_rope_head_dim"]),
            "mla_mode": "decompressed",
        }
    elif attn_kv_heads == attn_heads:
        attn_layout = "mha"
        mla_kwargs = {}
    elif attn_kv_heads == 1:
        attn_layout = "mqa"
        mla_kwargs = {}
    else:
        attn_layout = "gqa"
        mla_kwargs = {}

    attn_res = estimate_attention_op(
        profile_id,
        phase="prefill",
        batch=micro_batch_size,
        seq_q=attn_seq_q,
        seq_kv=attn_seq_kv,
        num_heads=attn_heads,
        num_kv_heads=attn_kv_heads,
        head_dim=hd,
        dtype=dtype,
        layout=attn_layout,
        causal=True,
        backend="flash_attn_2",
        microbench=microbench,
        **mla_kwargs,
    )
    labels_out.append(attn_res["reliability_label"])
    warnings_out.extend(attn_res["warnings"])
    attn_fwd_us = float(attn_res["estimated_time_us"])
    # FlashAttention backward is ~2.5x forward (1x S/P recompute + dV/dS/dQ/dK)
    attn_bwd_us = attn_fwd_us * 2.5
    attn_fwd_flops = int(attn_res["metrics"]["flops"])

    # 3. FFN or MoE GEMMs
    if not is_moe_layer:
        i_local = max(1, int(arch["intermediate_size"]) // tp)
        f_gu, b_gu, fl_gu = _gemm_fwd_bwd(t_local, 2 * i_local, h)
        f_dn, b_dn, fl_dn = _gemm_fwd_bwd(t_local, h, i_local)
        gemm_fwd_us += f_gu + f_dn
        gemm_bwd_us += b_gu + b_dn
        gemm_fwd_flops += fl_gu + fl_dn
    else:
        n_experts = int(arch["num_routed_experts"])
        top_k = int(arch["num_experts_per_token"])
        moe_i_local = max(1, int(arch["moe_intermediate_size"]) // tp)
        experts_local = max(1, n_experts // ep)
        # Router gate GEMM
        f_rt, b_rt, fl_rt = _gemm_fwd_bwd(t_local, n_experts, h)
        gemm_fwd_us += f_rt
        gemm_bwd_us += b_rt
        gemm_fwd_flops += fl_rt
        # Straggler rank receives moe_imbalance_factor * average routed tokens
        m_expert = max(
            1,
            int(math.ceil(t_local * top_k * moe_imbalance_factor / max(1, n_experts))),
        )
        f_egu, b_egu, fl_egu = _gemm_fwd_bwd(
            m_expert, 2 * moe_i_local, h, grouped_experts=experts_local
        )
        f_edn, b_edn, fl_edn = _gemm_fwd_bwd(
            m_expert, h, moe_i_local, grouped_experts=experts_local
        )
        gemm_fwd_us += f_egu + f_edn
        gemm_bwd_us += b_egu + b_edn
        gemm_fwd_flops += fl_egu + fl_edn
        shared_inter = int(arch["shared_expert_intermediate_size"])
        if shared_inter > 0:
            s_i_local = max(1, shared_inter // tp)
            f_sgu, b_sgu, fl_sgu = _gemm_fwd_bwd(t_local, 2 * s_i_local, h)
            f_sdn, b_sdn, fl_sdn = _gemm_fwd_bwd(t_local, h, s_i_local)
            gemm_fwd_us += f_sgu + f_sdn
            gemm_bwd_us += b_sgu + b_sdn
            gemm_fwd_flops += fl_sgu + fl_sdn

    # 4. Memory-bound ops: RMSNorm + RoPE + Residual + SwiGLU activation
    sp_tokens = max(1, t_local // tp) if (sequence_parallel and tp > 1) else t_local
    norm_tensor_bytes = int(math.ceil(sp_tokens * h * elem_bytes))
    attn_mem = estimate_memory_op(
        profile_id,
        ops=["rmsnorm", "rope", "residual_add"],
        total_input_bytes=2 * norm_tensor_bytes,
        total_output_bytes=norm_tensor_bytes,
        intermediate_bytes=norm_tensor_bytes,
        fusion_mode=fusion_mode,
        dtype=dtype,
        microbench=microbench,
    )
    labels_out.append(attn_mem["reliability_label"])
    warnings_out.extend(attn_mem["warnings"])

    ffn_act_dim = (
        max(1, int(arch["moe_intermediate_size"]) // tp) * max(1, int(arch["num_experts_per_token"]))
        if is_moe_layer
        else max(1, int(arch["intermediate_size"]) // tp)
    )
    ffn_act_bytes = int(math.ceil(t_local * ffn_act_dim * elem_bytes))
    ffn_mem = estimate_memory_op(
        profile_id,
        ops=["rmsnorm", "swiglu", "residual_add"],
        total_input_bytes=norm_tensor_bytes + 2 * ffn_act_bytes,
        total_output_bytes=norm_tensor_bytes + ffn_act_bytes,
        intermediate_bytes=ffn_act_bytes,
        fusion_mode=fusion_mode,
        dtype=dtype,
        microbench=microbench,
    )
    labels_out.append(ffn_mem["reliability_label"])
    warnings_out.extend(ffn_mem["warnings"])

    mem_attn_fwd_us = float(attn_mem["estimated_time_us"])
    mem_ffn_fwd_us = float(ffn_mem["estimated_time_us"])
    mem_fwd_us = mem_attn_fwd_us + mem_ffn_fwd_us
    mem_bwd_us = mem_fwd_us * 2.0

    fwd_total_us = gemm_fwd_us + attn_fwd_us + mem_fwd_us
    bwd_total_us = gemm_bwd_us + attn_bwd_us + mem_bwd_us
    total_fwd_flops = gemm_fwd_flops + attn_fwd_flops

    return {
        "fwd_us": fwd_total_us,
        "bwd_us": bwd_total_us,
        "gemm_fwd_us": gemm_fwd_us,
        "gemm_bwd_us": gemm_bwd_us,
        "attn_fwd_us": attn_fwd_us,
        "attn_bwd_us": attn_bwd_us,
        "mem_attn_fwd_us": mem_attn_fwd_us,
        "mem_fwd_us": mem_fwd_us,
        "fwd_flops": float(total_fwd_flops),
        "attn_fwd_flops": float(attn_fwd_flops),
    }


def _pp_bubble_ratio(pp: int, micro_batches: int, pp_schedule: str, pp_virtual_stages: int) -> float:
    if pp <= 1:
        return 0.0
    if pp_schedule in {"gpipe", "1f1b"}:
        return (pp - 1) / (micro_batches + pp - 1)
    if pp_schedule == "interleaved_1f1b":
        v = max(1, pp_virtual_stages)
        return (pp - 1) / (micro_batches * v + pp - 1)
    if pp_schedule == "zerobubble":
        # Documented analytical approximation for ZB-H1/ZB-H2 splitting B into B_x + B_w
        return (pp - 1) / (3 * micro_batches + pp - 1)
    raise TrainingPerfError(f"unsupported pp_schedule {pp_schedule!r}")


def estimate_training_step_performance(
    *,
    profile_id: str,
    model_dir: str | Path | None = None,
    model_config: Mapping[str, Any] | None = None,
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
    params_billion: float | None = None,
    dp: int = 1,
    tp: int = 1,
    pp: int = 1,
    cp: int = 1,
    ep: int = 1,
    sharding_strategy: str = "replicated",
    hybrid_shard_group_size: int | None = None,
    sequence_parallel: bool = False,
    async_tp_overlap: float = 0.0,
    activation_checkpointing: str = "none",
    pp_schedule: str = "1f1b",
    pp_virtual_stages: int = 1,
    cp_mode: str = "ring",
    moe_imbalance_factor: float = 1.0,
    micro_batch_size: int = 1,
    grad_accum_steps: int = 1,
    sequence_length: int = 2048,
    dtype: str = "bf16",
    optimizer: str = "adamw",
    fusion_mode: str = "torch_compile",
    gpus_per_node: int = 8,
    topology: Topology | Mapping[str, Any] | str | Path | None = None,
    platform: str | None = None,
    inter_node_bandwidth_gbps: float | None = None,
    microbench: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Estimate 4D distributed training step time, overlap schedule, and MFU/HFU."""

    dp = _pos_int(dp, "dp")
    tp = _pos_int(tp, "tp")
    pp = _pos_int(pp, "pp")
    cp = _pos_int(cp, "cp")
    ep = _pos_int(ep, "ep")
    micro_batch_size = _pos_int(micro_batch_size, "micro_batch_size")
    grad_accum_steps = _pos_int(grad_accum_steps, "grad_accum_steps")
    sequence_length = _pos_int(sequence_length, "sequence_length")
    pp_virtual_stages = _pos_int(pp_virtual_stages, "pp_virtual_stages")
    gpus_per_node = _pos_int(gpus_per_node, "gpus_per_node")

    if not isinstance(sequence_parallel, bool):
        raise TrainingPerfError("sequence_parallel must be a boolean")
    if (
        isinstance(async_tp_overlap, bool)
        or not isinstance(async_tp_overlap, (int, float))
        or not math.isfinite(float(async_tp_overlap))
        or not (0.0 <= float(async_tp_overlap) <= 1.0)
    ):
        raise TrainingPerfError("async_tp_overlap must be in [0.0, 1.0]")
    async_tp_overlap = float(async_tp_overlap)

    moe_imbalance_factor = _pos_float(moe_imbalance_factor, "moe_imbalance_factor")
    if moe_imbalance_factor < 1.0:
        raise TrainingPerfError("moe_imbalance_factor must be >= 1.0")

    norm_sharding = normalize_sharding_strategy(sharding_strategy)
    norm_ckpt = str(activation_checkpointing or "none").strip().lower()
    if norm_ckpt not in SUPPORTED_ACTIVATION_CHECKPOINTING:
        raise TrainingPerfError(
            f"activation_checkpointing must be one of: {', '.join(SUPPORTED_ACTIVATION_CHECKPOINTING)}"
        )
    norm_pp_sched = str(pp_schedule or "1f1b").strip().lower()
    if norm_pp_sched not in SUPPORTED_PP_SCHEDULES:
        raise TrainingPerfError(
            f"pp_schedule must be one of: {', '.join(SUPPORTED_PP_SCHEDULES)}"
        )
    norm_cp_mode = str(cp_mode or "ring").strip().lower()
    if norm_cp_mode not in SUPPORTED_CP_MODES:
        raise TrainingPerfError(
            f"cp_mode must be one of: {', '.join(SUPPORTED_CP_MODES)}"
        )
    norm_opt = str(optimizer or "adamw").strip().lower()
    if norm_opt not in SUPPORTED_OPTIMIZERS:
        raise TrainingPerfError(
            f"optimizer must be one of: {', '.join(SUPPORTED_OPTIMIZERS)}"
        )
    norm_fusion = str(fusion_mode or "torch_compile").strip().lower()
    if norm_fusion not in SUPPORTED_FUSION_MODES:
        raise TrainingPerfError(
            f"fusion_mode must be one of: {', '.join(SUPPORTED_FUSION_MODES)}"
        )

    try:
        norm_dtype = _normalize_dtype(dtype)
        hardware = profile_roofline(profile_id)
        peak_flops, precision_key = _dtype_peak_flops(hardware, norm_dtype)
    except (OpPerfModelError, PerformanceModelError, KeyError, ValueError) as exc:
        raise TrainingPerfError(str(exc)) from exc

    arch = resolve_model_architecture(
        model_dir=model_dir,
        model_config=model_config,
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
        params_billion=params_billion,
    )

    num_l = int(arch["num_layers"])
    n_heads = int(arch["num_attention_heads"])
    n_experts = int(arch["num_routed_experts"])
    moe_layers_total = int(arch["moe_layer_count"])

    if n_heads % tp != 0:
        raise TrainingPerfError(
            f"num_attention_heads ({n_heads}) must be divisible by tp ({tp})"
        )
    if sequence_length % cp != 0:
        raise TrainingPerfError(
            f"sequence_length ({sequence_length}) must be divisible by cp ({cp})"
        )
    if cp > 1 and norm_cp_mode == "ulysses" and (n_heads // tp) % cp != 0:
        raise TrainingPerfError(
            f"local attention heads ({n_heads // tp}) must be divisible by cp ({cp}) for ulysses mode"
        )
    if pp > num_l:
        raise TrainingPerfError(f"pp ({pp}) cannot exceed num_layers ({num_l})")
    if ep > 1:
        if n_experts == 0 or moe_layers_total == 0:
            raise TrainingPerfError("ep > 1 requires a Mixture-of-Experts model")
        if n_experts % ep != 0:
            raise TrainingPerfError(
                f"num_routed_experts ({n_experts}) must be divisible by ep ({ep})"
            )
        if ep > dp * tp:
            raise TrainingPerfError(f"ep ({ep}) cannot exceed dp * tp ({dp * tp})")

    total_gpus = dp * tp * pp * cp
    nodes = max(1, math.ceil(total_gpus / gpus_per_node))

    resolved_topo = _resolve_optional_topology(topology)
    resolved_mb = _resolve_optional_microbench(microbench)
    interconnect = _resolve_interconnect(
        hardware["profile_id"],
        gpus_per_node=gpus_per_node,
        total_gpus=total_gpus,
        platform=platform,
        topology=resolved_topo,
        inter_node_bandwidth_gbps=inter_node_bandwidth_gbps,
    )

    labels: list[str] = []
    warnings: list[str] = []
    elem_bytes = DTYPE_ELEMENT_BYTES[norm_dtype]
    h = int(arch["hidden_size"])
    s_local = sequence_length // cp
    t_local = micro_batch_size * s_local

    # Distribute layers across PP stages (budget the bottleneck/heaviest stage)
    stage_layers = math.ceil(num_l / pp)
    if moe_layers_total > 0:
        stage_moe_layers = min(stage_layers, math.ceil(moe_layers_total / pp))
        stage_dense_layers = max(0, stage_layers - stage_moe_layers)
    else:
        stage_moe_layers = 0
        stage_dense_layers = stage_layers

    eff_virtual_stages = (
        min(pp_virtual_stages, stage_layers) if norm_pp_sched == "interleaved_1f1b" else 1
    )

    # Helper for collective calls choosing intra-node vs inter-node link parameters
    def _coll_us(
        op: str,
        payload_bytes: int,
        world_size: int,
        *,
        spans_nodes: bool,
        imbalance: float = 1.0,
    ) -> float:
        if world_size <= 1 or payload_bytes <= 0:
            return 0.0
        if spans_nodes:
            bw = interconnect["inter_node_bw_GBps"]
            lat = interconnect["inter_node_latency_us"]
            alg = "hierarchical" if op != "all_to_all" else "ring"
            topo_arg = resolved_topo if (resolved_topo is not None and len(resolved_topo.ranks) == world_size) else None
        else:
            bw = interconnect["intra_node_bw_GBps"]
            lat = interconnect["intra_node_latency_us"]
            if op == "all_to_all":
                alg = "ring"
            elif interconnect["intra_node_has_nvlink"] and world_size <= 8:
                alg = "nvls"
            else:
                alg = "ring"
            topo_arg = resolved_topo if (resolved_topo is not None and len(resolved_topo.ranks) == world_size) else None

        res = estimate_collective_op(
            op=op,
            payload_bytes=int(payload_bytes),
            world_size=world_size,
            topology=topo_arg,
            bandwidth_gbps=None if topo_arg is not None else bw,
            latency_us=None if topo_arg is not None else lat,
            algorithm=alg,
            moe_imbalance_factor=imbalance,
            microbench=resolved_mb,
        )
        labels.append(res["reliability_label"])
        warnings.extend(res["warnings"])
        return float(res["estimated_time_us"])

    # Compute per-layer timings for dense and/or MoE layers
    dense_comp: dict[str, float] | None = None
    moe_comp: dict[str, float] | None = None
    if stage_dense_layers > 0:
        dense_comp = _estimate_layer_compute_us(
            hardware["profile_id"],
            arch,
            is_moe_layer=False,
            micro_batch_size=micro_batch_size,
            sequence_length=sequence_length,
            tp=tp,
            cp=cp,
            ep=1,
            cp_mode=norm_cp_mode,
            sequence_parallel=sequence_parallel,
            moe_imbalance_factor=1.0,
            dtype=norm_dtype,
            fusion_mode=norm_fusion,
            microbench=resolved_mb,
            labels_out=labels,
            warnings_out=warnings,
        )
    if stage_moe_layers > 0:
        moe_comp = _estimate_layer_compute_us(
            hardware["profile_id"],
            arch,
            is_moe_layer=True,
            micro_batch_size=micro_batch_size,
            sequence_length=sequence_length,
            tp=tp,
            cp=cp,
            ep=ep,
            cp_mode=norm_cp_mode,
            sequence_parallel=sequence_parallel,
            moe_imbalance_factor=moe_imbalance_factor,
            dtype=norm_dtype,
            fusion_mode=norm_fusion,
            microbench=resolved_mb,
            labels_out=labels,
            warnings_out=warnings,
        )

    # LM Head GEMM (on last PP stage, or single stage when pp == 1)
    vocab_local = max(1, int(arch["vocab_size"]) // tp)
    lm_head_fwd = estimate_gemm_op(
        hardware["profile_id"],
        m=t_local,
        n=vocab_local,
        k=h,
        dtype=norm_dtype,
        microbench=resolved_mb,
    )
    lm_head_bwd_dx = estimate_gemm_op(
        hardware["profile_id"],
        m=t_local,
        n=h,
        k=vocab_local,
        dtype=norm_dtype,
        microbench=resolved_mb,
    )
    lm_head_bwd_dw = estimate_gemm_op(
        hardware["profile_id"],
        m=h,
        n=vocab_local,
        k=t_local,
        dtype=norm_dtype,
        microbench=resolved_mb,
    )
    labels.extend(
        [
            lm_head_fwd["reliability_label"],
            lm_head_bwd_dx["reliability_label"],
            lm_head_bwd_dw["reliability_label"],
        ]
    )
    # Include LM head cost amortized per stage (1x when pp==1, 1/pp when pp>1)
    lm_head_fwd_us = float(lm_head_fwd["estimated_time_us"]) / pp
    lm_head_bwd_us = (
        float(lm_head_bwd_dx["estimated_time_us"]) + float(lm_head_bwd_dw["estimated_time_us"])
    ) / pp

    # TP communication per layer
    tp_spans_nodes = tp > gpus_per_node
    act_layer_bytes = int(math.ceil(t_local * h * elem_bytes))
    if tp > 1:
        if sequence_parallel:
            # 2x (AllGather + ReduceScatter) per layer in fwd and bwd
            t_ag_tp = _coll_us("all_gather", act_layer_bytes, tp, spans_nodes=tp_spans_nodes)
            t_rs_tp = _coll_us("reduce_scatter", act_layer_bytes, tp, spans_nodes=tp_spans_nodes)
            tp_comm_per_layer_fwd_raw_us = 2.0 * (t_ag_tp + t_rs_tp)
            tp_comm_per_layer_bwd_raw_us = 2.0 * (t_ag_tp + t_rs_tp)
        else:
            # 2x AllReduce per layer in fwd and bwd
            t_ar_tp = _coll_us("all_reduce", act_layer_bytes, tp, spans_nodes=tp_spans_nodes)
            tp_comm_per_layer_fwd_raw_us = 2.0 * t_ar_tp
            tp_comm_per_layer_bwd_raw_us = 2.0 * t_ar_tp
    else:
        tp_comm_per_layer_fwd_raw_us = 0.0
        tp_comm_per_layer_bwd_raw_us = 0.0

    # CP communication per layer
    cp_spans_nodes = (tp * cp) > gpus_per_node
    cp_bw = interconnect["inter_node_bw_GBps"] if cp_spans_nodes else interconnect["intra_node_bw_GBps"]
    cp_lat = interconnect["inter_node_latency_us"] if cp_spans_nodes else interconnect["intra_node_latency_us"]
    q_heads_local = max(1, n_heads // tp)
    kv_heads_local = max(1, int(arch["num_key_value_heads"]) // tp)
    hd = int(arch["head_dim"])

    def _cp_layer_us(attn_fwd_us: float, attn_bwd_us: float) -> tuple[float, float, float, float]:
        """Return (cp_fwd_raw, cp_fwd_exposed, cp_bwd_raw, cp_bwd_exposed)."""
        if cp <= 1:
            return 0.0, 0.0, 0.0, 0.0
        if norm_cp_mode == "ring":
            if arch["attention_kind"] == "multi_head_latent":
                kv_block_bytes = int(
                    math.ceil(
                        t_local * (int(arch["kv_lora_rank"]) + int(arch["qk_rope_head_dim"])) * elem_bytes
                    )
                )
            else:
                kv_block_bytes = int(math.ceil(2 * t_local * kv_heads_local * hd * elem_bytes))
            ring_step_fwd_us = cp_lat + (kv_block_bytes / (cp_bw * 1e9)) * 1e6
            ring_step_bwd_us = cp_lat + (2.0 * kv_block_bytes / (cp_bw * 1e9)) * 1e6
            fwd_raw = (cp - 1) * ring_step_fwd_us
            bwd_raw = (cp - 1) * ring_step_bwd_us
            # Ring overlaps each KV block transfer with local attention chunk compute
            attn_chunk_fwd = attn_fwd_us / cp
            attn_chunk_bwd = attn_bwd_us / cp
            fwd_exp = (cp - 1) * max(0.0, ring_step_fwd_us - attn_chunk_fwd) + cp_lat
            bwd_exp = (cp - 1) * max(0.0, ring_step_bwd_us - attn_chunk_bwd) + cp_lat
            return fwd_raw, min(fwd_raw, fwd_exp), bwd_raw, min(bwd_raw, bwd_exp)
        else:
            # DeepSpeed Ulysses: QKV AllToAll before attention + O AllToAll after attention (exposed)
            qkv_bytes = int(math.ceil(t_local * (q_heads_local + 2 * kv_heads_local) * hd * elem_bytes))
            o_bytes = int(math.ceil(t_local * q_heads_local * hd * elem_bytes))
            t_qkv = _coll_us("all_to_all", qkv_bytes, cp, spans_nodes=cp_spans_nodes)
            t_o = _coll_us("all_to_all", o_bytes, cp, spans_nodes=cp_spans_nodes)
            fwd_raw = t_qkv + t_o
            bwd_raw = t_qkv + t_o
            return fwd_raw, fwd_raw, bwd_raw, bwd_raw

    # EP communication per MoE layer
    ep_spans_nodes = (tp * ep) > gpus_per_node
    if ep > 1 and stage_moe_layers > 0:
        top_k = int(arch["num_experts_per_token"])
        ep_payload_bytes = int(math.ceil(t_local * top_k * h * elem_bytes))
        t_ep_one = _coll_us(
            "all_to_all",
            ep_payload_bytes,
            ep,
            spans_nodes=ep_spans_nodes,
            imbalance=moe_imbalance_factor,
        )
        # Dispatch + Combine in forward and backward
        ep_comm_per_moe_fwd_us = 2.0 * t_ep_one
        ep_comm_per_moe_bwd_us = 2.0 * t_ep_one
    else:
        ep_comm_per_moe_fwd_us = 0.0
        ep_comm_per_moe_bwd_us = 0.0

    # Build per-layer profile list for this PP stage
    layer_specs: list[dict[str, float]] = []
    for idx in range(stage_layers):
        is_moe = idx >= stage_dense_layers
        comp = moe_comp if is_moe else dense_comp
        assert comp is not None

        # Recompute cost per layer
        if norm_ckpt == "full":
            recomp_comp_us = comp["fwd_us"]
        elif norm_ckpt == "selective":
            recomp_comp_us = comp["attn_fwd_us"] + comp["mem_attn_fwd_us"]
        else:
            recomp_comp_us = 0.0

        # Async TP overlap per layer
        tp_fwd_ov = min(tp_comm_per_layer_fwd_raw_us * async_tp_overlap, comp["gemm_fwd_us"] * 0.85)
        tp_fwd_exp = max(0.0, tp_comm_per_layer_fwd_raw_us - tp_fwd_ov)
        tp_bwd_raw_total = tp_comm_per_layer_bwd_raw_us + (
            tp_comm_per_layer_fwd_raw_us if norm_ckpt == "full" else 0.0
        )
        tp_bwd_gemm_window = comp["gemm_bwd_us"] + (comp["gemm_fwd_us"] if norm_ckpt == "full" else 0.0)
        tp_bwd_ov = min(tp_bwd_raw_total * async_tp_overlap, tp_bwd_gemm_window * 0.85)
        tp_bwd_exp = max(0.0, tp_bwd_raw_total - tp_bwd_ov)

        # CP comm per layer
        cp_fwd_raw, cp_fwd_exp, cp_bwd_raw, cp_bwd_exp = _cp_layer_us(
            comp["attn_fwd_us"], comp["attn_bwd_us"]
        )
        if norm_ckpt in {"full", "selective"}:
            cp_bwd_raw += cp_fwd_raw
            cp_bwd_exp += cp_fwd_exp

        # EP comm per layer
        ep_fwd_us = ep_comm_per_moe_fwd_us if is_moe else 0.0
        ep_bwd_us = (
            (ep_comm_per_moe_bwd_us + (ep_comm_per_moe_fwd_us if norm_ckpt == "full" else 0.0))
            if is_moe
            else 0.0
        )

        # Per-layer parameter bytes owned on this TP/EP shard (before DP sharding)
        if is_moe:
            layer_param_count = (
                int(arch["moe_non_routed_params"]) // tp
                + int(arch["moe_routed_expert_params_total"]) // (ep * tp)
            )
        else:
            layer_param_count = int(arch["dense_layer_params"]) // tp
        layer_param_bytes = int(math.ceil(layer_param_count * elem_bytes))

        layer_specs.append(
            {
                "is_moe": 1.0 if is_moe else 0.0,
                "fwd_comp_us": comp["fwd_us"],
                "bwd_comp_us": comp["bwd_us"],
                "recomp_us": recomp_comp_us,
                "tp_fwd_raw_us": tp_comm_per_layer_fwd_raw_us,
                "tp_fwd_exp_us": tp_fwd_exp,
                "tp_bwd_raw_us": tp_bwd_raw_total,
                "tp_bwd_exp_us": tp_bwd_exp,
                "cp_fwd_raw_us": cp_fwd_raw,
                "cp_fwd_exp_us": cp_fwd_exp,
                "cp_bwd_raw_us": cp_bwd_raw,
                "cp_bwd_exp_us": cp_bwd_exp,
                "ep_fwd_us": ep_fwd_us,
                "ep_bwd_us": ep_bwd_us,
                "param_bytes": float(layer_param_bytes),
                "param_count": float(layer_param_count),
            }
        )

    # DP / FSDP / ZeRO sharding & overlap schedule
    if norm_sharding == "fsdp_hybrid_shard":
        default_shard_group = min(dp, max(1, gpus_per_node // max(1, tp * cp)))
        shard_dp = (
            _pos_int(hybrid_shard_group_size, "hybrid_shard_group_size")
            if hybrid_shard_group_size is not None
            else default_shard_group
        )
        shard_dp = min(dp, shard_dp)
        replica_dp = max(1, dp // shard_dp)
        shard_spans_nodes = (shard_dp * tp * cp) > gpus_per_node
        replica_spans_nodes = replica_dp > 1 and (dp * tp * cp) > gpus_per_node
    else:
        shard_dp = dp
        replica_dp = 1
        shard_spans_nodes = (dp * tp * cp) > gpus_per_node
        replica_spans_nodes = False

    # Precompute per-layer DP collective durations (cached by layer param_bytes)
    dp_ag_cache: dict[int, float] = {}
    dp_rs_cache: dict[int, float] = {}
    dp_ar_cache: dict[int, float] = {}
    dp_hybrid_ar_cache: dict[int, float] = {}

    def _layer_ag_us(p_bytes: int) -> float:
        if p_bytes not in dp_ag_cache:
            dp_ag_cache[p_bytes] = _coll_us("all_gather", p_bytes, shard_dp, spans_nodes=shard_spans_nodes)
        return dp_ag_cache[p_bytes]

    def _layer_rs_us(p_bytes: int) -> float:
        if p_bytes not in dp_rs_cache:
            dp_rs_cache[p_bytes] = _coll_us("reduce_scatter", p_bytes, shard_dp, spans_nodes=shard_spans_nodes)
        return dp_rs_cache[p_bytes]

    def _layer_ar_us(p_bytes: int) -> float:
        if p_bytes not in dp_ar_cache:
            dp_ar_cache[p_bytes] = _coll_us("all_reduce", p_bytes, dp, spans_nodes=shard_spans_nodes)
        return dp_ar_cache[p_bytes]

    def _layer_hybrid_ar_us(p_bytes: int) -> float:
        sharded_bytes = max(1, p_bytes // max(1, shard_dp))
        if sharded_bytes not in dp_hybrid_ar_cache:
            dp_hybrid_ar_cache[sharded_bytes] = _coll_us(
                "all_reduce", sharded_bytes, replica_dp, spans_nodes=replica_spans_nodes
            )
        return dp_hybrid_ar_cache[sharded_bytes]

    # Accumulate per-step breakdown across grad_accum_steps micro-batches
    compute_fwd_us = 0.0
    compute_bwd_us = 0.0
    recompute_us = 0.0
    tp_comm_exposed_us = 0.0
    tp_comm_unoverlapped_us = 0.0
    cp_comm_exposed_us = 0.0
    cp_comm_unoverlapped_us = 0.0
    ep_comm_exposed_us = 0.0
    dp_comm_exposed_us = 0.0
    dp_comm_unoverlapped_us = 0.0

    n_stage = len(layer_specs)

    for mb_idx in range(grad_accum_steps):
        is_last_mb = mb_idx == (grad_accum_steps - 1)

        # ---- Forward pass over stage layers ----
        if dp > 1 and norm_sharding in {"zero3", "fsdp_full_shard", "fsdp_hybrid_shard"}:
            # Exposed first-layer AllGather
            first_ag = _layer_ag_us(int(layer_specs[0]["param_bytes"]))
            dp_comm_exposed_us += first_ag
            dp_comm_unoverlapped_us += first_ag
        elif dp > 1 and norm_sharding == "fsdp_shard_grad_op" and mb_idx == 0:
            # FSDP SHARD_GRAD_OP gathers weights on first micro-batch and keeps them until bwd end
            first_ag = _layer_ag_us(int(layer_specs[0]["param_bytes"]))
            dp_comm_exposed_us += first_ag
            dp_comm_unoverlapped_us += first_ag

        for idx, spec in enumerate(layer_specs):
            compute_fwd_us += spec["fwd_comp_us"]
            tp_comm_exposed_us += spec["tp_fwd_exp_us"]
            tp_comm_unoverlapped_us += spec["tp_fwd_raw_us"]
            cp_comm_exposed_us += spec["cp_fwd_exp_us"]
            cp_comm_unoverlapped_us += spec["cp_fwd_raw_us"]
            ep_comm_exposed_us += spec["ep_fwd_us"]

            layer_fwd_active_us = (
                spec["fwd_comp_us"] + spec["tp_fwd_exp_us"] + spec["cp_fwd_exp_us"] + spec["ep_fwd_us"]
            )
            if idx + 1 < n_stage and dp > 1:
                next_pbytes = int(layer_specs[idx + 1]["param_bytes"])
                if norm_sharding in {"zero3", "fsdp_full_shard", "fsdp_hybrid_shard"}:
                    t_ag_next = _layer_ag_us(next_pbytes)
                    dp_comm_unoverlapped_us += t_ag_next
                    # t_fwd_layer = max(t_comp_fwd_layer, t_ag_next_layer)
                    dp_comm_exposed_us += max(0.0, t_ag_next - layer_fwd_active_us)
                elif norm_sharding == "fsdp_shard_grad_op" and mb_idx == 0:
                    t_ag_next = _layer_ag_us(next_pbytes)
                    dp_comm_unoverlapped_us += t_ag_next
                    dp_comm_exposed_us += max(0.0, t_ag_next - layer_fwd_active_us)

        compute_fwd_us += lm_head_fwd_us

        # ---- Backward pass over stage layers (reverse order) ----
        compute_bwd_us += lm_head_bwd_us

        run_rs_this_mb = dp > 1 and (
            is_last_mb or norm_sharding == "zero3"
        )

        for rev_pos, idx in enumerate(range(n_stage - 1, -1, -1)):
            spec = layer_specs[idx]
            compute_bwd_us += spec["bwd_comp_us"]
            recompute_us += spec["recomp_us"]
            tp_comm_exposed_us += spec["tp_bwd_exp_us"]
            tp_comm_unoverlapped_us += spec["tp_bwd_raw_us"]
            cp_comm_exposed_us += spec["cp_bwd_exp_us"]
            cp_comm_unoverlapped_us += spec["cp_bwd_raw_us"]
            ep_comm_exposed_us += spec["ep_bwd_us"]

            layer_bwd_active_us = (
                spec["bwd_comp_us"]
                + spec["recomp_us"]
                + spec["tp_bwd_exp_us"]
                + spec["cp_bwd_exp_us"]
                + spec["ep_bwd_us"]
            )

            if dp > 1:
                if norm_sharding in {"zero3", "fsdp_full_shard", "fsdp_hybrid_shard"}:
                    # Previous backward layer's ReduceScatter + next backward layer's AllGather
                    t_rs_prev = 0.0
                    if rev_pos > 0 and run_rs_this_mb:
                        prev_pbytes = int(layer_specs[idx + 1]["param_bytes"])
                        t_rs_prev = _layer_rs_us(prev_pbytes)
                        if norm_sharding == "fsdp_hybrid_shard" and replica_dp > 1 and is_last_mb:
                            t_rs_prev += _layer_hybrid_ar_us(prev_pbytes)
                    t_ag_next = 0.0
                    if idx > 0:
                        next_pbytes = int(layer_specs[idx - 1]["param_bytes"])
                        t_ag_next = _layer_ag_us(next_pbytes)
                    concurrent_comm = t_rs_prev + t_ag_next
                    dp_comm_unoverlapped_us += concurrent_comm
                    # t_bwd_layer = max(t_comp_bwd_layer, t_rs_prev + t_ag_recomp_next)
                    dp_comm_exposed_us += max(0.0, concurrent_comm - layer_bwd_active_us)
                elif is_last_mb:
                    # Bucketed backward gradient ReduceScatter (zero1/zero2/fsdp_shard_grad_op)
                    # or AllReduce (replicated DDP) overlapped with backward compute
                    if rev_pos > 0:
                        prev_pbytes = int(layer_specs[idx + 1]["param_bytes"])
                        if norm_sharding == "replicated":
                            t_grad_comm = _layer_ar_us(prev_pbytes)
                        else:
                            t_grad_comm = _layer_rs_us(prev_pbytes)
                        dp_comm_unoverlapped_us += t_grad_comm
                        dp_comm_exposed_us += max(0.0, t_grad_comm - layer_bwd_active_us)

        # Exposed tail ReduceScatter / AllReduce after the final backward layer (layer 0)
        if dp > 1:
            tail_pbytes = int(layer_specs[0]["param_bytes"])
            if norm_sharding in {"zero3", "fsdp_full_shard", "fsdp_hybrid_shard"}:
                if run_rs_this_mb:
                    tail_rs = _layer_rs_us(tail_pbytes)
                    if norm_sharding == "fsdp_hybrid_shard" and replica_dp > 1 and is_last_mb:
                        tail_rs += _layer_hybrid_ar_us(tail_pbytes)
                    dp_comm_unoverlapped_us += tail_rs
                    dp_comm_exposed_us += tail_rs
            elif is_last_mb:
                if norm_sharding == "replicated":
                    tail_comm = _layer_ar_us(tail_pbytes)
                else:
                    tail_comm = _layer_rs_us(tail_pbytes)
                dp_comm_unoverlapped_us += tail_comm
                dp_comm_exposed_us += tail_comm

    # Active pipeline time across all micro-batches on this PP stage
    active_pipeline_us = (
        compute_fwd_us
        + compute_bwd_us
        + recompute_us
        + tp_comm_exposed_us
        + dp_comm_exposed_us
        + cp_comm_exposed_us
        + ep_comm_exposed_us
    )

    # PP Bubble & P2P inter-stage activation transfer
    theoretical_bubble_ratio = _pp_bubble_ratio(
        pp, grad_accum_steps, norm_pp_sched, eff_virtual_stages
    )
    if pp > 1 and theoretical_bubble_ratio > 0.0:
        pp_bubble_us = active_pipeline_us * (
            theoretical_bubble_ratio / max(1e-9, 1.0 - theoretical_bubble_ratio)
        )
        # P2P boundary crosses nodes iff total_gpus > gpus_per_node and stages span nodes
        pp_spans_nodes = total_gpus > gpus_per_node and (dp * tp * cp) >= gpus_per_node
        pp_bw = interconnect["inter_node_bw_GBps"] if pp_spans_nodes else interconnect["intra_node_bw_GBps"]
        pp_lat = interconnect["inter_node_latency_us"] if pp_spans_nodes else interconnect["intra_node_latency_us"]
        p2p_tokens = max(1, t_local // tp) if (sequence_parallel and tp > 1) else t_local
        p2p_bytes = int(math.ceil(p2p_tokens * h * elem_bytes))
        p2p_one_us = pp_lat + (p2p_bytes / (pp_bw * 1e9)) * 1e6
        # Forward + backward P2P per micro-batch per virtual chunk (partially overlapped in steady state)
        pp_p2p_us = (pp_lat + 0.5 * max(0.0, p2p_one_us - pp_lat)) * 2.0 * eff_virtual_stages * grad_accum_steps
    else:
        pp_bubble_us = 0.0
        pp_p2p_us = 0.0

    # Optimizer step (memory-bound update of this rank's owned parameters/states)
    stage_param_count = int(sum(spec["param_count"] for spec in layer_specs))
    embed_local_count = (int(arch["embedding_params"]) + int(arch["lm_head_params"])) // (tp * pp)
    total_stage_param_count = stage_param_count + embed_local_count
    opt_shard_divisor = shard_dp if norm_sharding != "replicated" else 1
    owned_opt_params = max(1, math.ceil(total_stage_param_count / opt_shard_divisor))

    if norm_opt in {"adam", "adamw"}:
        # Read fp32 master + m + v + grad; write fp32 master + m + v + low-prec param
        opt_in_bytes = int(math.ceil(owned_opt_params * (12.0 + elem_bytes)))
        opt_out_bytes = int(math.ceil(owned_opt_params * (12.0 + elem_bytes)))
    elif norm_opt == "sgd_momentum":
        opt_in_bytes = int(math.ceil(owned_opt_params * (8.0 + elem_bytes)))
        opt_out_bytes = int(math.ceil(owned_opt_params * (8.0 + elem_bytes)))
    else:
        opt_in_bytes = int(math.ceil(owned_opt_params * (4.0 + elem_bytes)))
        opt_out_bytes = int(math.ceil(owned_opt_params * (4.0 + elem_bytes)))

    opt_res = estimate_memory_op(
        hardware["profile_id"],
        ops=[f"{norm_opt}_step"],
        total_input_bytes=max(1, opt_in_bytes),
        total_output_bytes=max(1, opt_out_bytes),
        intermediate_bytes=0,
        fusion_mode="torch_compile",
        dtype=norm_dtype,
        microbench=resolved_mb,
    )
    labels.append(opt_res["reliability_label"])
    warnings.extend(opt_res["warnings"])
    optimizer_step_us = float(opt_res["estimated_time_us"])

    # Post-optimizer parameter AllGather for ZeRO-1 and ZeRO-2
    if dp > 1 and norm_sharding in {"zero1", "zero2"}:
        total_stage_param_bytes = int(math.ceil(total_stage_param_count * elem_bytes))
        post_opt_ag = _coll_us("all_gather", total_stage_param_bytes, dp, spans_nodes=shard_spans_nodes)
        dp_comm_unoverlapped_us += post_opt_ag
        dp_comm_exposed_us += post_opt_ag

    # Convert to milliseconds
    breakdown_ms_raw = {
        "compute_fwd": compute_fwd_us / 1_000.0,
        "compute_bwd": compute_bwd_us / 1_000.0,
        "recompute": recompute_us / 1_000.0,
        "tp_comm_exposed": tp_comm_exposed_us / 1_000.0,
        "dp_comm_exposed": dp_comm_exposed_us / 1_000.0,
        "pp_bubble": pp_bubble_us / 1_000.0,
        "pp_p2p": pp_p2p_us / 1_000.0,
        "cp_comm_exposed": cp_comm_exposed_us / 1_000.0,
        "ep_comm_exposed": ep_comm_exposed_us / 1_000.0,
        "optimizer_step": optimizer_step_us / 1_000.0,
    }
    step_time_ms = sum(breakdown_ms_raw.values())
    step_time_s = step_time_ms / 1_000.0

    # Throughput, MFU, and HFU
    global_batch_seqs = dp * micro_batch_size * grad_accum_steps
    tokens_per_step = global_batch_seqs * sequence_length
    tokens_per_second_total = tokens_per_step / step_time_s if step_time_s > 0 else 0.0
    tokens_per_second_per_gpu = tokens_per_second_total / total_gpus

    active_params = int(arch["active_params"])
    total_peak_flops = total_gpus * peak_flops
    mfu_ratio = (
        (6.0 * active_params * tokens_per_step) / (step_time_s * total_peak_flops)
        if step_time_s > 0 and total_peak_flops > 0
        else 0.0
    )

    # Recompute FLOPs multiplier for HFU (standard 6N base + recomputed forward FLOPs)
    if norm_ckpt == "full":
        recomp_multiplier = 2.0
    elif norm_ckpt == "selective":
        # Fraction of forward FLOPs coming from attention
        rep_comp = dense_comp or moe_comp
        attn_frac = (
            rep_comp["attn_fwd_flops"] / max(1.0, rep_comp["fwd_flops"])
            if rep_comp is not None
            else 0.2
        )
        recomp_multiplier = 2.0 * attn_frac
    else:
        recomp_multiplier = 0.0

    hfu_ratio = (
        ((6.0 + recomp_multiplier) * active_params * tokens_per_step)
        / (step_time_s * total_peak_flops)
        if step_time_s > 0 and total_peak_flops > 0
        else 0.0
    )

    exposed_comm_ms = (
        breakdown_ms_raw["tp_comm_exposed"]
        + breakdown_ms_raw["dp_comm_exposed"]
        + breakdown_ms_raw["pp_p2p"]
        + breakdown_ms_raw["cp_comm_exposed"]
        + breakdown_ms_raw["ep_comm_exposed"]
    )
    exposed_comm_ratio = exposed_comm_ms / step_time_ms if step_time_ms > 0 else 0.0
    pipeline_bubble_ratio = (
        breakdown_ms_raw["pp_bubble"] / step_time_ms if step_time_ms > 0 else 0.0
    )

    # Dominant bottleneck diagnosis
    bottleneck_buckets = {
        "compute": breakdown_ms_raw["compute_fwd"] + breakdown_ms_raw["compute_bwd"],
        "recompute": breakdown_ms_raw["recompute"],
        "tp_communication": breakdown_ms_raw["tp_comm_exposed"],
        "dp_communication": breakdown_ms_raw["dp_comm_exposed"],
        "pipeline_bubble": breakdown_ms_raw["pp_bubble"] + breakdown_ms_raw["pp_p2p"],
        "cp_communication": breakdown_ms_raw["cp_comm_exposed"],
        "ep_communication": breakdown_ms_raw["ep_comm_exposed"],
        "optimizer": breakdown_ms_raw["optimizer_step"],
    }
    bottleneck = max(bottleneck_buckets.items(), key=lambda item: (item[1], item[0]))[0]

    reliability = _combine_reliability(labels)
    lo_mult, hi_mult = _RELIABILITY_INTERVALS.get(reliability, (0.75, 1.45))

    dedup_warnings = list(dict.fromkeys(warnings))
    if norm_pp_sched == "zerobubble" and pp > 1:
        dedup_warnings.append(
            "ZeroBubble schedule uses the documented analytical approximation "
            "(pp - 1) / (3 * micro_batches + pp - 1)."
        )

    dp_unov_ms = dp_comm_unoverlapped_us / 1_000.0
    dp_exp_ms = breakdown_ms_raw["dp_comm_exposed"]
    tp_unov_ms = tp_comm_unoverlapped_us / 1_000.0
    tp_exp_ms = breakdown_ms_raw["tp_comm_exposed"]
    cp_unov_ms = cp_comm_unoverlapped_us / 1_000.0
    cp_exp_ms = breakdown_ms_raw["cp_comm_exposed"]

    return {
        "schema_version": SCHEMA_VERSION,
        "profile_id": hardware["profile_id"],
        "architecture": hardware["architecture"].title(),
        "dtype": norm_dtype,
        "precision_key": precision_key,
        "optimizer": norm_opt,
        "parallelism": {
            "dp": dp,
            "tp": tp,
            "pp": pp,
            "cp": cp,
            "ep": ep,
            "total_gpus": total_gpus,
            "gpus_per_node": gpus_per_node,
            "nodes": nodes,
            "sharding_strategy": norm_sharding,
            "shard_group_size": shard_dp,
            "sequence_parallel": sequence_parallel,
            "async_tp_overlap": async_tp_overlap,
            "activation_checkpointing": norm_ckpt,
            "pp_schedule": norm_pp_sched,
            "pp_virtual_stages": eff_virtual_stages,
            "cp_mode": norm_cp_mode,
            "moe_imbalance_factor": moe_imbalance_factor,
        },
        "interconnect": {
            "platform_id": interconnect["platform_id"],
            "intra_node_bandwidth_GBps": round(interconnect["intra_node_bw_GBps"], 3),
            "intra_node_has_nvlink": interconnect["intra_node_has_nvlink"],
            "inter_node_bandwidth_GBps": round(interconnect["inter_node_bw_GBps"], 3),
        },
        "model": {
            "model_kind": arch["model_kind"],
            "num_layers": int(arch["num_layers"]),
            "hidden_size": int(arch["hidden_size"]),
            "intermediate_size": int(arch["intermediate_size"]),
            "num_attention_heads": int(arch["num_attention_heads"]),
            "num_kv_heads": int(arch["num_kv_heads"]),
            "head_dim": int(arch["head_dim"]),
            "vocab_size": int(arch["vocab_size"]),
            "num_routed_experts": int(arch["num_routed_experts"]),
            "num_experts_per_tok": int(arch["num_experts_per_token"]),
            "moe_layer_count": int(arch["moe_layer_count"]),
            "total_params": int(arch["total_params"]),
            "active_params": active_params,
        },
        "batch": {
            "micro_batch_size": micro_batch_size,
            "grad_accum_steps": grad_accum_steps,
            "sequence_length": sequence_length,
            "global_batch_seqs": global_batch_seqs,
            "tokens_per_step": tokens_per_step,
        },
        "step_time_ms": round(step_time_ms, 4),
        "step_time_interval_ms": {
            "lower": round(step_time_ms * lo_mult, 4),
            "expected": round(step_time_ms, 4),
            "upper": round(step_time_ms * hi_mult, 4),
        },
        "tokens_per_step": tokens_per_step,
        "tokens_per_second_total": round(tokens_per_second_total, 2),
        "tokens_per_second_per_gpu": round(tokens_per_second_per_gpu, 2),
        "mfu_percent": round(mfu_ratio * 100.0, 3),
        "hfu_percent": round(hfu_ratio * 100.0, 3),
        "exposed_comm_ratio": round(exposed_comm_ratio, 6),
        "pipeline_bubble_ratio": round(pipeline_bubble_ratio, 6),
        "theoretical_pipeline_bubble_ratio": round(theoretical_bubble_ratio, 6),
        "breakdown_ms": {key: round(val, 4) for key, val in breakdown_ms_raw.items()},
        "overlap_summary_ms": {
            "dp_comm_unoverlapped_ms": round(dp_unov_ms, 4),
            "dp_comm_exposed_ms": round(dp_exp_ms, 4),
            "dp_comm_hidden_ms": round(max(0.0, dp_unov_ms - dp_exp_ms), 4),
            "tp_comm_unoverlapped_ms": round(tp_unov_ms, 4),
            "tp_comm_exposed_ms": round(tp_exp_ms, 4),
            "tp_comm_hidden_ms": round(max(0.0, tp_unov_ms - tp_exp_ms), 4),
            "cp_comm_unoverlapped_ms": round(cp_unov_ms, 4),
            "cp_comm_exposed_ms": round(cp_exp_ms, 4),
            "cp_comm_hidden_ms": round(max(0.0, cp_unov_ms - cp_exp_ms), 4),
        },
        "bottleneck": bottleneck,
        "reliability": reliability,
        "warnings": dedup_warnings,
    }


__all__ = [
    "SCHEMA_VERSION",
    "SUPPORTED_ACTIVATION_CHECKPOINTING",
    "SUPPORTED_CP_MODES",
    "SUPPORTED_FUSION_MODES",
    "SUPPORTED_OPTIMIZERS",
    "SUPPORTED_PP_SCHEDULES",
    "SUPPORTED_SHARDING_STRATEGIES",
    "TrainingPerfError",
    "estimate_training_step_performance",
    "model_dimensions_from_params_billion",
    "normalize_sharding_strategy",
    "resolve_model_architecture",
]
