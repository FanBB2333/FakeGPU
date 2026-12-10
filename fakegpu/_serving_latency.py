"""Per-iteration LLM serving latency and speculative decoding speedup model.

Builds prefill, decode, mixed continuous-batching, and speculative-decoding
latency estimates on top of :mod:`fakegpu.op_perf_model` and
:mod:`fakegpu._serving_parallel`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ._serving_parallel import (
    estimate_serving_communication,
    resolve_interconnect_params,
    resolve_serving_topology,
)
from ._serving_types import ServingPlanError
from .microbench import DTYPE_ELEMENT_BYTES
from .op_perf_model import (
    estimate_attention_op,
    estimate_gemm_op,
    estimate_memory_op,
)
from .topology import Topology


SCHEMA_VERSION = "fakegpu.serving_latency.v1"

_RELIABILITY_INTERVALS: dict[str, tuple[float, float]] = {
    "Calibrated (microbench)": (0.88, 1.15),
    "Modeled (synthetic_profile_baseline)": (0.78, 1.35),
    "Modeled (analytical)": (0.75, 1.45),
    "Modeled (extrapolated)": (0.65, 1.65),
}

_DTYPE_ALIASES: dict[str, str] = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "half": "fp16",
    "float32": "fp32",
    "float": "fp32",
    "float64": "fp64",
    "double": "fp64",
    "float8": "fp8",
    "float8_e4m3fn": "fp8",
    "float8_e5m2": "fp8",
    "fp8_e4m3": "fp8",
    "fp8_e5m2": "fp8",
    "float4": "fp4",
}

DEFAULT_ITERATION_BASE_OVERHEAD_US = 15.0
DEFAULT_ITERATION_PER_SEQ_OVERHEAD_US = 0.5
DEFAULT_SPECULATIVE_SAMPLING_BASE_US = 12.0


def _normalize_dtype(dtype: str) -> str:
    cleaned = str(dtype or "bf16").strip().lower()
    return _DTYPE_ALIASES.get(cleaned, cleaned)


def _merge_reliability(labels: Sequence[str], *, extrapolated: bool) -> str:
    if extrapolated or "Modeled (extrapolated)" in labels:
        return "Modeled (extrapolated)"
    if labels and all(label == "Calibrated (microbench)" for label in labels):
        return "Calibrated (microbench)"
    if "Modeled (synthetic_profile_baseline)" in labels:
        return "Modeled (synthetic_profile_baseline)"
    return "Modeled (analytical)"


def _time_interval_ms(expected_ms: float, reliability: str) -> dict[str, float]:
    lo, hi = _RELIABILITY_INTERVALS.get(reliability, (0.75, 1.45))
    return {
        "lower": round(expected_ms * lo, 6),
        "expected": round(expected_ms, 6),
        "upper": round(expected_ms * hi, 6),
    }


def _attention_layout(
    dimensions: Mapping[str, Any],
    *,
    mla_mode: str = "latent",
) -> tuple[str, int | None, int | None, str]:
    kind = str(dimensions.get("attention_kind", "grouped_query"))
    num_heads = int(dimensions["num_attention_heads"])
    num_kv_heads = int(dimensions["num_key_value_heads"])
    if kind == "multi_head_latent":
        latent_dim = int(dimensions.get("kv_lora_rank") or 0)
        rope_dim = int(dimensions.get("qk_rope_head_dim") or 0)
        resolved_mode = "decompressed" if mla_mode == "decompressed" else "latent"
        return (
            "mla_decompressed" if resolved_mode == "decompressed" else "mla_latent",
            latent_dim if latent_dim > 0 else None,
            rope_dim,
            resolved_mode,
        )
    if num_kv_heads == 1:
        return "mqa", None, None, "latent"
    if num_kv_heads == num_heads:
        return "mha", None, None, "latent"
    return "gqa", None, None, "latent"


class ServingLatencyEngine:
    """Memoized per-iteration latency evaluator for a fixed serving deployment."""

    def __init__(
        self,
        *,
        profile_id: str,
        dimensions: Mapping[str, Any],
        dtype: str = "bf16",
        parallel: Mapping[str, Any] | None = None,
        microbench: Mapping[str, Any] | None = None,
        topology: Topology | Mapping[str, Any] | str | None = None,
        platform: str | None = None,
        cudagraph: bool = False,
        fusion_mode: str = "vllm_fused",
        attention_backend: str = "sdpa",
        mla_mode: str = "latent",
    ) -> None:
        self.profile_id = str(profile_id)
        self.dimensions = dict(dimensions)
        self.dtype = _normalize_dtype(dtype)
        self.element_bytes = max(
            1, int(math.ceil(DTYPE_ELEMENT_BYTES.get(self.dtype, 2.0)))
        )
        self.microbench = microbench
        self.topology = resolve_serving_topology(topology)
        self.cudagraph = bool(cudagraph)
        self.fusion_mode = str(fusion_mode or "vllm_fused")
        self.attention_backend = str(attention_backend or "sdpa")
        self.mla_mode = str(mla_mode or "latent")

        if parallel is not None:
            self.tp = int(parallel.get("tp", 1))
            self.pp = int(parallel.get("pp", 1))
            self.ep = int(parallel.get("ep", 1))
            self.dp = int(parallel.get("dp", 1))
            self.moe_imbalance_factor = float(
                parallel.get("moe_imbalance_factor", 1.0)
            )
            self.interconnect = dict(parallel.get("interconnect") or {})
            kv_sharding = parallel.get("kv_cache_sharding") or {}
            self.q_heads_local = int(
                kv_sharding.get(
                    "q_heads_per_rank",
                    max(
                        1,
                        math.ceil(
                            int(dimensions["num_attention_heads"]) / self.tp
                        ),
                    ),
                )
            )
            self.kv_heads_local = int(
                kv_sharding.get(
                    "kv_heads_per_rank",
                    max(
                        1,
                        int(dimensions["num_key_value_heads"]) // self.tp
                        if int(dimensions["num_key_value_heads"]) >= self.tp
                        else 1,
                    ),
                )
            )
        else:
            self.tp = 1
            self.pp = 1
            self.ep = 1
            self.dp = 1
            self.moe_imbalance_factor = 1.0
            self.interconnect = resolve_interconnect_params(
                profile_id=self.profile_id,
                platform=platform,
                topology=self.topology,
                gpus_per_replica=1,
            )
            self.q_heads_local = int(dimensions["num_attention_heads"])
            self.kv_heads_local = int(dimensions["num_key_value_heads"])

        if not self.interconnect:
            self.interconnect = resolve_interconnect_params(
                profile_id=self.profile_id,
                platform=platform,
                topology=self.topology,
                gpus_per_replica=max(self.tp, self.ep) * self.pp,
            )

        self._gemm_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._attn_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._mem_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._comm_cache: dict[int, dict[str, Any]] = {}

    def _gemm(
        self,
        *,
        m: int,
        n: int,
        k: int,
        batch: int = 1,
        grouped_experts: int = 1,
        cudagraph: bool = False,
    ) -> dict[str, Any]:
        key = (m, n, k, batch, grouped_experts, cudagraph)
        cached = self._gemm_cache.get(key)
        if cached is not None:
            return cached
        result = estimate_gemm_op(
            self.profile_id,
            m=max(1, int(m)),
            n=max(1, int(n)),
            k=max(1, int(k)),
            batch=max(1, int(batch)),
            dtype=self.dtype,
            grouped_experts=max(1, int(grouped_experts)),
            microbench=self.microbench,
            cudagraph=cudagraph,
        )
        self._gemm_cache[key] = result
        return result

    def _attention(
        self,
        *,
        phase: str,
        batch: int,
        seq_q: int,
        seq_kv: int,
        sliding_window: int | None,
        cudagraph: bool = False,
    ) -> dict[str, Any]:
        # Quantize seq_kv slightly only for very large decode batches in cache key
        # while keeping exact seq_kv for small/exact calls.
        layout, mla_latent, mla_rope, resolved_mla_mode = _attention_layout(
            self.dimensions,
            mla_mode=self.mla_mode,
        )
        head_dim = int(self.dimensions["head_dim"])
        kv_heads = min(self.kv_heads_local, self.q_heads_local)
        key = (phase, batch, seq_q, seq_kv, sliding_window, cudagraph)
        cached = self._attn_cache.get(key)
        if cached is not None:
            return cached
        result = estimate_attention_op(
            self.profile_id,
            phase=phase,
            batch=max(1, int(batch)),
            seq_q=max(1, int(seq_q)),
            seq_kv=max(1, int(seq_kv)),
            num_heads=max(1, self.q_heads_local),
            num_kv_heads=max(1, kv_heads),
            head_dim=head_dim,
            dtype=self.dtype,
            layout=layout,
            mla_latent_dim=mla_latent,
            mla_rope_dim=mla_rope,
            mla_mode=resolved_mla_mode,
            causal=True,
            sliding_window=sliding_window,
            backend=self.attention_backend,
            microbench=self.microbench,
            cudagraph=cudagraph,
        )
        self._attn_cache[key] = result
        return result

    def _memory_ops(
        self,
        *,
        num_tokens: int,
        cudagraph: bool = False,
    ) -> dict[str, Any]:
        key = (num_tokens, cudagraph)
        cached = self._mem_cache.get(key)
        if cached is not None:
            return cached
        hidden = int(self.dimensions["hidden_size"])
        inter = int(
            self.dimensions.get("intermediate_size")
            or self.dimensions.get("moe_intermediate_size")
            or hidden
        )
        local_inter = max(1, math.ceil(inter / self.tp))
        act_bytes = num_tokens * hidden * self.element_bytes
        mlp_act_bytes = num_tokens * local_inter * self.element_bytes
        # Per transformer layer: pre-attn RMSNorm + RoPE + post-attn residual/RMSNorm + SwiGLU + residual add.
        result = estimate_memory_op(
            self.profile_id,
            ops=("rmsnorm", "rope", "residual_add", "rmsnorm", "swiglu", "residual_add"),
            total_input_bytes=3 * act_bytes + 2 * mlp_act_bytes,
            total_output_bytes=2 * act_bytes + mlp_act_bytes,
            intermediate_bytes=2 * act_bytes + mlp_act_bytes,
            fusion_mode=self.fusion_mode,
            flops=num_tokens * (10 * hidden + 4 * local_inter),
            dtype=self.dtype,
            microbench=self.microbench,
            cudagraph=cudagraph,
        )
        self._mem_cache[key] = result
        return result

    def _comm(self, num_tokens: int) -> dict[str, Any]:
        cached = self._comm_cache.get(num_tokens)
        if cached is not None:
            return cached
        result = estimate_serving_communication(
            self.dimensions,
            num_tokens=num_tokens,
            element_bytes=self.element_bytes,
            tp=self.tp,
            pp=self.pp,
            ep=self.ep,
            moe_imbalance_factor=self.moe_imbalance_factor,
            topology=self.topology,
            interconnect=self.interconnect,
            microbench=self.microbench,
        )
        self._comm_cache[num_tokens] = result
        return result

    def _shared_layer_costs(
        self,
        *,
        num_tokens: int,
        num_logits_rows: int,
        cudagraph: bool,
    ) -> dict[str, Any]:
        """Compute linear, MoE, memory-op, and collective costs for M tokens."""

        dims = self.dimensions
        hidden = int(dims["hidden_size"])
        layers = int(dims["num_hidden_layers"])
        dense_layers = int(dims.get("dense_layer_count", layers))
        moe_layers = int(dims.get("moe_layer_count", 0))
        head_dim = int(dims["head_dim"])
        vocab = int(dims["vocab_size"])

        labels: list[str] = []
        warnings: list[str] = []
        extrapolated = False
        bottleneck_us: dict[str, float] = {
            "compute": 0.0,
            "memory": 0.0,
            "communication": 0.0,
            "launch": 0.0,
        }

        def _record(est: Mapping[str, Any], weight: float) -> float:
            nonlocal extrapolated
            t = float(est["estimated_time_us"]) * weight
            labels.append(str(est["reliability_label"]))
            if est.get("extrapolated"):
                extrapolated = True
            for w in est.get("warnings") or ():
                if w not in warnings:
                    warnings.append(str(w))
            bn = str(est.get("bottleneck") or "balanced")
            if bn in bottleneck_us:
                bottleneck_us[bn] += t
            else:
                bottleneck_us["compute"] += 0.5 * t
                bottleneck_us["memory"] += 0.5 * t
            return t

        # 1. Attention QKV + Output linear projections (all layers).
        if dims.get("attention_kind") == "multi_head_latent":
            q_lora = int(dims.get("q_lora_rank") or 0)
            kv_lora = int(dims.get("kv_lora_rank") or 0)
            qk_nope = int(dims.get("qk_nope_head_dim") or head_dim)
            qk_rope = int(dims.get("qk_rope_head_dim") or 0)
            v_dim = int(dims.get("v_head_dim") or head_dim)
            q_out_local = max(1, self.q_heads_local * (qk_nope + qk_rope))
            if q_lora > 0:
                q_a = self._gemm(m=num_tokens, n=q_lora, k=hidden, cudagraph=cudagraph)
                q_b = self._gemm(m=num_tokens, n=q_out_local, k=q_lora, cudagraph=cudagraph)
                qkv_layer_us = _record(q_a, layers) + _record(q_b, layers)
            else:
                q_proj = self._gemm(m=num_tokens, n=q_out_local, k=hidden, cudagraph=cudagraph)
                qkv_layer_us = _record(q_proj, layers)
            kv_a = self._gemm(
                m=num_tokens,
                n=max(1, kv_lora + qk_rope),
                k=hidden,
                cudagraph=cudagraph,
            )
            qkv_layer_us += _record(kv_a, layers)
            if self.mla_mode == "decompressed":
                kv_b = self._gemm(
                    m=num_tokens,
                    n=max(1, self.q_heads_local * (qk_nope + v_dim)),
                    k=max(1, kv_lora),
                    cudagraph=cudagraph,
                )
                qkv_layer_us += _record(kv_b, layers)
            o_proj = self._gemm(
                m=num_tokens,
                n=hidden,
                k=max(1, self.q_heads_local * v_dim),
                cudagraph=cudagraph,
            )
            attn_linear_us = qkv_layer_us + _record(o_proj, layers)
        else:
            q_dim_local = max(1, self.q_heads_local * head_dim)
            kv_dim_local = max(1, self.kv_heads_local * head_dim)
            qkv_proj = self._gemm(
                m=num_tokens,
                n=q_dim_local + 2 * kv_dim_local,
                k=hidden,
                cudagraph=cudagraph,
            )
            o_proj = self._gemm(
                m=num_tokens,
                n=hidden,
                k=q_dim_local,
                cudagraph=cudagraph,
            )
            attn_linear_us = _record(qkv_proj, layers) + _record(o_proj, layers)

        # 2. Dense MLP layers (fused gate+up, down).
        dense_mlp_us = 0.0
        if dense_layers > 0:
            inter = int(dims.get("intermediate_size") or 0)
            if inter > 0:
                inter_local = max(1, math.ceil(inter / self.tp))
                gate_up = self._gemm(
                    m=num_tokens,
                    n=2 * inter_local,
                    k=hidden,
                    cudagraph=cudagraph,
                )
                down = self._gemm(
                    m=num_tokens,
                    n=hidden,
                    k=inter_local,
                    cudagraph=cudagraph,
                )
                dense_mlp_us = _record(gate_up, dense_layers) + _record(
                    down, dense_layers
                )

        # 3. LM Head projection (once per step, over num_logits_rows).
        lm_head = self._gemm(
            m=max(1, num_logits_rows),
            n=max(1, math.ceil(vocab / self.tp)),
            k=hidden,
            cudagraph=cudagraph,
        )
        lm_head_us = _record(lm_head, 1.0)
        linear_us = attn_linear_us + dense_mlp_us + lm_head_us

        # 4. MoE layers (router + routed experts GroupedGEMM + shared experts).
        moe_us = 0.0
        num_routed = int(dims.get("num_routed_experts") or 0)
        if moe_layers > 0 and num_routed > 0:
            top_k = max(1, int(dims.get("num_experts_per_token") or 1))
            moe_inter = int(dims.get("moe_intermediate_size") or dims.get("intermediate_size") or hidden)
            shared_inter = int(dims.get("shared_expert_intermediate_size") or 0)

            router = self._gemm(
                m=num_tokens,
                n=num_routed,
                k=hidden,
                cudagraph=cudagraph,
            )
            moe_us += _record(router, moe_layers)

            local_experts = max(1, math.ceil(num_routed / self.ep))
            # Expected active experts on this rank & worst-case imbalanced tokens per expert.
            total_routed_assignments = num_tokens * top_k
            active_local_experts = min(
                local_experts,
                max(1, math.ceil(total_routed_assignments / self.ep)),
            )
            tokens_per_expert = max(
                1,
                math.ceil(
                    (total_routed_assignments / num_routed)
                    * self.moe_imbalance_factor
                ),
            )
            local_moe_inter = (
                moe_inter
                if self.ep > 1
                else max(1, math.ceil(moe_inter / self.tp))
            )
            expert_gate_up = self._gemm(
                m=tokens_per_expert,
                n=2 * local_moe_inter,
                k=hidden,
                grouped_experts=active_local_experts,
                cudagraph=cudagraph,
            )
            expert_down = self._gemm(
                m=tokens_per_expert,
                n=hidden,
                k=local_moe_inter,
                grouped_experts=active_local_experts,
                cudagraph=cudagraph,
            )
            moe_us += _record(expert_gate_up, moe_layers) + _record(
                expert_down, moe_layers
            )

            if shared_inter > 0:
                local_shared = max(1, math.ceil(shared_inter / self.tp))
                sh_up = self._gemm(
                    m=num_tokens,
                    n=2 * local_shared,
                    k=hidden,
                    cudagraph=cudagraph,
                )
                sh_down = self._gemm(
                    m=num_tokens,
                    n=hidden,
                    k=local_shared,
                    cudagraph=cudagraph,
                )
                moe_us += _record(sh_up, moe_layers) + _record(
                    sh_down, moe_layers
                )

        # 5. Memory-bound layer ops (RMSNorm, RoPE, SwiGLU, residual).
        mem_est = self._memory_ops(num_tokens=num_tokens, cudagraph=cudagraph)
        memory_ops_us = _record(mem_est, layers)

        # 6. Collectives (TP AllReduce + EP AllToAll + PP P2P).
        comm_est = self._comm(num_tokens)
        comm_us = float(comm_est["total_communication_us"])
        if comm_us > 0:
            labels.append(str(comm_est["reliability"]))
            if comm_est.get("extrapolated"):
                extrapolated = True
            for w in comm_est.get("warnings") or ():
                if w not in warnings:
                    warnings.append(str(w))
            bottleneck_us["communication"] += comm_us

        return {
            "linear_us": linear_us,
            "moe_us": moe_us,
            "memory_ops_us": memory_ops_us,
            "communication_us": comm_us,
            "bottleneck_us": bottleneck_us,
            "labels": labels,
            "warnings": warnings,
            "extrapolated": extrapolated,
            "comm_details": comm_est,
        }

    def _attention_layers_cost(
        self,
        *,
        phase: str,
        batch: int,
        seq_q: int,
        seq_kv: int,
        cudagraph: bool,
    ) -> tuple[float, list[str], list[str], bool, dict[str, float]]:
        layers = int(self.dimensions["num_hidden_layers"])
        sliding_layers = int(self.dimensions.get("sliding_attention_layers") or 0)
        sliding_window = self.dimensions.get("sliding_window_tokens")
        full_layers = max(0, layers - sliding_layers)

        total_us = 0.0
        labels: list[str] = []
        warnings: list[str] = []
        extrapolated = False
        bn_us = {"compute": 0.0, "memory": 0.0, "communication": 0.0, "launch": 0.0}

        def _add(count: int, window: int | None) -> None:
            nonlocal total_us, extrapolated
            if count <= 0:
                return
            est = self._attention(
                phase=phase,
                batch=batch,
                seq_q=seq_q,
                seq_kv=seq_kv,
                sliding_window=window,
                cudagraph=cudagraph,
            )
            t = float(est["estimated_time_us"]) * count
            total_us += t
            labels.append(str(est["reliability_label"]))
            if est.get("extrapolated"):
                extrapolated = True
            for w in est.get("warnings") or ():
                if w not in warnings:
                    warnings.append(str(w))
            bn = str(est.get("bottleneck") or "balanced")
            if bn in bn_us:
                bn_us[bn] += t
            else:
                bn_us["compute"] += 0.5 * t
                bn_us["memory"] += 0.5 * t

        _add(full_layers, None)
        if sliding_layers > 0:
            _add(
                sliding_layers,
                int(sliding_window) if sliding_window is not None else None,
            )
        return total_us, labels, warnings, extrapolated, bn_us

    def estimate_prefill_step(
        self,
        *,
        batch_size: int,
        chunk_tokens: int,
        kv_length: int | None = None,
    ) -> dict[str, Any]:
        """Estimate latency of one prefill (or chunked-prefill) forward step."""

        batch_size = max(1, int(batch_size))
        chunk_tokens = max(1, int(chunk_tokens))
        seq_kv = max(chunk_tokens, int(kv_length if kv_length is not None else chunk_tokens))
        total_tokens = batch_size * chunk_tokens

        shared = self._shared_layer_costs(
            num_tokens=total_tokens,
            num_logits_rows=batch_size,
            cudagraph=False,
        )
        attn_us, attn_labels, attn_warnings, attn_extrap, attn_bn = (
            self._attention_layers_cost(
                phase="prefill",
                batch=batch_size,
                seq_q=chunk_tokens,
                seq_kv=seq_kv,
                cudagraph=False,
            )
        )
        overhead_us = (
            DEFAULT_ITERATION_BASE_OVERHEAD_US
            + DEFAULT_ITERATION_PER_SEQ_OVERHEAD_US * batch_size
        )

        return self._finalize_step(
            phase="prefill",
            num_tokens=total_tokens,
            batch_size=batch_size,
            shared=shared,
            attention_us=attn_us,
            attn_labels=attn_labels,
            attn_warnings=attn_warnings,
            attn_extrap=attn_extrap,
            attn_bn=attn_bn,
            overhead_us=overhead_us,
        )

    def estimate_decode_step(
        self,
        *,
        active_kv_lengths: Sequence[int] | None = None,
        batch_size: int | None = None,
        kv_length: int | None = None,
        tokens_per_seq: int = 1,
    ) -> dict[str, Any]:
        """Estimate latency of one decode (or speculative verify) iteration."""

        if active_kv_lengths is not None:
            if not active_kv_lengths:
                raise ServingPlanError("active_kv_lengths must be non-empty")
            b_size = len(active_kv_lengths)
            avg_kv = max(1, round(sum(active_kv_lengths) / b_size))
        else:
            b_size = max(1, int(batch_size or 1))
            avg_kv = max(1, int(kv_length or 1))

        tokens_per_seq = max(1, int(tokens_per_seq))
        total_tokens = b_size * tokens_per_seq
        use_cg = self.cudagraph and tokens_per_seq == 1

        shared = self._shared_layer_costs(
            num_tokens=total_tokens,
            num_logits_rows=total_tokens,
            cudagraph=use_cg,
        )
        attn_us, attn_labels, attn_warnings, attn_extrap, attn_bn = (
            self._attention_layers_cost(
                phase="decode",
                batch=b_size,
                seq_q=tokens_per_seq,
                seq_kv=avg_kv,
                cudagraph=use_cg,
            )
        )
        overhead_us = (
            (5.0 if use_cg else DEFAULT_ITERATION_BASE_OVERHEAD_US)
            + DEFAULT_ITERATION_PER_SEQ_OVERHEAD_US * b_size
        )

        return self._finalize_step(
            phase="decode" if tokens_per_seq == 1 else "verify",
            num_tokens=total_tokens,
            batch_size=b_size,
            shared=shared,
            attention_us=attn_us,
            attn_labels=attn_labels,
            attn_warnings=attn_warnings,
            attn_extrap=attn_extrap,
            attn_bn=attn_bn,
            overhead_us=overhead_us,
        )

    def estimate_mixed_iteration(
        self,
        *,
        decode_kv_lengths: Sequence[int] = (),
        prefill_chunks: Sequence[tuple[int, int]] = (),
    ) -> dict[str, Any]:
        """Estimate one vLLM V1 continuous-batching step mixing decode + prefill."""

        num_decode = len(decode_kv_lengths)
        num_prefill_seqs = len(prefill_chunks)
        total_prefill_tokens = sum(max(1, int(chunk)) for chunk, _ in prefill_chunks)
        total_tokens = num_decode + total_prefill_tokens
        total_seqs = num_decode + num_prefill_seqs
        if total_tokens <= 0:
            return {
                "phase": "idle",
                "num_tokens": 0,
                "batch_size": 0,
                "total_time_us": 0.0,
                "total_time_ms": 0.0,
                "breakdown_us": {
                    "linear_us": 0.0,
                    "attention_us": 0.0,
                    "moe_us": 0.0,
                    "memory_ops_us": 0.0,
                    "communication_us": 0.0,
                    "overhead_us": 0.0,
                },
                "bottleneck": "balanced",
                "reliability": "Modeled (analytical)",
                "extrapolated": False,
                "warnings": [],
            }

        use_cg = self.cudagraph and num_prefill_seqs == 0
        shared = self._shared_layer_costs(
            num_tokens=total_tokens,
            num_logits_rows=max(1, total_seqs),
            cudagraph=use_cg,
        )

        attn_us = 0.0
        attn_labels: list[str] = []
        attn_warnings: list[str] = []
        attn_extrap = False
        attn_bn = {"compute": 0.0, "memory": 0.0, "communication": 0.0, "launch": 0.0}

        if num_decode > 0:
            avg_decode_kv = max(1, round(sum(decode_kv_lengths) / num_decode))
            d_us, d_labels, d_warn, d_ext, d_bn = self._attention_layers_cost(
                phase="decode",
                batch=num_decode,
                seq_q=1,
                seq_kv=avg_decode_kv,
                cudagraph=use_cg,
            )
            attn_us += d_us
            attn_labels.extend(d_labels)
            attn_warnings.extend(d_warn)
            attn_extrap = attn_extrap or d_ext
            for k, v in d_bn.items():
                attn_bn[k] += v

        if num_prefill_seqs > 0:
            # Group prefill chunks using average chunk size and average KV context
            # so continuous-batching loops stay O(1) per iteration.
            avg_chunk = max(1, round(total_prefill_tokens / num_prefill_seqs))
            avg_prefill_kv = max(
                avg_chunk,
                round(sum(max(c, kv) for c, kv in prefill_chunks) / num_prefill_seqs),
            )
            p_us, p_labels, p_warn, p_ext, p_bn = self._attention_layers_cost(
                phase="prefill",
                batch=num_prefill_seqs,
                seq_q=avg_chunk,
                seq_kv=avg_prefill_kv,
                cudagraph=False,
            )
            attn_us += p_us
            attn_labels.extend(p_labels)
            attn_warnings.extend(p_warn)
            attn_extrap = attn_extrap or p_ext
            for k, v in p_bn.items():
                attn_bn[k] += v

        overhead_us = (
            (5.0 if use_cg else DEFAULT_ITERATION_BASE_OVERHEAD_US)
            + DEFAULT_ITERATION_PER_SEQ_OVERHEAD_US * total_seqs
        )

        phase_name = (
            "mixed"
            if (num_decode > 0 and num_prefill_seqs > 0)
            else ("prefill" if num_prefill_seqs > 0 else "decode")
        )
        return self._finalize_step(
            phase=phase_name,
            num_tokens=total_tokens,
            batch_size=total_seqs,
            shared=shared,
            attention_us=attn_us,
            attn_labels=attn_labels,
            attn_warnings=attn_warnings,
            attn_extrap=attn_extrap,
            attn_bn=attn_bn,
            overhead_us=overhead_us,
        )

    def _finalize_step(
        self,
        *,
        phase: str,
        num_tokens: int,
        batch_size: int,
        shared: Mapping[str, Any],
        attention_us: float,
        attn_labels: Sequence[str],
        attn_warnings: Sequence[str],
        attn_extrap: bool,
        attn_bn: Mapping[str, float],
        overhead_us: float,
    ) -> dict[str, Any]:
        linear_us = float(shared["linear_us"])
        moe_us = float(shared["moe_us"])
        memory_ops_us = float(shared["memory_ops_us"])
        comm_us = float(shared["communication_us"])
        total_us = (
            linear_us
            + attention_us
            + moe_us
            + memory_ops_us
            + comm_us
            + overhead_us
        )

        bn = dict(shared["bottleneck_us"])
        for k, v in attn_bn.items():
            bn[k] = bn.get(k, 0.0) + float(v)
        bn["launch"] = bn.get("launch", 0.0) + overhead_us
        dominant_bottleneck = max(
            bn.items(),
            key=lambda item: (item[1], item[0]),
        )[0]

        all_labels = [*shared["labels"], *attn_labels]
        extrapolated = bool(shared["extrapolated"]) or bool(attn_extrap)
        reliability = _merge_reliability(all_labels, extrapolated=extrapolated)
        warnings = list(dict.fromkeys([*shared["warnings"], *attn_warnings]))
        total_ms = total_us / 1_000.0

        return {
            "phase": phase,
            "num_tokens": num_tokens,
            "batch_size": batch_size,
            "total_time_us": round(total_us, 4),
            "total_time_ms": round(total_ms, 6),
            "time_interval_ms": _time_interval_ms(total_ms, reliability),
            "breakdown_us": {
                "linear_us": round(linear_us, 4),
                "attention_us": round(attention_us, 4),
                "moe_us": round(moe_us, 4),
                "memory_ops_us": round(memory_ops_us, 4),
                "communication_us": round(comm_us, 4),
                "overhead_us": round(overhead_us, 4),
            },
            "bottleneck": dominant_bottleneck,
            "reliability": reliability,
            "extrapolated": extrapolated,
            "warnings": warnings,
        }


def estimate_prefill_step_latency(
    profile_id: str,
    dimensions: Mapping[str, Any],
    *,
    batch_size: int = 1,
    chunk_tokens: int,
    kv_length: int | None = None,
    dtype: str = "bf16",
    parallel: Mapping[str, Any] | None = None,
    microbench: Mapping[str, Any] | None = None,
    topology: Topology | Mapping[str, Any] | str | None = None,
    platform: str | None = None,
    fusion_mode: str = "vllm_fused",
    attention_backend: str = "sdpa",
    mla_mode: str = "latent",
) -> dict[str, Any]:
    """Estimate latency breakdown for a single prefill chunk step."""

    engine = ServingLatencyEngine(
        profile_id=profile_id,
        dimensions=dimensions,
        dtype=dtype,
        parallel=parallel,
        microbench=microbench,
        topology=topology,
        platform=platform,
        cudagraph=False,
        fusion_mode=fusion_mode,
        attention_backend=attention_backend,
        mla_mode=mla_mode,
    )
    return engine.estimate_prefill_step(
        batch_size=batch_size,
        chunk_tokens=chunk_tokens,
        kv_length=kv_length,
    )


def estimate_decode_step_latency(
    profile_id: str,
    dimensions: Mapping[str, Any],
    *,
    active_kv_lengths: Sequence[int] | None = None,
    batch_size: int | None = None,
    kv_length: int | None = None,
    tokens_per_seq: int = 1,
    dtype: str = "bf16",
    parallel: Mapping[str, Any] | None = None,
    microbench: Mapping[str, Any] | None = None,
    topology: Topology | Mapping[str, Any] | str | None = None,
    platform: str | None = None,
    cudagraph: bool = False,
    fusion_mode: str = "vllm_fused",
    attention_backend: str = "sdpa",
    mla_mode: str = "latent",
) -> dict[str, Any]:
    """Estimate latency breakdown for a single decode iteration."""

    engine = ServingLatencyEngine(
        profile_id=profile_id,
        dimensions=dimensions,
        dtype=dtype,
        parallel=parallel,
        microbench=microbench,
        topology=topology,
        platform=platform,
        cudagraph=cudagraph,
        fusion_mode=fusion_mode,
        attention_backend=attention_backend,
        mla_mode=mla_mode,
    )
    return engine.estimate_decode_step(
        active_kv_lengths=active_kv_lengths,
        batch_size=batch_size,
        kv_length=kv_length,
        tokens_per_seq=tokens_per_seq,
    )


def expected_speculative_accepted_tokens(
    speculative_tokens: int,
    acceptance_rate: float,
) -> float:
    """Expected tokens produced per target verification step: E[tau]."""

    k = int(speculative_tokens)
    alpha = float(acceptance_rate)
    if k <= 0:
        raise ServingPlanError("speculative_tokens must be a positive integer")
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ServingPlanError("acceptance_rate must be finite and in [0, 1]")
    if math.isclose(alpha, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def estimate_speculative_speedup(
    profile_id: str,
    target_dimensions: Mapping[str, Any],
    draft_dimensions: Mapping[str, Any],
    *,
    batch_size: int,
    kv_length: int,
    speculative_tokens: int,
    acceptance_rate: float,
    target_dtype: str = "bf16",
    draft_dtype: str | None = None,
    parallel: Mapping[str, Any] | None = None,
    microbench: Mapping[str, Any] | None = None,
    topology: Topology | Mapping[str, Any] | str | None = None,
    platform: str | None = None,
    cudagraph: bool = False,
    fusion_mode: str = "vllm_fused",
    attention_backend: str = "sdpa",
) -> dict[str, Any]:
    """Model real end-to-end speculative decoding speedup vs standard decode."""

    k = int(speculative_tokens)
    alpha = float(acceptance_rate)
    e_tau = expected_speculative_accepted_tokens(k, alpha)
    resolved_draft_dtype = draft_dtype or target_dtype

    target_engine = ServingLatencyEngine(
        profile_id=profile_id,
        dimensions=target_dimensions,
        dtype=target_dtype,
        parallel=parallel,
        microbench=microbench,
        topology=topology,
        platform=platform,
        cudagraph=cudagraph,
        fusion_mode=fusion_mode,
        attention_backend=attention_backend,
    )
    # Draft model typically runs with the same TP/PP or TP=1 if smaller; clamp TP to draft heads.
    draft_parallel: dict[str, Any] | None = None
    if parallel is not None:
        draft_tp = min(
            int(parallel.get("tp", 1)),
            int(draft_dimensions["num_attention_heads"]),
        )
        draft_pp = min(
            int(parallel.get("pp", 1)),
            int(draft_dimensions["num_hidden_layers"]),
        )
        draft_parallel = {
            **parallel,
            "tp": draft_tp,
            "pp": draft_pp,
            "ep": 1,
            "kv_cache_sharding": {
                "q_heads_per_rank": max(
                    1,
                    math.ceil(
                        int(draft_dimensions["num_attention_heads"]) / draft_tp
                    ),
                ),
                "kv_heads_per_rank": max(
                    1,
                    int(draft_dimensions["num_key_value_heads"]) // draft_tp
                    if int(draft_dimensions["num_key_value_heads"]) >= draft_tp
                    else 1,
                ),
            },
        }
    draft_engine = ServingLatencyEngine(
        profile_id=profile_id,
        dimensions=draft_dimensions,
        dtype=resolved_draft_dtype,
        parallel=draft_parallel,
        microbench=microbench,
        topology=topology,
        platform=platform,
        cudagraph=cudagraph,
        fusion_mode=fusion_mode,
        attention_backend=attention_backend,
    )

    # 1. Baseline target decode (1 token/seq)
    base_step = target_engine.estimate_decode_step(
        batch_size=batch_size,
        kv_length=kv_length,
        tokens_per_seq=1,
    )
    tpot_base_us = float(base_step["total_time_us"])

    # 2. K sequential draft decode steps
    draft_mid_kv = kv_length + max(0, (k - 1) // 2)
    draft_single = draft_engine.estimate_decode_step(
        batch_size=batch_size,
        kv_length=draft_mid_kv,
        tokens_per_seq=1,
    )
    t_draft_us = k * float(draft_single["total_time_us"])

    # 3. Target parallel verification of K + 1 tokens per sequence
    verify_step = target_engine.estimate_decode_step(
        batch_size=batch_size,
        kv_length=kv_length + k,
        tokens_per_seq=k + 1,
    )
    t_verify_us = float(verify_step["total_time_us"])

    # 4. Rejection sampling + KV rollback metadata overhead
    t_sampling_us = (
        DEFAULT_SPECULATIVE_SAMPLING_BASE_US
        + 1.5 * k
        + 0.5 * batch_size
    )

    round_us = t_draft_us + t_verify_us + t_sampling_us
    tpot_spec_us = round_us / e_tau
    speedup = (tpot_base_us / tpot_spec_us) if tpot_spec_us > 0 else 0.0
    degraded = speedup < 1.0

    warnings = list(
        dict.fromkeys(
            [
                *base_step["warnings"],
                *draft_single["warnings"],
                *verify_step["warnings"],
            ]
        )
    )
    if degraded:
        warnings.append(
            f"Speculative decoding degrades TPOT ({speedup:.2f}x < 1.0x) at "
            f"batch_size={batch_size}, K={k}, acceptance_rate={alpha:.2f}: "
            f"verify bottleneck is {verify_step['bottleneck']!r} "
            f"(t_verify={t_verify_us / 1000:.3f} ms vs baseline {tpot_base_us / 1000:.3f} ms)."
        )

    reliability = _merge_reliability(
        [
            str(base_step["reliability"]),
            str(draft_single["reliability"]),
            str(verify_step["reliability"]),
        ],
        extrapolated=(
            bool(base_step["extrapolated"])
            or bool(draft_single["extrapolated"])
            or bool(verify_step["extrapolated"])
        ),
    )

    return {
        "speculative_tokens": k,
        "acceptance_rate": alpha,
        "batch_size": batch_size,
        "kv_length": kv_length,
        "expected_tokens_per_step": round(e_tau, 6),
        "tpot_base_ms": round(tpot_base_us / 1_000.0, 6),
        "tpot_spec_ms": round(tpot_spec_us / 1_000.0, 6),
        "t_draft_ms": round(t_draft_us / 1_000.0, 6),
        "t_verify_ms": round(t_verify_us / 1_000.0, 6),
        "t_sampling_ms": round(t_sampling_us / 1_000.0, 6),
        "round_time_ms": round(round_us / 1_000.0, 6),
        "speedup": round(speedup, 4),
        "degraded": degraded,
        "baseline_bottleneck": base_step["bottleneck"],
        "verify_bottleneck": verify_step["bottleneck"],
        "reliability": reliability,
        "warnings": warnings,
    }


def estimate_serving_latency(
    profile_id: str,
    dimensions: Mapping[str, Any],
    *,
    active_sequences: int,
    prompt_tokens: int,
    generated_tokens: int,
    dtype: str = "bf16",
    prefill_chunk_tokens: int | None = None,
    shared_prefix_tokens: int = 0,
    parallel: Mapping[str, Any] | None = None,
    microbench: Mapping[str, Any] | None = None,
    topology: Topology | Mapping[str, Any] | str | None = None,
    platform: str | None = None,
    cudagraph: bool = False,
    fusion_mode: str = "vllm_fused",
    attention_backend: str = "sdpa",
    mla_mode: str = "latent",
    speculative: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute static TTFT, TPOT/ITL, and steady-state serving throughput."""

    engine = ServingLatencyEngine(
        profile_id=profile_id,
        dimensions=dimensions,
        dtype=dtype,
        parallel=parallel,
        microbench=microbench,
        topology=topology,
        platform=platform,
        cudagraph=cudagraph,
        fusion_mode=fusion_mode,
        attention_backend=attention_backend,
        mla_mode=mla_mode,
    )

    uncached_prompt = max(1, int(prompt_tokens) - int(shared_prefix_tokens))
    chunk = (
        min(uncached_prompt, int(prefill_chunk_tokens))
        if prefill_chunk_tokens is not None
        else uncached_prompt
    )
    num_chunks = max(1, math.ceil(uncached_prompt / chunk))

    # Prefill across chunks for one request arriving into the engine.
    prefill_breakdown_us = {
        "linear_us": 0.0,
        "attention_us": 0.0,
        "moe_us": 0.0,
        "memory_ops_us": 0.0,
        "communication_us": 0.0,
        "overhead_us": 0.0,
    }
    prefill_total_us = 0.0
    prefill_labels: list[str] = []
    prefill_warnings: list[str] = []
    prefill_extrap = False
    last_prefill_step: dict[str, Any] | None = None

    processed = int(shared_prefix_tokens)
    remaining = uncached_prompt
    while remaining > 0:
        step_chunk = min(chunk, remaining)
        processed += step_chunk
        remaining -= step_chunk
        step = engine.estimate_prefill_step(
            batch_size=1,
            chunk_tokens=step_chunk,
            kv_length=processed,
        )
        last_prefill_step = step
        prefill_total_us += float(step["total_time_us"])
        for k in prefill_breakdown_us:
            prefill_breakdown_us[k] += float(step["breakdown_us"][k])
        prefill_labels.append(str(step["reliability"]))
        prefill_extrap = prefill_extrap or bool(step["extrapolated"])
        prefill_warnings.extend(step["warnings"])

    ttft_ms = prefill_total_us / 1_000.0

    # Steady-state decode at midpoint KV length across active_sequences.
    mid_kv_len = max(1, int(prompt_tokens) + max(0, int(generated_tokens) // 2))
    decode_step = engine.estimate_decode_step(
        batch_size=active_sequences,
        kv_length=mid_kv_len,
        tokens_per_seq=1,
    )
    tpot_ms = float(decode_step["total_time_ms"])
    itl_ms = tpot_ms

    # Speculative decoding real speedup when draft model & acceptance rate are supplied.
    speculative_latency: dict[str, Any] | None = None
    effective_tpot_ms = tpot_ms
    if speculative is not None:
        acceptance_rate = speculative.get("acceptance_rate")
        if acceptance_rate is not None:
            speculative_latency = estimate_speculative_speedup(
                profile_id,
                dimensions,
                speculative["model"],
                batch_size=active_sequences,
                kv_length=mid_kv_len,
                speculative_tokens=int(speculative["speculative_tokens"]),
                acceptance_rate=float(acceptance_rate),
                target_dtype=dtype,
                draft_dtype=str(speculative.get("dtype") or dtype),
                parallel=parallel,
                microbench=microbench,
                topology=topology,
                platform=platform,
                cudagraph=cudagraph,
                fusion_mode=fusion_mode,
                attention_backend=attention_backend,
            )
            effective_tpot_ms = float(speculative_latency["tpot_spec_ms"])
        else:
            speculative_latency = {
                "enabled": True,
                "status": "acceptance_rate_not_provided",
                "speedup": None,
                "degraded": None,
                "warnings": [
                    "Provide --speculative-acceptance-rate to compute speculative decoding latency speedup."
                ],
            }

    e2e_ms = ttft_ms + max(0, int(generated_tokens) - 1) * effective_tpot_ms
    dp = engine.dp
    output_tps = (
        dp * active_sequences / (effective_tpot_ms / 1_000.0)
        if effective_tpot_ms > 0
        else 0.0
    )
    rps = (
        dp * active_sequences / (e2e_ms / 1_000.0)
        if e2e_ms > 0
        else 0.0
    )
    total_tps = rps * (int(prompt_tokens) + int(generated_tokens))

    all_labels = [*prefill_labels, str(decode_step["reliability"])]
    extrap = prefill_extrap or bool(decode_step["extrapolated"])
    all_warnings = [*prefill_warnings, *decode_step["warnings"]]
    if speculative_latency is not None:
        if speculative_latency.get("reliability"):
            all_labels.append(str(speculative_latency["reliability"]))
        all_warnings.extend(speculative_latency.get("warnings") or ())

    reliability = _merge_reliability(all_labels, extrapolated=extrap)
    warnings = list(dict.fromkeys(all_warnings))

    return {
        "schema_version": SCHEMA_VERSION,
        "profile_id": engine.profile_id,
        "dtype": engine.dtype,
        "fusion_mode": engine.fusion_mode,
        "cudagraph_decode": engine.cudagraph,
        "reliability": reliability,
        "extrapolated": extrap,
        "ttft_ms": round(ttft_ms, 6),
        "ttft_interval_ms": _time_interval_ms(ttft_ms, reliability),
        "tpot_ms": round(effective_tpot_ms, 6),
        "tpot_interval_ms": _time_interval_ms(effective_tpot_ms, reliability),
        "itl_ms": round(itl_ms, 6),
        "e2e_latency_ms": round(e2e_ms, 6),
        "prefill": {
            "uncached_prompt_tokens": uncached_prompt,
            "chunk_tokens": chunk,
            "num_chunks": num_chunks,
            "total_time_us": round(prefill_total_us, 4),
            "total_time_ms": round(ttft_ms, 6),
            "breakdown_us": {
                k: round(v, 4) for k, v in prefill_breakdown_us.items()
            },
            "bottleneck": (
                last_prefill_step["bottleneck"]
                if last_prefill_step is not None
                else "balanced"
            ),
        },
        "decode": {
            "active_sequences": active_sequences,
            "midpoint_kv_length": mid_kv_len,
            "total_time_us": decode_step["total_time_us"],
            "total_time_ms": decode_step["total_time_ms"],
            "breakdown_us": decode_step["breakdown_us"],
            "bottleneck": decode_step["bottleneck"],
        },
        "throughput": {
            "dp_replicas": dp,
            "output_tokens_per_second": round(output_tps, 4),
            "tokens_per_second": round(total_tps, 4),
            "requests_per_second": round(rps, 6),
        },
        "speculative_decoding": speculative_latency,
        "warnings": warnings,
    }


__all__ = [
    "SCHEMA_VERSION",
    "ServingLatencyEngine",
    "estimate_decode_step_latency",
    "estimate_prefill_step_latency",
    "estimate_serving_latency",
    "estimate_speculative_speedup",
    "expected_speculative_accepted_tokens",
]
