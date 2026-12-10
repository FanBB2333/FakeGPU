"""Allocator-aware reserved memory replay using the modeled CUDACachingAllocator.

Static estimators sum logical tensor bytes and therefore miss segment rounding,
pool splitting, and dynamic reallocation fragmentation (for example, growing
dynamic KV caches during long-context decode).  This module defines a standard
lifecycle event IR (:class:`MemoryEvent`), builders that emit ordered lifecycle
events from estimator reports, and :func:`replay_allocator_events`, which
replays those events through an isolated :class:`_DeviceMemoryTracker`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._allocator import _DeviceMemoryTracker, _OutOfMemory


SCHEMA_VERSION = "fakegpu.allocator_replay.v1"
RELIABILITY_LABEL = "Modeled (allocator_replay)"
SUPPORTED_OPS = frozenset(
    {"alloc", "free", "empty_cache", "record_stream", "enter_pool", "exit_pool"}
)

_GIB = 1024**3
_DEFAULT_SYNTHETIC_MIN_CAPACITY = 64 * _GIB
_MAX_REPLAY_DECODE_STEPS = 48
_MAX_REPLAY_DIFFUSION_STEPS = 4


@dataclass(frozen=True, slots=True)
class MemoryEvent:
    """One allocator lifecycle event emitted by a static estimator."""

    seq: int
    phase: str
    op: str
    size_bytes: int
    tag: str
    stream_id: int = 0
    lifetime_id: str | None = None


def resolve_replay_capacity_bytes(
    peak_bytes: int,
    *,
    explicit_capacity_bytes: int | None = None,
    target_profile: str | None = None,
) -> tuple[int, str]:
    """Choose the device memory ceiling for allocator replay.

    When an explicit capacity or target GPU profile is available, replay uses
    that exact device memory so allocator-induced OOM is detected faithfully.
    Otherwise replay uses an ample synthetic ceiling so fragmentation metrics
    are measured without spurious OOM.
    """

    if explicit_capacity_bytes is not None and int(explicit_capacity_bytes) > 0:
        return int(explicit_capacity_bytes), "explicit_device_capacity"
    if target_profile:
        from .profile_catalog import get_profile

        profile = get_profile(target_profile)
        return int(profile.memory_bytes), "target_profile"
    synthetic = max(int(peak_bytes) * 8, _DEFAULT_SYNTHETIC_MIN_CAPACITY)
    return synthetic, "unbounded_synthetic"


def replay_allocator_events(
    events: Sequence[MemoryEvent],
    *,
    device_memory_bytes: int,
    alloc_conf: str | None = None,
    context_bytes: int = 0,
    torch_version: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Replay lifecycle events through an isolated CUDACachingAllocator model.

    OOM during replay is captured cleanly in the returned dictionary instead of
    crashing.  Malformed ``alloc_conf`` settings still raise immediately, as
    PyTorch does at CUDA initialization.
    """

    if (
        not isinstance(device_memory_bytes, int)
        or isinstance(device_memory_bytes, bool)
        or device_memory_bytes <= 0
    ):
        raise ValueError("device_memory_bytes must be a positive integer")
    if (
        not isinstance(context_bytes, int)
        or isinstance(context_bytes, bool)
        or context_bytes < 0
    ):
        raise ValueError("context_bytes must be a non-negative integer")

    # Pass an empty environ so host PYTORCH_CUDA_ALLOC_CONF never leaks into
    # deterministic replay unless explicitly supplied via alloc_conf.
    tracker = _DeviceMemoryTracker(
        [device_memory_bytes],
        caching_allocator=True,
        torch_version=torch_version,
        alloc_conf=alloc_conf,
        context_bytes=context_bytes,
        environ={},
    )
    tracker.check_initialized()

    next_ptr = 1
    live_by_lifetime: dict[str, list[int]] = {}
    live_by_tag: dict[str, list[int]] = {}
    pools_by_key: dict[str, int] = {}
    phase_order: list[str] = []
    phase_peaks: dict[str, dict[str, int]] = {}

    oom_triggered = False
    oom_phase: str | None = None
    oom_tag: str | None = None
    oom_requested_bytes: int | None = None
    oom_message: str | None = None
    events_replayed = 0

    def ensure_phase(name: str) -> dict[str, int]:
        if name not in phase_peaks:
            phase_order.append(name)
            phase_peaks[name] = {
                "allocated_peak_bytes": 0,
                "simulated_reserved_peak_bytes": 0,
                "requested_peak_bytes": 0,
                "event_count": 0,
            }
        return phase_peaks[name]

    def update_phase(name: str) -> None:
        entry = ensure_phase(name)
        allocated = tracker.memory_allocated(0)
        reserved = tracker.memory_reserved(0)
        requested = tracker._used[0]
        if allocated > entry["allocated_peak_bytes"]:
            entry["allocated_peak_bytes"] = allocated
        if reserved > entry["simulated_reserved_peak_bytes"]:
            entry["simulated_reserved_peak_bytes"] = reserved
        if requested > entry["requested_peak_bytes"]:
            entry["requested_peak_bytes"] = requested

    for event in events:
        op = str(event.op)
        if op not in SUPPORTED_OPS:
            raise ValueError(f"unsupported allocator replay op {op!r}")
        entry = ensure_phase(event.phase)
        entry["event_count"] += 1

        if op == "alloc":
            size = int(event.size_bytes)
            if size < 0:
                raise ValueError("alloc event size_bytes must be non-negative")
            if size == 0:
                events_replayed += 1
                update_phase(event.phase)
                continue
            ptr = next_ptr
            next_ptr += 1
            prev_oom_count = tracker._oom_events[0]
            try:
                tracker.allocate(
                    ptr,
                    size,
                    0,
                    metadata={"stage": event.phase, "category": event.tag},
                    stream=int(event.stream_id),
                )
            except Exception as exc:
                is_oom = (
                    isinstance(exc, _OutOfMemory)
                    or tracker._oom_events[0] > prev_oom_count
                    or "OutOfMemoryError" in type(exc).__name__
                )
                if not is_oom:
                    raise
                oom_triggered = True
                oom_phase = event.phase
                oom_tag = event.tag
                oom_requested_bytes = size
                oom_message = str(exc)
                update_phase(event.phase)
                break
            if event.lifetime_id is not None:
                live_by_lifetime.setdefault(event.lifetime_id, []).append(ptr)
            else:
                live_by_tag.setdefault(event.tag, []).append(ptr)
            events_replayed += 1
            update_phase(event.phase)

        elif op == "free":
            ptrs: list[int] = []
            if event.lifetime_id is not None:
                ptrs = live_by_lifetime.pop(event.lifetime_id, [])
            else:
                stack = live_by_tag.get(event.tag)
                if stack:
                    ptrs = [stack.pop()]
                    if not stack:
                        live_by_tag.pop(event.tag, None)
            for ptr in ptrs:
                tracker.release(ptr)
            events_replayed += 1
            update_phase(event.phase)

        elif op == "empty_cache":
            tracker.empty_cache(0)
            events_replayed += 1
            update_phase(event.phase)

        elif op == "record_stream":
            ptrs = (
                live_by_lifetime.get(event.lifetime_id, [])
                if event.lifetime_id is not None
                else live_by_tag.get(event.tag, [])[-1:]
            )
            for ptr in ptrs:
                tracker.record_stream(ptr, int(event.stream_id))
            events_replayed += 1
            update_phase(event.phase)

        elif op == "enter_pool":
            pool_key = event.lifetime_id or event.tag or "default_pool"
            pool_id = pools_by_key.get(pool_key)
            if pool_id is None:
                pool_id = tracker.create_pool(pin_allocations=True)
                pools_by_key[pool_key] = pool_id
            tracker.enter_pool(0, pool_id, pin_allocations=True)
            events_replayed += 1
            update_phase(event.phase)

        elif op == "exit_pool":
            pool_key = event.lifetime_id or event.tag or "default_pool"
            pool_id = pools_by_key.get(pool_key)
            tracker.exit_pool(0, pool_id)
            events_replayed += 1
            update_phase(event.phase)

    allocated_peak = int(tracker.max_memory_allocated(0))
    reserved_peak = int(tracker.max_memory_reserved(0))
    requested_peak = int(tracker._peak[0])
    fragmentation_overhead = max(0, reserved_peak - allocated_peak)
    fragmentation_ratio = (
        fragmentation_overhead / allocated_peak if allocated_peak > 0 else 0.0
    )

    nested_stats = tracker.memory_stats_as_nested_dict(0)
    snapshot = tracker.snapshot_dict()
    active_segment_count = len(snapshot.get("segments", []))
    peak_segment_count = int(
        nested_stats.get("segment", {}).get("all", {}).get("peak", 0)
    )
    segment_count = max(peak_segment_count, active_segment_count)

    phases_output: list[dict[str, Any]] = []
    for phase_name in phase_order:
        p = phase_peaks[phase_name]
        p_alloc = int(p["allocated_peak_bytes"])
        p_res = int(p["simulated_reserved_peak_bytes"])
        p_frag = max(0, p_res - p_alloc)
        phases_output.append(
            {
                "phase": phase_name,
                "allocated_peak_bytes": p_alloc,
                "simulated_reserved_peak_bytes": p_res,
                "requested_peak_bytes": int(p["requested_peak_bytes"]),
                "fragmentation_overhead_bytes": p_frag,
                "fragmentation_ratio": (
                    p_frag / p_alloc if p_alloc > 0 else 0.0
                ),
                "event_count": int(p["event_count"]),
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "reliability": RELIABILITY_LABEL,
        "device_memory_bytes": int(device_memory_bytes),
        "context_bytes": int(context_bytes),
        "alloc_conf": "" if alloc_conf is None else str(alloc_conf),
        "expandable_segments": bool(tracker.config.expandable_segments),
        "allocated_peak_bytes": allocated_peak,
        "simulated_reserved_peak_bytes": reserved_peak,
        "requested_peak_bytes": requested_peak,
        "fragmentation_overhead_bytes": fragmentation_overhead,
        "fragmentation_ratio": fragmentation_ratio,
        "segment_count": segment_count,
        "active_segment_count": active_segment_count,
        "oom_triggered": oom_triggered,
        "oom_phase": oom_phase,
        "oom_tag": oom_tag,
        "oom_requested_bytes": oom_requested_bytes,
        "oom_message": oom_message,
        "events_total": len(events),
        "events_replayed": events_replayed,
        "phases": phases_output,
    }


# ---------------------------------------------------------------------------
# Internal helpers for emitting events
# ---------------------------------------------------------------------------


class _EventEmitter:
    """Sequential MemoryEvent builder with automatic sequence numbering."""

    def __init__(self) -> None:
        self._seq = 0
        self.events: list[MemoryEvent] = []

    def alloc(
        self,
        phase: str,
        size_bytes: int,
        tag: str,
        *,
        lifetime_id: str | None = None,
        stream_id: int = 0,
    ) -> None:
        size = int(size_bytes)
        if size <= 0:
            return
        self._seq += 1
        self.events.append(
            MemoryEvent(
                seq=self._seq,
                phase=phase,
                op="alloc",
                size_bytes=size,
                tag=tag,
                stream_id=stream_id,
                lifetime_id=lifetime_id,
            )
        )

    def free(
        self,
        phase: str,
        tag: str,
        *,
        lifetime_id: str | None = None,
        stream_id: int = 0,
    ) -> None:
        self._seq += 1
        self.events.append(
            MemoryEvent(
                seq=self._seq,
                phase=phase,
                op="free",
                size_bytes=0,
                tag=tag,
                stream_id=stream_id,
                lifetime_id=lifetime_id,
            )
        )

    def empty_cache(self, phase: str, tag: str = "empty_cache") -> None:
        self._seq += 1
        self.events.append(
            MemoryEvent(
                seq=self._seq,
                phase=phase,
                op="empty_cache",
                size_bytes=0,
                tag=tag,
            )
        )

    def alloc_chunked(
        self,
        phase: str,
        total_bytes: int,
        chunks: int,
        tag: str,
        *,
        lifetime_prefix: str,
    ) -> list[str]:
        total = int(total_bytes)
        if total <= 0:
            return []
        count = max(1, int(chunks))
        base = total // count
        remainder = total % count
        lifetimes: list[str] = []
        for idx in range(count):
            chunk_size = base + (1 if idx < remainder else 0)
            if chunk_size <= 0:
                continue
            lid = f"{lifetime_prefix}_{idx}"
            self.alloc(phase, chunk_size, tag, lifetime_id=lid)
            lifetimes.append(lid)
        return lifetimes


def _sampled_steps(total_steps: int, max_steps: int) -> list[int]:
    """Return 1-based step indices covering 1..total_steps with bounded count."""
    if total_steps <= 0:
        return []
    if total_steps <= max_steps:
        return list(range(1, total_steps + 1))
    # Always include step 1 (captures the first boundary crossing immediately
    # after prefill) and the final step, spacing the rest evenly.
    steps = [1]
    for i in range(1, max_steps - 1):
        val = 1 + (i * (total_steps - 1)) // (max_steps - 1)
        if val > steps[-1]:
            steps.append(val)
    if steps[-1] != total_steps:
        steps.append(total_steps)
    return steps


def _split_kv_bytes(total_layer_kv_bytes: int, separate_kv: bool) -> tuple[int, int]:
    if not separate_kv:
        return total_layer_kv_bytes, 0
    k_bytes = total_layer_kv_bytes // 2
    v_bytes = total_layer_kv_bytes - k_bytes
    return k_bytes, v_bytes


# ---------------------------------------------------------------------------
# Estimator lifecycle event builders
# ---------------------------------------------------------------------------


def build_llm_lifecycle_events(report: Mapping[str, Any]) -> list[MemoryEvent]:
    """Emit allocator lifecycle events from an ``estimate_decoder_inference`` report.

    Models per-layer weight loading, optional VLM vision encoding, prefill
    attention/MLP/logits transients, and per-layer KV-cache growth across
    decode steps (including HuggingFace ``DynamicCache`` copy-on-append
    reallocations that cause caching-allocator fragmentation).
    """

    emitter = _EventEmitter()
    model = report["model"]
    inputs = report["inputs"]
    memory = report["memory"]
    kv_cache = report["kv_cache"]

    num_layers = max(1, int(model.get("num_hidden_layers", 1) or 1))
    parameter_bytes = int(memory.get("parameter_bytes", 0))
    runtime_overhead = int(memory.get("runtime_overhead_bytes", 0))
    use_cache = bool(inputs.get("use_cache", True))
    strategy = str(kv_cache.get("strategy", "dynamic"))
    separate_kv = str(kv_cache.get("cache_layout", "separate_key_value")) != "compressed_latent_and_rope"

    # 1. Model load: split weights across embedding, layers, and lm_head.
    weight_chunks = min(max(num_layers + 2, 4), 40)
    emitter.alloc_chunked(
        "model_load",
        parameter_bytes,
        weight_chunks,
        "weights",
        lifetime_prefix="model_weights",
    )
    if runtime_overhead > 0:
        emitter.alloc(
            "model_load",
            runtime_overhead,
            "runtime_overhead",
            lifetime_id="runtime_overhead",
        )

    # 2. Optional VLM vision encode phase.
    vision = report.get("vision")
    if isinstance(vision, Mapping) and vision.get("enabled"):
        v_enc_bytes = int(vision.get("encoder_peak_activation_bytes", 0))
        v_proj_bytes = int(vision.get("projector_peak_activation_bytes", 0))
        if v_enc_bytes > 0:
            v_layers = min(max(1, int(vision.get("num_hidden_layers", 1))), 12)
            for layer in range(v_layers):
                lid = f"vision_layer_{layer}"
                emitter.alloc("vision_encode", v_enc_bytes, "vision_activation", lifetime_id=lid)
                emitter.free("vision_encode", "vision_activation", lifetime_id=lid)
        if v_proj_bytes > 0:
            emitter.alloc(
                "vision_encode",
                v_proj_bytes,
                "vision_projector",
                lifetime_id="vision_projector",
            )
            emitter.free("vision_encode", "vision_projector", lifetime_id="vision_projector")

    # 3. Prefill phase.
    input_bytes = int(memory.get("input_bytes", 0))
    prefill_transient = memory.get("prefill_transient") or {}
    prefill_attn = int(prefill_transient.get("attention_bytes", 0))
    prefill_mlp = int(prefill_transient.get("mlp_bytes", 0))
    prefill_logits = int(prefill_transient.get("logits_bytes", 0))
    kv_prefill_total = int(memory.get("kv_cache_bytes_after_prefill", 0))
    kv_final_total = int(memory.get("kv_cache_bytes_after_generation", 0))

    emitter.alloc("prefill", input_bytes, "prefill_input", lifetime_id="prefill_input")

    active_kv_lifetimes: dict[tuple[int, str], str] = {}
    layer_kv_prefill = kv_prefill_total // num_layers if num_layers else 0
    layer_kv_final = kv_final_total // num_layers if num_layers else 0

    if use_cache and strategy == "static" and kv_final_total > 0:
        for layer in range(num_layers):
            k_sz, v_sz = _split_kv_bytes(layer_kv_final, separate_kv)
            if k_sz > 0:
                lid = f"kv_static_k_{layer}"
                emitter.alloc("prefill", k_sz, "kv_cache", lifetime_id=lid)
                active_kv_lifetimes[(layer, "k")] = lid
            if v_sz > 0:
                lid = f"kv_static_v_{layer}"
                emitter.alloc("prefill", v_sz, "kv_cache", lifetime_id=lid)
                active_kv_lifetimes[(layer, "v")] = lid

    for layer in range(num_layers):
        attn_lid = f"prefill_attn_{layer}"
        emitter.alloc("prefill", prefill_attn, "prefill_attention", lifetime_id=attn_lid)
        if use_cache and strategy != "static" and layer_kv_prefill > 0:
            if strategy == "paged":
                block_tokens = max(1, int(kv_cache.get("block_tokens") or 16))
                prompt_tokens = max(1, int(inputs.get("prompt_tokens", 1)))
                num_blocks = min(max(1, math.ceil(prompt_tokens / block_tokens)), 16)
                emitter.alloc_chunked(
                    "prefill",
                    layer_kv_prefill,
                    num_blocks,
                    "kv_cache_block",
                    lifetime_prefix=f"kv_paged_prefill_{layer}",
                )
            else:
                k_sz, v_sz = _split_kv_bytes(layer_kv_prefill, separate_kv)
                if k_sz > 0:
                    lid = f"kv_l{layer}_k_s0"
                    emitter.alloc("prefill", k_sz, "kv_cache", lifetime_id=lid)
                    active_kv_lifetimes[(layer, "k")] = lid
                if v_sz > 0:
                    lid = f"kv_l{layer}_v_s0"
                    emitter.alloc("prefill", v_sz, "kv_cache", lifetime_id=lid)
                    active_kv_lifetimes[(layer, "v")] = lid
        emitter.free("prefill", "prefill_attention", lifetime_id=attn_lid)

        mlp_lid = f"prefill_mlp_{layer}"
        emitter.alloc("prefill", prefill_mlp, "prefill_mlp", lifetime_id=mlp_lid)
        emitter.free("prefill", "prefill_mlp", lifetime_id=mlp_lid)

    emitter.alloc("prefill", prefill_logits, "prefill_logits", lifetime_id="prefill_logits")
    emitter.free("prefill", "prefill_logits", lifetime_id="prefill_logits")
    emitter.free("prefill", "prefill_input", lifetime_id="prefill_input")

    # 4. Decode phase.
    decode_steps_total = int(inputs.get("decode_forward_steps", 0))
    decode_input_bytes = int(memory.get("decode_input_bytes", 0))
    decode_transient = memory.get("decode_transient") or {}
    decode_attn = int(decode_transient.get("attention_bytes", 0))
    decode_mlp = int(decode_transient.get("mlp_bytes", 0))
    decode_logits = int(decode_transient.get("logits_bytes", 0))

    if decode_steps_total > 0:
        sampled = _sampled_steps(decode_steps_total, _MAX_REPLAY_DECODE_STEPS)
        kv_delta_per_layer = max(0, layer_kv_final - layer_kv_prefill)
        prev_paged_bytes = layer_kv_prefill
        for step_idx, step in enumerate(sampled, start=1):
            in_lid = f"decode_in_{step_idx}"
            emitter.alloc("decode", decode_input_bytes, "decode_input", lifetime_id=in_lid)

            target_layer_kv = (
                layer_kv_prefill
                + math.ceil(kv_delta_per_layer * step / decode_steps_total)
                if decode_steps_total > 0
                else layer_kv_final
            )
            paged_increment = max(0, target_layer_kv - prev_paged_bytes)
            prev_paged_bytes = max(prev_paged_bytes, target_layer_kv)

            for layer in range(num_layers):
                if use_cache and strategy == "dynamic" and target_layer_kv > 0:
                    # Transformers DynamicCache: allocate concatenated new K/V
                    # BEFORE freeing old K/V — this overlap + monotonic size
                    # growth is the primary driver of reserved fragmentation.
                    k_new, v_new = _split_kv_bytes(target_layer_kv, separate_kv)
                    if k_new > 0:
                        new_k = f"kv_l{layer}_k_s{step}"
                        old_k = active_kv_lifetimes.get((layer, "k"))
                        emitter.alloc("decode", k_new, "kv_cache", lifetime_id=new_k)
                        if old_k is not None:
                            emitter.free("decode", "kv_cache", lifetime_id=old_k)
                        active_kv_lifetimes[(layer, "k")] = new_k
                    if v_new > 0:
                        new_v = f"kv_l{layer}_v_s{step}"
                        old_v = active_kv_lifetimes.get((layer, "v"))
                        emitter.alloc("decode", v_new, "kv_cache", lifetime_id=new_v)
                        if old_v is not None:
                            emitter.free("decode", "kv_cache", lifetime_id=old_v)
                        active_kv_lifetimes[(layer, "v")] = new_v
                elif use_cache and strategy == "paged" and paged_increment > 0:
                    emitter.alloc(
                        "decode",
                        paged_increment,
                        "kv_cache_block",
                        lifetime_id=f"kv_paged_l{layer}_s{step}",
                    )
                elif use_cache and strategy == "quantized" and target_layer_kv > 0:
                    k_new, v_new = _split_kv_bytes(target_layer_kv, separate_kv)
                    if k_new > 0:
                        new_k = f"kv_q_l{layer}_k_s{step}"
                        old_k = active_kv_lifetimes.get((layer, "k"))
                        emitter.alloc("decode", k_new, "kv_cache_quantized", lifetime_id=new_k)
                        if old_k is not None:
                            emitter.free("decode", "kv_cache_quantized", lifetime_id=old_k)
                        active_kv_lifetimes[(layer, "k")] = new_k
                    if v_new > 0:
                        new_v = f"kv_q_l{layer}_v_s{step}"
                        old_v = active_kv_lifetimes.get((layer, "v"))
                        emitter.alloc("decode", v_new, "kv_cache_quantized", lifetime_id=new_v)
                        if old_v is not None:
                            emitter.free("decode", "kv_cache_quantized", lifetime_id=old_v)
                        active_kv_lifetimes[(layer, "v")] = new_v

                attn_lid = f"decode_attn_{step_idx}_{layer}"
                emitter.alloc("decode", decode_attn, "decode_attention", lifetime_id=attn_lid)
                emitter.free("decode", "decode_attention", lifetime_id=attn_lid)

                mlp_lid = f"decode_mlp_{step_idx}_{layer}"
                emitter.alloc("decode", decode_mlp, "decode_mlp", lifetime_id=mlp_lid)
                emitter.free("decode", "decode_mlp", lifetime_id=mlp_lid)

            logits_lid = f"decode_logits_{step_idx}"
            emitter.alloc("decode", decode_logits, "decode_logits", lifetime_id=logits_lid)
            emitter.free("decode", "decode_logits", lifetime_id=logits_lid)
            emitter.free("decode", "decode_input", lifetime_id=in_lid)

    return emitter.events


def build_serving_lifecycle_events(report: Mapping[str, Any]) -> list[MemoryEvent]:
    """Emit allocator lifecycle events from a ``plan-serving`` report.

    Models model weights, vLLM preallocated KV pools or dynamic/paged KV growth,
    chunked prefill temporaries, and decode step temporaries.
    """

    emitter = _EventEmitter()
    model = report["model"]
    inputs = report["inputs"]
    memory = report["memory"]
    kv_cache = report["kv_cache"]
    runtime_info = report.get("runtime") or {}
    runtime_engine = str(runtime_info.get("engine", "generic"))

    num_layers = max(1, int(model.get("num_hidden_layers", 1) or 1))
    parameter_bytes = int(memory.get("parameter_bytes", 0))
    runtime_overhead = int(memory.get("runtime_overhead_bytes", 0))
    scheduler_overhead = int(memory.get("scheduler_overhead_bytes", 0))
    strategy = str(kv_cache.get("strategy", "paged"))
    separate_kv = str(kv_cache.get("cache_layout", "separate_key_value")) != "compressed_latent_and_rope"

    # Extract sequence lengths across homogeneous and heterogeneous modes.
    if "requests" in inputs and isinstance(inputs["requests"], Sequence) and inputs["requests"]:
        prompt_tokens = max(int(r.get("prompt_tokens", 1)) for r in inputs["requests"])
        generated_tokens = max(int(r.get("generated_tokens", 1)) for r in inputs["requests"])
    else:
        prompt_tokens = int(inputs.get("prompt_tokens", 1) or 1)
        generated_tokens = int(inputs.get("generated_tokens", 1) or 1)

    prefill_chunk_tokens = inputs.get("prefill_chunk_tokens")
    num_chunks = (
        max(1, min(8, math.ceil(prompt_tokens / int(prefill_chunk_tokens))))
        if prefill_chunk_tokens and int(prefill_chunk_tokens) > 0
        else 1
    )

    # 1. Model load.
    weight_chunks = min(max(num_layers + 2, 4), 40)
    emitter.alloc_chunked(
        "model_load",
        parameter_bytes,
        weight_chunks,
        "weights",
        lifetime_prefix="serving_weights",
    )
    if runtime_overhead > 0:
        emitter.alloc(
            "model_load",
            runtime_overhead,
            "runtime_overhead",
            lifetime_id="serving_runtime_overhead",
        )
    if scheduler_overhead > 0:
        emitter.alloc(
            "model_load",
            scheduler_overhead,
            "scheduler_overhead",
            lifetime_id="serving_scheduler_overhead",
        )

    kv_prefill_total = int(kv_cache.get("prefill", {}).get("allocated_bytes", 0))
    kv_decode_total = int(kv_cache.get("decode", {}).get("allocated_bytes", 0))
    layer_kv_prefill = kv_prefill_total // num_layers if num_layers else 0
    layer_kv_decode = kv_decode_total // num_layers if num_layers else 0

    vllm_preallocated = False
    if runtime_engine == "vllm":
        rt_kv = kv_cache.get("runtime_reservation") or runtime_info.get("kv_cache") or {}
        allocatable = rt_kv.get("allocatable_bytes")
        if isinstance(allocatable, int) and allocatable > 0:
            vllm_preallocated = True
            per_layer_pool = allocatable // num_layers
            for layer in range(num_layers):
                emitter.alloc(
                    "kv_pool_init",
                    per_layer_pool,
                    "vllm_kv_pool",
                    lifetime_id=f"vllm_kv_pool_{layer}",
                )

    # 2. Prefill phase (chunked if configured).
    prefill_transient = memory.get("prefill_transient") or {}
    prefill_attn = int(prefill_transient.get("attention_bytes", 0))
    prefill_mlp = int(prefill_transient.get("mlp_bytes", 0))
    prefill_logits = int(prefill_transient.get("logits_bytes", 0))

    active_kv_lifetimes: dict[tuple[int, str], str] = {}
    if not vllm_preallocated and strategy == "static" and layer_kv_decode > 0:
        for layer in range(num_layers):
            k_sz, v_sz = _split_kv_bytes(layer_kv_decode, separate_kv)
            if k_sz > 0:
                lid = f"serving_kv_static_k_{layer}"
                emitter.alloc("prefill", k_sz, "kv_cache", lifetime_id=lid)
                active_kv_lifetimes[(layer, "k")] = lid
            if v_sz > 0:
                lid = f"serving_kv_static_v_{layer}"
                emitter.alloc("prefill", v_sz, "kv_cache", lifetime_id=lid)
                active_kv_lifetimes[(layer, "v")] = lid

    for chunk in range(1, num_chunks + 1):
        chunk_kv = (
            math.ceil(layer_kv_prefill * chunk / num_chunks)
            if num_chunks > 1
            else layer_kv_prefill
        )
        chunk_delta = (
            layer_kv_prefill // num_chunks if num_chunks > 1 else layer_kv_prefill
        )
        for layer in range(num_layers):
            attn_lid = f"srv_pf_attn_c{chunk}_l{layer}"
            emitter.alloc("prefill", prefill_attn, "prefill_attention", lifetime_id=attn_lid)
            if not vllm_preallocated and strategy != "static" and chunk_kv > 0:
                if strategy == "paged":
                    emitter.alloc(
                        "prefill",
                        chunk_delta,
                        "kv_cache_block",
                        lifetime_id=f"srv_kv_paged_c{chunk}_l{layer}",
                    )
                else:
                    k_sz, v_sz = _split_kv_bytes(chunk_kv, separate_kv)
                    if k_sz > 0:
                        new_k = f"srv_kv_l{layer}_k_c{chunk}"
                        old_k = active_kv_lifetimes.get((layer, "k"))
                        emitter.alloc("prefill", k_sz, "kv_cache", lifetime_id=new_k)
                        if old_k is not None:
                            emitter.free("prefill", "kv_cache", lifetime_id=old_k)
                        active_kv_lifetimes[(layer, "k")] = new_k
                    if v_sz > 0:
                        new_v = f"srv_kv_l{layer}_v_c{chunk}"
                        old_v = active_kv_lifetimes.get((layer, "v"))
                        emitter.alloc("prefill", v_sz, "kv_cache", lifetime_id=new_v)
                        if old_v is not None:
                            emitter.free("prefill", "kv_cache", lifetime_id=old_v)
                        active_kv_lifetimes[(layer, "v")] = new_v
            emitter.free("prefill", "prefill_attention", lifetime_id=attn_lid)

            mlp_lid = f"srv_pf_mlp_c{chunk}_l{layer}"
            emitter.alloc("prefill", prefill_mlp, "prefill_mlp", lifetime_id=mlp_lid)
            emitter.free("prefill", "prefill_mlp", lifetime_id=mlp_lid)

        logits_lid = f"srv_pf_logits_c{chunk}"
        emitter.alloc("prefill", prefill_logits, "prefill_logits", lifetime_id=logits_lid)
        emitter.free("prefill", "prefill_logits", lifetime_id=logits_lid)

    # 3. Decode phase.
    decode_transient = memory.get("decode_transient") or {}
    decode_attn = int(decode_transient.get("attention_bytes", 0))
    decode_mlp = int(decode_transient.get("mlp_bytes", 0))
    decode_logits = int(decode_transient.get("logits_bytes", 0))
    decode_steps_total = max(1, generated_tokens - 1) if generated_tokens > 1 else 1
    sampled = _sampled_steps(decode_steps_total, _MAX_REPLAY_DECODE_STEPS)
    kv_delta_per_layer = max(0, layer_kv_decode - layer_kv_prefill)
    prev_paged = layer_kv_prefill

    for step_idx, step in enumerate(sampled, start=1):
        target_layer_kv = (
            layer_kv_prefill
            + math.ceil(kv_delta_per_layer * step / decode_steps_total)
            if generated_tokens > 1
            else layer_kv_decode
        )
        paged_inc = max(0, target_layer_kv - prev_paged)
        prev_paged = max(prev_paged, target_layer_kv)

        for layer in range(num_layers):
            if not vllm_preallocated and strategy == "dynamic" and target_layer_kv > 0:
                k_new, v_new = _split_kv_bytes(target_layer_kv, separate_kv)
                if k_new > 0:
                    new_k = f"srv_kv_l{layer}_k_s{step}"
                    old_k = active_kv_lifetimes.get((layer, "k"))
                    emitter.alloc("decode", k_new, "kv_cache", lifetime_id=new_k)
                    if old_k is not None:
                        emitter.free("decode", "kv_cache", lifetime_id=old_k)
                    active_kv_lifetimes[(layer, "k")] = new_k
                if v_new > 0:
                    new_v = f"srv_kv_l{layer}_v_s{step}"
                    old_v = active_kv_lifetimes.get((layer, "v"))
                    emitter.alloc("decode", v_new, "kv_cache", lifetime_id=new_v)
                    if old_v is not None:
                        emitter.free("decode", "kv_cache", lifetime_id=old_v)
                    active_kv_lifetimes[(layer, "v")] = new_v
            elif not vllm_preallocated and strategy == "paged" and paged_inc > 0:
                emitter.alloc(
                    "decode",
                    paged_inc,
                    "kv_cache_block",
                    lifetime_id=f"srv_kv_paged_l{layer}_s{step}",
                )
            elif not vllm_preallocated and strategy == "quantized" and target_layer_kv > 0:
                k_new, v_new = _split_kv_bytes(target_layer_kv, separate_kv)
                if k_new > 0:
                    new_k = f"srv_kv_q_l{layer}_k_s{step}"
                    old_k = active_kv_lifetimes.get((layer, "k"))
                    emitter.alloc("decode", k_new, "kv_cache_quantized", lifetime_id=new_k)
                    if old_k is not None:
                        emitter.free("decode", "kv_cache_quantized", lifetime_id=old_k)
                    active_kv_lifetimes[(layer, "k")] = new_k
                if v_new > 0:
                    new_v = f"srv_kv_q_l{layer}_v_s{step}"
                    old_v = active_kv_lifetimes.get((layer, "v"))
                    emitter.alloc("decode", v_new, "kv_cache_quantized", lifetime_id=new_v)
                    if old_v is not None:
                        emitter.free("decode", "kv_cache_quantized", lifetime_id=old_v)
                    active_kv_lifetimes[(layer, "v")] = new_v

            attn_lid = f"srv_dec_attn_{step_idx}_{layer}"
            emitter.alloc("decode", decode_attn, "decode_attention", lifetime_id=attn_lid)
            emitter.free("decode", "decode_attention", lifetime_id=attn_lid)

            mlp_lid = f"srv_dec_mlp_{step_idx}_{layer}"
            emitter.alloc("decode", decode_mlp, "decode_mlp", lifetime_id=mlp_lid)
            emitter.free("decode", "decode_mlp", lifetime_id=mlp_lid)

        logits_lid = f"srv_dec_logits_{step_idx}"
        emitter.alloc("decode", decode_logits, "decode_logits", lifetime_id=logits_lid)
        emitter.free("decode", "decode_logits", lifetime_id=logits_lid)

    return emitter.events


def build_diffusion_lifecycle_events(report: Mapping[str, Any]) -> list[MemoryEvent]:
    """Emit allocator lifecycle events from an ``estimate_diffusion_generation`` report.

    Models text-encoder -> denoiser (CFG / residuals / attention / optional
    LoRA & ControlNet) -> VAE decode (including slicing/tiling and SDXL FP16
    upcast), respecting ``offload="model"`` vs ``offload="none"``.
    """

    emitter = _EventEmitter()
    inputs = report["inputs"]
    weights_section = report["weights"]
    runtime_weights = weights_section["runtime_bytes"]
    offload = str(inputs.get("offload", "none"))
    overhead = int(inputs.get("runtime_overhead_bytes", 0))
    steps = max(1, int(inputs.get("steps", 1)))
    phases_by_name = {
        p["phase"]: dict(p["components"])
        for p in report["memory_timeline"]["phases"]
    }

    cond_weights = int(runtime_weights.get("conditioning", 0))
    denoiser_weights = int(runtime_weights.get("denoiser", 0))
    lora_weights = int(runtime_weights.get("lora", 0))
    controlnet_weights = int(runtime_weights.get("controlnet", 0))
    vae_weights = int(runtime_weights.get("vae", 0))
    vae_decode_weights = int(
        weights_section.get("vae_decode_runtime_bytes", vae_weights)
    )

    if overhead > 0:
        emitter.alloc("model_load", overhead, "runtime_overhead", lifetime_id="diff_overhead")

    cond_lids: list[str] = []
    den_lids: list[str] = []
    vae_lids: list[str] = []
    if offload == "none":
        cond_lids = emitter.alloc_chunked(
            "model_load", cond_weights, 6, "text_encoder_weights", lifetime_prefix="w_cond"
        )
        den_lids = emitter.alloc_chunked(
            "model_load",
            denoiser_weights + lora_weights + controlnet_weights,
            12,
            "denoiser_weights",
            lifetime_prefix="w_den",
        )
        vae_lids = emitter.alloc_chunked(
            "model_load", vae_weights, 6, "vae_weights", lifetime_prefix="w_vae"
        )

    # 1. Text encode phase.
    te_comp = phases_by_name.get("text_encode", {})
    if offload == "model":
        cond_lids = emitter.alloc_chunked(
            "text_encode", cond_weights, 6, "text_encoder_weights", lifetime_prefix="w_cond"
        )
    te_act = int(te_comp.get("text_encoder_activations", 0))
    cond_out = int(te_comp.get("conditioning_output", 0))
    emitter.alloc("text_encode", te_act, "text_encoder_activations", lifetime_id="te_act")
    emitter.alloc("text_encode", cond_out, "conditioning_output", lifetime_id="cond_out")
    emitter.free("text_encode", "text_encoder_activations", lifetime_id="te_act")
    if offload == "model":
        for lid in cond_lids:
            emitter.free("text_encode", "text_encoder_weights", lifetime_id=lid)
        emitter.empty_cache("text_encode", "offload_text_encoder")

    # 2. Denoise phase.
    den_comp = phases_by_name.get("denoise", {})
    if offload == "model":
        den_lids = emitter.alloc_chunked(
            "denoise",
            denoiser_weights + lora_weights + controlnet_weights,
            12,
            "denoiser_weights",
            lifetime_prefix="w_den",
        )
    latents = int(den_comp.get("latents", 0))
    scheduler_buf = int(den_comp.get("scheduler_buffers", 0))
    retained_res = int(den_comp.get("retained_residuals", 0))
    working = int(den_comp.get("working_tensors", 0))
    attn_ws = int(den_comp.get("attention_workspace", 0))
    lora_act = int(den_comp.get("lora_activations", 0))
    cn_act = int(den_comp.get("controlnet_activations", 0))

    emitter.alloc("denoise", latents, "latents", lifetime_id="den_latents")
    emitter.alloc("denoise", scheduler_buf, "scheduler_buffers", lifetime_id="den_sched")

    replay_steps = min(steps, _MAX_REPLAY_DIFFUSION_STEPS)
    for step in range(replay_steps):
        res_lids = emitter.alloc_chunked(
            "denoise", retained_res, 4, "retained_residuals", lifetime_prefix=f"den_res_{step}"
        )
        cn_lid = f"den_cn_{step}"
        lora_lid = f"den_lora_{step}"
        work_lid = f"den_work_{step}"
        attn_lid = f"den_attn_{step}"
        emitter.alloc("denoise", cn_act, "controlnet_activations", lifetime_id=cn_lid)
        emitter.alloc("denoise", lora_act, "lora_activations", lifetime_id=lora_lid)
        emitter.alloc("denoise", working, "working_tensors", lifetime_id=work_lid)
        emitter.alloc("denoise", attn_ws, "attention_workspace", lifetime_id=attn_lid)
        emitter.free("denoise", "attention_workspace", lifetime_id=attn_lid)
        emitter.free("denoise", "working_tensors", lifetime_id=work_lid)
        emitter.free("denoise", "lora_activations", lifetime_id=lora_lid)
        emitter.free("denoise", "controlnet_activations", lifetime_id=cn_lid)
        for lid in reversed(res_lids):
            emitter.free("denoise", "retained_residuals", lifetime_id=lid)

    emitter.free("denoise", "scheduler_buffers", lifetime_id="den_sched")
    emitter.free("denoise", "conditioning_output", lifetime_id="cond_out")
    emitter.free("denoise", "latents", lifetime_id="den_latents")
    if offload == "model":
        for lid in den_lids:
            emitter.free("denoise", "denoiser_weights", lifetime_id=lid)
        emitter.empty_cache("denoise", "offload_denoiser")

    # 3. VAE decode phase.
    vae_comp = phases_by_name.get("vae_decode", {})
    upcast_lids: list[str] = []
    if offload == "model":
        vae_lids = emitter.alloc_chunked(
            "vae_decode", vae_decode_weights, 6, "vae_weights", lifetime_prefix="w_vae"
        )
    elif vae_decode_weights > vae_weights:
        upcast_lids = emitter.alloc_chunked(
            "vae_decode",
            vae_decode_weights - vae_weights,
            4,
            "vae_upcast_weights",
            lifetime_prefix="w_vae_upcast",
        )
    vae_latents = int(vae_comp.get("latents", 0))
    vae_ret_feat = int(vae_comp.get("retained_features", 0))
    vae_work = int(vae_comp.get("working_tensors", 0))
    vae_decoded = int(vae_comp.get("decoded_image", 0))
    vae_ret_out = int(vae_comp.get("retained_decoded_outputs", 0))
    vae_concat = int(vae_comp.get("concat_buffers", 0))

    emitter.alloc("vae_decode", vae_latents, "vae_latents", lifetime_id="vae_latents")
    emitter.alloc("vae_decode", vae_ret_out, "retained_decoded_outputs", lifetime_id="vae_ret_out")
    emitter.alloc("vae_decode", vae_ret_feat, "retained_features", lifetime_id="vae_ret_feat")
    emitter.alloc("vae_decode", vae_work, "working_tensors", lifetime_id="vae_work")
    emitter.alloc("vae_decode", vae_decoded, "decoded_image", lifetime_id="vae_decoded")
    emitter.alloc("vae_decode", vae_concat, "concat_buffers", lifetime_id="vae_concat")
    emitter.free("vae_decode", "concat_buffers", lifetime_id="vae_concat")
    emitter.free("vae_decode", "working_tensors", lifetime_id="vae_work")
    emitter.free("vae_decode", "retained_features", lifetime_id="vae_ret_feat")
    emitter.free("vae_decode", "retained_decoded_outputs", lifetime_id="vae_ret_out")
    emitter.free("vae_decode", "decoded_image", lifetime_id="vae_decoded")
    emitter.free("vae_decode", "vae_latents", lifetime_id="vae_latents")
    for lid in upcast_lids:
        emitter.free("vae_decode", "vae_upcast_weights", lifetime_id=lid)
    if offload == "model":
        for lid in vae_lids:
            emitter.free("vae_decode", "vae_weights", lifetime_id=lid)
        emitter.empty_cache("vae_decode", "offload_vae")

    return emitter.events


def build_training_lifecycle_events(report: Mapping[str, Any]) -> list[MemoryEvent]:
    """Emit allocator lifecycle events from an ``estimate_training_plan`` report.

    Models parameter shards, persistent optimizer state & master weights,
    forward activation retention and allgather windows, backward gradient
    allocation interleaved with activation release, and foreach optimizer step
    temporaries.
    """

    emitter = _EventEmitter()
    phases_by_name = {
        p["phase"]: dict(p["components"])
        for p in report["memory_timeline"]["phases"]
    }
    sharding = report["sharding"]
    reshard_after_fwd = bool(sharding.get("parameters_resharded_after_forward", False))
    num_chunks = 8

    # 1. model_load
    ml = phases_by_name.get("model_load", {})
    param_bytes = int(ml.get("parameters", 0))
    staging_bytes = int(ml.get("parameter_staging", 0))
    emitter.alloc_chunked(
        "model_load", param_bytes, num_chunks, "parameters", lifetime_prefix="trn_param"
    )
    if staging_bytes > 0:
        emitter.alloc("model_load", staging_bytes, "parameter_staging", lifetime_id="trn_staging")
        emitter.free("model_load", "parameter_staging", lifetime_id="trn_staging")

    # 2. forward
    fwd = phases_by_name.get("forward", {})
    opt_state = int(fwd.get("optimizer_state", 0))
    master_params = int(fwd.get("master_parameters", 0))
    fwd_grads = int(fwd.get("gradients", 0))
    fwd_acts = int(fwd.get("activations", 0))
    fwd_ag = int(fwd.get("allgathered_parameters", 0))
    fwd_comm = int(fwd.get("communication_workspace", 0))

    # Steady-state resident optimizer state and master parameters.
    emitter.alloc_chunked(
        "forward", opt_state, num_chunks * 2, "optimizer_state", lifetime_prefix="trn_opt"
    )
    emitter.alloc_chunked(
        "forward", master_params, num_chunks, "master_parameters", lifetime_prefix="trn_master"
    )
    grad_lids: list[str] = []
    if fwd_grads > 0:
        grad_lids = emitter.alloc_chunked(
            "forward", fwd_grads, num_chunks, "gradients", lifetime_prefix="trn_grad"
        )
    if fwd_comm > 0:
        emitter.alloc("forward", fwd_comm, "communication_workspace", lifetime_id="fwd_comm")
    ag_lids = emitter.alloc_chunked(
        "forward", fwd_ag, 4, "allgathered_parameters", lifetime_prefix="fwd_ag"
    )
    act_lids = emitter.alloc_chunked(
        "forward", fwd_acts, num_chunks, "activations", lifetime_prefix="trn_act"
    )
    if fwd_comm > 0:
        emitter.free("forward", "communication_workspace", lifetime_id="fwd_comm")
    if reshard_after_fwd:
        for lid in ag_lids:
            emitter.free("forward", "allgathered_parameters", lifetime_id=lid)
        ag_lids = []

    # 3. backward
    bwd = phases_by_name.get("backward", {})
    bwd_grads = int(bwd.get("gradients", 0))
    bwd_ag = int(bwd.get("allgathered_parameters", 0))
    bwd_comm = int(bwd.get("communication_workspace", 0))

    bwd_comm_lids: list[str] = []
    if bwd_comm > 0:
        bwd_comm_lids = emitter.alloc_chunked(
            "backward", bwd_comm, 2, "communication_workspace", lifetime_prefix="bwd_comm"
        )
    if not ag_lids and bwd_ag > 0:
        ag_lids = emitter.alloc_chunked(
            "backward", bwd_ag, 4, "allgathered_parameters", lifetime_prefix="bwd_ag"
        )
    if not grad_lids and bwd_grads > 0:
        # Allocate gradients while activations are still live (matching peak
        # backward concurrency), then release activations in reverse order.
        grad_lids = emitter.alloc_chunked(
            "backward", bwd_grads, num_chunks, "gradients", lifetime_prefix="trn_grad"
        )
    for lid in reversed(act_lids):
        emitter.free("backward", "activations", lifetime_id=lid)
    for lid in bwd_comm_lids:
        emitter.free("backward", "communication_workspace", lifetime_id=lid)
    for lid in ag_lids:
        emitter.free("backward", "allgathered_parameters", lifetime_id=lid)

    # 4. optimizer_step
    opt = phases_by_name.get("optimizer_step", {})
    opt_grads = int(opt.get("gradients", 0))
    fp32_grads = int(opt.get("fp32_gradients", 0))
    opt_temp = int(opt.get("optimizer_temporary", 0))
    opt_comm = int(opt.get("communication_workspace", 0))

    if opt_grads == 0 and grad_lids:
        for lid in grad_lids:
            emitter.free("optimizer_step", "gradients", lifetime_id=lid)
        grad_lids = []
    fp32_grad_lids = emitter.alloc_chunked(
        "optimizer_step", fp32_grads, num_chunks, "fp32_gradients", lifetime_prefix="opt_fp32_grad"
    )
    if opt_comm > 0:
        emitter.alloc("optimizer_step", opt_comm, "communication_workspace", lifetime_id="opt_comm")
    temp_lids = emitter.alloc_chunked(
        "optimizer_step", opt_temp, num_chunks, "optimizer_temporary", lifetime_prefix="opt_temp"
    )
    for lid in temp_lids:
        emitter.free("optimizer_step", "optimizer_temporary", lifetime_id=lid)
    for lid in fp32_grad_lids:
        emitter.free("optimizer_step", "fp32_gradients", lifetime_id=lid)
    if opt_comm > 0:
        emitter.free("optimizer_step", "communication_workspace", lifetime_id="opt_comm")
    if fwd_grads == 0 and grad_lids:
        for lid in grad_lids:
            emitter.free("optimizer_step", "gradients", lifetime_id=lid)

    return emitter.events


__all__ = [
    "RELIABILITY_LABEL",
    "SCHEMA_VERSION",
    "SUPPORTED_OPS",
    "MemoryEvent",
    "build_diffusion_lifecycle_events",
    "build_llm_lifecycle_events",
    "build_serving_lifecycle_events",
    "build_training_lifecycle_events",
    "replay_allocator_events",
    "resolve_replay_capacity_bytes",
]
