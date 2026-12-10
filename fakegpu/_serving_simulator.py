"""Discrete-event vLLM V1 continuous-batching serving simulator.

Implements ``fakegpu.serving_simulation.v1`` with:
- Poisson arrival generation (deterministic seed) or explicit request manifests
  (supporting both ``serving_requests.v1`` with optional ``arrival_time_ms``
  and ``online_serving_requests.v1``).
- vLLM V1 continuous batching loop (`waiting_queue`, `running_batch`,
  `swapped_queue`) with chunked prefill token budget (`max_num_batched_tokens`)
  and concurrency cap (`max_num_seqs`).
- Paged KV block pool with ref-counted Prefix Cache LRU hits and eviction.
- Preemption under KV pressure in both ``recompute`` and ``swap`` (PCIe
  swap-out / swap-in latency) modes.
- Per-iteration virtual clock advancement via :mod:`fakegpu._serving_latency`.
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._serving_latency import ServingLatencyEngine, _merge_reliability
from ._serving_parallel import DEFAULT_HOST_PCIE_BANDWIDTH_GBPS
from ._serving_types import (
    ServingPlanError,
    _nonnegative_integer,
    _positive_integer,
)
from .topology import Topology


SCHEMA_VERSION = "fakegpu.serving_simulation.v1"
PREEMPTION_MODES = frozenset({"recompute", "swap"})


@dataclass
class _SimRequest:
    req_id: str
    prompt_tokens: int
    generated_tokens: int
    arrival_time_ms: float
    prefix_group: str | None = None
    shared_prefix_tokens: int = 0

    # Mutable scheduling state
    effective_prompt_tokens: int = 0
    prefill_computed_tokens: int = 0
    generated_so_far: int = 0
    in_decode: bool = False
    is_recompute: bool = False

    # Allocated KV blocks
    private_blocks: list[int] = field(default_factory=list)
    prefix_keys: list[tuple[str, int]] = field(default_factory=list)
    swapped_private_block_count: int = 0
    swapped_kv_tokens: int = 0

    # Metrics
    first_scheduled_ms: float | None = None
    first_token_time_ms: float | None = None
    last_token_time_ms: float | None = None
    finish_time_ms: float | None = None
    itls_ms: list[float] = field(default_factory=list)
    prefix_hit_tokens: int = 0
    preemption_count: int = 0
    status: str = "pending"

    def __post_init__(self) -> None:
        self.effective_prompt_tokens = self.prompt_tokens

    @property
    def current_kv_tokens(self) -> int:
        if self.in_decode:
            return self.prompt_tokens + max(0, self.generated_so_far - 1)
        return self.prefill_computed_tokens

    @property
    def total_allocated_blocks(self) -> int:
        return len(self.private_blocks) + len(self.prefix_keys)


class _PagedKVBlockPool:
    """Paged KV block pool with ref-counted Prefix Cache LRU."""

    def __init__(self, num_gpu_blocks: int, block_size: int) -> None:
        self.total_blocks = max(1, int(num_gpu_blocks))
        self.block_size = max(1, int(block_size))
        self.free_blocks: list[int] = list(range(self.total_blocks))
        # Active prefix blocks currently pinned by >= 1 running request:
        # key=(prefix_group, block_idx) -> [block_id, ref_count]
        self.active_prefix: dict[tuple[str, int], list[int]] = {}
        # Inactive prefix blocks kept in LRU order (oldest first) for cache hits:
        # key=(prefix_group, block_idx) -> block_id
        self.cached_prefix_lru: OrderedDict[tuple[str, int], int] = OrderedDict()

        # Counters
        self.prefix_lookups = 0
        self.prefix_hits = 0
        self.prefix_evictions = 0

    def available_blocks(self) -> int:
        """Blocks immediately allocatable (free + evictable LRU prefix blocks)."""
        return len(self.free_blocks) + len(self.cached_prefix_lru)

    def active_used_blocks(self) -> int:
        """Blocks currently pinned by running requests (private + active prefix)."""
        return self.total_blocks - self.available_blocks()

    def utilization(self) -> float:
        return self.active_used_blocks() / self.total_blocks

    def prefix_block_keys(self, req: _SimRequest) -> list[tuple[str, int]]:
        if not req.prefix_group or req.shared_prefix_tokens <= 0:
            return []
        # Cap prefix match at prompt_tokens - 1 so final prompt token computes logits.
        capped = min(req.shared_prefix_tokens, req.effective_prompt_tokens - 1)
        full_blocks = max(0, capped // self.block_size)
        return [(req.prefix_group, idx) for idx in range(full_blocks)]

    def probe_prefix_hits(
        self, req: _SimRequest
    ) -> tuple[list[tuple[str, int]], int]:
        """Return contiguous prefix block keys that hit and how many are in LRU."""
        keys = self.prefix_block_keys(req)
        hits: list[tuple[str, int]] = []
        lru_hits = 0
        for key in keys:
            if key in self.active_prefix:
                hits.append(key)
            elif key in self.cached_prefix_lru:
                hits.append(key)
                lru_hits += 1
            else:
                # Contiguous hash-chain prefix matching stops at first miss.
                break
        return hits, lru_hits

    def claim_prefix_hits(
        self, req: _SimRequest, hit_keys: Sequence[tuple[str, int]]
    ) -> int:
        """Pin already-cached prefix blocks onto ``req`` and update hit stats."""
        all_keys = self.prefix_block_keys(req)
        self.prefix_lookups += len(all_keys)
        self.prefix_hits += len(hit_keys)
        for key in hit_keys:
            if key in self.active_prefix:
                self.active_prefix[key][1] += 1
            else:
                block_id = self.cached_prefix_lru.pop(key)
                self.active_prefix[key] = [block_id, 1]
            req.prefix_keys.append(key)
        hit_tokens = len(hit_keys) * self.block_size
        req.prefix_hit_tokens += hit_tokens
        return hit_tokens

    def _alloc_one(self) -> int | None:
        if self.free_blocks:
            return self.free_blocks.pop()
        if self.cached_prefix_lru:
            _, block_id = self.cached_prefix_lru.popitem(last=False)
            self.prefix_evictions += 1
            return block_id
        return None

    def allocate_blocks_for_tokens(
        self, req: _SimRequest, target_tokens: int
    ) -> bool:
        """Ensure ``req`` has enough blocks to hold ``target_tokens``."""
        needed_total = math.ceil(max(0, target_tokens) / self.block_size)
        missing = needed_total - req.total_allocated_blocks
        if missing <= 0:
            return True
        if self.available_blocks() < missing:
            return False

        prefix_keys = self.prefix_block_keys(req)
        for _ in range(missing):
            next_block_idx = req.total_allocated_blocks
            # If this block corresponds to a full shared prefix block, register it.
            if (
                req.prefix_group is not None
                and next_block_idx < len(prefix_keys)
            ):
                key = prefix_keys[next_block_idx]
                if key in self.active_prefix:
                    self.active_prefix[key][1] += 1
                    req.prefix_keys.append(key)
                    continue
                if key in self.cached_prefix_lru:
                    bid = self.cached_prefix_lru.pop(key)
                    self.active_prefix[key] = [bid, 1]
                    req.prefix_keys.append(key)
                    continue
                bid = self._alloc_one()
                if bid is None:
                    return False
                self.active_prefix[key] = [bid, 1]
                req.prefix_keys.append(key)
            else:
                bid = self._alloc_one()
                if bid is None:
                    return False
                req.private_blocks.append(bid)
        return True

    def allocate_private_blocks(self, req: _SimRequest, count: int) -> bool:
        if count <= 0:
            return True
        if self.available_blocks() < count:
            return False
        for _ in range(count):
            bid = self._alloc_one()
            if bid is None:
                return False
            req.private_blocks.append(bid)
        return True

    def release_request(self, req: _SimRequest) -> int:
        """Release private blocks to free list and prefix blocks to LRU cache."""
        freed_private = len(req.private_blocks)
        self.free_blocks.extend(req.private_blocks)
        req.private_blocks.clear()

        for key in req.prefix_keys:
            entry = self.active_prefix.get(key)
            if entry is None:
                continue
            entry[1] -= 1
            if entry[1] <= 0:
                bid = entry[0]
                del self.active_prefix[key]
                self.cached_prefix_lru[key] = bid
                self.cached_prefix_lru.move_to_end(key)
        req.prefix_keys.clear()
        return freed_private


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * quantile
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _metric_summary(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    mean_val = sum(ordered) / len(ordered)
    return {
        "p50": round(_percentile(ordered, 0.50), 6),
        "p90": round(_percentile(ordered, 0.90), 6),
        "p95": round(_percentile(ordered, 0.95), 6),
        "p99": round(_percentile(ordered, 0.99), 6),
        "mean": round(mean_val, 6),
        "min": round(ordered[0], 6),
        "max": round(ordered[-1], 6),
    }


def generate_poisson_requests(
    *,
    arrival_rate_rps: float,
    num_requests: int,
    prompt_tokens: int,
    generated_tokens: int,
    shared_prefix_tokens: int = 0,
    prefix_group: str | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate a deterministic synthetic Poisson arrival request stream."""

    _positive_integer(num_requests, "num_requests")
    _positive_integer(prompt_tokens, "prompt_tokens")
    _positive_integer(generated_tokens, "generated_tokens")
    _nonnegative_integer(shared_prefix_tokens, "shared_prefix_tokens")
    if shared_prefix_tokens > prompt_tokens:
        raise ServingPlanError(
            "shared_prefix_tokens must not exceed prompt_tokens"
        )
    if (
        isinstance(arrival_rate_rps, bool)
        or not isinstance(arrival_rate_rps, (int, float))
        or not math.isfinite(float(arrival_rate_rps))
        or float(arrival_rate_rps) <= 0.0
    ):
        raise ServingPlanError("arrival_rate_rps must be finite and positive")

    rng = random.Random(int(seed))
    resolved_group = (
        prefix_group
        if prefix_group is not None
        else ("shared_prefix" if shared_prefix_tokens > 0 else None)
    )
    t_ms = 0.0
    requests: list[dict[str, Any]] = []
    for idx in range(num_requests):
        if idx > 0:
            inter_arrival_ms = rng.expovariate(float(arrival_rate_rps)) * 1_000.0
            t_ms += inter_arrival_ms
        requests.append(
            {
                "id": f"req_{idx:04d}",
                "prompt_tokens": int(prompt_tokens),
                "generated_tokens": int(generated_tokens),
                "arrival_time_ms": round(t_ms, 6),
                "prefix_group": resolved_group,
                "shared_prefix_tokens": int(shared_prefix_tokens),
            }
        )
    return requests


def normalize_simulation_requests(
    requests: Sequence[Mapping[str, Any]],
    *,
    arrival_rate_rps: float | None = None,
    seed: int = 42,
) -> list[_SimRequest]:
    """Normalize ``serving_requests.v1`` or ``online_serving_requests.v1`` rows."""

    if not requests:
        raise ServingPlanError("simulation requests must be non-empty")

    rng = random.Random(int(seed))
    synth_t_ms = 0.0
    parsed: list[_SimRequest] = []
    seen_ids: set[str] = set()

    for idx, row in enumerate(requests):
        if not isinstance(row, Mapping):
            raise ServingPlanError(f"requests[{idx}] must be a mapping")
        req_id = str(row.get("id") or row.get("request_id") or f"req_{idx:04d}").strip()
        if not req_id or req_id in seen_ids:
            raise ServingPlanError(
                f"simulation request IDs must be unique non-empty strings (got {req_id!r})"
            )
        seen_ids.add(req_id)

        if "prompt_tokens" in row:
            prompt_tokens = _positive_integer(
                row["prompt_tokens"], f"requests[{idx}].prompt_tokens"
            )
        elif "prompt_token_ids" in row and isinstance(row["prompt_token_ids"], Sequence):
            prompt_tokens = _positive_integer(
                len(row["prompt_token_ids"]),
                f"requests[{idx}].prompt_token_ids",
            )
        else:
            raise ServingPlanError(
                f"requests[{idx}] requires prompt_tokens or prompt_token_ids"
            )

        if "generated_tokens" in row:
            gen_tokens = _positive_integer(
                row["generated_tokens"], f"requests[{idx}].generated_tokens"
            )
        elif "max_tokens" in row:
            gen_tokens = _positive_integer(
                row["max_tokens"], f"requests[{idx}].max_tokens"
            )
        else:
            gen_tokens = 1

        if "arrival_time_ms" in row and row["arrival_time_ms"] is not None:
            raw_arr = row["arrival_time_ms"]
            if (
                isinstance(raw_arr, bool)
                or not isinstance(raw_arr, (int, float))
                or not math.isfinite(float(raw_arr))
                or float(raw_arr) < 0.0
            ):
                raise ServingPlanError(
                    f"requests[{idx}].arrival_time_ms must be finite and non-negative"
                )
            arrival_ms = float(raw_arr)
        elif "arrival_offset_seconds" in row and row["arrival_offset_seconds"] is not None:
            raw_sec = row["arrival_offset_seconds"]
            if (
                isinstance(raw_sec, bool)
                or not isinstance(raw_sec, (int, float))
                or not math.isfinite(float(raw_sec))
                or float(raw_sec) < 0.0
            ):
                raise ServingPlanError(
                    f"requests[{idx}].arrival_offset_seconds must be finite and non-negative"
                )
            arrival_ms = float(raw_sec) * 1_000.0
        elif arrival_rate_rps is not None and arrival_rate_rps > 0:
            if idx > 0:
                synth_t_ms += rng.expovariate(float(arrival_rate_rps)) * 1_000.0
            arrival_ms = synth_t_ms
        else:
            arrival_ms = 0.0

        shared_prefix = _nonnegative_integer(
            row.get("shared_prefix_tokens", 0),
            f"requests[{idx}].shared_prefix_tokens",
        )
        if shared_prefix > prompt_tokens:
            raise ServingPlanError(
                f"requests[{idx}].shared_prefix_tokens must not exceed prompt_tokens"
            )
        raw_group = row.get("prefix_group")
        prefix_group = (
            str(raw_group).strip()
            if isinstance(raw_group, str) and raw_group.strip()
            else ("shared_prefix" if shared_prefix > 0 else None)
        )

        parsed.append(
            _SimRequest(
                req_id=req_id,
                prompt_tokens=prompt_tokens,
                generated_tokens=gen_tokens,
                arrival_time_ms=arrival_ms,
                prefix_group=prefix_group,
                shared_prefix_tokens=shared_prefix,
            )
        )

    parsed.sort(key=lambda r: (r.arrival_time_ms, r.req_id))
    return parsed


def _simulate_single_replica(
    requests: list[_SimRequest],
    *,
    engine: ServingLatencyEngine,
    num_gpu_blocks: int,
    block_size: int,
    block_bytes: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    preemption_mode: str,
    host_bandwidth_gbps: float,
) -> dict[str, Any]:
    """Run the discrete-event vLLM V1 continuous-batching loop on one replica."""

    pool = _PagedKVBlockPool(num_gpu_blocks=num_gpu_blocks, block_size=block_size)
    pending: deque[_SimRequest] = deque(requests)
    waiting: deque[_SimRequest] = deque()
    swapped: deque[_SimRequest] = deque()
    running: list[_SimRequest] = []
    completed: list[_SimRequest] = []
    rejected: list[_SimRequest] = []

    clock_ms = 0.0
    iterations = 0
    preemption_count = 0
    swap_out_count = 0
    total_swap_time_ms = 0.0
    peak_kv_util = 0.0
    kv_util_sum = 0.0
    busy_time_ms = 0.0

    labels: set[str] = set()
    warnings: list[str] = []
    extrapolated = False

    max_iterations = max(
        50_000,
        sum(r.prompt_tokens + r.generated_tokens for r in requests) * 4,
    )

    def _swap_latency_ms(num_blocks: int) -> float:
        if num_blocks <= 0:
            return 0.0
        transfer_bytes = num_blocks * block_bytes
        return (transfer_bytes / (host_bandwidth_gbps * 1e9)) * 1_000.0

    def _preempt_victim(victim: _SimRequest) -> float:
        nonlocal preemption_count, swap_out_count, total_swap_time_ms
        preemption_count += 1
        victim.preemption_count += 1

        if preemption_mode == "recompute":
            pool.release_request(victim)
            # Recompute mode re-prefills prompt + already-generated tokens on resume.
            victim.effective_prompt_tokens = (
                victim.prompt_tokens + victim.generated_so_far
            )
            victim.prefill_computed_tokens = 0
            victim.in_decode = False
            victim.is_recompute = True
            waiting.appendleft(victim)
            return 0.0

        # Swap mode: copy private KV blocks out to host memory over PCIe.
        swapped_blocks = len(victim.private_blocks)
        if swapped_blocks == 0 and victim.prefix_keys:
            swapped_blocks = len(victim.prefix_keys)
        victim.swapped_private_block_count = len(victim.private_blocks)
        victim.swapped_kv_tokens = victim.current_kv_tokens
        pool.release_request(victim)
        swap_ms = _swap_latency_ms(swapped_blocks)
        swap_out_count += 1
        total_swap_time_ms += swap_ms
        swapped.append(victim)
        return swap_ms

    while pending or waiting or swapped or running:
        if iterations >= max_iterations:
            warnings.append(
                f"Simulation reached safety cap of {max_iterations} iterations; "
                "remaining requests left incomplete."
            )
            break

        # Fast-forward clock to next arrival when engine is idle.
        if not running and not waiting and not swapped and pending:
            if pending[0].arrival_time_ms > clock_ms:
                clock_ms = pending[0].arrival_time_ms

        # Move arrived requests into waiting queue.
        while pending and pending[0].arrival_time_ms <= clock_ms + 1e-9:
            waiting.append(pending.popleft())

        token_budget = max_num_batched_tokens
        iteration_swap_ms = 0.0
        scheduled_decode: list[_SimRequest] = []
        scheduled_prefill: list[tuple[_SimRequest, int]] = []

        # --- Step A: Schedule already-running requests (decode + continuing prefill) ---
        idx = 0
        while idx < len(running) and token_budget > 0:
            req = running[idx]
            if req.in_decode:
                target_kv_tokens = req.current_kv_tokens + 1
                while not pool.allocate_blocks_for_tokens(req, target_kv_tokens):
                    if len(running) > 1:
                        victim = running.pop()
                        if victim is req:
                            # Put back and evict previous tail if needed.
                            running.insert(idx, victim)
                            victim = running.pop()
                        iteration_swap_ms += _preempt_victim(victim)
                        if idx >= len(running):
                            break
                    else:
                        # Single request exceeds entire KV pool.
                        pool.release_request(req)
                        req.status = "rejected_kv_oom"
                        rejected.append(req)
                        running.pop(idx)
                        warnings.append(
                            f"Request {req.req_id!r} exceeded total KV pool "
                            f"({num_gpu_blocks} blocks) during decode and was rejected."
                        )
                        req = None  # type: ignore[assignment]
                        break
                if req is None or idx >= len(running):
                    continue
                scheduled_decode.append(req)
                token_budget -= 1
                idx += 1
            else:
                remaining_prompt = (
                    req.effective_prompt_tokens - req.prefill_computed_tokens
                )
                chunk = min(remaining_prompt, token_budget)
                target_tokens = req.prefill_computed_tokens + chunk
                # Ensure KV blocks for this prefill chunk; preempt newest if needed.
                while not pool.allocate_blocks_for_tokens(req, target_tokens):
                    if len(running) > 1:
                        victim = running.pop()
                        if victim is req:
                            running.insert(idx, victim)
                            victim = running.pop()
                        iteration_swap_ms += _preempt_victim(victim)
                        if idx >= len(running):
                            break
                    else:
                        # Try shrinking chunk to fit available blocks.
                        avail_tokens = (
                            pool.available_blocks() + req.total_allocated_blocks
                        ) * block_size - req.prefill_computed_tokens
                        if avail_tokens >= 1:
                            chunk = min(chunk, avail_tokens)
                            target_tokens = req.prefill_computed_tokens + chunk
                            if pool.allocate_blocks_for_tokens(req, target_tokens):
                                break
                        pool.release_request(req)
                        req.status = "rejected_kv_oom"
                        rejected.append(req)
                        running.pop(idx)
                        warnings.append(
                            f"Request {req.req_id!r} exceeded total KV pool "
                            f"({num_gpu_blocks} blocks) during prefill and was rejected."
                        )
                        req = None  # type: ignore[assignment]
                        break
                if req is None or idx >= len(running):
                    continue
                scheduled_prefill.append((req, chunk))
                token_budget -= chunk
                idx += 1

        # --- Step B: Resume swapped-out requests (priority over waiting in vLLM) ---
        while (
            swapped
            and len(running) < max_num_seqs
            and token_budget > 0
        ):
            cand = swapped[0]
            # Need blocks for its swapped KV state + 1 next token.
            needed_total_blocks = math.ceil(
                (cand.swapped_kv_tokens + 1) / block_size
            )
            hit_keys, lru_hits = pool.probe_prefix_hits(cand)
            active_prefix_hits = len(hit_keys) - lru_hits
            blocks_needed_from_available = max(
                0, needed_total_blocks - active_prefix_hits
            )
            if pool.available_blocks() >= blocks_needed_from_available:
                swapped.popleft()
                if hit_keys:
                    pool.claim_prefix_hits(cand, hit_keys)
                ok = pool.allocate_blocks_for_tokens(
                    cand, cand.swapped_kv_tokens + 1
                )
                if not ok:
                    pool.release_request(cand)
                    swapped.appendleft(cand)
                    break
                swap_in_ms = _swap_latency_ms(
                    max(1, cand.swapped_private_block_count)
                )
                iteration_swap_ms += swap_in_ms
                total_swap_time_ms += swap_in_ms
                running.append(cand)
                if cand.in_decode:
                    scheduled_decode.append(cand)
                    token_budget -= 1
                else:
                    rem = cand.effective_prompt_tokens - cand.prefill_computed_tokens
                    chunk = min(max(1, rem), token_budget)
                    scheduled_prefill.append((cand, chunk))
                    token_budget -= chunk
            else:
                break

        # --- Step C: Admit new (or recompute-preempted) requests from waiting_queue ---
        while (
            not swapped
            and waiting
            and len(running) < max_num_seqs
            and token_budget > 0
        ):
            cand = waiting[0]
            hit_keys, lru_hits = pool.probe_prefix_hits(cand)
            hit_tokens = len(hit_keys) * block_size
            uncached = max(1, cand.effective_prompt_tokens - hit_tokens)
            chunk = min(uncached, token_budget)
            target_tokens = hit_tokens + chunk
            needed_total_blocks = math.ceil(target_tokens / block_size)
            active_prefix_hits = len(hit_keys) - lru_hits
            blocks_needed_from_available = max(
                0, needed_total_blocks - active_prefix_hits
            )

            if pool.available_blocks() >= blocks_needed_from_available:
                waiting.popleft()
                claimed_tokens = pool.claim_prefix_hits(cand, hit_keys)
                cand.prefill_computed_tokens = claimed_tokens
                ok = pool.allocate_blocks_for_tokens(cand, claimed_tokens + chunk)
                if not ok:
                    pool.release_request(cand)
                    cand.prefill_computed_tokens = 0
                    waiting.appendleft(cand)
                    break
                if cand.first_scheduled_ms is None:
                    cand.first_scheduled_ms = clock_ms
                running.append(cand)
                scheduled_prefill.append((cand, chunk))
                token_budget -= chunk
            else:
                if not running:
                    # Even with an empty GPU, request cannot fit minimum chunk.
                    waiting.popleft()
                    cand.status = "rejected_kv_oom"
                    rejected.append(cand)
                    warnings.append(
                        f"Request {cand.req_id!r} cannot fit in KV pool "
                        f"({num_gpu_blocks} blocks) and was rejected."
                    )
                    continue
                break

        # --- Step D: Advance simulation clock using latency model ---
        if not scheduled_decode and not scheduled_prefill:
            # No work could be scheduled this step; break to avoid livelock.
            if pending:
                clock_ms = max(clock_ms, pending[0].arrival_time_ms)
                continue
            warnings.append(
                "Scheduler made no progress with remaining queued requests; "
                "terminating simulation early."
            )
            break

        decode_kv_lens = [max(1, r.current_kv_tokens) for r in scheduled_decode]
        prefill_specs = [
            (chunk, max(chunk, r.prefill_computed_tokens + chunk))
            for r, chunk in scheduled_prefill
        ]
        step = engine.estimate_mixed_iteration(
            decode_kv_lengths=decode_kv_lens,
            prefill_chunks=prefill_specs,
        )
        step_ms = float(step["total_time_ms"]) + iteration_swap_ms
        clock_ms += step_ms
        busy_time_ms += step_ms
        iterations += 1

        labels.add(str(step["reliability"]))
        if step.get("extrapolated"):
            extrapolated = True
        for w in step.get("warnings") or ():
            if w not in warnings:
                warnings.append(str(w))

        kv_util = pool.utilization()
        if kv_util > peak_kv_util:
            peak_kv_util = kv_util
        kv_util_sum += kv_util

        # --- Step E: Update request states and complete finished sequences ---
        finished_now: set[int] = set()
        for req, chunk in scheduled_prefill:
            req.prefill_computed_tokens += chunk
            if req.prefill_computed_tokens >= req.effective_prompt_tokens:
                req.in_decode = True
                if not req.is_recompute:
                    # First output token emitted upon completing original prompt prefill.
                    req.first_token_time_ms = clock_ms
                    req.last_token_time_ms = clock_ms
                    req.generated_so_far += 1
                else:
                    # Recompute finished catching up to prompt + previously generated tokens;
                    # produce the next output token now.
                    if req.last_token_time_ms is not None:
                        req.itls_ms.append(clock_ms - req.last_token_time_ms)
                    req.last_token_time_ms = clock_ms
                    req.generated_so_far += 1
                    req.is_recompute = False
                if req.generated_so_far >= req.generated_tokens:
                    finished_now.add(id(req))

        for req in scheduled_decode:
            if req.last_token_time_ms is not None:
                req.itls_ms.append(clock_ms - req.last_token_time_ms)
            req.last_token_time_ms = clock_ms
            req.generated_so_far += 1
            if req.generated_so_far >= req.generated_tokens:
                finished_now.add(id(req))

        if finished_now:
            still_running: list[_SimRequest] = []
            for req in running:
                if id(req) in finished_now:
                    req.finish_time_ms = clock_ms
                    req.status = "completed"
                    pool.release_request(req)
                    completed.append(req)
                else:
                    still_running.append(req)
            running = still_running

    return {
        "completed": completed,
        "rejected": rejected,
        "end_clock_ms": clock_ms,
        "busy_time_ms": busy_time_ms,
        "iterations": iterations,
        "preemption_count": preemption_count,
        "swap_out_count": swap_out_count,
        "total_swap_time_ms": total_swap_time_ms,
        "prefix_lookups": pool.prefix_lookups,
        "prefix_hits": pool.prefix_hits,
        "prefix_evictions": pool.prefix_evictions,
        "peak_kv_utilization": peak_kv_util,
        "mean_kv_utilization": (kv_util_sum / iterations) if iterations > 0 else 0.0,
        "labels": labels,
        "extrapolated": extrapolated,
        "warnings": warnings,
    }


def simulate_serving_schedule(
    profile_id: str,
    dimensions: Mapping[str, Any],
    *,
    dtype: str = "bf16",
    num_gpu_blocks: int,
    block_size: int = 16,
    block_bytes: int | None = None,
    max_num_batched_tokens: int = 2048,
    max_num_seqs: int = 256,
    requests: Sequence[Mapping[str, Any]] | None = None,
    arrival_rate_rps: float | None = None,
    num_requests: int = 32,
    prompt_tokens: int = 512,
    generated_tokens: int = 64,
    shared_prefix_tokens: int = 0,
    preemption_mode: str = "recompute",
    seed: int = 42,
    parallel: Mapping[str, Any] | None = None,
    microbench: Mapping[str, Any] | None = None,
    topology: Topology | Mapping[str, Any] | str | None = None,
    platform: str | None = None,
    cudagraph: bool = False,
    fusion_mode: str = "vllm_fused",
    attention_backend: str = "sdpa",
    mla_mode: str = "latent",
) -> dict[str, Any]:
    """Run discrete-event continuous-batching simulation (``fakegpu.serving_simulation.v1``)."""

    _positive_integer(num_gpu_blocks, "num_gpu_blocks")
    _positive_integer(block_size, "block_size")
    _positive_integer(max_num_batched_tokens, "max_num_batched_tokens")
    _positive_integer(max_num_seqs, "max_num_seqs")
    norm_preemption = str(preemption_mode or "recompute").strip().lower()
    if norm_preemption not in PREEMPTION_MODES:
        choices = ", ".join(sorted(PREEMPTION_MODES))
        raise ServingPlanError(
            f"preemption_mode must be one of: {choices}"
        )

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

    if block_bytes is None:
        layers_per_rank = math.ceil(
            int(dimensions["num_hidden_layers"]) / max(1, engine.pp)
        )
        head_dim = int(dimensions["head_dim"])
        kv_elem_per_tok = (
            int(dimensions.get("kv_cache_elements_per_token_per_layer") or 0)
            if dimensions.get("attention_kind") == "multi_head_latent"
            and mla_mode == "latent"
            else 2 * engine.kv_heads_local * head_dim
        )
        resolved_block_bytes = (
            block_size * layers_per_rank * kv_elem_per_tok * engine.element_bytes
        )
    else:
        resolved_block_bytes = _positive_integer(block_bytes, "block_bytes")

    host_bw_gbps = float(
        engine.interconnect.get(
            "host_bandwidth_gbps", DEFAULT_HOST_PCIE_BANDWIDTH_GBPS
        )
    )

    if requests is not None:
        arrival_mode = "manifest"
        sim_requests = normalize_simulation_requests(
            requests,
            arrival_rate_rps=arrival_rate_rps,
            seed=seed,
        )
        effective_arrival_rate = arrival_rate_rps
    else:
        arrival_mode = "poisson"
        effective_arrival_rate = (
            float(arrival_rate_rps) if arrival_rate_rps is not None else 4.0
        )
        raw_reqs = generate_poisson_requests(
            arrival_rate_rps=effective_arrival_rate,
            num_requests=num_requests,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            shared_prefix_tokens=shared_prefix_tokens,
            seed=seed,
        )
        sim_requests = normalize_simulation_requests(raw_reqs)

    dp = max(1, engine.dp)
    # Route requests round-robin across DP replicas.
    replica_buckets: list[list[_SimRequest]] = [[] for _ in range(dp)]
    for idx, req in enumerate(sim_requests):
        replica_buckets[idx % dp].append(req)

    replica_results = [
        _simulate_single_replica(
            bucket,
            engine=engine,
            num_gpu_blocks=num_gpu_blocks,
            block_size=block_size,
            block_bytes=resolved_block_bytes,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            preemption_mode=norm_preemption,
            host_bandwidth_gbps=host_bw_gbps,
        )
        for bucket in replica_buckets
        if bucket
    ]

    all_completed: list[_SimRequest] = []
    all_rejected: list[_SimRequest] = []
    all_labels: list[str] = []
    all_warnings: list[str] = []
    any_extrapolated = False

    total_preemptions = 0
    total_swap_outs = 0
    total_swap_ms = 0.0
    total_prefix_lookups = 0
    total_prefix_hits = 0
    total_prefix_evictions = 0
    total_iterations = 0
    peak_kv_util = 0.0
    mean_kv_utils: list[float] = []
    max_end_clock_ms = 0.0
    total_busy_ms = 0.0

    for res in replica_results:
        all_completed.extend(res["completed"])
        all_rejected.extend(res["rejected"])
        all_labels.extend(res["labels"])
        all_warnings.extend(res["warnings"])
        any_extrapolated = any_extrapolated or bool(res["extrapolated"])
        total_preemptions += int(res["preemption_count"])
        total_swap_outs += int(res["swap_out_count"])
        total_swap_ms += float(res["total_swap_time_ms"])
        total_prefix_lookups += int(res["prefix_lookups"])
        total_prefix_hits += int(res["prefix_hits"])
        total_prefix_evictions += int(res["prefix_evictions"])
        total_iterations += int(res["iterations"])
        peak_kv_util = max(peak_kv_util, float(res["peak_kv_utilization"]))
        mean_kv_utils.append(float(res["mean_kv_utilization"]))
        max_end_clock_ms = max(max_end_clock_ms, float(res["end_clock_ms"]))
        total_busy_ms += float(res["busy_time_ms"])

    total_req_count = len(sim_requests)
    completed_count = len(all_completed)
    rejected_count = len(all_rejected)

    ttfts: list[float] = []
    tpots: list[float] = []
    itls: list[float] = []
    e2es: list[float] = []
    queue_waits: list[float] = []
    per_request_reports: list[dict[str, Any]] = []

    first_arrival_ms = min(r.arrival_time_ms for r in sim_requests)
    makespan_ms = max(0.0, max_end_clock_ms - first_arrival_ms)
    makespan_s = makespan_ms / 1_000.0 if makespan_ms > 0 else 0.0

    total_input_tokens = 0
    total_output_tokens = 0

    for req in sorted(
        [*all_completed, *all_rejected],
        key=lambda r: (r.arrival_time_ms, r.req_id),
    ):
        if req.status == "completed":
            ttft_ms = (
                (req.first_token_time_ms - req.arrival_time_ms)
                if req.first_token_time_ms is not None
                else 0.0
            )
            e2e_ms = (
                (req.finish_time_ms - req.arrival_time_ms)
                if req.finish_time_ms is not None
                else 0.0
            )
            queue_wait_ms = (
                (req.first_scheduled_ms - req.arrival_time_ms)
                if req.first_scheduled_ms is not None
                else 0.0
            )
            if req.generated_tokens > 1 and req.finish_time_ms is not None and req.first_token_time_ms is not None:
                tpot_ms = (req.finish_time_ms - req.first_token_time_ms) / (
                    req.generated_tokens - 1
                )
            else:
                tpot_ms = 0.0

            ttfts.append(ttft_ms)
            tpots.append(tpot_ms)
            itls.extend(req.itls_ms)
            e2es.append(e2e_ms)
            queue_waits.append(queue_wait_ms)
            total_input_tokens += req.prompt_tokens
            total_output_tokens += req.generated_tokens

            per_request_reports.append(
                {
                    "id": req.req_id,
                    "status": req.status,
                    "arrival_time_ms": round(req.arrival_time_ms, 6),
                    "queue_wait_ms": round(queue_wait_ms, 6),
                    "ttft_ms": round(ttft_ms, 6),
                    "tpot_ms": round(tpot_ms, 6),
                    "e2e_latency_ms": round(e2e_ms, 6),
                    "prompt_tokens": req.prompt_tokens,
                    "generated_tokens": req.generated_tokens,
                    "prefix_hit_tokens": req.prefix_hit_tokens,
                    "preemption_count": req.preemption_count,
                }
            )
        else:
            per_request_reports.append(
                {
                    "id": req.req_id,
                    "status": req.status,
                    "arrival_time_ms": round(req.arrival_time_ms, 6),
                    "queue_wait_ms": None,
                    "ttft_ms": None,
                    "tpot_ms": None,
                    "e2e_latency_ms": None,
                    "prompt_tokens": req.prompt_tokens,
                    "generated_tokens": req.generated_tokens,
                    "prefix_hit_tokens": req.prefix_hit_tokens,
                    "preemption_count": req.preemption_count,
                }
            )

    input_tps = (total_input_tokens / makespan_s) if makespan_s > 0 else 0.0
    output_tps = (total_output_tokens / makespan_s) if makespan_s > 0 else 0.0
    total_tps = input_tps + output_tps
    achieved_rps = (completed_count / makespan_s) if makespan_s > 0 else 0.0
    busy_s = total_busy_ms / 1_000.0
    estimated_sat_rps = (
        (completed_count / (busy_s / dp)) if busy_s > 0 and completed_count > 0 else 0.0
    )

    prefix_hit_rate = (
        total_prefix_hits / total_prefix_lookups
        if total_prefix_lookups > 0
        else 0.0
    )

    # Saturation detection:
    # 1. Any rejected/incomplete requests, OR
    # 2. Arrival rate exceeds achieved throughput by > 15% AND queueing delay grows
    #    substantially in the second half of arrivals (persistent backlog buildup).
    saturated = False
    if rejected_count > 0 or completed_count < total_req_count:
        saturated = True
    elif (
        effective_arrival_rate is not None
        and effective_arrival_rate > 0
        and len(queue_waits) >= 4
    ):
        half = len(queue_waits) // 2
        early_wait = sum(queue_waits[:half]) / half
        late_wait = sum(queue_waits[half:]) / (len(queue_waits) - half)
        mean_e2e = sum(e2es) / len(e2es) if e2es else 0.0
        if (
            effective_arrival_rate > achieved_rps * 1.15
            and late_wait > early_wait * 1.5
            and late_wait > 0.25 * mean_e2e
        ):
            saturated = True

    reliability = _merge_reliability(all_labels, extrapolated=any_extrapolated)
    deduped_warnings = list(dict.fromkeys(all_warnings))

    summary = {
        "total_requests": total_req_count,
        "completed_requests": completed_count,
        "rejected_requests": rejected_count,
        "completion_rate": (
            round(completed_count / total_req_count, 6)
            if total_req_count > 0
            else 0.0
        ),
        "total_simulation_time_ms": round(makespan_ms, 6),
        "total_iterations": total_iterations,
        "ttft_ms": _metric_summary(ttfts),
        "tpot_ms": _metric_summary(tpots),
        "itl_ms": _metric_summary(itls),
        "e2e_latency_ms": _metric_summary(e2es),
        "queue_wait_ms": _metric_summary(queue_waits),
        "input_tokens_per_second": round(input_tps, 4),
        "output_tokens_per_second": round(output_tps, 4),
        "total_tokens_per_second": round(total_tps, 4),
        "requests_per_second": round(achieved_rps, 6),
        "estimated_saturation_rps": round(estimated_sat_rps, 6),
        "preemption_count": total_preemptions,
        "swap_out_count": total_swap_outs,
        "total_swap_time_ms": round(total_swap_ms, 6),
        "prefix_cache_hit_rate": round(prefix_hit_rate, 6),
        "prefix_cache_hits": total_prefix_hits,
        "prefix_cache_lookups": total_prefix_lookups,
        "prefix_cache_evictions": total_prefix_evictions,
        "peak_kv_utilization": round(peak_kv_util, 6),
        "mean_kv_utilization": round(
            sum(mean_kv_utils) / len(mean_kv_utils) if mean_kv_utils else 0.0,
            6,
        ),
        "saturated": saturated,
        "reliability": reliability,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "reliability": reliability,
        "extrapolated": any_extrapolated,
        "simulation_config": {
            "arrival_mode": arrival_mode,
            "arrival_rate_rps": effective_arrival_rate,
            "num_requests": total_req_count,
            "seed": int(seed),
            "preemption_mode": norm_preemption,
            "num_gpu_blocks": int(num_gpu_blocks),
            "block_size": int(block_size),
            "block_bytes": int(resolved_block_bytes),
            "max_num_batched_tokens": int(max_num_batched_tokens),
            "max_num_seqs": int(max_num_seqs),
            "dp_replicas": dp,
            "host_bandwidth_gbps": round(host_bw_gbps, 4),
        },
        "summary": summary,
        "requests": per_request_reports,
        "warnings": deduped_warnings,
    }


__all__ = [
    "PREEMPTION_MODES",
    "SCHEMA_VERSION",
    "generate_poisson_requests",
    "normalize_simulation_requests",
    "simulate_serving_schedule",
]
