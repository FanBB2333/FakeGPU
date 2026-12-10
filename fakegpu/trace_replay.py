from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._cli import (
    add_json_path_argument,
    command_prog,
    emit_json_report,
    usage_error,
)
from .microbench import (
    DTYPE_ELEMENT_BYTES,
    load_microbench_profile,
    validate_microbench_profile,
)
from .op_perf_model import (
    _effective_hbm_bandwidth_bps,
    estimate_collective_op,
    estimate_gemm_op,
    estimate_memory_op,
)
from .operator_profiles import (
    evaluate_operator_profile,
    load_operator_profiles,
    match_operator_profile,
)
from .performance_model import COMPUTE_PRECISIONS, profile_roofline
from .structured_io import load_mapping, write_json
from .topology import (
    Topology,
    TopologyError,
    simulate_collective,
    simulate_point_to_point,
)


SCHEMA_VERSION = "fakegpu.trace_replay.v1"
PROJECTION_SCHEMA_VERSION = "fakegpu.trace_projection.v1"
# The first present key wins.
_CLUSTER_DURATION_KEYS = (
    "execution_time_us",
    "modeled_time_us",
    "coordinator_duration_us",
    "estimated_time_us",
    "duration_us",
)

_HOST_CATEGORIES = frozenset(
    {
        "cuda_runtime",
        "runtime",
        "host",
        "cpu_op",
        "user_annotation",
        "python_function",
        "cpu_instant_event",
    }
)
_EVENT_RECORD_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:cudaeventrecord|cueventrecord|event_record|record_event)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_STREAM_WAIT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:cudastreamwaitevent|custreamwaitevent|stream_wait_event|wait_event)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_HOST_LAUNCH_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:cudalaunch\w*|culaunch\w*|cudamemcpy\w*async|"
    r"cudamemset\w*async|cudastreamsynchronize|cudadevicesynchronize|"
    r"host_launch|cpu_launch|dataloader)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_ATTENTION_RE = re.compile(
    r"attention|attn|sdpa|flash_?attn|fmha|xformers",
    re.IGNORECASE,
)
_GEMM_RE = re.compile(
    r"(?:gemm|matmul|cutlass|cublas|conv[123]d|convolution|cudnn_?conv|"
    r"_proj|lm_head)|(?<![a-z0-9])(?:mm|bmm|addmm|sgemm|hgemm|bgemm|"
    r"igemm|linear|wmma|mma|conv|mlp|fc[12])(?![a-z0-9])",
    re.IGNORECASE,
)
_MEMORY_BOUND_RE = re.compile(
    r"(?:norm|layernorm|rmsnorm|batchnorm|groupnorm|softmax|silu|gelu|"
    r"relu|swiglu|rope|rotary|elementwise|pointwise|memcpy|memset|"
    r"transpose|permute|reshape|quant|dequant|dropout|embedding|adamw?|"
    r"sgd|cross_entropy|scatter|gather)|(?<![a-z0-9])(?:add|mul|div|sub|"
    r"cat|concat|copy|cast|loss|reduce|sum|mean|topk|sort|index|mask|"
    r"fill|clamp|exp|log|sqrt)(?![a-z0-9])",
    re.IGNORECASE,
)
_COLLECTIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("all_reduce", re.compile(r"all_?reduce", re.IGNORECASE)),
    ("all_gather", re.compile(r"all_?gather", re.IGNORECASE)),
    ("reduce_scatter", re.compile(r"reduce_?scatter", re.IGNORECASE)),
    ("all_to_all", re.compile(r"all_?to_?all|all2all", re.IGNORECASE)),
    ("broadcast", re.compile(r"broadcast", re.IGNORECASE)),
)
_DTYPE_TO_PRECISION_CANDIDATES: dict[str, tuple[str, ...]] = {
    "bf16": ("tensor_bf16", "bf16"),
    "bfloat16": ("tensor_bf16", "bf16"),
    "fp16": ("tensor_fp16", "fp16"),
    "float16": ("tensor_fp16", "fp16"),
    "half": ("tensor_fp16", "fp16"),
    "fp8": ("tensor_fp8",),
    "float8": ("tensor_fp8",),
    "float8_e4m3fn": ("tensor_fp8",),
    "float8_e5m2": ("tensor_fp8",),
    "fp4": ("tensor_fp4",),
    "float4": ("tensor_fp4",),
    "tf32": ("tensor_tf32", "fp32"),
    "fp32": ("fp32",),
    "float32": ("fp32",),
    "float": ("fp32",),
    "fp64": ("tensor_fp64", "fp64"),
    "float64": ("tensor_fp64", "fp64"),
    "double": ("tensor_fp64", "fp64"),
    "int8": ("tensor_int8",),
    "int4": ("tensor_int4",),
}
_PRECISION_TO_MICROBENCH_DTYPE: dict[str, str] = {
    "tensor_bf16": "bf16",
    "bf16": "bf16",
    "tensor_fp16": "fp16",
    "fp16": "fp16",
    "tensor_fp8": "fp8",
    "fp8": "fp8",
    "tensor_fp4": "fp4",
    "fp4": "fp4",
    "tensor_tf32": "tf32",
    "tf32": "tf32",
    "fp32": "fp32",
    "tensor_fp64": "fp64",
    "fp64": "fp64",
    "tensor_int8": "int8",
    "int8": "int8",
}


class TraceReplayError(ValueError):
    pass


def replay_trace(
    trace: Mapping[str, Any],
    *,
    topology: Topology | None = None,
    operator_profiles: Sequence[Mapping[str, Any]] = (),
    source_profile: str | None = None,
    target_profile: str | None = None,
    source_microbench: Mapping[str, Any] | str | Path | None = None,
    target_microbench: Mapping[str, Any] | str | Path | None = None,
    target_topology: Topology | Mapping[str, Any] | str | Path | None = None,
    compute_precision: str | None = None,
    emit_projected_trace: str | Path | None = None,
    host_overhead_factor: float = 1.0,
) -> dict[str, Any]:
    """Replay Chrome/PyTorch, NCCL-style, or FakeGPU cluster trace events.

    When any cross-hardware projection argument (``source_profile``,
    ``target_profile``, ``source_microbench``, ``target_microbench``,
    ``target_topology``, or ``emit_projected_trace``) is supplied, constructs
    an event dependency DAG, retimes compute/communication events onto the
    target hardware/topology, reschedules along the critical path, and
    attaches a ``"projection"`` summary section to the returned report.
    """

    events = _normalize_trace(trace)
    if not events:
        raise TraceReplayError("trace contains no complete replayable events")
    _apply_profiles(events, operator_profiles)
    events = _remove_fusion_double_counts(events)
    profile_summary = _profile_summary(events, len(operator_profiles))
    topology_cache: dict[tuple[int, int, int], Mapping[str, Any]] = {}
    if topology is not None:
        for event in events:
            if event["category"] != "communication":
                continue
            src = event["src_rank"]
            dst = event["dst_rank"]
            payload = event["bytes"]
            if (
                src is not None
                and dst is not None
                and src != dst
                and payload > 0
            ):
                key = (src, dst, payload)
                if key not in topology_cache:
                    topology_cache[key] = simulate_point_to_point(
                        topology,
                        src_rank=src,
                        dst_rank=dst,
                        payload_bytes=payload,
                    )
                simulation = topology_cache[key]
                predicted = float(simulation["summary"]["estimated_time_us"])
                event["topology_estimated_duration_us"] = predicted
                event["topology_path"] = list(
                    simulation["transfers"][0]["path"]
                )
                if event["duration_us"] <= 0:
                    event["duration_us"] = predicted

    events_by_rank: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for event in events:
        events_by_rank[event["rank"]].append(event)
    ranks = sorted(events_by_rank)
    rank_summaries = [
        _rank_summary(rank, events_by_rank[rank])
        for rank in ranks
    ]
    pairs = _pair_summary(events)
    links = _link_summary(events)
    resilience = _resilience_summary(events)
    memory_timeline = _memory_timeline(events)
    global_start = min(float(event["start_us"]) for event in events)
    global_end = max(
        float(event["start_us"]) + float(event["duration_us"])
        for event in events
    )
    critical_rank = max(
        rank_summaries,
        key=lambda item: float(item["elapsed_us"]),
    )
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_schema_version": trace.get("schema_version"),
        "method": "normalized_event_timeline_replay",
        "summary": {
            "event_count": len(events),
            "rank_count": len(ranks),
            "elapsed_us": global_end - global_start,
            "compute_time_us": sum(
                float(item["duration_us"])
                for item in events
                if item["category"] == "compute"
            ),
            "communication_time_us": sum(
                float(item["duration_us"])
                for item in events
                if item["category"] == "communication"
            ),
            "communication_bytes": sum(
                item["bytes"]
                for item in events
                if item["category"] == "communication"
            ),
            "critical_rank": critical_rank["rank"],
            "critical_rank_elapsed_us": critical_rank["elapsed_us"],
            "critical_links": links[:5],
        },
        "rank_summary": rank_summaries,
        "rank_pairs": pairs,
        "link_summary": links,
        "operator_profile_summary": profile_summary,
        "resilience": resilience,
        "memory_timeline": memory_timeline,
        "events": events,
        "limitations": [
            "Replay preserves recorded dependency-free timestamps; it does not reconstruct missing CUDA stream dependencies.",
            "Communication timing is measured trace duration unless a routed topology estimate is explicitly attached.",
            "Compute duration from a CPU or simulated trace is not a real-GPU kernel benchmark.",
        ],
    }

    projection_requested = any(
        value is not None
        for value in (
            source_profile,
            target_profile,
            source_microbench,
            target_microbench,
            target_topology,
            emit_projected_trace,
        )
    )
    if projection_requested:
        effective_topology = (
            _resolve_topology(target_topology)
            if target_topology is not None
            else topology
        )
        projection = _project_normalized_events(
            events,
            source_profile=source_profile,
            target_profile=target_profile,
            source_microbench=source_microbench,
            target_microbench=target_microbench,
            target_topology=effective_topology,
            compute_precision=compute_precision,
            emit_projected_trace=emit_projected_trace,
            host_overhead_factor=host_overhead_factor,
        )
        report["projection"] = projection

    return report


def project_trace(
    trace: Mapping[str, Any],
    *,
    source_profile: str | None = None,
    target_profile: str | None = None,
    source_microbench: Mapping[str, Any] | str | Path | None = None,
    target_microbench: Mapping[str, Any] | str | Path | None = None,
    target_topology: Topology | Mapping[str, Any] | str | Path | None = None,
    topology: Topology | None = None,
    operator_profiles: Sequence[Mapping[str, Any]] = (),
    compute_precision: str | None = None,
    emit_projected_trace: str | Path | None = None,
    host_overhead_factor: float = 1.0,
) -> dict[str, Any]:
    """Run cross-hardware What-If trace projection and return the full report."""

    report = replay_trace(
        trace,
        topology=topology,
        operator_profiles=operator_profiles,
        source_profile=source_profile,
        target_profile=target_profile,
        source_microbench=source_microbench,
        target_microbench=target_microbench,
        target_topology=target_topology,
        compute_precision=compute_precision,
        emit_projected_trace=emit_projected_trace,
        host_overhead_factor=host_overhead_factor,
    )
    if "projection" not in report:
        report["projection"] = _project_normalized_events(
            report["events"],
            source_profile=None,
            target_profile=None,
            source_microbench=None,
            target_microbench=None,
            target_topology=topology,
            compute_precision=compute_precision,
            emit_projected_trace=emit_projected_trace,
            host_overhead_factor=host_overhead_factor,
        )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=command_prog(__name__),
        description=(
            "Replay PyTorch Profiler, NCCL-style, or FakeGPU communication "
            "events and report compute/communication overlap, waits, rank "
            "pairs, critical links, memory, recovery, and optional "
            "cross-hardware What-If projection."
        ),
    )
    parser.add_argument("trace")
    parser.add_argument("--topology")
    parser.add_argument(
        "--operator-profiles",
        action="append",
        default=[],
        help="JSON/YAML operator profile catalog; may be repeated.",
    )
    parser.add_argument(
        "--source-profile",
        help="Source GPU profile ID for cross-hardware compute retiming.",
    )
    parser.add_argument(
        "--target-profile",
        help="Target GPU profile ID for cross-hardware compute retiming.",
    )
    parser.add_argument(
        "--source-microbench",
        help="Path to source hardware microbench calibration profile JSON.",
    )
    parser.add_argument(
        "--target-microbench",
        help="Path to target hardware microbench calibration profile JSON.",
    )
    parser.add_argument(
        "--target-topology",
        help="Path to target cluster topology JSON/YAML/TOML for communication retiming.",
    )
    parser.add_argument(
        "--compute-precision",
        help=(
            "Compute precision key for roofline ratio retiming "
            "(default: auto from event dtype, falling back to tensor_bf16 / fp32)."
        ),
    )
    parser.add_argument(
        "--emit-projected-trace",
        help="Write projected Perfetto / Chrome Trace Event JSON to PATH.",
    )
    add_json_path_argument(parser)
    args = parser.parse_args(argv)
    try:
        trace = load_mapping(args.trace)
        topology = (
            Topology.from_mapping(load_mapping(args.topology))
            if args.topology
            else None
        )
        target_topology = (
            Topology.from_mapping(load_mapping(args.target_topology))
            if args.target_topology
            else None
        )
        profiles = load_operator_profiles(args.operator_profiles)
        report = replay_trace(
            trace,
            topology=topology,
            operator_profiles=profiles,
            source_profile=args.source_profile,
            target_profile=args.target_profile,
            source_microbench=args.source_microbench,
            target_microbench=args.target_microbench,
            target_topology=target_topology,
            compute_precision=args.compute_precision,
            emit_projected_trace=args.emit_projected_trace,
        )
        if args.json_path:
            emit_json_report(args.json_path, report, "Trace replay")
        else:
            _print_report(report)
        return 0
    except (OSError, ValueError) as exc:
        usage_error(parser, exc)


def _normalize_trace(trace: Mapping[str, Any]) -> list[dict[str, Any]]:
    trace_events = trace.get("traceEvents")
    if isinstance(trace_events, list):
        return _normalize_chrome_events(trace_events)
    events = trace.get("events")
    if isinstance(events, list):
        return _normalize_generic_events(events)
    timeline = trace.get("operation_timeline")
    if isinstance(timeline, Mapping) and isinstance(
        timeline.get("entries"),
        list,
    ):
        return _normalize_cluster_events(timeline["entries"])
    raise TraceReplayError(
        "supported trace roots are traceEvents, events, or operation_timeline.entries"
    )


def _normalize_chrome_events(
    raw_events: Sequence[Any],
) -> list[dict[str, Any]]:
    events = []
    for index, raw in enumerate(raw_events):
        if not isinstance(raw, Mapping):
            continue
        phase = raw.get("ph")
        memory_instant = phase in {"i", "I"} and raw.get("name") == "[memory]"
        if phase not in {"X", None} and not memory_instant:
            continue
        duration = _number(raw.get("dur", raw.get("duration_us", 0)), 0.0)
        if duration < 0:
            continue
        args = raw.get("args")
        args = dict(args) if isinstance(args, Mapping) else {}
        name = str(raw.get("name") or f"event_{index}")
        raw_cat = str(raw.get("cat") or "")
        category = _event_category(name, raw_cat, args)
        rank = _event_rank(raw, args)
        thread = str(raw.get("tid", ""))
        sync_kind = _detect_sync_kind(name)
        explicit_stream = _optional_id_str(
            args.get("stream", args.get("stream_id", raw.get("stream", raw.get("stream_id"))))
        )
        stream = _resolve_event_stream(
            explicit_stream=explicit_stream,
            category=category,
            thread=thread,
        )
        collective_op = (
            _detect_collective_op(
                name,
                args.get("collective_op", args.get("collective", raw.get("operation"))),
            )
            if category == "communication"
            else None
        )
        event = {
            "index": index,
            "name": name,
            "category": category,
            "raw_category": raw_cat,
            "rank": rank,
            "thread": thread,
            "stream": stream,
            "target_stream": explicit_stream,
            "start_us": _number(raw.get("ts", 0), 0.0),
            "duration_us": duration,
            "bytes": _event_bytes(args),
            "src_rank": _optional_int(
                args.get("src_rank", args.get("src"))
            ),
            "dst_rank": _optional_int(
                args.get("dst_rank", args.get("dst"))
            ),
            "dtype": args.get("dtype"),
            "shape": _shape(args.get("shape", args.get("Input Dims"))),
            "numel": _optional_int(args.get("numel")),
            "fusion_id": args.get("fusion_id"),
            "allocated_bytes": _optional_int(
                args.get(
                    "allocated_bytes",
                    args.get("Total Allocated"),
                )
            ),
            "reserved_bytes": _optional_int(
                args.get("reserved_bytes", args.get("Total Reserved"))
            ),
            "generation": _optional_int(args.get("generation")),
            "memory_instant": memory_instant,
            "sync_kind": sync_kind,
            "correlation": _optional_id_str(
                args.get("correlation", raw.get("correlation"))
            ),
            "record_event_id": _extract_record_event_id(args, raw, sync_kind),
            "wait_event_ids": _extract_wait_event_ids(args, raw, sync_kind),
            "collective_id": _optional_id_str(
                args.get(
                    "collective_id",
                    args.get("comm_id", raw.get("collective_id")),
                )
            ),
            "collective_op": collective_op,
            "collective_ranks": _extract_rank_list(
                args.get("ranks", args.get("group_ranks", raw.get("ranks")))
            ),
            "world_size": _optional_int(
                args.get("world_size", raw.get("world_size"))
            ),
            "algorithm": _optional_id_str(
                args.get("algorithm", raw.get("algorithm"))
            ),
            "gemm_dims": _extract_gemm_dims(args, raw),
        }
        event.update(_event_links(args))
        events.append(event)
    return events


def _normalize_generic_events(
    raw_events: Sequence[Any],
) -> list[dict[str, Any]]:
    events = []
    for index, raw in enumerate(raw_events):
        if not isinstance(raw, Mapping):
            continue
        name = str(raw.get("name") or raw.get("operation") or f"event_{index}")
        raw_cat = str(raw.get("cat") or raw.get("category") or "")
        category = str(raw.get("category") or _event_category(name, raw_cat, raw))
        thread = str(raw.get("thread", ""))
        sync_kind = _detect_sync_kind(name)
        explicit_stream = _optional_id_str(
            raw.get("stream", raw.get("stream_id"))
        )
        stream = _resolve_event_stream(
            explicit_stream=explicit_stream,
            category=category,
            thread=thread,
        )
        collective_op = (
            _detect_collective_op(
                name,
                raw.get("collective_op", raw.get("collective", raw.get("operation"))),
            )
            if category == "communication"
            else None
        )
        events.append(
            {
                "index": index,
                "name": name,
                "category": category,
                "raw_category": raw_cat,
                "rank": int(raw.get("rank", 0) or 0),
                "thread": thread,
                "stream": stream,
                "target_stream": explicit_stream,
                "start_us": _number(
                    raw.get("start_us", raw.get("timestamp_us", index)),
                    float(index),
                ),
                "duration_us": _number(
                    raw.get("duration_us", raw.get("estimated_time_us", 0)),
                    0.0,
                ),
                "bytes": int(raw.get("bytes", raw.get("payload_bytes", 0)) or 0),
                "src_rank": _optional_int(raw.get("src_rank")),
                "dst_rank": _optional_int(raw.get("dst_rank")),
                "dtype": raw.get("dtype"),
                "shape": _shape(raw.get("shape")),
                "numel": _optional_int(raw.get("numel")),
                "fusion_id": raw.get("fusion_id"),
                "allocated_bytes": _optional_int(raw.get("allocated_bytes")),
                "reserved_bytes": _optional_int(raw.get("reserved_bytes")),
                "generation": _optional_int(raw.get("generation")),
                "memory_instant": False,
                "sync_kind": sync_kind,
                "correlation": _optional_id_str(raw.get("correlation")),
                "record_event_id": _extract_record_event_id(raw, raw, sync_kind),
                "wait_event_ids": _extract_wait_event_ids(raw, raw, sync_kind),
                "collective_id": _optional_id_str(
                    raw.get("collective_id", raw.get("comm_id"))
                ),
                "collective_op": collective_op,
                "collective_ranks": _extract_rank_list(
                    raw.get("ranks", raw.get("group_ranks"))
                ),
                "world_size": _optional_int(raw.get("world_size")),
                "algorithm": _optional_id_str(raw.get("algorithm")),
                "gemm_dims": _extract_gemm_dims(raw, raw),
                "links": [str(value) for value in raw.get("links") or []],
            }
        )
    return events


def _normalize_cluster_events(
    raw_events: Sequence[Any],
) -> list[dict[str, Any]]:
    events = []
    cursor_by_rank: dict[int, float] = defaultdict(float)
    for index, raw in enumerate(raw_events):
        if not isinstance(raw, Mapping):
            continue
        raw_ranks = raw.get("ranks")
        if isinstance(raw_ranks, list):
            ranks = [
                rank
                for rank in map(_optional_int, raw_ranks)
                if rank is not None
            ]
        else:
            ranks = [
                int(raw.get("rank", raw.get("src_rank", 0)) or 0)
            ]
        ranks = sorted(set(ranks)) or [0]
        rendezvous_wait = _number(raw.get("rendezvous_wait_us", 0), 0.0)
        duration = _number(
            next((raw[key] for key in _CLUSTER_DURATION_KEYS if key in raw), 0),
            0.0,
        )
        name = str(raw.get("operation") or raw.get("kind") or "collective")
        payload = int(
            raw.get(
                "logical_payload_bytes",
                raw.get("bytes", 0),
            )
            or 0
        )
        dtype = raw.get("data_type", raw.get("dtype"))
        generation = _optional_int(raw.get("generation"))
        src_rank = _optional_int(raw.get("src_rank"))
        dst_rank = _optional_int(raw.get("dst_rank"))
        is_p2p = (
            str(raw.get("kind") or "").lower()
            in {"point_to_point", "p2p", "send", "recv"}
        )
        if src_rank is None and dst_rank is None and len(ranks) == 2 and is_p2p:
            src_rank, dst_rank = ranks
        collective_op = (
            None
            if is_p2p
            else _detect_collective_op(name, raw.get("operation"))
        )
        cluster_coll_id = (
            _optional_id_str(raw.get("collective_id"))
            or (f"cluster:{index}" if collective_op and len(ranks) >= 2 else None)
        )
        for rank in ranks:
            start = _number(
                raw.get("start_us", cursor_by_rank[rank]),
                cursor_by_rank[rank],
            )
            if rendezvous_wait > 0:
                events.append(
                    {
                        "index": len(events),
                        "name": f"{name}.rendezvous_wait",
                        "category": "wait",
                        "raw_category": "wait",
                        "rank": rank,
                        "thread": "",
                        "stream": "comm",
                        "target_stream": None,
                        "start_us": start,
                        "duration_us": rendezvous_wait,
                        "bytes": 0,
                        "src_rank": None,
                        "dst_rank": None,
                        "dtype": dtype,
                        "shape": None,
                        "numel": None,
                        "fusion_id": None,
                        "allocated_bytes": None,
                        "reserved_bytes": None,
                        "generation": generation,
                        "memory_instant": False,
                        "sync_kind": None,
                        "correlation": None,
                        "record_event_id": None,
                        "wait_event_ids": [],
                        "collective_id": None,
                        "collective_op": None,
                        "collective_ranks": None,
                        "world_size": None,
                        "algorithm": None,
                        "gemm_dims": None,
                        "links": [],
                    }
                )
            communication_start = start + rendezvous_wait
            cursor_by_rank[rank] = max(
                cursor_by_rank[rank],
                communication_start + duration,
            )
            events.append(
                {
                    "index": len(events),
                    "source_index": index,
                    "name": name,
                    "category": "communication",
                    "raw_category": "communication",
                    "rank": rank,
                    "thread": "",
                    "stream": "comm",
                    "target_stream": None,
                    "start_us": communication_start,
                    "duration_us": duration,
                    "bytes": payload,
                    "src_rank": src_rank,
                    "dst_rank": dst_rank,
                    "dtype": dtype,
                    "shape": None,
                    "numel": None,
                    "fusion_id": None,
                    "allocated_bytes": None,
                    "reserved_bytes": None,
                    "generation": generation,
                    "memory_instant": False,
                    "sync_kind": None,
                    "correlation": None,
                    "record_event_id": None,
                    "wait_event_ids": [],
                    "collective_id": cluster_coll_id,
                    "collective_op": collective_op,
                    "collective_ranks": list(ranks) if len(ranks) >= 2 else None,
                    "world_size": len(ranks) if len(ranks) >= 2 else None,
                    "algorithm": _optional_id_str(raw.get("algorithm")),
                    "gemm_dims": None,
                    "links": [
                        str(value) for value in raw.get("links") or []
                    ],
                }
            )
    return events


def _apply_profiles(
    events: Sequence[dict[str, Any]],
    profiles: Sequence[Mapping[str, Any]],
) -> None:
    for event in events:
        profile = match_operator_profile(
            profiles,
            operator=str(event["name"]),
            dtype=(
                str(event["dtype"])
                if event.get("dtype") is not None
                else None
            ),
            shape=event.get("shape"),
        )
        if profile is not None:
            numel = event.get("numel")
            if numel is None and event.get("shape"):
                numel = math.prod(event["shape"])
            evaluated = evaluate_operator_profile(profile, numel=numel)
            event["operator_profile"] = evaluated
            if event["duration_us"] <= 0 and "latency_us" in evaluated:
                event["duration_us"] = float(evaluated["latency_us"])


def _profile_summary(
    events: Sequence[Mapping[str, Any]],
    catalog_profile_count: int,
) -> dict[str, Any]:
    matched_counts: dict[str, int] = defaultdict(int)
    modeled_totals = {
        "workspace_bytes": 0,
        "flops": 0,
        "memory_bytes": 0,
        "latency_us": 0.0,
        "launch_count": 0,
    }
    for event in events:
        profile = event.get("operator_profile")
        if profile is None:
            continue
        matched_counts[str(profile["profile_id"])] += 1
        for field in modeled_totals:
            if field in profile:
                modeled_totals[field] += profile[field]
    return {
        "catalog_profile_count": catalog_profile_count,
        "matched_event_count": sum(matched_counts.values()),
        "matched_profiles": dict(sorted(matched_counts.items())),
        "modeled_totals": modeled_totals,
    }


def _remove_fusion_double_counts(
    events: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    fused_ids: dict[tuple[int, str], set[str]] = defaultdict(set)
    for event in events:
        profile = event.get("operator_profile")
        if event["fusion_id"] is not None and profile is not None:
            fused_ids[event["rank"], str(event["fusion_id"])].update(
                str(name) for name in profile["fused_operators"]
            )
    # An event already covered by a fused operator profile is dropped from
    # the aggregate unless it is itself a fused profile.
    return [
        event
        for event in events
        if event["fusion_id"] is None
        or event["name"] not in fused_ids.get((event["rank"], str(event["fusion_id"])), ())
        or event.get("operator_profile", {}).get("fused_operators")
    ]


def _rank_summary(
    rank: int,
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    start = min(float(item["start_us"]) for item in events)
    end = max(
        float(item["start_us"]) + float(item["duration_us"])
        for item in events
    )
    compute_intervals = _intervals(events, "compute")
    communication_intervals = _intervals(events, "communication")
    wait_intervals = _intervals(events, "wait")
    compute_time = _interval_union_length(compute_intervals)
    communication_time = _interval_union_length(communication_intervals)
    overlap = _interval_intersection_length(
        compute_intervals,
        communication_intervals,
    )
    explicit_wait = _interval_union_length(wait_intervals)
    exposed_communication = max(0.0, communication_time - overlap)
    elapsed = end - start
    busy = _interval_union_length(
        [*compute_intervals, *communication_intervals, *wait_intervals]
    )
    communication_bytes = sum(
        item["bytes"]
        for item in events
        if item["category"] == "communication"
    )
    peak_bandwidth = max(
        [
            item["bytes"]
            * 8
            / (float(item["duration_us"]) * 1_000)
            for item in events
            if item["category"] == "communication"
            and float(item["duration_us"]) > 0
        ],
        default=0.0,
    )
    return {
        "rank": rank,
        "event_count": len(events),
        "elapsed_us": elapsed,
        "compute_time_us": compute_time,
        "communication_time_us": communication_time,
        "compute_communication_overlap_us": overlap,
        "communication_wait_us": exposed_communication,
        "explicit_wait_us": explicit_wait,
        "idle_or_untracked_us": max(0.0, elapsed - busy),
        "communication_bytes": communication_bytes,
        "peak_effective_bandwidth_gbps": peak_bandwidth,
        "compute_utilization": compute_time / elapsed if elapsed > 0 else 0.0,
        "communication_utilization": (
            communication_time / elapsed if elapsed > 0 else 0.0
        ),
    }


def _pair_summary(
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    pairs: dict[tuple[int, int], dict[str, Any]] = {}
    for event in events:
        src = event["src_rank"]
        dst = event["dst_rank"]
        if src is None or dst is None or src == dst:
            continue
        key = tuple(sorted((src, dst)))
        item = pairs.setdefault(
            key,
            {
                "rank_a": key[0],
                "rank_b": key[1],
                "total_bytes": 0,
                "operation_count": 0,
                "peak_bytes_per_operation": 0,
                "peak_effective_bandwidth_gbps": 0.0,
            },
        )
        payload = event["bytes"]
        duration = float(event["duration_us"])
        bandwidth = payload * 8 / (duration * 1_000) if duration > 0 else 0.0
        item["total_bytes"] += payload
        item["operation_count"] += 1
        item["peak_bytes_per_operation"] = max(
            item["peak_bytes_per_operation"],
            payload,
        )
        item["peak_effective_bandwidth_gbps"] = max(
            item["peak_effective_bandwidth_gbps"],
            bandwidth,
        )
    return sorted(pairs.values(), key=lambda item: (item["rank_a"], item["rank_b"]))


def _link_summary(
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    links: dict[str, dict[str, Any]] = {}
    for event in events:
        for link in event.get("topology_path", event.get("links", [])):
            item = links.setdefault(
                str(link),
                {
                    "link": str(link),
                    "total_bytes": 0,
                    "operation_count": 0,
                    "total_communication_time_us": 0.0,
                },
            )
            item["total_bytes"] += event["bytes"]
            item["operation_count"] += 1
            item["total_communication_time_us"] += float(
                event["duration_us"]
            )
    for item in links.values():
        duration = float(item["total_communication_time_us"])
        item["average_effective_bandwidth_gbps"] = (
            int(item["total_bytes"]) * 8 / (duration * 1_000)
            if duration > 0
            else 0.0
        )
    return sorted(
        links.values(),
        key=lambda item: (
            -float(item["total_communication_time_us"]),
            item["link"],
        ),
    )


def _resilience_summary(
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    patterns = {
        "failure": re.compile(
            r"(?<![A-Za-z0-9:])(?:fail(?:ure|ed)?|abort|exit|timeout)"
            r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "retry": re.compile(
            r"(?<![A-Za-z0-9:])(?:retry|requeue)(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "restart": re.compile(
            r"(?<![A-Za-z0-9:])(?:restart|recover|rejoin)(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "communicator_change": re.compile(
            r"(?<![A-Za-z0-9:])(?:communicator|shrink|split|destroy)"
            r"(?![A-Za-z0-9])"
            r"|(?<![A-Za-z0-9:])(?:init(?!_)|init_(?:communicator|process_group))"
            r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
    }
    state_events = []
    counts = {key: 0 for key in patterns}
    generations = set()
    for event in events:
        name = str(event["name"])
        generation = event.get("generation")
        if isinstance(generation, int):
            generations.add(generation)
        kinds = [
            kind for kind, pattern in patterns.items() if pattern.search(name)
        ]
        if kinds:
            for kind in kinds:
                counts[kind] += 1
            state_events.append(
                {
                    "start_us": event["start_us"],
                    "rank": event["rank"],
                    "name": name,
                    "kinds": kinds,
                    "generation": generation,
                }
            )
    state_events.sort(key=lambda item: (float(item["start_us"]), item["rank"]))
    return {
        **{f"{key}_count": value for key, value in counts.items()},
        "generations": sorted(generations),
        "events": state_events,
        "elastic_restart_observed": counts["restart"] > 0 or len(generations) > 1,
    }


def _memory_timeline(
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    samples = [
        {
            "start_us": event["start_us"],
            "rank": event["rank"],
            "name": event["name"],
            "allocated_bytes": event.get("allocated_bytes"),
            "reserved_bytes": event.get("reserved_bytes"),
            "virtual_smi_process_memory_bytes": (
                event.get("reserved_bytes")
                if event.get("reserved_bytes") is not None
                else event.get("allocated_bytes")
            ),
        }
        for event in events
        if event.get("allocated_bytes") is not None
        or event.get("reserved_bytes") is not None
    ]
    return {
        "unit": "bytes",
        "sample_count": len(samples),
        "peak_allocated_bytes": max(
            [
                int(item["allocated_bytes"])
                for item in samples
                if item["allocated_bytes"] is not None
            ],
            default=0,
        ),
        "peak_reserved_bytes": max(
            [
                int(item["reserved_bytes"])
                for item in samples
                if item["reserved_bytes"] is not None
            ],
            default=0,
        ),
        "samples": sorted(
            samples,
            key=lambda item: (float(item["start_us"]), item["rank"]),
        ),
    }


def _intervals(
    events: Sequence[Mapping[str, Any]],
    category: str,
) -> list[tuple[float, float]]:
    return [
        (
            float(item["start_us"]),
            float(item["start_us"]) + float(item["duration_us"]),
        )
        for item in events
        if item["category"] == category and float(item["duration_us"]) > 0
    ]


def _interval_union_length(
    intervals: Sequence[tuple[float, float]],
) -> float:
    return sum((end - start for start, end in _merge_intervals(intervals)), 0.0)


def _interval_intersection_length(
    left: Sequence[tuple[float, float]],
    right: Sequence[tuple[float, float]],
) -> float:
    left_merged = _merge_intervals(left)
    right_merged = _merge_intervals(right)
    i = j = 0
    total = 0.0
    while i < len(left_merged) and j < len(right_merged):
        start = max(left_merged[i][0], right_merged[j][0])
        end = min(left_merged[i][1], right_merged[j][1])
        if end > start:
            total += end - start
        if left_merged[i][1] <= right_merged[j][1]:
            i += 1
        else:
            j += 1
    return total


def _merge_intervals(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _event_category(
    name: str,
    category: str,
    args: Mapping[str, Any],
) -> str:
    cat_lower = category.strip().lower()
    if cat_lower in _HOST_CATEGORIES:
        return "host"
    haystack = f"{name} {category}".lower()
    if any(
        token in haystack
        for token in (
            "nccl",
            "allreduce",
            "all_reduce",
            "allgather",
            "all_gather",
            "reduce_scatter",
            "reducescatter",
            "alltoall",
            "all_to_all",
            "broadcast",
            "send",
            "recv",
            "communication",
        )
    ):
        return "communication"
    if _HOST_LAUNCH_RE.search(name):
        return "host"
    if _EVENT_RECORD_RE.search(name):
        return "wait"
    if any(token in haystack for token in ("wait", "barrier", "idle")):
        return "wait"
    if any(token in haystack for token in ("memory", "alloc", "free")):
        return "memory"
    if args.get("bytes") and (
        args.get("src_rank") is not None or args.get("dst_rank") is not None
    ):
        return "communication"
    return "compute"


def _detect_sync_kind(name: str) -> str | None:
    if _EVENT_RECORD_RE.search(name):
        return "event_record"
    if _STREAM_WAIT_RE.search(name):
        return "stream_wait"
    return None


def _resolve_event_stream(
    *,
    explicit_stream: str | None,
    category: str,
    thread: str,
) -> str:
    if category == "host":
        return f"host:{thread}" if thread else "host:main"
    if explicit_stream is not None:
        return explicit_stream
    if thread:
        return thread
    if category == "communication":
        return "comm"
    return "default"


def _detect_collective_op(name: str, explicit_op: Any = None) -> str | None:
    for candidate in (explicit_op, name):
        if not candidate:
            continue
        text = str(candidate)
        for op_name, pattern in _COLLECTIVE_PATTERNS:
            if pattern.search(text):
                return op_name
    return None


def _optional_id_str(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text if text else None


def _extract_record_event_id(
    args: Mapping[str, Any],
    raw: Mapping[str, Any],
    sync_kind: str | None,
) -> str | None:
    explicit = _optional_id_str(
        args.get("record_event_id", raw.get("record_event_id"))
    )
    if explicit is not None:
        return explicit
    if sync_kind == "stream_wait":
        return None
    for key in ("event_id", "event", "cuda_event"):
        value = _optional_id_str(args.get(key, raw.get(key)))
        if value is not None:
            return value
    return None


def _extract_wait_event_ids(
    args: Mapping[str, Any],
    raw: Mapping[str, Any],
    sync_kind: str | None,
) -> list[str]:
    found: list[str] = []
    for key in ("wait_event_id", "wait_event_ids", "wait_events"):
        val = args.get(key, raw.get(key))
        if isinstance(val, (list, tuple)):
            for item in val:
                parsed = _optional_id_str(item)
                if parsed is not None and parsed not in found:
                    found.append(parsed)
        else:
            parsed = _optional_id_str(val)
            if parsed is not None and parsed not in found:
                found.append(parsed)
    if sync_kind == "stream_wait":
        for key in ("event_id", "event", "cuda_event"):
            parsed = _optional_id_str(args.get(key, raw.get(key)))
            if parsed is not None and parsed not in found:
                found.append(parsed)
    return found


def _extract_rank_list(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)):
        return None
    ranks = [
        parsed
        for parsed in (_optional_int(item) for item in value)
        if parsed is not None and parsed >= 0
    ]
    return sorted(set(ranks)) if ranks else None


def _extract_gemm_dims(
    args: Mapping[str, Any],
    raw: Mapping[str, Any],
) -> dict[str, int] | None:
    m = _optional_int(args.get("m", raw.get("m")))
    n = _optional_int(args.get("n", raw.get("n")))
    k = _optional_int(args.get("k", raw.get("k")))
    batch = _optional_int(args.get("batch", raw.get("batch"))) or 1
    if m and n and k and m > 0 and n > 0 and k > 0 and batch > 0:
        return {"m": m, "n": n, "k": k, "batch": batch}

    input_dims = args.get("Input Dims", raw.get("Input Dims"))
    if isinstance(input_dims, (list, tuple)) and len(input_dims) >= 2:
        first, second = input_dims[0], input_dims[1]
        if (
            isinstance(first, (list, tuple))
            and isinstance(second, (list, tuple))
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in first)
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in second)
        ):
            if len(first) == 2 and len(second) == 2:
                if first[1] == second[0]:
                    return {"m": first[0], "n": second[1], "k": first[1], "batch": 1}
                if first[1] == second[1]:
                    return {"m": first[0], "n": second[0], "k": first[1], "batch": 1}
            elif len(first) == 3 and len(second) == 3 and first[0] == second[0]:
                if first[2] == second[1]:
                    return {
                        "m": first[1],
                        "n": second[2],
                        "k": first[2],
                        "batch": first[0],
                    }
    return None


def _event_rank(
    event: Mapping[str, Any],
    args: Mapping[str, Any],
) -> int:
    for value in (
        args.get("rank"),
        event.get("rank"),
        event.get("pid"),
    ):
        parsed = _optional_int(value)
        if parsed is not None:
            return parsed
    return 0


def _event_bytes(args: Mapping[str, Any]) -> int:
    for key in (
        "bytes",
        "payload_bytes",
        "message_size",
        "Input size",
    ):
        value = args.get(key)
        parsed = _optional_int(value)
        if parsed is not None:
            return max(0, parsed)
    return 0


def _event_links(args: Mapping[str, Any]) -> dict[str, Any]:
    links = args.get("links")
    return {
        "links": (
            [str(value) for value in links]
            if isinstance(links, list)
            else []
        )
    }


def _shape(value: Any) -> list[int] | None:
    if isinstance(value, (list, tuple)) and all(
        isinstance(item, int) and not isinstance(item, bool) and item >= 0
        for item in value
    ):
        return [int(item) for item in value]
    return None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _number(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


# ---------------------------------------------------------------------------
# Cross-hardware "What-If" projection: DAG construction, retiming,
# critical-path rescheduling, contention adjustment, and Perfetto export.
# ---------------------------------------------------------------------------


def _resolve_topology(
    topology: Topology | Mapping[str, Any] | str | Path | None,
) -> Topology | None:
    if topology is None or isinstance(topology, Topology):
        return topology
    if isinstance(topology, Mapping):
        return Topology.from_mapping(topology)
    return Topology.from_mapping(load_mapping(topology))


def _resolve_microbench(
    microbench: Mapping[str, Any] | str | Path | None,
) -> dict[str, Any] | None:
    if microbench is None:
        return None
    if isinstance(microbench, Mapping):
        return validate_microbench_profile(microbench)
    return load_microbench_profile(microbench)


def _is_reachable(
    succs: Sequence[set[int]],
    start: int,
    target: int,
) -> bool:
    if start == target:
        return True
    visited: set[int] = {start}
    queue: deque[int] = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in succs[node]:
            if nxt == target:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def build_dependency_graph(
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a cycle-free scheduling dependency DAG from normalized trace events.

    Extracts four scheduling dependency classes:
    1. Per-(rank, stream) sequential order (FIFO GPU streams and non-nested host calls).
    2. Host-to-device launch dependencies via ``correlation`` ID.
    3. Cross-stream ``cudaEventRecord`` -> ``cudaStreamWaitEvent`` (or
       ``event_id`` / ``record_event_id`` -> ``wait_event_id``) dependencies.
    4. Cross-rank collective barrier synchronization groups matched by
       ``collective_id`` or ``(collective_op, group_ranks, sequence_index)``.
    """

    count = len(events)
    preds: list[set[int]] = [set() for _ in range(count)]
    succs: list[set[int]] = [set() for _ in range(count)]
    edge_types: dict[tuple[int, int], str] = {}
    warnings: list[str] = []

    def add_edge(u: int, v: int, kind: str, *, check_cycle: bool = True) -> bool:
        if u == v:
            return False
        if u in preds[v]:
            return False
        if check_cycle and _is_reachable(succs, v, u):
            warnings.append(
                f"Skipped cyclic {kind} dependency from event {u} ({events[u]['name']!r}) "
                f"to event {v} ({events[v]['name']!r})."
            )
            return False
        preds[v].add(u)
        succs[u].add(v)
        edge_types[(u, v)] = kind
        return True

    # 1. Per-(rank, stream) sequential order
    gpu_streams: dict[tuple[int, str], list[int]] = defaultdict(list)
    host_threads: dict[tuple[int, str], list[int]] = defaultdict(list)
    for idx, event in enumerate(events):
        if event.get("memory_instant"):
            continue
        if event["category"] == "host":
            host_threads[(int(event["rank"]), str(event["stream"]))].append(idx)
        else:
            gpu_streams[(int(event["rank"]), str(event["stream"]))].append(idx)

    def _gpu_sort_key(idx: int) -> tuple[float, int, int]:
        ev = events[idx]
        sk = ev.get("sync_kind")
        prio = 0 if sk == "event_record" else 1 if sk == "stream_wait" else 2
        return (float(ev["start_us"]), prio, int(ev.get("index", idx)))

    for stream_nodes in gpu_streams.values():
        stream_nodes.sort(key=_gpu_sort_key)
        for prev_idx, curr_idx in zip(stream_nodes, stream_nodes[1:]):
            add_edge(prev_idx, curr_idx, "stream_order", check_cycle=False)

    for thread_nodes in host_threads.values():
        thread_nodes.sort(
            key=lambda i: (
                float(events[i]["start_us"]),
                -(float(events[i]["start_us"]) + float(events[i]["duration_us"])),
                int(events[i].get("index", i)),
            )
        )
        completed_end_nodes: list[tuple[float, int]] = []
        for curr_idx in thread_nodes:
            curr_start = float(events[curr_idx]["start_us"])
            curr_end = curr_start + float(events[curr_idx]["duration_us"])
            # Link from the latest non-overlapping predecessor on this host thread
            best_pred: int | None = None
            best_end = -math.inf
            for prev_end, prev_idx in completed_end_nodes:
                if prev_end <= curr_start + 1e-6 and prev_end >= best_end:
                    best_end = prev_end
                    best_pred = prev_idx
            if best_pred is not None:
                add_edge(best_pred, curr_idx, "stream_order", check_cycle=False)
            completed_end_nodes.append((curr_end, curr_idx))

    # 2. Host-to-device launch dependency via correlation ID
    corr_groups: dict[tuple[int, str], list[int]] = defaultdict(list)
    for idx, event in enumerate(events):
        corr = event.get("correlation")
        if corr is not None:
            corr_groups[(int(event["rank"]), str(corr))].append(idx)

    gpu_launch_host: dict[int, int] = {}
    for nodes in corr_groups.values():
        host_nodes = [i for i in nodes if events[i]["category"] == "host"]
        dev_nodes = [
            i
            for i in nodes
            if events[i]["category"] != "host" and not events[i].get("memory_instant")
        ]
        if not host_nodes or not dev_nodes:
            continue
        host_nodes.sort(
            key=lambda i: (
                float(events[i]["start_us"]) + float(events[i]["duration_us"]),
                i,
            )
        )
        primary_host = host_nodes[-1]
        for h_idx in host_nodes:
            for d_idx in dev_nodes:
                add_edge(h_idx, d_idx, "host_launch")
        for d_idx in dev_nodes:
            gpu_launch_host[d_idx] = primary_host

    # 3. Cross-stream cudaEventRecord -> cudaStreamWaitEvent (or event_id / wait_event_id)
    recorded_events: dict[tuple[int, str], list[tuple[float, int]]] = defaultdict(list)
    for idx, event in enumerate(events):
        rec_id = event.get("record_event_id")
        if rec_id is None:
            continue
        rank = int(event["rank"])
        if event["category"] == "host" and event.get("sync_kind") == "event_record":
            target_stream = event.get("target_stream")
            resolved_node = idx
            if target_stream is not None:
                candidates = gpu_streams.get((rank, str(target_stream)), [])
                rec_ts = float(event["start_us"])
                matched: list[int] = []
                for g_idx in candidates:
                    h_idx = gpu_launch_host.get(g_idx)
                    if h_idx is not None:
                        if float(events[h_idx]["start_us"]) <= rec_ts + 1e-6:
                            matched.append(g_idx)
                    elif float(events[g_idx]["start_us"]) <= rec_ts + 1e-6:
                        matched.append(g_idx)
                if matched:
                    resolved_node = matched[-1]
            end_ts = float(events[resolved_node]["start_us"]) + float(
                events[resolved_node]["duration_us"]
            )
            recorded_events[(rank, str(rec_id))].append((end_ts, resolved_node))
        else:
            end_ts = float(event["start_us"]) + float(event["duration_us"])
            recorded_events[(rank, str(rec_id))].append((end_ts, idx))

    for rec_list in recorded_events.values():
        rec_list.sort(key=lambda item: (item[0], item[1]))

    for idx, event in enumerate(events):
        wait_ids = event.get("wait_event_ids") or []
        if not wait_ids:
            continue
        rank = int(event["rank"])
        ev_start = float(event["start_us"])
        for eid in wait_ids:
            rec_list = recorded_events.get((rank, str(eid)))
            if not rec_list:
                continue
            # Prefer latest record at or before wait timestamp, else latest record
            rec_node: int | None = None
            for rec_ts, candidate in rec_list:
                if candidate != idx and rec_ts <= ev_start + 1e-6:
                    rec_node = candidate
            if rec_node is None:
                for _rec_ts, candidate in reversed(rec_list):
                    if candidate != idx:
                        rec_node = candidate
                        break
            if rec_node is None:
                continue
            if event["category"] == "host" and event.get("sync_kind") == "stream_wait":
                target_stream = event.get("target_stream")
                if target_stream is not None:
                    candidates = gpu_streams.get((rank, str(target_stream)), [])
                    target_gpu: int | None = None
                    for g_idx in candidates:
                        h_idx = gpu_launch_host.get(g_idx)
                        if h_idx is not None:
                            if float(events[h_idx]["start_us"]) >= ev_start - 1e-6:
                                target_gpu = g_idx
                                break
                        elif float(events[g_idx]["start_us"]) >= max(
                            ev_start, float(events[rec_node]["start_us"])
                        ) - 1e-6:
                            target_gpu = g_idx
                            break
                    if target_gpu is not None:
                        add_edge(rec_node, target_gpu, "cuda_event")
                        continue
            add_edge(rec_node, idx, "cuda_event")

    # 4. Cross-rank collective barrier synchronization groups
    raw_coll_groups: dict[str, list[int]] = defaultdict(list)
    # Process events in per-rank chronological order for sequence-index matching
    comm_by_rank: dict[int, list[int]] = defaultdict(list)
    for idx, event in enumerate(events):
        if event["category"] == "communication" and event.get("collective_op"):
            comm_by_rank[int(event["rank"])].append(idx)

    for rank, rank_nodes in comm_by_rank.items():
        rank_nodes.sort(
            key=lambda i: (float(events[i]["start_us"]), int(events[i].get("index", i)))
        )
        seq_counter: dict[tuple[str, tuple[int, ...] | None], int] = defaultdict(int)
        for idx in rank_nodes:
            ev = events[idx]
            explicit_cid = ev.get("collective_id")
            if explicit_cid is not None:
                group_key = f"id:{explicit_cid}"
            else:
                op = str(ev["collective_op"])
                ranks_list = ev.get("collective_ranks")
                ranks_key = tuple(ranks_list) if ranks_list else None
                seq_idx = seq_counter[(op, ranks_key)]
                seq_counter[(op, ranks_key)] = seq_idx + 1
                group_key = f"seq:{op}:{ranks_key}:{seq_idx}"
            raw_coll_groups[group_key].append(idx)

    collective_groups: dict[str, list[int]] = {}
    node_to_group: dict[int, str] = {}
    for group_key, members in raw_coll_groups.items():
        distinct_ranks = {int(events[i]["rank"]) for i in members}
        if len(distinct_ranks) < 2:
            continue
        # Guard against cross-rank collective cycles before accepting group
        if _group_would_cycle(members, preds, succs, node_to_group, collective_groups):
            warnings.append(
                f"Skipped collective barrier group {group_key!r} because it would create a cycle."
            )
            continue
        ordered_members = sorted(members, key=lambda i: (int(events[i]["rank"]), i))
        collective_groups[group_key] = ordered_members
        for m_idx in ordered_members:
            node_to_group[m_idx] = group_key

    edge_kind_counts: dict[str, int] = {
        "stream_order": 0,
        "host_launch": 0,
        "cuda_event": 0,
        "collective_barrier": 0,
    }
    for kind in edge_types.values():
        edge_kind_counts[kind] = edge_kind_counts.get(kind, 0) + 1
    # Count cross-rank collective barrier edges (each member synchronizes with peers)
    for members in collective_groups.values():
        edge_kind_counts["collective_barrier"] += len(members)

    return {
        "node_count": count,
        "preds": preds,
        "succs": succs,
        "edge_types": edge_types,
        "collective_groups": collective_groups,
        "node_to_group": node_to_group,
        "dependency_summary": {
            "stream_order": edge_kind_counts["stream_order"],
            "host_launch": edge_kind_counts["host_launch"],
            "cuda_event": edge_kind_counts["cuda_event"],
            "collective_barrier": edge_kind_counts["collective_barrier"],
            "collective_groups": len(collective_groups),
            "total_edges": sum(edge_kind_counts.values()),
        },
        "warnings": warnings,
    }


def _group_would_cycle(
    candidate_members: Sequence[int],
    preds: Sequence[set[int]],
    succs: Sequence[set[int]],
    existing_node_to_group: Mapping[int, str],
    existing_groups: Mapping[str, list[int]],
) -> bool:
    """Return True if contracting candidate_members into a collective barrier creates a cycle."""

    n = len(preds)
    temp_node_to_group = dict(existing_node_to_group)
    temp_groups = dict(existing_groups)
    sentinel = "__candidate__"
    temp_groups[sentinel] = list(candidate_members)
    for m in candidate_members:
        temp_node_to_group[m] = sentinel

    # Map each node to its super-node ID
    def super_id(idx: int) -> str:
        return temp_node_to_group.get(idx, f"n:{idx}")

    super_nodes: set[str] = {super_id(i) for i in range(n)}
    s_succs: dict[str, set[str]] = {sid: set() for sid in super_nodes}
    in_deg: dict[str, int] = {sid: 0 for sid in super_nodes}

    for u in range(n):
        su = super_id(u)
        for v in succs[u]:
            sv = super_id(v)
            if su == sv:
                # Internal edge between two nodes inside the same candidate group is a cycle
                if su == sentinel:
                    return True
                continue
            if sv not in s_succs[su]:
                s_succs[su].add(sv)
                in_deg[sv] += 1

    queue: deque[str] = deque(sid for sid, deg in in_deg.items() if deg == 0)
    visited = 0
    while queue:
        sid = queue.popleft()
        visited += 1
        for nxt in s_succs[sid]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    return visited != len(super_nodes)


def _classify_compute_event(
    event: Mapping[str, Any],
    source_hw: Mapping[str, Any] | None = None,
) -> str:
    if event["category"] == "host":
        return "host"
    if event["category"] != "compute":
        return str(event["category"])
    name = str(event["name"])
    raw_cat = str(event.get("raw_category") or "")
    if raw_cat.strip().lower() in _HOST_CATEGORIES or _HOST_LAUNCH_RE.search(name):
        return "host"
    if _ATTENTION_RE.search(name):
        if "decode" in name.lower():
            return "attention_decode"
        return "attention"
    if _GEMM_RE.search(name) or event.get("gemm_dims") is not None:
        return "gemm"
    if _MEMORY_BOUND_RE.search(name):
        return "memory_bound"
    # Fall back to operator profile arithmetic intensity if available
    op_profile = event.get("operator_profile")
    if isinstance(op_profile, Mapping):
        flops = float(op_profile.get("flops") or 0)
        mem_bytes = float(op_profile.get("memory_bytes") or 0)
        if flops > 0 and mem_bytes > 0 and source_hw is not None:
            ridge = float(source_hw.get("ridge_point_flops_per_byte") or 10.0)
            return "gemm" if (flops / mem_bytes) >= ridge else "memory_bound"
        if mem_bytes > 0 and flops == 0:
            return "memory_bound"
    return "compute_generic"


def _resolve_precision_key(
    event_dtype: Any,
    requested_precision: str | None,
    src_hw: Mapping[str, Any],
    dst_hw: Mapping[str, Any],
) -> tuple[str, str | None]:
    src_peaks = src_hw["peak_throughput"]
    dst_peaks = dst_hw["peak_throughput"]

    def _first_common(candidates: Sequence[str]) -> str | None:
        for key in candidates:
            if key in src_peaks and key in dst_peaks:
                return key
        return None

    if requested_precision is not None:
        cleaned = str(requested_precision).strip().lower()
        candidates: list[str] = []
        if cleaned in COMPUTE_PRECISIONS:
            candidates.append(cleaned)
        if cleaned in _DTYPE_TO_PRECISION_CANDIDATES:
            for item in _DTYPE_TO_PRECISION_CANDIDATES[cleaned]:
                if item not in candidates:
                    candidates.append(item)
        matched = _first_common(candidates)
        if matched is not None:
            return matched, None
        fallback = _first_common(("fp32",))
        if fallback is not None:
            return (
                fallback,
                f"Precision {requested_precision!r} unavailable on both profiles; fell back to 'fp32'.",
            )
        raise TraceReplayError(
            f"profiles {src_hw['profile_id']!r} and {dst_hw['profile_id']!r} share no throughput key for {requested_precision!r}"
        )

    # Auto precision from event dtype, defaulting to tensor_bf16 -> tensor_fp16 -> fp32
    if event_dtype is not None:
        dtype_key = str(event_dtype).strip().lower()
        dtype_candidates = _DTYPE_TO_PRECISION_CANDIDATES.get(dtype_key, ())
        matched = _first_common(dtype_candidates)
        if matched is not None:
            return matched, None
    matched = _first_common(("tensor_bf16", "tensor_fp16", "fp32"))
    if matched is not None:
        return matched, None
    raise TraceReplayError(
        f"profiles {src_hw['profile_id']!r} and {dst_hw['profile_id']!r} share no usable compute precision"
    )


def _resolve_microbench_dtype(
    event_dtype: Any,
    requested_precision: str | None,
    src_mb: Mapping[str, Any],
    dst_mb: Mapping[str, Any],
) -> str:
    src_grid = src_mb.get("gemm_efficiency_grid", {})
    dst_grid = dst_mb.get("gemm_efficiency_grid", {})

    candidates: list[str] = []
    if requested_precision is not None:
        cleaned = str(requested_precision).strip().lower()
        mapped = _PRECISION_TO_MICROBENCH_DTYPE.get(cleaned, cleaned)
        candidates.append(mapped)
    elif event_dtype is not None:
        cleaned = str(event_dtype).strip().lower()
        aliases = {
            "bfloat16": "bf16",
            "float16": "fp16",
            "half": "fp16",
            "float32": "fp32",
            "float": "fp32",
            "float8": "fp8",
            "float8_e4m3fn": "fp8",
            "float8_e5m2": "fp8",
        }
        candidates.append(aliases.get(cleaned, cleaned))
    for fallback in ("bf16", "fp16", "fp32", "fp8"):
        if fallback not in candidates:
            candidates.append(fallback)
    for cand in candidates:
        if cand in src_grid and cand in dst_grid:
            return cand
    return candidates[0] if candidates else "bf16"


def _microbench_pair_reliability(
    src_mb: Mapping[str, Any],
    dst_mb: Mapping[str, Any],
    *,
    extrapolated: bool = False,
) -> str:
    if extrapolated:
        return "Modeled (extrapolated)"
    src_mode = src_mb["provenance"]["calibration_mode"]
    dst_mode = dst_mb["provenance"]["calibration_mode"]
    if src_mode == "measured_cuda" and dst_mode == "measured_cuda":
        return "Calibrated (microbench)"
    return "Modeled (synthetic_profile_baseline)"


def _representative_gemm_shape(
    src_mb: Mapping[str, Any],
    dst_mb: Mapping[str, Any],
    dtype: str,
) -> tuple[int, int, int]:
    src_pts = src_mb.get("gemm_efficiency_grid", {}).get(dtype, [])
    dst_pts = dst_mb.get("gemm_efficiency_grid", {}).get(dtype, [])
    src_shapes = {(int(p["m"]), int(p["n"]), int(p["k"])) for p in src_pts}
    dst_shapes = {(int(p["m"]), int(p["n"]), int(p["k"])) for p in dst_pts}
    common = sorted(src_shapes & dst_shapes, key=lambda s: s[0] * s[1] * s[2])
    if common:
        return common[len(common) // 2]
    if src_pts:
        ordered = sorted(
            ((int(p["m"]), int(p["n"]), int(p["k"])) for p in src_pts),
            key=lambda s: s[0] * s[1] * s[2],
        )
        return ordered[len(ordered) // 2]
    return (2048, 4096, 4096)


def _event_transfer_bytes(event: Mapping[str, Any], dtype: str) -> int | None:
    if int(event.get("bytes") or 0) > 0:
        return int(event["bytes"])
    op_profile = event.get("operator_profile")
    if isinstance(op_profile, Mapping) and int(op_profile.get("memory_bytes") or 0) > 0:
        return int(op_profile["memory_bytes"])
    elem_bytes = DTYPE_ELEMENT_BYTES.get(dtype, 2.0)
    numel = event.get("numel")
    if isinstance(numel, int) and numel > 0:
        return max(1, int(math.ceil(numel * elem_bytes * 2.0)))
    shape = event.get("shape")
    if isinstance(shape, list) and shape and all(v > 0 for v in shape):
        return max(1, int(math.ceil(math.prod(shape) * elem_bytes * 2.0)))
    return None


def _retime_compute_microbench(
    event: Mapping[str, Any],
    *,
    compute_class: str,
    src_profile_id: str,
    dst_profile_id: str,
    src_hw: Mapping[str, Any],
    dst_hw: Mapping[str, Any],
    src_mb: Mapping[str, Any],
    dst_mb: Mapping[str, Any],
    requested_precision: str | None,
) -> tuple[float, str, str, list[str]]:
    """Return ``(scale_factor, method, reliability, warnings)`` using both microbenches."""

    warnings: list[str] = []
    dtype = _resolve_microbench_dtype(
        event.get("dtype"), requested_precision, src_mb, dst_mb
    )

    if compute_class in {"gemm", "compute_generic"}:
        dims = event.get("gemm_dims")
        if isinstance(dims, Mapping):
            m, n, k, batch = (
                int(dims["m"]),
                int(dims["n"]),
                int(dims["k"]),
                int(dims.get("batch", 1)),
            )
        else:
            m, n, k = _representative_gemm_shape(src_mb, dst_mb, dtype)
            batch = 1
        src_est = estimate_gemm_op(
            src_profile_id,
            m=m,
            n=n,
            k=k,
            batch=batch,
            dtype=dtype,
            microbench=src_mb,
        )
        dst_est = estimate_gemm_op(
            dst_profile_id,
            m=m,
            n=n,
            k=k,
            batch=batch,
            dtype=dtype,
            microbench=dst_mb,
        )
        src_us = float(src_est["estimated_time_us"])
        dst_us = float(dst_est["estimated_time_us"])
        scale = dst_us / src_us if src_us > 0 else 1.0
        extrap = bool(src_est.get("extrapolated")) or bool(dst_est.get("extrapolated"))
        rel = _microbench_pair_reliability(src_mb, dst_mb, extrapolated=extrap)
        return scale, "microbench_gemm", rel, warnings

    if compute_class == "attention":
        attn_key = f"sdpa_prefill_{dtype}"
        src_attn = src_mb.get("attention_efficiency", {}).get(attn_key)
        dst_attn = dst_mb.get("attention_efficiency", {}).get(attn_key)
        prec_key, prec_warn = _resolve_precision_key(
            dtype, requested_precision, src_hw, dst_hw
        )
        if prec_warn:
            warnings.append(prec_warn)
        src_peak = float(src_hw["peak_throughput"][prec_key]["operations_per_second"])
        dst_peak = float(dst_hw["peak_throughput"][prec_key]["operations_per_second"])
        if src_attn and dst_attn and "compute_efficiency" in src_attn and "compute_efficiency" in dst_attn:
            src_eff = src_peak * float(src_attn["compute_efficiency"])
            dst_eff = dst_peak * float(dst_attn["compute_efficiency"])
            scale = src_eff / dst_eff if dst_eff > 0 else 1.0
            rel = _microbench_pair_reliability(src_mb, dst_mb, extrapolated=False)
            return scale, "microbench_attention", rel, warnings
        # Fallback to GEMM grid ratio when attention_efficiency lacks this dtype
        m, n, k = _representative_gemm_shape(src_mb, dst_mb, dtype)
        src_est = estimate_gemm_op(src_profile_id, m=m, n=n, k=k, dtype=dtype, microbench=src_mb)
        dst_est = estimate_gemm_op(dst_profile_id, m=m, n=n, k=k, dtype=dtype, microbench=dst_mb)
        scale = float(dst_est["estimated_time_us"]) / max(1e-9, float(src_est["estimated_time_us"]))
        rel = _microbench_pair_reliability(src_mb, dst_mb, extrapolated=False)
        return scale, "microbench_gemm", rel, warnings

    if compute_class == "attention_decode":
        attn_key = f"sdpa_decode_{dtype}"
        src_attn = src_mb.get("attention_efficiency", {}).get(attn_key)
        dst_attn = dst_mb.get("attention_efficiency", {}).get(attn_key)
        transfer_bytes = _event_transfer_bytes(event, dtype) or 67_108_864
        src_bw, _, _, _ = _effective_hbm_bandwidth_bps(src_hw, transfer_bytes, microbench=src_mb)
        dst_bw, _, _, _ = _effective_hbm_bandwidth_bps(dst_hw, transfer_bytes, microbench=dst_mb)
        if src_attn and dst_attn and "bandwidth_efficiency" in src_attn and "bandwidth_efficiency" in dst_attn:
            src_eff = src_bw * float(src_attn["bandwidth_efficiency"])
            dst_eff = dst_bw * float(dst_attn["bandwidth_efficiency"])
            scale = src_eff / dst_eff if dst_eff > 0 else 1.0
            rel = _microbench_pair_reliability(src_mb, dst_mb, extrapolated=False)
            return scale, "microbench_attention_decode", rel, warnings
        scale = src_bw / dst_bw if dst_bw > 0 else 1.0
        rel = _microbench_pair_reliability(src_mb, dst_mb, extrapolated=False)
        return scale, "microbench_hbm", rel, warnings

    # memory_bound
    known_bytes = _event_transfer_bytes(event, dtype)
    if known_bytes is not None:
        in_b = max(1, known_bytes // 2)
        out_b = max(1, known_bytes - in_b)
        src_est = estimate_memory_op(
            src_profile_id,
            ops=[str(event["name"])],
            total_input_bytes=in_b,
            total_output_bytes=out_b,
            dtype=dtype,
            microbench=src_mb,
        )
        dst_est = estimate_memory_op(
            dst_profile_id,
            ops=[str(event["name"])],
            total_input_bytes=in_b,
            total_output_bytes=out_b,
            dtype=dtype,
            microbench=dst_mb,
        )
        scale = float(dst_est["estimated_time_us"]) / max(
            1e-9, float(src_est["estimated_time_us"])
        )
        extrap = bool(src_est.get("extrapolated")) or bool(dst_est.get("extrapolated"))
        rel = _microbench_pair_reliability(src_mb, dst_mb, extrapolated=extrap)
        return scale, "microbench_hbm", rel, warnings

    # Saturated HBM bandwidth ratio from microbench curve
    src_curve = src_mb["hbm_bandwidth_curve"]
    dst_curve = dst_mb["hbm_bandwidth_curve"]
    query_bytes = int(min(src_curve[-1]["bytes"], dst_curve[-1]["bytes"])) * 2
    src_bw, _, _, _ = _effective_hbm_bandwidth_bps(src_hw, query_bytes, microbench=src_mb)
    dst_bw, _, _, _ = _effective_hbm_bandwidth_bps(dst_hw, query_bytes, microbench=dst_mb)
    scale = src_bw / dst_bw if dst_bw > 0 else 1.0
    rel = _microbench_pair_reliability(src_mb, dst_mb, extrapolated=False)
    return scale, "microbench_hbm", rel, warnings


def _retime_events(
    events: Sequence[dict[str, Any]],
    dag: Mapping[str, Any],
    *,
    src_profile_id: str | None,
    dst_profile_id: str | None,
    src_hw: Mapping[str, Any] | None,
    dst_hw: Mapping[str, Any] | None,
    src_mb: Mapping[str, Any] | None,
    dst_mb: Mapping[str, Any] | None,
    target_topology: Topology | None,
    requested_precision: str | None,
    host_overhead_factor: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compute projected duration, retiming method, reliability, and routed links per event."""

    warnings: list[str] = []
    seen_warnings: set[str] = set()

    def _warn(msg: str) -> None:
        if msg not in seen_warnings:
            seen_warnings.add(msg)
            warnings.append(msg)

    collective_groups: Mapping[str, list[int]] = dag["collective_groups"]
    node_to_group: Mapping[int, str] = dag["node_to_group"]

    p2p_cache: dict[tuple[int, int, int], Mapping[str, Any]] = {}
    coll_cache: dict[tuple[str, int, int, str], Mapping[str, Any]] = {}
    mb_coll_cache: dict[tuple[str, int, int], tuple[float, str]] = {}

    results: list[dict[str, Any]] = []
    for idx, event in enumerate(events):
        orig_dur = float(event["duration_us"])
        category = str(event["category"])
        compute_class = _classify_compute_event(event, src_hw)

        if event.get("memory_instant") or category == "memory":
            results.append(
                {
                    "projected_duration_us": orig_dur,
                    "scale_factor": 1.0,
                    "method": "unchanged",
                    "reliability": "Observed (unchanged)",
                    "compute_class": compute_class,
                    "routed_links": [],
                }
            )
            continue

        if category == "host" or compute_class == "host":
            proj_dur = orig_dur * host_overhead_factor
            rel = (
                "Observed (host_unchanged)"
                if math.isclose(host_overhead_factor, 1.0, rel_tol=1e-9)
                else "Modeled (host_factor)"
            )
            results.append(
                {
                    "projected_duration_us": proj_dur,
                    "scale_factor": host_overhead_factor,
                    "method": "host_unchanged" if math.isclose(host_overhead_factor, 1.0, rel_tol=1e-9) else "host_factor",
                    "reliability": rel,
                    "compute_class": "host",
                    "routed_links": [],
                }
            )
            continue

        if category == "wait":
            results.append(
                {
                    "projected_duration_us": orig_dur,
                    "scale_factor": 1.0,
                    "method": "unchanged",
                    "reliability": "Observed (unchanged)",
                    "compute_class": "wait",
                    "routed_links": [],
                }
            )
            continue

        if category == "compute":
            if (
                src_mb is not None
                and dst_mb is not None
                and src_hw is not None
                and dst_hw is not None
                and src_profile_id is not None
                and dst_profile_id is not None
            ):
                scale, method, rel, w_list = _retime_compute_microbench(
                    event,
                    compute_class=compute_class,
                    src_profile_id=src_profile_id,
                    dst_profile_id=dst_profile_id,
                    src_hw=src_hw,
                    dst_hw=dst_hw,
                    src_mb=src_mb,
                    dst_mb=dst_mb,
                    requested_precision=requested_precision,
                )
                for w in w_list:
                    _warn(w)
                results.append(
                    {
                        "projected_duration_us": orig_dur * scale,
                        "scale_factor": scale,
                        "method": method,
                        "reliability": rel,
                        "compute_class": compute_class,
                        "routed_links": [],
                    }
                )
            elif src_hw is not None and dst_hw is not None:
                if compute_class in {"memory_bound", "attention_decode"}:
                    src_bw = float(src_hw["profile_memory_bandwidth_bytes_per_second"])
                    dst_bw = float(dst_hw["profile_memory_bandwidth_bytes_per_second"])
                    scale = src_bw / dst_bw if dst_bw > 0 else 1.0
                    method = "roofline_hbm_ratio"
                else:
                    prec_key, prec_warn = _resolve_precision_key(
                        event.get("dtype"), requested_precision, src_hw, dst_hw
                    )
                    if prec_warn:
                        _warn(prec_warn)
                    src_peak = float(src_hw["peak_throughput"][prec_key]["operations_per_second"])
                    dst_peak = float(dst_hw["peak_throughput"][prec_key]["operations_per_second"])
                    scale = src_peak / dst_peak if dst_peak > 0 else 1.0
                    method = f"roofline_compute_ratio:{prec_key}"
                results.append(
                    {
                        "projected_duration_us": orig_dur * scale,
                        "scale_factor": scale,
                        "method": method,
                        "reliability": "Modeled (roofline_ratio)",
                        "compute_class": compute_class,
                        "routed_links": [],
                    }
                )
            else:
                results.append(
                    {
                        "projected_duration_us": orig_dur,
                        "scale_factor": 1.0,
                        "method": "unchanged",
                        "reliability": "Observed (unchanged)",
                        "compute_class": compute_class,
                        "routed_links": [],
                    }
                )
            continue

        # Communication events
        if category == "communication":
            payload = int(event.get("bytes") or 0)
            coll_op = event.get("collective_op")
            group_key = node_to_group.get(idx)
            src_rank = event.get("src_rank")
            dst_rank = event.get("dst_rank")

            is_collective = coll_op is not None and (
                group_key is not None
                or src_rank is None
                or dst_rank is None
                or src_rank == dst_rank
            )
            is_p2p = (
                not is_collective
                and src_rank is not None
                and dst_rank is not None
                and src_rank != dst_rank
            )

            # 1. Target topology simulation for P2P or Collective
            if target_topology is not None and payload > 0:
                if is_p2p:
                    if (
                        src_rank in target_topology.ranks
                        and dst_rank in target_topology.ranks
                    ):
                        key = (int(src_rank), int(dst_rank), payload)
                        if key not in p2p_cache:
                            p2p_cache[key] = simulate_point_to_point(
                                target_topology,
                                src_rank=int(src_rank),
                                dst_rank=int(dst_rank),
                                payload_bytes=payload,
                            )
                        sim = p2p_cache[key]
                        proj_dur = float(sim["summary"]["estimated_time_us"])
                        path = list(sim["transfers"][0]["path"])
                        scale = proj_dur / orig_dur if orig_dur > 0 else 1.0
                        results.append(
                            {
                                "projected_duration_us": proj_dur,
                                "scale_factor": scale,
                                "method": "topology_p2p",
                                "reliability": "Modeled (topology)",
                                "compute_class": "communication",
                                "routed_links": path,
                            }
                        )
                        continue
                    else:
                        _warn(
                            f"P2P ranks ({src_rank} -> {dst_rank}) not in target_topology; keeping original duration."
                        )
                elif is_collective and coll_op is not None:
                    if group_key is not None:
                        group_members = collective_groups[group_key]
                        world_size = len({int(events[m]["rank"]) for m in group_members})
                    elif event.get("collective_ranks"):
                        world_size = len(event["collective_ranks"])
                    elif event.get("world_size") and int(event["world_size"]) >= 2:
                        world_size = int(event["world_size"])
                    else:
                        world_size = len(target_topology.ranks)
                    alg = str(event.get("algorithm") or "auto").lower()
                    if alg not in {"auto", "ring", "tree", "nvls", "hierarchical"}:
                        alg = "auto"
                    if world_size >= 2:
                        ckey = (str(coll_op), payload, world_size, alg)
                        if ckey not in coll_cache:
                            try:
                                coll_cache[ckey] = estimate_collective_op(
                                    op=str(coll_op),
                                    payload_bytes=payload,
                                    world_size=world_size,
                                    topology=target_topology,
                                    algorithm=alg,
                                )
                            except (TopologyError, ValueError) as exc:
                                _warn(f"Topology collective simulation failed for {coll_op!r}: {exc}")
                                coll_cache[ckey] = {}
                        est = coll_cache[ckey]
                        if est:
                            proj_dur = float(est["estimated_time_us"])
                            crit_links = [
                                str(item["link"])
                                for item in est.get("metrics", {}).get("critical_links", [])
                                if isinstance(item, Mapping) and "link" in item
                            ]
                            scale = proj_dur / orig_dur if orig_dur > 0 else 1.0
                            results.append(
                                {
                                    "projected_duration_us": proj_dur,
                                    "scale_factor": scale,
                                    "method": f"topology_collective:{est.get('estimation_mode', 'topology')}",
                                    "reliability": "Modeled (topology)",
                                    "compute_class": "communication",
                                    "routed_links": crit_links,
                                }
                            )
                            continue

            # 2. Microbench collective busbw curve scaling (when no target_topology re-routed it)
            if (
                src_mb is not None
                and dst_mb is not None
                and is_collective
                and coll_op is not None
                and payload > 0
                and src_mb.get("collective_busbw_curves", {}).get(coll_op)
                and dst_mb.get("collective_busbw_curves", {}).get(coll_op)
            ):
                if group_key is not None:
                    world_size = len({int(events[m]["rank"]) for m in collective_groups[group_key]})
                elif event.get("world_size") and int(event["world_size"]) >= 2:
                    world_size = int(event["world_size"])
                else:
                    world_size = 8
                mkey = (str(coll_op), payload, world_size)
                if mkey not in mb_coll_cache:
                    src_c = estimate_collective_op(
                        op=str(coll_op),
                        payload_bytes=payload,
                        world_size=world_size,
                        microbench=src_mb,
                    )
                    dst_c = estimate_collective_op(
                        op=str(coll_op),
                        payload_bytes=payload,
                        world_size=world_size,
                        microbench=dst_mb,
                    )
                    c_scale = float(dst_c["estimated_time_us"]) / max(
                        1e-9, float(src_c["estimated_time_us"])
                    )
                    extrap = bool(src_c.get("extrapolated")) or bool(dst_c.get("extrapolated"))
                    c_rel = _microbench_pair_reliability(src_mb, dst_mb, extrapolated=extrap)
                    mb_coll_cache[mkey] = (c_scale, c_rel)
                c_scale, c_rel = mb_coll_cache[mkey]
                results.append(
                    {
                        "projected_duration_us": orig_dur * c_scale,
                        "scale_factor": c_scale,
                        "method": "microbench_collective",
                        "reliability": c_rel,
                        "compute_class": "communication",
                        "routed_links": list(event.get("topology_path", event.get("links", []))),
                    }
                )
                continue

            # Unchanged communication
            results.append(
                {
                    "projected_duration_us": orig_dur,
                    "scale_factor": 1.0,
                    "method": "unchanged",
                    "reliability": "Observed (unchanged)",
                    "compute_class": "communication",
                    "routed_links": list(event.get("topology_path", event.get("links", []))),
                }
            )
            continue

        results.append(
            {
                "projected_duration_us": orig_dur,
                "scale_factor": 1.0,
                "method": "unchanged",
                "reliability": "Observed (unchanged)",
                "compute_class": compute_class,
                "routed_links": [],
            }
        )

    return results, warnings


def _reschedule_dag(
    events: Sequence[Mapping[str, Any]],
    dag: Mapping[str, Any],
    projected_durations: Sequence[float],
) -> dict[str, Any]:
    """Traverse the dependency DAG in topological order to compute projected timestamps.

    Collective synchronization groups are scheduled as barrier super-nodes so all
    participating ranks start the collective together at ``max(rank_ready_time)``.
    """

    n = len(events)
    preds: Sequence[set[int]] = dag["preds"]
    succs: Sequence[set[int]] = dag["succs"]
    collective_groups: Mapping[str, list[int]] = dag["collective_groups"]
    node_to_group: Mapping[int, str] = dag["node_to_group"]

    def super_id(idx: int) -> str:
        return node_to_group.get(idx, f"n:{idx}")

    super_members: dict[str, list[int]] = {}
    for idx in range(n):
        sid = super_id(idx)
        super_members.setdefault(sid, []).append(idx)

    s_succs: dict[str, set[str]] = {sid: set() for sid in super_members}
    in_deg: dict[str, int] = {sid: 0 for sid in super_members}
    for u in range(n):
        su = super_id(u)
        for v in succs[u]:
            sv = super_id(v)
            if su == sv:
                continue
            if sv not in s_succs[su]:
                s_succs[su].add(sv)
                in_deg[sv] += 1

    # Deterministic topological order (Kahn's algorithm)
    ready_sids = sorted(
        (sid for sid, deg in in_deg.items() if deg == 0),
        key=lambda sid: (
            min(float(events[m]["start_us"]) for m in super_members[sid]),
            min(super_members[sid]),
        ),
    )
    queue: deque[str] = deque(ready_sids)
    topo_order: list[str] = []
    while queue:
        sid = queue.popleft()
        topo_order.append(sid)
        newly_ready: list[str] = []
        for nxt in s_succs[sid]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                newly_ready.append(nxt)
        if newly_ready:
            newly_ready.sort(
                key=lambda s: (
                    min(float(events[m]["start_us"]) for m in super_members[s]),
                    min(super_members[s]),
                )
            )
            queue.extend(newly_ready)

    # Safety fallback if any unvisited super-node exists
    if len(topo_order) < len(super_members):
        remaining = [sid for sid in super_members if sid not in set(topo_order)]
        remaining.sort(
            key=lambda s: (
                min(float(events[m]["start_us"]) for m in super_members[s]),
                min(super_members[s]),
            )
        )
        topo_order.extend(remaining)

    proj_start = [0.0] * n
    proj_end = [0.0] * n
    crit_pred: list[int | None] = [None] * n
    barrier_wait = [0.0] * n

    for sid in topo_order:
        members = super_members[sid]
        if sid in collective_groups and len(members) >= 2:
            # Collective barrier: every participating rank must arrive first
            local_ready: dict[int, float] = {}
            local_best_pred: dict[int, int | None] = {}
            for m in members:
                m_preds = [p for p in preds[m] if p not in members]
                if not m_preds:
                    local_ready[m] = float(events[m]["start_us"])
                    local_best_pred[m] = None
                else:
                    best_p = max(m_preds, key=lambda p: (proj_end[p], -p))
                    local_ready[m] = proj_end[best_p]
                    local_best_pred[m] = best_p
            straggler = max(members, key=lambda m: (local_ready[m], -m))
            barrier_start = local_ready[straggler]
            straggler_pred = local_best_pred[straggler]
            for m in members:
                proj_start[m] = barrier_start
                proj_end[m] = barrier_start + float(projected_durations[m])
                barrier_wait[m] = max(0.0, barrier_start - local_ready[m])
                crit_pred[m] = straggler_pred
        else:
            u = members[0]
            u_preds = preds[u]
            if not u_preds:
                proj_start[u] = float(events[u]["start_us"])
                crit_pred[u] = None
            else:
                best_p = max(u_preds, key=lambda p: (proj_end[p], -p))
                proj_start[u] = proj_end[best_p]
                crit_pred[u] = best_p
            proj_end[u] = proj_start[u] + float(projected_durations[u])

    return {
        "projected_start_us": proj_start,
        "projected_end_us": proj_end,
        "crit_pred": crit_pred,
        "barrier_wait_us": barrier_wait,
    }


def _apply_topology_contention(
    events: Sequence[Mapping[str, Any]],
    dag: Mapping[str, Any],
    retimed: Sequence[Mapping[str, Any]],
    schedule: Mapping[str, Any],
) -> tuple[list[float], bool]:
    """Adjust projected communication durations for concurrent cross-operation link contention.

    Intra-collective contention is already accounted for by ``simulate_collective``;
    this pass models contention when *distinct* communication operations overlap in
    projected time on the same routed topology link(s).
    """

    durations = [float(item["projected_duration_us"]) for item in retimed]
    node_to_group: Mapping[int, str] = dag["node_to_group"]
    proj_start: Sequence[float] = schedule["projected_start_us"]
    proj_end: Sequence[float] = schedule["projected_end_us"]

    # Collapse members of the same collective group into a single logical comm operation
    op_intervals: dict[str, tuple[float, float, list[int], set[str]]] = {}
    for idx, event in enumerate(events):
        if event["category"] != "communication":
            continue
        links = retimed[idx].get("routed_links") or []
        if not links:
            continue
        start = float(proj_start[idx])
        end = float(proj_end[idx])
        if end <= start:
            continue
        op_id = node_to_group.get(idx, f"op:{idx}")
        if op_id not in op_intervals:
            op_intervals[op_id] = (start, end, [idx], set(links))
        else:
            prev_s, prev_e, prev_nodes, prev_links = op_intervals[op_id]
            op_intervals[op_id] = (
                min(prev_s, start),
                max(prev_e, end),
                [*prev_nodes, idx],
                prev_links | set(links),
            )

    if len(op_intervals) < 2:
        return durations, False

    # Sweep per link to compute extra serialization delay from concurrent distinct ops
    ops_by_link: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for op_id, (start, end, _nodes, links) in op_intervals.items():
        for link in links:
            ops_by_link[link].append((start, end, op_id))

    extra_delay_by_op: dict[str, float] = defaultdict(float)
    for intervals in ops_by_link.values():
        if len(intervals) < 2:
            continue
        # Collect sweep points
        points: list[tuple[float, int, str]] = []
        for s, e, op_id in intervals:
            points.append((s, 1, op_id))
            points.append((e, -1, op_id))
        points.sort(key=lambda item: (item[0], item[1]))
        active: set[str] = set()
        link_delay: dict[str, float] = defaultdict(float)
        prev_t = points[0][0]
        for t, delta, op_id in points:
            if t > prev_t and len(active) > 1:
                k = len(active)
                dt = t - prev_t
                # Under fair sharing of bandwidth by k concurrent ops, each
                # loses (k - 1) / k of the link during dt, requiring extra time.
                added = dt * (k - 1) / k
                for active_op in active:
                    link_delay[active_op] += added
            if delta == 1:
                active.add(op_id)
            else:
                active.discard(op_id)
            prev_t = t
        for op_id, delay in link_delay.items():
            if delay > extra_delay_by_op[op_id]:
                extra_delay_by_op[op_id] = delay

    if not any(delay > 1e-9 for delay in extra_delay_by_op.values()):
        return durations, False

    for op_id, delay in extra_delay_by_op.items():
        if delay <= 1e-9:
            continue
        _, _, nodes, _ = op_intervals[op_id]
        for idx in nodes:
            durations[idx] += delay
    return durations, True


def _dominant_bottleneck(breakdown: Mapping[str, float]) -> str:
    pairs = (
        ("compute", float(breakdown["compute_us"])),
        ("communication", float(breakdown["communication_us"])),
        ("host_or_wait", float(breakdown["host_or_wait_us"])),
    )
    return max(pairs, key=lambda item: item[1])[0]


def _extract_projected_critical_path(
    events: Sequence[Mapping[str, Any]],
    schedule: Mapping[str, Any],
    projected_durations: Sequence[float],
) -> tuple[list[int], dict[str, float]]:
    n = len(events)
    if n == 0:
        return [], {"compute_us": 0.0, "communication_us": 0.0, "host_or_wait_us": 0.0}

    proj_start: Sequence[float] = schedule["projected_start_us"]
    proj_end: Sequence[float] = schedule["projected_end_us"]
    crit_pred: Sequence[int | None] = schedule["crit_pred"]

    non_instant = [i for i in range(n) if not events[i].get("memory_instant")]
    candidates = non_instant if non_instant else list(range(n))
    global_start = min(proj_start[i] for i in candidates)
    end_node = max(candidates, key=lambda i: (proj_end[i], projected_durations[i], -i))

    path: list[int] = []
    visited: set[int] = set()
    cur: int | None = end_node
    while cur is not None and cur not in visited:
        visited.add(cur)
        path.append(cur)
        cur = crit_pred[cur]
    path.reverse()

    breakdown = {"compute_us": 0.0, "communication_us": 0.0, "host_or_wait_us": 0.0}
    if path:
        initial_offset = max(0.0, proj_start[path[0]] - global_start)
        breakdown["host_or_wait_us"] += initial_offset
    prev_end: float | None = None
    for idx in path:
        if prev_end is not None:
            gap = max(0.0, proj_start[idx] - prev_end)
            breakdown["host_or_wait_us"] += gap
        dur = float(projected_durations[idx])
        cat = str(events[idx]["category"])
        if cat == "compute":
            breakdown["compute_us"] += dur
        elif cat == "communication":
            breakdown["communication_us"] += dur
        else:
            breakdown["host_or_wait_us"] += dur
        prev_end = proj_end[idx]

    return path, {k: round(v, 4) for k, v in breakdown.items()}


def _extract_original_critical_path(
    events: Sequence[Mapping[str, Any]],
    dag: Mapping[str, Any],
) -> tuple[list[int], dict[str, float]]:
    n = len(events)
    if n == 0:
        return [], {"compute_us": 0.0, "communication_us": 0.0, "host_or_wait_us": 0.0}

    preds: Sequence[set[int]] = dag["preds"]
    collective_groups: Mapping[str, list[int]] = dag["collective_groups"]
    node_to_group: Mapping[int, str] = dag["node_to_group"]

    orig_start = [float(ev["start_us"]) for ev in events]
    orig_dur = [float(ev["duration_us"]) for ev in events]
    orig_end = [orig_start[i] + orig_dur[i] for i in range(n)]

    non_instant = [i for i in range(n) if not events[i].get("memory_instant")]
    candidates = non_instant if non_instant else list(range(n))
    global_start = min(orig_start[i] for i in candidates)
    end_node = max(candidates, key=lambda i: (orig_end[i], orig_dur[i], -i))

    path: list[int] = []
    visited: set[int] = set()
    cur: int | None = end_node
    while cur is not None and cur not in visited:
        visited.add(cur)
        path.append(cur)
        group_key = node_to_group.get(cur)
        if group_key is not None:
            members = set(collective_groups[group_key])
            cand_preds = [
                p
                for m in members
                for p in preds[m]
                if p not in members and p not in visited
            ]
        else:
            cand_preds = [p for p in preds[cur] if p not in visited]

        if not cand_preds:
            cur = None
            continue
        non_overlapping = [p for p in cand_preds if orig_end[p] <= orig_start[cur] + 1e-6]
        if non_overlapping:
            cur = max(non_overlapping, key=lambda p: (orig_end[p], -p))
        else:
            earlier = [p for p in cand_preds if orig_start[p] <= orig_start[cur] + 1e-6]
            cur = max(earlier, key=lambda p: (orig_end[p], -p)) if earlier else None

    path.reverse()

    breakdown = {"compute_us": 0.0, "communication_us": 0.0, "host_or_wait_us": 0.0}
    if path:
        cursor = orig_end[path[-1]]
        for idx in reversed(path):
            gap = max(0.0, cursor - orig_end[idx])
            breakdown["host_or_wait_us"] += gap
            effective_end = min(cursor, orig_end[idx])
            contrib = max(0.0, effective_end - orig_start[idx])
            cat = str(events[idx]["category"])
            if cat == "compute":
                breakdown["compute_us"] += contrib
            elif cat == "communication":
                breakdown["communication_us"] += contrib
            else:
                breakdown["host_or_wait_us"] += contrib
            cursor = min(cursor, orig_start[idx])
        breakdown["host_or_wait_us"] += max(0.0, cursor - global_start)

    return path, {k: round(v, 4) for k, v in breakdown.items()}


def _compute_exposed_comm_us(
    events: Sequence[Mapping[str, Any]],
    *,
    starts: Sequence[float],
    durations: Sequence[float],
) -> float:
    by_rank_compute: dict[int, list[tuple[float, float]]] = defaultdict(list)
    by_rank_comm: dict[int, list[tuple[float, float]]] = defaultdict(list)
    ranks: set[int] = set()
    for idx, event in enumerate(events):
        rank = int(event["rank"])
        ranks.add(rank)
        dur = float(durations[idx])
        if dur <= 0:
            continue
        interval = (float(starts[idx]), float(starts[idx]) + dur)
        if event["category"] == "compute":
            by_rank_compute[rank].append(interval)
        elif event["category"] == "communication":
            by_rank_comm[rank].append(interval)

    max_exposed = 0.0
    for rank in ranks:
        comm_intervals = by_rank_comm.get(rank, [])
        if not comm_intervals:
            continue
        comm_union = _interval_union_length(comm_intervals)
        overlap = _interval_intersection_length(
            by_rank_compute.get(rank, []),
            comm_intervals,
        )
        exposed = max(0.0, comm_union - overlap)
        if exposed > max_exposed:
            max_exposed = exposed
    return max_exposed


def _aggregate_reliability(
    retimed: Sequence[Mapping[str, Any]],
) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = defaultdict(int)
    for item in retimed:
        counts[str(item["reliability"])] += 1

    active_labels = {
        label
        for label in counts
        if label not in {"Observed (unchanged)", "Observed (host_unchanged)"}
    }
    if not active_labels:
        return "Observed (unchanged)", dict(sorted(counts.items()))
    if len(active_labels) == 1:
        return next(iter(active_labels)), dict(sorted(counts.items()))

    has_cal = "Calibrated (microbench)" in active_labels
    has_topo = "Modeled (topology)" in active_labels
    has_roof = "Modeled (roofline_ratio)" in active_labels
    has_extrap = "Modeled (extrapolated)" in active_labels
    has_synth = "Modeled (synthetic_profile_baseline)" in active_labels

    if has_cal and has_topo and not (has_roof or has_extrap or has_synth):
        return "Calibrated (microbench) + Modeled (topology)", dict(sorted(counts.items()))
    if has_roof and has_topo and not (has_cal or has_extrap):
        return "Modeled (roofline_ratio + topology)", dict(sorted(counts.items()))
    if has_synth and has_topo and not has_cal:
        return "Modeled (synthetic_profile_baseline + topology)", dict(sorted(counts.items()))
    if has_extrap:
        return "Modeled (extrapolated)", dict(sorted(counts.items()))
    return " + ".join(sorted(active_labels)), dict(sorted(counts.items()))


def _projected_rank_summaries(
    events: Sequence[Mapping[str, Any]],
    *,
    proj_start: Sequence[float],
    proj_dur: Sequence[float],
    barrier_wait: Sequence[float],
) -> list[dict[str, Any]]:
    by_rank: dict[int, list[int]] = defaultdict(list)
    for idx, event in enumerate(events):
        by_rank[int(event["rank"])].append(idx)

    summaries: list[dict[str, Any]] = []
    for rank in sorted(by_rank):
        idxs = by_rank[rank]
        start = min(proj_start[i] for i in idxs)
        end = max(proj_start[i] + proj_dur[i] for i in idxs)
        comp_iv = [
            (proj_start[i], proj_start[i] + proj_dur[i])
            for i in idxs
            if events[i]["category"] == "compute" and proj_dur[i] > 0
        ]
        comm_iv = [
            (proj_start[i], proj_start[i] + proj_dur[i])
            for i in idxs
            if events[i]["category"] == "communication" and proj_dur[i] > 0
        ]
        comp_t = _interval_union_length(comp_iv)
        comm_t = _interval_union_length(comm_iv)
        overlap = _interval_intersection_length(comp_iv, comm_iv)
        summaries.append(
            {
                "rank": rank,
                "elapsed_us": round(end - start, 4),
                "compute_time_us": round(comp_t, 4),
                "communication_time_us": round(comm_t, 4),
                "compute_communication_overlap_us": round(overlap, 4),
                "exposed_communication_us": round(max(0.0, comm_t - overlap), 4),
                "barrier_wait_us": round(sum(barrier_wait[i] for i in idxs), 4),
            }
        )
    return summaries


def _export_projected_trace(
    output_path: str | Path,
    events: Sequence[Mapping[str, Any]],
    projection_meta: Mapping[str, Any],
) -> str:
    trace_events: list[dict[str, Any]] = []
    for event in events:
        rank = int(event["rank"])
        tid = str(event.get("stream") or event.get("thread") or "0")
        args_payload: dict[str, Any] = {
            "rank": rank,
            "stream": tid,
            "category": event["category"],
            "compute_class": event.get("compute_class"),
            "original_start_us": round(float(event["start_us"]), 4),
            "original_duration_us": round(float(event["duration_us"]), 4),
            "projected_start_us": round(float(event["projected_start_us"]), 4),
            "projected_duration_us": round(float(event["projected_duration_us"]), 4),
            "duration_scale_factor": round(float(event["duration_scale_factor"]), 6),
            "retiming_method": event.get("retiming_method"),
            "reliability": event.get("retiming_reliability"),
            "on_critical_path": bool(event.get("on_projected_critical_path")),
            "barrier_wait_us": round(float(event.get("barrier_wait_us", 0.0)), 4),
        }
        if int(event.get("bytes") or 0) > 0:
            args_payload["bytes"] = int(event["bytes"])
        if event.get("collective_op"):
            args_payload["collective_op"] = event["collective_op"]
        if event.get("correlation") is not None:
            args_payload["correlation"] = event["correlation"]

        if event.get("memory_instant"):
            trace_events.append(
                {
                    "name": str(event["name"]),
                    "cat": str(event.get("raw_category") or event["category"]),
                    "ph": "i",
                    "s": "p",
                    "ts": round(float(event["projected_start_us"]), 4),
                    "pid": rank,
                    "tid": tid,
                    "args": args_payload,
                }
            )
        else:
            trace_events.append(
                {
                    "name": str(event["name"]),
                    "cat": str(event.get("raw_category") or event["category"]),
                    "ph": "X",
                    "ts": round(float(event["projected_start_us"]), 4),
                    "dur": round(float(event["projected_duration_us"]), 4),
                    "pid": rank,
                    "tid": tid,
                    "args": args_payload,
                }
            )

    payload = {
        "displayTimeUnit": "us",
        "metadata": dict(projection_meta),
        "traceEvents": trace_events,
    }
    written = write_json(output_path, payload)
    return str(written)


def _project_normalized_events(
    events: Sequence[dict[str, Any]],
    *,
    source_profile: str | None,
    target_profile: str | None,
    source_microbench: Mapping[str, Any] | str | Path | None,
    target_microbench: Mapping[str, Any] | str | Path | None,
    target_topology: Topology | None,
    compute_precision: str | None,
    emit_projected_trace: str | Path | None,
    host_overhead_factor: float,
) -> dict[str, Any]:
    if not math.isfinite(host_overhead_factor) or host_overhead_factor <= 0:
        raise TraceReplayError("host_overhead_factor must be a finite positive number")

    src_mb = _resolve_microbench(source_microbench)
    dst_mb = _resolve_microbench(target_microbench)
    if (src_mb is None) != (dst_mb is None):
        raise TraceReplayError(
            "source_microbench and target_microbench must both be provided for microbench retiming"
        )

    src_prof_id = (
        source_profile
        or (src_mb["hardware_identity"]["target_profile"] if src_mb is not None else None)
    )
    dst_prof_id = (
        target_profile
        or (dst_mb["hardware_identity"]["target_profile"] if dst_mb is not None else None)
    )
    if (src_prof_id is None) != (dst_prof_id is None):
        raise TraceReplayError(
            "source_profile and target_profile must both be provided for compute retiming"
        )

    src_hw = profile_roofline(src_prof_id) if src_prof_id is not None else None
    dst_hw = profile_roofline(dst_prof_id) if dst_prof_id is not None else None

    # 1. Dependency DAG construction
    dag = build_dependency_graph(events)
    warnings = list(dag["warnings"])

    # 2. Cross-hardware event retiming
    retimed, retime_warnings = _retime_events(
        events,
        dag,
        src_profile_id=src_prof_id,
        dst_profile_id=dst_prof_id,
        src_hw=src_hw,
        dst_hw=dst_hw,
        src_mb=src_mb,
        dst_mb=dst_mb,
        target_topology=target_topology,
        requested_precision=compute_precision,
        host_overhead_factor=host_overhead_factor,
    )
    warnings.extend(retime_warnings)
    projected_durations = [float(item["projected_duration_us"]) for item in retimed]

    # 3. Critical-path DAG rescheduling (+ topology link contention pass if applicable)
    schedule = _reschedule_dag(events, dag, projected_durations)
    contention_applied = False
    if target_topology is not None:
        adjusted_durations, contention_applied = _apply_topology_contention(
            events, dag, retimed, schedule
        )
        if contention_applied:
            projected_durations = adjusted_durations
            schedule = _reschedule_dag(events, dag, projected_durations)

    proj_start: list[float] = schedule["projected_start_us"]
    proj_end: list[float] = schedule["projected_end_us"]
    barrier_wait: list[float] = schedule["barrier_wait_us"]

    # 4. Extract original & projected critical paths
    orig_cp_indices, orig_cp_breakdown = _extract_original_critical_path(events, dag)
    proj_cp_indices, proj_cp_breakdown = _extract_projected_critical_path(
        events, schedule, projected_durations
    )
    orig_cp_set = set(orig_cp_indices)
    proj_cp_set = set(proj_cp_indices)

    # Attach projected fields onto events (preserving original start_us / duration_us)
    for idx, event in enumerate(events):
        orig_dur = float(event["duration_us"])
        p_dur = float(projected_durations[idx])
        event["projected_start_us"] = round(float(proj_start[idx]), 4)
        event["projected_duration_us"] = round(p_dur, 4)
        event["projected_end_us"] = round(float(proj_end[idx]), 4)
        event["duration_scale_factor"] = round(
            (p_dur / orig_dur) if orig_dur > 0 else float(retimed[idx]["scale_factor"]),
            6,
        )
        event["retiming_method"] = retimed[idx]["method"]
        event["retiming_reliability"] = retimed[idx]["reliability"]
        event["compute_class"] = retimed[idx]["compute_class"]
        event["barrier_wait_us"] = round(float(barrier_wait[idx]), 4)
        event["on_original_critical_path"] = idx in orig_cp_set
        event["on_projected_critical_path"] = idx in proj_cp_set

    orig_starts = [float(ev["start_us"]) for ev in events]
    orig_durs = [float(ev["duration_us"]) for ev in events]
    non_instant = [i for i in range(len(events)) if not events[i].get("memory_instant")]
    span_idxs = non_instant if non_instant else list(range(len(events)))

    orig_makespan = max(orig_starts[i] + orig_durs[i] for i in span_idxs) - min(
        orig_starts[i] for i in span_idxs
    )
    proj_makespan = max(proj_end[i] for i in span_idxs) - min(
        proj_start[i] for i in span_idxs
    )
    predicted_speedup = (
        orig_makespan / proj_makespan
        if proj_makespan > 0
        else (1.0 if orig_makespan == 0 else math.inf)
    )

    orig_bottleneck = _dominant_bottleneck(orig_cp_breakdown)
    proj_bottleneck = _dominant_bottleneck(proj_cp_breakdown)
    bottleneck_shift = (
        f"{orig_bottleneck} -> {proj_bottleneck}"
        if orig_bottleneck != proj_bottleneck
        else f"unchanged ({proj_bottleneck})"
    )

    orig_exposed_comm = _compute_exposed_comm_us(
        events, starts=orig_starts, durations=orig_durs
    )
    proj_exposed_comm = _compute_exposed_comm_us(
        events, starts=proj_start, durations=projected_durations
    )
    exposed_comm_delta = proj_exposed_comm - orig_exposed_comm

    reliability, reliability_breakdown = _aggregate_reliability(retimed)

    def _cp_event_entry(idx: int) -> dict[str, Any]:
        ev = events[idx]
        return {
            "index": ev["index"],
            "name": ev["name"],
            "rank": ev["rank"],
            "stream": ev["stream"],
            "category": ev["category"],
            "compute_class": ev["compute_class"],
            "original_start_us": round(float(ev["start_us"]), 4),
            "original_duration_us": round(float(ev["duration_us"]), 4),
            "projected_start_us": ev["projected_start_us"],
            "projected_duration_us": ev["projected_duration_us"],
            "projected_end_us": ev["projected_end_us"],
            "duration_scale_factor": ev["duration_scale_factor"],
            "barrier_wait_us": ev["barrier_wait_us"],
            "retiming_method": ev["retiming_method"],
            "reliability": ev["retiming_reliability"],
        }

    # Preserve execution order along critical path (cap at 50 entries for readability)
    cp_events = [_cp_event_entry(i) for i in proj_cp_indices[:50]]
    orig_cp_events = [_cp_event_entry(i) for i in orig_cp_indices[:50]]

    # Privacy-compliant hardware descriptors (AGENTS.md: profile_id + architecture only)
    source_meta = {
        "profile_id": src_hw["profile_id"] if src_hw is not None else None,
        "architecture": (
            str(src_hw["architecture"]).title() if src_hw is not None else None
        ),
        "microbench_mode": (
            src_mb["provenance"]["calibration_mode"] if src_mb is not None else None
        ),
    }
    target_meta = {
        "profile_id": dst_hw["profile_id"] if dst_hw is not None else None,
        "architecture": (
            str(dst_hw["architecture"]).title() if dst_hw is not None else None
        ),
        "microbench_mode": (
            dst_mb["provenance"]["calibration_mode"] if dst_mb is not None else None
        ),
        "topology_provided": target_topology is not None,
    }

    projected_trace_path: str | None = None
    if emit_projected_trace is not None:
        projected_trace_path = _export_projected_trace(
            emit_projected_trace,
            events,
            {
                "schema_version": PROJECTION_SCHEMA_VERSION,
                "source_profile": source_meta["profile_id"],
                "source_architecture": source_meta["architecture"],
                "target_profile": target_meta["profile_id"],
                "target_architecture": target_meta["architecture"],
                "reliability": reliability,
                "original_makespan_us": round(orig_makespan, 4),
                "projected_makespan_us": round(proj_makespan, 4),
                "predicted_speedup": round(predicted_speedup, 4),
                "bottleneck_shift": bottleneck_shift,
            },
        )

    return {
        "schema_version": PROJECTION_SCHEMA_VERSION,
        "source": source_meta,
        "target": target_meta,
        "compute_precision": compute_precision or "auto",
        "original_makespan_us": round(orig_makespan, 4),
        "projected_makespan_us": round(proj_makespan, 4),
        "predicted_speedup": round(predicted_speedup, 4),
        "original_critical_path_breakdown": orig_cp_breakdown,
        "projected_critical_path_breakdown": proj_cp_breakdown,
        "original_bottleneck": orig_bottleneck,
        "projected_bottleneck": proj_bottleneck,
        "bottleneck_shift": bottleneck_shift,
        "original_exposed_comm_us": round(orig_exposed_comm, 4),
        "projected_exposed_comm_us": round(proj_exposed_comm, 4),
        "exposed_comm_delta_us": round(exposed_comm_delta, 4),
        "critical_path_events": cp_events,
        "original_critical_path_events": orig_cp_events,
        "dependency_summary": dag["dependency_summary"],
        "link_contention_applied": contention_applied,
        "projected_rank_summary": _projected_rank_summaries(
            events,
            proj_start=proj_start,
            proj_dur=projected_durations,
            barrier_wait=barrier_wait,
        ),
        "reliability": reliability,
        "reliability_breakdown": reliability_breakdown,
        "projected_trace_path": projected_trace_path,
        "warnings": warnings,
    }


def _print_report(report: Mapping[str, Any]) -> None:
    summary = report["summary"]
    print("FakeGPU trace replay")
    print(f"  events: {summary['event_count']}")
    print(f"  ranks: {summary['rank_count']}")
    print(f"  elapsed: {summary['elapsed_us']:.3f} us")
    print(f"  compute: {summary['compute_time_us']:.3f} us")
    print(f"  communication: {summary['communication_time_us']:.3f} us")
    print(f"  critical rank: {summary['critical_rank']}")
    projection = report.get("projection")
    if isinstance(projection, Mapping):
        print("FakeGPU cross-hardware projection")
        print(f"  reliability: {projection['reliability']}")
        print(
            f"  makespan: {projection['original_makespan_us']:.3f} us -> "
            f"{projection['projected_makespan_us']:.3f} us "
            f"(speedup {projection['predicted_speedup']:.2f}x)"
        )
        print(f"  bottleneck shift: {projection['bottleneck_shift']}")
        print(f"  exposed comm delta: {projection['exposed_comm_delta_us']:+.3f} us")
        if projection.get("projected_trace_path"):
            print(f"  projected trace: {projection['projected_trace_path']}")


__all__ = [
    "PROJECTION_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "TraceReplayError",
    "build_dependency_graph",
    "main",
    "project_trace",
    "replay_trace",
]
