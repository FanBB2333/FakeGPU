from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from typing import Any

from ._cli import (
    add_json_path_argument,
    command_prog,
    emit_json_report,
    usage_error,
)
from .structured_io import load_mapping


SCHEMA_VERSION = "fakegpu.training_plan.v1"
SUPPORTED_FRAMEWORKS = {"auto", "deepspeed", "accelerate", "fsdp", "fsdp2"}

# DeepSpeed ZeRO defaults, in elements (runtime/zero/config.py, identical in
# DeepSpeed 0.15.3 and 0.19.8).
DEEPSPEED_REDUCE_BUCKET_ELEMENTS = 500_000_000
DEEPSPEED_ALLGATHER_BUCKET_ELEMENTS = 500_000_000
DEEPSPEED_STAGE3_PREFETCH_BUCKET_ELEMENTS = 50_000_000
DEEPSPEED_STAGE3_MAX_LIVE_PARAMETERS = 1_000_000_000
DEEPSPEED_STAGE3_MAX_REUSE_DISTANCE = 1_000_000_000
# FSDP has no bucket setting; FakeGPU budgets this many bytes per collective.
FSDP_HEURISTIC_BUCKET_BYTES = 500_000_000
_HYBRID_STRATEGIES = {"hybrid_shard", "hybrid_shard_zero2"}


class TrainingPlanError(ValueError):
    pass


def normalize_training_config(
    config: Mapping[str, Any],
    *,
    framework: str = "auto",
) -> dict[str, Any]:
    """Normalize DeepSpeed, Accelerate, FSDP, and FSDP2 settings."""

    requested = framework.strip().lower()
    if requested not in SUPPORTED_FRAMEWORKS:
        raise TrainingPlanError(
            "framework must be one of: "
            + ", ".join(sorted(SUPPORTED_FRAMEWORKS))
        )
    detected = _detect_framework(config) if requested == "auto" else requested
    if detected == "deepspeed":
        normalized = _normalize_deepspeed(config)
    elif detected == "accelerate":
        normalized = _normalize_accelerate(config)
    elif detected in {"fsdp", "fsdp2"}:
        normalized = _normalize_fsdp(config, framework=detected)
    else:
        raise TrainingPlanError(
            "could not detect DeepSpeed, Accelerate, FSDP, or FSDP2 settings"
        )
    normalized["source_framework"] = detected
    return normalized


def estimate_training_plan(
    config: Mapping[str, Any],
    *,
    parameter_bytes: int,
    activation_bytes: int,
    world_size: int | None = None,
    optimizer: str = "adamw",
    parameter_element_bytes: int = 2,
    parameter_shapes: Sequence[Sequence[int]] | None = None,
    hidden_size: int | None = None,
    simulate_allocator: bool = False,
    alloc_conf: str | None = None,
    device_memory_bytes: int | None = None,
    estimate_time: bool = False,
    profile: str | None = None,
    model_dir: str | None = None,
    model_config: Mapping[str, Any] | None = None,
    tp: int = 1,
    pp: int = 1,
    cp: int = 1,
    ep: int = 1,
    pp_schedule: str = "1f1b",
    pp_virtual_stages: int = 1,
    cp_mode: str = "ring",
    sequence_parallel: bool = False,
    async_tp_overlap: float = 0.0,
    activation_checkpointing_mode: str | None = None,
    moe_imbalance_factor: float = 1.0,
    sequence_length: int = 2048,
    micro_batch_size: int = 1,
    grad_accum_steps: int | None = None,
    microbench: Mapping[str, Any] | str | None = None,
    topology: Any | None = None,
    platform: str | None = None,
    inter_node_bandwidth_gbps: float | None = None,
    gpus_per_node: int = 8,
) -> dict[str, Any]:
    """Estimate rank-local training memory from a normalized configuration.

    The estimate separates persistent tensor storage, communication workspaces,
    phase peaks, and CPU-offloaded bytes. It intentionally exposes every
    formula so real measurements can replace individual terms.

    ``hidden_size`` resolves DeepSpeed bucket sizes set to ``"auto"`` the way
    the HF Trainer and Accelerate fill them.
    """

    for name, value in (
        ("parameter_bytes", parameter_bytes),
        ("activation_bytes", activation_bytes),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise TrainingPlanError(f"{name} must be a non-negative integer")
    if hidden_size is not None and (
        not isinstance(hidden_size, int)
        or isinstance(hidden_size, bool)
        or hidden_size <= 0
    ):
        raise TrainingPlanError("hidden_size must be a positive integer")
    if (
        not isinstance(parameter_element_bytes, int)
        or isinstance(parameter_element_bytes, bool)
        or parameter_element_bytes <= 0
    ):
        raise TrainingPlanError(
            "parameter_element_bytes must be a positive integer"
        )
    if optimizer not in {"adam", "adamw", "sgd", "sgd_momentum"}:
        raise TrainingPlanError(
            "optimizer must be adam, adamw, sgd, or sgd_momentum"
        )
    if not isinstance(simulate_allocator, bool):
        raise TrainingPlanError("simulate_allocator must be a boolean")
    if not isinstance(estimate_time, bool):
        raise TrainingPlanError("estimate_time must be a boolean")
    if alloc_conf is not None and not isinstance(alloc_conf, str):
        raise TrainingPlanError("alloc_conf must be a string")
    if device_memory_bytes is not None and (
        not isinstance(device_memory_bytes, int)
        or isinstance(device_memory_bytes, bool)
        or device_memory_bytes <= 0
    ):
        raise TrainingPlanError("device_memory_bytes must be a positive integer")

    normalized = dict(config)
    configured_world_size = int(normalized.get("world_size", 1) or 1)
    ranks = int(world_size if world_size is not None else configured_world_size)
    if ranks <= 0:
        raise TrainingPlanError("world_size must be greater than zero")

    strategy = str(normalized.get("sharding_strategy") or "replicated")
    zero_stage = int(normalized.get("zero_stage", 0) or 0)
    # full_shard reshards parameters after forward; SHARD_GRAD_OP keeps them
    # unsharded until the end of backward. Both shard them outside compute.
    full_shard = strategy in {"full_shard", "hybrid_shard"} or zero_stage >= 3
    shard_grad_op = strategy in {"shard_grad_op", "hybrid_shard_zero2"}
    shard_parameters = full_shard or shard_grad_op
    if strategy in _HYBRID_STRATEGIES:
        shard_group_size = _positive_int(
            normalized.get("shard_group_size", 1),
            "shard_group_size",
        )
        if shard_group_size > ranks:
            raise TrainingPlanError(
                "shard_group_size cannot exceed world_size"
            )
    else:
        shard_group_size = ranks
    shard_gradients = shard_parameters or zero_stage >= 2
    shard_optimizer = shard_parameters or zero_stage >= 1

    parameter_layout = None
    if parameter_shapes is not None:
        if normalized.get("framework") != "fsdp2" or strategy != "full_shard":
            raise TrainingPlanError("parameter_shapes requires fsdp2 full_shard")
        if not isinstance(parameter_shapes, (list, tuple)):
            raise TrainingPlanError("parameter_shapes must be a sequence of shapes")
        local_bytes = [0] * ranks
        total = 0
        for shape in parameter_shapes:
            if not isinstance(shape, (list, tuple)) or not shape:
                raise TrainingPlanError("each parameter shape must be nonempty")
            if any(type(d) is not int or d <= 0 for d in shape):
                raise TrainingPlanError("parameter dimensions must be positive integers")
            row_bytes = math.prod(shape[1:]) * parameter_element_bytes
            total += shape[0] * row_bytes
            chunk = _ceil_div(shape[0], ranks)
            for rank in range(ranks):
                local_bytes[rank] += max(0, min(chunk, shape[0] - rank * chunk)) * row_bytes
        if total != parameter_bytes:
            raise TrainingPlanError("parameter_shapes bytes must equal parameter_bytes")
        parameter_layout = {
            "method": "fsdp2_per_parameter_dim0_chunk",
            "parameter_bytes_by_rank": local_bytes,
            "budgeted_rank": local_bytes.index(max(local_bytes)),
            "parameter_count": len(parameter_shapes),
        }

    def partition_bytes(total):
        if parameter_layout is None:
            return _ceil_div(total, shard_group_size)
        return _ceil_div(total * max(local_bytes), parameter_bytes) if parameter_bytes else 0

    rank_parameter_storage_bytes = (
        partition_bytes(parameter_bytes)
        if shard_parameters
        else parameter_bytes
    )
    gradient_bytes = parameter_bytes
    gpu_gradient_bytes = (
        partition_bytes(gradient_bytes)
        if shard_gradients
        else gradient_bytes
    )
    mixed_precision = str(normalized.get("mixed_precision") or "no")
    master_parameter_bytes = (
        math.ceil(parameter_bytes * 4 / parameter_element_bytes)
        if mixed_precision in {"fp16", "bf16", "fp8"}
        and optimizer in {"adam", "adamw", "sgd_momentum"}
        else 0
    )
    # The optimizer steps the FP32 master copy when one exists, so its
    # moments are FP32 as well (DeepSpeed ZeRO, FSDP mixed precision, AMP).
    optimizer_state_basis_bytes = master_parameter_bytes or parameter_bytes
    if optimizer in {"adam", "adamw"}:
        optimizer_state_bytes = optimizer_state_basis_bytes * 2
    elif optimizer == "sgd_momentum":
        optimizer_state_bytes = optimizer_state_basis_bytes
    else:
        optimizer_state_bytes = 0
    rank_optimizer_state_bytes = (
        partition_bytes(optimizer_state_bytes)
        if shard_optimizer
        else optimizer_state_bytes
    )
    rank_master_parameter_bytes = (
        partition_bytes(master_parameter_bytes)
        if shard_optimizer
        else master_parameter_bytes
    )
    checkpointing = bool(normalized.get("activation_checkpointing", False))
    checkpoint_ratio = float(
        normalized.get(
            "activation_retention_factor",
            0.35 if checkpointing else 1.0,
        )
    )
    if not 0 < checkpoint_ratio <= 1:
        raise TrainingPlanError(
            "activation_retention_factor must be in (0, 1]"
        )
    retained_activation_bytes = math.ceil(
        activation_bytes * checkpoint_ratio
    )

    parameter_offload_device = str(
        normalized.get("parameter_offload_device") or "none"
    )
    optimizer_offload_device = str(
        normalized.get("optimizer_offload_device") or "none"
    )
    offload_parameters = parameter_offload_device in {"cpu", "nvme"}
    offload_optimizer = optimizer_offload_device in {"cpu", "nvme"}
    gpu_parameter_bytes = (
        0 if offload_parameters else rank_parameter_storage_bytes
    )
    cpu_offloaded_parameter_bytes = (
        rank_parameter_storage_bytes
        if parameter_offload_device == "cpu"
        else 0
    )
    cpu_offloaded_optimizer_bytes = (
        rank_optimizer_state_bytes + rank_master_parameter_bytes
        if optimizer_offload_device == "cpu"
        else 0
    )
    nvme_offloaded_parameter_bytes = (
        rank_parameter_storage_bytes
        if parameter_offload_device == "nvme"
        else 0
    )
    nvme_offloaded_optimizer_bytes = (
        rank_optimizer_state_bytes + rank_master_parameter_bytes
        if optimizer_offload_device == "nvme"
        else 0
    )
    gpu_optimizer_state_bytes = (
        0 if offload_optimizer else rank_optimizer_state_bytes
    )
    gpu_master_parameter_bytes = (
        0 if offload_optimizer else rank_master_parameter_bytes
    )

    notes: list[str] = []
    if normalized.get("framework") == "deepspeed":
        buckets = _deepspeed_buckets(
            normalized,
            zero_stage=zero_stage,
            parameter_bytes=parameter_bytes,
            element_bytes=parameter_element_bytes,
            shard_group_size=shard_group_size,
            rank_parameter_storage_bytes=rank_parameter_storage_bytes,
            offload_parameters=offload_parameters,
            offload_optimizer=offload_optimizer,
            hidden_size=hidden_size,
            notes=notes,
        )
    else:
        buckets = _fsdp_heuristic_buckets(
            normalized,
            parameter_bytes=parameter_bytes,
            element_bytes=parameter_element_bytes,
            rank_parameter_storage_bytes=rank_parameter_storage_bytes,
            full_shard=full_shard,
            shard_grad_op=shard_grad_op,
            shard_gradients=shard_gradients,
            offload_parameters=offload_parameters,
        )
    workspace = buckets["workspace_by_phase"]
    communication_workspace_bytes = max(workspace.values())
    gathered_parameter_window = buckets["gathered_parameter_window_bytes"]
    # Foreach Adam (torch's CUDA default) allocates sqrt(exp_avg_sq), one
    # moment's worth, in the moments' dtype.
    optimizer_temporary_bytes = (
        gpu_optimizer_state_bytes // 2 if optimizer in {"adam", "adamw"} else 0
    )
    deepspeed_zero = normalized.get("framework") == "deepspeed" and zero_stage >= 1
    # DeepSpeed ZeRO steps an FP32 copy of the gradient partition. Stages 1
    # and 2 free the 16-bit gradients first; stage 3 keeps its gradient
    # partition buffer from engine start.
    fp32_gradient_bytes = (
        gpu_master_parameter_bytes if deepspeed_zero else 0
    )
    persistent_gradients = deepspeed_zero and zero_stage >= 3
    forward_gradient_bytes = (
        gpu_gradient_bytes
        if persistent_gradients
        or int(normalized.get("gradient_accumulation_steps", 1) or 1) > 1
        else 0
    )
    # Optimizer state and master weights persist across iterations, so every
    # phase after the first optimizer step holds them.
    resident = {
        "optimizer_state": gpu_optimizer_state_bytes,
        "master_parameters": gpu_master_parameter_bytes,
    }
    timeline = [
        _phase(
            "model_load",
            {
                "parameters": gpu_parameter_bytes,
                "parameter_staging": (
                    gathered_parameter_window if offload_parameters else 0
                ),
            },
        ),
        _phase(
            "forward",
            {
                "parameters": gpu_parameter_bytes,
                **resident,
                "gradients": forward_gradient_bytes,
                "activations": retained_activation_bytes,
                "allgathered_parameters": gathered_parameter_window,
                "communication_workspace": workspace["forward"],
            },
        ),
        _phase(
            "backward",
            {
                "parameters": gpu_parameter_bytes,
                **resident,
                "activations": retained_activation_bytes,
                "gradients": gpu_gradient_bytes,
                "allgathered_parameters": gathered_parameter_window,
                "communication_workspace": workspace["backward"],
            },
        ),
        _phase(
            "optimizer_step",
            {
                "parameters": gpu_parameter_bytes,
                "gradients": (
                    0
                    if fp32_gradient_bytes and not persistent_gradients
                    else gpu_gradient_bytes
                ),
                "fp32_gradients": fp32_gradient_bytes,
                **resident,
                "optimizer_temporary": optimizer_temporary_bytes,
                "communication_workspace": workspace["optimizer_step"],
            },
        ),
    ]
    peak_entry = max(timeline, key=lambda phase: phase["peak_bytes"])
    peak, peak_phase = peak_entry["peak_bytes"], peak_entry["phase"]

    report = {
        "schema_version": SCHEMA_VERSION,
        "method": "configuration_aware_rank_local_storage_and_phase_model",
        "configuration": normalized,
        "inputs": {
            "parameter_bytes": parameter_bytes,
            "activation_bytes": activation_bytes,
            "parameter_element_bytes": parameter_element_bytes,
            "world_size": ranks,
            "optimizer": optimizer,
        },
        "sharding": {
            "strategy": strategy,
            "zero_stage": zero_stage,
            "shard_group_size": shard_group_size,
            "parameters_sharded": shard_parameters,
            "parameters_resharded_after_forward": full_shard,
            "gradients_sharded": shard_gradients,
            "optimizer_state_sharded": shard_optimizer,
        },
        "rank_local_storage": {
            "parameter_bytes": gpu_parameter_bytes,
            "gradient_bytes": gpu_gradient_bytes,
            "optimizer_state_bytes": gpu_optimizer_state_bytes,
            "master_parameter_bytes": gpu_master_parameter_bytes,
            "retained_activation_bytes": retained_activation_bytes,
            "communication_workspace_bytes": communication_workspace_bytes,
        },
        "cpu_offload": {
            "parameter_bytes": cpu_offloaded_parameter_bytes,
            "optimizer_and_master_parameter_bytes": (
                cpu_offloaded_optimizer_bytes
            ),
            "total_bytes": (
                cpu_offloaded_parameter_bytes
                + cpu_offloaded_optimizer_bytes
            ),
        },
        "storage_offload": {
            "parameter_device": parameter_offload_device,
            "optimizer_device": optimizer_offload_device,
            "cpu_bytes": (
                cpu_offloaded_parameter_bytes
                + cpu_offloaded_optimizer_bytes
            ),
            "nvme_bytes": (
                nvme_offloaded_parameter_bytes
                + nvme_offloaded_optimizer_bytes
            ),
        },
        "memory_timeline": {
            "unit": "bytes",
            "phases": timeline,
            "peak_phase": peak_phase,
            "peak_bytes": peak,
        },
        "estimated_rank_peak_bytes": peak,
        "communication": {
            **buckets["communication"],
            "gradient_accumulation_steps": int(
                normalized.get("gradient_accumulation_steps", 1) or 1
            ),
        },
        "unmodeled_components": [
            "cuda_context_and_loaded_modules",
            "allocator_fragmentation",
            "backend_operator_workspaces",
            "prefetch_schedule_specific_overlap",
            "fused_optimizer_temporaries",
            *buckets["unmodeled_components"],
        ],
        "notes": [
            "Gradient accumulation retains one gradient buffer; it does not multiply gradient storage by the accumulation count.",
            "Activation checkpointing uses the configured retention factor and does not predict recomputation time.",
            *buckets["notes"],
            *notes,
            "Use a matching real-GPU calibration to replace unmodeled runtime and allocator terms.",
        ],
    }
    if parameter_layout is not None:
        report["sharding"]["parameter_layout"] = parameter_layout
    if simulate_allocator:
        from ._allocator_replay import (
            build_training_lifecycle_events,
            replay_allocator_events,
            resolve_replay_capacity_bytes,
        )

        capacity_bytes, capacity_source = resolve_replay_capacity_bytes(
            int(peak),
            explicit_capacity_bytes=device_memory_bytes,
        )
        replay_result = replay_allocator_events(
            build_training_lifecycle_events(report),
            device_memory_bytes=capacity_bytes,
            alloc_conf=alloc_conf,
        )
        replay_result["capacity_source"] = capacity_source
        report["allocator_simulation"] = replay_result
    if estimate_time:
        if not profile:
            raise TrainingPlanError("estimate_time requires a target GPU profile")
        from .training_perf import (
            TrainingPerfError,
            estimate_training_step_performance,
        )

        # Resolve DP degree from world_size and 4D factors
        non_dp = tp * pp * cp
        if non_dp <= 0:
            raise TrainingPlanError("tp, pp, and cp must be positive integers")
        if ranks == 1 and non_dp > 1:
            dp_degree = 1
        elif ranks >= non_dp and ranks % non_dp == 0:
            dp_degree = ranks // non_dp
        else:
            raise TrainingPlanError(
                f"world_size ({ranks}) must be divisible by tp * pp * cp ({non_dp})"
            )

        # Map normalized framework/sharding strategy to training_perf sharding_strategy
        if normalized.get("framework") == "deepspeed":
            perf_sharding = {
                0: "replicated",
                1: "zero1",
                2: "zero2",
                3: "zero3",
            }.get(zero_stage, "replicated")
        elif strategy == "full_shard":
            perf_sharding = "fsdp_full_shard"
        elif strategy == "shard_grad_op":
            perf_sharding = "fsdp_shard_grad_op"
        elif strategy in _HYBRID_STRATEGIES:
            perf_sharding = "fsdp_hybrid_shard"
        else:
            perf_sharding = "replicated"

        perf_dtype = (
            mixed_precision
            if mixed_precision in {"bf16", "fp16", "fp8"}
            else ("fp32" if parameter_element_bytes >= 4 else "bf16")
        )
        perf_ckpt = (
            activation_checkpointing_mode
            if activation_checkpointing_mode is not None
            else ("full" if checkpointing else "none")
        )
        perf_grad_accum = (
            grad_accum_steps
            if grad_accum_steps is not None
            else int(normalized.get("gradient_accumulation_steps", 1) or 1)
        )
        perf_model_kwargs: dict[str, Any] = {}
        if model_dir is not None:
            perf_model_kwargs["model_dir"] = model_dir
        elif model_config is not None:
            perf_model_kwargs["model_config"] = model_config
        else:
            est_params = max(1, parameter_bytes // max(1, parameter_element_bytes))
            perf_model_kwargs["params_billion"] = max(0.01, est_params / 1e9)
            if hidden_size is not None:
                perf_model_kwargs["hidden_size"] = hidden_size

        try:
            report["performance"] = estimate_training_step_performance(
                profile_id=profile,
                **perf_model_kwargs,
                dp=dp_degree,
                tp=tp,
                pp=pp,
                cp=cp,
                ep=ep,
                sharding_strategy=perf_sharding,
                hybrid_shard_group_size=(
                    shard_group_size if perf_sharding == "fsdp_hybrid_shard" else None
                ),
                sequence_parallel=sequence_parallel,
                async_tp_overlap=async_tp_overlap,
                activation_checkpointing=perf_ckpt,
                pp_schedule=pp_schedule,
                pp_virtual_stages=pp_virtual_stages,
                cp_mode=cp_mode,
                moe_imbalance_factor=moe_imbalance_factor,
                micro_batch_size=micro_batch_size,
                grad_accum_steps=perf_grad_accum,
                sequence_length=sequence_length,
                dtype=perf_dtype,
                optimizer=optimizer,
                gpus_per_node=gpus_per_node,
                topology=topology,
                platform=platform,
                inter_node_bandwidth_gbps=inter_node_bandwidth_gbps,
                microbench=microbench,
            )
        except TrainingPerfError as exc:
            raise TrainingPlanError(str(exc)) from exc
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=command_prog(__name__),
        description=(
            "Normalize DeepSpeed/Accelerate/FSDP configuration and estimate "
            "rank-local memory phases."
        ),
    )
    parser.add_argument("config")
    parser.add_argument(
        "--framework",
        choices=sorted(SUPPORTED_FRAMEWORKS),
        default="auto",
    )
    parser.add_argument("--parameter-bytes", type=int, required=True)
    parser.add_argument("--activation-bytes", type=int, required=True)
    parser.add_argument("--world-size", type=int)
    parser.add_argument(
        "--optimizer",
        choices=["adam", "adamw", "sgd", "sgd_momentum"],
        default="adamw",
    )
    parser.add_argument("--parameter-element-bytes", type=int, default=2)
    parser.add_argument(
        "--parameter-shapes",
        help="JSON/TOML/YAML object with shapes: [[...], ...]; explicit FSDP2 full_shard dim-0 layout.",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        help=(
            "Model hidden size; resolves DeepSpeed bucket sizes set to auto "
            "as the HF Trainer and Accelerate do."
        ),
    )
    parser.add_argument(
        "--simulate-allocator",
        action="store_true",
        help=(
            "Replay lifecycle events through the modeled CUDACachingAllocator "
            "to estimate reserved memory and fragmentation."
        ),
    )
    parser.add_argument(
        "--alloc-conf",
        help=(
            "PYTORCH_CUDA_ALLOC_CONF settings for allocator replay "
            "(e.g. expandable_segments:True)."
        ),
    )
    parser.add_argument(
        "--estimate-time",
        action="store_true",
        help=(
            "Estimate 4D distributed training step time, overlap schedule, and "
            "MFU/HFU (requires --profile)."
        ),
    )
    parser.add_argument(
        "--profile",
        help="Target GPU profile ID for --estimate-time (e.g. a100, h100, b200).",
    )
    parser.add_argument(
        "--model-dir",
        help="Optional Hugging Face model directory for --estimate-time architecture dimensions.",
    )
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallelism degree for --estimate-time.")
    parser.add_argument("--pp", type=int, default=1, help="Pipeline parallelism degree for --estimate-time.")
    parser.add_argument("--cp", type=int, default=1, help="Context parallelism degree for --estimate-time.")
    parser.add_argument("--ep", type=int, default=1, help="MoE expert parallelism degree for --estimate-time.")
    parser.add_argument(
        "--pp-schedule",
        choices=["gpipe", "1f1b", "interleaved_1f1b", "zerobubble"],
        default="1f1b",
        help="Pipeline schedule for --estimate-time.",
    )
    parser.add_argument(
        "--pp-virtual-stages",
        type=int,
        default=1,
        help="Virtual pipeline stages for interleaved_1f1b.",
    )
    parser.add_argument(
        "--cp-mode",
        choices=["ring", "ulysses"],
        default="ring",
        help="Context parallelism communication mode for --estimate-time.",
    )
    parser.add_argument(
        "--sequence-parallel",
        action="store_true",
        help="Enable Megatron-style sequence parallelism with TP.",
    )
    parser.add_argument(
        "--async-tp-overlap",
        type=float,
        default=0.0,
        help="Async TP GEMM-comm overlap fraction in [0.0, 1.0].",
    )
    parser.add_argument(
        "--moe-imbalance-factor",
        type=float,
        default=1.0,
        help="MoE EP straggler routing skew multiplier (>= 1.0).",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=2048,
        help="Training sequence length in tokens for --estimate-time.",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=1,
        help="Per-DP-rank micro-batch size for --estimate-time.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        help="Override gradient accumulation / micro-batch count for --estimate-time.",
    )
    parser.add_argument(
        "--microbench-profile",
        help="Optional fakegpu.microbench_profile.v1 JSON path for calibrated op timing.",
    )
    parser.add_argument(
        "--topology",
        help="Optional cluster topology JSON/TOML/YAML path for --estimate-time.",
    )
    parser.add_argument(
        "--platform",
        help="Optional host platform ID for --estimate-time intra-node links.",
    )
    parser.add_argument(
        "--inter-node-bandwidth-gbps",
        type=float,
        help="Optional inter-node per-GPU bandwidth in Gbit/s per direction.",
    )
    parser.add_argument(
        "--gpus-per-node",
        type=int,
        default=8,
        help="GPUs per node for intra/inter-node placement under --estimate-time.",
    )
    add_json_path_argument(parser)
    args = parser.parse_args(argv)
    try:
        raw = load_mapping(args.config)
        normalized = normalize_training_config(
            raw,
            framework=args.framework,
        )
        shapes = None
        if args.parameter_shapes:
            layout = load_mapping(args.parameter_shapes)
            if "shapes" not in layout:
                raise TrainingPlanError("parameter-shapes input requires a shapes field")
            shapes = layout["shapes"]
            if shapes is None:
                raise TrainingPlanError("parameter-shapes input requires a sequence of shapes")
        report = estimate_training_plan(
            normalized,
            parameter_bytes=args.parameter_bytes,
            activation_bytes=args.activation_bytes,
            world_size=args.world_size,
            optimizer=args.optimizer,
            parameter_element_bytes=args.parameter_element_bytes,
            parameter_shapes=shapes,
            hidden_size=args.hidden_size,
            simulate_allocator=args.simulate_allocator,
            alloc_conf=args.alloc_conf,
            estimate_time=args.estimate_time,
            profile=args.profile,
            model_dir=args.model_dir,
            tp=args.tp,
            pp=args.pp,
            cp=args.cp,
            ep=args.ep,
            pp_schedule=args.pp_schedule,
            pp_virtual_stages=args.pp_virtual_stages,
            cp_mode=args.cp_mode,
            sequence_parallel=args.sequence_parallel,
            async_tp_overlap=args.async_tp_overlap,
            moe_imbalance_factor=args.moe_imbalance_factor,
            sequence_length=args.sequence_length,
            micro_batch_size=args.micro_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            microbench=args.microbench_profile,
            topology=args.topology,
            platform=args.platform,
            inter_node_bandwidth_gbps=args.inter_node_bandwidth_gbps,
            gpus_per_node=args.gpus_per_node,
        )
        if args.json_path:
            emit_json_report(args.json_path, report, "Training plan")
        else:
            _print_report(report)
        return 0
    except (
            OSError,
            ValueError,
            RuntimeError,
           ) as exc:
        usage_error(parser, exc)


def _detect_framework(config: Mapping[str, Any]) -> str:
    if "zero_optimization" in config or any(
        key in config for key in ("train_batch_size", "train_micro_batch_size_per_gpu")
    ):
        return "deepspeed"
    distributed_type = str(config.get("distributed_type") or "").upper()
    if distributed_type or "deepspeed_config" in config or "fsdp_config" in config:
        return "accelerate"
    strategy = str(
        config.get("sharding_strategy")
        or config.get("fsdp_sharding_strategy")
        or ""
    ).lower()
    if "fsdp2" in str(config.get("framework") or "").lower():
        return "fsdp2"
    if strategy or any(str(key).startswith("fsdp_") for key in config):
        return "fsdp"
    return ""


def _normalize_deepspeed(config: Mapping[str, Any]) -> dict[str, Any]:
    zero = config.get("zero_optimization")
    zero_config = dict(zero) if isinstance(zero, Mapping) else {}
    stage = int(zero_config.get("stage", 0) or 0)
    if stage not in {0, 1, 2, 3}:
        raise TrainingPlanError("DeepSpeed ZeRO stage must be 0, 1, 2, or 3")
    offload_param = zero_config.get("offload_param")
    offload_optimizer = zero_config.get("offload_optimizer")
    precision = _deepspeed_precision(config)
    activation_checkpointing = config.get("activation_checkpointing")
    checkpoint_config = (
        activation_checkpointing
        if isinstance(activation_checkpointing, Mapping)
        else {}
    )
    world_size = _positive_int(
        config.get("world_size", 1),
        "world_size",
    )
    return {
        "framework": "deepspeed",
        "world_size": world_size,
        "zero_stage": stage,
        "sharding_strategy": "full_shard" if stage == 3 else "replicated",
        "parameter_offload_device": _offload_device(offload_param),
        "optimizer_offload_device": _offload_device(offload_optimizer),
        "mixed_precision": precision,
        "gradient_accumulation_steps": _positive_int(
            config.get("gradient_accumulation_steps", 1),
            "gradient_accumulation_steps",
        ),
        "activation_checkpointing": _bool_value(
            checkpoint_config.get("partition_activations")
            or checkpoint_config.get("cpu_checkpointing")
            or config.get("gradient_checkpointing")
        ),
        # DeepSpeed defaults overlap_comm to True for stage 3 only and
        # contiguous_gradients to True.
        "overlap_communication": (
            stage == 3
            if zero_config.get("overlap_comm") is None
            else _bool_value(zero_config["overlap_comm"])
        ),
        "contiguous_gradients": _bool_value(
            zero_config.get("contiguous_gradients", True)
        ),
        # Element counts; "auto" is filled by the HF Trainer or Accelerate
        # from the model's hidden size.
        "reduce_bucket_elements": _bucket_elements(
            zero_config.get("reduce_bucket_size"),
            DEEPSPEED_REDUCE_BUCKET_ELEMENTS,
        ),
        "allgather_bucket_elements": _bucket_elements(
            zero_config.get("allgather_bucket_size"),
            DEEPSPEED_ALLGATHER_BUCKET_ELEMENTS,
        ),
        "stage3_prefetch_bucket_elements": _bucket_elements(
            _zero_alias(zero_config, "stage3_prefetch_bucket_size"),
            DEEPSPEED_STAGE3_PREFETCH_BUCKET_ELEMENTS,
        ),
        "stage3_max_live_parameters": _bucket_elements(
            _zero_alias(zero_config, "stage3_max_live_parameters"),
            DEEPSPEED_STAGE3_MAX_LIVE_PARAMETERS,
        ),
        "stage3_max_reuse_distance": _bucket_elements(
            _zero_alias(zero_config, "stage3_max_reuse_distance"),
            DEEPSPEED_STAGE3_MAX_REUSE_DISTANCE,
        ),
    }


def _normalize_accelerate(config: Mapping[str, Any]) -> dict[str, Any]:
    distributed_type = str(config.get("distributed_type") or "NO").upper()
    world_size = _positive_int(
        config.get("num_processes", config.get("world_size", 1)),
        "num_processes",
    )
    if distributed_type == "DEEPSPEED":
        nested = config.get("deepspeed_config")
        if not isinstance(nested, Mapping):
            nested = {}
        merged = dict(nested)
        if "zero_optimization" not in merged and "zero_stage" in merged:
            merged["zero_optimization"] = {
                "stage": _int_or_zero(merged.get("zero_stage")),
                "offload_optimizer": {
                    "device": str(
                        merged.get("offload_optimizer_device") or "none"
                    ).lower()
                },
                "offload_param": {
                    "device": str(
                        merged.get("offload_param_device") or "none"
                    ).lower()
                },
            }
        merged.setdefault("world_size", world_size)
        normalized = _normalize_deepspeed(merged)
    elif "FSDP" in distributed_type:
        nested = config.get("fsdp_config")
        if not isinstance(nested, Mapping):
            nested = {}
        merged = dict(nested)
        for key in ("shard_group_size", "fsdp_shard_group_size"):
            if key in config:
                merged.setdefault(key, config[key])
        merged.setdefault("world_size", world_size)
        # Accelerate keeps distributed_type FSDP for both versions and records
        # the version in fsdp_config.fsdp_version.
        version = str(merged.get("fsdp_version", 1)).strip()
        # num_processes counts every machine; accelerate launches
        # num_processes // num_machines per node, the HYBRID_SHARD group.
        machines = _positive_int(config.get("num_machines", 1), "num_machines")
        normalized = _normalize_fsdp(
            merged,
            framework=(
                "fsdp2"
                if "2" in distributed_type or version == "2"
                else "fsdp"
            ),
            hybrid_shard_group_size=(
                world_size // machines if world_size % machines == 0 else 1
            ),
        )
    else:
        normalized = {
            "framework": "accelerate",
            "world_size": world_size,
            "zero_stage": 0,
            "sharding_strategy": "replicated",
            "parameter_offload_device": "none",
            "optimizer_offload_device": "none",
            "gradient_accumulation_steps": 1,
            "activation_checkpointing": False,
            "overlap_communication": False,
            "reduce_bucket_bytes": 0,
            "allgather_bucket_bytes": 0,
        }
    normalized["accelerate_distributed_type"] = distributed_type
    normalized["mixed_precision"] = _normalize_precision(
        config.get("mixed_precision", normalized.get("mixed_precision", "no"))
    )
    return normalized


def _normalize_fsdp(
    config: Mapping[str, Any],
    *,
    framework: str,
    hybrid_shard_group_size: int = 1,
) -> dict[str, Any]:
    raw_strategy = config.get("sharding_strategy") or config.get(
        "fsdp_sharding_strategy"
    )
    if raw_strategy is None:
        # Accelerate writes fsdp_reshard_after_forward instead: a strategy
        # name for FSDP1 and a bool for FSDP2, where False keeps unsharded
        # parameters from forward to backward like SHARD_GRAD_OP.
        reshard = config.get(
            "reshard_after_forward",
            config.get("fsdp_reshard_after_forward"),
        )
        if reshard is None:
            raw_strategy = "FULL_SHARD"
        elif framework == "fsdp2" or isinstance(reshard, bool):
            raw_strategy = (
                "FULL_SHARD" if _bool_value(reshard) else "SHARD_GRAD_OP"
            )
        else:
            raw_strategy = reshard
    raw_strategy = str(raw_strategy).upper()
    # Digits are torch.distributed.fsdp.ShardingStrategy values.
    strategy = {
        "1": "full_shard",
        "FULL_SHARD": "full_shard",
        "2": "shard_grad_op",
        "SHARD_GRAD_OP": "shard_grad_op",
        "3": "no_shard",
        "NO_SHARD": "no_shard",
        "4": "hybrid_shard",
        "HYBRID_SHARD": "hybrid_shard",
        # SHARD_GRAD_OP within the shard group, replicated across groups.
        "5": "hybrid_shard_zero2",
        "_HYBRID_SHARD_ZERO2": "hybrid_shard_zero2",
        "HYBRID_SHARD_ZERO2": "hybrid_shard_zero2",
    }.get(raw_strategy)
    if strategy is None:
        raise TrainingPlanError(
            f"unsupported FSDP sharding strategy {raw_strategy!r}"
        )
    cpu_offload = config.get("cpu_offload")
    if isinstance(cpu_offload, Mapping):
        offload_params = _bool_value(
            cpu_offload.get("offload_params", False)
        )
    else:
        offload_params = _bool_value(
            config.get("fsdp_offload_params", cpu_offload)
        )
    checkpointing = _bool_value(
        config.get("activation_checkpointing")
        or config.get("fsdp_activation_checkpointing")
    )
    world_size = _positive_int(
        config.get("world_size", config.get("num_processes", 1)),
        "world_size",
    )
    default_shard_group_size = (
        min(hybrid_shard_group_size, world_size)
        if strategy in _HYBRID_STRATEGIES
        else world_size
    )
    shard_group_size = _positive_int(
        config.get(
            "shard_group_size",
            config.get("fsdp_shard_group_size", default_shard_group_size),
        ),
        "shard_group_size",
    )
    if shard_group_size > world_size:
        raise TrainingPlanError("shard_group_size cannot exceed world_size")
    return {
        "framework": framework,
        "world_size": world_size,
        "zero_stage": 0,
        "sharding_strategy": strategy,
        "shard_group_size": shard_group_size,
        "parameter_offload_device": "cpu" if offload_params else "none",
        "optimizer_offload_device": "none",
        "mixed_precision": _normalize_precision(
            config.get(
                "mixed_precision",
                config.get("fsdp_mixed_precision", "no"),
            )
        ),
        "gradient_accumulation_steps": _positive_int(
            config.get("gradient_accumulation_steps", 1),
            "gradient_accumulation_steps",
        ),
        "activation_checkpointing": checkpointing,
        "overlap_communication": _bool_value(
            _fsdp_backward_prefetch_value(
                config.get(
                    "backward_prefetch",
                    config.get("fsdp_backward_prefetch"),
                )
            )
        ),
        "reduce_bucket_bytes": _int_or_zero(
            config.get("reduce_bucket_bytes"),
        ),
        "allgather_bucket_bytes": _int_or_zero(
            config.get("allgather_bucket_bytes"),
        ),
        "forward_prefetch": _bool_value(
            config.get("forward_prefetch")
            or config.get("fsdp_forward_prefetch")
        ),
        "use_orig_params": _bool_value(
            config.get("use_orig_params")
            or config.get("fsdp_use_orig_params")
            or framework == "fsdp2"
        ),
    }


def _deepspeed_precision(config: Mapping[str, Any]) -> str:
    # DeepSpeed still reads the legacy "bfloat16" section when "bf16" is absent.
    for name, key in (
        ("fp8", "fp8"),
        ("bf16", "bf16" if "bf16" in config else "bfloat16"),
        ("fp16", "fp16"),
    ):
        value = config.get(key)
        if isinstance(value, Mapping) and _bool_value(
            value.get("enabled", False)
        ):
            return name
    return "no"


def _normalize_precision(value: Any) -> str:
    normalized = str(value or "no").lower()
    aliases = {
        "none": "no",
        "false": "no",
        "16": "fp16",
        "16-mixed": "fp16",
        "bf16-mixed": "bf16",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"no", "fp16", "bf16", "fp8"}:
        raise TrainingPlanError(
            f"unsupported mixed precision setting {value!r}"
        )
    return normalized


def _offload_device(value: Any) -> str:
    if not isinstance(value, Mapping):
        return "none"
    device = str(value.get("device") or "none").lower()
    return device if device in {"none", "cpu", "nvme"} else "unknown"


def _positive_int(value: Any, name: str) -> int:
    if str(value).strip().lower() == "auto":
        return 1
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise TrainingPlanError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise TrainingPlanError(f"{name} must be a positive integer")
    return parsed


def _int_or_zero(value: Any) -> int:
    if value is None or str(value).strip().lower() == "auto":
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise TrainingPlanError(
            f"expected an integer or 'auto', got {value!r}"
        ) from exc
    if parsed < 0:
        raise TrainingPlanError("memory bucket size must be non-negative")
    return parsed


def _deepspeed_buckets(
    normalized: Mapping[str, Any],
    *,
    zero_stage: int,
    parameter_bytes: int,
    element_bytes: int,
    shard_group_size: int,
    rank_parameter_storage_bytes: int,
    offload_parameters: bool,
    offload_optimizer: bool,
    hidden_size: int | None,
    notes: list[str],
) -> dict[str, Any]:
    """Per-rank memory of DeepSpeed ZeRO buckets and the ZeRO-3 window.

    Bucket sizes count elements in the model dtype, which is the reduction
    dtype unless data_types.grad_accum_dtype differs.
    """

    def resolve(key: str, default: int, auto_value: int | None) -> int:
        value = normalized.get(key)
        if value is None:
            return default
        if value != "auto":
            return int(value)
        if auto_value is not None:
            return auto_value
        notes.append(
            f"DeepSpeed {key.removesuffix('_elements')}=auto is unresolved"
            + (
                "; pass hidden_size, which the HF Trainer and Accelerate use "
                "to fill it."
                if hidden_size is None
                else " because the HF Trainer and Accelerate do not fill it."
            )
            + f" The DeepSpeed default {default} was used."
        )
        return default

    square = hidden_size * hidden_size if hidden_size else None
    reduce_elements = resolve(
        "reduce_bucket_elements", DEEPSPEED_REDUCE_BUCKET_ELEMENTS, square
    )
    allgather_elements = resolve(
        "allgather_bucket_elements", DEEPSPEED_ALLGATHER_BUCKET_ELEMENTS, None
    )
    prefetch_elements = resolve(
        "stage3_prefetch_bucket_elements",
        DEEPSPEED_STAGE3_PREFETCH_BUCKET_ELEMENTS,
        int(0.9 * square) if square else None,
    )
    max_live = resolve(
        "stage3_max_live_parameters", DEEPSPEED_STAGE3_MAX_LIVE_PARAMETERS, None
    )
    max_reuse = resolve(
        "stage3_max_reuse_distance", DEEPSPEED_STAGE3_MAX_REUSE_DISTANCE, None
    )
    overlap = normalized.get("overlap_communication")
    overlap = zero_stage == 3 if overlap is None else _bool_value(overlap)
    # Stages 1 and 2 force contiguous gradients when the optimizer is offloaded.
    contiguous = _bool_value(normalized.get("contiguous_gradients", True)) or (
        zero_stage in {1, 2} and offload_optimizer
    )
    parameter_elements = _ceil_div(parameter_bytes, element_bytes)
    reduce_bucket = reduce_elements * element_bytes
    # Without contiguous gradients each bucket's gradients are flattened into
    # one transient copy, which never exceeds the gradients themselves.
    uncontiguous_copy = min(reduce_elements, parameter_elements) * element_bytes
    workspace = {"forward": 0, "backward": 0, "optimizer_step": 0}
    buffers = 0
    if zero_stage in {1, 2}:
        # backward() allocates the bucket (a second one with overlap_comm);
        # the reduction epilogue frees it before the optimizer step.
        if contiguous:
            buffers = 2 if overlap else 1
            workspace["backward"] = buffers * reduce_bucket
        else:
            workspace["backward"] = uncontiguous_copy
    elif zero_stage >= 3:
        # Stage 3 allocates one bucket when the engine starts and keeps it.
        if contiguous:
            buffers = 1
            workspace = dict.fromkeys(workspace, reduce_bucket)
        else:
            workspace["backward"] = uncontiguous_copy

    window_elements = 0
    if zero_stage >= 3 and (shard_group_size > 1 or offload_parameters):
        # Parameters reused within stage3_max_reuse_distance stay gathered.
        # Forward and backward visit every later parameter, so about half the
        # distance is still gathered at the turn; prefetch adds up to the
        # prefetch bucket while the gathered total is below max_live.
        retained = _ceil_div(max_reuse, 2)
        prefetch = min(prefetch_elements, max(0, max_live - retained))
        window_elements = min(parameter_elements, retained + prefetch)
    window = window_elements * element_bytes
    if zero_stage < 3 and offload_parameters:
        window = rank_parameter_storage_bytes

    bucket_notes = []
    unmodeled = []
    if zero_stage >= 1:
        bucket_notes.append(
            "DeepSpeed ZeRO buckets follow DeepSpeed 0.15.3 and 0.19.8: "
            "reduce_bucket_size elements of the model dtype, held during "
            "backward by stages 1 and 2 (twice with overlap_comm) when "
            "contiguous_gradients is on, and for the whole run by stage 3. "
            "The allgather bucket writes in place and allocates nothing."
        )
    if zero_stage >= 3:
        bucket_notes.append(
            "The ZeRO-3 gathered window is about half of "
            "stage3_max_reuse_distance plus prefetch up to the prefetch bucket "
            "while fewer than stage3_max_live_parameters are gathered; one "
            "rank gathers nothing because its partition is the parameter. A "
            "module larger than the window, such as an untied LM head, is "
            "gathered whole."
        )
        unmodeled.extend(
            [
                "zero3_current_module_parameters",
                "zero3_persistent_small_parameters",
            ]
        )
    return {
        "workspace_by_phase": workspace,
        "gathered_parameter_window_bytes": window,
        "communication": {
            "bucket_model": "deepspeed_zero",
            "reduce_bucket_elements": reduce_elements,
            "reduce_bucket_bytes": reduce_bucket,
            "reduce_bucket_buffers": buffers,
            "allgather_bucket_elements": allgather_elements,
            "allgather_bucket_bytes": allgather_elements * element_bytes,
            "stage3_prefetch_bucket_elements": prefetch_elements,
            "stage3_prefetch_bucket_bytes": prefetch_elements * element_bytes,
            "stage3_max_live_parameters": max_live,
            "stage3_max_reuse_distance": max_reuse,
            "gathered_parameter_window_elements": window_elements,
            "contiguous_gradients": contiguous,
            "overlap_communication": overlap,
        },
        "notes": bucket_notes,
        "unmodeled_components": unmodeled,
    }


def _fsdp_heuristic_buckets(
    normalized: Mapping[str, Any],
    *,
    parameter_bytes: int,
    element_bytes: int,
    rank_parameter_storage_bytes: int,
    full_shard: bool,
    shard_grad_op: bool,
    shard_gradients: bool,
    offload_parameters: bool,
) -> dict[str, Any]:
    reduce_bucket, allgather_bucket, prefetch_bucket = (
        _communication_bucket_bytes(
            normalized,
            bytes_key=f"{name}_bytes",
            elements_key=f"{name}_elements",
            parameter_element_bytes=element_bytes,
        )
        for name in (
            "reduce_bucket",
            "allgather_bucket",
            "stage3_prefetch_bucket",
        )
    )
    if min(reduce_bucket, allgather_bucket, prefetch_bucket) < 0:
        raise TrainingPlanError("communication bucket sizes must be non-negative")
    default_bucket = min(parameter_bytes, FSDP_HEURISTIC_BUCKET_BYTES)
    if shard_gradients and reduce_bucket == 0:
        reduce_bucket = default_bucket
    if full_shard and allgather_bucket == 0:
        allgather_bucket = default_bucket
    workspace_bytes = max(reduce_bucket, allgather_bucket, prefetch_bucket)
    if full_shard:
        window = min(
            parameter_bytes, max(allgather_bucket, rank_parameter_storage_bytes)
        )
    elif shard_grad_op:
        # Every unit stays unsharded from its forward to the end of backward;
        # the post-backward hook reshards it before the optimizer step.
        window = parameter_bytes
    elif offload_parameters:
        window = rank_parameter_storage_bytes
    else:
        window = 0
    notes = []
    if full_shard or shard_gradients:
        notes.append(
            "FSDP has no bucket setting. FakeGPU budgets min(parameter bytes, "
            "500 MB) per reduce-scatter and all-gather and a gathered window of "
            "max(all-gather bucket, local shard); these are heuristics."
        )
    if shard_grad_op:
        notes.append(
            "SHARD_GRAD_OP and HYBRID_SHARD_ZERO2 keep the unsharded parameters "
            "from forward through backward and reshard them before the "
            "optimizer step, except inside no_sync()."
        )
    return {
        "workspace_by_phase": {
            "forward": workspace_bytes,
            "backward": workspace_bytes,
            "optimizer_step": reduce_bucket if shard_gradients else 0,
        },
        "gathered_parameter_window_bytes": window,
        "communication": {
            "bucket_model": "fsdp_heuristic",
            "reduce_bucket_bytes": reduce_bucket,
            "allgather_bucket_bytes": allgather_bucket,
            "stage3_prefetch_bucket_bytes": prefetch_bucket,
            "overlap_communication": _bool_value(
                normalized.get("overlap_communication", False)
            ),
        },
        "notes": notes,
        "unmodeled_components": [],
    }


def _zero_alias(zero_config: Mapping[str, Any], name: str) -> Any:
    # DeepSpeed accepts each stage3_* key under its field name as well.
    value = zero_config.get(name)
    return zero_config.get(name.removeprefix("stage3_")) if value is None else value


def _bucket_elements(value: Any, default: int) -> int | str:
    if value is None:
        return default
    if str(value).strip().lower() == "auto":
        return "auto"
    return _int_or_zero(value)


def _communication_bucket_bytes(
    normalized: Mapping[str, Any],
    *,
    bytes_key: str,
    elements_key: str,
    parameter_element_bytes: int,
) -> int:
    elements = normalized.get(elements_key)
    if elements is not None:
        return int(elements) * parameter_element_bytes
    return int(normalized.get(bytes_key, 0) or 0)


def _bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "0", "false", "no", "none", "off"}:
            return False
        if normalized in {"1", "true", "yes", "on", "auto"}:
            return True
        raise TrainingPlanError(
            f"expected a boolean (or 'auto'), got {value!r}"
        )
    return bool(value)


def _fsdp_backward_prefetch_value(value: Any) -> bool:
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized == "NO_PREFETCH":
            return False
        if normalized in {"BACKWARD_PRE", "BACKWARD_POST"}:
            return True
    return _bool_value(value)


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _phase(
    name: str,
    components: Mapping[str, int],
) -> dict[str, Any]:
    normalized = {
        key: value for key, value in components.items() if value > 0
    }
    total = sum(normalized.values())
    return {
        "phase": name,
        "peak_bytes": total,
        "components": normalized,
        "component_sum_bytes": total,
    }


def _print_report(report: Mapping[str, Any]) -> None:
    configuration = report["configuration"]
    timeline = report["memory_timeline"]
    print("FakeGPU training memory plan")
    print(f"  framework: {configuration['source_framework']}")
    print(f"  world size: {report['inputs']['world_size']}")
    print(f"  sharding: {report['sharding']['strategy']}")
    print(
        "  estimated rank peak: "
        f"{int(report['estimated_rank_peak_bytes']) / 2**30:.3f} GiB "
        f"({timeline['peak_phase']})"
    )
    print(
        "  CPU offload: "
        f"{int(report['cpu_offload']['total_bytes']) / 2**30:.3f} GiB"
    )
    if report.get("allocator_simulation") is not None:
        sim = report["allocator_simulation"]
        print(
            "  allocator replay: "
            f"allocated {int(sim['allocated_peak_bytes']) / 2**30:.3f} GiB, "
            f"simulated reserved {int(sim['simulated_reserved_peak_bytes']) / 2**30:.3f} GiB "
            f"(+{int(sim['fragmentation_overhead_bytes']) / 2**30:.3f} GiB, "
            f"{sim['reliability']})"
        )
    if report.get("performance") is not None:
        perf = report["performance"]
        print(
            "  step performance: "
            f"{perf['step_time_ms']:.2f} ms/step, "
            f"{perf['tokens_per_second_total']:.0f} tok/s total "
            f"({perf['tokens_per_second_per_gpu']:.0f} tok/s/GPU), "
            f"MFU {perf['mfu_percent']:.1f}%, HFU {perf['hfu_percent']:.1f}%, "
            f"bottleneck={perf['bottleneck']} [{perf['reliability']}]"
        )


__all__ = [
    "SCHEMA_VERSION",
    "SUPPORTED_FRAMEWORKS",
    "TrainingPlanError",
    "estimate_training_plan",
    "main",
    "normalize_training_config",
]
