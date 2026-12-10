from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._cli import (
    add_json_path_argument,
    bounded_argument,
    command_prog,
    emit_json_report,
    usage_error,
)
from ._diffusion_activation import (
    _denoiser_activation,
    _phase,
    _text_encoder_activation,
    _vae_decode_activation,
)
from ._diffusion_pipeline import (
    INSPECTION_SCHEMA_VERSION,
    PROFILE_SCHEMA_VERSION,
    _CHECKPOINT_VARIANTS,
    _runtime_checkpoint_bytes,
    inspect_diffusion_controlnet,
    inspect_diffusion_lora,
    inspect_diffusion_pipeline,
    load_diffusion_profiles,
)
from ._diffusion_types import (
    DiffusionEstimateError,
    _mapping,
    _nonnegative_integer,
    _nonnegative_number,
    _positive_integer,
)
from .profile_catalog import get_profile


SCHEMA_VERSION = "fakegpu.diffusion_generation_estimate.v1"
SUPPORTED_DTYPES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
}
SUPPORTED_ATTENTION_BACKENDS = {"eager", "sdpa"}
SUPPORTED_OFFLOAD_MODES = {"none", "model"}


def _vae_decode_precision(
    profile: Mapping[str, Any],
    *,
    dtype: str,
    attention_backend: str,
    loaded_weight_bytes: int,
) -> dict[str, Any]:
    vae = profile["vae"]
    upcast = (
        profile["pipeline_class"] == "StableDiffusionXLPipeline"
        and dtype == "float16"
        and vae.get("force_upcast", True)
    )
    retained_parameters = 0
    input_dtype = dtype
    decode_dtype = dtype
    decode_weight_bytes = loaded_weight_bytes
    if upcast:
        decode_dtype = "float32"
        input_dtype = "float32"
        # Diffusers leaves these modules at FP16 only for its SDPA processor;
        # Pipeline attention slicing changes the UNet processor only: the
        # AutoencoderKL keeps its selected backend and precision split.
        if attention_backend == "sdpa":
            if "sdpa_low_precision_parameter_count" not in vae:
                raise DiffusionEstimateError(
                    "SDXL FP16 upcasting with SDPA requires "
                    "vae.sdpa_low_precision_parameter_count from checkpoint headers"
                )
            retained_parameters = vae["sdpa_low_precision_parameter_count"]
            input_dtype = "float16"
        decode_weight_bytes = _runtime_checkpoint_bytes(
            parameter_count=vae["parameter_count"],
            dtype_bytes=_mapping(vae.get("checkpoint_dtype_bytes", {})),
            runtime_float_bytes=4,
        ) - 2 * retained_parameters
    return {
        "force_upcast_applied": upcast,
        "loaded_dtype": dtype,
        "decode_input_dtype": input_dtype,
        "decoder_up_blocks_dtype": decode_dtype,
        "decoded_image_dtype": decode_dtype,
        "sdpa_low_precision_parameter_count": retained_parameters,
        "loaded_weight_bytes": loaded_weight_bytes,
        "decode_weight_bytes": decode_weight_bytes,
    }


def estimate_diffusion_generation(
    model_profile: str | None = None,
    *,
    model_dir: str | Path | None = None,
    weight_variant: str | None = None,
    height: int | None = None,
    width: int | None = None,
    batch_size: int = 1,
    steps: int | None = None,
    guidance_scale: float | None = None,
    text_tokens: int | None = None,
    dtype: str = "float16",
    attention_backend: str = "sdpa",
    attention_slicing: bool = False,
    vae_slicing: bool = False,
    vae_tiling: bool = False,
    vae_tile_size: int | None = None,
    offload: str = "none",
    runtime_overhead_bytes: int = 0,
    target_profile: str | None = None,
    profiles_path: str | Path | None = None,
    lora_dir: str | Path | Sequence[str | Path] | None = None,
    lora_bytes: int = 0,
    controlnet_dir: str | Path | Sequence[str | Path] | None = None,
    controlnet_bytes: int = 0,
    num_frames: int = 1,
    temporal_compression_ratio: int = 4,
    simulate_allocator: bool = False,
    alloc_conf: str | None = None,
) -> dict[str, Any]:
    """Estimate phase-aware memory for a reference diffusion pipeline.

    Component parameter counts come from fixed safetensors headers. Activation
    and workspace values are analytical shape models rather than GPU
    observations.
    """

    if (model_profile is None) == (model_dir is None):
        raise DiffusionEstimateError(
            "provide exactly one of model_profile or model_dir"
        )
    inspection = None
    if model_dir is not None:
        inspection = inspect_diffusion_pipeline(
            model_dir,
            weight_variant=weight_variant,
        )
        profile = inspection["profile"]
        selected_model_id = Path(model_dir).expanduser().resolve().name
        model_source_kind = "local_diffusers_pipeline"
    else:
        profiles = load_diffusion_profiles(profiles_path)
        try:
            profile = profiles[str(model_profile)]
        except KeyError as exc:
            choices = ", ".join(sorted(profiles))
            raise DiffusionEstimateError(
                f"unknown diffusion profile {model_profile!r}; "
                f"available profiles: {choices}"
            ) from exc
        selected_model_id = str(model_profile)
        model_source_kind = "reference_profile"

    defaults = profile["default_generation"]
    image_height = _generation_dimension(
        height,
        defaults.get("height"),
        "height",
    )
    image_width = _generation_dimension(
        width,
        defaults.get("width"),
        "width",
    )
    image_batch = _positive_integer(batch_size, "batch_size")
    denoising_steps = (
        _positive_integer(steps, "steps")
        if steps is not None
        else int(defaults["steps"])
    )
    selected_guidance = (
        _nonnegative_number(guidance_scale, "guidance_scale")
        if guidance_scale is not None
        else float(defaults["guidance_scale"])
    )
    selected_dtype = str(dtype).lower()
    if selected_dtype not in SUPPORTED_DTYPES:
        raise DiffusionEstimateError("dtype must be float16, bfloat16, or float32")
    if attention_backend not in SUPPORTED_ATTENTION_BACKENDS:
        raise DiffusionEstimateError("attention_backend must be eager or sdpa")
    if offload not in SUPPORTED_OFFLOAD_MODES:
        raise DiffusionEstimateError("offload must be none or model")
    if not isinstance(attention_slicing, bool):
        raise DiffusionEstimateError("attention_slicing must be a boolean")
    if not isinstance(vae_slicing, bool):
        raise DiffusionEstimateError("vae_slicing must be a boolean")
    if not isinstance(vae_tiling, bool):
        raise DiffusionEstimateError("vae_tiling must be a boolean")
    if vae_tile_size is None:
        # AutoencoderKL.enable_tiling() keeps tile_sample_min_size at the VAE
        # config's sample_size; profiles without one keep the former 512.
        vae_tile_size = profile["vae"].get("sample_size", 512)
    tile_size = _positive_integer(vae_tile_size, "vae_tile_size")
    overhead_bytes = _nonnegative_integer(
        runtime_overhead_bytes,
        "runtime_overhead_bytes",
    )
    explicit_lora_bytes = _nonnegative_integer(lora_bytes, "lora_bytes")
    explicit_controlnet_bytes = _nonnegative_integer(
        controlnet_bytes, "controlnet_bytes"
    )
    video_frames = _positive_integer(num_frames, "num_frames")
    temporal_compression = _positive_integer(
        temporal_compression_ratio, "temporal_compression_ratio"
    )
    if not isinstance(simulate_allocator, bool):
        raise DiffusionEstimateError("simulate_allocator must be a boolean")
    if alloc_conf is not None and not isinstance(alloc_conf, str):
        raise DiffusionEstimateError("alloc_conf must be a string")

    latent = profile["latent"]
    latent_scale = latent["scale_factor"]
    latent_channels = latent["channels"]
    if image_height % latent_scale != 0 or image_width % latent_scale != 0:
        raise DiffusionEstimateError(
            "height and width must be divisible by the latent scale "
            f"factor ({latent_scale})"
        )
    latent_height = image_height // latent_scale
    latent_width = image_width // latent_scale

    conditioning = profile["conditioning"]
    conditioning_enabled = bool(conditioning.get("enabled", True))
    maximum_tokens = conditioning["max_tokens"]
    if conditioning_enabled:
        selected_tokens = (
            _positive_integer(text_tokens, "text_tokens")
            if text_tokens is not None
            else int(conditioning.get("default_tokens", maximum_tokens))
        )
        if selected_tokens > maximum_tokens:
            raise DiffusionEstimateError(
                f"text_tokens must not exceed {maximum_tokens} for {selected_model_id}"
            )
    else:
        if text_tokens is not None:
            raise DiffusionEstimateError(
                "text_tokens is not valid for a pipeline without a "
                "text-conditioning component"
            )
        selected_tokens = 0
    # SD3 places a fixed CLIP prefix before the requested T5 tokens, so the
    # denoiser sees prefix + text_tokens conditioning tokens.
    denoiser_tokens = selected_tokens + (
        int(conditioning.get("denoiser_prefix_tokens", 0)) if conditioning_enabled else 0
    )
    supplied = {"steps": steps, "guidance_scale": guidance_scale}
    if conditioning_enabled:
        supplied["text_tokens"] = text_tokens
    assumed_inputs = (
        [name for name, value in supplied.items() if value is None]
        if defaults.get("source") == "assumed_stable_diffusion_pipeline_defaults"
        else []
    )

    element_bytes = SUPPORTED_DTYPES[selected_dtype]
    denoiser_profile = profile["denoiser"]
    guidance_mode = str(denoiser_profile.get("guidance_mode") or "classifier_free")
    classifier_free_guidance = (
        guidance_mode == "classifier_free" and selected_guidance > 1.0
    )
    denoiser_batch = image_batch * (2 if classifier_free_guidance else 1)
    components = ("conditioning", "denoiser", "vae")
    component_parameter_counts = {
        name: profile[name]["parameter_count"] for name in components
    }
    component_checkpoint_bytes = {
        name: int(
            profile[name].get(
                "checkpoint_bytes",
                component_parameter_counts[name] * element_bytes,
            )
        )
        for name in components
    }
    component_checkpoint_dtype_bytes = {
        name: dict(_mapping(profile[name].get("checkpoint_dtype_bytes", {})))
        for name in components
    }
    component_weight_bytes = {
        name: _runtime_checkpoint_bytes(
            parameter_count=component_parameter_counts[name],
            dtype_bytes=component_checkpoint_dtype_bytes[name],
            runtime_float_bytes=element_bytes,
        )
        for name in component_parameter_counts
    }
    total_weight_bytes = sum(component_weight_bytes.values())

    lora_dirs = _normalize_path_list(lora_dir)
    controlnet_dirs = _normalize_path_list(controlnet_dir)
    lora_entries = [
        inspect_diffusion_lora(path, runtime_float_bytes=element_bytes)
        for path in lora_dirs
    ]
    controlnet_entries = [
        inspect_diffusion_controlnet(path, runtime_float_bytes=element_bytes)
        for path in controlnet_dirs
    ]
    total_lora_bytes = (
        sum(int(item["runtime_bytes"]) for item in lora_entries)
        + explicit_lora_bytes
    )
    total_controlnet_bytes = (
        sum(int(item["runtime_bytes"]) for item in controlnet_entries)
        + explicit_controlnet_bytes
    )
    has_lora = total_lora_bytes > 0 or bool(lora_entries)
    has_controlnet = total_controlnet_bytes > 0 or bool(controlnet_entries)
    if has_lora:
        component_weight_bytes["lora"] = total_lora_bytes
        total_weight_bytes += total_lora_bytes
        if lora_entries:
            component_parameter_counts["lora"] = sum(
                int(item["parameter_count"]) for item in lora_entries
            )
            component_checkpoint_bytes["lora"] = sum(
                int(item["checkpoint_bytes"]) for item in lora_entries
            )
    if has_controlnet:
        component_weight_bytes["controlnet"] = total_controlnet_bytes
        total_weight_bytes += total_controlnet_bytes
        if controlnet_entries:
            component_parameter_counts["controlnet"] = sum(
                int(item["parameter_count"]) for item in controlnet_entries
            )
            component_checkpoint_bytes["controlnet"] = sum(
                int(item["checkpoint_bytes"]) for item in controlnet_entries
            )

    vae_precision = _vae_decode_precision(
        profile,
        dtype=selected_dtype,
        attention_backend=attention_backend,
        loaded_weight_bytes=component_weight_bytes["vae"],
    )
    vae_element_bytes = SUPPORTED_DTYPES[vae_precision["decoder_up_blocks_dtype"]]

    is_video = video_frames > 1
    latent_frames = (
        math.ceil(video_frames / temporal_compression) if is_video else 1
    )
    latent_bytes = (
        image_batch
        * latent_channels
        * latent_frames
        * latent_height
        * latent_width
        * element_bytes
    )
    denoiser_latent_bytes = latent_bytes * (2 if classifier_free_guidance else 1)
    conditioning_output_bytes = (
        denoiser_batch * denoiser_tokens * conditioning["width"] * element_bytes
    )
    # encode_prompt runs the text encoders once for the prompts and once for
    # the negative prompts; only the concatenated output has the CFG batch.
    text_activation = _text_encoder_activation(
        batch_size=image_batch,
        tokens=selected_tokens,
        width=int(conditioning.get("encoder_width", conditioning["width"])),
        element_bytes=element_bytes,
    )
    if is_video:
        denoiser_activation = _video_denoiser_activation(
            profile=denoiser_profile,
            latent_frames=latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            batch_size=denoiser_batch,
            text_tokens=denoiser_tokens,
            element_bytes=element_bytes,
            attention_backend=attention_backend,
            attention_slicing=attention_slicing,
        )
        vae_activation, vae_output_components = _video_vae_decode_activation(
            profile=profile["vae"],
            num_frames=video_frames,
            temporal_compression_ratio=temporal_compression,
            height=image_height,
            width=image_width,
            batch_size=image_batch,
            latent_scale=latent_scale,
            element_bytes=vae_element_bytes,
            slicing=vae_slicing,
            tiling=vae_tiling,
            tile_size=tile_size,
        )
    else:
        denoiser_activation = _denoiser_activation(
            profile=denoiser_profile,
            latent_height=latent_height,
            latent_width=latent_width,
            batch_size=denoiser_batch,
            text_tokens=denoiser_tokens,
            element_bytes=element_bytes,
            attention_backend=attention_backend,
            attention_slicing=attention_slicing,
        )
        vae_activation = _vae_decode_activation(
            profile=profile["vae"],
            height=image_height,
            width=image_width,
            batch_size=image_batch,
            latent_scale=latent_scale,
            element_bytes=vae_element_bytes,
            slicing=vae_slicing,
            tiling=vae_tiling,
            tile_size=tile_size,
        )
        output_image_bytes = (
            image_batch * image_height * image_width * 3 * vae_element_bytes
        )
        vae_output_components = (
            vae_activation["output_buffers"]["peak_components"]
            if vae_slicing or vae_tiling
            else {
                "decoded_image": output_image_bytes,
                "retained_features": vae_activation["retained_feature_bytes"],
                "working_tensors": vae_activation["working_tensor_bytes"],
            }
        )
    vae_latent_bytes = (
        image_batch
        * latent_channels
        * latent_frames
        * latent_height
        * latent_width
        * SUPPORTED_DTYPES[vae_precision["decode_input_dtype"]]
    )
    scheduler_bytes = 3 * denoiser_latent_bytes

    lora_activation_bytes = (
        max(
            denoiser_latent_bytes,
            math.ceil(denoiser_activation["working_tensor_bytes"] * 0.05),
        )
        if has_lora
        else 0
    )
    if has_controlnet:
        cn_count = max(len(controlnet_entries), 1)
        cn_input_bytes = (
            denoiser_batch
            * 3
            * latent_frames
            * image_height
            * image_width
            * element_bytes
        )
        cn_residual_bytes = math.ceil(
            denoiser_activation["retained_residual_bytes"] * 0.5
        )
        cn_working_bytes = math.ceil(
            denoiser_activation["working_tensor_bytes"] * 0.5
        )
        controlnet_activation_bytes = cn_count * (
            cn_input_bytes + cn_residual_bytes + cn_working_bytes
        )
    else:
        controlnet_activation_bytes = 0

    resident_weights = {
        phase: (
            total_weight_bytes
            if offload == "none"
            else component_weight_bytes[component]
        )
        for phase, component in (
            ("text_encode", "conditioning"),
            ("denoise", "denoiser"),
            ("vae_decode", "vae"),
        )
    }
    if offload == "model":
        if has_lora:
            resident_weights["denoise"] += total_lora_bytes
        if has_controlnet:
            resident_weights["denoise"] += total_controlnet_bytes
    resident_weights["vae_decode"] += (
        vae_precision["decode_weight_bytes"] - component_weight_bytes["vae"]
    )
    denoise_components: dict[str, int] = {
        "resident_weights": resident_weights["denoise"],
        "latents": denoiser_latent_bytes,
        "conditioning": conditioning_output_bytes,
        "retained_residuals": denoiser_activation["retained_residual_bytes"],
        "working_tensors": denoiser_activation["working_tensor_bytes"],
        "attention_workspace": denoiser_activation["attention_workspace_bytes"],
        "scheduler_buffers": scheduler_bytes,
        "runtime_overhead": overhead_bytes,
    }
    if has_lora:
        denoise_components["lora_activations"] = lora_activation_bytes
    if has_controlnet:
        denoise_components["controlnet_activations"] = controlnet_activation_bytes
    phases = [
        _phase(
            "text_encode",
            {
                "resident_weights": resident_weights["text_encode"],
                "text_encoder_activations": text_activation["peak_bytes"],
                "conditioning_output": conditioning_output_bytes,
                "runtime_overhead": overhead_bytes,
            },
        ),
        _phase("denoise", denoise_components),
        _phase(
            "vae_decode",
            {
                "resident_weights": resident_weights["vae_decode"],
                "latents": vae_latent_bytes,
                **vae_output_components,
                "runtime_overhead": overhead_bytes,
            },
        ),
    ]
    peak_phase = max(phases, key=lambda item: item["peak_bytes"])
    peak_bytes = int(peak_phase["peak_bytes"])

    fit = None
    if target_profile is not None:
        gpu = get_profile(target_profile)
        fit = {
            "target_profile": gpu.id,
            "target_name": gpu.name,
            "profile_status": gpu.profile_status,
            "capacity_bytes": gpu.memory_bytes,
            "estimated_peak_bytes": peak_bytes,
            "fits": peak_bytes <= gpu.memory_bytes,
            "headroom_bytes": max(0, gpu.memory_bytes - peak_bytes),
            "overflow_bytes": max(0, peak_bytes - gpu.memory_bytes),
            "utilization_percent": (peak_bytes / gpu.memory_bytes * 100),
        }

    latent_pixel_steps = (
        denoiser_batch * latent_frames * latent_height * latent_width * denoising_steps
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "method": (
            "safetensors_headers_plus_architecture_specific_phase_shape_memory_model"
        ),
        "model_profile": {
            "id": selected_model_id,
            "display_name": profile["display_name"],
            "pipeline_class": profile["pipeline_class"],
            "status": profile["status"],
            "source_kind": model_source_kind,
            "source": profile["source"],
        },
        "architecture": {
            "denoiser_family": denoiser_profile["architecture"],
            "model_class": denoiser_profile.get("model_class"),
            "attention_pattern": denoiser_profile.get("attention_pattern"),
            "guidance_mode": guidance_mode,
            "configuration_source": (
                "local_component_config"
                if inspection is not None
                else "fixed_revision_profile"
            ),
        },
        "inputs": {
            "height": image_height,
            "width": image_width,
            "batch_size": image_batch,
            "steps": denoising_steps,
            "guidance_scale": selected_guidance,
            "guidance_mode": guidance_mode,
            "classifier_free_guidance": classifier_free_guidance,
            "denoiser_batch_size": denoiser_batch,
            "text_tokens": selected_tokens,
            "denoiser_text_tokens": denoiser_tokens,
            "text_conditioning_enabled": conditioning_enabled,
            "dtype": selected_dtype,
            "element_bytes": element_bytes,
            "attention_backend": attention_backend,
            "attention_slicing": attention_slicing,
            "vae_slicing": vae_slicing,
            "vae_tiling": vae_tiling,
            "vae_tile_size": tile_size if vae_tiling else None,
            "offload": offload,
            "runtime_overhead_bytes": overhead_bytes,
            "target_profile": target_profile,
        },
        "generation_defaults": {
            "source": defaults.get("source", "reference_profile"),
            "assumed_inputs": assumed_inputs,
        },
        "assumptions": (
            [
                f"{profile['pipeline_class']} has no recorded call defaults; "
                + ", ".join(
                    f"{name}={value}"
                    for name, value in (
                        ("steps", denoising_steps),
                        ("guidance_scale", selected_guidance),
                        ("text_tokens", selected_tokens),
                    )
                    if name in assumed_inputs
                )
                + " are StableDiffusionPipeline defaults. Pass the pipeline's own "
                "values explicitly."
            ]
            if assumed_inputs
            else []
        ),
        "latent": {
            "scale_factor": latent_scale,
            "channels": latent_channels,
            "height": latent_height,
            "width": latent_width,
            "image_batch_bytes": latent_bytes,
            "denoiser_batch_bytes": denoiser_latent_bytes,
        },
        "weights": {
            "parameter_counts": component_parameter_counts,
            "checkpoint_bytes": component_checkpoint_bytes,
            "checkpoint_dtype_bytes": (component_checkpoint_dtype_bytes),
            "total_checkpoint_bytes": sum(component_checkpoint_bytes.values()),
            "runtime_bytes": component_weight_bytes,
            "total_parameter_count": sum(component_parameter_counts.values()),
            "total_runtime_bytes": total_weight_bytes,
            "runtime_dtype": selected_dtype,
            "vae_decode_runtime_bytes": vae_precision["decode_weight_bytes"],
            "source": (
                "local_safetensors_headers"
                if inspection is not None
                else "fixed_revision_safetensors_headers"
            ),
        },
        "vae_precision": vae_precision,
        "pipeline_inspection": (
            {key: value for key, value in inspection.items() if key != "profile"}
            if inspection is not None
            else None
        ),
        "activation_models": {
            "text_encoder": text_activation,
            "denoiser": denoiser_activation,
            "vae_decode": vae_activation,
        },
        "memory_timeline": {
            "unit": "bytes",
            "phases": phases,
            "peak_phase": peak_phase["phase"],
            "peak_bytes": peak_bytes,
        },
        "workload_scale": {
            **_scheduler_workload(model_dir, denoising_steps),
            "latent_pixel_steps": latent_pixel_steps,
            "description": ("Shape-based work indicator; not a FLOP or latency claim."),
        },
        "offload": {
            "mode": offload,
            "resident_weight_bytes_by_phase": resident_weights,
            "maximum_resident_weight_bytes": max(resident_weights.values()),
            "maximum_cpu_weight_bytes": (
                0
                if offload == "none"
                else max(
                    total_weight_bytes - value for value in resident_weights.values()
                )
            ),
        },
        "fit": fit,
        "tracking_confidence": (
            "L3_exact_headers_and_local_architecture_shape_model"
            if inspection is not None
            else "L2_reference_component_and_architecture_shape_model"
        ),
        "validation_status": "Modeled",
        "accuracy": {
            "status": "uncalibrated",
            "point_estimate_bytes": peak_bytes,
            "prediction_interval_bytes": None,
            "observed_peak_bytes": None,
            "absolute_percentage_error_percent": None,
            "reason": (
                "No matching real-GPU observation was supplied for this "
                "model revision, shape, dtype, backend, and GPU."
            ),
        },
        "unmodeled_components": [
            "cuda_context_and_loaded_modules",
            "allocator_fragmentation",
            "backend_convolution_workspaces",
            "backend_attention_kernel_workspaces",
            "scheduler_implementation_metadata",
            "offload_transfer_overlap_and_staging",
            "safety_checker_and_watermarker",
        ],
        "notes": [
            "Component parameter and checkpoint byte counts come from selected safetensors headers.",
            "Runtime weight bytes reflect the load dtype; VAE decode weights and activations additionally account for SDXL FP16 force_upcast.",
            "Classifier-free guidance duplicates denoiser inputs only for architectures that use a two-branch CFG batch.",
            "UNet and transformer denoisers use separate residual, token, and attention workspace formulas.",
            "VAE slicing processes one image at a time; VAE tiling limits the modeled decode tile.",
            "Model offload keeps only the active text encoder, denoiser, or VAE weights on the GPU.",
            "The point estimate has no accuracy percentage until a matching real-GPU observation is compared.",
        ],
    }
    if has_lora or has_controlnet:
        report["adapters"] = {
            "lora": {
                "enabled": has_lora,
                "runtime_weight_bytes": total_lora_bytes,
                "explicit_bytes": explicit_lora_bytes,
                "activation_overhead_bytes": lora_activation_bytes,
                "entries": lora_entries,
            },
            "controlnet": {
                "enabled": has_controlnet,
                "runtime_weight_bytes": total_controlnet_bytes,
                "explicit_bytes": explicit_controlnet_bytes,
                "activation_overhead_bytes": controlnet_activation_bytes,
                "entries": controlnet_entries,
            },
        }
    if is_video:
        report["inputs"]["num_frames"] = video_frames
        report["inputs"]["temporal_compression_ratio"] = temporal_compression
        report["latent"]["frames"] = latent_frames
        report["video"] = {
            "num_frames": video_frames,
            "temporal_compression_ratio": temporal_compression,
            "latent_frames": latent_frames,
            "temporal_patch_size": int(denoiser_activation.get("temporal_patch_size", 1)),
            "token_frames": int(denoiser_activation.get("token_frames", latent_frames)),
            "spacetime_tokens": int(denoiser_activation.get("spacetime_tokens", 0)),
            "causal_vae_temporal_slicing": vae_slicing,
            "causal_vae_spatial_tiling": vae_tiling,
            "reliability": "Modeled",
        }
    if simulate_allocator:
        from ._allocator_replay import (
            build_diffusion_lifecycle_events,
            replay_allocator_events,
            resolve_replay_capacity_bytes,
        )

        capacity_bytes, capacity_source = resolve_replay_capacity_bytes(
            peak_bytes,
            target_profile=target_profile,
        )
        replay_result = replay_allocator_events(
            build_diffusion_lifecycle_events(report),
            device_memory_bytes=capacity_bytes,
            alloc_conf=alloc_conf,
        )
        replay_result["capacity_source"] = capacity_source
        report["allocator_simulation"] = replay_result
    return report


def _scheduler_workload(model_dir, steps):
    """Count only declared scheduler paths with a verified evaluation rule."""
    result = {
        "requested_inference_steps": steps,
        "denoiser_evaluations": None,
        "scheduler_class": None,
        "scheduler_config_sha256": None,
        "evaluation_count_coverage": "unmodeled_scheduler",
    }
    if model_dir is None:
        return result
    root = Path(model_dir).expanduser().resolve()
    declaration = json.loads((root / "model_index.json").read_text()).get("scheduler")
    path = root / "scheduler/scheduler_config.json"
    if (
        not isinstance(declaration, list)
        or len(declaration) != 2
        or declaration[0] != "diffusers"
        or not path.is_file()
    ):
        return result
    raw = path.read_bytes()
    config = json.loads(raw)
    if not isinstance(config, dict):
        raise DiffusionEstimateError("scheduler configuration must be an object")
    name = declaration[1]
    result.update(
        scheduler_class=name, scheduler_config_sha256=hashlib.sha256(raw).hexdigest()
    )
    if name == "EulerDiscreteScheduler":
        evaluations = steps
    elif name == "PNDMScheduler":
        skip = config.get("skip_prk_steps", False)
        if not isinstance(skip, bool):
            raise DiffusionEstimateError("PNDM skip_prk_steps must be a boolean")
        if not skip and steps < 4:
            raise DiffusionEstimateError(
                "PNDM PRK warmup requires at least four inference steps"
            )
        evaluations = steps + (int(steps > 1) if skip else 9)
    else:
        return result
    result.update(
        denoiser_evaluations=evaluations,
        evaluation_count_coverage="scheduler_config_formula",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=command_prog(__name__),
        description=(
            "Estimate architecture-aware, phase-specific memory for "
            "Diffusers generation pipelines."
        ),
    )
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument("--model-profile")
    model_source.add_argument(
        "--model-dir",
        help=(
            "Inspect a local Diffusers pipeline through model_index.json, "
            "component configs, and safetensors headers."
        ),
    )
    parser.add_argument(
        "--weight-variant",
        choices=sorted(_CHECKPOINT_VARIANTS),
        help=(
            "Select bf16, fp16, or fp32 component checkpoint files when "
            "a local directory contains multiple variants."
        ),
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List available diffusion model profiles and exit.",
    )
    parser.add_argument("--height", type=_positive_argument)
    parser.add_argument("--width", type=_positive_argument)
    parser.add_argument(
        "--batch-size",
        type=_positive_argument,
        default=1,
    )
    parser.add_argument("--steps", type=_positive_argument)
    parser.add_argument(
        "--guidance-scale",
        type=_nonnegative_float_argument,
    )
    parser.add_argument("--text-tokens", type=_positive_argument)
    parser.add_argument(
        "--dtype",
        choices=sorted(SUPPORTED_DTYPES),
        default="float16",
    )
    parser.add_argument(
        "--attention-backend",
        choices=sorted(SUPPORTED_ATTENTION_BACKENDS),
        default="sdpa",
    )
    parser.add_argument(
        "--attention-slicing",
        action="store_true",
    )
    parser.add_argument("--vae-slicing", action="store_true")
    parser.add_argument("--vae-tiling", action="store_true")
    parser.add_argument(
        "--vae-tile-size",
        type=_positive_argument,
        help=(
            "Tile edge in pixels. Defaults to the VAE config sample_size, as "
            "Diffusers enable_vae_tiling() uses (512 when unknown)."
        ),
    )
    parser.add_argument(
        "--offload",
        choices=sorted(SUPPORTED_OFFLOAD_MODES),
        default="none",
    )
    parser.add_argument(
        "--runtime-overhead-bytes",
        type=_nonnegative_integer_argument,
        default=0,
    )
    parser.add_argument("--target-profile")
    parser.add_argument(
        "--lora-dir",
        action="append",
        default=None,
        help="LoRA checkpoint directory or .safetensors file (inspected via headers only); may be repeated.",
    )
    parser.add_argument(
        "--lora-bytes",
        type=_nonnegative_integer_argument,
        default=0,
        help="Explicit additive LoRA runtime weight bytes.",
    )
    parser.add_argument(
        "--controlnet-dir",
        action="append",
        default=None,
        help="ControlNet directory or .safetensors file (inspected via headers only); may be repeated.",
    )
    parser.add_argument(
        "--controlnet-bytes",
        type=_nonnegative_integer_argument,
        default=0,
        help="Explicit additive ControlNet runtime weight bytes.",
    )
    parser.add_argument(
        "--num-frames",
        type=_positive_argument,
        default=1,
        help="Number of video frames for 3D Video DiT pipelines (default: 1 for image generation).",
    )
    parser.add_argument(
        "--temporal-compression-ratio",
        type=_positive_argument,
        default=4,
        help="3D Causal VAE temporal compression ratio when --num-frames > 1 (default: 4).",
    )
    parser.add_argument(
        "--simulate-allocator",
        action="store_true",
        help="Replay lifecycle events through the modeled CUDACachingAllocator to estimate reserved memory and fragmentation.",
    )
    parser.add_argument(
        "--alloc-conf",
        help="PYTORCH_CUDA_ALLOC_CONF settings for allocator replay (e.g. expandable_segments:True).",
    )
    add_json_path_argument(parser)
    args = parser.parse_args(argv)
    try:
        if args.list_profiles:
            profiles = load_diffusion_profiles()
            for profile_id, profile in sorted(profiles.items()):
                defaults = profile["default_generation"]
                print(
                    f"{profile_id}\t{profile['display_name']}\t"
                    f"{defaults['height']}x{defaults['width']}"
                )
            return 0
        if not args.model_profile and not args.model_dir:
            parser.error(
                "--model-profile or --model-dir is required unless "
                "--list-profiles is used"
            )
        report = estimate_diffusion_generation(
            args.model_profile,
            model_dir=args.model_dir,
            weight_variant=args.weight_variant,
            height=args.height,
            width=args.width,
            batch_size=args.batch_size,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            text_tokens=args.text_tokens,
            dtype=args.dtype,
            attention_backend=args.attention_backend,
            attention_slicing=args.attention_slicing,
            vae_slicing=args.vae_slicing,
            vae_tiling=args.vae_tiling,
            vae_tile_size=args.vae_tile_size,
            offload=args.offload,
            runtime_overhead_bytes=args.runtime_overhead_bytes,
            target_profile=args.target_profile,
            lora_dir=args.lora_dir,
            lora_bytes=args.lora_bytes,
            controlnet_dir=args.controlnet_dir,
            controlnet_bytes=args.controlnet_bytes,
            num_frames=args.num_frames,
            temporal_compression_ratio=args.temporal_compression_ratio,
            simulate_allocator=args.simulate_allocator,
            alloc_conf=args.alloc_conf,
        )
        if args.json_path:
            emit_json_report(args.json_path, report, "Diffusion estimate")
        else:
            _print_report(report)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        usage_error(parser, exc)


def _generation_dimension(
    requested: int | None,
    configured: Any,
    name: str,
) -> int:
    if requested is not None:
        return _positive_integer(requested, name)
    if configured is None:
        raise DiffusionEstimateError(
            f"{name} is required because the local denoiser config has no "
            "positive sample_size"
        )
    return configured


_positive_argument = bounded_argument(
    int, lambda v: v > 0, "expected a positive integer"
)
_nonnegative_integer_argument = bounded_argument(
    int, lambda v: v >= 0, "expected a non-negative integer"
)
_nonnegative_float_argument = bounded_argument(
    float,
    lambda v: math.isfinite(v) and v >= 0,
    "expected a finite non-negative number",
)


def _format_bytes(value: int) -> str:
    number = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if number < 1024 or unit == "TiB":
            return f"{number:.2f} {unit}"
        number /= 1024
    return f"{number:.2f} TiB"


def _print_report(report: Mapping[str, Any]) -> None:
    model = report["model_profile"]
    timeline = report["memory_timeline"]
    print("FakeGPU diffusion generation estimate")
    print(f"  model profile: {model['id']} ({model['display_name']})")
    print(f"  validation status: {report['validation_status']}")
    print(f"  peak phase: {timeline['peak_phase']}")
    print(f"  estimated peak: {_format_bytes(timeline['peak_bytes'])}")
    for phase in timeline["phases"]:
        print(f"  {phase['phase']}: {_format_bytes(phase['peak_bytes'])}")
    for assumption in report["assumptions"]:
        print(f"  assumption: {assumption}")
    fit = report.get("fit")
    if fit is not None:
        print(
            f"  target: {fit['target_profile']} "
            f"({'fits' if fit['fits'] else 'does not fit'})"
        )
    if report.get("video") is not None:
        vid = report["video"]
        print(
            f"  video: {vid['num_frames']} frames "
            f"(latent_frames={vid['latent_frames']}, "
            f"spacetime_tokens={vid['spacetime_tokens']})"
        )
    if report.get("allocator_simulation") is not None:
        sim = report["allocator_simulation"]
        print(
            "  allocator replay: "
            f"allocated {_format_bytes(sim['allocated_peak_bytes'])}, "
            f"simulated reserved {_format_bytes(sim['simulated_reserved_peak_bytes'])} "
            f"(+{_format_bytes(sim['fragmentation_overhead_bytes'])}, "
            f"{sim['reliability']})"
        )
    print(
        "  scope: analytical component and tensor-shape model; "
        "not a real-GPU measurement"
    )


def _normalize_path_list(
    value: str | Path | Sequence[str | Path] | None,
) -> list[str | Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [value]
    return list(value)


def _video_denoiser_activation(
    *,
    profile: Mapping[str, Any],
    latent_frames: int,
    latent_height: int,
    latent_width: int,
    batch_size: int,
    text_tokens: int,
    element_bytes: int,
    attention_backend: str,
    attention_slicing: bool,
) -> dict[str, Any]:
    """3D Video DiT / temporal denoiser activation scaling for num_frames > 1."""

    if profile["architecture"] == "transformer":
        patch_size = int(profile["patch_size"])
        temporal_patch_size = int(profile.get("temporal_patch_size", 1) or 1)
        packing_factor = int(profile["packing_factor"])
        token_stride = patch_size * packing_factor
        token_frames = math.ceil(latent_frames / temporal_patch_size)
        token_height = math.ceil(latent_height / token_stride)
        token_width = math.ceil(latent_width / token_stride)
        spatial_tokens = token_height * token_width
        spacetime_tokens = token_frames * spatial_tokens
        heads = int(profile["attention_heads"])
        head_dim = int(profile["attention_head_dim"])
        hidden_width = heads * head_dim
        video_state_bytes = (
            batch_size * spacetime_tokens * hidden_width * element_bytes
        )
        attention_pattern = profile["attention_pattern"]
        projected_text_bytes = (
            batch_size * text_tokens * hidden_width * element_bytes
            if attention_pattern in {"cross", "joint"}
            else 0
        )
        retained_residual_bytes = 2 * video_state_bytes + (
            projected_text_bytes if attention_pattern == "joint" else 0
        )
        if attention_pattern == "joint":
            qkv_bytes = 3 * (video_state_bytes + projected_text_bytes)
        elif attention_pattern == "cross":
            qkv_bytes = 3 * video_state_bytes + 2 * projected_text_bytes
        else:
            qkv_bytes = 3 * video_state_bytes
        mlp_ratio = float(profile.get("mlp_ratio", 4.0))
        mlp_bytes = math.ceil(video_state_bytes * mlp_ratio)
        if attention_pattern == "joint":
            mlp_bytes += math.ceil(projected_text_bytes * mlp_ratio)
        working_tensor_bytes = max(qkv_bytes, mlp_bytes)
        rope_3d_bytes = 2 * spacetime_tokens * head_dim * 4
        if attention_backend == "eager":
            if attention_pattern == "joint":
                sequence = spacetime_tokens + text_tokens
                attention_workspace_bytes = (
                    batch_size * heads * sequence * sequence * element_bytes
                    + rope_3d_bytes
                )
            else:
                attention_workspace_bytes = (
                    batch_size
                    * heads
                    * spacetime_tokens
                    * spacetime_tokens
                    * element_bytes
                    + rope_3d_bytes
                )
                if attention_pattern == "cross":
                    attention_workspace_bytes += (
                        batch_size
                        * heads
                        * spacetime_tokens
                        * text_tokens
                        * element_bytes
                    )
        else:
            attention_workspace_bytes = (
                2 * video_state_bytes + projected_text_bytes + rope_3d_bytes
            )
        return {
            "architecture": "transformer_3d",
            "model_class": profile.get("model_class"),
            "attention_pattern": attention_pattern,
            "patch_size": patch_size,
            "temporal_patch_size": temporal_patch_size,
            "packing_factor": packing_factor,
            "token_stride": token_stride,
            "latent_frames": latent_frames,
            "token_frames": token_frames,
            "token_height": token_height,
            "token_width": token_width,
            "image_tokens": spatial_tokens,
            "spacetime_tokens": spacetime_tokens,
            "text_tokens": text_tokens,
            "hidden_width": hidden_width,
            "attention_heads": heads,
            "attention_head_dim": head_dim,
            "num_layers": int(profile["num_layers"]),
            "num_single_layers": int(profile.get("num_single_layers", 0)),
            "video_state_bytes": video_state_bytes,
            "projected_text_bytes": projected_text_bytes,
            "rope_3d_bytes": rope_3d_bytes,
            "retained_residual_bytes": retained_residual_bytes,
            "working_tensor_bytes": working_tensor_bytes,
            "attention_workspace_bytes": attention_workspace_bytes,
            "peak_bytes": (
                retained_residual_bytes
                + working_tensor_bytes
                + attention_workspace_bytes
            ),
            "attention_backend": attention_backend,
            "attention_slicing": attention_slicing,
            "attention_slicing_applied": False,
            "formula": (
                "3D Video DiT spacetime patch-token state (T*H*W) + maximum QKV/MLP "
                "working set + 3D spacetime attention workspace and 3D RoPE buffers"
            ),
        }

    # 3D temporal UNet fallback: scale spatial features by latent_frames and add
    # temporal self-attention workspace across latent_frames.
    base = _denoiser_activation(
        profile=profile,
        latent_height=latent_height,
        latent_width=latent_width,
        batch_size=batch_size,
        text_tokens=text_tokens,
        element_bytes=element_bytes,
        attention_backend=attention_backend,
        attention_slicing=attention_slicing,
    )
    retained = int(base["retained_residual_bytes"]) * latent_frames
    working = int(base["working_tensor_bytes"]) * latent_frames
    max_heads = max((int(h) for h in profile.get("attention_heads", [1])), default=1)
    temporal_attn = (
        batch_size
        * max(1, max_heads)
        * (latent_height * latent_width)
        * latent_frames
        * latent_frames
        * element_bytes
        if attention_backend == "eager"
        else int(base["attention_workspace_bytes"]) * latent_frames
    )
    attn = max(int(base["attention_workspace_bytes"]) * latent_frames, temporal_attn)
    return {
        **base,
        "latent_frames": latent_frames,
        "temporal_patch_size": 1,
        "token_frames": latent_frames,
        "spacetime_tokens": latent_frames * latent_height * latent_width,
        "retained_residual_bytes": retained,
        "working_tensor_bytes": working,
        "attention_workspace_bytes": attn,
        "peak_bytes": retained + working + attn,
    }


def _video_vae_decode_activation(
    *,
    profile: Mapping[str, Any],
    num_frames: int,
    temporal_compression_ratio: int,
    height: int,
    width: int,
    batch_size: int,
    latent_scale: int,
    element_bytes: int,
    slicing: bool,
    tiling: bool,
    tile_size: int,
) -> tuple[dict[str, Any], dict[str, int]]:
    """3D Causal VAE decode activation with optional temporal slicing & spatial tiling."""

    base = _vae_decode_activation(
        profile=profile,
        height=height,
        width=width,
        batch_size=batch_size,
        latent_scale=latent_scale,
        element_bytes=element_bytes,
        slicing=slicing,
        tiling=tiling,
        tile_size=tile_size,
    )
    processed_frames = (
        min(num_frames, temporal_compression_ratio) if slicing else num_frames
    )
    causal_cache_bytes = (
        int(base["working_tensor_bytes"])
        if slicing and num_frames > processed_frames
        else 0
    )
    retained_features = (
        int(base["retained_feature_bytes"]) * processed_frames + causal_cache_bytes
    )
    working_tensors = int(base["working_tensor_bytes"]) * processed_frames
    output_video_bytes = (
        batch_size * num_frames * height * width * 3 * element_bytes
    )
    result = {
        **base,
        "num_frames": num_frames,
        "temporal_compression_ratio": temporal_compression_ratio,
        "processed_frames": processed_frames,
        "causal_temporal_cache_bytes": causal_cache_bytes,
        "retained_feature_bytes": retained_features,
        "working_tensor_bytes": working_tensors,
        "peak_bytes": retained_features + working_tensors,
        "formula": (
            "3D Causal VAE decoder feature volume across processed temporal frames "
            "(bounded by temporal_compression_ratio under vae_slicing and tile_size "
            "under vae_tiling) + causal temporal convolution cache"
        ),
    }
    output_components = {
        "decoded_image": output_video_bytes,
        "retained_features": retained_features,
        "working_tensors": working_tensors,
    }
    return result, output_components


__all__ = [
    "DiffusionEstimateError",
    "INSPECTION_SCHEMA_VERSION",
    "PROFILE_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "estimate_diffusion_generation",
    "inspect_diffusion_pipeline",
    "load_diffusion_profiles",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
