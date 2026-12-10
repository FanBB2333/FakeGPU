"""Reading a diffusion pipeline on disk, and the profiles it is matched to.

Split out of ``diffusion_estimator`` unchanged. One half inspects a local
``diffusers`` checkout — which components it has, which checkpoint variant
each one loads, and the denoiser, text-encoder, and VAE shapes read from
their configs. The other half loads and validates a
``fakegpu.diffusion_profiles.v1`` catalog, which supplies the same shapes
for a pipeline that is not on disk.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._diffusion_types import (
    DiffusionEstimateError,
    _integer_list,
    _mapping,
    _nonnegative_integer,
    _nonnegative_number,
    _positive_integer,
)
from .llm_estimator import _DTYPE_BYTES as _SAFETENSORS_DTYPE_BYTES
from .llm_estimator import _read_safetensors_header
from .llm_estimator import inspect_safetensors_checkpoint


INSPECTION_SCHEMA_VERSION = "fakegpu.diffusion_pipeline_inspection.v1"


PROFILE_SCHEMA_VERSION = "fakegpu.diffusion_profiles.v1"


SUPPORTED_DENOISER_ARCHITECTURES = {"unet", "transformer"}


_CHECKPOINT_VARIANTS = {"bf16", "fp16", "fp32"}


_SHARD_SUFFIX = re.compile(r"-\d{5}-of-\d{5}$")


_FLOAT_SAFETENSORS_DTYPES = {
    "F8_E4M3",
    "F8_E5M2",
    "F16",
    "BF16",
    "F32",
    "F64",
}


_TRANSFORMER_JOINT_CLASSES = {
    "FluxTransformer2DModel",
    "Flux2Transformer2DModel",
    "SD3Transformer2DModel",
}


_PIPELINE_DEFAULTS = {
    "StableDiffusionPipeline": {
        "steps": 50,
        "guidance_scale": 7.5,
        "text_tokens": 77,
    },
    "StableDiffusionXLPipeline": {
        "steps": 50,
        "guidance_scale": 5.0,
        "text_tokens": 77,
    },
    "PixArtAlphaPipeline": {
        "steps": 20,
        "guidance_scale": 4.5,
        "text_tokens": 120,
    },
    "PixArtSigmaPipeline": {
        "steps": 20,
        "guidance_scale": 4.5,
        "text_tokens": 300,
    },
    "StableDiffusion3Pipeline": {
        "steps": 28,
        "guidance_scale": 7.0,
        "text_tokens": 256,
        # encode_prompt pads the CLIP embeddings to tokenizer_max_length and
        # concatenates them before the T5 sequence (torch.cat(..., dim=-2)).
        "clip_prefix": True,
    },
    "FluxPipeline": {
        "steps": 28,
        "guidance_scale": 3.5,
        "text_tokens": 512,
        # FluxPipeline.__init__ hard-codes default_sample_size = 128; the
        # transformer config has no sample_size.
        "default_sample_size": 128,
    },
    "WanPipeline": {
        "steps": 50,
        "guidance_scale": 5.0,
        "text_tokens": 512,
    },
    "CogVideoXPipeline": {
        "steps": 50,
        "guidance_scale": 6.0,
        "text_tokens": 226,
    },
    "HunyuanVideoPipeline": {
        "steps": 50,
        "guidance_scale": 6.0,
        "text_tokens": 256,
    },
}


# Pipeline classes without an entry above borrow these call defaults; reports
# list every input that was filled from them.
_ASSUMED_DEFAULTS_CLASS = "StableDiffusionPipeline"


# default_generation.source values; checked-in profiles omit it (the first).
_DEFAULT_SOURCES = (
    "reference_profile",
    "diffusers_pipeline_call_defaults",
    "assumed_stable_diffusion_pipeline_defaults",
)


# StableDiffusion3Pipeline.__init__ uses this length when it has no tokenizer.
_SD3_FALLBACK_TOKENIZER_MAX_LENGTH = 77


def _sd3_tokenizer_max_length(root: Path) -> int:
    """Return SD3's tokenizer_max_length: the CLIP tokenizer's model_max_length."""
    path = root / "tokenizer" / "tokenizer_config.json"
    if path.is_file():
        value = _read_json_object(path).get("model_max_length")
        if type(value) is int and 0 < value <= 1_000_000:
            return value
    return _SD3_FALLBACK_TOKENIZER_MAX_LENGTH


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DiffusionEstimateError(f"cannot read {path}") from exc
    except json.JSONDecodeError as exc:
        raise DiffusionEstimateError(
            f"invalid JSON in {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise DiffusionEstimateError(f"expected a JSON object in {path}")
    return payload


def _select_component_checkpoint(
    component_dir: Path,
    *,
    weight_variant: str | None,
) -> tuple[list[str], str, str | None]:
    files = sorted(component_dir.glob("*.safetensors"))
    if not files:
        raise DiffusionEstimateError(
            f"no safetensors checkpoint found under {component_dir}"
        )

    families: dict[str, dict[str, Any]] = {}
    for path in files:
        stem = path.name[: -len(".safetensors")]
        family = _SHARD_SUFFIX.sub("", stem)
        parts = family.rsplit(".", 1)
        variant = (
            parts[1]
            if len(parts) == 2 and parts[1] in _CHECKPOINT_VARIANTS
            else None
        )
        families.setdefault(
            family,
            {"variant": variant, "files": []},
        )["files"].append(path.name)

    if weight_variant is not None:
        candidates = [
            family
            for family, metadata in families.items()
            if metadata["variant"] == weight_variant
        ]
    else:
        candidates = [
            family
            for family, metadata in families.items()
            if metadata["variant"] is None
        ]
        if not candidates:
            candidates = list(families)

    if len(candidates) > 1:
        preferred = [
            family
            for family in candidates
            if family in {"diffusion_pytorch_model", "model"}
        ]
        if len(preferred) == 1:
            candidates = preferred
    if len(candidates) != 1:
        choices = ", ".join(sorted(candidates or families))
        requested = weight_variant or "auto"
        raise DiffusionEstimateError(
            f"ambiguous safetensors families under {component_dir} "
            f"for variant {requested!r}: {choices}"
        )

    selected_family = candidates[0]
    metadata = families[selected_family]
    return (
        metadata["files"],
        selected_family,
        metadata["variant"],
    )


def _sample_dimensions(value: Any) -> tuple[int | None, int | None]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value, value
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(
            isinstance(item, int)
            and not isinstance(item, bool)
            and item > 0
            for item in value
        )
    ):
        return int(value[0]), int(value[1])
    return None, None


def _positive_config_value(value: Any) -> int | None:
    if isinstance(value, list):
        values = [
            item
            for item in value
            if isinstance(item, int)
            and not isinstance(item, bool)
            and item > 0
        ]
        return max(values) if values else None
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _layers_per_block(config: Mapping[str, Any]) -> int:
    value = _positive_config_value(config.get("layers_per_block", 1))
    if value is None:
        raise DiffusionEstimateError(
            "layers_per_block must contain positive integers"
        )
    return value


def _per_level_counts(
    value: Any,
    *,
    level_count: int,
    name: str,
) -> list[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return [value] * level_count
    if not isinstance(value, list) or len(value) != level_count:
        raise DiffusionEstimateError(
            f"{name} must be an integer or an array of {level_count} items"
        )
    result: list[int] = []
    for item in value:
        if isinstance(item, list):
            if not item or any(
                not isinstance(entry, int)
                or isinstance(entry, bool)
                or entry < 0
                for entry in item
            ):
                raise DiffusionEstimateError(
                    f"{name} contains invalid nested values"
                )
            result.append(sum(item))
        elif (
            isinstance(item, int)
            and not isinstance(item, bool)
            and item >= 0
        ):
            result.append(item)
        else:
            raise DiffusionEstimateError(
                f"{name} must contain non-negative integers"
            )
    return result


def _config_positive_list(value: Any, name: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise DiffusionEstimateError(
            f"{name} must be a non-empty integer array"
        )
    result: list[int] = []
    for item in value:
        if (
            not isinstance(item, int)
            or isinstance(item, bool)
            or item <= 0
        ):
            raise DiffusionEstimateError(
                f"{name} must contain positive integers"
            )
        result.append(item)
    return result


def _optional_positive_config(
    config: Mapping[str, Any],
    keys: Sequence[str],
) -> int | None:
    for key in keys:
        value = _positive_config_value(config.get(key))
        if value is not None:
            return value
    return None


def _first_positive_config(
    config: Mapping[str, Any],
    keys: Sequence[str],
    description: str,
) -> int:
    value = _optional_positive_config(config, keys)
    if value is None:
        joined = ", ".join(keys)
        raise DiffusionEstimateError(
            f"cannot derive {description}; expected one of {joined}"
        )
    return value


def _component_role_stats(
    components: Mapping[str, Mapping[str, Any]],
    names: Sequence[str],
) -> dict[str, Any]:
    parameter_count = 0
    checkpoint_bytes = 0
    dtype_bytes: dict[str, int] = {}
    for name in names:
        checkpoint = components[name]["checkpoint"]
        parameter_count += checkpoint["parameter_count"]
        checkpoint_bytes += checkpoint["checkpoint_bytes"]
        for dtype, byte_count in checkpoint["dtype_bytes"].items():
            dtype_bytes[dtype] = dtype_bytes.get(dtype, 0) + byte_count
    return {
        "parameter_count": parameter_count,
        "checkpoint_bytes": checkpoint_bytes,
        "dtype_bytes": dict(sorted(dtype_bytes.items())),
    }


def _runtime_checkpoint_bytes(
    *,
    parameter_count: int,
    dtype_bytes: Mapping[str, Any],
    runtime_float_bytes: int,
) -> int:
    if not dtype_bytes:
        return parameter_count * runtime_float_bytes
    accounted_parameters = 0
    runtime_bytes = 0
    for dtype, raw_byte_count in dtype_bytes.items():
        byte_count = int(raw_byte_count)
        storage_width = _SAFETENSORS_DTYPE_BYTES.get(str(dtype))
        if storage_width is None or byte_count % storage_width:
            return parameter_count * runtime_float_bytes
        dtype_parameters = byte_count // storage_width
        accounted_parameters += dtype_parameters
        runtime_bytes += (
            dtype_parameters * runtime_float_bytes
            if str(dtype) in _FLOAT_SAFETENSORS_DTYPES
            else byte_count
        )
    if accounted_parameters > parameter_count:
        raise DiffusionEstimateError(
            "checkpoint dtype byte counts exceed parameter count"
        )
    return (
        runtime_bytes
        + (parameter_count - accounted_parameters)
        * runtime_float_bytes
    )


def _vae_sdpa_low_precision_parameter_count(
    directory: Path, files: Sequence[str]
) -> int:
    """Count the floating tensors SDXL keeps at load dtype when upcasting.

    StableDiffusionXLPipeline.upcast_vae restores these three modules to the
    original dtype when the VAE uses SDPA. The remaining VAE modules use FP32.
    The full checkpoint has already passed header validation before this scan.
    """
    prefixes = ("post_quant_conv.", "decoder.conv_in.", "decoder.mid_block.")
    return sum(
        math.prod(metadata["shape"])
        for filename in files
        for name, metadata in _read_safetensors_header(directory / filename).items()
        if name != "__metadata__"
        and name.startswith(prefixes)
        and metadata["dtype"] in _FLOAT_SAFETENSORS_DTYPES
    )


def _local_unet_profile(
    *,
    config: Mapping[str, Any],
    model_class: str,
    stats: Mapping[str, Any],
    conditioning_width: int,
) -> dict[str, Any]:
    channels = _config_positive_list(
        config.get("block_out_channels"),
        "denoiser.block_out_channels",
    )
    level_count = len(channels)
    down_block_types = list(config.get("down_block_types") or [])
    heads = _per_level_counts(
        config.get("num_attention_heads")
        or config.get("attention_head_dim")
        or 1,
        level_count=level_count,
        name="denoiser attention heads",
    )
    transformer_layers = _per_level_counts(
        config.get("transformer_layers_per_block") or 1,
        level_count=level_count,
        name="denoiser transformer layers",
    )
    deepest_heads = heads[-1]
    if len(down_block_types) == level_count:
        for index, block_type in enumerate(down_block_types):
            if "Attn" not in str(block_type):
                heads[index] = 0
                transformer_layers[index] = 0
    layers_by_level = _per_level_counts(
        config.get("layers_per_block") or 1,
        level_count=level_count,
        name="denoiser layers per block",
    )
    profile = {
        "architecture": "unet",
        "model_class": model_class,
        "guidance_mode": "classifier_free",
        "parameter_count": int(stats["parameter_count"]),
        "checkpoint_bytes": int(stats["checkpoint_bytes"]),
        "checkpoint_dtype_bytes": stats["dtype_bytes"],
        "block_out_channels": channels,
        "layers_per_block": max(layers_by_level),
        "layers_per_block_by_level": layers_by_level,
        "attention_heads": heads,
        "transformer_layers_per_block": transformer_layers,
        "cross_attention_dim": conditioning_width,
    }
    # Preserve nondefault attention semantics without changing reports for
    # ordinary SD/SDXL configurations that already use these defaults.
    only_cross = config.get("only_cross_attention", False)
    if isinstance(only_cross, bool):
        only_cross = [only_cross] * level_count
    if (
        not isinstance(only_cross, (list, tuple))
        or len(only_cross) != level_count
        or any(type(value) is not bool for value in only_cross)
    ):
        raise DiffusionEstimateError(
            "denoiser.only_cross_attention must be a boolean or one boolean per level"
        )
    if any(only_cross):
        profile["only_cross_attention_by_level"] = list(only_cross)
        # UNetMidBlock2DCrossAttn does not forward only_cross_attention to
        # Transformer2DModel: its attn1 remains self-attention.
        if config.get("mid_block_type", "UNetMidBlock2DCrossAttn") == "UNetMidBlock2DCrossAttn":
            profile["mid_block_attention_heads"] = deepest_heads
    upcast_attention = config.get("upcast_attention")
    if upcast_attention is not None and type(upcast_attention) is not bool:
        raise DiffusionEstimateError("denoiser.upcast_attention must be a boolean or null")
    if upcast_attention:
        profile["upcast_attention"] = True
    standard_down = {"DownBlock2D", "CrossAttnDownBlock2D"}
    standard_up = {"UpBlock2D", "CrossAttnUpBlock2D"}
    if (
        config.get("dual_cross_attention", False)
        or config.get("attention_type", "default") != "default"
        or any(block not in standard_down for block in down_block_types)
        or any(block not in standard_up for block in config.get("up_block_types") or [])
        or config.get("mid_block_type", "UNetMidBlock2DCrossAttn")
        not in {None, "UNetMidBlock2DCrossAttn"}
    ):
        profile["standard_transformer_attention"] = False
    return profile


def _local_transformer_profile(
    *,
    config: Mapping[str, Any],
    model_class: str,
    stats: Mapping[str, Any],
    latent_channels: int,
    has_conditioning: bool,
) -> dict[str, Any]:
    heads = _first_positive_config(
        config,
        ("num_attention_heads", "attention_heads", "num_heads"),
        "transformer attention heads",
    )
    head_dim = _optional_positive_config(
        config,
        ("attention_head_dim", "head_dim"),
    )
    if head_dim is None:
        inner_dim = _first_positive_config(
            config,
            ("inner_dim", "hidden_size"),
            "transformer hidden width",
        )
        if inner_dim % heads:
            raise DiffusionEstimateError(
                "transformer hidden width is not divisible by its heads"
            )
        head_dim = inner_dim // heads
    layers = _first_positive_config(
        config,
        ("num_layers", "num_hidden_layers", "depth"),
        "transformer layer count",
    )
    single_layers = _optional_positive_config(
        config,
        ("num_single_layers",),
    ) or 0
    raw_patch_size = config.get("patch_size")
    temporal_patch_size = _optional_positive_config(config, ("patch_size_t", "temporal_patch_size"))
    if (
        isinstance(raw_patch_size, list)
        and len(raw_patch_size) == 3
        and all(
            isinstance(item, int) and not isinstance(item, bool) and item > 0
            for item in raw_patch_size
        )
    ):
        temporal_patch_size = int(raw_patch_size[0])
        patch_size = max(int(raw_patch_size[1]), int(raw_patch_size[2]))
    else:
        patch_size = _first_positive_config(
            config,
            ("patch_size",),
            "transformer patch size",
        )
    in_channels = _first_positive_config(
        config,
        ("in_channels",),
        "transformer input channels",
    )
    packing_factor = 1
    if model_class.startswith("Flux") and in_channels > latent_channels:
        ratio = in_channels // latent_channels
        candidate = math.isqrt(ratio)
        if (
            in_channels % latent_channels == 0
            and candidate * candidate == ratio
        ):
            packing_factor = candidate

    if (
        model_class in _TRANSFORMER_JOINT_CLASSES
        or config.get("joint_attention_dim") is not None
    ):
        attention_pattern = "joint"
    elif has_conditioning:
        attention_pattern = "cross"
    else:
        attention_pattern = "self"
    guidance_mode = (
        "embedded"
        if model_class.startswith("Flux")
        else "classifier_free"
        if has_conditioning
        else "none"
    )
    mlp_ratio = config.get("mlp_ratio")
    profile = {
        "architecture": "transformer",
        "model_class": model_class,
        "attention_pattern": attention_pattern,
        "guidance_mode": guidance_mode,
        "parameter_count": int(stats["parameter_count"]),
        "checkpoint_bytes": int(stats["checkpoint_bytes"]),
        "checkpoint_dtype_bytes": stats["dtype_bytes"],
        "num_layers": layers,
        "num_single_layers": single_layers,
        "attention_heads": heads,
        "attention_head_dim": head_dim,
        "patch_size": patch_size,
        "packing_factor": packing_factor,
        "mlp_ratio": float(4.0 if mlp_ratio is None else mlp_ratio),
        "cross_attention_dim": _optional_positive_config(
            config,
            (
                "joint_attention_dim",
                "cross_attention_dim",
                "caption_projection_dim",
            ),
        )
        or heads * head_dim,
    }
    if temporal_patch_size is not None:
        profile["temporal_patch_size"] = temporal_patch_size
    return profile


def _local_profile(
    *,
    root: Path,
    pipeline_class: str,
    declared: Mapping[str, Mapping[str, Any]],
    components: Mapping[str, Mapping[str, Any]],
    role_names: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    denoiser_name = role_names["denoiser"][0]
    vae_name = role_names["vae"][0]
    denoiser_component = declared[denoiser_name]
    vae_component = declared[vae_name]
    denoiser_config = denoiser_component["config"]
    vae_config = vae_component["config"]

    vae_channels = _config_positive_list(
        vae_config.get("block_out_channels"),
        "vae.block_out_channels",
    )
    latent_channels = _first_positive_config(
        vae_config,
        ("latent_channels", "z_channels"),
        "VAE latent channels",
    )
    latent_scale = 2 ** (len(vae_channels) - 1)
    vae_stats = _component_role_stats(
        components,
        role_names["vae"],
    )
    denoiser_stats = _component_role_stats(
        components,
        role_names["denoiser"],
    )
    conditioning_stats = _component_role_stats(
        components,
        role_names["conditioning"],
    )

    text_widths: list[int] = []
    text_layers: list[int] = []
    text_capacities: list[int] = []
    for component_name in role_names["conditioning"]:
        config = declared[component_name]["config"]
        width = _optional_positive_config(
            config,
            ("hidden_size", "d_model", "projection_dim"),
        )
        layers = _optional_positive_config(
            config,
            (
                "num_hidden_layers",
                "num_layers",
                "num_decoder_layers",
            ),
        )
        capacity = _optional_positive_config(
            config,
            (
                "max_position_embeddings",
                "n_positions",
                "model_max_length",
            ),
        )
        if width is not None:
            text_widths.append(width)
        if layers is not None:
            text_layers.append(layers)
        if capacity is not None and capacity <= 1_000_000:
            text_capacities.append(capacity)

    known_pipeline = pipeline_class in _PIPELINE_DEFAULTS
    pipeline_defaults = _PIPELINE_DEFAULTS[
        pipeline_class if known_pipeline else _ASSUMED_DEFAULTS_CLASS
    ]
    default_tokens = pipeline_defaults["text_tokens"]
    maximum_tokens = max([default_tokens, *text_capacities])
    prefix_tokens = 0
    if pipeline_defaults.get("clip_prefix"):
        prefix_tokens = _sd3_tokenizer_max_length(root)
        if "text_encoder_3" not in role_names["conditioning"]:
            # Without text_encoder_3, _get_t5_prompt_embeds returns zeros of
            # tokenizer_max_length tokens and ignores max_sequence_length.
            default_tokens = maximum_tokens = prefix_tokens
    conditioning_width = _optional_positive_config(
        denoiser_config,
        (
            "joint_attention_dim",
            "cross_attention_dim",
            "caption_projection_dim",
            "encoder_hid_dim",
        ),
    )
    if conditioning_width is None:
        if role_names["conditioning"] and not text_widths:
            raise DiffusionEstimateError(
                "could not determine the conditioning width: none of the "
                "pipeline's text encoder config(s) declare hidden_size, "
                "d_model, or projection_dim, and the denoiser config does "
                "not declare joint_attention_dim/cross_attention_dim/"
                "caption_projection_dim/encoder_hid_dim"
            )
        conditioning_width = max(text_widths, default=1)
    encoder_width = max(text_widths, default=conditioning_width)
    encoder_layers = max(text_layers, default=1)

    configured_class = str(
        denoiser_config.get("_class_name")
        or denoiser_component["class_name"]
    )
    if "UNet" in configured_class:
        denoiser = _local_unet_profile(
            config=denoiser_config,
            model_class=configured_class,
            stats=denoiser_stats,
            conditioning_width=conditioning_width,
        )
        packing_factor = 1
    elif "Transformer" in configured_class:
        denoiser = _local_transformer_profile(
            config=denoiser_config,
            model_class=configured_class,
            stats=denoiser_stats,
            latent_channels=latent_channels,
            has_conditioning=bool(role_names["conditioning"]),
        )
        packing_factor = int(denoiser["packing_factor"])
    else:
        raise DiffusionEstimateError(
            f"unsupported denoiser class {configured_class!r}"
        )

    sample_height, sample_width = _sample_dimensions(
        denoiser_config.get("sample_size")
    )
    if "default_sample_size" in pipeline_defaults:
        # The pipeline's own default is in latent pixels: height is
        # default_sample_size * vae_scale_factor, without token packing.
        sample_height = sample_width = pipeline_defaults["default_sample_size"]
        packing_factor = 1
    default_height = (
        sample_height * latent_scale * packing_factor
        if sample_height is not None
        else None
    )
    default_width = (
        sample_width * latent_scale * packing_factor
        if sample_width is not None
        else None
    )

    return {
        "display_name": root.name,
        "pipeline_class": pipeline_class,
        "status": "local-inspected",
        "default_generation": {
            "height": default_height,
            "width": default_width,
            "steps": pipeline_defaults["steps"],
            "guidance_scale": pipeline_defaults["guidance_scale"],
            "source": (
                "diffusers_pipeline_call_defaults"
                if known_pipeline
                else "assumed_stable_diffusion_pipeline_defaults"
            ),
        },
        "latent": {
            "scale_factor": latent_scale,
            "channels": latent_channels,
        },
        "conditioning": {
            "enabled": bool(role_names["conditioning"]),
            "parameter_count": conditioning_stats[
                "parameter_count"
            ],
            "checkpoint_bytes": conditioning_stats[
                "checkpoint_bytes"
            ],
            "checkpoint_dtype_bytes": conditioning_stats[
                "dtype_bytes"
            ],
            "max_tokens": maximum_tokens,
            "default_tokens": default_tokens,
            **(
                {"denoiser_prefix_tokens": prefix_tokens} if prefix_tokens else {}
            ),
            "width": conditioning_width,
            "encoder_width": encoder_width,
            "layers": encoder_layers,
            "components": list(role_names["conditioning"]),
        },
        "denoiser": denoiser,
        "vae": {
            "parameter_count": vae_stats["parameter_count"],
            "checkpoint_bytes": vae_stats["checkpoint_bytes"],
            "checkpoint_dtype_bytes": vae_stats["dtype_bytes"],
            "block_out_channels": vae_channels,
            "layers_per_block": _layers_per_block(vae_config),
            # AutoencoderKL.enable_tiling() tiles at config.sample_size.
            **(
                {"sample_size": vae_config["sample_size"]}
                if type(vae_config.get("sample_size")) is int
                and vae_config["sample_size"] > 0
                else {}
            ),
            "model_class": str(
                vae_config.get("_class_name")
                or vae_component["class_name"]
            ),
            **(
                {
                    "force_upcast": vae_config.get("force_upcast", True),
                    "sdpa_low_precision_parameter_count": components[vae_name][
                        "checkpoint"
                    ]["sdpa_low_precision_parameter_count"],
                }
                if pipeline_class == "StableDiffusionXLPipeline"
                else {}
            ),
        },
        "source": {
            "repository": str(root),
            "revision": "local",
            "parameter_source": "selected local safetensors headers",
        },
    }


def _validate_profile(
    profile_id: str,
    profile: Mapping[str, Any],
    *,
    allow_local: bool = False,
) -> None:
    for key in (
        "display_name",
        "pipeline_class",
        "status",
        "default_generation",
        "latent",
        "conditioning",
        "denoiser",
        "vae",
        "source",
    ):
        if key not in profile:
            raise DiffusionEstimateError(
                f"diffusion profile {profile_id!r} is missing {key!r}"
            )
    allowed_statuses = {"reference", "synthetic"}
    if allow_local:
        allowed_statuses.add("local-inspected")
    if profile["status"] not in allowed_statuses:
        raise DiffusionEstimateError(
            f"diffusion profile {profile_id!r} has invalid status"
        )
    defaults = _mapping(profile["default_generation"])
    latent = _mapping(profile["latent"])
    conditioning = _mapping(profile["conditioning"])
    denoiser = _mapping(profile["denoiser"])
    vae = _mapping(profile["vae"])
    if "force_upcast" in vae and not isinstance(vae["force_upcast"], bool):
        raise DiffusionEstimateError("vae.force_upcast must be a boolean")
    if "sample_size" in vae:
        _positive_integer(vae["sample_size"], "vae.sample_size")
    if "sdpa_low_precision_parameter_count" in vae:
        retained_parameters = _nonnegative_integer(
            vae["sdpa_low_precision_parameter_count"],
            "vae.sdpa_low_precision_parameter_count",
        )
        if retained_parameters > _positive_integer(
            vae.get("parameter_count"), "vae.parameter_count"
        ):
            raise DiffusionEstimateError(
                "vae.sdpa_low_precision_parameter_count exceeds VAE parameter count"
            )
    for name, value in (
        ("default_generation.height", defaults.get("height")),
        ("default_generation.width", defaults.get("width")),
        ("default_generation.steps", defaults.get("steps")),
        ("latent.scale_factor", latent.get("scale_factor")),
        ("latent.channels", latent.get("channels")),
        (
            "conditioning.parameter_count",
            conditioning.get("parameter_count"),
        ),
        ("conditioning.max_tokens", conditioning.get("max_tokens")),
        ("conditioning.width", conditioning.get("width")),
        ("conditioning.layers", conditioning.get("layers")),
        ("denoiser.parameter_count", denoiser.get("parameter_count")),
        ("vae.parameter_count", vae.get("parameter_count")),
        ("vae.layers_per_block", vae.get("layers_per_block")),
    ):
        try:
            if (
                allow_local
                and name in {
                    "default_generation.height",
                    "default_generation.width",
                }
                and value is None
            ):
                continue
            if allow_local and name == "conditioning.parameter_count":
                _nonnegative_integer(value, name)
            else:
                _positive_integer(value, name)
        except DiffusionEstimateError as exc:
            raise DiffusionEstimateError(
                f"diffusion profile {profile_id!r}: {exc}"
            ) from exc
    _nonnegative_number(
        defaults.get("guidance_scale"),
        "default_generation.guidance_scale",
    )
    default_tokens = int(
        conditioning.get("default_tokens", conditioning["max_tokens"])
    )
    if default_tokens <= 0 or default_tokens > int(
        conditioning["max_tokens"]
    ):
        raise DiffusionEstimateError(
            f"diffusion profile {profile_id!r}: "
            "conditioning.default_tokens must be in [1, max_tokens]"
        )
    _nonnegative_integer(
        conditioning.get("denoiser_prefix_tokens", 0),
        "conditioning.denoiser_prefix_tokens",
    )
    if defaults.get("source", _DEFAULT_SOURCES[0]) not in _DEFAULT_SOURCES:
        raise DiffusionEstimateError(
            f"diffusion profile {profile_id!r}: invalid default_generation.source"
        )
    architecture = str(denoiser.get("architecture") or "")
    if architecture not in SUPPORTED_DENOISER_ARCHITECTURES:
        raise DiffusionEstimateError(
            f"diffusion profile {profile_id!r}: unsupported denoiser "
            f"architecture {architecture!r}"
        )
    guidance_mode = str(
        denoiser.get("guidance_mode") or "classifier_free"
    )
    if guidance_mode not in {"classifier_free", "embedded", "none"}:
        raise DiffusionEstimateError(
            f"diffusion profile {profile_id!r}: invalid guidance_mode"
        )
    if architecture == "unet":
        _positive_integer(
            denoiser.get("layers_per_block"),
            "denoiser.layers_per_block",
        )
        block_channels = _integer_list(
            denoiser.get("block_out_channels"),
            "denoiser.block_out_channels",
            _positive_integer,
        )
        attention_heads = _integer_list(
            denoiser.get("attention_heads"),
            "denoiser.attention_heads",
            _nonnegative_integer,
        )
        transformer_layers = _integer_list(
            denoiser.get("transformer_layers_per_block"),
            "denoiser.transformer_layers_per_block",
            _nonnegative_integer,
        )
        if not (
            len(block_channels)
            == len(attention_heads)
            == len(transformer_layers)
        ):
            raise DiffusionEstimateError(
                f"diffusion profile {profile_id!r}: denoiser block "
                "arrays must have equal lengths"
            )
        _positive_integer(
            denoiser.get("cross_attention_dim"),
            "denoiser.cross_attention_dim",
        )
    else:
        for name in (
            "num_layers",
            "attention_heads",
            "attention_head_dim",
            "patch_size",
            "packing_factor",
        ):
            _positive_integer(
                denoiser.get(name),
                f"denoiser.{name}",
            )
        _nonnegative_integer(
            denoiser.get("num_single_layers", 0),
            "denoiser.num_single_layers",
        )
        if denoiser.get("attention_pattern") not in {
            "self",
            "cross",
            "joint",
        }:
            raise DiffusionEstimateError(
                f"diffusion profile {profile_id!r}: invalid transformer "
                "attention_pattern"
            )
    _integer_list(
        vae.get("block_out_channels"),
        "vae.block_out_channels",
        _positive_integer,
    )
    scale = int(latent["scale_factor"])
    if (
        defaults.get("height") is not None
        and defaults.get("width") is not None
        and (
            int(defaults["height"]) % scale != 0
            or int(defaults["width"]) % scale != 0
        )
    ):
        raise DiffusionEstimateError(
            f"diffusion profile {profile_id!r}: default dimensions "
            "must be divisible by latent.scale_factor"
        )
    source = _mapping(profile["source"])
    for key in ("repository", "revision", "parameter_source"):
        if not isinstance(source.get(key), str) or not source[key]:
            raise DiffusionEstimateError(
                f"diffusion profile {profile_id!r}: "
                f"source.{key} must be a non-empty string"
            )


def load_diffusion_profiles(
    path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load and validate checked-in diffusion reference profiles."""

    profile_path = (
        Path(path).expanduser().resolve()
        if path is not None
        else (
            Path(__file__).resolve().parent
            / "data"
            / "diffusion_profiles.json"
        )
    )
    try:
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DiffusionEstimateError(
            f"cannot read diffusion profiles: {profile_path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise DiffusionEstimateError(
            f"invalid diffusion profile JSON: {profile_path}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise DiffusionEstimateError(
            "diffusion profile root must be an object"
        )
    if payload.get("schema_version") != PROFILE_SCHEMA_VERSION:
        raise DiffusionEstimateError(
            "unsupported diffusion profile schema"
        )
    profiles = payload.get("profiles")
    if not isinstance(profiles, Mapping) or not profiles:
        raise DiffusionEstimateError(
            "diffusion profiles must be a non-empty object"
        )

    validated: dict[str, dict[str, Any]] = {}
    for profile_id, raw_profile in profiles.items():
        if not isinstance(profile_id, str) or not profile_id:
            raise DiffusionEstimateError(
                "diffusion profile IDs must be non-empty strings"
            )
        if not isinstance(raw_profile, Mapping):
            raise DiffusionEstimateError(
                f"diffusion profile {profile_id!r} must be an object"
            )
        profile = dict(raw_profile)
        _validate_profile(profile_id, profile)
        profile["id"] = profile_id
        validated[profile_id] = profile
    return validated


def inspect_diffusion_pipeline(
    model_dir: str | Path,
    *,
    weight_variant: str | None = None,
) -> dict[str, Any]:
    """Inspect a local Diffusers pipeline without importing model code.

    Pipeline and architecture metadata come from JSON configuration files.
    Parameter and checkpoint byte counts come from safetensors headers; tensor
    payloads are never materialized.
    """

    root = Path(model_dir).expanduser().resolve()
    if not root.is_dir():
        raise DiffusionEstimateError(
            f"diffusion model directory does not exist: {root}"
        )
    if weight_variant is not None:
        weight_variant = str(weight_variant).lower()
        if weight_variant not in _CHECKPOINT_VARIANTS:
            raise DiffusionEstimateError(
                "weight_variant must be bf16, fp16, or fp32"
            )

    model_index_path = root / "model_index.json"
    model_index = _read_json_object(model_index_path)
    pipeline_class = str(model_index.get("_class_name") or "")
    if not pipeline_class:
        raise DiffusionEstimateError(
            f"missing _class_name in {model_index_path}"
        )

    declared: dict[str, dict[str, Any]] = {}
    for component_name, declaration in model_index.items():
        if (
            component_name.startswith("_")
            or not isinstance(declaration, list)
            or len(declaration) < 2
            or not isinstance(declaration[1], str)
        ):
            continue
        component_dir = root / component_name
        config_path = component_dir / "config.json"
        if not config_path.is_file():
            continue
        declared[component_name] = {
            "name": component_name,
            "class_name": declaration[1],
            "config": _read_json_object(config_path),
            "config_path": config_path,
            "directory": component_dir,
        }

    denoiser_names = [
        name
        for name, component in declared.items()
        if name in {"unet", "transformer"}
        or "UNet" in component["class_name"]
        or "Transformer" in component["class_name"]
    ]
    if len(denoiser_names) != 1:
        raise DiffusionEstimateError(
            "expected exactly one UNet or 2D transformer component in "
            f"{model_index_path}; found {denoiser_names}"
        )
    denoiser_name = denoiser_names[0]

    vae_names = [
        name
        for name, component in declared.items()
        if name == "vae"
        or "Autoencoder" in component["class_name"]
        or "VQModel" in component["class_name"]
    ]
    if len(vae_names) != 1:
        raise DiffusionEstimateError(
            "expected exactly one VAE component in "
            f"{model_index_path}; found {vae_names}"
        )
    vae_name = vae_names[0]

    conditioning_names = sorted(
        name
        for name, component in declared.items()
        if name.startswith("text_encoder")
        or "TextModel" in component["class_name"]
        or "T5Encoder" in component["class_name"]
    )
    role_names = {
        "conditioning": conditioning_names,
        "denoiser": [denoiser_name],
        "vae": [vae_name],
    }

    components: dict[str, dict[str, Any]] = {}
    for role, component_names in role_names.items():
        for component_name in component_names:
            component = declared[component_name]
            selected_files, selected_family, selected_variant = (
                _select_component_checkpoint(
                    component["directory"],
                    weight_variant=weight_variant,
                )
            )
            try:
                checkpoint = inspect_safetensors_checkpoint(
                    component["directory"],
                    files=selected_files,
                )
                if role == "vae" and pipeline_class == "StableDiffusionXLPipeline":
                    checkpoint["sdpa_low_precision_parameter_count"] = (
                        _vae_sdpa_low_precision_parameter_count(
                            component["directory"], selected_files
                        )
                    )
            except (OSError, ValueError) as exc:
                raise DiffusionEstimateError(
                    f"cannot inspect {component_name!r}: {exc}"
                ) from exc
            checkpoint["selected_family"] = selected_family
            checkpoint["selected_variant"] = selected_variant
            components[component_name] = {
                "role": role,
                "class_name": component["class_name"],
                "config_path": str(
                    component["config_path"].relative_to(root)
                ),
                "checkpoint": checkpoint,
            }

    profile = _local_profile(
        root=root,
        pipeline_class=pipeline_class,
        declared=declared,
        components=components,
        role_names=role_names,
    )
    _validate_profile(root.name, profile, allow_local=True)
    return {
        "schema_version": INSPECTION_SCHEMA_VERSION,
        "model_dir": str(root),
        "pipeline_class": pipeline_class,
        "weight_variant": weight_variant or "auto",
        "roles": role_names,
        "components": components,
        "architecture": {
            "family": profile["denoiser"]["architecture"],
            "model_class": profile["denoiser"]["model_class"],
            "attention_pattern": profile["denoiser"].get(
                "attention_pattern"
            ),
            "guidance_mode": profile["denoiser"]["guidance_mode"],
        },
        "profile": profile,
        "evidence": {
            "pipeline": "model_index.json",
            "architecture": "component config.json files",
            "weights": "selected safetensors headers",
            "tensor_payloads_loaded": False,
        },
    }


def _inspect_aux_safetensors(
    target: str | Path,
    *,
    kind: str,
    runtime_float_bytes: int,
) -> tuple[Path, dict[str, Any], int]:
    """Inspect a LoRA or ControlNet directory/file via safetensors headers only."""

    path = Path(target).expanduser().resolve()
    if path.is_file():
        if path.suffix != ".safetensors":
            raise DiffusionEstimateError(
                f"{kind} file must be a .safetensors checkpoint: {path}"
            )
        try:
            checkpoint = inspect_safetensors_checkpoint(
                path.parent,
                files=[path.name],
            )
        except (OSError, ValueError) as exc:
            raise DiffusionEstimateError(
                f"cannot inspect {kind} checkpoint {path}: {exc}"
            ) from exc
        config_dir = path.parent
    elif path.is_dir():
        try:
            checkpoint = inspect_safetensors_checkpoint(path)
        except (OSError, ValueError) as exc:
            raise DiffusionEstimateError(
                f"cannot inspect {kind} directory {path}: {exc}"
            ) from exc
        config_dir = path
    else:
        raise DiffusionEstimateError(f"{kind} path does not exist: {path}")

    runtime_bytes = _runtime_checkpoint_bytes(
        parameter_count=int(checkpoint["parameter_count"]),
        dtype_bytes=checkpoint["dtype_bytes"],
        runtime_float_bytes=runtime_float_bytes,
    )
    return config_dir, checkpoint, runtime_bytes


def inspect_diffusion_lora(
    lora_dir: str | Path,
    *,
    runtime_float_bytes: int = 2,
) -> dict[str, Any]:
    """Inspect a diffusion LoRA adapter via safetensors headers without loading payloads."""

    config_dir, checkpoint, runtime_bytes = _inspect_aux_safetensors(
        lora_dir,
        kind="LoRA",
        runtime_float_bytes=runtime_float_bytes,
    )
    rank: int | None = None
    for config_name in ("adapter_config.json", "config.json"):
        cfg_path = config_dir / config_name
        if cfg_path.is_file():
            cfg = _read_json_object(cfg_path)
            raw_rank = cfg.get("r", cfg.get("lora_rank"))
            if isinstance(raw_rank, int) and not isinstance(raw_rank, bool) and raw_rank > 0:
                rank = raw_rank
            break
    return {
        "path": str(Path(lora_dir).expanduser().resolve()),
        "rank": rank,
        "parameter_count": int(checkpoint["parameter_count"]),
        "checkpoint_bytes": int(checkpoint["checkpoint_bytes"]),
        "runtime_bytes": int(runtime_bytes),
        "dtype_bytes": dict(checkpoint["dtype_bytes"]),
        "source": "safetensors_headers",
    }


def inspect_diffusion_controlnet(
    controlnet_dir: str | Path,
    *,
    runtime_float_bytes: int = 2,
) -> dict[str, Any]:
    """Inspect a ControlNet module via safetensors headers without loading payloads."""

    config_dir, checkpoint, runtime_bytes = _inspect_aux_safetensors(
        controlnet_dir,
        kind="ControlNet",
        runtime_float_bytes=runtime_float_bytes,
    )
    model_class: str | None = None
    cfg_path = config_dir / "config.json"
    if cfg_path.is_file():
        cfg = _read_json_object(cfg_path)
        raw_class = cfg.get("_class_name")
        if isinstance(raw_class, str) and raw_class:
            model_class = raw_class
    return {
        "path": str(Path(controlnet_dir).expanduser().resolve()),
        "model_class": model_class,
        "parameter_count": int(checkpoint["parameter_count"]),
        "checkpoint_bytes": int(checkpoint["checkpoint_bytes"]),
        "runtime_bytes": int(runtime_bytes),
        "dtype_bytes": dict(checkpoint["dtype_bytes"]),
        "source": "safetensors_headers",
    }
