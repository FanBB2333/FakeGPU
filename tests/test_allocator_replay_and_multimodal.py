from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest

from fakegpu._allocator_replay import (
    RELIABILITY_LABEL,
    SCHEMA_VERSION as REPLAY_SCHEMA_VERSION,
    MemoryEvent,
    replay_allocator_events,
)
from fakegpu.diffusion_estimator import (
    estimate_diffusion_generation,
    main as diffusion_main,
)
from fakegpu.llm_cli import main as llm_main
from fakegpu.llm_estimator import (
    VISION_ESTIMATE_WARNING,
    estimate_decoder_inference,
)
from fakegpu.serving_plan import (
    estimate_serving_plan,
    estimate_serving_request_set,
    main as serving_main,
)
from fakegpu.training_plan import (
    estimate_training_plan,
    main as training_main,
    normalize_training_config,
)


def _write_safetensors(
    path: Path,
    *,
    tensors: dict[str, tuple[str, list[int]]],
) -> None:
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4}
    offset = 0
    header: dict[str, object] = {}
    for name, (dtype, shape) in tensors.items():
        nbytes = math.prod(shape) * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0" * offset)


def _write_decoder_model(
    root: Path,
    *,
    num_hidden_layers: int = 8,
    hidden_size: int = 512,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 4,
    head_dim: int = 128,
    intermediate_size: int = 1024,
    vocab_size: int = 1024,
    extra_config: dict[str, object] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config: dict[str, object] = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "torch_dtype": "bfloat16",
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
    }
    if extra_config:
        config.update(extra_config)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _write_safetensors(
        root / "model.safetensors",
        tensors={
            "model.embed_tokens.weight": ("BF16", [vocab_size, hidden_size]),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [intermediate_size, hidden_size]),
            "lm_head.weight": ("BF16", [vocab_size, hidden_size]),
        },
    )
    return root


# ---------------------------------------------------------------------------
# 1. Allocator replay core tests
# ---------------------------------------------------------------------------


def test_replay_allocator_events_fragmentation_and_expandable_segments() -> None:
    mb = 1024 * 1024
    # Simulate 8 layers of growing dynamic KV tensors crossing 2 MiB rounding
    # boundaries above the 10 MiB large-allocation threshold.
    events: list[MemoryEvent] = []
    seq = 0
    num_layers = 8
    base_size = 12 * mb
    step_inc = 2 * mb + 4096

    # Initial prefill KV allocations
    for layer in range(num_layers):
        seq += 1
        events.append(
            MemoryEvent(
                seq=seq,
                phase="prefill",
                op="alloc",
                size_bytes=base_size,
                tag="kv_cache",
                lifetime_id=f"kv_{layer}_s0",
            )
        )

    # Multiple decode growth steps: allocate larger tensor before freeing old
    for step in range(1, 5):
        size = base_size + step * step_inc
        for layer in range(num_layers):
            seq += 1
            events.append(
                MemoryEvent(
                    seq=seq,
                    phase="decode",
                    op="alloc",
                    size_bytes=size,
                    tag="kv_cache",
                    lifetime_id=f"kv_{layer}_s{step}",
                )
            )
            seq += 1
            events.append(
                MemoryEvent(
                    seq=seq,
                    phase="decode",
                    op="free",
                    size_bytes=0,
                    tag="kv_cache",
                    lifetime_id=f"kv_{layer}_s{step - 1}",
                )
            )

    default_res = replay_allocator_events(
        events,
        device_memory_bytes=16 * 1024**3,
        alloc_conf=None,
    )
    expandable_res = replay_allocator_events(
        events,
        device_memory_bytes=16 * 1024**3,
        alloc_conf="expandable_segments:True",
    )

    assert default_res["schema_version"] == REPLAY_SCHEMA_VERSION
    assert default_res["reliability"] == RELIABILITY_LABEL
    assert default_res["oom_triggered"] is False
    assert default_res["simulated_reserved_peak_bytes"] > default_res["allocated_peak_bytes"]
    assert default_res["fragmentation_overhead_bytes"] == (
        default_res["simulated_reserved_peak_bytes"] - default_res["allocated_peak_bytes"]
    )
    assert default_res["fragmentation_ratio"] > 0.0
    assert default_res["segment_count"] > 0
    assert default_res["expandable_segments"] is False

    assert expandable_res["oom_triggered"] is False
    assert expandable_res["expandable_segments"] is True
    assert expandable_res["alloc_conf"] == "expandable_segments:True"
    # Expandable segments coalesce virtual regions and reduce reserved overhead.
    assert (
        expandable_res["simulated_reserved_peak_bytes"]
        < default_res["simulated_reserved_peak_bytes"]
    )
    assert [p["phase"] for p in default_res["phases"]] == ["prefill", "decode"]


def test_replay_allocator_events_catches_oom_cleanly() -> None:
    mb = 1024 * 1024
    events = [
        MemoryEvent(seq=1, phase="model_load", op="alloc", size_bytes=64 * mb, tag="weights", lifetime_id="w"),
        MemoryEvent(seq=2, phase="prefill", op="alloc", size_bytes=128 * mb, tag="prefill_attn", lifetime_id="a"),
        MemoryEvent(seq=3, phase="decode", op="alloc", size_bytes=16 * mb, tag="decode_tmp", lifetime_id="d"),
    ]
    res = replay_allocator_events(events, device_memory_bytes=128 * mb)
    assert res["oom_triggered"] is True
    assert res["oom_phase"] == "prefill"
    assert res["oom_tag"] == "prefill_attn"
    assert res["oom_requested_bytes"] == 128 * mb
    assert res["events_replayed"] == 1
    assert res["events_total"] == 3


def test_replay_allocator_events_empty_cache_and_record_stream() -> None:
    mb = 1024 * 1024
    events = [
        MemoryEvent(seq=1, phase="step", op="alloc", size_bytes=32 * mb, tag="buf", stream_id=0, lifetime_id="b0"),
        MemoryEvent(seq=2, phase="step", op="record_stream", size_bytes=0, tag="buf", stream_id=1, lifetime_id="b0"),
        MemoryEvent(seq=3, phase="step", op="free", size_bytes=0, tag="buf", stream_id=0, lifetime_id="b0"),
        MemoryEvent(seq=4, phase="step", op="empty_cache", size_bytes=0, tag="cleanup"),
    ]
    res = replay_allocator_events(events, device_memory_bytes=1024 * mb)
    assert res["oom_triggered"] is False
    assert res["events_replayed"] == 4
    assert res["simulated_reserved_peak_bytes"] >= 32 * mb


# ---------------------------------------------------------------------------
# 2. 32K dynamic-KV serving fragmentation & estimator CLI/API integration
# ---------------------------------------------------------------------------


def test_32k_dynamic_kv_serving_captures_fragmentation_overhead(tmp_path: Path) -> None:
    model_dir = _write_decoder_model(
        tmp_path / "qwen32k",
        num_hidden_layers=8,
        hidden_size=512,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        intermediate_size=1024,
        vocab_size=2048,
    )
    baseline = estimate_serving_plan(
        model_dir,
        active_sequences=1,
        max_batch_size=1,
        prompt_tokens=32768,
        generated_tokens=32,
        dtype="bfloat16",
        attention_implementation="sdpa",
        kv_cache_strategy="dynamic",
    )
    assert "allocator_simulation" not in baseline

    sim_default = estimate_serving_plan(
        model_dir,
        active_sequences=1,
        max_batch_size=1,
        prompt_tokens=32768,
        generated_tokens=32,
        dtype="bfloat16",
        attention_implementation="sdpa",
        kv_cache_strategy="dynamic",
        simulate_allocator=True,
    )
    sim_expand = estimate_serving_plan(
        model_dir,
        active_sequences=1,
        max_batch_size=1,
        prompt_tokens=32768,
        generated_tokens=32,
        dtype="bfloat16",
        attention_implementation="sdpa",
        kv_cache_strategy="dynamic",
        simulate_allocator=True,
        alloc_conf="expandable_segments:True",
    )

    # Backward compatibility: workload signature and static memory unchanged.
    assert sim_default["workload_signature"] == baseline["workload_signature"]
    assert sim_default["memory"] == baseline["memory"]

    replay = sim_default["allocator_simulation"]
    assert replay["schema_version"] == REPLAY_SCHEMA_VERSION
    assert replay["reliability"] == RELIABILITY_LABEL
    assert replay["oom_triggered"] is False
    # 32K dynamic KV reallocations produce real reserved > allocated fragmentation.
    assert replay["simulated_reserved_peak_bytes"] > replay["allocated_peak_bytes"]
    assert replay["fragmentation_overhead_bytes"] > 0
    assert replay["fragmentation_ratio"] > 0.0

    replay_exp = sim_expand["allocator_simulation"]
    assert replay_exp["expandable_segments"] is True
    assert (
        replay_exp["simulated_reserved_peak_bytes"]
        <= replay["simulated_reserved_peak_bytes"]
    )


def test_simulate_allocator_end_to_end_across_all_estimators_and_clis(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_dir = _write_decoder_model(tmp_path / "llm", num_hidden_layers=4)

    # 1) estimate-llm API & CLI
    llm_no_sim = estimate_decoder_inference(model_dir, prompt_tokens=128, generated_tokens=8)
    assert "allocator_simulation" not in llm_no_sim
    llm_sim = estimate_decoder_inference(
        model_dir,
        prompt_tokens=128,
        generated_tokens=8,
        simulate_allocator=True,
        alloc_conf="expandable_segments:True",
    )
    assert llm_sim["allocator_simulation"]["schema_version"] == REPLAY_SCHEMA_VERSION
    assert llm_sim["allocator_simulation"]["expandable_segments"] is True

    assert (
        llm_main(
            [
                "--model-dir",
                str(model_dir),
                "--prompt-tokens",
                "128",
                "--generated-tokens",
                "8",
                "--simulate-allocator",
                "--alloc-conf",
                "expandable_segments:True",
                "--json",
                "-",
            ]
        )
        == 0
    )
    llm_cli_payload = json.loads(capsys.readouterr().out)
    assert llm_cli_payload["allocator_simulation"]["reliability"] == RELIABILITY_LABEL

    # 2) plan-serving API (homogeneous & request-set) & CLI
    req_set = estimate_serving_request_set(
        model_dir,
        [{"id": "r1", "prompt_tokens": 128, "generated_tokens": 8}],
        kv_cache_strategy="dynamic",
        simulate_allocator=True,
    )
    assert req_set["allocator_simulation"]["schema_version"] == REPLAY_SCHEMA_VERSION
    assert (
        serving_main(
            [
                "--model-dir",
                str(model_dir),
                "--active-sequences",
                "1",
                "--prompt-tokens",
                "128",
                "--generated-tokens",
                "8",
                "--kv-cache-strategy",
                "dynamic",
                "--simulate-allocator",
                "--alloc-conf",
                "expandable_segments:True",
                "--json",
                "-",
            ]
        )
        == 0
    )
    srv_cli_payload = json.loads(capsys.readouterr().out)
    assert srv_cli_payload["allocator_simulation"]["expandable_segments"] is True

    # 3) estimate-diffusion API & CLI
    diff_no_sim = estimate_diffusion_generation("stable-diffusion-v1-5", steps=4)
    assert "allocator_simulation" not in diff_no_sim
    diff_sim = estimate_diffusion_generation(
        "stable-diffusion-v1-5",
        steps=4,
        simulate_allocator=True,
        alloc_conf="expandable_segments:True",
    )
    assert diff_sim["allocator_simulation"]["schema_version"] == REPLAY_SCHEMA_VERSION
    assert diff_sim["allocator_simulation"]["simulated_reserved_peak_bytes"] > 0
    assert (
        diffusion_main(
            [
                "--model-profile",
                "stable-diffusion-v1-5",
                "--steps",
                "4",
                "--simulate-allocator",
                "--alloc-conf",
                "expandable_segments:True",
                "--json",
                "-",
            ]
        )
        == 0
    )
    diff_cli_payload = json.loads(capsys.readouterr().out)
    assert diff_cli_payload["allocator_simulation"]["reliability"] == RELIABILITY_LABEL

    # 4) plan-training API & CLI
    ds_cfg_path = tmp_path / "ds_zero2.json"
    ds_cfg = {
        "train_micro_batch_size_per_gpu": 1,
        "bf16": {"enabled": True},
        "zero_optimization": {"stage": 2, "overlap_comm": True},
    }
    ds_cfg_path.write_text(json.dumps(ds_cfg), encoding="utf-8")
    normalized = normalize_training_config(ds_cfg)
    trn_no_sim = estimate_training_plan(
        normalized,
        parameter_bytes=512 * 1024**2,
        activation_bytes=256 * 1024**2,
        world_size=4,
    )
    assert "allocator_simulation" not in trn_no_sim
    trn_sim = estimate_training_plan(
        normalized,
        parameter_bytes=512 * 1024**2,
        activation_bytes=256 * 1024**2,
        world_size=4,
        simulate_allocator=True,
        alloc_conf="expandable_segments:True",
    )
    assert trn_sim["allocator_simulation"]["schema_version"] == REPLAY_SCHEMA_VERSION
    assert trn_sim["allocator_simulation"]["simulated_reserved_peak_bytes"] >= (
        trn_sim["allocator_simulation"]["allocated_peak_bytes"]
    )
    assert (
        training_main(
            [
                str(ds_cfg_path),
                "--parameter-bytes",
                str(512 * 1024**2),
                "--activation-bytes",
                str(256 * 1024**2),
                "--world-size",
                "4",
                "--simulate-allocator",
                "--alloc-conf",
                "expandable_segments:True",
                "--json",
                "-",
            ]
        )
        == 0
    )
    trn_cli_payload = json.loads(capsys.readouterr().out)
    assert trn_cli_payload["allocator_simulation"]["expandable_segments"] is True


# ---------------------------------------------------------------------------
# 3. VLM vision encoder & projector tests (Section 4.4)
# ---------------------------------------------------------------------------


def test_vlm_vision_encoder_and_projector_estimation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_dir = _write_decoder_model(
        tmp_path / "qwen3_vl",
        num_hidden_layers=4,
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=512,
        vocab_size=1024,
        extra_config={
            "model_type": "qwen3_vl",
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "vision_config": {
                "model_type": "qwen3_vl",
                "hidden_size": 512,
                "intermediate_size": 2048,
                "depth": 8,
                "num_heads": 8,
                "patch_size": 14,
                "image_size": 448,
                "spatial_merge_size": 2,
                "out_hidden_size": 256,
            },
        },
    )

    # image_count == 0 preserves existing behavior and warning unchanged.
    text_only = estimate_decoder_inference(model_dir, prompt_tokens=32, generated_tokens=4)
    assert "vision" not in text_only
    assert text_only["model"]["has_vision_encoder"] is True
    assert "vision_encoder_activations" in text_only["unmodeled_components"]
    assert VISION_ESTIMATE_WARNING in text_only["notes"]

    # image_count > 0 computes visual patches, merged tokens, vision activations & FLOPs.
    vlm = estimate_decoder_inference(
        model_dir,
        batch_size=2,
        prompt_tokens=32,
        generated_tokens=4,
        image_count=2,
        image_height=448,
        image_width=448,
    )
    assert "vision" in vlm
    vis = vlm["vision"]
    assert vis["enabled"] is True
    assert vis["visual_patches_per_image"] == (448 // 14) ** 2  # 1024
    assert vis["visual_tokens_per_image"] == 256  # 1024 / (2*2)
    assert vis["visual_tokens_per_sequence"] == 512  # 2 images * 256
    assert vis["visual_tokens_total"] == 1024  # batch 2 * 512
    assert vis["effective_decoder_prompt_tokens"] == 32 + 512
    assert vis["encoder_peak_activation_bytes"] > 0
    assert vis["projector_peak_activation_bytes"] > 0
    assert vis["encoder_flops"] > 0
    assert vis["projector_flops"] > 0
    assert vis["total_flops"] == vis["encoder_flops"] + vis["projector_flops"]

    # Vision activations and FLOPs are folded into totals; warning is cleared.
    assert "vision_encoder_activations" not in vlm["unmodeled_components"]
    assert VISION_ESTIMATE_WARNING not in vlm["notes"]
    assert vlm["compute"]["vision_flops_total"] == vis["total_flops"]
    assert vlm["compute"]["total_flops"] == (
        vis["total_flops"]
        + vlm["compute"]["prefill_flops"]
        + vlm["compute"]["decode_flops_total"]
    )
    assert vlm["compute"]["total_flops"] > text_only["compute"]["total_flops"]
    assert vlm["memory"]["kv_cache_bytes_after_prefill"] > (
        text_only["memory"]["kv_cache_bytes_after_prefill"]
    )
    assert vlm["memory_timeline"]["phases"][0]["phase"] == "vision_encode"

    # CLI flags work end-to-end.
    assert (
        llm_main(
            [
                "--model-dir",
                str(model_dir),
                "--prompt-tokens",
                "32",
                "--image-count",
                "1",
                "--image-height",
                "224",
                "--image-width",
                "224",
                "--json",
                "-",
            ]
        )
        == 0
    )
    cli_vlm = json.loads(capsys.readouterr().out)
    assert cli_vlm["vision"]["visual_patches_per_image"] == (224 // 14) ** 2
    assert cli_vlm["vision"]["visual_tokens_total"] == ((224 // 14) // 2) ** 2


def test_vlm_image_count_rejected_for_text_only_model(tmp_path: Path) -> None:
    model_dir = _write_decoder_model(tmp_path / "text_only")
    with pytest.raises(ValueError, match="vision_config"):
        estimate_decoder_inference(model_dir, prompt_tokens=16, image_count=1)


# ---------------------------------------------------------------------------
# 4. Modern Diffusion: LoRA, ControlNet & 3D Video DiT (Section 4.4)
# ---------------------------------------------------------------------------


def test_diffusion_lora_and_controlnet_additive_memory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lora_dir = tmp_path / "lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
    _write_safetensors(
        lora_dir / "pytorch_lora_weights.safetensors",
        tensors={
            "unet.down.lora_A.weight": ("F16", [16, 1024]),
            "unet.down.lora_B.weight": ("F16", [1024, 16]),
        },
    )
    cn_dir = tmp_path / "controlnet"
    cn_dir.mkdir()
    (cn_dir / "config.json").write_text(
        json.dumps({"_class_name": "ControlNetModel"}), encoding="utf-8"
    )
    _write_safetensors(
        cn_dir / "diffusion_pytorch_model.safetensors",
        tensors={"controlnet.conv_in.weight": ("F16", [320, 4, 3, 3]), "controlnet.block.weight": ("F16", [1024, 1024])},
    )

    base = estimate_diffusion_generation("stable-diffusion-v1-5", steps=4)
    assert "adapters" not in base

    with_adapters = estimate_diffusion_generation(
        "stable-diffusion-v1-5",
        steps=4,
        lora_dir=lora_dir,
        lora_bytes=4 * 1024**2,
        controlnet_dir=cn_dir,
        controlnet_bytes=32 * 1024**2,
    )
    assert "adapters" in with_adapters
    expected_lora = (16 * 1024 * 2) * 2 + 4 * 1024**2
    expected_cn = (320 * 4 * 3 * 3 + 1024 * 1024) * 2 + 32 * 1024**2
    assert with_adapters["adapters"]["lora"]["runtime_weight_bytes"] == expected_lora
    assert with_adapters["adapters"]["controlnet"]["runtime_weight_bytes"] == expected_cn
    assert with_adapters["adapters"]["lora"]["entries"][0]["rank"] == 16
    assert with_adapters["adapters"]["controlnet"]["entries"][0]["model_class"] == "ControlNetModel"
    assert with_adapters["weights"]["total_runtime_bytes"] == (
        base["weights"]["total_runtime_bytes"] + expected_lora + expected_cn
    )

    base_den = next(p for p in base["memory_timeline"]["phases"] if p["phase"] == "denoise")
    adp_den = next(p for p in with_adapters["memory_timeline"]["phases"] if p["phase"] == "denoise")
    assert adp_den["components"]["lora_activations"] > 0
    assert adp_den["components"]["controlnet_activations"] > 0
    assert adp_den["peak_bytes"] > base_den["peak_bytes"] + expected_lora + expected_cn

    # Offload=model keeps LoRA/ControlNet weights resident only in denoise.
    offloaded = estimate_diffusion_generation(
        "stable-diffusion-v1-5",
        steps=4,
        offload="model",
        lora_bytes=8 * 1024**2,
        controlnet_bytes=64 * 1024**2,
    )
    off_te = next(p for p in offloaded["memory_timeline"]["phases"] if p["phase"] == "text_encode")
    off_den = next(p for p in offloaded["memory_timeline"]["phases"] if p["phase"] == "denoise")
    assert off_te["components"]["resident_weights"] == offloaded["weights"]["runtime_bytes"]["conditioning"]
    assert off_den["components"]["resident_weights"] == (
        offloaded["weights"]["runtime_bytes"]["denoiser"] + 8 * 1024**2 + 64 * 1024**2
    )

    # CLI flags work end-to-end.
    assert (
        diffusion_main(
            [
                "--model-profile",
                "stable-diffusion-v1-5",
                "--steps",
                "4",
                "--lora-dir",
                str(lora_dir),
                "--controlnet-dir",
                str(cn_dir),
                "--json",
                "-",
            ]
        )
        == 0
    )
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["adapters"]["lora"]["enabled"] is True
    assert cli_out["adapters"]["controlnet"]["enabled"] is True


def test_diffusion_video_dit_scaling_and_3d_causal_vae(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # num_frames=1 must be 100% identical to default image estimate.
    img_default = estimate_diffusion_generation(
        "pixart-sigma-xl-2-1024-ms",
        height=512,
        width=512,
        steps=4,
        attention_backend="eager",
    )
    img_one_frame = estimate_diffusion_generation(
        "pixart-sigma-xl-2-1024-ms",
        height=512,
        width=512,
        steps=4,
        attention_backend="eager",
        num_frames=1,
    )
    assert img_one_frame == img_default
    assert "video" not in img_default

    # num_frames=16 with temporal_compression_ratio=4 -> 4 latent frames.
    vid_16 = estimate_diffusion_generation(
        "pixart-sigma-xl-2-1024-ms",
        height=512,
        width=512,
        steps=4,
        attention_backend="eager",
        num_frames=16,
        temporal_compression_ratio=4,
    )
    assert vid_16["video"]["num_frames"] == 16
    assert vid_16["video"]["temporal_compression_ratio"] == 4
    assert vid_16["video"]["latent_frames"] == 4
    assert vid_16["video"]["spacetime_tokens"] == (
        4 * img_default["activation_models"]["denoiser"]["image_tokens"]
    )
    # 3D spacetime eager attention scales quadratically (~16x) with temporal frames!
    assert (
        vid_16["activation_models"]["denoiser"]["attention_workspace_bytes"]
        > 10 * img_default["activation_models"]["denoiser"]["attention_workspace_bytes"]
    )
    # 3D Causal VAE decode scales with frames, and temporal slicing reduces peak VAE activation.
    vid_16_sliced = estimate_diffusion_generation(
        "pixart-sigma-xl-2-1024-ms",
        height=512,
        width=512,
        steps=4,
        attention_backend="sdpa",
        num_frames=16,
        temporal_compression_ratio=4,
        vae_slicing=True,
    )
    vid_16_unsliced = estimate_diffusion_generation(
        "pixart-sigma-xl-2-1024-ms",
        height=512,
        width=512,
        steps=4,
        attention_backend="sdpa",
        num_frames=16,
        temporal_compression_ratio=4,
        vae_slicing=False,
    )
    assert vid_16_unsliced["activation_models"]["vae_decode"]["peak_bytes"] > (
        img_default["activation_models"]["vae_decode"]["peak_bytes"] * 10
    )
    assert vid_16_sliced["activation_models"]["vae_decode"]["peak_bytes"] < (
        vid_16_unsliced["activation_models"]["vae_decode"]["peak_bytes"]
    )

    # CLI flags for Video DiT + allocator simulation.
    assert (
        diffusion_main(
            [
                "--model-profile",
                "pixart-sigma-xl-2-1024-ms",
                "--height",
                "512",
                "--width",
                "512",
                "--steps",
                "2",
                "--num-frames",
                "16",
                "--temporal-compression-ratio",
                "4",
                "--vae-slicing",
                "--simulate-allocator",
                "--json",
                "-",
            ]
        )
        == 0
    )
    cli_vid = json.loads(capsys.readouterr().out)
    assert cli_vid["video"]["latent_frames"] == 4
    assert cli_vid["allocator_simulation"]["schema_version"] == REPLAY_SCHEMA_VERSION
