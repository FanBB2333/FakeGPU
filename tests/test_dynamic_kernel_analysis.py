from __future__ import annotations

import json
from pathlib import Path

import pytest

from fakegpu.kernel_analysis import (
    BOTTLENECK_CATEGORIES,
    BOTTLENECK_COMPUTE,
    BOTTLENECK_DIVERGENCE,
    BOTTLENECK_HBM,
    BOTTLENECK_OCCUPANCY,
    BOTTLENECK_SMEM_L2,
    DIAGNOSIS_SCHEMA_VERSION,
    DYNAMIC_SCHEMA_VERSION,
    SCHEMA_VERSION,
    KernelAnalysisError,
    compare_kernel_across_profiles,
    diagnose_dynamic_kernel,
    load_dynamic_kernel_profile,
    main as analyze_kernel_main,
)


def _base_record(**overrides: object) -> dict[str, object]:
    mix = {
        "fp32_fma": 0,
        "fp16_hma": 0,
        "bf16": 0,
        "fp64": 0,
        "tensor_mma": 0,
        "int32": 0,
        "sfu": 0,
        "ld_global": 0,
        "st_global": 0,
        "ld_shared": 0,
        "st_shared": 0,
        "atomic": 0,
        "barrier": 0,
        "branch": 0,
        "other": 0,
    }
    if "instruction_mix" in overrides:
        custom_mix = overrides.pop("instruction_mix")
        assert isinstance(custom_mix, dict)
        mix.update(custom_mix)
    record: dict[str, object] = {
        "kernel_name": "synthetic_kernel",
        "grid_dim": [216, 1, 1],
        "block_dim": [256, 1, 1],
        "shared_mem_bytes": 16_384,
        "registers_per_thread": 40,
        "device_index": 0,
        "profile_id": "a100",
        "architecture": "ampere",
        "instruction_mix": mix,
        "active_lane_efficiency": 1.0,
        "divergence_rate": 0.0,
        "global_transactions_per_request": 1.0,
        "smem_bank_conflict_factor": 1.0,
        "dynamic_warp_instructions": sum(mix.values()),
    }
    record.update(overrides)
    return record


def test_compute_bound_tensor_and_fp32_classification() -> None:
    tensor_record = _base_record(
        kernel_name="gemm_tensor_fp16",
        instruction_mix={
            "tensor_mma": 8_000_000,
            "ld_global": 200_000,
            "st_global": 50_000,
            "ld_shared": 1_000_000,
            "st_shared": 200_000,
            "barrier": 50_000,
        },
        global_transactions_per_request=1.0,
        smem_bank_conflict_factor=1.0,
    )
    diag = diagnose_dynamic_kernel(tensor_record, profile_id="a100")

    assert diag["schema_version"] == DIAGNOSIS_SCHEMA_VERSION
    assert diag["reliability"] == "Modeled (dynamic_microarch)"
    assert diag["dominant_bottleneck"] == BOTTLENECK_COMPUTE
    assert diag["bottleneck"]["dominant"] == BOTTLENECK_COMPUTE
    assert diag["bottleneck"]["component_shares"][BOTTLENECK_COMPUTE] > 0.5
    assert diag["compute_and_memory"]["flops_by_precision"]["tensor_mma"] == 8_000_000 * 4096
    assert diag["latency_us"]["lower_us"] <= diag["latency_us"]["expected_us"] <= diag["latency_us"]["upper_us"]
    assert diag["optimization_hints"]

    fp32_record = _base_record(
        kernel_name="dense_fp32_fma",
        instruction_mix={
            "fp32_fma": 20_000_000,
            "ld_global": 100_000,
            "st_global": 100_000,
        },
    )
    fp32_diag = diagnose_dynamic_kernel(fp32_record, profile_id="a100")
    assert fp32_diag["dominant_bottleneck"] == BOTTLENECK_COMPUTE
    assert any("Tensor Core" in hint for hint in fp32_diag["optimization_hints"])


def test_hbm_bandwidth_bound_with_uncoalesced_global_memory() -> None:
    record = _base_record(
        kernel_name="strided_gather_copy",
        instruction_mix={
            "fp32_fma": 200_000,
            "ld_global": 4_000_000,
            "st_global": 2_000_000,
        },
        global_transactions_per_request=4.0,
    )
    diag = diagnose_dynamic_kernel(record, profile_id="a100")

    assert diag["dominant_bottleneck"] == BOTTLENECK_HBM
    cm = diag["compute_and_memory"]
    assert cm["effective_global_bytes"] == cm["ideal_global_bytes"] * 4
    assert cm["effective_arithmetic_intensity_flops_per_byte"] == pytest.approx(
        cm["ideal_arithmetic_intensity_flops_per_byte"] / 4.0,
        rel=1e-4,
    )
    assert any("Uncoalesced" in hint for hint in diag["optimization_hints"])


def test_smem_bank_conflict_bound_classification() -> None:
    record = _base_record(
        kernel_name="transpose_bank_conflict",
        instruction_mix={
            "fp32_fma": 300_000,
            "ld_global": 80_000,
            "st_global": 80_000,
            "ld_shared": 4_000_000,
            "st_shared": 4_000_000,
            "barrier": 200_000,
        },
        smem_bank_conflict_factor=16.0,
    )
    diag = diagnose_dynamic_kernel(record, profile_id="a100")

    assert diag["dominant_bottleneck"] == BOTTLENECK_SMEM_L2
    cm = diag["compute_and_memory"]
    assert cm["effective_shared_bytes"] == cm["ideal_shared_bytes"] * 16
    assert any("bank conflict" in hint.lower() for hint in diag["optimization_hints"])


def test_warp_divergence_bound_classification() -> None:
    record = _base_record(
        kernel_name="branchy_sparse_filter",
        instruction_mix={
            "fp32_fma": 3_000_000,
            "int32": 1_000_000,
            "branch": 1_500_000,
            "ld_global": 300_000,
            "st_global": 150_000,
        },
        active_lane_efficiency=0.15,
        divergence_rate=0.85,
    )
    diag = diagnose_dynamic_kernel(record, profile_id="a100")

    assert diag["dominant_bottleneck"] == BOTTLENECK_DIVERGENCE
    assert diag["compute_and_memory"]["active_lane_efficiency"] == pytest.approx(0.15)
    assert diag["compute_and_memory"]["divergence_rate"] == pytest.approx(0.85)
    assert any("divergence" in hint.lower() for hint in diag["optimization_hints"])


def test_low_occupancy_latency_bound_for_registers_and_shared_mem() -> None:
    reg_limited = _base_record(
        kernel_name="heavy_reg_kernel",
        grid_dim=[216, 1, 1],
        block_dim=[256, 1, 1],
        registers_per_thread=255,
        shared_mem_bytes=4_096,
        instruction_mix={
            "fp32_fma": 5_000_000,
            "ld_global": 300_000,
            "st_global": 150_000,
        },
    )
    reg_diag = diagnose_dynamic_kernel(reg_limited, profile_id="a100")
    assert reg_diag["occupancy"]["achieved_occupancy"] < 0.15
    assert reg_diag["occupancy"]["limiting_resource"] == "registers"
    assert reg_diag["dominant_bottleneck"] == BOTTLENECK_OCCUPANCY
    assert any("registers" in hint.lower() for hint in reg_diag["optimization_hints"])

    smem_limited = _base_record(
        kernel_name="heavy_smem_kernel",
        grid_dim=[216, 1, 1],
        block_dim=[128, 1, 1],
        registers_per_thread=32,
        shared_mem_bytes=160_000,
        instruction_mix={
            "fp32_fma": 5_000_000,
            "ld_global": 200_000,
            "st_global": 100_000,
        },
    )
    smem_diag = diagnose_dynamic_kernel(smem_limited, profile_id="a100")
    assert smem_diag["occupancy"]["achieved_occupancy"] < 0.15
    assert smem_diag["occupancy"]["limiting_resource"] == "shared_memory"
    assert smem_diag["dominant_bottleneck"] == BOTTLENECK_OCCUPANCY
    assert any("shared memory" in hint.lower() for hint in smem_diag["optimization_hints"])


def test_cross_architecture_projection_speedup_and_bottleneck_shift() -> None:
    # Effective AI ~ 220 FLOP/B: above A100 Tensor ridge (~153 FLOP/B)
    # so Compute-Bound on A100, but below H100 (~295 FLOP/B) and B200 (~292 FLOP/B)
    # Tensor ridge points so it shifts to HBM-Bandwidth-Bound on faster compute!
    record = _base_record(
        kernel_name="flash_gemm_tensor",
        grid_dim=[512, 1, 1],
        block_dim=[256, 1, 1],
        registers_per_thread=64,
        shared_mem_bytes=32_768,
        instruction_mix={
            "tensor_mma": 10_000_000,
            "ld_global": 1_000_000,
            "st_global": 450_000,
            "ld_shared": 1_500_000,
            "st_shared": 500_000,
        },
    )
    comparison = compare_kernel_across_profiles(record, ["a100", "h100", "b200"])

    assert comparison["schema_version"] == DIAGNOSIS_SCHEMA_VERSION
    assert comparison["baseline_profile_id"] == "a100"
    assert comparison["baseline_bottleneck"] == BOTTLENECK_COMPUTE

    by_id = {entry["profile_id"]: entry for entry in comparison["profiles"]}
    assert by_id["a100"]["speedup_vs_baseline"] == pytest.approx(1.0)
    assert by_id["h100"]["speedup_vs_baseline"] > 1.0
    assert by_id["b200"]["speedup_vs_baseline"] > by_id["h100"]["speedup_vs_baseline"]

    assert by_id["a100"]["dominant_bottleneck"] == BOTTLENECK_COMPUTE
    assert by_id["h100"]["dominant_bottleneck"] == BOTTLENECK_HBM
    assert by_id["b200"]["dominant_bottleneck"] == BOTTLENECK_HBM
    assert by_id["h100"]["bottleneck_shifted"] is True
    assert "->" in by_id["h100"]["bottleneck_transition"]
    assert len(comparison["bottleneck_shifts"]) == 2
    assert {shift["to_profile"] for shift in comparison["bottleneck_shifts"]} == {
        "h100",
        "b200",
    }

    # Verify target_profile reports architecture and profile_id without hardware leaks
    for entry in comparison["profiles"]:
        tp = entry["diagnosis"]["target_profile"]
        assert set(tp.keys()) == {
            "profile_id",
            "architecture",
            "compute_capability",
            "sm_count",
        }


def test_load_dynamic_kernel_profile_single_multi_and_validation(tmp_path: Path) -> None:
    single_payload = {
        "schema_version": DYNAMIC_SCHEMA_VERSION,
        **_base_record(
            kernel_name="single_launch_kernel",
            instruction_mix={"fp32_fma": 100_000, "ld_global": 10_000},
        ),
    }
    single_path = tmp_path / "single.json"
    single_path.write_text(json.dumps(single_payload), encoding="utf-8")
    loaded_single = load_dynamic_kernel_profile(single_path)
    assert loaded_single["schema_version"] == DYNAMIC_SCHEMA_VERSION
    assert loaded_single["launch_count"] == 1
    assert loaded_single["kernels"][0]["kernel_name"] == "single_launch_kernel"

    multi_payload = {
        "schema_version": DYNAMIC_SCHEMA_VERSION,
        "source": "native_kernel_profiler",
        "launch_count": 2,
        "kernels": [
            _base_record(kernel_name="k0", instruction_mix={"fp32_fma": 50_000}),
            _base_record(kernel_name="k1", instruction_mix={"ld_global": 50_000}),
        ],
    }
    multi_path = tmp_path / "multi.json"
    multi_path.write_text(json.dumps(multi_payload), encoding="utf-8")
    loaded_multi = load_dynamic_kernel_profile(multi_path)
    assert loaded_multi["launch_count"] == 2
    assert [k["kernel_name"] for k in loaded_multi["kernels"]] == ["k0", "k1"]

    # Bad schema version
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(
        json.dumps({"schema_version": "wrong.v0", "kernels": []}),
        encoding="utf-8",
    )
    with pytest.raises(KernelAnalysisError, match="schema_version"):
        load_dynamic_kernel_profile(bad_schema)

    # Invalid active_lane_efficiency
    bad_eff = tmp_path / "bad_eff.json"
    bad_eff.write_text(
        json.dumps(
            {
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                **_base_record(active_lane_efficiency=0.0),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(KernelAnalysisError, match="active_lane_efficiency"):
        load_dynamic_kernel_profile(bad_eff)

    # Unknown instruction_mix counter
    bad_mix = tmp_path / "bad_mix.json"
    bad_mix.write_text(
        json.dumps(
            {
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                **_base_record(instruction_mix={"unknown_op": 10}),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(KernelAnalysisError, match="unsupported keys"):
        load_dynamic_kernel_profile(bad_mix)


def test_cli_dynamic_compare_and_static_backward_compat(tmp_path: Path) -> None:
    # 1. Dynamic profile CLI with --compare-profiles and --json
    dynamic_payload = {
        "schema_version": DYNAMIC_SCHEMA_VERSION,
        "source": "native_kernel_profiler",
        "launch_count": 1,
        "kernels": [
            _base_record(
                kernel_name="matmul_tensor_v1",
                grid_dim=[512, 1, 1],
                block_dim=[256, 1, 1],
                instruction_mix={
                    "tensor_mma": 10_000_000,
                    "ld_global": 1_000_000,
                    "st_global": 450_000,
                },
            )
        ],
    }
    dyn_in = tmp_path / "dynamic_profile.json"
    dyn_out = tmp_path / "dynamic_diag.json"
    dyn_in.write_text(json.dumps(dynamic_payload), encoding="utf-8")

    rc = analyze_kernel_main(
        [
            "--dynamic",
            str(dyn_in),
            "--profile",
            "a100",
            "--compare-profiles",
            "a100,h100,b200",
            "--json",
            str(dyn_out),
        ]
    )
    assert rc == 0
    dyn_report = json.loads(dyn_out.read_text(encoding="utf-8"))
    assert dyn_report["schema_version"] == DIAGNOSIS_SCHEMA_VERSION
    assert dyn_report["mode"] == "dynamic"
    assert dyn_report["reliability"] == "Modeled (dynamic_microarch)"
    assert dyn_report["diagnosis"]["dominant_bottleneck"] == BOTTLENECK_COMPUTE
    assert [p["profile_id"] for p in dyn_report["comparison"]["profiles"]] == [
        "a100",
        "h100",
        "b200",
    ]
    assert dyn_report["comparison"]["bottleneck_shifts"]

    # 2. Existing static analyze-kernel CLI 100% backward compatibility
    ptx_path = tmp_path / "kernel.ptx"
    ptx_path.write_text(
        """
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_fma() {
    .reg .b32 %r<16>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 scratch[2048];
    ld.global.f32 %f1, [%rd1];
    fma.rn.f32 %f2, %f1, %f1, %f1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%r0}, {%r1}, {%r2}, {%r3};
    st.global.f32 [%rd2], %f2;
    ret;
}
""".strip(),
        encoding="utf-8",
    )
    static_out = tmp_path / "static_report.json"
    rc_static = analyze_kernel_main(
        [str(ptx_path), "--profile", "a100", "--json", str(static_out)]
    )
    assert rc_static == 0
    static_report = json.loads(static_out.read_text(encoding="utf-8"))
    assert static_report["schema_version"] == SCHEMA_VERSION
    assert static_report["kind"] == "ptx"
    assert static_report["analysis"]["entry_points"] == ["vec_fma"]
    assert static_report["occupancy"]["profile_id"] == "a100"
    assert "cross_architecture_projection" not in static_report

    # 3. Static PTX with --compare-profiles (unit-trip projection)
    static_cmp_out = tmp_path / "static_compare.json"
    rc_cmp = analyze_kernel_main(
        [
            str(ptx_path),
            "--profile",
            "a100",
            "--grid-blocks",
            "256",
            "--threads-per-block",
            "256",
            "--compare-profiles",
            "a100,h100,b200",
            "--json",
            str(static_cmp_out),
        ]
    )
    assert rc_cmp == 0
    static_cmp = json.loads(static_cmp_out.read_text(encoding="utf-8"))
    assert static_cmp["schema_version"] == SCHEMA_VERSION
    projection = static_cmp["cross_architecture_projection"]
    assert projection["reliability"] == "Modeled (static_unit_trip)"
    assert [p["profile_id"] for p in projection["profiles"]] == ["a100", "h100", "b200"]
    assert all(
        p["dominant_bottleneck"] in BOTTLENECK_CATEGORIES
        for p in projection["profiles"]
    )


def test_cli_stdout_and_argument_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dyn_in = tmp_path / "dyn.json"
    dyn_in.write_text(
        json.dumps(
            {
                "schema_version": DYNAMIC_SCHEMA_VERSION,
                **_base_record(
                    kernel_name="stdout_check_kernel",
                    instruction_mix={"tensor_mma": 4_000_000, "ld_global": 100_000},
                ),
            }
        ),
        encoding="utf-8",
    )
    rc = analyze_kernel_main(
        [
            "--dynamic",
            str(dyn_in),
            "--profile",
            "a100",
            "--compare-profiles",
            "a100,h100",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "FakeGPU dynamic kernel bottleneck diagnosis" in captured
    assert "stdout_check_kernel" in captured
    assert "cross-architecture comparison" in captured

    with pytest.raises(SystemExit) as missing_exc:
        analyze_kernel_main([])
    assert missing_exc.value.code == 2

    ptx_path = tmp_path / "k.ptx"
    ptx_path.write_text(".version 8.0\n.target sm_80\n.entry k() { ret; }\n", encoding="utf-8")
    with pytest.raises(SystemExit) as both_exc:
        analyze_kernel_main([str(ptx_path), "--dynamic", str(dyn_in)])
    assert both_exc.value.code == 2

