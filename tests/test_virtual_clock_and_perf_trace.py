"""Tests for the opt-in Virtual GPU Clock, Chrome/Perfetto trace export, and CLI."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import textwrap
import threading

import pytest

from fakegpu._virtual_clock import (
    SCHEMA_VERSION,
    VirtualGPUClock,
    configured_perf_trace_path,
    estimate_aten_op_duration_ns,
    format_virtual_clock_summary,
    is_virtual_clock_enabled,
)
from fakegpu.microbench import build_synthetic_microbench_profile
from fakegpu.trace_replay import replay_trace

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class _DummyTensor:
    """Lightweight tensor-like stub for pure unit tests without importing torch."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str = "torch.bfloat16",
        elem_size: int = 2,
        contiguous: bool = True,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self._elem_size = int(elem_size)
        self._contiguous = bool(contiguous)

    def numel(self) -> int:
        total = 1
        for d in self.shape:
            total *= d
        return total

    def element_size(self) -> int:
        return self._elem_size

    def is_contiguous(self) -> bool:
        return self._contiguous


def _clean_env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), env.get("PYTHONPATH")])
    )
    env["FAKEGPU_HOME"] = str(tmp_path / "home")
    env["FAKEGPU_MACHINE"] = "off"
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "FAKEGPU_PROFILE",
        "FAKEGPU_PROFILES",
        "FAKEGPU_DEVICE_COUNT",
        "FAKEGPU_RUN_DIR",
        "FAKEGPU_VIRTUAL_CLOCK",
        "FAKEGPU_PERF_TRACE",
        "FAKEGPU_MICROBENCH_PROFILE",
        "RANK",
        "WORLD_SIZE",
    ):
        env.pop(name, None)
    if extra:
        env.update(extra)
    return env


def test_env_helpers_opt_in_by_default() -> None:
    assert is_virtual_clock_enabled({}) is False
    assert is_virtual_clock_enabled({"FAKEGPU_VIRTUAL_CLOCK": "0"}) is False
    assert is_virtual_clock_enabled({"FAKEGPU_VIRTUAL_CLOCK": "1"}) is True
    assert is_virtual_clock_enabled({"FAKEGPU_VIRTUAL_CLOCK": "true"}) is True
    assert is_virtual_clock_enabled({"FAKEGPU_PERF_TRACE": "/tmp/t.json"}) is True
    assert configured_perf_trace_path({}) is None
    assert configured_perf_trace_path({"FAKEGPU_PERF_TRACE": "/tmp/t.json"}) == Path(
        "/tmp/t.json"
    )


def test_virtual_clock_streams_events_sync_and_trace_replay(tmp_path: Path) -> None:
    clock = VirtualGPUClock(device_profiles=["a100", "a100"], max_events=1000)

    # Stream 0 runs a 2.0ms compute op; Stream 1 runs a 0.5ms comm op concurrently.
    clock.record_event(1, device=0, stream_id=0)
    clock.record_op(
        0,
        0,
        name="linear",
        category="compute",
        duration_ns=2_000_000,
        args={"m": 1024, "n": 4096, "k": 4096, "batch": 1, "dtype": "bf16"},
    )
    clock.record_event(2, device=0, stream_id=0)

    clock.record_op(
        0,
        1,
        name="all_reduce",
        category="communication",
        duration_ns=500_000,
        args={"collective_op": "all_reduce", "bytes": 16_777_216, "world_size": 8},
    )
    assert clock.stream_now_ns(0, 0) == 2_000_000
    assert clock.stream_now_ns(0, 1) == 500_000

    # Cross-stream barrier: stream 1 waits for event 2 on stream 0 (advances to 2.0ms).
    clock.wait_event(2, device=0, stream_id=1)
    assert clock.stream_now_ns(0, 1) == 2_000_000

    # Stream 1 runs another 1.0ms op -> reaches 3.0ms; stream 0 still at 2.0ms.
    clock.record_op(0, 1, name="relu", category="compute", duration_ns=1_000_000)
    clock.record_event(3, device=0, stream_id=1)

    assert clock.elapsed_ms(1, 2) == pytest.approx(2.0)
    assert clock.elapsed_ms(1, 3) == pytest.approx(3.0)
    assert clock.elapsed_ms(2, 3) == pytest.approx(1.0)

    # Device 1 untouched by synchronize_device(0).
    clock.record_op(1, 0, name="mm", category="compute", duration_ns=400_000)
    synced = clock.synchronize_device(0)
    assert synced == 3_000_000
    assert clock.stream_now_ns(0, 0) == 3_000_000
    assert clock.stream_now_ns(0, 1) == 3_000_000
    assert clock.stream_now_ns(1, 0) == 400_000

    summary = clock.summary()
    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["modeled"] is True
    assert summary["tag"] == "[modeled-clock]"
    assert summary["reliability"] == "Modeled (virtual_clock)"
    assert summary["total_virtual_ms"] == pytest.approx(3.0)
    assert summary["compute_ms"] == pytest.approx(3.4)
    assert summary["communication_ms"] == pytest.approx(0.5)
    assert summary["op_count"] == 4

    dev0 = next(d for d in summary["devices"] if d["device"] == 0)
    assert dev0["total_virtual_ms"] == pytest.approx(3.0)
    assert dev0["busy_ns"] == 3_000_000
    assert dev0["modeled_utilization"] == pytest.approx(1.0)

    # Export to Perfetto / Chrome Trace Event JSON and roundtrip into replay_trace.
    trace_path = tmp_path / "virtual_trace.json"
    written = clock.export_chrome_trace(trace_path)
    assert written == trace_path
    payload = json.loads(trace_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["modeled"] is True
    assert payload["reliability"] == "Modeled (virtual_clock)"
    assert isinstance(payload["traceEvents"], list) and len(payload["traceEvents"]) >= 4
    # Privacy check: never embed host machine hostname.
    hostname = socket.gethostname()
    if hostname and len(hostname) > 3:
        assert hostname not in json.dumps(payload)

    replayed = replay_trace(payload)
    assert replayed["source_schema_version"] == SCHEMA_VERSION
    assert replayed["summary"]["event_count"] >= 4
    assert replayed["summary"]["compute_time_us"] == pytest.approx(3400.0)
    assert replayed["summary"]["communication_time_us"] == pytest.approx(500.0)
    assert replayed["summary"]["elapsed_us"] == pytest.approx(3000.0)

    # Cross-hardware What-If projection directly from the virtual trace also succeeds.
    projected = replay_trace(payload, source_profile="a100", target_profile="h100")
    assert "projection" in projected
    proj = projected["projection"]
    assert proj["projected_makespan_us"] > 0
    assert proj["projected_makespan_us"] < proj["original_makespan_us"]
    assert proj["predicted_speedup"] > 1.0
    assert proj["dependency_summary"]["cuda_event"] >= 1


def test_virtual_clock_ring_buffer_and_thread_safety() -> None:
    clock = VirtualGPUClock(device_profiles=["a100"], max_events=50)

    def worker(stream_id: int) -> None:
        for i in range(40):
            clock.record_op(0, stream_id, name=f"op_{i}", category="compute", duration_ns=1000)

    threads = [threading.Thread(target=worker, args=(sid,)) for sid in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    summary = clock.summary()
    assert summary["op_count"] == 160
    assert summary["recorded_events"] == 50
    assert summary["dropped_events"] == 110
    for sid in range(4):
        assert clock.stream_now_ns(0, sid) == 40_000


def test_estimate_aten_op_classification_and_microbench_reliability() -> None:
    # Zero-cost views are skipped (0 ns).
    x = _DummyTensor((16, 128, 1024))
    for view_op in ("view", "reshape", "transpose", "permute", "detach", "alias", "slice", "select"):
        dur, cat, meta = estimate_aten_op_duration_ns("a100", view_op, (x,), {}, x)
        assert dur == 0 and cat == "skip" and meta == {}

    # contiguous() on already contiguous tensor -> skipped; non-contiguous -> memory op.
    dur_c, cat_c, _ = estimate_aten_op_duration_ns("a100", "contiguous", (x,), {}, x)
    assert dur_c == 0 and cat_c == "skip"
    x_nc = _DummyTensor((16, 128, 1024), contiguous=False)
    dur_nc, cat_nc, meta_nc = estimate_aten_op_duration_ns("a100", "contiguous", (x_nc,), {}, x)
    assert dur_nc > 0 and cat_nc == "compute" and meta_nc["op_type"] == "memory"

    # GEMM / linear / mm / bmm / addmm / matmul
    a = _DummyTensor((512, 1024))
    w = _DummyTensor((2048, 1024))
    out = _DummyTensor((512, 2048))
    dur_lin, cat_lin, meta_lin = estimate_aten_op_duration_ns(
        "a100", "torch.nn.functional.linear", (a, w), {}, out
    )
    assert dur_lin > 0 and cat_lin == "compute" and meta_lin["op_type"] == "gemm"
    assert (meta_lin["m"], meta_lin["n"], meta_lin["k"]) == (512, 2048, 1024)

    # Attention
    q = _DummyTensor((2, 16, 512, 64))
    k = _DummyTensor((2, 16, 512, 64))
    v = _DummyTensor((2, 16, 512, 64))
    dur_attn, cat_attn, meta_attn = estimate_aten_op_duration_ns(
        "a100", "scaled_dot_product_attention", (q, k, v), {"is_causal": True}, q
    )
    assert dur_attn > 0 and cat_attn == "compute" and meta_attn["op_type"] == "attention"

    # Collectives
    buf = _DummyTensor((4096, 1024))
    for coll in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
        dur_col, cat_col, meta_col = estimate_aten_op_duration_ns(
            "a100", coll, (buf,), {"world_size": 8}, buf
        )
        assert dur_col > 0 and cat_col == "communication" and meta_col["op_type"] == "collective"

    # Elementwise / norm / softmax
    dur_mem, cat_mem, meta_mem = estimate_aten_op_duration_ns(
        "a100", "layer_norm", (x,), {}, x
    )
    assert dur_mem > 0 and cat_mem == "compute" and meta_mem["op_type"] == "memory"

    # Microbench profile with measured_cuda switches reliability label to Calibrated.
    mb = build_synthetic_microbench_profile("a100")
    mb["provenance"]["calibration_mode"] = "measured_cuda"
    clock_cal = VirtualGPUClock(device_profiles=["a100"], microbench=mb)
    assert clock_cal.reliability == "Calibrated (microbench)"
    line = format_virtual_clock_summary(clock_cal.summary())
    assert "[modeled-clock]" in line
    assert "Calibrated (microbench)" in line


@pytest.mark.skipif(not HAS_TORCH, reason="needs torch")
def test_fakecuda_e2e_mlp_two_streams_events_and_trace(tmp_path: Path) -> None:
    trace_path = tmp_path / "mlp_trace.json"
    script = textwrap.dedent(
        """
        import json, os
        os.environ["FAKEGPU_TERMINAL_REPORT"] = "0"
        import fakegpu
        fakegpu.init(runtime="fakecuda", profile="a100", device_count=2)
        import torch
        import fakegpu.torch_patch as tp

        torch.manual_seed(42)
        model = torch.nn.Sequential(
            torch.nn.Linear(256, 512),
            torch.nn.GELU(),
            torch.nn.Linear(512, 256),
        ).cuda()
        x = torch.randn(32, 256, device="cuda")

        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_mid = torch.cuda.Event(enable_timing=True)
        ev_s2_before_wait = torch.cuda.Event(enable_timing=True)
        ev_s2_after_wait = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)

        with torch.cuda.stream(s1):
            ev_start.record(s1)
            y = model(x)
            loss = y.sum()
            loss.backward()
            ev_mid.record(s1)

        with torch.cuda.stream(s2):
            ev_s2_before_wait.record(s2)
            s2.wait_event(ev_mid)
            ev_s2_after_wait.record(s2)
            z = torch.matmul(x, x.t())
            ev_end.record(s2)

        torch.cuda.synchronize()
        summary = tp.virtual_clock_summary()
        out = {
            "fwd_bwd_ms": ev_start.elapsed_time(ev_mid),
            "s2_wait_advance_ms": ev_s2_before_wait.elapsed_time(ev_s2_after_wait),
            "total_event_ms": ev_start.elapsed_time(ev_end),
            "summary": summary,
        }
        print("RESULT " + json.dumps(out, sort_keys=True))
        """
    )
    env = _clean_env(
        tmp_path,
        {
            "FAKEGPU_VIRTUAL_CLOCK": "1",
            "FAKEGPU_PERF_TRACE": str(trace_path),
        },
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = next(row for row in proc.stdout.splitlines() if row.startswith("RESULT "))
    data = json.loads(line[len("RESULT ") :])

    assert data["fwd_bwd_ms"] > 0.0
    assert data["s2_wait_advance_ms"] == pytest.approx(data["fwd_bwd_ms"], rel=1e-4)
    assert data["total_event_ms"] > data["fwd_bwd_ms"]
    assert data["summary"]["modeled"] is True
    assert data["summary"]["reliability"] == "Modeled (virtual_clock)"
    assert data["summary"]["op_count"] >= 5

    assert trace_path.exists()
    trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace_payload["schema_version"] == SCHEMA_VERSION
    assert trace_payload["modeled"] is True
    replayed = replay_trace(trace_payload)
    assert replayed["summary"]["event_count"] > 0
    assert replayed["summary"]["compute_time_us"] > 0


@pytest.mark.skipif(not HAS_TORCH, reason="needs torch")
def test_faster_profile_h100_predicts_lower_time_than_t4(tmp_path: Path) -> None:
    def run_for_profile(profile_id: str) -> float:
        script = textwrap.dedent(
            f"""
            import json, os
            os.environ["FAKEGPU_TERMINAL_REPORT"] = "0"
            import fakegpu
            fakegpu.init(runtime="fakecuda", profile={profile_id!r}, device_count=1)
            import torch

            a = torch.randn(512, 1024, device="cuda", dtype=torch.float16)
            b = torch.randn(1024, 2048, device="cuda", dtype=torch.float16)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            c = torch.matmul(a, b)
            ev1.record()
            torch.cuda.synchronize()
            print("MS " + json.dumps(ev0.elapsed_time(ev1)))
            """
        )
        env = _clean_env(tmp_path, {"FAKEGPU_VIRTUAL_CLOCK": "1"})
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr[-3000:]
        line = next(row for row in proc.stdout.splitlines() if row.startswith("MS "))
        return float(json.loads(line[len("MS ") :]))

    h100_ms = run_for_profile("h100")
    t4_ms = run_for_profile("t4")
    assert h100_ms > 0.0
    assert t4_ms > h100_ms


@pytest.mark.skipif(not HAS_TORCH, reason="needs torch")
def test_default_mode_without_virtual_clock_unchanged(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import json, os
        os.environ["FAKEGPU_TERMINAL_REPORT"] = "0"
        import fakegpu
        fakegpu.init(runtime="fakecuda", profile="a100", device_count=1)
        import torch
        import fakegpu.torch_patch as tp

        a = torch.randn(64, 64, device="cuda")
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _ = a @ a
        ev1.record()
        print("DEFAULT " + json.dumps({
            "elapsed": ev0.elapsed_time(ev1),
            "summary": tp.virtual_clock_summary(),
        }))
        """
    )
    env = _clean_env(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = next(row for row in proc.stdout.splitlines() if row.startswith("DEFAULT "))
    data = json.loads(line[len("DEFAULT ") :])
    assert data["elapsed"] == 0.0
    assert data["summary"] is None


@pytest.mark.skipif(not HAS_TORCH, reason="needs torch")
def test_fakegpu_run_cli_perf_trace_and_virtual_clock_flags(tmp_path: Path) -> None:
    trace_path = tmp_path / "run_perf_trace.json"
    workload = tmp_path / "workload.py"
    workload.write_text(
        textwrap.dedent(
            """
            import torch

            layer = torch.nn.Linear(128, 256).cuda()
            x = torch.randn(16, 128, device="cuda")
            s0 = torch.cuda.Event(enable_timing=True)
            s1 = torch.cuda.Event(enable_timing=True)
            s0.record()
            y = layer(x).relu()
            s1.record()
            torch.cuda.synchronize()
            assert s0.elapsed_time(s1) > 0.0, "expected modeled elapsed_time > 0"
            """
        ),
        encoding="utf-8",
    )
    env = _clean_env(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "fakegpu",
            "run",
            "--gpu",
            "a100",
            "--perf-trace",
            str(trace_path),
            "--",
            sys.executable,
            str(workload),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert trace_path.exists()
    assert "[modeled-clock]" in proc.stderr
    assert str(trace_path) in proc.stderr

    trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace_payload["schema_version"] == SCHEMA_VERSION
    assert trace_payload["modeled"] is True
    replayed = replay_trace(trace_payload)
    assert replayed["summary"]["event_count"] > 0

    # Also test --virtual-clock without --perf-trace
    proc2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "fakegpu",
            "run",
            "--gpu",
            "a100",
            "--virtual-clock",
            "--",
            sys.executable,
            str(workload),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc2.returncode == 0, proc2.stderr[-3000:]
    assert "[modeled-clock]" in proc2.stderr


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_cpp_virtual_clock_unit_and_chrome_trace_roundtrip(tmp_path: Path) -> None:
    cpp_test = tmp_path / "test_vc.cpp"
    cpp_bin = tmp_path / "test_vc"
    cpp_trace = tmp_path / "cpp_trace.json"
    cpp_test.write_text(
        textwrap.dedent(
            f"""
            #include <cassert>
            #include <cmath>
            #include <iostream>
            #include "virtual_clock.hpp"

            int main() {{
                auto& vc = fake_gpu::VirtualClock::instance();
                vc.reset();
                assert(!vc.enabled());
                vc.set_enabled(true);
                assert(vc.enabled());

                vc.record_event(10, 0, 0);
                vc.record_op(0, 0, "cublasGemmEx", "compute", 1500000, 4096, "bf16");
                vc.record_event(20, 0, 0);
                vc.record_op(0, 1, "ncclAllReduce", "communication", 500000, 1048576);
                vc.wait_event(20, 0, 1);
                assert(vc.stream_time_ns(0, 1) == 1500000);
                vc.record_op(0, 1, "elementwise", "compute", 250000, 2048);
                vc.record_event(30, 0, 1);
                assert(std::fabs(vc.elapsed_ms(10, 20) - 1.5) < 1e-6);
                assert(std::fabs(vc.elapsed_ms(10, 30) - 1.75) < 1e-6);

                auto synced = vc.synchronize_device(0);
                assert(synced == 1750000);
                assert(vc.stream_time_ns(0, 0) == 1750000);

                bool ok = vc.export_chrome_trace({json.dumps(str(cpp_trace))});
                assert(ok);
                return 0;
            }}
            """
        ),
        encoding="utf-8",
    )
    compile_proc = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ROOT / 'src' / 'core'}",
            str(ROOT / "src" / "core" / "virtual_clock.cpp"),
            str(cpp_test),
            "-o",
            str(cpp_bin),
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert compile_proc.returncode == 0, compile_proc.stderr
    run_proc = subprocess.run(
        [str(cpp_bin)],
        env=_clean_env(tmp_path),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    assert cpp_trace.exists()

    payload = json.loads(cpp_trace.read_text(encoding="utf-8"))
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["modeled"] is True
    assert payload["reliability"] == "Modeled (virtual_clock)"
    replayed = replay_trace(payload)
    assert replayed["summary"]["compute_time_us"] == pytest.approx(1750.0)
    assert replayed["summary"]["communication_time_us"] == pytest.approx(500.0)
