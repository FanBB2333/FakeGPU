"""Tests for FakeCUDA CUDAGraph capture/replay, pinned graph pools, and MemPool."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)


def _run_fakecuda(tmp_path: Path, body: str) -> dict:
    script = (
        textwrap.dedent(
            """
            import gc, json, os
            os.environ["FAKEGPU_TERMINAL_REPORT"] = "0"
            import fakegpu
            fakegpu.init(runtime="fakecuda", profile="a100", device_count=2)
            import torch
            results = {}
            """
        )
        + textwrap.dedent(body)
        + "\nprint('RESULTS ' + json.dumps(results, sort_keys=True))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), env.get("PYTHONPATH")])
    )
    env["FAKEGPU_HOME"] = str(tmp_path / "home")
    for name in (
        "FAKEGPU_PROFILE",
        "FAKEGPU_PROFILES",
        "FAKEGPU_DEVICE_COUNT",
        "FAKEGPU_RUN_DIR",
    ):
        env.pop(name, None)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    line = next(
        line
        for line in completed.stdout.splitlines()
        if line.startswith("RESULTS ")
    )
    return json.loads(line[len("RESULTS ") :])


def test_cudagraph_mlp_capture_and_replay_numerical_correctness(
    tmp_path: Path,
) -> None:
    results = _run_fakecuda(
        tmp_path,
        """
        torch.manual_seed(7)
        model = torch.nn.Sequential(
            torch.nn.Linear(16, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 8),
        ).cuda()
        static_x = torch.randn(4, 16, device="cuda")

        # Warmup
        _ = model(static_x)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_y = model(static_x)

        ops_after_capture = len(g._recorded_ops)

        diffs = []
        replay_deltas = []
        for seed in (101, 202, 303):
            torch.manual_seed(seed)
            new_x = torch.randn(4, 16, device="cuda")
            with torch.no_grad():
                expected = model(new_x)
            static_x.copy_(new_x)
            mem_before_replay = torch.cuda.memory_allocated()
            g.replay()
            replay_deltas.append(torch.cuda.memory_allocated() - mem_before_replay)
            diffs.append(float((static_y - expected).abs().max().item()))

        results["ops_after_capture"] = ops_after_capture
        results["ops_after_replay"] = len(g._recorded_ops)
        results["max_diff"] = max(diffs)
        results["mem_delta_after_replay"] = max(replay_deltas)
        g.reset()
        """,
    )
    assert results["ops_after_capture"] > 0
    assert results["ops_after_replay"] == results["ops_after_capture"]
    assert results["max_diff"] < 1e-6
    assert results["mem_delta_after_replay"] == 0


def test_cudagraph_inplace_and_views_replay(tmp_path: Path) -> None:
    results = _run_fakecuda(
        tmp_path,
        """
        static_acc = torch.zeros(2, 4, device="cuda")
        static_in = torch.ones(2, 4, device="cuda")

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            view = static_in.view(4, 2).transpose(0, 1)
            expanded = static_in[:, :1].expand(2, 4)
            static_acc.add_(view + expanded)
            out = static_acc.clone()

        # Capture ran once: view(ones) + expanded(ones) = 2.0
        after_capture = out.cpu().tolist()

        static_in.fill_(3.0)
        g.replay()
        after_replay_1 = out.cpu().tolist()

        static_in.fill_(0.5)
        g.replay()
        after_replay_2 = out.cpu().tolist()

        results["after_capture"] = after_capture
        results["after_replay_1"] = after_replay_1
        results["after_replay_2"] = after_replay_2
        g.reset()
        """,
    )
    assert results["after_capture"] == [[2.0] * 4, [2.0] * 4]
    assert results["after_replay_1"] == [[8.0] * 4, [8.0] * 4]
    assert results["after_replay_2"] == [[9.0] * 4, [9.0] * 4]


def test_cudagraph_pins_pool_memory_until_reset(tmp_path: Path) -> None:
    results = _run_fakecuda(
        tmp_path,
        """
        tracker = fakegpu.torch_patch._memory_api_tracker()
        static_x = torch.ones(64, 64, device="cuda")
        gc.collect()
        baseline_alloc = torch.cuda.memory_allocated()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            # Allocate a 4 MiB temporary that is dropped before capture ends,
            # exercising pinned-pool deferred release, plus an op-produced
            # intermediate held by the captured graph until reset().
            scratch = torch.empty(1024, 1024, dtype=torch.float32, device="cuda")
            del scratch
            inter = static_x * 2.0
            static_y = inter + 1.0
            del inter

        gc.collect()
        pool_id = g.pool()[1]
        stats_pinned = tracker.pool_stats(pool_id)
        alloc_while_pinned = torch.cuda.memory_allocated()

        g.reset()
        gc.collect()
        alloc_after_reset = torch.cuda.memory_allocated()
        stats_after_reset = tracker.pool_stats(pool_id)

        results["baseline_alloc"] = baseline_alloc
        results["alloc_while_pinned"] = alloc_while_pinned
        results["alloc_after_reset"] = alloc_after_reset
        results["pinned_flag"] = stats_pinned["pinned"]
        results["deferred_while_pinned"] = stats_pinned["deferred_releases"]
        results["pinned_after_reset"] = stats_after_reset["pinned"]
        results["static_y_val"] = float(static_y[0, 0].item())
        """,
    )
    four_mib = 4 * 1024 * 1024
    assert results["pinned_flag"] == 1
    assert results["deferred_while_pinned"] >= 1
    assert results["alloc_while_pinned"] - results["baseline_alloc"] >= four_mib
    assert results["alloc_while_pinned"] - results["alloc_after_reset"] >= four_mib
    assert results["pinned_after_reset"] == 0
    assert results["static_y_val"] == pytest.approx(3.0)


def test_graph_pool_handle_and_shared_pool_lifetime(tmp_path: Path) -> None:
    results = _run_fakecuda(
        tmp_path,
        """
        tracker = fakegpu.torch_patch._memory_api_tracker()
        h1 = torch.cuda.graph_pool_handle()
        h2 = torch.cuda.graph_pool_handle()
        results["handles"] = [list(h1), list(h2)]
        results["distinct"] = h1 != h2

        x = torch.ones(8, 8, device="cuda")
        g1 = torch.cuda.CUDAGraph()
        g2 = torch.cuda.CUDAGraph()

        with torch.cuda.graph(g1, pool=h1):
            tmp1 = torch.empty(512, 512, dtype=torch.float32, device="cuda")
            y1 = x * 2.0
            del tmp1
        with torch.cuda.graph(g2, pool=h1):
            tmp2 = torch.empty(512, 512, dtype=torch.float32, device="cuda")
            y2 = x * 3.0
            del tmp2

        gc.collect()
        results["g1_pool"] = list(g1.pool())
        results["g2_pool"] = list(g2.pool())
        alloc_both = torch.cuda.memory_allocated()

        g1.reset()
        gc.collect()
        # Shared pool stays pinned while g2 still owns a reference to it.
        results["pinned_after_g1_reset"] = tracker.pool_stats(h1[1])["pinned"]
        alloc_after_g1 = torch.cuda.memory_allocated()

        g2.reset()
        gc.collect()
        results["pinned_after_g2_reset"] = tracker.pool_stats(h1[1])["pinned"]
        alloc_after_g2 = torch.cuda.memory_allocated()

        results["alloc_both"] = alloc_both
        results["alloc_after_g1"] = alloc_after_g1
        results["alloc_after_g2"] = alloc_after_g2
        """,
    )
    assert results["distinct"] is True
    assert len(results["handles"][0]) == 2
    assert results["g1_pool"] == results["handles"][0]
    assert results["g2_pool"] == results["handles"][0]
    assert results["pinned_after_g1_reset"] == 1
    assert results["pinned_after_g2_reset"] == 0
    assert results["alloc_both"] - results["alloc_after_g2"] >= 2 * 1024 * 1024


def test_is_current_stream_capturing_and_error_checks(tmp_path: Path) -> None:
    results = _run_fakecuda(
        tmp_path,
        """
        results["before"] = [
            torch.cuda.is_current_stream_capturing(),
            torch.cuda.graphs.is_current_stream_capturing(),
        ]
        other_stream = torch.cuda.Stream()
        cap_stream = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()

        try:
            g.replay()
            results["replay_before_capture"] = "no_error"
        except RuntimeError as exc:
            results["replay_before_capture"] = type(exc).__name__

        with torch.cuda.graph(g, stream=cap_stream):
            results["during_cuda"] = torch.cuda.is_current_stream_capturing()
            results["during_graphs"] = torch.cuda.graphs.is_current_stream_capturing()
            results["cap_stream_flag"] = cap_stream.is_capturing()
            results["other_stream_flag"] = other_stream.is_capturing()
            a = torch.ones(4, device="cuda")
            b = a + 1.0

        results["after"] = [
            torch.cuda.is_current_stream_capturing(),
            cap_stream.is_capturing(),
        ]
        dump_file = os.path.join(os.getcwd(), "graph.dot")
        g.debug_dump(dump_file)
        results["dot_exists"] = os.path.exists(dump_file)
        results["dot_nonempty"] = os.path.getsize(dump_file) > 0
        g.reset()
        """,
    )
    assert results["before"] == [False, False]
    assert results["replay_before_capture"] == "RuntimeError"
    assert results["during_cuda"] is True
    assert results["during_graphs"] is True
    assert results["cap_stream_flag"] is True
    assert results["other_stream_flag"] is False
    assert results["after"] == [False, False]
    assert results["dot_exists"] is True
    assert results["dot_nonempty"] is True


def test_mempool_and_use_mem_pool(tmp_path: Path) -> None:
    results = _run_fakecuda(
        tmp_path,
        """
        tracker = fakegpu.torch_patch._memory_api_tracker()
        pool1 = torch.cuda.MemPool()
        pool2 = torch.cuda.memory.MemPool()

        results["pool1_id"] = list(pool1.id)
        results["pool2_id"] = list(pool2.id)
        results["distinct_ids"] = pool1.id != pool2.id
        results["use_count_before"] = pool1.use_count()
        results["active_before"] = tracker.active_pool(0)

        with torch.cuda.use_mem_pool(pool1):
            results["active_during"] = tracker.active_pool(0)
            results["use_count_during"] = pool1.use_count()
            t = torch.empty(512, 512, dtype=torch.float32, device="cuda")
            stats_inside = tracker.pool_stats(pool1.id[1])

        results["active_after"] = tracker.active_pool(0)
        results["use_count_after"] = pool1.use_count()
        results["live_bytes_inside"] = stats_inside["live_bytes"]
        results["live_allocs_inside"] = stats_inside["live_allocations"]
        results["snapshot_is_list"] = isinstance(pool1.snapshot(), list)

        del t
        gc.collect()
        results["live_after_del"] = tracker.pool_stats(pool1.id[1])["live_allocations"]
        """,
    )
    assert results["distinct_ids"] is True
    assert len(results["pool1_id"]) == 2
    assert results["active_before"] == 0
    assert results["active_during"] == results["pool1_id"][1]
    assert results["active_after"] == 0
    assert results["use_count_before"] == 1
    assert results["use_count_during"] == 2
    assert results["use_count_after"] == 1
    assert results["live_allocs_inside"] >= 1
    assert results["live_bytes_inside"] >= 512 * 512 * 4
    assert results["snapshot_is_list"] is True
    assert results["live_after_del"] == 0


def test_pinned_pool_deferred_release_allows_host_pointer_reuse() -> None:
    from fakegpu._allocator import _DeviceMemoryTracker

    tracker = _DeviceMemoryTracker([1 << 30])
    pool_id = tracker.create_pool(pin_allocations=True)
    tracker.enter_pool(0, pool_id, pin_allocations=True)
    # Allocate at pointer P, release while pinned (deferred), then reuse P.
    raw_ptr = 0x12340000
    assert tracker.allocate(raw_ptr, 1024 * 1024, 0) is True
    tracker.release(raw_ptr)
    assert tracker.allocate(raw_ptr, 1024 * 1024, 0) is True
    tracker.release(raw_ptr)
    tracker.exit_pool(0, pool_id)

    stats = tracker.pool_stats(pool_id)
    assert stats["live_allocations"] == 2
    assert stats["deferred_releases"] == 2
    assert stats["live_bytes"] == 2 * 1024 * 1024
    assert tracker.memory_allocated(0) >= 2 * 1024 * 1024

    tracker.release_pool(pool_id)
    assert tracker.memory_allocated(0) == 0
