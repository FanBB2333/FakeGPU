"""Tests for FakeCUDA distributed memory accounting and multi-process FSDP1/FSDP2."""

from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import sys
import textwrap
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _run_subprocess(
    tmp_path: Path, body: str, *, extra_env: dict[str, str] | None = None
) -> dict:
    script = (
        textwrap.dedent(
            """
            import gc, json, os
            for name in (
                "MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK",
                "TORCHELASTIC_RUN_ID", "FAKEGPU_DIST_COLLECTIVES",
            ):
                os.environ.pop(name, None)
            os.environ["FAKEGPU_TERMINAL_REPORT"] = "0"
            import fakegpu
            fakegpu.init(runtime="fakecuda", profile="a100", device_count=4)
            import torch, torch.distributed as dist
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
        "FAKEGPU_DDP_BUCKET_ACCOUNTING",
        "FAKEGPU_NCCL_BUFFER_BYTES",
    ):
        env.pop(name, None)
    if extra_env:
        env.update(extra_env)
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


def test_ddp_bucket_accounting_and_rebuild_and_teardown(tmp_path: Path) -> None:
    results = _run_subprocess(
        tmp_path,
        """
        from torch.nn.parallel import DistributedDataParallel as DDP

        dist.init_process_group("nccl", world_size=2, rank=0)
        torch.cuda.set_device(0)

        # 4 layers of 256x256 fp32 = 4 * 256 KiB = 1 MiB total trainable params
        model = torch.nn.Sequential(
            *(torch.nn.Linear(256, 256, bias=False) for _ in range(4))
        ).cuda()
        expected_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

        ddp = DDP(model, device_ids=[0], bucket_cap_mb=0.5)
        snap_init = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["expected_bytes"] = expected_bytes
        results["ddp_bucket_init"] = snap_init["current_bytes_by_category"].get(
            "ddp_bucket", 0
        )
        results["init_bucket_ptrs"] = len(ddp._fakegpu_bucket_ptrs)

        # First backward records gradient order; second forward rebuilds buckets
        x = torch.randn(4, 256, device="cuda")
        ddp(x).sum().backward()
        ddp.zero_grad()
        ddp(x).sum().backward()
        snap_rebuild = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["ddp_bucket_rebuild"] = snap_rebuild["current_bytes_by_category"].get(
            "ddp_bucket", 0
        )
        results["rebuild_bucket_ptrs"] = len(ddp._fakegpu_bucket_ptrs)

        del ddp, model, x
        gc.collect()
        snap_after = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["ddp_bucket_after_del"] = snap_after["current_bytes_by_category"].get(
            "ddp_bucket", 0
        )
        dist.destroy_process_group()
        """,
    )
    assert results["ddp_bucket_init"] == results["expected_bytes"]
    assert results["ddp_bucket_rebuild"] == results["expected_bytes"]
    assert results["rebuild_bucket_ptrs"] >= 2
    assert results["ddp_bucket_after_del"] == 0


def test_ddp_bucket_accounting_opt_out(tmp_path: Path) -> None:
    results = _run_subprocess(
        tmp_path,
        """
        from torch.nn.parallel import DistributedDataParallel as DDP

        dist.init_process_group("nccl", world_size=2, rank=0)
        torch.cuda.set_device(0)
        model = torch.nn.Linear(128, 128, bias=False).cuda()
        ddp = DDP(model, device_ids=[0])
        snap = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["ddp_bucket"] = snap["current_bytes_by_category"].get("ddp_bucket", 0)
        dist.destroy_process_group()
        """,
        extra_env={"FAKEGPU_DDP_BUCKET_ACCOUNTING": "0"},
    )
    assert results["ddp_bucket"] == 0


def test_nccl_buffer_accounting_explicit_auto_and_default(
    tmp_path: Path,
) -> None:
    # Default (unset): 0 overhead
    default_res = _run_subprocess(
        tmp_path,
        """
        dist.init_process_group("nccl", world_size=4, rank=0)
        snap = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["nccl_buffer"] = snap["current_bytes_by_category"].get("nccl_buffer", 0)
        dist.destroy_process_group()
        """,
    )
    assert default_res["nccl_buffer"] == 0

    # Explicit byte budget
    explicit_bytes = 12 * 1024 * 1024
    explicit_res = _run_subprocess(
        tmp_path,
        """
        dist.init_process_group("nccl", world_size=4, rank=0)
        snap_during = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["during"] = snap_during["current_bytes_by_category"].get("nccl_buffer", 0)
        dist.destroy_process_group()
        snap_after = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["after"] = snap_after["current_bytes_by_category"].get("nccl_buffer", 0)
        """,
        extra_env={"FAKEGPU_NCCL_BUFFER_BYTES": str(explicit_bytes)},
    )
    assert explicit_res["during"] == explicit_bytes
    assert explicit_res["after"] == 0

    # "auto": world_size * 4 MiB on nccl, 0 on gloo
    auto_res = _run_subprocess(
        tmp_path,
        """
        dist.init_process_group("nccl", world_size=4, rank=0)
        snap_nccl = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["nccl_auto"] = snap_nccl["current_bytes_by_category"].get("nccl_buffer", 0)
        dist.destroy_process_group()
        snap_after = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["nccl_after"] = snap_after["current_bytes_by_category"].get("nccl_buffer", 0)

        dist.init_process_group("gloo", world_size=4, rank=0)
        snap_gloo = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["gloo_auto"] = snap_gloo["current_bytes_by_category"].get("nccl_buffer", 0)
        dist.destroy_process_group()
        """,
        extra_env={"FAKEGPU_NCCL_BUFFER_BYTES": "auto"},
    )
    assert auto_res["nccl_auto"] == 4 * 4 * 1024 * 1024
    assert auto_res["nccl_after"] == 0
    assert auto_res["gloo_auto"] == 0


def test_fsdp2_dtensor_device_and_optimizer_memory_tracking(
    tmp_path: Path,
) -> None:
    results = _run_subprocess(
        tmp_path,
        """
        from torch.distributed.fsdp import fully_shard

        dist.init_process_group("nccl", world_size=1, rank=0)
        torch.cuda.set_device(0)

        model = torch.nn.Sequential(
            torch.nn.Linear(256, 256, bias=False),
            torch.nn.Linear(256, 256, bias=False),
        ).cuda()
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

        for layer in model:
            fully_shard(layer)
        fully_shard(model)

        results["param_bytes"] = param_bytes
        results["param_devices"] = [str(p.device) for p in model.parameters()]
        results["param_is_cuda"] = [bool(p.is_cuda) for p in model.parameters()]
        results["param_get_device"] = [int(p.get_device()) for p in model.parameters()]

        snap_sharded = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["cat_after_shard"] = dict(snap_sharded["current_bytes_by_category"])

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(4, 256, device="cuda")
        model(x).pow(2).mean().backward()
        opt.step()

        snap_step = fakegpu.torch_patch.memory_snapshot()["devices"][0]
        results["cat_after_step"] = dict(snap_step["current_bytes_by_category"])
        dist.destroy_process_group()
        """,
    )
    param_bytes = results["param_bytes"]
    assert results["param_devices"] == ["cuda:0", "cuda:0"]
    assert results["param_is_cuda"] == [True, True]
    assert results["param_get_device"] == [0, 0]
    assert results["cat_after_shard"].get("parameter", 0) == param_bytes
    assert results["cat_after_step"].get("parameter", 0) == param_bytes
    assert results["cat_after_step"].get("gradient", 0) == param_bytes
    assert results["cat_after_step"].get("optimizer_state", 0) == 2 * param_bytes


# ---------------------------------------------------------------------------
# Multi-process (2-rank spawn) FSDP1 & FSDP2 verification
# ---------------------------------------------------------------------------


def _mp_fsdp_worker(
    rank: int,
    world_size: int,
    port: int,
    mode: str,
    home_dir: str,
    out_queue: Any,
) -> None:
    os.environ["FAKEGPU_TERMINAL_REPORT"] = "0"
    os.environ["FAKEGPU_HOME"] = home_dir
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    for name in (
        "FAKEGPU_PROFILE",
        "FAKEGPU_PROFILES",
        "FAKEGPU_DEVICE_COUNT",
        "FAKEGPU_RUN_DIR",
        "FAKEGPU_NCCL_BUFFER_BYTES",
    ):
        os.environ.pop(name, None)

    import fakegpu

    fakegpu.init(runtime="fakecuda", profile="a100", device_count=world_size)
    import gc
    import torch
    import torch.distributed as dist

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    torch.manual_seed(123)
    base_model = torch.nn.Sequential(
        torch.nn.Linear(128, 128, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 32, bias=False),
    )
    full_param_bytes = sum(
        p.numel() * p.element_size() for p in base_model.parameters()
    )

    if mode in ("fsdp1_full", "fsdp1_shard_grad_op"):
        from torch.distributed.fsdp import (
            FullyShardedDataParallel as FSDP,
            ShardingStrategy,
        )

        strategy = (
            ShardingStrategy.FULL_SHARD
            if mode == "fsdp1_full"
            else ShardingStrategy.SHARD_GRAD_OP
        )
        model = FSDP(
            base_model.cuda(rank),
            device_id=rank,
            sharding_strategy=strategy,
        )
        local_param_bytes = sum(
            p.numel() * p.element_size() for p in model.parameters()
        )
        param_devices = [str(p.device) for p in model.parameters()]
    elif mode in ("fsdp2_full", "fsdp2_no_reshard"):
        from torch.distributed.fsdp import fully_shard

        model = base_model.cuda(rank)
        reshard = mode == "fsdp2_full"
        for sub in model:
            if isinstance(sub, torch.nn.Linear):
                fully_shard(sub, reshard_after_forward=reshard)
        fully_shard(model, reshard_after_forward=reshard)
        local_param_bytes = sum(
            p._local_tensor.numel() * p._local_tensor.element_size()
            for p in model.parameters()
        )
        param_devices = [str(p.device) for p in model.parameters()]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    gc.collect()
    mem_after_shard = torch.cuda.memory_allocated(rank)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    if mode.startswith("fsdp2"):
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

    # Deterministic per-rank mini-batch (drawn on CPU so it matches CPU reference)
    torch.manual_seed(1000 + rank)
    x = torch.randn(4, 128).to(f"cuda:{rank}")
    loss = model(x).pow(2).mean()
    loss.backward()
    backward = fakegpu.torch_patch.memory_snapshot()["devices"][rank]
    grad_bytes = backward["current_bytes_by_category"].get("gradient", 0)
    optimizer.step()

    snap = fakegpu.torch_patch.memory_snapshot()["devices"][rank]
    cats = dict(snap["current_bytes_by_category"])

    # Gather full weights after step to check numerical consistency
    if mode.startswith("fsdp2"):
        full_weights = [
            p.full_tensor().detach().cpu().reshape(-1).tolist()[:8]
            for p in model.parameters()
        ]
    else:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        with FSDP.summon_full_params(model):
            full_weights = [
                p.detach().cpu().reshape(-1).tolist()[:8]
                for p in model.module.parameters()
            ]

    out_queue.put(
        {
            "rank": rank,
            "loss": float(loss.item()),
            "full_param_bytes": full_param_bytes,
            "local_param_bytes": local_param_bytes,
            "param_devices": param_devices,
            "mem_after_shard": mem_after_shard,
            "grad_bytes": grad_bytes,
            "categories": cats,
            "weights_head": full_weights,
        }
    )
    dist.destroy_process_group()


def _run_2rank_fsdp(tmp_path: Path, mode: str) -> dict[int, dict]:
    ctx = mp.get_context("spawn")
    port = _free_port()
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_fsdp_worker,
            args=(rank, 2, port, mode, str(tmp_path / f"home_{rank}"), queue),
        )
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=120)
    assert [proc.exitcode for proc in procs] == [0, 0]
    results = {}
    for _ in range(2):
        item = queue.get(timeout=10)
        results[item["rank"]] = item
    return results


@pytest.mark.parametrize("mode", ["fsdp1_full", "fsdp1_shard_grad_op"])
def test_multiprocess_fsdp1_sharding_and_numerical_equivalence(
    tmp_path: Path, mode: str
) -> None:
    import torch

    ranks = _run_2rank_fsdp(tmp_path, mode)

    # Compute exact unsharded 2-rank data-parallel SGD reference on CPU.
    torch.manual_seed(123)
    ref_model = torch.nn.Sequential(
        torch.nn.Linear(128, 128, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 32, bias=False),
    )
    ref_opt = torch.optim.SGD(ref_model.parameters(), lr=0.1)
    xs = []
    for r in range(2):
        torch.manual_seed(1000 + r)
        xs.append(torch.randn(4, 128))
    ref_losses = [ref_model(x).pow(2).mean() for x in xs]
    (sum(ref_losses) / 2.0).backward()
    ref_opt.step()
    ref_weights = [
        p.detach().reshape(-1).tolist()[:8] for p in ref_model.parameters()
    ]

    for r in range(2):
        assert ranks[r]["param_devices"] == [f"cuda:{r}"]
        assert ranks[r]["local_param_bytes"] == ranks[r]["full_param_bytes"] // 2
        assert ranks[r]["loss"] == pytest.approx(float(ref_losses[r].item()), abs=1e-5)
        for got_w, want_w in zip(ranks[r]["weights_head"], ref_weights):
            assert got_w == pytest.approx(want_w, abs=1e-5)
    assert ranks[0]["weights_head"] == ranks[1]["weights_head"]


@pytest.mark.parametrize("mode", ["fsdp2_full", "fsdp2_no_reshard"])
def test_multiprocess_fsdp2_sharding_numerical_and_memory(
    tmp_path: Path, mode: str
) -> None:
    import torch

    ranks = _run_2rank_fsdp(tmp_path, mode)

    # Reference 2-rank averaged gradient AdamW step on CPU.
    torch.manual_seed(123)
    ref_model = torch.nn.Sequential(
        torch.nn.Linear(128, 128, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 32, bias=False),
    )
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=0.05)
    xs = []
    for r in range(2):
        torch.manual_seed(1000 + r)
        xs.append(torch.randn(4, 128))
    ref_losses = [ref_model(x).pow(2).mean() for x in xs]
    (sum(ref_losses) / 2.0).backward()
    ref_opt.step()
    ref_weights = [
        p.detach().reshape(-1).tolist()[:8] for p in ref_model.parameters()
    ]

    for r in range(2):
        expected_shard = ranks[r]["full_param_bytes"] // 2
        assert ranks[r]["local_param_bytes"] == expected_shard
        assert ranks[r]["grad_bytes"] == expected_shard
        assert ranks[r]["param_devices"] == [f"cuda:{r}", f"cuda:{r}"]
        assert ranks[r]["loss"] == pytest.approx(float(ref_losses[r].item()), abs=1e-5)
        # Each rank tracks its sharded parameters and AdamW optimizer state (2x shard bytes).
        assert ranks[r]["categories"].get("parameter", 0) == expected_shard
        assert ranks[r]["categories"].get("optimizer_state", 0) == 2 * expected_shard
        for got_w, want_w in zip(ranks[r]["weights_head"], ref_weights):
            assert got_w == pytest.approx(want_w, abs=1e-5)
    assert ranks[0]["weights_head"] == ranks[1]["weights_head"]


def test_dtensor_with_unwrapped_cpu_local_tensor_reports_cuda_device(
    tmp_path: Path,
) -> None:
    """PyTorch 2.10+ C++ DTensor.__new__ strips FakeCudaTensor from _local_tensor;
    device queries must still resolve to the simulated CUDA device via mesh/tracker.
    """
    results = _run_subprocess(
        tmp_path,
        """
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor import DTensor, Shard

        dist.init_process_group("nccl", world_size=1, rank=0)
        torch.cuda.set_device(2)
        mesh = DeviceMesh("cuda", [0])
        plain_cpu_local = torch.zeros(4, 4, dtype=torch.float32)
        dt = DTensor.from_local(plain_cpu_local, mesh, [Shard(0)])
        results["device"] = str(dt.device)
        results["is_cuda"] = bool(dt.is_cuda)
        results["get_device"] = int(dt.get_device())
        dist.destroy_process_group()
        """,
    )
    assert results["device"] == "cuda:2"
    assert results["is_cuda"] is True
    assert results["get_device"] == 2
