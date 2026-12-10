from __future__ import annotations

import ctypes as ct
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fakegpu import _api


ROOT = Path(__file__).resolve().parents[1]


def _resolve_build_dir() -> Path | None:
    for candidate in (
        os.environ.get("FAKEGPU_BUILD_DIR"),
        str(ROOT / "build_verify"),
        str(ROOT / "build"),
    ):
        if not candidate:
            continue
        path = Path(candidate)
        if (path / "libcudart.so.13").is_file() and (path / "libcublas.so.13").is_file():
            return path
    return None


def test_cuda_abi_routing_env_selects_so13(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "darwin":
        pytest.skip("CUDA 13 soname split applies to Linux")
    for lib in (
        "libcublas.so.12",
        "libcudart.so.12",
        "libcublas.so.13",
        "libcudart.so.13",
        "libcuda.so.1",
        "libnvidia-ml.so.1",
        "libnccl.so.2",
    ):
        (tmp_path / lib).touch()
    monkeypatch.setattr(_api, "library_dir", lambda **kwargs: tmp_path)

    env12 = _api.env(cuda_abi="12", base_env={})
    assert env12["FAKEGPU_CUDA_ABI"] == "12"
    assert "libcudart.so.12" in env12["LD_PRELOAD"]
    assert "libcublas.so.12" in env12["LD_PRELOAD"]
    assert "libcudart.so.13" not in env12["LD_PRELOAD"]

    env13 = _api.env(cuda_abi="13", base_env={})
    assert env13["FAKEGPU_CUDA_ABI"] == "13"
    assert "libcudart.so.13" in env13["LD_PRELOAD"]
    assert "libcublas.so.13" in env13["LD_PRELOAD"]
    assert "libcudart.so.12" not in env13["LD_PRELOAD"]

    with pytest.raises(ValueError, match="cuda_abi"):
        _api.env(cuda_abi="11", base_env={})


def test_cuda_abi_auto_detects_elf_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "darwin":
        pytest.skip("ELF CUDA ABI detection applies to Linux")
    for lib in (
        "libcublas.so.12",
        "libcudart.so.12",
        "libcublas.so.13",
        "libcudart.so.13",
        "libcuda.so.1",
        "libnvidia-ml.so.1",
        "libnccl.so.2",
    ):
        (tmp_path / lib).touch()
    fake_elf13 = tmp_path / "app_cu13"
    fake_elf13.write_bytes(b"\x7fELF\x00\x00libcudart.so.13\x00")
    monkeypatch.setattr(_api, "library_dir", lambda **kwargs: tmp_path)
    monkeypatch.setattr(_api.shutil, "which", lambda name: None)

    assert _api.detect_cuda_abi(fake_elf13) == "13"
    env_auto = _api.env(cuda_abi="auto", executable=fake_elf13, base_env={})
    assert "libcudart.so.13" in env_auto["LD_PRELOAD"]
    assert "libcublas.so.13" in env_auto["LD_PRELOAD"]


def test_native_cuda13_versions_and_sonames() -> None:
    if sys.platform == "darwin":
        pytest.skip("CUDA 13 soname split applies to Linux")
    build_dir = _resolve_build_dir()
    if build_dir is None:
        pytest.skip("CUDA 13 native artifacts not built")

    code = f"""
import ctypes as ct
cudart12 = ct.CDLL({str(build_dir / 'libcudart.so.12')!r})
cudart13 = ct.CDLL({str(build_dir / 'libcudart.so.13')!r})
cublas12 = ct.CDLL({str(build_dir / 'libcublas.so.12')!r})
cublas13 = ct.CDLL({str(build_dir / 'libcublas.so.13')!r})

v12 = ct.c_int(0)
v13 = ct.c_int(0)
assert cudart12.cudaRuntimeGetVersion(ct.byref(v12)) == 0
assert cudart13.cudaRuntimeGetVersion(ct.byref(v13)) == 0
assert v12.value == 12000, v12.value
assert v13.value == 13000, v13.value

h12, h13 = ct.c_void_p(), ct.c_void_p()
assert cublas12.cublasCreate_v2(ct.byref(h12)) == 0
assert cublas13.cublasCreate_v2(ct.byref(h13)) == 0
bv12, bv13 = ct.c_int(0), ct.c_int(0)
assert cublas12.cublasGetVersion_v2(h12, ct.byref(bv12)) == 0
assert cublas13.cublasGetVersion_v2(h13, ct.byref(bv13)) == 0
assert bv12.value == 120001, bv12.value
assert bv13.value == 130000, bv13.value
assert cublas12.cublasDestroy_v2(h12) == 0
assert cublas13.cublasDestroy_v2(h13) == 0
"""
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["FAKEGPU_TERMINAL_REPORT"] = "0"
    env["FAKEGPU_REPORT_PATH"] = os.devnull
    res = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True)
    assert res.returncode == 0, res.stderr


def test_native_cuda_graph_dag_and_stream_capture() -> None:
    build_dir = _resolve_build_dir()
    if build_dir is None:
        pytest.skip("Native build artifacts not available")

    cudart_path = build_dir / ("libcudart.dylib" if sys.platform == "darwin" else "libcudart.so.12")
    code = f"""
import ctypes as ct

cudart = ct.CDLL({str(cudart_path)!r})
P = ct.c_void_p
S = ct.c_size_t
U = ct.c_uint
I = ct.c_int
ULL = ct.c_ulonglong

HostFn = ct.CFUNCTYPE(None, P)

class HostNodeParams(ct.Structure):
    _fields_ = [("fn", HostFn), ("userData", P)]

class MemsetParams(ct.Structure):
    _fields_ = [
        ("dst", P), ("pitch", S), ("value", U),
        ("elementSize", U), ("width", S), ("height", S),
    ]

cudart.cudaMalloc.argtypes = [ct.POINTER(P), S]
cudart.cudaFree.argtypes = [P]
cudart.cudaMemcpy.argtypes = [P, P, S, I]
cudart.cudaMemcpyAsync.argtypes = [P, P, S, I, P]
cudart.cudaMemsetAsync.argtypes = [P, I, S, P]
cudart.cudaLaunchHostFunc.argtypes = [P, HostFn, P]
cudart.cudaStreamCreate.argtypes = [ct.POINTER(P)]
cudart.cudaStreamDestroy.argtypes = [P]
cudart.cudaStreamBeginCapture.argtypes = [P, I]
cudart.cudaStreamEndCapture.argtypes = [P, ct.POINTER(P)]
cudart.cudaStreamIsCapturing.argtypes = [P, ct.POINTER(I)]
cudart.cudaStreamGetCaptureInfo_v2.argtypes = [
    P, ct.POINTER(I), ct.POINTER(ULL), ct.POINTER(P), ct.POINTER(P), ct.POINTER(S),
]
cudart.cudaGraphCreate.argtypes = [ct.POINTER(P), U]
cudart.cudaGraphDestroy.argtypes = [P]
cudart.cudaGraphAddMemsetNode.argtypes = [ct.POINTER(P), P, ct.POINTER(P), S, P]
cudart.cudaGraphAddHostNode.argtypes = [ct.POINTER(P), P, ct.POINTER(P), S, P]
cudart.cudaGraphAddChildGraphNode.argtypes = [ct.POINTER(P), P, ct.POINTER(P), S, P]
cudart.cudaGraphAddDependencies.argtypes = [P, ct.POINTER(P), ct.POINTER(P), S]
cudart.cudaGraphGetNodes.argtypes = [P, ct.POINTER(P), ct.POINTER(S)]
cudart.cudaGraphGetRootNodes.argtypes = [P, ct.POINTER(P), ct.POINTER(S)]
cudart.cudaGraphGetEdges.argtypes = [P, ct.POINTER(P), ct.POINTER(P), ct.POINTER(S)]
cudart.cudaGraphClone.argtypes = [ct.POINTER(P), P]
cudart.cudaGraphNodeFindInClone.argtypes = [ct.POINTER(P), P, P]
cudart.cudaGraphNodeGetType.argtypes = [P, ct.POINTER(I)]
cudart.cudaGraphInstantiateWithFlags.argtypes = [ct.POINTER(P), P, ULL]
cudart.cudaGraphExecDestroy.argtypes = [P]
cudart.cudaGraphLaunch.argtypes = [P, P]

# 1. Explicit DAG: memset -> host callback + child graph + clone + cycle detection
dev_buf = P()
assert cudart.cudaMalloc(ct.byref(dev_buf), 16) == 0
order = []

@HostFn
def on_host_1(_):
    order.append("host1")

@HostFn
def on_host_2(_):
    order.append("child_host")

child = P()
assert cudart.cudaGraphCreate(ct.byref(child), 0) == 0
child_node = P()
h2_params = HostNodeParams(on_host_2, None)
assert cudart.cudaGraphAddHostNode(ct.byref(child_node), child, None, 0, ct.byref(h2_params)) == 0

graph = P()
assert cudart.cudaGraphCreate(ct.byref(graph), 0) == 0
n_memset, n_host, n_child = P(), P(), P()
ms_params = MemsetParams(dev_buf, 16, 0x05060708, 4, 4, 1)
assert cudart.cudaGraphAddMemsetNode(ct.byref(n_memset), graph, None, 0, ct.byref(ms_params)) == 0
h1_params = HostNodeParams(on_host_1, None)
dep1 = (P * 1)(n_memset)
assert cudart.cudaGraphAddHostNode(ct.byref(n_host), graph, dep1, 1, ct.byref(h1_params)) == 0
dep2 = (P * 1)(n_host)
assert cudart.cudaGraphAddChildGraphNode(ct.byref(n_child), graph, dep2, 1, child) == 0

num_nodes, num_roots, num_edges = S(0), S(0), S(0)
assert cudart.cudaGraphGetNodes(graph, None, ct.byref(num_nodes)) == 0
assert cudart.cudaGraphGetRootNodes(graph, None, ct.byref(num_roots)) == 0
assert cudart.cudaGraphGetEdges(graph, None, None, ct.byref(num_edges)) == 0
assert (num_nodes.value, num_roots.value, num_edges.value) == (3, 1, 2)

node_type = I(-1)
assert cudart.cudaGraphNodeGetType(n_host, ct.byref(node_type)) == 0
assert node_type.value == 3  # cudaGraphNodeTypeHost

cloned = P()
assert cudart.cudaGraphClone(ct.byref(cloned), graph) == 0
cloned_host = P()
assert cudart.cudaGraphNodeFindInClone(ct.byref(cloned_host), n_host, cloned) == 0
assert cloned_host.value and cloned_host.value != n_host.value

exec_handle = P()
assert cudart.cudaGraphInstantiateWithFlags(ct.byref(exec_handle), cloned, 0) == 0
assert cudart.cudaGraphLaunch(exec_handle, None) == 0
assert order == ["host1", "child_host"], order
host_out = (ct.c_uint32 * 4)()
assert cudart.cudaMemcpy(host_out, dev_buf, 16, 2) == 0
assert list(host_out) == [0x05060708] * 4, list(host_out)

# Replay a second time
assert cudart.cudaGraphLaunch(exec_handle, None) == 0
assert order == ["host1", "child_host", "host1", "child_host"], order

# Cycle detection on instantiate
src_arr = (P * 1)(n_child)
dst_arr = (P * 1)(n_memset)
assert cudart.cudaGraphAddDependencies(graph, src_arr, dst_arr, 1) == 0
bad_exec = P()
assert cudart.cudaGraphInstantiateWithFlags(ct.byref(bad_exec), graph, 0) != 0

# 2. Stream capture: memset -> memcpy -> host callback -> end -> instantiate -> launch
stream = P()
assert cudart.cudaStreamCreate(ct.byref(stream)) == 0
cap_dst = (ct.c_uint8 * 8)()
assert cudart.cudaStreamBeginCapture(stream, 0) == 0
status = I(0)
assert cudart.cudaStreamIsCapturing(stream, ct.byref(status)) == 0
assert status.value == 1
assert cudart.cudaMemsetAsync(dev_buf, 0x2A, 8, stream) == 0
assert cudart.cudaMemcpyAsync(cap_dst, dev_buf, 8, 2, stream) == 0
cap_events = []

@HostFn
def on_cap(_):
    cap_events.append(list(cap_dst))

assert cudart.cudaLaunchHostFunc(stream, on_cap, None) == 0
# Nothing should have executed yet during capture
assert list(cap_dst) == [0] * 8 and cap_events == []

cap_graph = P()
assert cudart.cudaStreamEndCapture(stream, ct.byref(cap_graph)) == 0
cap_exec = P()
assert cudart.cudaGraphInstantiateWithFlags(ct.byref(cap_exec), cap_graph, 0) == 0
assert cudart.cudaGraphLaunch(cap_exec, stream) == 0
assert list(cap_dst) == [0x2A] * 8, list(cap_dst)
assert cap_events == [[0x2A] * 8], cap_events

assert cudart.cudaGraphExecDestroy(cap_exec) == 0
assert cudart.cudaGraphDestroy(cap_graph) == 0
assert cudart.cudaGraphExecDestroy(exec_handle) == 0
assert cudart.cudaGraphDestroy(cloned) == 0
assert cudart.cudaGraphDestroy(graph) == 0
assert cudart.cudaGraphDestroy(child) == 0
assert cudart.cudaStreamDestroy(stream) == 0
assert cudart.cudaFree(dev_buf) == 0
"""
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["FAKEGPU_TERMINAL_REPORT"] = "0"
    env["FAKEGPU_REPORT_PATH"] = os.devnull
    res = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True)
    assert res.returncode == 0, res.stderr
