"""Monkeypatch ``torch.cuda`` so CUDA-dependent code runs on CPU.

On systems without an NVIDIA GPU (or with a CPU-only PyTorch build), this
module transparently provides CUDA-visible tensor semantics backed by CPU.
It uses a **two-layer architecture**:

1. **Base layer**: the vendored upstream ``FakeCudaTensor`` backend
   (``fakegpu/_upstream.py``, from `pytorch-fakegpu`_ by FanBB2333).  Uses
   ``torch.Tensor._make_subclass`` + ``__torch_function__`` so that
   ``tensor.device`` reports ``cuda:N`` and ``tensor.is_cuda`` returns ``True``.

2. **Enhancement layer**: FakeGPU additions applied on top — GPU profiles,
   per-device memory tracking with OOM simulation, autocast dtype validation,
   cross-device operation guards, and terminal summary reporting.

The base layer is always available because ``fakegpu._upstream`` ships with
this package; ``patch()`` raises if it cannot be activated.

.. _pytorch-fakegpu: https://github.com/FanBB2333/pytorch-fakegpu

Verified PyTorch versions: **torch 2.6.0 -- 2.11.0** (all pass 30/30 validation steps).

Usage::

    import fakegpu
    fakegpu.init(runtime="fakecuda")
    # or: fakegpu.patch_torch()

    import torch
    # Everything below "just works" on CPU.
    x = torch.randn(3, 3, device="cuda")
    assert x.device.type == "cuda"
    assert x.is_cuda is True
    model = torch.nn.Linear(3, 3).cuda()
    y = model(x)
"""

from __future__ import annotations

import atexit
import dataclasses
import functools
import importlib
import operator
import os
import re
import sys
import time
import traceback
import weakref
import warnings
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from . import _monitor_activity

from ._allocator import (
    _DeviceMemoryTracker,
    _record_dispatch_tracking,
    _reset_dispatch_tracking_stats,
)
from ._cross_device import (
    _BINARY_DUNDER_TORCH_OPS,
    _CROSS_DEVICE_CHECK,
    _is_fake_tensor,
    _wrap_multi_tensor_op,
    _wrap_tensor_binary_op,
)
from ._ecosystem_compat import (
    _patch_accelerate_utils,
    _patch_fsdp_device_handling,
    _patch_fsdp_runtime_compat,
    _patch_fsdp_simulated_gpu,
    _patch_upstream_all_gather_object,
    _patch_upstream_fakecuda_tensor_compat,
)
from ._torch_reporting import (
    _arch_name,  # noqa: F401 - preserve the historical private import path
    _fmt_bytes,  # noqa: F401 - preserve the historical private import path
    render_terminal_summary as _render_terminal_summary,
)
from ._profiles import (
    _profile_entry,
    _resolve_per_device_profiles,
    _resolve_profile_id,
)
_patched = False
_patch_result: "PatchResult | None" = None
_upstream_mod: Any = None  # Set when upstream FakeCudaTensor backend is active

# ---------------------------------------------------------------------------
# Configuration – mirrors the active FakeGPU profile when available.
# ---------------------------------------------------------------------------

_NUM_DEVICES = int(os.environ.get("FAKEGPU_DEVICE_COUNT", "8"))
_DEVICE_PROFILES: list[dict[str, Any]] = _resolve_per_device_profiles(_NUM_DEVICES)

_default_profile = _profile_entry(_resolve_profile_id() or "")
_DEVICE_NAME = os.environ.get("FAKEGPU_DEVICE_NAME") or _default_profile["name"]
_COMPUTE_MAJOR = _default_profile["compute_major"]
_COMPUTE_MINOR = _default_profile["compute_minor"]
_TOTAL_MEMORY = _default_profile["total_memory"]


def _refresh_runtime_profile_state(
    *, num_devices: int | None = None, device_name: str | None = None
) -> None:
    """Refresh per-device profile globals after runtime options change."""
    global \
        _NUM_DEVICES, \
        _DEVICE_PROFILES, \
        _DEVICE_NAME, \
        _COMPUTE_MAJOR, \
        _COMPUTE_MINOR, \
        _TOTAL_MEMORY

    if num_devices is None:
        num_devices = int(os.environ.get("FAKEGPU_DEVICE_COUNT", str(_NUM_DEVICES)))
    _NUM_DEVICES = int(num_devices)
    os.environ["FAKEGPU_DEVICE_COUNT"] = str(_NUM_DEVICES)

    _DEVICE_PROFILES = _resolve_per_device_profiles(_NUM_DEVICES)

    if _DEVICE_PROFILES:
        first = _DEVICE_PROFILES[0]
        _COMPUTE_MAJOR = first["compute_major"]
        _COMPUTE_MINOR = first["compute_minor"]
        _TOTAL_MEMORY = first["total_memory"]
        _DEVICE_NAME = first["name"]
    if device_name is not None:
        _DEVICE_NAME = device_name


# ---------------------------------------------------------------------------
# Memory tracking: per-device memory accounting.
# ---------------------------------------------------------------------------

_MEMORY_TRACKING = os.environ.get("FAKEGPU_MEMORY_TRACKING", "1") != "0"
_DISPATCH_MEMORY_TRACKING = (
    os.environ.get("FAKEGPU_DISPATCH_MEMORY_TRACKING", "1") != "0"
)

_saved_tensor_device: ContextVar[int | None] = ContextVar("fakegpu_saved_tensor_device", default=None)
_ACTIVE_GRAPH_CAPTURE: ContextVar[Any] = ContextVar("fakegpu_active_graph_capture", default=None)
_REPLAYING_GRAPH: ContextVar[bool] = ContextVar("fakegpu_replaying_graph", default=False)


def _dump_terminal_summary() -> None:
    """Print a Report Summary to stderr on process exit.

    Controlled by ``FAKEGPU_TERMINAL_REPORT`` (default: enabled).
    """
    if os.environ.get("FAKEGPU_TERMINAL_REPORT", "1") == "0":
        return
    _render_terminal_summary(
        _memory_tracker,
        _DEVICE_PROFILES,
        transfers=_transfer_snapshot(),
    )
    vc = _virtual_clock
    if vc is not None:
        from ._virtual_clock import configured_perf_trace_path

        sys.stderr.write(
            vc.format_summary_line(configured_perf_trace_path()) + "\n"
        )
        sys.stderr.flush()


# Initialized later in patch() after _DEVICE_PROFILES is finalized
_memory_tracker: _DeviceMemoryTracker | None = None
_smi_publisher: Any = None
# Modeled host and peer copies (fakegpu.link_traffic.LinkTraffic)
_link_traffic: Any = None
# Opt-in modeled virtual GPU clock (fakegpu._virtual_clock.VirtualGPUClock)
_virtual_clock: Any = None
_virtual_clock_atexit_registered = False


def _flush_virtual_clock_trace() -> None:
    """Export the virtual clock trace to ``FAKEGPU_PERF_TRACE`` on exit."""
    vc = _virtual_clock
    if vc is None:
        return
    from ._virtual_clock import configured_perf_trace_path

    trace_path = configured_perf_trace_path()
    if trace_path is None:
        return
    # Avoid multi-rank torchrun workers overwriting rank 0's trace file.
    world_size = os.environ.get("WORLD_SIZE", "").strip()
    rank = os.environ.get("RANK", "").strip()
    target = trace_path
    if world_size.isdigit() and int(world_size) > 1 and rank.isdigit() and int(rank) > 0:
        target = trace_path.with_name(f"{trace_path.stem}.rank{rank}{trace_path.suffix}")
    try:
        vc.export_chrome_trace(target)
    except Exception:
        pass


def _init_virtual_clock() -> Any:
    """Initialize or disable the opt-in process-global VirtualGPUClock."""
    global _virtual_clock, _virtual_clock_atexit_registered
    raw_flag = os.environ.get("FAKEGPU_VIRTUAL_CLOCK", "").strip().lower()
    raw_trace = os.environ.get("FAKEGPU_PERF_TRACE", "").strip()
    if raw_flag not in {"1", "true", "yes", "on"} and not raw_trace:
        _virtual_clock = None
        return None
    from ._virtual_clock import VirtualGPUClock, load_configured_microbench

    rank_env = os.environ.get("RANK", "").strip()
    rank = int(rank_env) if rank_env.isdigit() else None
    microbench = load_configured_microbench()
    _virtual_clock = VirtualGPUClock(
        device_profiles=_DEVICE_PROFILES,
        microbench=microbench,
        rank=rank,
    )
    if not _virtual_clock_atexit_registered:
        atexit.register(_flush_virtual_clock_trace)
        _virtual_clock_atexit_registered = True
    return _virtual_clock


def virtual_clock_summary() -> dict[str, Any] | None:
    """Return the current modeled virtual GPU clock summary, or None if disabled."""
    vc = _virtual_clock
    if vc is None:
        return None
    return vc.summary()


def _transfer_snapshot() -> dict[int, dict[str, Any]]:
    traffic = _link_traffic
    if traffic is None:
        return {}
    return traffic.snapshot()


def _smi_memory_snapshot() -> dict[str, Any]:
    snapshot = _memory_tracker.snapshot(_DEVICE_PROFILES)
    if _monitor_activity.enabled():
        activity = _monitor_activity.snapshot()
        for device in snapshot["devices"]:
            device["activity"] = activity.get(device["index"], _monitor_activity.empty())
    transfers = _transfer_snapshot()
    for device in snapshot["devices"]:
        if device["index"] in transfers:
            device["transfer"] = transfers[device["index"]]
    snapshot.update(
        {
            "stage": (
                os.environ.get("FAKEGPU_PREFLIGHT_STAGE")
                or "unknown"
            ),
            "runtime_backend": (
                _patch_result.backend
                if _patch_result is not None
                else "unknown"
            ),
            "memory_tracking_enabled": bool(_MEMORY_TRACKING),
        }
    )
    # ``fakegpu run`` lists a process limited by CUDA_VISIBLE_DEVICES under
    # the run's GPU indices, as nvidia-smi does on a real machine.
    try:
        physical = [int(item) for item in os.environ.get("FAKEGPU_PHYSICAL_INDICES", "").split(",") if item]
    except ValueError:
        physical = []
    for device in snapshot["devices"]:
        if 0 <= device["index"] < len(physical):
            device["index"] = physical[device["index"]]
    return snapshot


def _refresh_smi_publisher() -> None:
    global _smi_publisher
    if _smi_publisher is not None:
        _smi_publisher.stop()
        _smi_publisher = None
    from .smi import SmiStatePublisher, configured_state_path

    path = configured_state_path()
    if path is None or _memory_tracker is None:
        return
    try:
        interval_ms = float(os.environ.get("FAKEGPU_SMI_INTERVAL_MS", "250"))
    except ValueError:
        interval_ms = 250.0
    try:
        overhead = int(os.environ.get("FAKEGPU_SMI_RUNTIME_OVERHEAD_BYTES", "0"))
    except ValueError:
        overhead = 0
    _smi_publisher = SmiStatePublisher(
        path,
        _smi_memory_snapshot,
        interval_seconds=max(50.0, interval_ms) / 1000.0,
        runtime_overhead_bytes=max(0, overhead),
    )
    _smi_publisher.start()


_TRACKED_STORAGE_RECORDS: dict[tuple[int, int], tuple[Any, int, Any, object]] = {}


def _evict_stale_storage_record(tracker: Any, dp: int) -> bool:
    """Release a tracked allocation if its backing CPU storage was freed/resized."""
    key = (id(tracker), int(dp))
    entry = _TRACKED_STORAGE_RECORDS.get(key)
    if entry is None:
        return False
    old_ref, old_nbytes, old_finalizer, _token = entry
    old_storage = old_ref()
    stale = old_storage is None
    if not stale:
        try:
            stale = (
                int(old_storage.data_ptr()) != int(dp)
                or int(old_storage.nbytes()) != int(old_nbytes)
            )
        except Exception:
            stale = True
    if not stale:
        return False
    old_finalizer()
    return True


def _register_tensor_for_memory_tracking(
    tensor: Any,
    device_index: int,
    *,
    metadata: dict[str, Any] | None = None,
    storage_info: tuple[Any, int, int] | None = None,
) -> bool:
    """Register a tensor's memory and set up GC cleanup via weakref."""
    if _is_fake_tensor(tensor):
        return False

    # Functional transforms such as vmap expose BatchedTensorImpl objects
    # whose storage is intentionally inaccessible.  Meta tensors and some
    # external tensor subclasses have the same property.  They do not own a
    # distinct allocation that FakeGPU can track, so skip them without
    # suppressing errors raised later by the actual tracker (notably OOM).
    try:
        if storage_info is None:
            # Query storage from the underlying CPU tensor when available so we
            # do not dispatch through FakeCudaTensor.__torch_function__ (which
            # would record internal bookkeeping calls during CUDAGraph capture).
            raw_for_storage = getattr(tensor, "raw_data", tensor)
            storage = raw_for_storage.untyped_storage()
            dp = int(storage.data_ptr())
            nbytes = int(storage.nbytes())
        else:
            storage, dp, nbytes = storage_info
    except Exception:
        # Inaccessible storage (vmap batched tensors, meta tensors, some
        # subclasses): nothing distinct to track, so skip without suppressing
        # errors raised later by the actual tracker (notably OOM).
        return False

    if dp == 0 or nbytes == 0:
        return False

    # A malformed PYTORCH_CUDA_ALLOC_CONF fails every CUDA allocation; torch
    # 2.10+ raises it as ValueError, which the guard below would swallow.
    tracker = _memory_tracker
    tracker.check_initialized()
    try:
        if tracker.has_allocation(int(dp)):
            if not _evict_stale_storage_record(tracker, int(dp)):
                return False
        allocation_metadata = _tensor_allocation_metadata(tensor)
        allocation_metadata.update(metadata or {})
        did_allocate = tracker.allocate(
            dp,
            nbytes,
            device_index,
            metadata=allocation_metadata,
        )
        if not did_allocate:
            return False

        # Set up weakref callback to release memory when tensor is GC'd.
        # We weakref the storage, not the tensor, because multiple tensor
        # views can share one storage.  The callback is bound to the tracker
        # that owns this allocation: a later patch() call installs a fresh
        # _DeviceMemoryTracker, and stale finalizers must not release into it.
        # Only add weakref if not already tracked (avoid double-counting).
        key = (id(tracker), int(dp))
        token = object()

        def _release_storage(
            _tracker: Any = tracker,
            _key: tuple[int, int] = key,
            _dp: int = int(dp),
            _token: object = token,
        ) -> None:
            current = _TRACKED_STORAGE_RECORDS.get(_key)
            if current is not None and current[3] is _token:
                _TRACKED_STORAGE_RECORDS.pop(_key, None)
                _tracker.release(_dp)

        finalizer = weakref.finalize(storage, _release_storage)
        _TRACKED_STORAGE_RECORDS[key] = (
            weakref.ref(storage),
            int(nbytes),
            finalizer,
            token,
        )
        return True
    except (MemoryError, RuntimeError):
        raise  # Preserve simulated OOM and other tracker errors.
    except Exception:
        return False


def _tensor_allocation_metadata(tensor: Any) -> dict[str, Any]:
    raw = getattr(tensor, "raw_data", tensor)
    shape = _safe_tensor_shape(raw)
    dtype = getattr(raw, "dtype", getattr(tensor, "dtype", None))
    metadata = {
        "dtype": str(dtype) if dtype is not None else None,
        "shape": shape,
        "stage": os.environ.get("FAKEGPU_PREFLIGHT_STAGE") or "unknown",
        "category": _infer_tensor_memory_category(tensor, raw),
    }
    stack = _capture_allocation_stack_trace()
    if stack:
        metadata["stack"] = stack
    return metadata


def _capture_allocation_stack_trace() -> list[dict[str, Any]]:
    if not _truthy_env("FAKEGPU_ALLOCATION_STACKS"):
        return []

    try:
        depth = int(os.environ.get("FAKEGPU_ALLOCATION_STACK_DEPTH", "8"))
    except ValueError:
        depth = 8
    depth = max(1, min(depth, 32))

    frames = traceback.extract_stack()[:-2]
    selected = [
        frame
        for frame in frames
        if not os.path.abspath(frame.filename).startswith(_PACKAGE_PREFIX)
    ] or frames
    return [_frame_record(frame) for frame in selected[-depth:]]


_PACKAGE_PREFIX = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _frame_record(frame: traceback.FrameSummary) -> dict[str, Any]:
    item: dict[str, Any] = {
        "file": frame.filename,
        "line": int(frame.lineno),
        "function": frame.name,
    }
    if frame.line:
        item["code"] = frame.line.strip()
    return item


def _truthy_env(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.lower() in {"1", "true", "yes", "on"}


def _safe_tensor_shape(tensor: Any) -> list[int] | None:
    try:
        return [int(dim) for dim in tuple(tensor.shape)]
    except Exception:
        return None


def _infer_tensor_memory_category(tensor: Any, raw: Any) -> str:
    import torch

    if isinstance(tensor, torch.nn.Parameter) or isinstance(
        raw, torch.nn.Parameter
    ):
        return "parameter"

    try:
        if bool(getattr(raw, "requires_grad", False)):
            return "activation"
    except Exception:
        pass

    if os.environ.get("FAKEGPU_PREFLIGHT_STAGE"):
        return "temporary"

    return "tensor"


def _unwrap_dtensor_local(tensor: Any) -> Any:
    """Return a DTensor's underlying local tensor when present, else ``tensor``."""
    local = getattr(tensor, "_local_tensor", None)
    if local is not None and local is not tensor:
        return local
    return tensor


def _simulated_cuda_device_index(tensor: Any) -> int | None:
    """Return the simulated CUDA device ordinal for a tensor or DTensor, if any."""
    upstream = _upstream_mod
    if upstream is None:
        return None
    fake_cls = upstream.FakeCudaTensor
    target = _unwrap_dtensor_local(tensor)
    if isinstance(target, fake_cls):
        return int(target.device_index)
    is_dtensor = target is not tensor
    if is_dtensor:
        tracker = _memory_tracker
        if tracker is not None:
            dp = _tensor_storage_pointer(target)
            if dp is not None:
                _evict_stale_storage_record(tracker, dp)
                tracked_dev = tracker.allocation_device(int(dp))
                if tracked_dev is not None:
                    return tracked_dev
    mesh = getattr(tensor, "device_mesh", None)
    if mesh is None:
        spec = getattr(tensor, "_spec", None)
        mesh = getattr(spec, "mesh", None) if spec is not None else None
    if mesh is not None and getattr(mesh, "device_type", None) == "cuda":
        return int(upstream._CURRENT_DEVICE)
    return None


def _ensure_tensor_tracked_and_categorized(
    tensor: Any,
    category: str,
    *,
    source: str | None = None,
    fallback_device: int | None = None,
) -> None:
    """Ensure a simulated-CUDA tensor (or DTensor local shard) is tracked and categorized."""
    tracker = _memory_tracker
    if tracker is None or _is_fake_tensor(tensor):
        return
    upstream = _upstream_mod
    fake_cls = upstream.FakeCudaTensor if upstream is not None else ()
    local = _unwrap_dtensor_local(tensor)
    is_dtensor = local is not tensor
    device_index = _simulated_cuda_device_index(tensor)
    if device_index is None and is_dtensor and fallback_device is not None:
        device_index = int(fallback_device)

    if device_index is not None and (isinstance(local, fake_cls) or is_dtensor):
        meta = {"category": category}
        if source:
            meta["source"] = source
        _register_tensor_for_memory_tracking(local, device_index, metadata=meta)
    _mark_tensor_memory_category(local, category)


def _mark_tensor_memory_category(tensor: Any, category: str) -> None:
    tracker = _memory_tracker
    if tracker is None or _is_fake_tensor(tensor):
        return
    dp = _tensor_storage_pointer(tensor)
    if dp and not _evict_stale_storage_record(tracker, dp):
        tracker.mark_category(dp, category)


def _iter_tensors(value: Any):
    import torch

    if isinstance(value, torch.Tensor):
        yield value
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_tensors(item)


def _install_upstream_dispatch_memory_tracking(upstream: Any) -> None:
    if not _MEMORY_TRACKING:
        _reset_dispatch_tracking_stats(enabled=False)
        return

    from torch.utils._python_dispatch import TorchDispatchMode

    class _AllocationTrackingMode(TorchDispatchMode):
        def __init__(self, device_index: int) -> None:
            super().__init__()
            self.device_index = int(device_index)

        def __torch_dispatch__(
            self,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            observe = _monitor_activity.enabled()
            started = time.perf_counter_ns() if observe else 0
            result = func(*args, **(kwargs or {}))
            if observe:
                elapsed = time.perf_counter_ns() - started
                # CPU execution is a load proxy, not an A100 kernel duration.
                # Views/allocations alone do not imply an active GPU engine.
                name = str(func).split(".")[1]
                if name not in {"empty", "empty_strided", "view", "reshape", "detach", "alias", "as_strided"}:
                    tensors = list(_iter_tensors((args, kwargs or {}, result)))
                    io_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tensors)
                    _monitor_activity.record(self.device_index, elapsed, io_bytes)
            tracker = _memory_tracker
            operator = str(func)
            output_tensors = 0
            new_allocations = 0
            alias_outputs = 0
            inaccessible_outputs = 0
            for tensor in _iter_tensors(result):
                output_tensors += 1
                try:
                    storage = tensor.untyped_storage()
                    data_ptr = int(storage.data_ptr())
                    nbytes = int(storage.nbytes())
                    if data_ptr == 0 or nbytes == 0:
                        inaccessible_outputs += 1
                        continue
                except Exception:
                    inaccessible_outputs += 1
                    continue

                allocated = _register_tensor_for_memory_tracking(
                    tensor,
                    self.device_index,
                    metadata={
                        "source": "torch_dispatch",
                        "operator": operator,
                    },
                    storage_info=(storage, data_ptr, nbytes),
                )
                if allocated:
                    new_allocations += 1
                elif tracker.has_allocation(data_ptr):
                    alias_outputs += 1
                else:
                    inaccessible_outputs += 1
            _record_dispatch_tracking(
                operator,
                output_tensors=output_tensors,
                new_allocations=new_allocations,
                alias_outputs=alias_outputs,
                inaccessible_outputs=inaccessible_outputs,
            )
            return result

    @classmethod
    def _tracked_torch_function(
        cls,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        del cls, types
        call_kwargs = kwargs or {}
        device_index = upstream._infer_device_index(args, call_kwargs)
        cpu_args = upstream._tree_map(upstream.unwrap_tensor, args)
        cpu_kwargs = upstream._tree_map(upstream.unwrap_tensor, call_kwargs)
        # Autograd saves CPU-backed tensors during this call. Only these
        # temporaries belong to the simulated device; host graphs do not.
        token = _saved_tensor_device.set(device_index)
        try:
            with _AllocationTrackingMode(device_index) if _DISPATCH_MEMORY_TRACKING else nullcontext():
                result = func(*cpu_args, **cpu_kwargs)
        finally:
            _saved_tensor_device.reset(token)
        wrapped = upstream._tree_map(
            lambda obj: upstream._wrap_function_result(obj, device_index),
            result,
        )
        capture = _ACTIVE_GRAPH_CAPTURE.get()
        if capture is not None and not _REPLAYING_GRAPH.get():
            # Skip pure non-tensor descriptor reads (e.g. .dtype, .shape,
            # .requires_grad) so graph capture does not retain dead tensors or
            # replay metadata queries.
            is_non_tensor_getter = (
                getattr(func, "__name__", None) == "__get__"
                and not any(True for _ in _iter_tensors(wrapped))
            )
            if not is_non_tensor_getter:
                capture._record_op(func, args, call_kwargs, wrapped, device_index)
        vc = _virtual_clock
        if vc is not None and (capture is None or _REPLAYING_GRAPH.get()):
            try:
                stream_id = int(upstream._current_stream(device_index).cuda_stream)
                vc.record_aten_op(
                    device_index,
                    stream_id,
                    func,
                    cpu_args,
                    cpu_kwargs,
                    result,
                    cudagraph=bool(_REPLAYING_GRAPH.get()),
                )
            except Exception:
                pass
        return wrapped

    upstream.FakeCudaTensor.__torch_function__ = _tracked_torch_function
    _reset_dispatch_tracking_stats(enabled=_DISPATCH_MEMORY_TRACKING)


def memory_snapshot() -> dict[str, Any]:
    """Return FakeGPU torch-layer memory metadata for preflight reports."""
    tracker = _memory_tracker
    if tracker is None:
        return {
            "tracking_confidence": "C0_incomplete",
            "devices": [],
        }
    return tracker.snapshot(_DEVICE_PROFILES)


class _TrackedSavedTensor:
    """Small holder used by autograd saved_tensors_hooks.

    Carries the bound release callback of the tracker that allocated the
    saved-tensor bookkeeping, so releasing after a re-patch() never hits a
    replacement tracker.
    """

    __slots__ = (
        "tensor",
        "raw_data_ptr",
        "_release",
        "_finalizer",
        "__weakref__",
    )

    def __init__(
        self,
        tensor: Any,
        raw_data_ptr: int | None,
        release: Any,
    ) -> None:
        self.tensor = tensor
        self.raw_data_ptr = raw_data_ptr
        self._release = release
        self._finalizer: weakref.finalize | None = None


_saved_tensors_hooks_cm: Any = None


def _pack_autograd_saved_tensor(tensor: Any) -> Any:
    tracker = _memory_tracker
    import torch

    try:
        if not isinstance(tensor, torch.Tensor):
            return tensor
        if _is_fake_tensor(tensor):
            return tensor
        storage = tensor.untyped_storage()
        try:
            raw_data_ptr = int(storage.data_ptr())
        except RuntimeError as exc:
            if "Cannot access data pointer" in str(exc):
                return tensor
            raise
        nbytes = int(storage.nbytes())
        if raw_data_ptr == 0 or nbytes == 0:
            return tensor
        _evict_stale_storage_record(tracker, raw_data_ptr)
        metadata = {
            "dtype": str(getattr(tensor, "dtype", None)),
            "shape": _safe_tensor_shape(tensor),
            "stage": os.environ.get("FAKEGPU_PREFLIGHT_STAGE") or "unknown",
        }
        synthetic_ptr = tracker.allocate_saved_tensor(
            raw_data_ptr=raw_data_ptr,
            nbytes=nbytes,
            device=getattr(tensor, "device_index", _saved_tensor_device.get()),
            metadata=metadata,
        )
        if synthetic_ptr is None:
            return tensor
        holder = _TrackedSavedTensor(
            tensor,
            raw_data_ptr,
            tracker.release_saved_tensor,
        )
        holder._finalizer = weakref.finalize(
            holder,
            holder._release,
            raw_data_ptr,
        )
        return holder
    except (MemoryError, RuntimeError):
        raise
    except Exception:
        return tensor


def _unpack_autograd_saved_tensor(value: Any) -> Any:
    if isinstance(value, _TrackedSavedTensor):
        raw_data_ptr = value.raw_data_ptr
        if value._finalizer is not None:
            value._finalizer.detach()
            value._finalizer = None
        if raw_data_ptr is not None:
            value._release(int(raw_data_ptr))
            value.raw_data_ptr = None
        return value.tensor
    return value


def _enter_saved_tensor_hooks() -> None:
    global _saved_tensors_hooks_cm
    try:
        import torch

        hooks = torch.autograd.graph.saved_tensors_hooks(
            _pack_autograd_saved_tensor,
            _unpack_autograd_saved_tensor,
        )
        hooks.__enter__()
        _saved_tensors_hooks_cm = hooks
    except Exception:
        _saved_tensors_hooks_cm = None


def _close_saved_tensor_hooks() -> None:
    global _saved_tensors_hooks_cm
    cm = _saved_tensors_hooks_cm
    _saved_tensors_hooks_cm = None
    if cm is not None:
        cm.__exit__(None, None, None)


def _install_autograd_saved_tensor_tracking() -> None:
    _enter_saved_tensor_hooks()
    atexit.register(_close_saved_tensor_hooks)


@contextmanager
def _suspend_autograd_saved_tensor_tracking():
    """Temporarily remove the global hook for torch.func/export graph capture."""

    global _saved_tensors_hooks_cm
    hooks = _saved_tensors_hooks_cm
    if hooks is None:
        yield
        return

    _saved_tensors_hooks_cm = None
    hooks.__exit__(None, None, None)
    try:
        yield
    finally:
        _enter_saved_tensor_hooks()


def _install_upstream_memory_category_hooks(upstream: Any, torch_mod: Any) -> None:
    module_cls = torch_mod.nn.Module
    for name in ("cuda", "to"):
        original = getattr(module_cls, name)

        @functools.wraps(original)
        def _tracked_module_transfer(self, *args, __original=original, **kwargs):
            result = __original(self, *args, **kwargs)
            _mark_module_memory_categories(result)
            return result

        setattr(module_cls, name, _tracked_module_transfer)

    original_register_parameter = upstream.register_parameter

    @functools.wraps(original_register_parameter)
    def _tracked_register_parameter(tensor):
        result = original_register_parameter(tensor)
        _mark_tensor_memory_category(tensor, "parameter")
        return result

    upstream.register_parameter = _tracked_register_parameter

    fake_tensor_cls = upstream.FakeCudaTensor
    original_backward = fake_tensor_cls.backward

    @functools.wraps(original_backward)
    def _tracked_backward(self, *args, **kwargs):
        vc = _virtual_clock
        if vc is None:
            try:
                return original_backward(self, *args, **kwargs)
            finally:
                _mark_registered_parameter_grads(upstream)

        from torch.utils._python_dispatch import TorchDispatchMode

        dev_idx = int(getattr(self, "device_index", upstream._CURRENT_DEVICE))
        stream_id = int(upstream._current_stream(dev_idx).cuda_stream)
        in_cudagraph = bool(_REPLAYING_GRAPH.get())

        class _VirtualClockBackwardMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, d_args=(), d_kwargs=None):
                res = func(*d_args, **(d_kwargs or {}))
                try:
                    vc.record_aten_op(
                        dev_idx,
                        stream_id,
                        func,
                        d_args,
                        d_kwargs or {},
                        res,
                        cudagraph=in_cudagraph,
                    )
                except Exception:
                    pass
                return res

        try:
            with _VirtualClockBackwardMode():
                return original_backward(self, *args, **kwargs)
        finally:
            _mark_registered_parameter_grads(upstream)

    fake_tensor_cls.backward = _tracked_backward

    original_get = fake_tensor_cls.grad.fget
    original_set = fake_tensor_cls.grad.fset

    def _tracked_grad_get(self):
        result = original_get(self)
        if result is not None:
            _mark_tensor_memory_category(result, "gradient")
        return result

    def _tracked_grad_set(self, value) -> None:
        original_set(self, value)
        if value is not None:
            _mark_tensor_memory_category(value, "gradient")

    fake_tensor_cls.grad = property(_tracked_grad_get, _tracked_grad_set)

    _install_optimizer_state_category_patch(torch_mod)


def _mark_registered_parameter_grads(upstream: Any) -> None:
    for param in list(upstream._REGISTERED_PARAMETERS):
        _mark_tensor_memory_category(param, "parameter")
        try:
            grad = param.grad
        except Exception:
            grad = None
        if grad is not None:
            _mark_tensor_memory_category(grad, "gradient")


def _install_optimizer_state_category_patch(torch_mod: Any) -> None:
    optim_mod = torch_mod.optim

    class_names = (
        "Optimizer",
        "SGD",
        "Adam",
        "AdamW",
        "RMSprop",
        "Adagrad",
        "Adadelta",
    )
    for name in class_names:
        cls = getattr(optim_mod, name)
        # Classes such as AdamW inherit an already wrapped step.
        if "step" not in vars(cls):
            continue
        original_step = cls.step

        @functools.wraps(original_step)
        def _tracked_step(self, *args, __orig_step=original_step, **kwargs):
            try:
                return __orig_step(self, *args, **kwargs)
            finally:
                _mark_optimizer_state_tensors(self)

        cls.step = _tracked_step


def _mark_optimizer_state_tensors(optimizer: Any) -> None:
    try:
        items = list(optimizer.state.items())
    except Exception:
        return
    for param, state in items:
        param_device = _simulated_cuda_device_index(param)
        if param_device is not None:
            _ensure_tensor_tracked_and_categorized(
                param,
                "parameter",
                source="optimizer_param",
                fallback_device=param_device,
            )
            try:
                grad = param.grad
            except Exception:
                grad = None
            if grad is not None:
                _ensure_tensor_tracked_and_categorized(
                    grad,
                    "gradient",
                    source="optimizer_grad",
                    fallback_device=param_device,
                )
        for tensor in _iter_tensors(state):
            _ensure_tensor_tracked_and_categorized(
                tensor,
                "optimizer_state",
                source="optimizer_state",
                fallback_device=param_device,
            )


def _mark_module_memory_categories(module: Any) -> None:
    try:
        parameters = module.parameters()
    except Exception:
        parameters = ()
    for param in parameters:
        _mark_tensor_memory_category(param, "parameter")

    try:
        buffers = module.buffers()
    except Exception:
        buffers = ()
    for buffer in buffers:
        _mark_tensor_memory_category(buffer, "buffer")


@dataclass(frozen=True)
class PatchResult:
    backend: str
    num_devices: int
    device_name: str


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------
def _checked_ordinal(index: int) -> int:
    # A call that reaches a CUDA device initializes CUDA first
    # (torch::utils::device_lazy_init), even when the ordinal is invalid.
    if _upstream_mod is not None:
        _upstream_mod._lazy_init()
    if index < 0 or index >= _NUM_DEVICES:
        import torch

        # C10_CUDA_CHECK raises c10::AcceleratorError, a RuntimeError subclass.
        raise getattr(torch, "AcceleratorError", RuntimeError)(
            f"CUDA error: invalid device ordinal "
            f"(requested cuda:{index}, available: {_NUM_DEVICES})"
        )
    return index


def _normalize_device_index(device: Any) -> int:
    import torch

    def _get_current() -> int:
        return _upstream_mod._CURRENT_DEVICE

    if device is None:
        return _get_current()
    if isinstance(device, int):
        return device
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        return device.index if device.index is not None else _get_current()
    return _get_current()


def _cuda_device_index(device: Any, *, optional: bool = False) -> int:
    """``torch.cuda._utils._get_device_index`` for fake devices.

    Integers pass through unchanged (negative ones included), non-CUDA
    devices raise ``ValueError``, and a device without an index resolves to
    the current device only when ``optional``.
    """
    import torch

    if isinstance(device, int):
        return device
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"Expected a cuda device, but got: {device}")
        if device.index is not None:
            return int(device.index)
    if isinstance(device, _CudaDevice):
        return device.idx
    if optional:
        return int(_upstream_mod._CURRENT_DEVICE)
    raise ValueError(
        "Expected a torch.device with a specified index or an integer, "
        f"but got:{device}"
    )


def _exchange_device(device: int) -> int:
    """``torch.cuda._exchange_device``: select ``device``, return the previous one."""
    if device < 0:
        return -1
    previous = int(_upstream_mod._CURRENT_DEVICE)
    _upstream_mod._CURRENT_DEVICE = _checked_ordinal(int(device))
    return previous


class _CudaDevice:
    """``torch.cuda.device``: a no-op for ``None`` or a negative index."""

    def __init__(self, device: Any):
        self.idx = _cuda_device_index(device, optional=True)
        self.prev_idx = -1

    def __enter__(self):
        self.prev_idx = _exchange_device(self.idx)

    def __exit__(self, type: Any, value: Any, traceback: Any):
        self.idx = _exchange_device(self.prev_idx)
        return False


class _CudaDeviceOf(_CudaDevice):
    """``torch.cuda.device_of``: a no-op for objects not on a CUDA device."""

    def __init__(self, obj: Any):
        idx = obj.get_device() if obj.is_cuda else -1
        super().__init__(idx)


def _set_device(device: Any) -> None:
    """``torch.cuda.set_device``: a no-op for a negative index."""
    index = _cuda_device_index(device)
    if index >= 0:
        _upstream_mod._CURRENT_DEVICE = _checked_ordinal(index)


# Storages that pin_memory() copied into "page-locked" memory. A view of a
# pinned tensor shares its storage and is pinned too.
_PINNED_STORAGES: "weakref.WeakSet[Any]" = weakref.WeakSet()


def _install_pinned_memory(upstream: Any, torch_mod: Any) -> None:
    """``Tensor.pin_memory`` and ``Tensor.is_pinned`` of a CUDA machine.

    pin_memory() copies a CPU tensor, keeping its strides, into storage that
    is_pinned() reports as pinned (aten/src/ATen/native/Memory.cpp); a
    pinned tensor is returned as is, and a CUDA tensor cannot be pinned.
    The copy stays in ordinary host memory and does not initialize CUDA.
    """
    native_is_pinned = torch_mod.Tensor.is_pinned
    fake_cls = upstream.FakeCudaTensor

    def warn_device_argument(method: str, device: Any) -> None:
        if device is not None:
            warnings.warn(
                f"The argument 'device' of Tensor.{method}() is deprecated. "
                "Please do not pass this argument.",
                DeprecationWarning,
                stacklevel=3,
            )

    def pinned(tensor: Any) -> bool:
        if isinstance(tensor, fake_cls) or tensor.device.type != "cpu":
            return False
        try:
            if tensor.untyped_storage() in _PINNED_STORAGES:
                return True
        except (NotImplementedError, RuntimeError):  # e.g. sparse tensors
            if getattr(tensor, "_fakegpu_pinned", False):
                return True
        return bool(native_is_pinned(tensor))

    def is_pinned(self: Any, device: Any = None) -> bool:
        warn_device_argument("is_pinned", device)
        return pinned(self)

    def pin_memory(self: Any, device: Any = None) -> Any:
        warn_device_argument("pin_memory", device)
        if pinned(self):
            return self
        if isinstance(self, fake_cls) or self.device.type != "cpu":
            name = (
                self.raw_data.type().replace("torch.", "torch.cuda.", 1)
                if isinstance(self, fake_cls)
                else self.type()
            )
            raise RuntimeError(
                f"cannot pin '{name}' only dense CPU tensors can be pinned"
            )
        if self.layout != torch_mod.strided:
            copy = self.clone()
            copy._fakegpu_pinned = True
            return copy
        copy = torch_mod.empty_strided(self.size(), self.stride(), dtype=self.dtype)
        copy.copy_(self)
        _PINNED_STORAGES.add(copy.untyped_storage())
        return copy

    torch_mod.Tensor.is_pinned = is_pinned
    torch_mod.Tensor.pin_memory = pin_memory


def _torch_minor_version(torch_mod: Any) -> tuple[int, int]:
    version = str(getattr(torch_mod, "__version__", "0.0")).split("+", 1)[0]
    parts = version.split(".")
    if len(parts) < 2:
        return (0, 0)
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return (0, 0)


def _install_compile_compat_shim(torch_mod: Any) -> None:
    """Install a no-op torch.compile compatibility shim on crash-prone minors."""
    if _torch_minor_version(torch_mod) < (2, 8):
        return

    def _fakegpu_compile(model: Any = None, *args: Any, **kwargs: Any) -> Any:
        if model is None:

            def _decorator(fn: Any) -> Any:
                return fn

            return _decorator
        return model

    torch_mod.compile = _fakegpu_compile
    torch_mod.compiler.compile = _fakegpu_compile


def _install_torch_accelerator_compat(torch_mod: Any) -> None:
    """Route the generic accelerator API through FakeGPU's CUDA surface.

    PyTorch 2.13 optimizers query ``torch.accelerator.current_stream()``
    before every step. On a CPU runner compiled with CUDA support, the
    unpatched implementation enters the real driver even though
    ``torch.cuda`` has already been redirected by FakeGPU.
    """

    accelerator = torch_mod.accelerator

    def _current_accelerator(check_available: bool = False):
        if check_available and not torch_mod.cuda.is_available():
            return None
        return torch_mod.device("cuda")

    def _current_device_index() -> int:
        return int(torch_mod.cuda.current_device())

    def _set_device_index(device: Any) -> None:
        if isinstance(device, int) and device < 0:
            return
        torch_mod.cuda.set_device(device)

    def _current_stream(device: Any = None):
        return torch_mod.cuda.current_stream(device)

    def _set_stream(stream: Any) -> None:
        torch_mod.cuda.set_stream(stream)

    def _synchronize(device: Any = None) -> None:
        torch_mod.cuda.synchronize(device)

    accelerator.current_accelerator = _current_accelerator
    accelerator.current_device_index = _current_device_index
    accelerator.set_device_index = _set_device_index
    accelerator.current_stream = _current_stream
    accelerator.set_stream = _set_stream
    accelerator.synchronize = _synchronize
    accelerator.is_available = lambda: bool(torch_mod.cuda.is_available())
    accelerator.device_count = lambda: int(torch_mod.cuda.device_count())


def _hide_mps_backend(torch_mod: Any) -> None:
    """Report no MPS backend, as on a CUDA machine.

    Accelerate's ``PartialState.default_device`` and transformers'
    ``TrainingArguments.device`` pick MPS before CUDA when
    ``torch.backends.mps`` is available and built. On Apple Silicon a
    single-process ``Accelerator`` or ``Trainer`` would then train on MPS and
    bypass the simulated GPUs.
    """

    mps = getattr(torch_mod.backends, "mps", None)
    if mps is None:
        return

    # Cached like the original: torch._dynamo constant-folds
    # ``is_available.__wrapped__``.
    @functools.lru_cache
    def _is_available() -> bool:
        return False

    mps.is_available = _is_available
    mps.is_built = lambda: False


# ---------------------------------------------------------------------------
# Fake device properties
# ---------------------------------------------------------------------------


class _FakeCUuuid:
    """``torch._C._CUuuid``: ``bytes`` lists the 16 octets and ``str`` gives
    the 8-4-4-4-12 form without the ``GPU-`` prefix, as torch 2.9.1 prints a
    real GPU's UUID."""

    __slots__ = ("_value",)

    def __init__(self, value: str):
        import uuid as _uuid

        self._value = _uuid.UUID(value)

    @property
    def bytes(self) -> list[int]:
        return list(self._value.bytes)

    def __str__(self) -> str:
        return str(self._value)


def _device_identity(index: int, profile_id: str) -> tuple[_FakeCUuuid, int, int, int]:
    """The UUID and PCI address fakegpu-smi and NVML publish for ``cuda:index``.

    Under ``CUDA_VISIBLE_DEVICES`` the device keeps its physical index
    (FAKEGPU_PHYSICAL_INDICES), as its identity does on a real machine.
    """

    import socket

    from ._smi_state import _synthetic_pci_address, _synthetic_uuid

    physical = index
    try:
        indices = [int(item) for item in os.environ.get("FAKEGPU_PHYSICAL_INDICES", "").split(",") if item]
    except ValueError:
        indices = []
    if 0 <= index < len(indices):
        physical = indices[index]
    gpu_uuid = _synthetic_uuid(socket.gethostname(), physical, profile_id)
    domain, bus, device = _synthetic_pci_address(physical)
    return _FakeCUuuid(gpu_uuid[len("GPU-"):]), bus, device, domain


class _FakeDeviceProperties:
    """Mimics ``torch.cuda.get_device_properties()`` return value.

    Reads per-device profile data from ``_DEVICE_PROFILES``.
    """

    def __init__(self, index: int = 0):
        prof = _DEVICE_PROFILES[index]
        self.name = prof["name"]
        # torch's ``uuid`` (a ``_CUuuid``) and the PCI bus, device (slot) and
        # domain numbers of the bus id NVML and fakegpu-smi report.
        self.uuid, self.pci_bus_id, self.pci_device_id, self.pci_domain_id = _device_identity(
            index, str(prof.get("profile_id") or "")
        )
        self.major = prof["compute_major"]
        self.minor = prof["compute_minor"]
        self.total_memory = prof["total_memory"]
        # Reference profiles without a published SM count keep the A100 value.
        self.multi_processor_count = prof["sm_count"] or 108
        self.is_multi_gpu_board = False
        self.is_integrated = False
        self.max_threads_per_multi_processor = prof["max_threads_per_multiprocessor"]
        self.max_threads_per_block = 1024
        self.regs_per_block = prof["regs_per_block"]
        self.regs_per_multiprocessor = prof["regs_per_multiprocessor"]
        self.warp_size = 32
        # Fields of torch._C._CudaDeviceProperties; the clocks are in kHz.
        self.shared_memory_per_block = prof["shared_mem_per_block"]
        self.shared_memory_per_block_optin = prof["shared_mem_per_block_optin"]
        self.shared_memory_per_multiprocessor = prof["shared_mem_per_sm"]
        self.L2_cache_size = prof["l2_cache_bytes"]
        self.memory_bus_width = prof["memory_bus_width_bits"]
        self.clock_rate = prof["core_clock_mhz"] * 1000
        self.memory_clock_rate = prof["memory_clock_mhz"] * 1000
        # CUDA builds of PyTorch bind gcnArchName to the device name.
        self.gcnArchName = self.name
        # Keep only the fields the installed torch binds: PyTorch 2.9 has no
        # clock_rate or memory_bus_width, and 2.7 has no pci_bus_id.
        bound = _installed_device_property_names()
        if bound is not None:
            for field in [field for field in vars(self) if field not in bound]:
                delattr(self, field)

    def __repr__(self) -> str:
        fields = [
            f"name='{self.name}'", f"major={self.major}", f"minor={self.minor}",
            f"total_memory={self.total_memory // (1024**2)}MB",
            f"multi_processor_count={self.multi_processor_count}",
        ]
        fields += [
            f"{field}={getattr(self, field)}"
            for field in ("uuid", "pci_bus_id", "pci_device_id", "pci_domain_id")
            if hasattr(self, field)
        ]
        if hasattr(self, "L2_cache_size"):
            fields.append(f"L2_cache_size={self.L2_cache_size // (1024**2)}MB")
        return f"_FakeDeviceProperties({', '.join(fields)})"


def _installed_device_property_names() -> frozenset[str] | None:
    """The fields of the installed ``torch._C._CudaDeviceProperties``; None for CPU-only torch."""
    import torch

    bound = getattr(torch._C, "_CudaDeviceProperties", None)
    if bound is None:
        return None
    return frozenset(name for name in dir(bound) if not name.startswith("_"))


# ---------------------------------------------------------------------------
# torch.cuda module‑level stubs
# ---------------------------------------------------------------------------
def _current_compute_major() -> int:
    index = int(_upstream_mod._CURRENT_DEVICE) if _upstream_mod is not None else 0
    if 0 <= index < len(_DEVICE_PROFILES):
        return int(_DEVICE_PROFILES[index]["compute_major"])
    return int(_COMPUTE_MAJOR)


def _stub_is_bf16_supported(including_emulation: bool = True) -> bool:
    """``torch.cuda.is_bf16_supported`` for the current fake device.

    PyTorch reports native support from compute capability 8.0. Below that,
    with emulation included (the default), it returns whether a bfloat16
    tensor can be created on the device, which CUDA devices allow. Reading
    the current device initializes CUDA.
    """
    if _upstream_mod is not None:
        _upstream_mod._lazy_init()
    return _current_compute_major() >= 8 or bool(including_emulation)


# ---------------------------------------------------------------------------
# What the installed torch reports before FakeGPU patches it
# ---------------------------------------------------------------------------
@dataclass
class _NativeTorchCuda:
    """CUDA facts and functions of the installed torch, read before patching.

    A CUDA build reports its CUDA, cuDNN and NCCL versions and compiled
    architectures without a GPU; a CPU build reports none of them.
    """

    cuda_version: str | None
    cudnn_version: int | None
    nccl_version: tuple[Any, ...] | None
    arch_flags: str | None
    random_functions: dict[str, Any]


_native_torch_cuda: _NativeTorchCuda | None = None


def _capture_native_torch_cuda(torch_mod: Any) -> _NativeTorchCuda:
    def attempt(read: Any) -> Any:
        try:
            return read()
        except Exception:
            return None

    importlib.import_module("torch.cuda.nccl")  # torch.cuda.nccl.version
    import torch.cuda.random as cuda_random

    arch_flags = getattr(torch_mod._C, "_cuda_getArchFlags", None)
    random_functions = {
        name: getattr(cuda_random, name)
        for name in getattr(cuda_random, "__all__", ())
        if getattr(getattr(cuda_random, name, None), "__module__", None)
        == "torch.cuda.random"
    }
    return _NativeTorchCuda(
        cuda_version=torch_mod.version.cuda,
        cudnn_version=attempt(torch_mod.backends.cudnn.version),
        nccl_version=attempt(torch_mod.cuda.nccl.version),
        arch_flags=attempt(arch_flags) if arch_flags is not None else None,
        random_functions=random_functions,
    )


# ---------------------------------------------------------------------------
# CUDA random number generators
# ---------------------------------------------------------------------------
# CUDA's Philox generator state is a 64-bit seed and an offset that each
# random kernel advances (aten/src/ATen/cuda/CUDAGeneratorImpl.cpp); its
# state tensor is 16 bytes, [seed uint64 | offset int64], little endian.
# Fake CUDA tensors compute on the CPU, so each random operation runs the
# CPU generator seeded from (seed, offset): the numbers repeat with the
# state but differ from a GPU's.
_DEFAULT_RNG_SEED = 67280421310721  # c10 default_rng_seed_val
# Modeled: the offset advance of one small random kernel (randn(10),
# uniform_, dropout and kaiming_uniform_ each advance it by 4 on an Ampere
# GPU; larger launches advance it by multiples of 4).
_PHILOX_OFFSET_STEP = 4
_UINT64_MASK = (1 << 64) - 1
_CUDA_GENERATORS: list[Any] = []  # the default generator of each fake device
_FakeCudaGenerator: Any = None  # built by _install_cuda_generators()


def _nondeterministic_cuda_seed() -> int:
    # c10::detail::getNonDeterministicRandom(is_cuda=true) keeps 53 bits.
    return int.from_bytes(os.urandom(8), "little") & 0x1FFFFFFFFFFFFF


def _unpack_uint64(value: Any, what: str) -> int:
    """``unpack_uint64`` of torch/csrc/Generator.cpp: negatives wrap around."""
    if isinstance(value, float) or not hasattr(type(value), "__index__"):
        raise RuntimeError(f"{what} expected a long, but got {type(value).__name__}")
    number = operator.index(value)
    if number < -(1 << 63) or number > _UINT64_MASK:
        raise ValueError("Overflow when unpacking long long")
    return number & _UINT64_MASK


def _check_philox_offset(offset: int) -> None:
    if offset % 4:
        raise RuntimeError("offset must be a multiple of 4")


def _mix64(value: int) -> int:
    # splitmix64 finalizer: spreads (seed, offset) over the CPU seed space.
    value = (value + 0x9E3779B97F4A7C15) & _UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return value ^ (value >> 31)


class _PhiloxState:
    __slots__ = ("seed", "offset")

    def __init__(self, seed: int, offset: int = 0) -> None:
        self.seed = seed
        self.offset = offset


def _build_cuda_generator_class(torch_mod: Any) -> Any:
    base = torch_mod._C.Generator

    class Generator(base):
        """A CUDA ``torch.Generator`` of a fake device.

        It is a ``torch._C.Generator`` with a CPU generator underneath, so
        operators accept it, and it answers like CUDAGeneratorImpl.
        """

        def __new__(cls, index: int | None = None):
            self = base.__new__(cls)
            self._fakegpu_index = index
            self._fakegpu_state = _PhiloxState(_DEFAULT_RNG_SEED)
            return self

        @property
        def device(self) -> Any:
            # torch.Generator("cuda") keeps the index-less device.
            if self._fakegpu_index is None:
                return torch_mod.device("cuda")
            return torch_mod.device("cuda", self._fakegpu_index)

        def manual_seed(self, seed: Any) -> Any:
            self._fakegpu_state.seed = _unpack_uint64(seed, "manual_seed")
            self._fakegpu_state.offset = 0
            return self

        def seed(self) -> int:
            value = _nondeterministic_cuda_seed()
            self._fakegpu_state.seed = value
            self._fakegpu_state.offset = 0
            return value

        def initial_seed(self) -> int:
            return self._fakegpu_state.seed

        def get_offset(self) -> int:
            return self._fakegpu_state.offset

        def set_offset(self, offset: Any) -> Any:
            value = _unpack_uint64(offset, "manual_offset")
            _check_philox_offset(value)
            self._fakegpu_state.offset = value
            return self

        def get_state(self) -> Any:
            state = self._fakegpu_state
            raw = state.seed.to_bytes(8, "little") + state.offset.to_bytes(8, "little")
            return torch_mod.tensor(list(raw), dtype=torch_mod.uint8)

        def set_state(self, new_state: Any) -> Any:
            if not isinstance(new_state, torch_mod.Tensor):
                raise TypeError(
                    f"expected a torch.ByteTensor, but got {type(new_state).__name__}"
                )
            if (
                new_state.layout != torch_mod.strided
                or new_state.device.type != "cpu"
                or new_state.dtype != torch_mod.uint8
            ):
                raise TypeError("RNG state must be a torch.ByteTensor")
            # A seed without an offset (8 bytes) is accepted too.
            if new_state.numel() not in (8, 16):
                raise RuntimeError("RNG state is wrong size")
            raw = bytes(new_state.reshape(-1).tolist())
            self._fakegpu_state.seed = int.from_bytes(raw[:8], "little")
            self._fakegpu_state.offset = 0
            offset = int.from_bytes(raw[8:16], "little") if len(raw) == 16 else 0
            _check_philox_offset(offset)
            self._fakegpu_state.offset = offset
            return self

        def clone_state(self) -> Any:
            clone = type(self)(self._fakegpu_index)
            clone._fakegpu_state = _PhiloxState(
                self._fakegpu_state.seed, self._fakegpu_state.offset
            )
            return clone

        def graphsafe_get_state(self) -> Any:
            # A generator sharing this state, as CUDAGeneratorImpl returns.
            shared = type(self)(self._fakegpu_index)
            shared._fakegpu_state = self._fakegpu_state
            return shared

        def graphsafe_set_state(self, state: Any) -> Any:
            if not isinstance(state, Generator):
                raise RuntimeError("Expected a CUDA Generator")
            self._fakegpu_state = state._fakegpu_state
            return self

        def __reduce__(self) -> Any:
            return (
                torch_mod.Generator,
                (self.device,),
                (self.initial_seed(), self.get_offset(), self.get_state()),
            )

        def __setstate__(self, state: Any) -> None:
            seed, offset, rng_state = state
            self.manual_seed(seed)
            if offset is not None:
                self.set_offset(offset)
            self.set_state(rng_state)

        def _fakegpu_draw(self, call: Any, *, explicit: bool) -> Any:
            """Run one random operation from this generator's state.

            An operation given this generator reads its CPU generator; any
            other reads the process-wide CPU generator, which is restored.
            """
            state = self._fakegpu_state
            seed = _mix64(state.seed ^ _mix64(state.offset))
            state.offset = (state.offset + _PHILOX_OFFSET_STEP) & _UINT64_MASK
            if explicit:
                base.manual_seed(self, seed)
                return call()
            host = torch_mod.default_generator
            saved = host.get_state()
            host.manual_seed(seed)
            try:
                return call()
            finally:
                host.set_state(saved)

    Generator.__module__ = "torch._C"
    Generator.__qualname__ = "Generator"
    return Generator


def _build_generator_entry_point(torch_mod: Any, cuda_generator: Any) -> Any:
    """``torch.Generator`` that also builds generators of fake CUDA devices.

    Every ``torch._C.Generator`` still passes ``isinstance(x, torch.Generator)``,
    and other devices get the native class.
    """
    base = torch_mod._C.Generator

    class _GeneratorType(type(base)):
        def __instancecheck__(cls, instance: Any) -> bool:
            return isinstance(instance, base)

        def __subclasscheck__(cls, subclass: Any) -> bool:
            return issubclass(subclass, base)

    class Generator(base, metaclass=_GeneratorType):
        def __new__(cls, device: Any = None):
            target = device
            if isinstance(target, int) and not isinstance(target, bool):
                target = torch_mod.device("cuda", target)
            elif isinstance(target, str):
                target = torch_mod.device(target)
            if isinstance(target, torch_mod.device) and target.type == "cuda":
                # CUDAHooks::getNewGenerator checks no index and starts from
                # the default seed at offset 0.
                return cuda_generator(target.index)
            return base() if device is None else base(device)

    # Pickles name the class torch.Generator (THPGenerator_reduce).
    Generator.__module__ = "torch"
    Generator.__qualname__ = "Generator"
    Generator.__doc__ = base.__doc__
    return Generator


def _resize_cuda_generators(count: int) -> None:
    # Default CUDA generators start from a nondeterministic seed
    # (getDefaultCUDAGenerator seeds each one on creation).
    del _CUDA_GENERATORS[count:]
    while len(_CUDA_GENERATORS) < count:
        generator = _FakeCudaGenerator(len(_CUDA_GENERATORS))
        generator.seed()
        _CUDA_GENERATORS.append(generator)


def _publish_cuda_generators() -> None:
    import torch

    # torch._C._cuda_init() fills torch.cuda.default_generators.
    torch.cuda.default_generators = tuple(_CUDA_GENERATORS)


def _draw_on_cuda(index: int, generator: Any, call: Any) -> Any:
    if generator is None:
        return _CUDA_GENERATORS[index]._fakegpu_draw(call, explicit=False)
    if not isinstance(generator, _FakeCudaGenerator):
        raise RuntimeError(
            "Expected a 'cuda' device type for generator but found "
            f"'{generator.device.type}'"
        )
    return generator._fakegpu_draw(call, explicit=True)


def _argument(args: tuple[Any, ...], kwargs: dict[str, Any], name: str, position: int, default: Any) -> Any:
    if name in kwargs:
        return kwargs[name]
    return args[position] if len(args) > position else default


def _install_cuda_generators(upstream: Any, torch_mod: Any) -> None:
    """Give each fake device a CUDA generator separate from the CPU one.

    ``torch.Generator("cuda")`` works, ``torch.cuda.manual_seed`` leaves the
    CPU generator alone, and random operations on fake CUDA tensors draw
    from their device's generator (or the one passed to them).
    """
    global _FakeCudaGenerator
    import torch.cuda.random as cuda_random

    _FakeCudaGenerator = _build_cuda_generator_class(torch_mod)
    torch_mod.Generator = _build_generator_entry_point(torch_mod, _FakeCudaGenerator)
    _resize_cuda_generators(_NUM_DEVICES)
    # Empty until CUDA initializes, as on a GPU.
    torch_mod.cuda.default_generators = ()
    upstream._LAZY_INIT_HOOKS.append(_publish_cuda_generators)

    # torch.cuda.random's own functions, with the lazy-initialization helpers
    # they imported bound to the fake runtime.
    cuda_random._lazy_call = upstream._lazy_call
    cuda_random._lazy_init = upstream._lazy_init
    cuda_random.current_device = upstream.current_device
    cuda_random.device_count = upstream.device_count
    cuda_random.is_initialized = upstream.is_initialized
    native = _native_torch_cuda.random_functions if _native_torch_cuda else {}
    for name, function in native.items():
        setattr(torch_mod.cuda, name, function)
        setattr(cuda_random, name, function)

    _install_cuda_rng_routing(upstream, torch_mod)


def _install_cuda_rng_routing(upstream: Any, torch_mod: Any) -> None:
    """Run random operations on fake CUDA tensors from a CUDA generator."""
    import inspect

    F = torch_mod.nn.functional
    random_api = {
        torch_mod: (
            "rand", "randn", "randint", "randperm", "rand_like", "randn_like",
            "randint_like", "normal", "bernoulli", "multinomial", "poisson",
            "binomial", "dropout", "dropout_", "alpha_dropout", "alpha_dropout_",
            "feature_dropout", "feature_dropout_", "feature_alpha_dropout",
            "feature_alpha_dropout_", "native_dropout", "rrelu", "rrelu_",
            "_standard_gamma", "_sample_dirichlet",
        ),
        torch_mod.Tensor: (
            "uniform_", "normal_", "bernoulli_", "bernoulli", "random_",
            "exponential_", "geometric_", "log_normal_", "cauchy_", "multinomial",
        ),
        F: (
            "dropout", "dropout1d", "dropout2d", "dropout3d", "alpha_dropout",
            "feature_alpha_dropout", "rrelu", "rrelu_", "gumbel_softmax",
            "scaled_dot_product_attention", "multi_head_attention_forward",
            "fractional_max_pool2d", "fractional_max_pool3d",
            "fractional_max_pool2d_with_indices", "fractional_max_pool3d_with_indices",
        ),
        torch_mod.nn.init: (
            "uniform_", "normal_", "trunc_normal_", "xavier_uniform_",
            "xavier_normal_", "kaiming_uniform_", "kaiming_normal_",
            "orthogonal_", "sparse_",
        ),
    }
    random_functions: set[Any] = set()
    for owner, names in random_api.items():
        for name in names:
            function = getattr(owner, name, None)
            if function is None:
                continue
            # The torch-function protocol names the builtin a wrapper calls.
            random_functions.add(function)
            random_functions.add(inspect.unwrap(function))

    # Dropout draws only while training with p > 0, attention only with
    # dropout_p > 0 (no Philox offset advance otherwise).
    draw_conditions: dict[Any, tuple[str, int, str | None, int]] = {}
    for name in ("dropout", "dropout1d", "dropout2d", "dropout3d", "alpha_dropout", "feature_alpha_dropout"):
        if hasattr(F, name):
            draw_conditions[getattr(F, name)] = ("p", 1, "training", 2)
    for name in (
        "dropout", "dropout_", "alpha_dropout", "alpha_dropout_", "feature_dropout",
        "feature_dropout_", "feature_alpha_dropout", "feature_alpha_dropout_",
    ):
        if hasattr(torch_mod, name):
            draw_conditions[getattr(torch_mod, name)] = ("p", 1, "train", 2)
    if hasattr(F, "scaled_dot_product_attention"):
        draw_conditions[F.scaled_dot_product_attention] = ("dropout_p", 4, None, 0)

    def draws(function: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        condition = draw_conditions.get(function)
        if condition is None:
            return True
        p_name, p_position, train_name, train_position = condition
        if not _argument(args, kwargs, p_name, p_position, 0.5 if train_name else 0.0):
            return False
        return train_name is None or bool(
            _argument(args, kwargs, train_name, train_position, True)
        )

    fake_cls = upstream.FakeCudaTensor
    torch_function = fake_cls.__dict__.get("__torch_function__")
    inner = getattr(torch_function, "__func__", None)
    if inner is not None:

        def _cuda_rng_torch_function(
            cls: Any,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            call_kwargs = kwargs or {}
            try:
                routed = func in random_functions
            except TypeError:
                routed = False
            if not routed or not draws(func, args, call_kwargs):
                return inner(cls, func, types, args, kwargs)
            target = call_kwargs.get("device")
            if target is not None and upstream._normalize_cuda_device(target, allow_none=True) is None:
                return inner(cls, func, types, args, kwargs)  # result on the host
            index = upstream._infer_device_index(args, call_kwargs)
            return _draw_on_cuda(
                index,
                call_kwargs.get("generator"),
                lambda: inner(cls, func, types, args, kwargs),
            )

        fake_cls.__torch_function__ = classmethod(_cuda_rng_torch_function)

    def route_factory(factory: Any) -> Any:
        @functools.wraps(factory)
        def _cuda_rng_factory(*args: Any, **kwargs: Any) -> Any:
            generator = kwargs.get("generator")
            target = upstream._normalize_cuda_device(kwargs.get("device"), allow_none=True)
            if target is None:
                if (
                    isinstance(generator, _FakeCudaGenerator)
                    and upstream._find_device_index(args) is None
                ):
                    raise RuntimeError(
                        "Expected a 'cpu' device type for generator but found 'cuda'"
                    )
                return factory(*args, **kwargs)
            return _draw_on_cuda(
                target.index or 0, generator, lambda: factory(*args, **kwargs)
            )

        return _cuda_rng_factory

    for name in ("rand", "randn", "randint", "randperm", "rand_like", "randn_like", "randint_like", "normal"):
        factory = getattr(torch_mod, name, None)
        if factory is None:
            continue
        if not hasattr(factory, "__wrapped__"):
            # Not wrapped by the upstream factories: move its device to the host.
            factory = upstream._factory_wrapper(factory)
        setattr(torch_mod, name, route_factory(factory))


# ---------------------------------------------------------------------------
# CUDA, cuDNN and NCCL versions and architectures
# ---------------------------------------------------------------------------
# The CUDA, cuDNN and NCCL pins of torch's default Linux wheel on PyPI
# (requires_dist of the latest patch release of each minor). Used when the
# installed torch carries no pins of its own, e.g. a CPU-only wheel.
_TORCH_WHEEL_CUDA_STACK: dict[tuple[int, int], tuple[str, str, str]] = {
    (2, 1): ("12.1", "8.9.2.26", "2.18.1"),
    (2, 2): ("12.1", "8.9.2.26", "2.19.3"),
    (2, 3): ("12.1", "8.9.2.26", "2.20.5"),
    (2, 4): ("12.1", "9.1.0.70", "2.20.5"),
    (2, 5): ("12.4", "9.1.0.70", "2.21.5"),
    (2, 6): ("12.4", "9.1.0.70", "2.21.5"),
    (2, 7): ("12.6", "9.5.1.17", "2.26.2"),
    (2, 8): ("12.8", "9.10.2.21", "2.27.3"),
    (2, 9): ("12.8", "9.10.2.21", "2.27.5"),
    (2, 10): ("12.8", "9.10.2.21", "2.27.5"),
    (2, 11): ("13.0", "9.19.0.56", "2.28.9"),
    (2, 12): ("13.0", "9.20.0.48", "2.29.7"),
    (2, 13): ("13.0", "9.20.0.48", "2.29.7"),
    (2, 14): ("13.0", "9.24.0.43", "2.30.7"),
}
_REQUIREMENT_PIN = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9_.\-]+)\s*(?:\[[^\]]*\])?\s*\(?\s*==\s*(?P<version>\d+(?:\.\d+)*)"
)
_CUDA_RUNTIME_PACKAGE = re.compile(r"^(nvidia-cuda-runtime(-cu\d+)?|cuda-toolkit)$")
_CUDNN_PACKAGE = re.compile(r"^nvidia-cudnn(-cu\d+)?$")
_NCCL_PACKAGE = re.compile(r"^nvidia-nccl(-cu\d+)?$")


@dataclass(frozen=True)
class _CudaStack:
    cuda: str
    cudnn: int
    nccl: tuple[Any, ...]


def _installed_torch_pins() -> dict[str, str]:
    """CUDA, cuDNN and NCCL versions the installed torch distribution pins.

    Markers are ignored: macOS wheels carry the Linux CUDA pins too.
    """
    import importlib.metadata

    try:
        requirements = importlib.metadata.requires("torch") or []
    except importlib.metadata.PackageNotFoundError:
        return {}
    pins: dict[str, str] = {}
    for requirement in requirements:
        match = _REQUIREMENT_PIN.match(requirement)
        if match is None:
            continue
        name = match.group("name").lower().replace("_", "-")
        for key, pattern in (
            ("cuda", _CUDA_RUNTIME_PACKAGE),
            ("cudnn", _CUDNN_PACKAGE),
            ("nccl", _NCCL_PACKAGE),
        ):
            if pattern.match(name):
                pins.setdefault(key, match.group("version"))
    return pins


def _wheel_stack_for(torch_mod: Any) -> tuple[str, str, str]:
    version = _torch_minor_version(torch_mod)
    if version in _TORCH_WHEEL_CUDA_STACK:
        return _TORCH_WHEEL_CUDA_STACK[version]
    known = sorted(_TORCH_WHEEL_CUDA_STACK)
    nearest = known[0] if version < known[0] else known[-1]
    return _TORCH_WHEEL_CUDA_STACK[nearest]


def _cudnn_version_int(version: str) -> int:
    """``CUDNN_VERSION`` of cudnn_version.h: major*10000 from cuDNN 9, major*1000 before."""
    major, minor, patch = ([int(part) for part in version.split(".")] + [0, 0])[:3]
    return major * (10000 if major >= 9 else 1000) + minor * 100 + patch


def _configured_cudnn_version() -> int | None:
    value = os.environ.get("FAKEGPU_CUDNN_VERSION", "").strip()
    if not value:
        return None
    if re.fullmatch(r"\d+", value):
        return int(value)
    if re.fullmatch(r"\d+(\.\d+){1,3}", value):
        return _cudnn_version_int(value)
    raise ValueError(
        f"FAKEGPU_CUDNN_VERSION must look like 9.10.2 or 91002, got {value!r}"
    )


def _emulated_cuda_stack(torch_mod: Any) -> _CudaStack:
    """CUDA, cuDNN and NCCL versions of the installed torch's CUDA wheel.

    Precedence: ``FAKEGPU_CUDA_VERSION`` / ``FAKEGPU_CUDNN_VERSION``, the
    installed CUDA build's own values, the installed distribution's pins,
    then the default PyPI wheel of the installed torch minor.
    """
    native = _native_torch_cuda
    pins = _installed_torch_pins()
    wheel_cuda, wheel_cudnn, wheel_nccl = _wheel_stack_for(torch_mod)

    configured_cuda = os.environ.get("FAKEGPU_CUDA_VERSION", "").strip()
    pinned_cuda = ".".join(pins["cuda"].split(".")[:2]) if "cuda" in pins else None
    cuda = configured_cuda or (native and native.cuda_version) or pinned_cuda or wheel_cuda

    cudnn = _configured_cudnn_version()
    if cudnn is None:
        cudnn = (native and native.cudnn_version) or _cudnn_version_int(
            pins.get("cudnn", wheel_cudnn)
        )

    nccl = native.nccl_version if native and native.nccl_version else None
    if nccl is None:
        nccl = tuple(int(part) for part in pins.get("nccl", wheel_nccl).split(".")[:3])
    return _CudaStack(cuda=str(cuda), cudnn=int(cudnn), nccl=tuple(nccl))


def _cuda_arch_flags() -> str:
    """``torch._C._cuda_getArchFlags``: compiled architectures plus each profile's."""
    compiled = (
        (_native_torch_cuda.arch_flags if _native_torch_cuda else None) or ""
    ).split()
    sm_versions = {int(entry[3:]) for entry in compiled if re.fullmatch(r"sm_\d+", entry)}
    sm_versions.update(
        int(profile["compute_major"]) * 10 + int(profile["compute_minor"])
        for profile in _DEVICE_PROFILES
    )
    others = [entry for entry in compiled if not re.fullmatch(r"sm_\d+", entry)]
    return " ".join([f"sm_{version}" for version in sorted(sm_versions)] + others)


def _patch_cuda_version_surface(torch_mod: Any) -> None:
    """Report the versions and architectures of the installed torch's CUDA wheel."""
    importlib.import_module("torch.cuda.nccl")

    stack = _emulated_cuda_stack(torch_mod)
    torch_mod.version.cuda = stack.cuda
    torch_mod.backends.cudnn.version = lambda: stack.cudnn
    torch_mod.cuda.nccl.version = lambda: stack.nccl

    torch_mod._C._cuda_getArchFlags = _cuda_arch_flags

    # torch/cuda/__init__.py: get_arch_list and get_gencode_flags.
    def get_arch_list() -> list[str]:
        if not torch_mod.cuda.is_available():
            return []
        arch_flags = torch_mod._C._cuda_getArchFlags()
        if arch_flags is None:
            return []
        return arch_flags.split()

    def get_gencode_flags() -> str:
        arch_list = get_arch_list()
        if len(arch_list) == 0:
            return ""
        arch_list_ = [arch.split("_") for arch in arch_list]
        return " ".join(
            [
                f"-gencode compute=compute_{arch},code={kind}_{arch}"
                for (kind, arch) in arch_list_
            ]
        )

    torch_mod.cuda.get_arch_list = get_arch_list
    torch_mod.cuda.get_gencode_flags = get_gencode_flags


# ---------------------------------------------------------------------------
# Shared compatibility helpers
# ---------------------------------------------------------------------------
def _patch_hf_cuda_surface(torch_mod: Any) -> None:
    """Expose CUDA metadata expected by HuggingFace and Accelerate."""
    backends_cuda = torch_mod.backends.cuda
    backends_cuda.is_built = lambda: True

    matmul_backend = backends_cuda.matmul
    matmul_backend.allow_tf32 = False

    cudnn_backend = torch_mod.backends.cudnn
    cudnn_backend.is_available = lambda: True
    cudnn_backend.enabled = True
    cudnn_backend.benchmark = False
    cudnn_backend.deterministic = False
    cudnn_backend.allow_tf32 = False

    # Lightning Fabric calls torch._C._cuda_clearCublasWorkspaces in _clear_cuda_memory()
    if not hasattr(torch_mod._C, "_cuda_clearCublasWorkspaces"):
        torch_mod._C._cuda_clearCublasWorkspaces = lambda: None

    # Patch matmul precision getters/setters to avoid C++ per-backend state conflicts.
    # In torch 2.9+, setting allow_tf32 via backends.cuda.matmul uses the new per-backend
    # API, while torch.get_float32_matmul_precision() uses the legacy global getter.
    # Mixing these throws RuntimeError. We manage precision state in Python instead.
    _matmul_precision = {"value": "highest"}

    _precision_to_tf32 = {"highest": False, "high": True, "medium": True}
    _tf32_to_precision = {False: "highest", True: "high"}

    def _fake_set_float32_matmul_precision(precision: str) -> None:
        if precision not in ("highest", "high", "medium"):
            raise ValueError(
                f"Invalid precision {precision!r}, must be 'highest', 'high', or 'medium'"
            )
        _matmul_precision["value"] = precision
        matmul_backend.allow_tf32 = _precision_to_tf32[precision]

    # Writes to matmul.allow_tf32 cannot be intercepted, so the getter keeps
    # the stored precision only while it agrees with the backend flag.
    def _fake_get_float32_matmul_precision() -> str:
        stored = _matmul_precision["value"]
        tf32 = bool(matmul_backend.allow_tf32)
        if _precision_to_tf32[stored] == tf32:
            return stored
        return _tf32_to_precision[tf32]

    torch_mod.set_float32_matmul_precision = _fake_set_float32_matmul_precision
    torch_mod.get_float32_matmul_precision = _fake_get_float32_matmul_precision


def _patch_transformers_utils() -> None:
    """Patch transformers.utils helpers for LLaMA-Factory / LitGPT compatibility."""
    try:
        import transformers.utils.import_utils as _tu
    except ImportError:
        return

    if not getattr(_tu, "is_torch_cuda_available", lambda: False)():
        _tu.is_torch_cuda_available = lambda: True

    # Transformers caches these probes in some releases. Replacing them avoids
    # retaining a false result from imports that happened before FakeGPU
    # enabled CUDA semantics. Current releases answer bf16 with
    # torch.cuda.is_bf16_supported() and TF32 with the current device's
    # compute capability.
    _tu.is_torch_bf16_gpu_available = lambda: _stub_is_bf16_supported()
    _tu.is_torch_tf32_available = lambda: _current_compute_major() >= 8

    # Also patch the top-level re-exports if they exist
    try:
        import transformers.utils as _tu_top

        _tu_top.is_torch_cuda_available = _tu.is_torch_cuda_available
        _tu_top.is_torch_bf16_gpu_available = _tu.is_torch_bf16_gpu_available
        _tu_top.is_torch_tf32_available = _tu.is_torch_tf32_available
    except (ImportError, AttributeError):
        pass




def _install_fakegpu_autocast(torch_mod: Any) -> None:
    _strict_compat = os.environ.get("FAKEGPU_STRICT_COMPAT", "1") != "0"
    if not _strict_compat:
        return

    _OrigAutocast = torch_mod.amp.autocast

    class _PatchedAutocast(_OrigAutocast):
        """Autocast wrapper that redirects fake CUDA autocast to CPU."""

        def __init__(
            self,
            device_type: str,
            dtype: Any = None,
            enabled: bool = True,
            cache_enabled: bool | None = None,
        ):
            requested_device = device_type
            actual_device = "cpu" if device_type == "cuda" else device_type
            self._fakegpu_requested_device_type = requested_device
            self._fakegpu_actual_device_type = actual_device
            # CPU autocast defaults to bfloat16; keep the CUDA default.
            if device_type == "cuda" and dtype is None:
                dtype = torch_mod.get_autocast_dtype("cuda")
            # The check torch.amp.autocast runs for an enabled CUDA autocast.
            if (
                device_type == "cuda"
                and enabled
                and dtype == torch_mod.bfloat16
                and not torch_mod.cuda.is_bf16_supported()
            ):
                raise RuntimeError(
                    "Current CUDA Device does not support bfloat16. "
                    "Please switch dtype to float16."
                )
            super().__init__(
                actual_device,
                dtype=dtype,
                enabled=enabled,
                cache_enabled=cache_enabled,
            )

        def __enter__(self):
            if self._fakegpu_requested_device_type == "cuda":
                # Track the CUDA state as CUDA autocast does, so a nested
                # autocast("cuda") without a dtype inherits this one and
                # torch.is_autocast_enabled("cuda") answers for the block.
                # Fake CUDA tensors compute on the CPU, so the CUDA flag
                # changes no kernel.
                self._fakegpu_prev_cuda_state = (
                    torch_mod.is_autocast_enabled("cuda"),
                    torch_mod.get_autocast_dtype("cuda"),
                )
                torch_mod.set_autocast_enabled("cuda", self._enabled)
                torch_mod.set_autocast_dtype("cuda", self.fast_dtype)
            return super().__enter__()

        def __exit__(self, exc_type, exc_val, exc_tb):
            if self._fakegpu_requested_device_type == "cuda":
                enabled, dtype = self._fakegpu_prev_cuda_state
                torch_mod.set_autocast_enabled("cuda", enabled)
                torch_mod.set_autocast_dtype("cuda", dtype)
            return super().__exit__(exc_type, exc_val, exc_tb)

    class _PatchedCudaAmpAutocast(_PatchedAutocast):
        """Legacy ``torch.cuda.amp.autocast(enabled, dtype, cache_enabled)``."""

        def __init__(
            self,
            enabled: bool = True,
            dtype: Any = torch_mod.float16,
            cache_enabled: bool = True,
        ):
            super().__init__(
                "cuda", dtype=dtype, enabled=enabled, cache_enabled=cache_enabled
            )

    # ``torch.autocast`` is a separate binding of the same class; Accelerate
    # and most training code use it.
    torch_mod.autocast = _PatchedAutocast
    torch_mod.amp.autocast = _PatchedAutocast
    torch_mod.cuda.amp.autocast = _PatchedCudaAmpAutocast
    # custom_fwd/custom_bwd enter the module-level name.
    torch_mod.amp.autocast_mode.autocast = _PatchedAutocast


def _activate_upstream(num_devices: int, device_name: str) -> Any:
    """Load and enable the upstream FakeCudaTensor backend.

    Prefers an installed ``torch.fakegpu`` module (custom PyTorch build) and
    falls back to the vendored ``fakegpu._upstream`` that ships with this
    package.  Raises when neither can be activated: the vendored module is
    always present in a healthy install, so a failure means the installation
    is broken and must not be silently degraded.
    """
    global _upstream_mod

    # 1. Prefer an installed torch.fakegpu (custom PyTorch build).  Only an
    # ImportError means "not installed"; anything else is a broken build and
    # must surface instead of silently falling back to the vendored module.
    try:
        upstream = importlib.import_module("torch.fakegpu")
    except ImportError:
        from . import _upstream as upstream

    if not hasattr(upstream, "enable"):
        raise RuntimeError(
            "fakegpu.torch_patch: upstream backend has no enable() function: "
            f"{upstream!r}"
        )

    # Configure device count and name before enable()
    upstream._NUM_DEVICES = num_devices
    upstream._DEVICE_NAME = device_name

    os.environ["TORCH_FAKEGPU_DEVICE_COUNT"] = str(num_devices)
    os.environ["TORCH_FAKEGPU_DEVICE_NAME"] = device_name

    upstream.enable()
    _upstream_mod = upstream
    return upstream


def _new_link_traffic() -> Any:
    from .link_traffic import LinkTraffic
    from .platforms import topology_from_environment

    profile_ids = [str(profile.get("profile_id") or "") for profile in _DEVICE_PROFILES]
    return LinkTraffic(lambda: topology_from_environment(profile_ids, os.environ))


def _install_to_overloads(upstream: Any, torch_mod: Any) -> None:
    """Accept every ``Tensor.to`` and ``Module.to`` overload on fake devices.

    The upstream conversions only look for a target device: ``to(device,
    dtype)`` left the dtype positional after the device was moved into a
    keyword (a TypeError), ``to(other)`` dropped ``other.dtype``, and
    ``Module.to`` dropped the dtype whenever the target was CUDA.
    """

    tensor_to = upstream._tensor_to

    @functools.wraps(tensor_to)
    def _tensor_to_any_overload(self: Any, *args: Any, **kwargs: Any) -> Any:
        if args and not isinstance(args[0], torch_mod.dtype):
            first, rest = args[0], args[1:]
            if isinstance(first, torch_mod.Tensor):
                # to(other, non_blocking=False, copy=False)
                parsed = {"device": first.device, "dtype": first.dtype}
                parsed.update(zip(("non_blocking", "copy"), rest))
            else:
                # to(device=None, dtype=None, non_blocking=False, copy=False)
                parsed = {"device": first}
                parsed.update(zip(("dtype", "non_blocking", "copy"), rest))
            kwargs = {**parsed, **kwargs}
            args = ()
        return tensor_to(self, *args, **kwargs)

    upstream._tensor_to = _tensor_to_any_overload

    module_to = upstream._module_to

    @functools.wraps(module_to)
    def _module_to_any_overload(self: Any, *args: Any, **kwargs: Any) -> Any:
        target, dtype, non_blocking, memory_format = torch_mod._C._nn._parse_to(*args, **kwargs)
        other = args[0] if args else kwargs.get("tensor")
        if isinstance(other, torch_mod.Tensor):
            target = other.device
        if upstream._normalize_cuda_device(target, allow_none=True) is None:
            return module_to(self, *args, **kwargs)
        # nn.Module.to converts floating-point tensors to ``dtype`` and moves
        # them in one step; convert first so no copy in the old dtype lands
        # on the device.
        conversion = {}
        if dtype is not None:
            conversion["dtype"] = dtype
        if memory_format is not None:
            conversion["memory_format"] = memory_format
        if conversion:
            module_to(self, non_blocking=non_blocking, **conversion)
        return module_to(self, target)

    upstream._module_to = _module_to_any_overload


def _install_module_moves_in_place(upstream: Any, torch_mod: Any) -> None:
    """Keep each ``Parameter`` object when a module moves to a fake device.

    ``nn.Module._apply`` moves a parameter by assigning ``param.data``, so an
    optimizer built before ``model.cuda()`` (as Accelerate's ``prepare``
    expects) keeps updating the model, and a module already on the target
    device is left as is. The upstream conversion created new parameters.
    """
    try:
        from torch.utils import swap_tensors
    except ImportError:  # torch < 2.3: a moved module gets new Parameter objects
        swap_tensors = None

    fake_cls = upstream.FakeCudaTensor

    def _module_cuda_impl(module: Any, device: Any = None, _memo: Any = None) -> Any:
        target = upstream._normalize_module_device(device)
        index = target.index or 0
        if _memo is None:
            _memo = {"parameters": {}, "buffers": {}}

        for child in module.children():
            _module_cuda_impl(child, target, _memo)

        for name, param in list(module._parameters.items()):
            if param is None:
                continue
            moved = _memo["parameters"].get(id(param))
            if moved is None:
                if isinstance(param, fake_cls) and param.device_index == index:
                    moved = param
                else:
                    converted = param.detach().clone().requires_grad_(param.requires_grad)
                    moved = torch_mod.nn.Parameter(
                        upstream.wrap_tensor(converted, device_index=index),
                        requires_grad=param.requires_grad,
                    )
                    moved.raw_data = converted
                    moved.device_index = index
                    if param.grad is not None:
                        moved.grad = upstream.wrap_tensor(
                            param.grad.detach(), device_index=index
                        )
                    if swap_tensors is not None:
                        try:
                            # ``param`` becomes the moved parameter in place.
                            swap_tensors(param, moved)
                            moved = param
                        except RuntimeError:
                            pass  # e.g. weak references: fall back to a new object
                    upstream.register_parameter(moved)
                _memo["parameters"][id(param)] = moved
            module._parameters[name] = moved

        for name, buf in list(module._buffers.items()):
            if buf is None:
                continue
            converted = _memo["buffers"].get(id(buf))
            if converted is None:
                if isinstance(buf, fake_cls) and buf.device_index == index:
                    converted = buf
                else:
                    converted = upstream.wrap_tensor(buf.detach().clone(), device_index=index)
                    converted.device_index = index
                _memo["buffers"][id(buf)] = converted
            module._buffers[name] = converted

        return module

    upstream._module_cuda_impl = _module_cuda_impl


# torch.cuda.Stream.priority_range(): (least, greatest). torch keeps at most
# four priority pools, so it reports max(-3, the driver's greatest priority)
# (c10/cuda/CUDAStream.h). Modeled for every profile: the driver of an
# Ampere GPU reports (0, -5), which torch turns into (0, -3).
_STREAM_PRIORITY_RANGE = (0, -3)


def _install_stream_event_semantics(upstream: Any, torch_mod: Any) -> None:
    """Give fake streams and events the attributes and checks torch has.

    Timing is not modeled, so ``elapsed_time`` stays 0 ms, but it raises the
    ``ValueError`` CUDA events raise when timing is off or a side was never
    recorded (c10/cuda/CUDAEvent.h).
    """

    class _Stream(upstream._FakeStream):
        device_type = 1  # c10::DeviceType::CUDA

        def __init__(
            self,
            device: Any = None,
            priority: int = 0,
            stream_id: int | None = None,
            **kwargs: Any,
        ) -> None:
            # PyArg "i" format: an int (a float raises TypeError).
            priority = operator.index(priority)
            super().__init__(device, priority, stream_id, **kwargs)
            # getStreamFromPool clamps to the pools torch keeps, i.e. to
            # priority_range().
            least, greatest = _STREAM_PRIORITY_RANGE
            self.priority = min(max(priority, greatest), least)
            self._fakegpu_context: list[tuple[Any, int]] = []

        @staticmethod
        def priority_range() -> tuple[int, int]:
            return _STREAM_PRIORITY_RANGE

        @property
        def device(self) -> Any:
            return torch_mod.device("cuda", self.device_index)

        def synchronize(self) -> None:
            vc = _virtual_clock
            if vc is not None:
                vc.synchronize_stream(int(self.device_index), int(self.cuda_stream))
            return None

        def wait_event(self, event: Any) -> None:
            vc = _virtual_clock
            if vc is not None and event is not None:
                vc.wait_event(id(event), int(self.device_index), int(self.cuda_stream))
            return None

        def wait_stream(self, stream: Any) -> None:
            vc = _virtual_clock
            if vc is not None and stream is not None:
                vc.wait_stream(
                    int(self.device_index),
                    int(self.cuda_stream),
                    int(getattr(stream, "device_index", self.device_index)),
                    int(getattr(stream, "cuda_stream", 0)),
                )
            return None

        def record_event(self, event: Any = None) -> Any:
            if event is None:
                event = _Event()
            event.record(self)
            return event

        def __enter__(self) -> "_Stream":
            # torch.Stream.__enter__ makes the stream current on its device
            # and selects that device until __exit__.
            previous_device = int(upstream._CURRENT_DEVICE)
            previous_stream = upstream._current_stream(self.device_index)
            self._fakegpu_context.append((previous_stream, previous_device))
            _set_stream(self)
            return self

        def __exit__(self, *args: Any) -> None:
            previous_stream, previous_device = self._fakegpu_context.pop()
            _set_stream(previous_stream)
            upstream._CURRENT_DEVICE = previous_device
            return None

    def _set_stream(stream: Any) -> None:
        # torch.cuda.set_stream also selects the stream's device
        # (THCPModule_setStream_wrap); None is a no-op.
        if stream is None:
            return
        upstream._CURRENT_DEVICE = _checked_ordinal(int(stream.device_index))
        upstream._set_stream(stream)

    def _stream(stream: Any) -> Any:
        # The real StreamContext: a no-op for None, restores both devices'
        # streams on exit.
        return torch_mod.cuda.StreamContext(stream)

    class _Event(upstream._FakeEvent):
        def __init__(
            self,
            enable_timing: bool = False,
            blocking: bool = False,
            interprocess: bool = False,
            external: bool = False,
        ) -> None:
            super().__init__(enable_timing, blocking, interprocess)
            self._fakegpu_timing = bool(enable_timing)
            self._fakegpu_device: Any = None

        @property
        def device(self) -> Any:
            # None until the event is first recorded.
            return self._fakegpu_device

        def record(self, stream: Any = None) -> None:
            if stream is None:
                stream = torch_mod.cuda.current_stream()
            self._fakegpu_device = torch_mod.device("cuda", stream.device_index)
            vc = _virtual_clock
            if vc is not None:
                vc.record_event(
                    id(self),
                    int(stream.device_index),
                    int(stream.cuda_stream),
                )

        def wait(self, stream: Any = None) -> None:
            vc = _virtual_clock
            if vc is not None:
                if stream is None:
                    stream = torch_mod.cuda.current_stream()
                vc.wait_event(
                    id(self),
                    int(stream.device_index),
                    int(stream.cuda_stream),
                )
            return None

        def elapsed_time(self, end_event: Any) -> float:
            if not (self._fakegpu_timing and getattr(end_event, "_fakegpu_timing", False)):
                raise ValueError(
                    "Both events must be created with argument 'enable_timing=True'."
                )
            if self._fakegpu_device is None or end_event._fakegpu_device is None:
                raise ValueError(
                    "Both events must be recorded before calculating elapsed time."
                )
            vc = _virtual_clock
            if vc is not None:
                return vc.elapsed_ms(id(self), id(end_event))
            return 0.0

    upstream._FakeStream = _Stream
    upstream._FakeEvent = _Event
    torch_mod.cuda.Stream = _Stream
    torch_mod.cuda.Event = _Event
    torch_mod.cuda.set_stream = _set_stream
    torch_mod.cuda.stream = _stream


def _install_transfer_recording(upstream: Any, torch_mod: Any) -> None:
    """Record host-device and peer copies in ``_link_traffic``.

    Covers ``Tensor.to/.cuda/.cpu``, ``Module.to/.cuda``,
    ``torch.tensor``/``torch.as_tensor``/``torch.asarray``, ``copy_``
    between devices, and ``item``/``tolist`` reads.
    """

    fake_cls = upstream.FakeCudaTensor

    def endpoint(value: Any) -> Any:
        """GPU index, ``None`` for host memory, ``False`` for anything else."""
        if isinstance(value, fake_cls):
            return int(value.device_index)
        if isinstance(value, torch_mod.Tensor) and value.device.type == "cpu":
            return None
        return False

    def tensor_bytes(tensor: Any) -> int | None:
        raw = upstream.unwrap_tensor(tensor)
        try:
            return int(raw.numel()) * int(raw.element_size())
        except Exception:
            return None

    def record_bytes(source: Any, target: Any, nbytes: int | None) -> None:
        traffic = _link_traffic
        if (
            traffic is None
            or nbytes is None
            or source is False
            or target is False
            or source == target
        ):
            return
        traffic.record(source, target, nbytes)

    def record(source: Any, target: Any, tensor: Any) -> None:
        record_bytes(source, target, tensor_bytes(tensor))

    def module_tensors(module: Any) -> list[Any]:
        seen: set[int] = set()
        found = []
        for tensor in (*module.parameters(), *module.buffers()):
            if tensor is not None and id(tensor) not in seen:
                seen.add(id(tensor))
                found.append(tensor)
        return found

    def record_module(module: Any, convert: Any) -> Any:
        # Moves keep the Parameter objects, so read the sources first.
        before = [(endpoint(t), tensor_bytes(t)) for t in module_tensors(module)]
        result = convert()
        for (source, nbytes), new in zip(before, module_tensors(module)):
            record_bytes(source, endpoint(new), nbytes)
        return result

    tensor_to = upstream._tensor_to

    @functools.wraps(tensor_to)
    def _counted_tensor_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = tensor_to(self, *args, **kwargs)
        if result is not self and isinstance(result, torch_mod.Tensor):
            record(endpoint(self), endpoint(result), self)
        return result

    upstream._tensor_to = _counted_tensor_to

    tensor_cpu = upstream._tensor_cpu

    @functools.wraps(tensor_cpu)
    def _counted_tensor_cpu(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = tensor_cpu(self, *args, **kwargs)
        if isinstance(self, fake_cls):
            record(int(self.device_index), None, self)
        return result

    upstream._tensor_cpu = _counted_tensor_cpu

    module_to = upstream._module_to
    module_cuda = upstream._module_cuda

    @functools.wraps(module_to)
    def _counted_module_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        target = kwargs.get("device", kwargs.get("tensor", args[0] if args else None))
        if isinstance(target, torch_mod.Tensor):
            target = target.device
        if upstream._normalize_cuda_device(target, allow_none=True) is None:
            # Moves to the host go through Tensor.to, which records them.
            return module_to(self, *args, **kwargs)
        return record_module(self, lambda: module_to(self, *args, **kwargs))

    @functools.wraps(module_cuda)
    def _counted_module_cuda(self: Any, device: Any = None) -> Any:
        return record_module(self, lambda: module_cuda(self, device))

    upstream._module_to = _counted_module_to
    upstream._module_cuda = _counted_module_cuda

    torch_mod.Tensor.to = upstream._tensor_to
    torch_mod.Tensor.cpu = upstream._tensor_cpu
    torch_mod.nn.Module.to = upstream._module_to
    torch_mod.nn.Module.cuda = upstream._module_cuda

    for name in ("tensor", "as_tensor", "asarray"):
        factory = getattr(torch_mod, name)

        def _counted_factory(*args: Any, _factory: Any = factory, **kwargs: Any) -> Any:
            result = _factory(*args, **kwargs)
            if isinstance(result, torch_mod.Tensor):
                data = args[0] if args else kwargs.get("data", kwargs.get("obj"))
                source = endpoint(data) if isinstance(data, torch_mod.Tensor) else None
                record(source, endpoint(result), result)
            return result

        setattr(torch_mod, name, functools.wraps(factory)(_counted_factory))

    torch_function = fake_cls.__dict__.get("__torch_function__")
    inner = getattr(torch_function, "__func__", None)
    if inner is not None:
        copy_ = torch_mod.Tensor.copy_
        reads = (torch_mod.Tensor.item, torch_mod.Tensor.tolist)

        def _counted_torch_function(
            cls: Any,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            result = inner(cls, func, types, args, kwargs)
            if func is copy_ and len(args) >= 2:
                record(endpoint(args[1]), endpoint(args[0]), args[1])
            elif args and any(func is read for read in reads):
                record(endpoint(args[0]), None, args[0])
            return result

        fake_cls.__torch_function__ = classmethod(_counted_torch_function)


def _install_device_index_validation(upstream: Any, torch_mod: Any) -> Any:
    """Raise CUDA's "invalid device ordinal" error for out-of-range devices.

    Returns the bounds-checked replacement for ``upstream._normalize_device_index``.
    """
    # The upstream uses a different error message ("Invalid fake CUDA device index N").
    # Replace _normalize_device_index entirely so that all paths (set_device,
    # torch.load, etc.) that call it produce our "invalid device ordinal" message
    # matching real CUDA behaviour and our test suite.
    _orig_normalize_cuda_device = upstream._normalize_cuda_device

    def _checked_normalize_device_index(device):
        """Full replacement for upstream._normalize_device_index."""
        normalized = _orig_normalize_cuda_device(device)
        if normalized is None:
            return upstream._CURRENT_DEVICE
        return _checked_ordinal(int(normalized.index))

    upstream._normalize_device_index = _checked_normalize_device_index

    # Device selection follows torch.cuda: set_device, device and device_of
    # ignore negative indices, and _exchange_device switches the device.
    torch_mod.cuda.set_device = _set_device
    upstream.set_device = _set_device
    torch_mod.cuda.device = _CudaDevice
    torch_mod.cuda.device_of = _CudaDeviceOf
    torch_mod.cuda._exchange_device = _exchange_device
    torch_mod.cuda._maybe_exchange_device = _exchange_device

    def _synchronize(device: Any = None) -> None:
        # torch.cuda.synchronize enters torch.cuda.device(device) first.
        with _CudaDevice(device):
            vc = _virtual_clock
            if vc is not None:
                vc.synchronize_device(int(upstream._CURRENT_DEVICE))
            return None

    torch_mod.cuda.synchronize = _synchronize

    # Override _normalize_cuda_device to validate bounds for factory functions.
    # The upstream version doesn't check _NUM_DEVICES, so torch.randn(device="cuda:99")
    # would silently create a tensor on a non-existent device.
    def _bounds_checked_normalize_cuda(device, *, allow_none=False):
        result = _orig_normalize_cuda_device(device, allow_none=allow_none)
        if result is not None:
            _checked_ordinal(result.index)
        return result

    upstream._normalize_cuda_device = _bounds_checked_normalize_cuda
    return _checked_normalize_device_index


def _install_wrap_tensor_tracking(upstream: Any) -> None:
    """Hook ``upstream.wrap_tensor`` for bounds checks and memory tracking."""
    _orig_wrap_tensor = upstream.wrap_tensor

    def _hooked_wrap_tensor(t, device_index=None):
        _checked_ordinal(
            upstream._CURRENT_DEVICE if device_index is None else int(device_index)
        )
        result = _orig_wrap_tensor(t, device_index=device_index)
        if _memory_tracker is not None:
            actual_idx = getattr(result, "device_index", 0)
            _register_tensor_for_memory_tracking(result, actual_idx)
        return result

    upstream.wrap_tensor = _hooked_wrap_tensor

    def _host_allocation_failed(planned, device_index, error):
        # A real GPU raises OutOfMemoryError when the tensor does not fit;
        # the tracker raises the same error and records the failed request.
        import torch

        tracker = _memory_tracker
        if tracker is None or not isinstance(planned, torch.Tensor):
            return
        nbytes = planned.numel() * planned.element_size()
        placeholder = -id(planned)
        if tracker.allocate(placeholder, nbytes, device_index):
            tracker.release(placeholder)
        raise RuntimeError(
            f"FakeGPU: GPU {device_index} has room for this {nbytes / 2**30:.2f} GiB tensor, "
            "but FakeCUDA keeps tensor data in host memory and the host could not allocate it."
        ) from error

    upstream._HOST_ALLOCATION_FAILED = _host_allocation_failed


def _install_dynamo_friendly_tree_map(upstream: Any, torch_mod: Any) -> None:
    def _dynamo_friendly_tree_map(fn, obj):
        # torch.Size is a tuple subclass but must be preserved as-is so that
        # FSDP (and other code) can call .numel() on tensor.size() results.
        if isinstance(obj, torch_mod.Size):
            return obj
        if isinstance(obj, tuple):
            return tuple(_dynamo_friendly_tree_map(fn, item) for item in obj)
        if isinstance(obj, list):
            return [_dynamo_friendly_tree_map(fn, item) for item in obj]
        if isinstance(obj, dict):
            items = (
                (key, _dynamo_friendly_tree_map(fn, value))
                for key, value in obj.items()
            )
            if isinstance(obj, dict) and type(obj) is dict:
                return dict(items)
            return obj.__class__(items)
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            mapped_fields = {
                field.name: _dynamo_friendly_tree_map(fn, getattr(obj, field.name))
                for field in dataclasses.fields(obj)
            }
            try:
                return type(obj)(**mapped_fields)
            except TypeError:
                new_obj = object.__new__(type(obj))
                for name, value in mapped_fields.items():
                    object.__setattr__(new_obj, name, value)
                return new_obj
        return fn(obj)

    upstream._tree_map = _dynamo_friendly_tree_map


def _install_profiled_device_queries(upstream: Any, torch_mod: Any) -> None:
    """Answer device name/capability/properties and peer access per profile."""

    # As in torch.cuda, name and capability come from the properties, and an
    # index outside the devices fails with AssertionError("Invalid device id").
    def _profiled_get_device_name(device=None):
        return _profiled_get_device_properties(device).name

    def _profiled_get_device_capability(device=None):
        properties = _profiled_get_device_properties(device)
        return properties.major, properties.minor

    def _profiled_get_device_properties(device=None):
        upstream._lazy_init()
        idx = _cuda_device_index(device, optional=True)
        if idx < 0 or idx >= _NUM_DEVICES:
            raise AssertionError("Invalid device id")
        return _FakeDeviceProperties(idx)

    torch_mod.cuda.get_device_name = _profiled_get_device_name
    torch_mod.cuda.get_device_capability = _profiled_get_device_capability
    torch_mod.cuda.get_device_properties = _profiled_get_device_properties

    # Peer access follows the modeled NVLink/PCIe topology (see
    # fakegpu.link_topology); without a platform every pair has access.
    def _topology_can_device_access_peer(device, peer_device):
        source = _cuda_device_index(device, optional=True)
        target = _cuda_device_index(peer_device)
        if source < 0 or source >= _NUM_DEVICES:
            raise AssertionError("Invalid device id")
        if target < 0 or target >= _NUM_DEVICES:
            raise AssertionError("Invalid peer device id")
        from .platforms import topology_from_environment

        topology = topology_from_environment(
            [str(profile.get("profile_id") or "") for profile in _DEVICE_PROFILES],
            os.environ,
        )
        return topology.can_access_peer(source, target)

    torch_mod.cuda.can_device_access_peer = _topology_can_device_access_peer
    upstream.can_device_access_peer = _topology_can_device_access_peer


_idle_memory_tracker: _DeviceMemoryTracker | None = None


def _memory_api_tracker() -> _DeviceMemoryTracker:
    """Return the tracker behind the ``torch.cuda`` memory API.

    With ``FAKEGPU_MEMORY_TRACKING=0`` no allocation is tracked; the API then
    reports an allocator that holds nothing on the profiled devices.
    """
    global _idle_memory_tracker
    tracker = _memory_tracker
    if tracker is not None:
        return tracker
    totals = [int(profile["total_memory"]) for profile in _DEVICE_PROFILES]
    idle = _idle_memory_tracker
    if idle is None or idle._total != totals:
        idle = _DeviceMemoryTracker(totals)
        _idle_memory_tracker = idle
    return idle


def _tensor_storage_pointer(tensor: Any) -> int | None:
    tensor = _unwrap_dtensor_local(tensor)
    try:
        return int(getattr(tensor, "raw_data", tensor).untyped_storage().data_ptr())
    except Exception:
        return None


def _install_tracked_memory_api(torch_mod: Any) -> None:
    """Serve the ``torch.cuda`` memory API from the modeled caching allocator.

    torch's own ``torch.cuda.memory`` functions run unchanged over the
    ``torch._C`` allocator bindings defined here, so ``memory_summary()``,
    the deprecation warnings of the ``*_cached`` names and device validation
    behave as in the installed torch.
    """
    from . import _allocator

    upstream = _upstream_mod
    _allocator.set_stream_resolver(
        lambda device: int(upstream._current_stream(device).cuda_stream)
    )

    def _binding_device(device, name):
        # THPUtils_checkLong() and CUDACachingAllocator::assertValidDevice().
        if not isinstance(device, int) or isinstance(device, bool):
            raise RuntimeError(f"invalid argument to {name}")
        if device < 0 or device >= _NUM_DEVICES:
            raise RuntimeError(
                f"Invalid device argument {device}: did you call init?"
            )
        return device

    C = torch_mod._C

    def _cuda_memory_stats(device):
        tracker = _memory_api_tracker()
        return tracker.memory_stats_as_nested_dict(
            _binding_device(device, "memory_allocated")
        )

    def _cuda_reset_peak_memory_stats(device):
        _memory_api_tracker().reset_peak(
            _binding_device(device, "reset_peak_memory_stats")
        )

    def _cuda_reset_accumulated_memory_stats(device):
        _memory_api_tracker().reset_accumulated(
            _binding_device(device, "reset_accumulated_memory_stats")
        )

    def _cuda_empty_cache():
        _memory_api_tracker().empty_cache()

    def _cuda_memory_snapshot(arg=None):
        return _memory_api_tracker().snapshot_dict(arg)

    def _cuda_record_memory_history(*args, **kwargs):
        _memory_api_tracker().record_memory_history(*args, **kwargs)

    def _cuda_record_memory_history_legacy(*args, **kwargs):
        _memory_api_tracker().record_memory_history_legacy(*args, **kwargs)

    def _cuda_raw_alloc(size, stream):
        tracker = _memory_api_tracker()
        size = int(size)
        if size < 0 and tracker.torch_version >= (2, 12):
            raise ValueError(
                f"Invalid memory size: {size}. caching_allocator_alloc requires "
                "a non-negative size."
            )
        return tracker.raw_alloc(
            size, int(stream), int(_upstream_mod._CURRENT_DEVICE)
        )

    def _cuda_raw_delete(pointer):
        _memory_api_tracker().raw_delete(int(pointer))

    def _set_memory_fraction(fraction, device):
        _memory_api_tracker().set_memory_fraction(float(fraction), int(device))

    def _get_memory_fraction(device):
        return _memory_api_tracker().get_memory_fraction(int(device))

    def _set_allocator_settings(env):
        _memory_api_tracker().set_allocator_settings(str(env))

    bindings = {
        "_cuda_memoryStats": _cuda_memory_stats,
        "_cuda_resetPeakMemoryStats": _cuda_reset_peak_memory_stats,
        "_cuda_resetAccumulatedMemoryStats": _cuda_reset_accumulated_memory_stats,
        "_cuda_emptyCache": _cuda_empty_cache,
        "_cuda_memorySnapshot": _cuda_memory_snapshot,
        "_cuda_record_memory_history": _cuda_record_memory_history,
        "_cuda_record_memory_history_legacy": _cuda_record_memory_history_legacy,
        "_cuda_isHistoryEnabled": lambda: _memory_api_tracker().is_history_enabled(),
        "_cuda_cudaCachingAllocator_raw_alloc": _cuda_raw_alloc,
        "_cuda_cudaCachingAllocator_raw_delete": _cuda_raw_delete,
        "_cuda_setMemoryFraction": _set_memory_fraction,
        "_cuda_getMemoryFraction": _get_memory_fraction,
        "_cuda_getAllocatorBackend": lambda: _memory_api_tracker().allocator_backend(),
        "_cuda_cudaCachingAllocator_set_allocator_settings": _set_allocator_settings,
        "_accelerator_setAllocatorSettings": _set_allocator_settings,
        "_accelerator_getAllocatorSettings": (
            lambda: _memory_api_tracker().allocator_settings()
        ),
        # FakeCUDA has no pinned host allocator; its stats stay zero.
        "_cuda_hostMemoryStats": lambda: _memory_api_tracker().host_memory_stats(),
        "_cuda_resetAccumulatedHostMemoryStats": lambda: None,
        "_cuda_resetPeakHostMemoryStats": lambda: None,
    }
    for name, function in bindings.items():
        setattr(C, name, function)

    def _mem_get_info(device=None):
        # torch.cuda.mem_get_info(): _get_device_index(device, optional=True),
        # then cudaMemGetInfo under a guard for that device.
        if device is None:
            device = torch_mod.cuda.current_device()
        index = _checked_ordinal(_cuda_device_index(device, optional=True))
        return _memory_api_tracker().mem_get_info(index)

    real_api = dict(getattr(upstream, "_REAL_CUDA_MEMORY_API", {}) or {})
    real_alloc = real_api.get("caching_allocator_alloc")

    def _caching_allocator_alloc(size, device=None, stream=None):
        # torch accepts torch.cuda.Stream or an int; FakeCUDA streams are
        # neither, so pass their id the way torch passes cuda_stream.
        if stream is None:
            index = (
                torch_mod.cuda.current_device()
                if device is None
                else _cuda_device_index(device)
            )
            stream = torch_mod.cuda.current_stream(index)
        if isinstance(stream, upstream._FakeStream):
            stream = int(stream.cuda_stream)
        return real_alloc(size, device=device, stream=stream)

    memory_api = {
        name: function
        for name, function in real_api.items()
        if name not in ("mem_get_info", "caching_allocator_alloc")
    }
    memory_api["mem_get_info"] = _mem_get_info
    if real_alloc is not None:
        memory_api["caching_allocator_alloc"] = _caching_allocator_alloc
    # Both public namespaces expose the same functions.
    for namespace in (torch_mod.cuda, torch_mod.cuda.memory):
        for name, function in memory_api.items():
            setattr(namespace, name, function)

    def _record_stream(self, stream):
        # Tensor.record_stream(): the block is not reused until work queued
        # on ``stream`` at free time has completed.
        pointer = _tensor_storage_pointer(self)
        tracker = _memory_tracker
        stream_id = getattr(stream, "cuda_stream", None)
        if pointer is None or tracker is None or stream_id is None:
            return
        tracker.record_stream(pointer, int(stream_id))

    upstream.FakeCudaTensor.record_stream = _record_stream

    # A malformed allocator config fails CUDA initialization.
    original_init = torch_mod.cuda.init

    def _init():
        _memory_api_tracker().check_initialized()
        return original_init()

    torch_mod.cuda.init = _init

    _install_fake_cuda_graphs_and_pools(torch_mod, upstream)


_GRAPH_POOL_REFS: dict[int, int] = {}
_NCCL_BUFFER_ALLOCS: dict[Any, tuple[_DeviceMemoryTracker, int]] = {}


def _install_fake_cuda_graphs_and_pools(torch_mod: Any, upstream: Any) -> None:
    """Install FakeCUDA ``MemPool``, ``use_mem_pool``, ``CUDAGraph`` and ``graph``.

    Backed by ``_DeviceMemoryTracker`` private pools so graph-captured
    allocations remain pinned until ``CUDAGraph.reset()`` (or teardown), and
    ``replay()`` re-executes recorded ops into the captured static outputs
    in-place without re-recording.
    """

    def _stream_is_capturing(stream: Any) -> bool:
        capture = _ACTIVE_GRAPH_CAPTURE.get()
        if capture is None:
            return False
        cap_stream = getattr(capture, "_capture_stream", None)
        if cap_stream is None:
            return int(getattr(stream, "device_index", -1)) == int(
                getattr(capture, "_device_index", -2)
            )
        return int(getattr(stream, "cuda_stream", -1)) == int(
            getattr(cap_stream, "cuda_stream", -2)
        ) and int(getattr(stream, "device_index", -1)) == int(
            getattr(cap_stream, "device_index", -2)
        )

    def _is_current_stream_capturing() -> bool:
        capture = _ACTIVE_GRAPH_CAPTURE.get()
        if capture is None:
            return False
        try:
            current = torch_mod.cuda.current_stream()
        except Exception:
            return True
        return _stream_is_capturing(current)

    def _normalize_pool_handle(pool: Any) -> tuple[tuple[int, int], int]:
        if hasattr(pool, "_pool_id"):
            pid = int(pool._pool_id)
            handle = getattr(pool, "id", (0, pid))
            return (int(handle[0]), int(handle[1])), pid
        if hasattr(pool, "id"):
            raw_id = pool.id
            if isinstance(raw_id, tuple) and len(raw_id) == 2:
                return (int(raw_id[0]), int(raw_id[1])), int(raw_id[1])
            return (0, int(raw_id)), int(raw_id)
        if isinstance(pool, tuple) and len(pool) == 2:
            return (int(pool[0]), int(pool[1])), int(pool[1])
        pid = int(pool)
        return (0, pid), pid

    class _FakeMemPool:
        """FakeCUDA ``torch.cuda.MemPool`` backed by ``_DeviceMemoryTracker``."""

        def __init__(
            self,
            allocator: Any = None,
            use_on_oom: bool = False,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            del args
            pin_allocations = bool(kwargs.pop("pin_allocations", False))
            tracker = _memory_api_tracker()
            self._tracker: _DeviceMemoryTracker | None = tracker
            self._pool_id: int = tracker.create_pool(
                pin_allocations=pin_allocations
            )
            self._allocator = allocator
            self._use_on_oom = bool(use_on_oom)
            self._use_count = 1
            self._released = False

        @property
        def id(self) -> tuple[int, int]:
            return (0, self._pool_id)

        @property
        def allocator(self) -> Any:
            return self._allocator

        def use_count(self) -> int:
            return int(self._use_count)

        def snapshot(self) -> Any:
            return torch_mod.cuda.memory_snapshot(self.id)

        def stats(self) -> dict[str, int]:
            if self._tracker is None:
                return {}
            return self._tracker.pool_stats(self._pool_id)

        def __del__(self) -> None:
            if self._released:
                return
            self._released = True
            tracker = self._tracker
            self._tracker = None
            if tracker is not None:
                try:
                    tracker.release_pool(self._pool_id)
                except Exception:
                    pass

    @contextmanager
    def _use_mem_pool(pool: Any, device: Any = None):
        if device is None:
            device_index = int(torch_mod.cuda.current_device())
        else:
            device_index = _checked_ordinal(
                _cuda_device_index(device, optional=True)
            )
        _, pool_id = _normalize_pool_handle(pool)
        tracker = getattr(pool, "_tracker", None) or _memory_api_tracker()
        if isinstance(pool, _FakeMemPool):
            pool._use_count += 1
        tracker.enter_pool(device_index, pool_id)
        try:
            yield
        finally:
            tracker.exit_pool(device_index, pool_id)
            if isinstance(pool, _FakeMemPool):
                pool._use_count = max(1, pool._use_count - 1)

    def _graph_pool_handle() -> tuple[int, int]:
        pool_id = _memory_api_tracker().create_pool(pin_allocations=True)
        return (0, int(pool_id))

    def _copy_replay_output(target: Any, fresh: Any) -> None:
        if isinstance(target, torch_mod.Tensor) and isinstance(
            fresh, torch_mod.Tensor
        ):
            dst = upstream.unwrap_tensor(target)
            src = upstream.unwrap_tensor(fresh)
            if dst is src:
                return
            try:
                if (
                    dst.untyped_storage().data_ptr()
                    == src.untyped_storage().data_ptr()
                    and dst.storage_offset() == src.storage_offset()
                    and dst.shape == src.shape
                    and dst.stride() == src.stride()
                ):
                    return
            except Exception:
                pass
            if dst.shape == src.shape and dst.dtype == src.dtype:
                try:
                    dst.copy_(src)
                except RuntimeError:
                    # Views with overlapping/0-stride (e.g. expand) already reflect
                    # updated base storage and cannot be copy_ targets.
                    pass
            return
        if isinstance(target, (tuple, list)) and isinstance(
            fresh, (tuple, list)
        ):
            for target_item, fresh_item in zip(target, fresh):
                _copy_replay_output(target_item, fresh_item)
            return
        if isinstance(target, dict) and isinstance(fresh, dict):
            for key in target:
                if key in fresh:
                    _copy_replay_output(target[key], fresh[key])
            return
        if (
            dataclasses.is_dataclass(target)
            and not isinstance(target, type)
            and type(target) is type(fresh)
        ):
            for field in dataclasses.fields(target):
                _copy_replay_output(
                    getattr(target, field.name), getattr(fresh, field.name)
                )

    class _FakeCUDAGraph:
        """FakeCUDA ``torch.cuda.CUDAGraph`` with pinned-pool capture and replay."""

        def __init__(self, keep_graph: bool = False) -> None:
            self._keep_graph = bool(keep_graph)
            self._pool_handle: tuple[int, int] | None = None
            self._pool_id: int | None = None
            self._tracker: _DeviceMemoryTracker | None = None
            self._device_index: int = 0
            self._capture_stream: Any = None
            self._capturing: bool = False
            self._captured: bool = False
            self._capture_token: Any = None
            self._recorded_ops: list[
                tuple[Any, tuple[Any, ...], dict[str, Any], Any, int]
            ] = []
            self._registered_generators: list[Any] = []
            self._debug_mode: bool = False

        def capture_begin(
            self,
            pool: Any = None,
            capture_error_mode: str = "global",
        ) -> None:
            del capture_error_mode
            if self._capturing:
                raise RuntimeError("CUDAGraph is already capturing.")
            if self._captured:
                self.reset()
            upstream._lazy_init()
            tracker = _memory_api_tracker()
            self._tracker = tracker
            self._capture_stream = torch_mod.cuda.current_stream()
            self._device_index = int(self._capture_stream.device_index)
            if pool is None:
                pool_id = tracker.create_pool(pin_allocations=True)
                self._pool_handle = (0, int(pool_id))
                self._pool_id = int(pool_id)
            else:
                handle, pool_id = _normalize_pool_handle(pool)
                self._pool_handle = handle
                self._pool_id = int(pool_id)
            _GRAPH_POOL_REFS[self._pool_id] = (
                _GRAPH_POOL_REFS.get(self._pool_id, 0) + 1
            )
            tracker.enter_pool(
                self._device_index, self._pool_id, pin_allocations=True
            )
            self._recorded_ops = []
            self._capturing = True
            self._capture_token = _ACTIVE_GRAPH_CAPTURE.set(self)

        def _record_op(
            self,
            func: Any,
            args: tuple[Any, ...],
            call_kwargs: dict[str, Any],
            wrapped: Any,
            device_index: int,
        ) -> None:
            self._recorded_ops.append(
                (func, args, dict(call_kwargs), wrapped, int(device_index))
            )

        def capture_end(self) -> None:
            if not self._capturing:
                raise RuntimeError("CUDAGraph is not currently capturing.")
            self._capturing = False
            self._captured = True
            if self._capture_token is not None:
                _ACTIVE_GRAPH_CAPTURE.reset(self._capture_token)
                self._capture_token = None
            if self._tracker is not None and self._pool_id is not None:
                self._tracker.exit_pool(self._device_index, self._pool_id)

        def instantiate(self) -> None:
            return None

        def replay(self) -> None:
            if self._capturing:
                raise RuntimeError("Cannot replay a CUDAGraph while capturing.")
            if not self._captured:
                raise RuntimeError("CUDAGraph has not been captured.")
            token = _REPLAYING_GRAPH.set(True)
            try:
                with torch_mod.no_grad():
                    for (
                        func,
                        args,
                        call_kwargs,
                        captured_out,
                        _dev_idx,
                    ) in self._recorded_ops:
                        cpu_args = upstream._tree_map(
                            upstream.unwrap_tensor, args
                        )
                        cpu_kwargs = upstream._tree_map(
                            upstream.unwrap_tensor, call_kwargs
                        )
                        fresh = func(*cpu_args, **cpu_kwargs)
                        _copy_replay_output(captured_out, fresh)
            finally:
                _REPLAYING_GRAPH.reset(token)

        def pool(self) -> tuple[int, int]:
            if self._pool_handle is None:
                return (0, 0)
            return self._pool_handle

        def reset(self) -> None:
            if self._capturing:
                self._capturing = False
                if self._capture_token is not None:
                    try:
                        _ACTIVE_GRAPH_CAPTURE.reset(self._capture_token)
                    except Exception:
                        pass
                    self._capture_token = None
                if self._tracker is not None and self._pool_id is not None:
                    self._tracker.exit_pool(self._device_index, self._pool_id)
            self._recorded_ops.clear()
            self._captured = False
            self._capture_stream = None
            pool_id = self._pool_id
            tracker = self._tracker
            self._pool_id = None
            self._pool_handle = None
            self._tracker = None
            if pool_id is not None:
                remaining = _GRAPH_POOL_REFS.get(pool_id, 0) - 1
                if remaining <= 0:
                    _GRAPH_POOL_REFS.pop(pool_id, None)
                    if tracker is not None:
                        tracker.release_pool(pool_id)
                else:
                    _GRAPH_POOL_REFS[pool_id] = remaining

        def enable_debug_mode(self) -> None:
            self._debug_mode = True

        def debug_dump(self, debug_path: str) -> None:
            if not debug_path:
                return
            lines = ["digraph FakeCUDAGraph {"]
            for idx, (func, _args, _kwargs, _out, _dev) in enumerate(
                self._recorded_ops
            ):
                label = getattr(func, "__name__", str(func)).replace('"', "'")
                lines.append(f'  n{idx} [label="{idx}: {label}"];')
                if idx > 0:
                    lines.append(f"  n{idx - 1} -> n{idx};")
            lines.append("}")
            with open(debug_path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")

        def register_generator_state(self, generator: Any) -> None:
            self._registered_generators.append(generator)

        def raw_cuda_graph(self) -> int:
            return id(self) if self._captured else 0

        def raw_cuda_graph_exec(self) -> int:
            return id(self) if self._captured else 0

        def __del__(self) -> None:
            try:
                self.reset()
            except Exception:
                pass

    class _FakeGraphContext:
        """FakeCUDA ``torch.cuda.graph(...)`` context manager."""

        default_capture_stream: Any = None

        def __init__(
            self,
            cuda_graph: Any,
            pool: Any = None,
            stream: Any = None,
            capture_error_mode: str = "global",
        ) -> None:
            if stream is None:
                cur_dev = int(torch_mod.cuda.current_device())
                cached = self.__class__.default_capture_stream
                if cached is None or int(cached.device_index) != cur_dev:
                    cached = torch_mod.cuda.Stream(device=cur_dev)
                    self.__class__.default_capture_stream = cached
                self.capture_stream = cached
            else:
                self.capture_stream = stream
            self.pool = () if pool is None else (pool,)
            self.stream_ctx = torch_mod.cuda.stream(self.capture_stream)
            self.cuda_graph = cuda_graph
            self.capture_error_mode = capture_error_mode

        def __enter__(self) -> None:
            torch_mod.cuda.synchronize()
            torch_mod.cuda.empty_cache()
            self.stream_ctx.__enter__()
            try:
                self.cuda_graph.capture_begin(
                    *self.pool,
                    capture_error_mode=self.capture_error_mode,
                )
            except Exception:
                self.stream_ctx.__exit__(None, None, None)
                raise

        def __exit__(self, *args: object) -> None:
            try:
                self.cuda_graph.capture_end()
            finally:
                self.stream_ctx.__exit__(*args)

    upstream._FakeStream.is_capturing = _stream_is_capturing
    torch_mod._C._cuda_isCurrentStreamCapturing = _is_current_stream_capturing

    for namespace in (torch_mod.cuda, torch_mod.cuda.memory):
        setattr(namespace, "MemPool", _FakeMemPool)
        setattr(namespace, "use_mem_pool", _use_mem_pool)

    graph_namespaces = [torch_mod.cuda]
    graphs_mod = getattr(torch_mod.cuda, "graphs", None)
    if graphs_mod is None:
        try:
            graphs_mod = importlib.import_module("torch.cuda.graphs")
        except Exception:
            graphs_mod = None
    if graphs_mod is not None:
        graph_namespaces.append(graphs_mod)
        graphs_mod._cuda_isCurrentStreamCapturing = (
            _is_current_stream_capturing
        )
        if hasattr(graphs_mod, "_graph_pool_handle"):
            graphs_mod._graph_pool_handle = _graph_pool_handle

    for namespace in graph_namespaces:
        setattr(namespace, "CUDAGraph", _FakeCUDAGraph)
        setattr(namespace, "graph", _FakeGraphContext)
        setattr(namespace, "graph_pool_handle", _graph_pool_handle)
        setattr(
            namespace,
            "is_current_stream_capturing",
            _is_current_stream_capturing,
        )


def _release_synthetic_ptrs(
    tracker: _DeviceMemoryTracker | None, ptrs: list[int]
) -> None:
    if tracker is None:
        return
    for ptr in ptrs:
        try:
            tracker.release(int(ptr))
        except Exception:
            pass


def _resolve_nccl_buffer_bytes(world_size: int) -> int:
    raw = os.environ.get("FAKEGPU_NCCL_BUFFER_BYTES", "").strip()
    if not raw:
        return 0
    if raw.lower() == "auto":
        return max(1, int(world_size)) * 4 * 1024 * 1024
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _install_distributed_memory_accounting(
    upstream: Any, torch_mod: Any
) -> None:
    """Budget synthetic CUDA memory for DDP gradient buckets and NCCL buffers."""

    fake_ddp_cls = upstream._FakeDistributedDataParallel

    def _release_ddp_buckets(ddp: Any) -> None:
        finalizer = getattr(ddp, "_fakegpu_bucket_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
            ddp._fakegpu_bucket_finalizer = None
        ptrs = getattr(ddp, "_fakegpu_bucket_ptrs", None)
        tracker = getattr(ddp, "_fakegpu_bucket_tracker", None)
        ddp._fakegpu_bucket_ptrs = []
        ddp._fakegpu_bucket_tracker = None
        if ptrs and tracker is not None:
            _release_synthetic_ptrs(tracker, list(ptrs))

    def _ddp_device_index(ddp: Any) -> int | None:
        device_ids = getattr(ddp, "device_ids", None)
        if device_ids:
            return int(device_ids[0])
        device = getattr(ddp, "device", None)
        if device is not None and getattr(device, "type", None) == "cuda":
            return int(device.index or 0)
        for param in getattr(ddp, "_trainable", ()):
            if isinstance(param, upstream.FakeCudaTensor):
                return int(param.device_index)
        return None

    def _sync_ddp_bucket_memory(ddp: Any) -> None:
        _release_ddp_buckets(ddp)
        if os.environ.get("FAKEGPU_DDP_BUCKET_ACCOUNTING", "1") == "0":
            return
        device_index = _ddp_device_index(ddp)
        if device_index is None:
            return
        trainable = getattr(ddp, "_trainable", ())
        buckets = getattr(ddp, "_buckets", ())
        if not trainable or not buckets:
            return
        tracker = _memory_api_tracker()
        ptrs: list[int] = []
        for bucket in buckets:
            bucket_bytes = 0
            for idx in bucket:
                if 0 <= idx < len(trainable):
                    param = trainable[idx]
                    bucket_bytes += int(param.numel()) * int(
                        param.element_size()
                    )
            if bucket_bytes <= 0:
                continue
            ptr = tracker.allocate_synthetic(
                bucket_bytes,
                device_index,
                category="ddp_bucket",
                source="ddp_reducer",
            )
            if ptr:
                ptrs.append(int(ptr))
        ddp._fakegpu_bucket_ptrs = ptrs
        ddp._fakegpu_bucket_tracker = tracker
        if ptrs:
            ddp._fakegpu_bucket_finalizer = weakref.finalize(
                ddp, _release_synthetic_ptrs, tracker, list(ptrs)
            )

    orig_init_buckets = fake_ddp_cls._init_buckets

    @functools.wraps(orig_init_buckets)
    def _tracked_init_buckets(
        self: Any, module: Any, options: dict[str, Any]
    ) -> None:
        orig_init_buckets(self, module, options)
        _sync_ddp_bucket_memory(self)

    orig_maybe_rebuild = fake_ddp_cls._maybe_rebuild_buckets

    @functools.wraps(orig_maybe_rebuild)
    def _tracked_maybe_rebuild_buckets(self: Any) -> None:
        will_rebuild = self._pending_order is not None and self._can_rebuild
        orig_maybe_rebuild(self)
        if will_rebuild:
            _sync_ddp_bucket_memory(self)

    fake_ddp_cls._init_buckets = _tracked_init_buckets
    fake_ddp_cls._maybe_rebuild_buckets = _tracked_maybe_rebuild_buckets

    # NCCL communicator buffer accounting on init_process_group / destroy_process_group.
    orig_init_pg = torch_mod.distributed.init_process_group
    orig_destroy_pg = torch_mod.distributed.destroy_process_group

    def _release_nccl_buffer(key: Any) -> None:
        entry = _NCCL_BUFFER_ALLOCS.pop(key, None)
        if entry is not None:
            tracker, ptr = entry
            _release_synthetic_ptrs(tracker, [ptr])

    @functools.wraps(orig_init_pg)
    def _tracked_init_process_group(*args: Any, **kwargs: Any) -> Any:
        result = orig_init_pg(*args, **kwargs)
        if upstream._backend_for(None, "cuda") == "nccl":
            world_size = upstream._dist_get_world_size()
            nbytes = _resolve_nccl_buffer_bytes(world_size)
            if nbytes > 0:
                device_id = kwargs.get("device_id")
                if device_id is None and len(args) >= 9:
                    device_id = args[8]
                device_index = (
                    _normalize_device_index(device_id)
                    if device_id is not None
                    else int(upstream._CURRENT_DEVICE)
                )
                _release_nccl_buffer("__world__")
                tracker = _memory_api_tracker()
                ptr = tracker.allocate_synthetic(
                    nbytes,
                    device_index,
                    category="nccl_buffer",
                    source="nccl_comm",
                )
                if ptr:
                    _NCCL_BUFFER_ALLOCS["__world__"] = (tracker, int(ptr))
        return result

    @functools.wraps(orig_destroy_pg)
    def _tracked_destroy_process_group(group: Any = None) -> Any:
        world = torch_mod.distributed.GroupMember.WORLD
        destroying_world = group is None or group is world
        result = orig_destroy_pg(group)
        if destroying_world:
            for key in list(_NCCL_BUFFER_ALLOCS.keys()):
                _release_nccl_buffer(key)
        else:
            _release_nccl_buffer(id(group))
        return result

    torch_mod.distributed.init_process_group = _tracked_init_process_group
    torch_mod.distributed.destroy_process_group = _tracked_destroy_process_group
    upstream._dist_init_process_group = _tracked_init_process_group
    upstream._dist_destroy_process_group = _tracked_destroy_process_group


def _install_fsdp2_storage_hooks(fake_cls: type) -> None:
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_param, _fsdp_param_group
    except ImportError:
        return

    def _track_resize(resize: Any) -> Any:
        @functools.wraps(resize)
        def _resize(tensor: Any) -> Any:
            if not isinstance(tensor, fake_cls):
                return resize(tensor)
            # Resharding empties the storage while FSDP keeps the tensor for
            # the next all-gather. Its storage finalizer will not run here.
            old_ptr = _tensor_storage_pointer(tensor)
            result = resize(tensor)
            if old_ptr:
                _evict_stale_storage_record(_memory_tracker, old_ptr)
            _register_tensor_for_memory_tracking(tensor, tensor.device_index)
            return result

        return _resize

    alloc_storage = _fsdp_param.alloc_storage
    _fsdp_param.alloc_storage = _track_resize(alloc_storage)
    # The single-rank path imports the helper directly into the group module.
    if getattr(_fsdp_param_group, "alloc_storage", None) is alloc_storage:
        _fsdp_param_group.alloc_storage = _fsdp_param.alloc_storage
    _fsdp_param.free_storage = _track_resize(_fsdp_param.free_storage)

    post_backward = _fsdp_param_group.FSDPParamGroup.post_backward

    @functools.wraps(post_backward)
    def _post_backward(group: Any, *args: Any, **kwargs: Any) -> Any:
        result = post_backward(group, *args, **kwargs)
        for param in group.fsdp_params:
            if param.offload_to_cpu:
                continue
            grad = param.sharded_param.grad
            if grad is not None:
                _ensure_tensor_tracked_and_categorized(grad, "gradient", source="fsdp2_backward")
        return result

    _fsdp_param_group.FSDPParamGroup.post_backward = _post_backward


def _install_fsdp2_dtensor_memory_tracking(
    upstream: Any, torch_mod: Any
) -> None:
    """Fix FSDP2 DTensor device reporting and sharded param/optimizer accounting."""

    fake_cls = upstream.FakeCudaTensor
    if _MEMORY_TRACKING:
        _install_fsdp2_storage_hooks(fake_cls)
    dtensor_classes: list[type] = []
    for mod_name in ("torch.distributed.tensor", "torch.distributed._tensor"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        cls = getattr(mod, "DTensor", None)
        if cls is not None and cls not in dtensor_classes:
            dtensor_classes.append(cls)

    orig_device = torch_mod.Tensor.device
    orig_is_cuda = torch_mod.Tensor.is_cuda
    orig_get_device = torch_mod.Tensor.get_device

    def _dtensor_device(self: Any) -> Any:
        device_index = _simulated_cuda_device_index(self)
        if device_index is not None:
            return torch_mod.device("cuda", int(device_index))
        return orig_device.__get__(self, type(self))

    def _dtensor_is_cuda(self: Any) -> bool:
        if _simulated_cuda_device_index(self) is not None:
            return True
        return bool(orig_is_cuda.__get__(self, type(self)))

    def _dtensor_get_device(self: Any) -> int:
        device_index = _simulated_cuda_device_index(self)
        if device_index is not None:
            return int(device_index)
        return int(orig_get_device(self))

    for dtensor_cls in dtensor_classes:
        if not getattr(dtensor_cls, "_fakegpu_device_patched", False):
            dtensor_cls.device = property(_dtensor_device)
            dtensor_cls.is_cuda = property(_dtensor_is_cuda)
            dtensor_cls.get_device = _dtensor_get_device
            dtensor_cls._fakegpu_device_patched = True

    def _mark_sharded_module(module: Any) -> None:
        if isinstance(module, (list, tuple)):
            for item in module:
                _mark_sharded_module(item)
            return
        if not isinstance(module, torch_mod.nn.Module):
            return
        for param in module.parameters():
            _ensure_tensor_tracked_and_categorized(
                param,
                "parameter",
                source="fsdp2_fully_shard",
            )
        for buf in module.buffers():
            _ensure_tensor_tracked_and_categorized(
                buf,
                "buffer",
                source="fsdp2_fully_shard",
            )

    def _wrap_fully_shard(original: Any) -> Any:
        if getattr(original, "__fakegpu_mem_patched__", False):
            return original

        @functools.wraps(original)
        def _tracked_fully_shard(module: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(module, *args, **kwargs)
            _mark_sharded_module(result if result is not None else module)
            return result

        _tracked_fully_shard.__fakegpu_mem_patched__ = True
        return _tracked_fully_shard

    for mod_name in (
        "torch.distributed.fsdp",
        "torch.distributed.fsdp._fully_shard",
        "torch.distributed.fsdp._fully_shard._fully_shard",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        fn = getattr(mod, "fully_shard", None)
        if callable(fn):
            setattr(mod, "fully_shard", _wrap_fully_shard(fn))

    # Preserve ``FakeCudaTensor.raw_data`` identity across ``set_()`` so FSDP1's
    # FlatParameter keeps a single autograd leaf / AccumulateGrad node across
    # unshard -> reshard -> pre-backward -> backward.
    def _inplace_set_(
        self: Any,
        source: Any,
        storage_offset: int = 0,
        size: Any = None,
        stride: Any = None,
    ) -> Any:
        raw_source = upstream.unwrap_tensor(source)
        raw_self = getattr(self, "raw_data", None)
        with torch_mod.no_grad():
            if size is None and stride is None and storage_offset == 0:
                torch_mod.Tensor.set_(self, raw_source)
                if raw_self is not None:
                    torch_mod.Tensor.set_(raw_self, raw_source)
            else:
                if size is None:
                    size = tuple(raw_source.shape)
                if stride is None:
                    stride = tuple(raw_source.stride())
                torch_mod.Tensor.set_(
                    self, raw_source, storage_offset, size, stride
                )
                if raw_self is not None:
                    torch_mod.Tensor.set_(
                        raw_self, raw_source, storage_offset, size, stride
                    )
        if raw_self is None:
            self.raw_data = self.as_subclass(torch_mod.Tensor)
        if isinstance(source, fake_cls):
            self.device_index = source.device_index
        return self

    fake_cls.set_ = _inplace_set_

    # FSDP1 post-backward hook fix: FakeCudaTensor.backward() runs autograd on
    # ``flat_param.raw_data``, so register the post-accumulate grad hook on
    # ``flat_param.raw_data`` and invoke FSDP1's hook so multi-rank
    # reduce-scatter runs during backward.
    try:
        import torch.distributed.fsdp._runtime_utils as _fsdp_runtime
    except ImportError:
        return
    orig_register = getattr(
        _fsdp_runtime, "_register_post_backward_hook", None
    )
    if orig_register is None:
        return

    @functools.wraps(orig_register)
    def _raw_backed_register_post_backward_hook(
        state: Any, handle: Any
    ) -> None:
        if not handle or not torch_mod.is_grad_enabled():
            return orig_register(state, handle)
        flat_param = handle.flat_param
        if (
            not isinstance(flat_param, fake_cls)
            or not flat_param.requires_grad
        ):
            return orig_register(state, handle)
        raw = getattr(flat_param, "raw_data", None)
        if raw is None or not raw.requires_grad:
            return orig_register(state, handle)
        if getattr(flat_param, "_fakegpu_post_backward_raw_id", None) == id(
            raw
        ):
            return
        prev_state = getattr(flat_param, "_post_backward_hook_state", None)
        if (
            prev_state is not None
            and len(prev_state) == 2
            and prev_state[1] is not None
        ):
            try:
                prev_state[1].remove()
            except Exception:
                pass

        def _on_raw_grad(_raw_tensor: Any) -> None:
            _fsdp_runtime._post_backward_hook(state, handle, flat_param)

        hook_handle = raw.register_post_accumulate_grad_hook(_on_raw_grad)
        flat_param._post_backward_hook_state = (None, hook_handle)
        flat_param._fakegpu_post_backward_raw_id = id(raw)

    _fsdp_runtime._register_post_backward_hook = (
        _raw_backed_register_post_backward_hook
    )


def _cpu_grad_scaler_kernels(torch_mod: Any) -> bool:
    """Whether the GradScaler kernels run on CPU tensors (torch 2.5+ do)."""
    try:
        found_inf = torch_mod.zeros(1)
        torch_mod._amp_foreach_non_finite_check_and_unscale_(
            [torch_mod.ones(1)], found_inf, torch_mod.ones(1)
        )
        torch_mod._amp_update_scale_(
            torch_mod.ones(1),
            torch_mod.zeros(1, dtype=torch_mod.int32),
            found_inf,
            2.0,
            0.5,
            2000,
        )
    except (AttributeError, NotImplementedError, RuntimeError):
        return False
    return True


def _install_fake_grad_scaler(torch_mod: Any) -> None:
    """Keep torch's GradScaler when it can run on fake CUDA tensors.

    The real class is then enabled with scale 65536.0 and its own growth and
    backoff: fake CUDA tensors hand its kernels their CPU tensors. A torch
    without CPU kernels for them gets a scaler disabled by default.
    """
    if _cpu_grad_scaler_kernels(torch_mod):
        return

    class _FakeGradScaler(torch_mod.amp.GradScaler):
        def __init__(self, *args: Any, **kwargs: Any):
            kwargs.setdefault("enabled", False)
            super().__init__(*args, **kwargs)

    torch_mod.cuda.amp.GradScaler = _FakeGradScaler  # type: ignore[attr-defined]
    torch_mod.amp.GradScaler = _FakeGradScaler  # type: ignore[attr-defined]


def _install_cross_device_checks(torch_mod: Any) -> None:
    import torch.nn.functional as F

    for op_name in (
        "matmul",
        "mm",
        "bmm",
        "cat",
        "stack",
        "where",
        "addmm",
        "addcmul",
        "addcdiv",
    ):
        setattr(
            torch_mod,
            op_name,
            _wrap_multi_tensor_op(getattr(torch_mod, op_name), torch_mod),
        )

    for op_name in (
        # losses
        "cross_entropy",
        "mse_loss",
        "nll_loss",
        "binary_cross_entropy",
        # layers
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "embedding",
        "batch_norm",
        "layer_norm",
    ):
        setattr(F, op_name, _wrap_multi_tensor_op(getattr(F, op_name), torch_mod))

    for dunder in _BINARY_DUNDER_TORCH_OPS:
        setattr(
            torch_mod.Tensor,
            dunder,
            _wrap_tensor_binary_op(
                getattr(torch_mod.Tensor, dunder), dunder, torch_mod
            ),
        )


def _apply_enhancements_over_upstream(upstream: Any, torch_mod: Any) -> None:
    """Layer FakeGPU enhancements on top of the upstream FakeCudaTensor backend.

    The upstream ``enable()`` has already patched core CUDA redirection
    (Tensor.to/cuda, Module.to/cuda, DataParallel, DDP, distributed,
    factory functions, torch.load).  This function adds:

    * Per-device GPU profile support
    * Memory tracking with OOM simulation
    * Autocast dtype validation
    * CUDA generators, pinned memory and the CUDA version surface
    * Cross-device validation
    * Terminal report on exit
    """
    global _memory_tracker, _link_traffic

    # Let analysis helpers distinguish FakeGPU's simulated availability from a
    # real CUDA runtime.  In particular, PyTorch 2.13 FakeTensor tracing may
    # initialize a physical CUDA context when is_available() reports true.
    torch_mod.cuda._fakegpu_simulated = True

    _install_device_index_validation(upstream, torch_mod)
    _install_stream_event_semantics(upstream, torch_mod)
    _install_module_moves_in_place(upstream, torch_mod)

    if _MEMORY_TRACKING:
        per_device_bytes = [p["total_memory"] for p in _DEVICE_PROFILES]
        _memory_tracker = _DeviceMemoryTracker(per_device_bytes)
        _install_autograd_saved_tensor_tracking()

    _install_wrap_tensor_tracking(upstream)
    _install_upstream_dispatch_memory_tracking(upstream)
    # Patched before transfer recording, which must wrap its torch.asarray.
    _patch_upstream_fakecuda_tensor_compat(upstream, torch_mod)
    # Copies take the modeled time of their route over the platform links
    # (fakegpu.link_traffic); recorded only, nothing waits.  Installed before
    # the category hooks so they wrap the recording Module.to/cuda.
    _link_traffic = _new_link_traffic()
    _install_to_overloads(upstream, torch_mod)
    _install_transfer_recording(upstream, torch_mod)
    _install_upstream_memory_category_hooks(upstream, torch_mod)
    _patch_upstream_all_gather_object(upstream, torch_mod)
    _install_torch_accelerator_compat(torch_mod)
    _hide_mps_backend(torch_mod)
    _install_dynamo_friendly_tree_map(upstream, torch_mod)

    fake_ddp_cls = torch_mod.nn.parallel.DistributedDataParallel
    if not hasattr(fake_ddp_cls, "_get_active_ddp_module"):
        fake_ddp_cls._get_active_ddp_module = staticmethod(lambda: None)

    _install_pinned_memory(upstream, torch_mod)
    _install_compile_compat_shim(torch_mod)

    _install_profiled_device_queries(upstream, torch_mod)

    # Compute-capability-aware bf16 check (upstream always returns True)
    torch_mod.cuda.is_bf16_supported = _stub_is_bf16_supported
    _patch_hf_cuda_surface(torch_mod)
    _patch_cuda_version_surface(torch_mod)

    # Installed without memory tracking too: torch.cuda then reports an idle
    # allocator for the profiled devices.
    _install_tracked_memory_api(torch_mod)

    _install_fakegpu_autocast(torch_mod)
    _install_fake_grad_scaler(torch_mod)

    if _CROSS_DEVICE_CHECK:
        _install_cross_device_checks(torch_mod)

    # Outermost torch-function layer: routes random operations only.
    _install_cuda_generators(upstream, torch_mod)
    _patch_fsdp_device_handling()
    _patch_fsdp_runtime_compat(upstream.FakeCudaTensor)
    _patch_fsdp_simulated_gpu(upstream, torch_mod)
    _install_distributed_memory_accounting(upstream, torch_mod)
    _install_virtual_clock_collective_hooks(upstream, torch_mod)
    _install_fsdp2_dtensor_memory_tracking(upstream, torch_mod)
    _patch_transformers_utils()
    _patch_accelerate_utils()
    _init_virtual_clock()

    atexit.register(_dump_terminal_summary)


def _install_virtual_clock_collective_hooks(upstream: Any, torch_mod: Any) -> None:
    """Wrap torch.distributed collectives to record modeled comm ops when enabled."""
    dist = getattr(torch_mod, "distributed", None)
    if dist is None:
        return
    collective_names = (
        "all_reduce",
        "all_gather",
        "all_gather_into_tensor",
        "reduce_scatter",
        "reduce_scatter_tensor",
        "all_to_all",
        "all_to_all_single",
        "broadcast",
    )
    for op_name in collective_names:
        original = getattr(dist, op_name, None)
        if original is None or getattr(original, "_fakegpu_vc_wrapped", False):
            continue

        @functools.wraps(original)
        def _wrapped_collective(
            *args: Any,
            __original: Any = original,
            __op_name: str = op_name,
            **kwargs: Any,
        ) -> Any:
            result = __original(*args, **kwargs)
            vc = _virtual_clock
            if vc is not None:
                try:
                    dev_idx = upstream._infer_device_index(args, kwargs)
                    stream_id = int(upstream._current_stream(dev_idx).cuda_stream)
                    vc.record_aten_op(
                        dev_idx,
                        stream_id,
                        __op_name,
                        args,
                        kwargs,
                        result,
                    )
                except Exception:
                    pass
            return result

        _wrapped_collective._fakegpu_vc_wrapped = True
        setattr(dist, op_name, _wrapped_collective)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def patch(
    *, num_devices: int | None = None, device_name: str | None = None
) -> PatchResult:
    """Apply monkey-patches to ``torch`` so CUDA code runs transparently on CPU.

    Safe to call multiple times. Later calls refresh device/profile state while
    reusing the installed monkey patches.

    Parameters
    ----------
    num_devices:
        Number of fake CUDA devices to expose.  Defaults to ``$FAKEGPU_DEVICE_COUNT`` or 8.
    device_name:
        Name reported by ``torch.cuda.get_device_name()``.
    Returns
    -------
    PatchResult
        Describes the activated upstream FakeCudaTensor backend.
    """

    global \
        _patched, \
        _NUM_DEVICES, \
        _DEVICE_NAME, \
        _patch_result, \
        _memory_tracker, \
        _link_traffic, \
        _native_torch_cuda

    os.environ["FAKEGPU_RUNTIME"] = "fakecuda"
    import torch
    import torch.cuda

    _refresh_runtime_profile_state(num_devices=num_devices, device_name=device_name)

    if _patched:
        _upstream_mod._NUM_DEVICES = _NUM_DEVICES
        _upstream_mod._DEVICE_NAME = _DEVICE_NAME
        if _upstream_mod._CURRENT_DEVICE >= _NUM_DEVICES:
            _upstream_mod._CURRENT_DEVICE = 0
        torch.cuda._cached_device_count = _NUM_DEVICES
        if _MEMORY_TRACKING:
            _memory_tracker = _DeviceMemoryTracker(
                [profile["total_memory"] for profile in _DEVICE_PROFILES]
            )
        _reset_dispatch_tracking_stats(
            enabled=bool(_MEMORY_TRACKING and _DISPATCH_MEMORY_TRACKING)
        )
        _link_traffic = _new_link_traffic()
        _init_virtual_clock()
        _resize_cuda_generators(_NUM_DEVICES)
        if _upstream_mod.is_initialized():
            _publish_cuda_generators()
        _refresh_smi_publisher()
        _patch_transformers_utils()
        _patch_accelerate_utils()
        _patch_result = PatchResult(
            backend=_patch_result.backend,
            num_devices=_NUM_DEVICES,
            device_name=_DEVICE_NAME,
        )
        return _patch_result

    # Read before the upstream backend replaces torch.cuda's functions.
    _native_torch_cuda = _capture_native_torch_cuda(torch)
    upstream = _activate_upstream(_NUM_DEVICES, _DEVICE_NAME)
    _apply_enhancements_over_upstream(upstream, torch)
    _patch_result = PatchResult(
        backend="upstream",
        num_devices=_NUM_DEVICES,
        device_name=_DEVICE_NAME,
    )
    # The publisher writes its first state synchronously on start().
    _refresh_smi_publisher()
    _patched = True
    warnings.warn(
        "fakegpu.torch_patch: enabled upstream FakeCudaTensor backend with "
        "FakeGPU enhancements (memory tracking, GPU profiles, cross-device "
        "validation).",
        stacklevel=2,
    )
    return _patch_result



def is_patched() -> bool:
    """Return True if the torch‑cuda patch has been applied."""
    return _patched
