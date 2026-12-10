from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


def _is_macos() -> bool:
    return sys.platform == "darwin"


_PRELOAD_LIBS_CUDA12: tuple[str, ...] = (
    ("libcublas.dylib", "libcudart.dylib", "libcuda.dylib", "libnvidia-ml.dylib", "libnccl.dylib")
    if _is_macos()
    else ("libcublas.so.12", "libcudart.so.12", "libcuda.so.1", "libnvidia-ml.so.1", "libnccl.so.2")
)
_PRELOAD_LIBS_CUDA13: tuple[str, ...] = (
    ("libcublas.dylib", "libcudart.dylib", "libcuda.dylib", "libnvidia-ml.dylib", "libnccl.dylib")
    if _is_macos()
    else ("libcublas.so.13", "libcudart.so.13", "libcuda.so.1", "libnvidia-ml.so.1", "libnccl.so.2")
)
_PRELOAD_LIBS: tuple[str, ...] = _PRELOAD_LIBS_CUDA12
_VALID_CUDA_ABIS = frozenset({"auto", "12", "13"})

_LIBRARY_PATH_VAR = "DYLD_LIBRARY_PATH" if _is_macos() else "LD_LIBRARY_PATH"
_PRELOAD_VAR = "DYLD_INSERT_LIBRARIES" if _is_macos() else "LD_PRELOAD"
# SIP purges DYLD_* variables when it launches a protected executable. Apple's
# System Integrity Protection Guide lists /System, /bin, /sbin and /usr, except
# /usr/local, as system-only locations.
_MACOS_PROTECTED_PREFIXES = ("/System/", "/bin/", "/sbin/", "/usr/")
_MACOS_UNPROTECTED_PREFIXES = ("/usr/local/",)

_state_lock = threading.Lock()
_initialized = False
_loaded_dir: Path | None = None
_handles: dict[str, ctypes.CDLL] = {}
_macos_injection_warning_emitted = False


def is_initialized() -> bool:
    return _initialized


def library_dir(*, build_dir: str | os.PathLike[str] | None = None, lib_dir: str | os.PathLike[str] | None = None) -> Path:
    """
    Resolve the directory that contains FakeGPU shared libraries.

    Resolution order:
    1) Explicit `lib_dir` / `build_dir`
    2) Environment: $FAKEGPU_LIB_DIR / $FAKEGPU_BUILD_DIR
    3) Installed package: `fakegpu/_native`
    4) Repo checkout: `./build` or `./build_asan` near CMakeLists.txt
    """

    candidates: list[Path] = []

    if lib_dir is not None:
        candidates.append(Path(lib_dir))
    if build_dir is not None:
        candidates.append(Path(build_dir))

    env_lib_dir = os.environ.get("FAKEGPU_LIB_DIR")
    if env_lib_dir:
        candidates.append(Path(env_lib_dir))
    env_build_dir = os.environ.get("FAKEGPU_BUILD_DIR")
    if env_build_dir:
        candidates.append(Path(env_build_dir))

    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "_native")

    # If running from a repo checkout, discover build dirs near the repo root.
    for parent in (pkg_dir, *pkg_dir.parents):
        if (parent / "CMakeLists.txt").is_file():
            candidates.append(parent / "build")
            candidates.append(parent / "build_asan")
            break

    ordered_unique = list(dict.fromkeys(p.resolve() for p in candidates))

    for cand in ordered_unique:
        if not _missing_libs(cand):
            return cand

    details = "\n".join(
        f"- {p} (missing: {', '.join(_missing_libs(p))})" for p in ordered_unique if p.exists()
    )
    raise FileNotFoundError(
        "FakeGPU shared libraries not found.\n"
        "Build the project first (cmake -S . -B build && cmake --build build), or set $FAKEGPU_BUILD_DIR.\n"
        + (f"Tried:\n{details}\n" if details else "")
    )


@dataclass(frozen=True)
class InitResult:
    lib_dir: Path
    handles: Mapping[str, ctypes.CDLL]


@dataclass(frozen=True)
class _FakeGpuRuntimeConfig:
    """The subset of `init()`/`env()`/`run()` keyword arguments that map to FAKEGPU_* environment variables."""

    mode: str | None = None
    oom_policy: str | None = None
    unsupported_api: str | None = None
    dist_mode: str | None = None
    cluster_config: str | os.PathLike[str] | None = None
    coordinator_addr: str | None = None
    coordinator_transport: str | None = None
    profile: str | None = None
    device_count: int | None = None
    devices: str | Sequence[str] | None = None
    platform: str | None = None
    cuda_abi: str | None = None


def init(
    *,
    build_dir: str | os.PathLike[str] | None = None,
    lib_dir: str | os.PathLike[str] | None = None,
    mode: str | None = None,
    oom_policy: str | None = None,
    unsupported_api: str | None = None,
    dist_mode: str | None = None,
    cluster_config: str | os.PathLike[str] | None = None,
    coordinator_addr: str | None = None,
    coordinator_transport: str | None = None,
    profile: str | None = None,
    device_count: int | None = None,
    devices: str | Sequence[str] | None = None,
    platform: str | None = None,
    cuda_abi: str | None = None,
    update_env: bool = True,
    force: bool = False,
) -> InitResult:
    """
    Dynamically load FakeGPU shared libraries into the current Python process.

    This must be called early (before importing frameworks like torch) to ensure FakeGPU wins library resolution.
    """

    global _initialized, _loaded_dir

    with _state_lock:
        if _initialized and not force:
            if profile is not None or device_count is not None or devices is not None or platform is not None:
                raise RuntimeError(
                    "fakegpu.init() has already run in this process; GPU preset settings must be provided before the first init()."
                )
            return InitResult(lib_dir=_loaded_dir, handles=dict(_handles))

        resolved_dir = library_dir(build_dir=build_dir, lib_dir=lib_dir)
        config = _FakeGpuRuntimeConfig(
            mode=mode,
            oom_policy=oom_policy,
            unsupported_api=unsupported_api,
            dist_mode=dist_mode,
            cluster_config=cluster_config,
            coordinator_addr=coordinator_addr,
            coordinator_transport=coordinator_transport,
            profile=profile,
            device_count=device_count,
            devices=devices,
            platform=platform,
            cuda_abi=cuda_abi,
        )
        if update_env:
            _apply_env_inplace(resolved_dir, config)
        else:
            _apply_config_env_inplace(config)

        dlopen_mode = ctypes.RTLD_GLOBAL
        if hasattr(os, "RTLD_NOW"):
            dlopen_mode |= os.RTLD_NOW

        handles: dict[str, ctypes.CDLL] = {}
        resolved_abi = resolve_cuda_abi(
            os.environ.get("FAKEGPU_CUDA_ABI"),
            lib_dir=resolved_dir,
        )
        for lib in _preload_libs_for_mode(
            os.environ.get("FAKEGPU_MODE"),
            environ=os.environ,
            cuda_abi=resolved_abi,
        ):
            path = _library_file(resolved_dir, lib)
            if not path.exists():
                raise FileNotFoundError(f"Missing required FakeGPU library: {path}")
            handles[lib] = ctypes.CDLL(str(path), mode=dlopen_mode)

        _handles.clear()
        _handles.update(handles)
        _loaded_dir = resolved_dir
        _initialized = True
        return InitResult(lib_dir=resolved_dir, handles=dict(handles))


def env(
    *,
    build_dir: str | os.PathLike[str] | None = None,
    lib_dir: str | os.PathLike[str] | None = None,
    mode: str | None = None,
    oom_policy: str | None = None,
    unsupported_api: str | None = None,
    dist_mode: str | None = None,
    cluster_config: str | os.PathLike[str] | None = None,
    coordinator_addr: str | None = None,
    coordinator_transport: str | None = None,
    profile: str | None = None,
    device_count: int | None = None,
    devices: str | Sequence[str] | None = None,
    platform: str | None = None,
    cuda_abi: str | None = None,
    base_env: Mapping[str, str] | None = None,
    executable: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """
    Build an environment dict that enables FakeGPU.

    - Linux: `LD_LIBRARY_PATH` + `LD_PRELOAD`
    - macOS: `DYLD_LIBRARY_PATH` + `DYLD_INSERT_LIBRARIES`

    Useful for subprocesses and the ``python -m fakegpu`` command.
    """

    config = _FakeGpuRuntimeConfig(
        mode=mode,
        oom_policy=oom_policy,
        unsupported_api=unsupported_api,
        dist_mode=dist_mode,
        cluster_config=cluster_config,
        coordinator_addr=coordinator_addr,
        coordinator_transport=coordinator_transport,
        profile=profile,
        device_count=device_count,
        devices=devices,
        platform=platform,
        cuda_abi=cuda_abi,
    )
    return _build_env(
        config,
        build_dir=build_dir,
        lib_dir=lib_dir,
        base_env=base_env,
        executable=executable,
    )


def _build_env(
    config: _FakeGpuRuntimeConfig,
    *,
    build_dir: str | os.PathLike[str] | None = None,
    lib_dir: str | os.PathLike[str] | None = None,
    base_env: Mapping[str, str] | None = None,
    executable: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    resolved_dir = library_dir(build_dir=build_dir, lib_dir=lib_dir)
    env_map = dict(os.environ) if base_env is None else dict(base_env)
    _apply_config_env(env_map, config)
    _apply_env(env_map, resolved_dir, executable=executable)
    return env_map


def run(
    cmd: Sequence[str],
    *,
    build_dir: str | os.PathLike[str] | None = None,
    lib_dir: str | os.PathLike[str] | None = None,
    mode: str | None = None,
    oom_policy: str | None = None,
    unsupported_api: str | None = None,
    dist_mode: str | None = None,
    cluster_config: str | os.PathLike[str] | None = None,
    coordinator_addr: str | None = None,
    coordinator_transport: str | None = None,
    profile: str | None = None,
    device_count: int | None = None,
    devices: str | Sequence[str] | None = None,
    platform: str | None = None,
    cuda_abi: str | None = None,
    check: bool = True,
    **kwargs,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with FakeGPU enabled (see `env()`)."""

    if cmd:
        _warn_if_macos_injection_may_be_blocked(cmd[0])

    config = _FakeGpuRuntimeConfig(
        mode=mode,
        oom_policy=oom_policy,
        unsupported_api=unsupported_api,
        dist_mode=dist_mode,
        cluster_config=cluster_config,
        coordinator_addr=coordinator_addr,
        coordinator_transport=coordinator_transport,
        profile=profile,
        device_count=device_count,
        devices=devices,
        platform=platform,
        cuda_abi=cuda_abi,
    )
    completed = subprocess.run(
        list(cmd),
        check=check,
        text=True,
        env=_build_env(
            config,
            build_dir=build_dir,
            lib_dir=lib_dir,
            executable=cmd[0] if cmd else None,
        ),
        **kwargs,
    )
    return completed


def _missing_libs(path: Path) -> list[str]:
    if not path.is_dir():
        return list(_PRELOAD_LIBS)
    return [lib for lib in _PRELOAD_LIBS if not _library_file(path, lib).exists()]


# Best-effort mapping from versioned soname to common unversioned filename.
_UNVERSIONED_LIB_NAMES = {
    "libcublas.so.12": "libcublas.so",
    "libcudart.so.12": "libcudart.so",
    "libcublas.so.13": "libcublas.so",
    "libcudart.so.13": "libcudart.so",
    "libcuda.so.1": "libcuda.so",
    "libnvidia-ml.so.1": "libnvidia-ml.so",
    "libnccl.so.2": "libnccl.so",
    "libcublas.dylib": "libcublas.12.dylib",
    "libcudart.dylib": "libcudart.12.dylib",
    "libcuda.dylib": "libcuda.1.dylib",
    "libnvidia-ml.dylib": "libnvidia-ml.1.dylib",
    "libnccl.dylib": "libnccl.2.dylib",
}


def detect_cuda_abi(
    executable: str | os.PathLike[str] | None = None,
) -> str:
    """Detect whether a Linux binary or Python environment links CUDA 13 or 12."""

    if _is_macos():
        return "12"
    if executable is not None:
        resolved = _resolve_executable_path(executable)
        if resolved:
            elf_abi = _detect_elf_cuda_abi(Path(resolved))
            if elf_abi is not None:
                return elf_abi
            # If launching a Python interpreter, probe its torch CUDA major version
            # from site-packages metadata without importing CUDA libraries.
            if Path(resolved).name.startswith("python"):
                py_abi = _detect_python_cuda_abi(Path(resolved))
                if py_abi is not None:
                    return py_abi
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
        if isinstance(cuda_ver, str) and cuda_ver.startswith("13."):
            return "13"
    return "12"


def _detect_elf_cuda_abi(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            head = handle.read(4)
            if head != b"\x7fELF":
                return None
    except OSError:
        return None
    readelf = shutil.which("readelf")
    if readelf:
        completed = subprocess.run(
            [readelf, "-d", str(path)],
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode == 0:
            if "libcudart.so.13" in completed.stdout or "libcublas.so.13" in completed.stdout:
                return "13"
            if "libcudart.so.12" in completed.stdout or "libcublas.so.12" in completed.stdout:
                return "12"
            return None
    try:
        blob = path.read_bytes()
    except OSError:
        return None
    if b"libcudart.so.13" in blob or b"libcublas.so.13" in blob:
        return "13"
    if b"libcudart.so.12" in blob or b"libcublas.so.12" in blob:
        return "12"
    return None


def _detect_python_cuda_abi(python_exe: Path) -> str | None:
    prefix = python_exe.parent.parent
    for pattern in (
        "lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so.13",
        "lib/python*/site-packages/nvidia/cu13/lib/libcudart.so.13",
        "lib/python*/site-packages/nvidia/cublas/lib/libcublas.so.13",
    ):
        if any(prefix.glob(pattern)):
            return "13"
    for pattern in (
        "lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12",
        "lib/python*/site-packages/nvidia/cublas/lib/libcublas.so.12",
    ):
        if any(prefix.glob(pattern)):
            return "12"
    return None


def resolve_cuda_abi(
    requested: str | None = None,
    *,
    executable: str | os.PathLike[str] | None = None,
    lib_dir: Path | None = None,
) -> str:
    """Resolve effective CUDA ABI ('12' or '13') for native preloading."""

    if _is_macos():
        return "12"
    if requested is None or not str(requested).strip():
        return "12"
    norm = str(requested).strip().lower()
    if norm not in _VALID_CUDA_ABIS:
        raise ValueError("cuda_abi must be one of: 'auto', '12', '13'")
    if norm == "auto":
        detected = detect_cuda_abi(executable)
        if detected == "13" and lib_dir is not None:
            if not (lib_dir / "libcudart.so.13").exists():
                return "12"
        return detected
    return norm


def _preload_libs_for_abi(cuda_abi: str | None) -> tuple[str, ...]:
    if not _is_macos() and cuda_abi == "13":
        return _PRELOAD_LIBS_CUDA13
    return _PRELOAD_LIBS_CUDA12


def _fallback_name(libname: str) -> str:
    return _UNVERSIONED_LIB_NAMES.get(libname, libname)


def _library_file(directory: Path, libname: str) -> Path:
    """Return the file that provides ``libname``, accepting its fallback name.

    ``library_dir()`` accepts a directory that only has the fallback names, so
    every consumer must pick the same file. The loaders never substitute one:
    ld.so skips a missing ``LD_PRELOAD`` entry and dyld terminates the process.
    """

    path = directory / libname
    if path.exists():
        return path
    fallback = directory / _fallback_name(libname)
    return fallback if fallback.exists() else path


def _preload_libs_for_mode(
    mode: str | None,
    *,
    environ: Mapping[str, str] | None = None,
    cuda_abi: str | None = None,
) -> tuple[str, ...]:
    # Mode-specific preloading:
    # - simulate: preload all FakeGPU libs (full stubs)
    # - hybrid: interpose the CUDA Driver + NVML/NCCL, while keeping the real
    #   CUDA Runtime and cuBLAS so registered kernels and Runtime API calls are
    #   executed rather than replaced by simulation stubs
    # - passthrough: do not interpose any FakeGPU library.  The mode is used as
    #   a real-GPU baseline, so even a forwarding libcuda can change the CUDA
    #   runtime/cuBLAS initialization path.
    base_libs = _preload_libs_for_abi(cuda_abi)
    mode_norm = (mode or "simulate").strip().lower()
    if mode_norm == "hybrid":
        environment = os.environ if environ is None else environ
        excluded = ("cublas", "cudart")
        if "CUDA_VISIBLE_DEVICES" in environment:
            # The mask names physical GPUs. PyTorch applies it to NVML's raw
            # inventory, so a modeled inventory would filter those IDs twice
            # (or fail UUID lookup). Keep real NVML for masked hybrid runs.
            excluded += ("nvidia-ml",)
        return tuple(lib for lib in base_libs if not any(name in lib for name in excluded))
    if mode_norm == "passthrough":
        return ()
    return base_libs


def _apply_env_inplace(resolved_dir: Path, config: _FakeGpuRuntimeConfig) -> None:
    updated = _build_env(config, lib_dir=resolved_dir, base_env=os.environ)  # type: ignore[arg-type]
    os.environ.update(updated)
    if _LIBRARY_PATH_VAR not in updated:
        os.environ.pop(_LIBRARY_PATH_VAR, None)


def _apply_config_env_inplace(config: _FakeGpuRuntimeConfig) -> None:
    updated = dict(os.environ)
    _apply_config_env(updated, config)
    os.environ.update(updated)


def _apply_config_env(env_map: dict[str, str], config: _FakeGpuRuntimeConfig) -> None:
    env_map["FAKEGPU_RUNTIME"] = "native"

    if config.mode is not None:
        env_map["FAKEGPU_MODE"] = str(config.mode)

    if config.oom_policy is not None:
        env_map["FAKEGPU_OOM_POLICY"] = str(config.oom_policy)

    if config.unsupported_api is not None:
        policy = str(config.unsupported_api).strip().lower()
        if policy not in {"allow", "warn", "error"}:
            raise ValueError(
                "unsupported_api must be one of: 'allow', 'warn', 'error'"
            )
        env_map["FAKEGPU_UNSUPPORTED_API"] = policy

    if config.dist_mode is not None:
        env_map["FAKEGPU_DIST_MODE"] = str(config.dist_mode)

    if config.cluster_config is not None:
        env_map["FAKEGPU_CLUSTER_CONFIG"] = os.fspath(config.cluster_config)

    if config.coordinator_addr is not None:
        env_map["FAKEGPU_COORDINATOR_ADDR"] = str(config.coordinator_addr)

    if config.coordinator_transport is not None:
        env_map["FAKEGPU_COORDINATOR_TRANSPORT"] = str(config.coordinator_transport)

    if config.device_count is not None:
        if int(config.device_count) <= 0:
            raise ValueError("device_count must be > 0")
        env_map["FAKEGPU_DEVICE_COUNT"] = str(int(config.device_count))

    if config.profile is not None:
        env_map["FAKEGPU_PROFILE"] = str(config.profile)

    if config.devices is not None:
        if isinstance(config.devices, str):
            spec = config.devices
        else:
            spec = ",".join(config.devices)
        env_map["FAKEGPU_PROFILES"] = spec

    if config.platform is not None or env_map.get("FAKEGPU_PLATFORM"):
        from .platforms import export_platform

        export_platform(env_map, config.platform)

    if config.cuda_abi is not None:
        abi = str(config.cuda_abi).strip().lower()
        if abi not in _VALID_CUDA_ABIS:
            raise ValueError("cuda_abi must be one of: 'auto', '12', '13'")
        env_map["FAKEGPU_CUDA_ABI"] = abi


def _apply_env(
    env_map: dict[str, str],
    resolved_dir: Path,
    *,
    executable: str | os.PathLike[str] | None = None,
) -> None:
    dir_str = str(resolved_dir)

    mode_norm = (env_map.get("FAKEGPU_MODE") or "simulate").strip().lower()

    existing_lib_path = env_map.get(_LIBRARY_PATH_VAR, "")
    existing_lib_path = _remove_path(dir_str, existing_lib_path)
    if mode_norm == "simulate":
        # In simulate mode we want FakeGPU to win any later dlopen("libcuda.so.1"/"libcublas.so"...)
        # resolution, so we intentionally put the build dir first.
        env_map[_LIBRARY_PATH_VAR] = ":".join(filter(None, (dir_str, existing_lib_path)))
    else:
        # In passthrough/hybrid we avoid shadowing real CUDA libraries (cuBLAS/cuDNN/etc).
        # LD_PRELOAD uses absolute paths, so we do not need to add FakeGPU to the library search path.
        if existing_lib_path:
            env_map[_LIBRARY_PATH_VAR] = existing_lib_path
        else:
            env_map.pop(_LIBRARY_PATH_VAR, None)

    resolved_abi = resolve_cuda_abi(
        env_map.get("FAKEGPU_CUDA_ABI"),
        executable=executable,
        lib_dir=resolved_dir,
    )
    preload_paths = [
        str(_library_file(resolved_dir, name))
        for name in _preload_libs_for_mode(
            env_map.get("FAKEGPU_MODE"),
            environ=env_map,
            cuda_abi=resolved_abi,
        )
    ]
    existing_preload = env_map.get(_PRELOAD_VAR, "")
    previous_paths = (
        existing_preload.split(":")
        if _is_macos()
        else re.split(r"[:\s]+", existing_preload)
    )
    all_fakegpu_libs = (*_PRELOAD_LIBS_CUDA12, *_PRELOAD_LIBS_CUDA13)
    fakegpu_paths = {
        str(resolved_dir / name)
        for lib in all_fakegpu_libs
        for name in (lib, _fallback_name(lib))
    }
    retained_paths = [path for path in previous_paths if path and path not in fakegpu_paths]
    env_map[_PRELOAD_VAR] = ":".join(preload_paths + retained_paths)


def _remove_path(prefix: str, existing: str) -> str:
    if not existing:
        return ""
    parts = [p for p in existing.split(":") if p and p != prefix]
    return ":".join(parts)


def _warn_if_macos_injection_may_be_blocked(executable: str | os.PathLike[str] | None) -> None:
    global _macos_injection_warning_emitted

    if _macos_injection_warning_emitted or not _is_macos() or executable is None:
        return

    resolved = _resolve_executable_path(executable)
    if not resolved:
        return

    # A script runs under its "#!" interpreter, so a script started through
    # /bin/sh or /usr/bin/env loses the DYLD_* variables before its own code runs.
    interpreter = _script_interpreter(resolved)
    if _is_macos_protected(resolved):
        detail = resolved
    elif interpreter and _is_macos_protected(interpreter):
        detail = f"{resolved} (interpreter {interpreter})"
    else:
        return
    warnings.warn(
        "FakeGPU may not inject correctly because macOS strips DYLD_* variables for protected system executables. "
        f"Resolved command: {detail}. Use a Homebrew, conda, or pyenv-managed binary instead.",
        RuntimeWarning,
        stacklevel=3,
    )
    _macos_injection_warning_emitted = True


def _is_macos_protected(path: str) -> bool:
    return path.startswith(_MACOS_PROTECTED_PREFIXES) and not path.startswith(_MACOS_UNPROTECTED_PREFIXES)


def _script_interpreter(path: str) -> str:
    """Return the resolved "#!" interpreter of a script, or "" for other files."""

    try:
        with open(path, "rb") as stream:
            first_line = stream.readline(512)
    except OSError:
        return ""
    if not first_line.startswith(b"#!"):
        return ""
    words = first_line[2:].split()
    return _resolve_executable_path(os.fsdecode(words[0])) if words else ""


def _resolve_executable_path(executable: str | os.PathLike[str]) -> str:
    candidate = os.fspath(executable)
    if not candidate:
        return ""

    if os.path.sep not in candidate:
        resolved = shutil.which(candidate)
        if resolved:
            candidate = resolved

    try:
        return str(Path(candidate).resolve())
    except OSError:
        return candidate
