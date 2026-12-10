from __future__ import annotations

import argparse
import os
import sys

from ._api import env as fakegpu_env
from ._api import _warn_if_macos_injection_may_be_blocked
from ._cli import BUILTIN_COMMANDS, load_builtin_handler
from .platforms import PlatformError


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    handler = load_builtin_handler(argv[0]) if argv else None
    if handler is not None:
        return handler(argv[1:])

    parser = argparse.ArgumentParser(
        prog="fakegpu",
        description="Run a command with FakeGPU libraries preloaded (LD_PRELOAD/DYLD_INSERT_LIBRARIES).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Built-in commands:\n"
            + "".join(f"  fakegpu {command}\n" for command in BUILTIN_COMMANDS)
            + "\nRun 'fakegpu <command> --help' for details."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["simulate", "passthrough", "hybrid"],
        help="FakeGPU mode. Equivalent to setting $FAKEGPU_MODE.",
    )
    parser.add_argument(
        "--oom-policy",
        choices=["clamp", "managed", "mapped_host", "spill_cpu"],
        help="Hybrid OOM policy. Equivalent to setting $FAKEGPU_OOM_POLICY.",
    )
    parser.add_argument(
        "--unsupported-api",
        choices=["allow", "warn", "error"],
        help=(
            "Behavior for recognized native APIs that FakeGPU does not execute. "
            "Equivalent to setting $FAKEGPU_UNSUPPORTED_API."
        ),
    )
    parser.add_argument(
        "--dist-mode",
        choices=["disabled", "simulate", "proxy", "passthrough"],
        help="Distributed communication mode. Equivalent to setting $FAKEGPU_DIST_MODE.",
    )
    parser.add_argument(
        "--cluster-config",
        help="Path to a cluster topology config. Equivalent to setting $FAKEGPU_CLUSTER_CONFIG.",
    )
    parser.add_argument(
        "--coordinator-addr",
        help="Coordinator endpoint, e.g. 127.0.0.1:29591. Equivalent to setting $FAKEGPU_COORDINATOR_ADDR.",
    )
    parser.add_argument(
        "--coordinator-transport",
        choices=["tcp", "unix"],
        help="Coordinator transport. Equivalent to setting $FAKEGPU_COORDINATOR_TRANSPORT.",
    )
    parser.add_argument(
        "--build-dir",
        help="Path to a FakeGPU CMake build directory containing the shared libraries (default: $FAKEGPU_BUILD_DIR or ./build).",
    )
    parser.add_argument(
        "--lib-dir",
        help="Path to a directory containing FakeGPU shared libraries (takes precedence over --build-dir).",
    )
    parser.add_argument(
        "--profile",
        help="GPU preset ID for all devices (e.g. a100, h100). Equivalent to setting $FAKEGPU_PROFILE.",
    )
    parser.add_argument(
        "--device-count",
        type=int,
        help="Number of fake devices to expose (default: 8). Equivalent to setting $FAKEGPU_DEVICE_COUNT.",
    )
    parser.add_argument(
        "--devices",
        help="Device preset spec, e.g. 'a100:4,h100:4' or 't4,l40s'. Equivalent to setting $FAKEGPU_PROFILES.",
    )
    parser.add_argument(
        "--platform",
        help=(
            "Host platform whose slots, PCIe links and NVLinks the devices get: auto or an ID from "
            "'fakegpu platform list'. Equivalent to setting $FAKEGPU_PLATFORM."
        ),
    )
    parser.add_argument(
        "--cuda-abi",
        choices=["auto", "12", "13"],
        help=(
            "CUDA runtime/cuBLAS ABI soname set to preload on Linux (12, 13, or auto). "
            "Equivalent to setting $FAKEGPU_CUDA_ABI."
        ),
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to run")

    ns = parser.parse_args(argv)

    cmd = list(ns.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("missing command to run")

    _warn_if_macos_injection_may_be_blocked(cmd[0])

    try:
        child_env = fakegpu_env(
            build_dir=ns.build_dir,
            lib_dir=ns.lib_dir,
            mode=ns.mode,
            oom_policy=ns.oom_policy,
            unsupported_api=ns.unsupported_api,
            dist_mode=ns.dist_mode,
            cluster_config=ns.cluster_config,
            coordinator_addr=ns.coordinator_addr,
            coordinator_transport=ns.coordinator_transport,
            profile=ns.profile,
            device_count=ns.device_count,
            devices=ns.devices,
            platform=ns.platform,
            cuda_abi=ns.cuda_abi,
            executable=cmd[0],
        )
    except PlatformError as exc:
        parser.error(str(exc))
    try:
        os.execvpe(cmd[0], cmd, child_env)
    except OSError as exc:
        # Match env(1): 127 when the command is not found, 126 when it is
        # found but cannot be invoked.
        print(f"fakegpu: {cmd[0]}: {exc.strerror or exc}", file=sys.stderr)
        return 127 if isinstance(exc, (FileNotFoundError, NotADirectoryError)) else 126
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
