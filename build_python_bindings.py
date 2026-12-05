#!/usr/bin/env python3
# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import subprocess
from pathlib import Path
import shlex
import sys

# Assume this script lives in the project root
PROJECT_ROOT = Path(__file__).resolve().parent
BUILD_ROOT = PROJECT_ROOT / "build" / "python-envs"


def run(cmd, **kwargs):
    print(">>", " ".join(shlex.quote(str(c)) for c in cmd))
    subprocess.check_call(cmd, **kwargs)


def get_conda_envs():
    """Return mapping {name: prefix} from conda."""
    try:
        out = subprocess.check_output(["conda", "env", "list", "--json"], text=True)
    except FileNotFoundError:
        raise RuntimeError("conda not found on PATH")

    data = json.loads(out)
    # data["envs"] is a list of prefixes; infer names from the last path component
    envs = {}
    for prefix in data["envs"]:
        prefix_path = Path(prefix)
        name = prefix_path.name or "base"
        envs[name] = prefix_path
    return envs


def python_for_prefix(prefix: Path) -> Path:
    for executable in ("python.exe", "bin/python", "bin/python.exe", "Scripts/python.exe"):
        candidate = prefix / executable
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"No python executable found under {prefix}")


def resolve_env_spec(specs):
    """
    specs: list of env names or absolute paths.
    Returns list of (name, prefix_path).
    """
    env_map = get_conda_envs()
    resolved = []

    if not specs:
        # No specs -> use all known envs
        for name, prefix in env_map.items():
            resolved.append((name, prefix))
        return resolved

    for s in specs:
        p = Path(s)
        if p.is_absolute() or "/" in s or "\\" in s:
            # Treat as path
            resolved.append((p.name or "env", p))
        else:
            # Treat as env name
            if s not in env_map:
                raise RuntimeError(f"Conda env '{s}' not found")
            resolved.append((s, env_map[s]))
    return resolved


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build Hotfish Python bindings for multiple conda envs."
    )
    parser.add_argument(
        "env",
        nargs="*",
        help="Conda env names or prefixes. If omitted, build for all envs.",
    )
    parser.add_argument(
        "--build-type",
        default="Release",
        help="CMAKE_BUILD_TYPE (default: Release)",
    )
    args = parser.parse_args(argv)

    envs = resolve_env_spec(args.env)

    for name, prefix in envs:
        try:
            py = python_for_prefix(prefix)
        except RuntimeError as e:
            print(f"Skipping env {name}: {e}", file=sys.stderr)
            continue

        # Optionally, you can filter by Python version here
        ver = subprocess.check_output(
            [py, "-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"],
            text=True,
        ).strip()
        print(f"\n=== Building for env '{name}' at {prefix} (Python {ver}) ===")

        build_dir = BUILD_ROOT / f"{name}"
        build_dir.mkdir(parents=True, exist_ok=True)

        # Configure
        run(
            [
                "cmake",
                "-S",
                str(PROJECT_ROOT),
                "-B",
                str(build_dir),
                f"-DHOTFISH_BUILD_PYTHON=ON",
                f"-DPython3_EXECUTABLE={py}",
                f"-DHOTFISH_BUILD_SAMPLES=OFF",
                f"-DHOTFISH_BUILD_TESTS=OFF",
                f"-DHOTFISH_BUILD_DOC=OFF",
                f"-DCMAKE_BUILD_TYPE={args.build_type}",
            ]
        )

        # Build
        run(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                args.build_type,
                "--parallel",
            ]
        )

        # Optional: install into the env (requires you to set up a CMake install step)
        # run(["cmake", "--install", str(build_dir), "--config", args.build_type])


if __name__ == "__main__":
    main()
