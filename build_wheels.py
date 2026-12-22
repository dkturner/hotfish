#!/usr/bin/env python3
# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parent
WHEELHOUSE = PROJECT_ROOT / "wheelhouse"
MANYLINUX_PLATFORM = "manylinux_2_39_x86_64"


def run(cmd, **kwargs):
    print(">>", " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
    subprocess.check_call(cmd, **kwargs)


def auditwheel_tool(tool_dir):
    auditwheel = shutil.which("auditwheel")
    if auditwheel and shutil.which("patchelf"):
        return [auditwheel], None

    run([sys.executable, "-I", "-m", "venv", tool_dir])
    tool_bin = tool_dir / "bin"
    python = tool_bin / "python"
    run(
        [python, "-I", "-m", "pip", "install", "auditwheel>=6.4,<7", "patchelf>=0.14.5"]
    )
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(tool_bin), env.get("PATH", os.defpath)))
    return [python, "-I", "-m", "auditwheel"], env


def find_wheel(directory):
    wheels = list(directory.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one wheel in {directory}, found {len(wheels)}")
    return wheels[0]


def get_conda_envs():
    out = subprocess.check_output(["conda", "env", "list", "--json"], text=True)
    data = json.loads(out)
    envs = {}
    for prefix in data["envs"]:
        p = Path(prefix)
        name = p.name or "base"
        envs[name] = p
    return envs


def python_for_prefix(prefix: Path) -> Path:
    cand = prefix / "python.exe"
    if cand.exists():
        return cand
    cand = prefix / "bin" / "python"
    if cand.exists():
        return cand
    cand = prefix / "Scripts" / "python.exe"
    if cand.exists():
        return cand
    raise RuntimeError(f"No python executable found under {prefix}")


def resolve_env_specs(specs):
    env_map = get_conda_envs()
    if not specs:
        # default: all envs known to conda
        return [(name, prefix) for name, prefix in env_map.items()]

    out = []
    for s in specs:
        p = Path(s)
        if p.is_absolute() or "/" in s or "\\" in s:
            out.append((p.name or "env", p))
        else:
            if s not in env_map:
                raise RuntimeError(f"Conda env '{s}' not found")
            out.append((s, env_map[s]))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build hotfish wheels for multiple conda environments."
    )
    parser.add_argument(
        "env",
        nargs="*",
        help="Conda env names or prefixes. If omitted, build for all envs.",
    )
    parser.add_argument(
        "--skip-repair",
        action="store_true",
        help="Save the raw wheel for local testing and skip Linux auditwheel setup and repair.",
    )
    args = parser.parse_args(argv)

    WHEELHOUSE.mkdir(parents=True, exist_ok=True)

    envs = resolve_env_specs(args.env)
    repair_linux = not args.skip_repair and sys.platform == "linux" and platform.machine() == "x86_64"

    with TemporaryDirectory(dir=WHEELHOUSE, prefix=".build-") as directory:
        staging = Path(directory)
        repair_tool = None

        for index, (name, prefix) in enumerate(envs):
            try:
                py = python_for_prefix(prefix)
            except RuntimeError as e:
                print(f"Skipping env {name}: {e}", file=sys.stderr)
                continue

            if repair_linux and repair_tool is None:
                repair_tool = auditwheel_tool(staging / "tools")

            ver = subprocess.check_output(
                [py, "-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"],
                text=True,
            ).strip()
            print(f"\n=== Building wheel for env '{name}' ({prefix}), Python {ver} ===")

            raw_dir = staging / str(index)
            run(
                [py, "-I", "-m", "pip", "wheel", "--no-deps", "--wheel-dir", raw_dir, "."],
                cwd=PROJECT_ROOT,
            )
            wheel = find_wheel(raw_dir)
            if repair_tool is not None:
                auditwheel, repair_env = repair_tool
                repaired_dir = raw_dir / "repaired"
                run(
                    [
                        *auditwheel,
                        "repair",
                        "--plat",
                        MANYLINUX_PLATFORM,
                        "--wheel-dir",
                        repaired_dir,
                        wheel,
                    ],
                    env=repair_env,
                )
                wheel = find_wheel(repaired_dir)

            destination = wheel.replace(WHEELHOUSE / wheel.name)
            print(f"Saved {destination}")

    print("\nAll done. Wheels are in:", WHEELHOUSE)


if __name__ == "__main__":
    main()
