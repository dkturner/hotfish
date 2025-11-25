#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
from pathlib import Path
import shlex
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
WHEELHOUSE = PROJECT_ROOT / "wheelhouse"


def run(cmd, **kwargs):
    print(">>", " ".join(shlex.quote(str(c)) for c in cmd))
    subprocess.check_call(cmd, **kwargs)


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
    args = parser.parse_args(argv)

    WHEELHOUSE.mkdir(parents=True, exist_ok=True)

    envs = resolve_env_specs(args.env)

    for name, prefix in envs:
        try:
            py = python_for_prefix(prefix)
        except RuntimeError as e:
            print(f"Skipping env {name}: {e}", file=sys.stderr)
            continue

        # Check Python version in this env
        ver = subprocess.check_output(
            [py, "-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"],
            text=True,
        ).strip()

        # Example filter: only build for 3.10–3.12
        # if ver not in {"3.10", "3.11", "3.12"}:
        #     print(f"Skipping env {name} (Python {ver} not in target set)")
        #     continue

        print(f"\n=== Building wheel for env '{name}' ({prefix}), Python {ver} ===")

        env = os.environ.copy()
        # If you still need to pass CMake options through, you can use:
        # env["SKBUILD_CMAKE_ARGS"] = "-DHOTFISH_BUILD_PYTHON=ON;..."
        # but we already set them in pyproject.toml.

        run(
            [
                py,
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "-o",
                str(WHEELHOUSE),
            ],
            cwd=str(PROJECT_ROOT),
            env=env,
        )

    print("\nAll done. Wheels are in:", WHEELHOUSE)


if __name__ == "__main__":
    main()
