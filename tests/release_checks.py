# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Run the release gates used by the platform workflows."""

import argparse
import ast
from importlib.metadata import distribution
import locale
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import xml.etree.ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
VALIDATION_FAILURE = re.compile(r"Validation Error|VUID|SYNC-HAZARD")
SYNC_VALIDATION = "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
DEFAULT_CHECK_TIMEOUT = 180


def check_version(tag):
    from packaging.version import Version

    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r'^set\(HOTFISH_RELEASE_VERSION "([^"\n]+)"\)', cmake, re.MULTILINE)
    if not match:
        raise RuntimeError("HOTFISH_RELEASE_VERSION is missing from CMakeLists.txt")
    version = Version(match[1])
    if tag is not None and Version(tag) != version:
        raise RuntimeError(f"Release tag {tag} does not match Hotfish version {version}")
    print(version)


def check_ctest(build_dir):
    with TemporaryDirectory(prefix="hotfish-ctest-") as directory:
        report = Path(directory) / "results.xml"
        subprocess.run(
            ["ctest", "--test-dir", str(build_dir), "--no-tests=error", "--output-on-failure",
             "--output-junit", str(report)], check=True,
        )
        cases = ET.parse(report).getroot().findall(".//testcase")
        if not cases:
            raise RuntimeError("CTest reported no test cases")
        incomplete = [case.attrib["name"] for case in cases if case.find("skipped") is not None
                      or case.get("status") != "run"]
        if incomplete:
            raise RuntimeError(f"Release tests did not run: {', '.join(incomplete)}")
        for case in cases:
            output = case.findtext("system-out", "")
            if VALIDATION_FAILURE.search(output):
                print(output, end="", flush=True)
                raise RuntimeError(f"{case.attrib['name']} reported a Vulkan validation failure")


def check_python(label, script, *args, cwd, env=None, isolated=True, reject_skips=True,
                 timeout=DEFAULT_CHECK_TIMEOUT):
    print(f"Checking {label}", flush=True)
    flags = ["-E", "-s", "-B"] if isolated else ["-s", "-B"]
    try:
        result = subprocess.run(
            [sys.executable, *flags, "-u", "-X", "faulthandler", str(script), *map(str, args)], cwd=cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        output = error.stdout
        if isinstance(output, bytes):
            output = output.decode(locale.getpreferredencoding(False), errors="replace")
        if output:
            print(output, end="" if output.endswith("\n") else "\n", flush=True)
        raise RuntimeError(f"{label} timed out after {timeout} seconds") from error
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"{label} exited with code {result.returncode}")
    if VALIDATION_FAILURE.search(result.stdout):
        raise RuntimeError(f"{label} reported a Vulkan validation failure")
    if reject_skips and re.search(r"\bskipped=\d+", result.stdout):
        raise RuntimeError(f"{label} skipped a required check")


def headless_validation_env():
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    enables = env.get("VK_LAYER_ENABLES", "").split(",")
    if SYNC_VALIDATION not in enables:
        env["VK_LAYER_ENABLES"] = ",".join(filter(None, [*enables, SYNC_VALIDATION]))
    return env


def check_cuda(adapter, *, isolated):
    env = headless_validation_env()

    with TemporaryDirectory(prefix="hotfish-cuda-check-") as work:
        check_python("PyTorch CUDA sharing and headless render round trip", ROOT / "tests" / "tensor_interop.py",
                     "torch", "--cuda", "--adapter", adapter, cwd=work, env=env, isolated=isolated)
        check_python("CUDA neural field", ROOT / "samples" / "neural_field" / "neural_field.py",
                     "--check", "--validation", "--adapter", adapter, cwd=work, env=env, isolated=isolated)
        check_python("CUDA neural field rendering", ROOT / "samples" / "neural_field" / "neural_field.py",
                     "--headless", "--frames", "12", "--validation", "--adapter", adapter, cwd=work,
                     env=env, isolated=isolated)


def check_installed_wheel(expected_version):
    import hotfish

    installed = distribution("hotfish")
    module = Path(hotfish.__file__).resolve()
    installed_package = Path(installed.locate_file("hotfish")).resolve()
    if module.parent != installed_package or not module.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Expected Hotfish from the installed wheel in {sys.prefix}, loaded {module}")
    if installed.version != expected_version:
        raise RuntimeError(f"Expected Hotfish {expected_version}, installed {installed.version}")
    for codec in ("minih264", "minimp4"):
        if not (installed_package / "licenses" / f"{codec}-LICENSE.txt").is_file():
            raise RuntimeError(f"Missing {codec} license from installed wheel")
    notices = installed_package / "licenses" / "THIRD_PARTY_LICENSES.txt"
    if notices.read_text(encoding="utf-8") != (ROOT / notices.name).read_text(encoding="utf-8"):
        raise RuntimeError("Installed third-party notices are out of date")
    print(f"Checking installed Hotfish {installed.version} at {module}")
    return installed_package


def check_typing(package, work):
    from hotfish import _hotfish

    if not (package / "py.typed").is_file():
        raise RuntimeError("Wheel is missing hotfish/py.typed")
    modules = {"__init__": _hotfish}
    modules.update((name, value) for name, value in vars(_hotfish).items() if isinstance(value, ModuleType))
    stubs = []
    for name, module in modules.items():
        stub = package / "_hotfish" / f"{name}.pyi"
        stubs.append(stub)
        tree = ast.parse(stub.read_text(encoding="utf-8"), filename=str(stub))
        exported = next((ast.literal_eval(node.value) for node in tree.body
                         if isinstance(node, ast.AnnAssign) and node.target.id == "__all__"), [])
        public = {key for key in vars(module) if not key.startswith("_")}
        if set(exported) != public:
            raise RuntimeError(f"Exports in {stub} disagree with the extension: {sorted(public ^ set(exported))}")

    # Run as an external consumer, away from the source tree and build products.
    consumer = work / "typing_api.py"
    consumer.write_bytes((ROOT / "tests" / consumer.name).read_bytes())
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    check_python("installed stubs and public Python API", "-m", "pyright", "--pythonpath", sys.executable,
                 "--warnings", consumer, *stubs, cwd=work, env=env)


def check_physics(case, cuda, adapter, *, isolated, timeout=DEFAULT_CHECK_TIMEOUT):
    env = headless_validation_env()
    if cuda and case == "tensorflow":
        env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    args = [case, "--adapter", adapter]
    if cuda:
        args.append("--cuda")
    with TemporaryDirectory(prefix="hotfish-physics-check-") as work:
        check_python(f"articulated physics ({case})", ROOT / "tests" / "physics_release.py", *args,
                     cwd=work, env=env, isolated=isolated, timeout=timeout)


def check_ppm(path, width, height):
    magic, size, depth, rgb = path.read_bytes().split(b"\n", 3)
    if ((magic, size, depth) != (b"P6", f"{width} {height}".encode(), b"255")
            or len(rgb) != width * height * 3 or rgb == rgb[:3] * (width * height)):
        raise RuntimeError(f"Invalid or uniform render in {path.name}")


def check_samples(adapter, *, isolated, require_separate_queue=False, timeout=DEFAULT_CHECK_TIMEOUT):
    """Run downloads with only their packaged assets and the selected Hotfish build."""
    env = headless_validation_env()
    queue_args = ["--require-separate-queue"] if require_separate_queue else []
    with TemporaryDirectory(prefix="hotfish-samples-") as directory:
        def run(name, *args, bundle=None):
            bundle = bundle or name.replace("_", "-")
            work = Path(directory) / bundle
            if not work.exists():
                with ZipFile(ROOT / "doc" / "tutorial" / f"hotfish-{bundle}.zip") as archive:
                    archive.extractall(work)
            check_python(f"downloadable {name}", work / f"{name}.py", *args, "--adapter", adapter,
                         cwd=work, env=env, isolated=isolated, timeout=timeout)

        run("background_loading", "--headless", "--workers", 4, "--loads", 24, *queue_args)
        run("jelly_cube", "--check", "--frames", 30)
        run("spline_cloth", "--skirt", "--check", "--frames", 8)
        run("inverse_fabric", "--validation", bundle="spline-cloth")
        run("cloth_belt", "--headless", "--validation", "--frames", 3)
        gallery = Path(directory) / "gallery.ppm"
        run("fragment_materials", "--validation", "--output", gallery)
        check_ppm(gallery, 960, 640)


def check_wheel(expected_version, cuda, adapter, *, headless=False, binding_timeout=DEFAULT_CHECK_TIMEOUT,
                physics_timeout=DEFAULT_CHECK_TIMEOUT):
    package = check_installed_wheel(expected_version)
    bindings = ROOT / "tests" / "python_bindings.py"
    samples = ROOT / "samples"
    with TemporaryDirectory(prefix="hotfish-wheel-check-") as directory:
        work = Path(directory)
        check_typing(package, work)
        # The binding runner checks required skips directly from unittest's results.
        check_python("headless Python bindings", bindings, samples, "--release", cwd=work, reject_skips=False,
                     timeout=binding_timeout)
        env = headless_validation_env()
        check_python("B-spline FEM, contacts and belted poncho", ROOT / "tests" / "splines.py",
                     cwd=work, env=env, timeout=physics_timeout)
        check_python("Blender tangent-space materials", ROOT / "tests" / "blender_materials.py",
                     cwd=work, env=env, timeout=binding_timeout)
        check_python("glTF tangent-space materials", samples / "gltf_materials.py", "--validation",
                     cwd=work, env=env, timeout=binding_timeout)
        check_python("ShaderGraph PBR modifiers", ROOT / "tests" / "fragment_graph.py",
                     cwd=work, env=env, timeout=binding_timeout)
        check_python("cutout shadows in both lighting modes", samples / "shadows.py", "--check", "--validation",
                     cwd=work, env=env, timeout=binding_timeout)
        check_python("cascades and SSAO", ROOT / "tests" / "shadow_quality.py", cwd=work, env=env, timeout=binding_timeout)
        check_python("GPU visibility", ROOT / "tests" / "visibility.py", cwd=work, env=env, timeout=binding_timeout)
        check_python("indirect visibility draws", samples / "visibility.py", "--validation", cwd=work, env=env,
                     timeout=binding_timeout)
        check_python("storage images", samples / "image_operations.py", cwd=work, env=env, timeout=binding_timeout)
        check_python("HDR lighting and roughness", samples / "hdr_environment.py", "--check", "--validation",
                     cwd=work, env=env, timeout=binding_timeout)
        check_python("HDR import, postprocessing and temporal deformation", ROOT / "tests" / "postprocessing.py",
                     cwd=work, env=env, timeout=binding_timeout)
        check_python("sensor attachments", ROOT / "tests" / "sensors.py", cwd=work, env=env, timeout=binding_timeout)
        check_python("sensor tensor program", samples / "sensors.py", "--validation", "--samples", 4,
                     cwd=work, env=env, timeout=binding_timeout)
        check_python("MP4 recording", ROOT / "tests" / "video.py", cwd=work, env=env, timeout=binding_timeout)
        check_python("SPH duck and bowl", samples / "sph_bowl.py", "--headless", "--duck", "--validation",
                     "--frames", 1, cwd=work, env=env, timeout=physics_timeout)
        check_python("SPH floating balls", samples / "sph_bowl.py", "--headless", "--balls", 16, "--validation",
                     "--density", 2, "--frames", 1, cwd=work, env=env, timeout=physics_timeout)
        check_python("implicit rod identification", samples / "inverse_rods.py", "--implicit",
                     cwd=work, env=env, timeout=physics_timeout)
        image = work / "ray.ppm"
        check_python("software ray queries", samples / "ray_query.py", "--software", "--output", image,
                     cwd=work, env=env, timeout=physics_timeout)
        check_ppm(image, 960, 540)
        if not headless:
            check_python("windowed Python bindings", bindings, samples, "--vulkan", cwd=work)
            if sys.platform == "linux":
                # The input driver starts a second interpreter on its own Xvfb display.
                input_env = dict(env, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
                input_env.pop("PYTHONPATH", None)
                check_python("Canvas grapheme editing and native input", ROOT / "tests" / "window_input.py",
                             "--xvfb", cwd=work, env=input_env, timeout=binding_timeout)
            for mode, flags in (("per-light", []), ("deferred", ["--deferred"])):
                check_python(f"windowed shadows ({mode})", samples / "shadows.py", "--frames", 3,
                             "--validation", *flags, cwd=work, timeout=binding_timeout)
            with ZipFile(ROOT / "doc" / "tutorial" / "hotfish-showcase.zip") as archive:
                archive.extractall(work / "showcase")
            showcase = work / "showcase" / "showcase.py"
            check_python("downloadable showcase", showcase, "--frames", "120", "--validation", cwd=showcase.parent)

    check_samples(adapter, isolated=True, timeout=physics_timeout)
    check_physics("forward", False, adapter, isolated=True, timeout=physics_timeout)
    if cuda:
        check_cuda(adapter, isolated=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    version = commands.add_parser("version", help="Print the wheel version and verify an optional release tag")
    version.add_argument("--tag")
    ctest = commands.add_parser("ctest", help="Run a configured CTest suite and reject skipped tests")
    ctest.add_argument("build_dir", type=Path)
    samples = commands.add_parser("samples", help="Test downloadable loading, physics and material samples headlessly")
    samples.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    samples.add_argument("--require-separate-queue", action="store_true",
                         help="Require a second Vulkan queue for background uploads")
    wheel = commands.add_parser("wheel", help="Test an installed wheel in the active Python environment")
    wheel.add_argument("--version", required=True, help="Expected version from the version command")
    wheel.add_argument("--headless", action="store_true", help="Run the binding and physics checks without a window")
    wheel.add_argument("--binding-timeout", type=int, default=1200,
                       help="Time limit in seconds per binding or rendering check")
    wheel.add_argument("--physics-timeout", type=int, default=600,
                       help="Time limit in seconds per physics or downloadable sample check")
    wheel.add_argument("--cuda", action="store_true", help="Also run the PyTorch CUDA and neural field checks")
    wheel.add_argument("--adapter", default="", help="Vulkan adapter UUID for sample, physics and CUDA checks")
    cuda = commands.add_parser("cuda", help="Run the headless CUDA release tests against the active Hotfish build")
    cuda.add_argument("--adapter", default="", help="Vulkan adapter UUID for the CUDA checks")
    physics = commands.add_parser("physics", help="Run the headless articulated physics release tests")
    physics.add_argument("case", choices=("forward", "torch", "tensorflow"),
                         help="Forward simulation or differentiable rollouts with the named framework")
    physics.add_argument("--cuda", action="store_true", help="Require GPU inputs, outputs and gradients")
    physics.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    physics.add_argument("--version", help="Require this version of Hotfish from a wheel in the active environment")
    args = parser.parse_args()

    try:
        if args.command == "version":
            check_version(args.tag)
        elif args.command == "ctest":
            check_ctest(args.build_dir)
        elif args.command == "samples":
            check_samples(args.adapter, isolated=sys.flags.ignore_environment,
                          require_separate_queue=args.require_separate_queue)
        elif args.command == "cuda":
            check_cuda(args.adapter, isolated=False)
        elif args.command == "physics":
            if args.version is not None:
                check_installed_wheel(args.version)
            check_physics(args.case, args.cuda, args.adapter,
                          isolated=args.version is not None or sys.flags.ignore_environment)
        else:
            check_wheel(args.version, args.cuda, args.adapter, headless=args.headless,
                        binding_timeout=args.binding_timeout, physics_timeout=args.physics_timeout)
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
