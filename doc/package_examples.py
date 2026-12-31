# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Refresh or verify the downloadable sample archives."""

import argparse
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "doc" / "tutorial"
EXAMPLES = TUTORIAL / "examples"
NOTICES = [ROOT / filename for filename in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.txt")]

INTRO = ("teapot.py", "teapot.obj", "canvas_panel.py", "panel.xml", "panel.css",
         "scene_gallery.py", "scene_independent.py", "tensor_scale.py", "tensor_teapot.py", "torch_teapot.py")
CLOTH = [EXAMPLES / name for name in ("cloth.py", "cloth_collision.py", "cloth_walk.py")]
CLOTH_TUTORIAL = [*CLOTH, EXAMPLES / "cloth_ogc.py"]
SHOWCASE = ("showcase.py", "showcase.xml", "showcase.css", "showcase_rig.py")
WALK_FILES = ("demo.py", "train.py", "view.py", "walker.py", "hud.xml", "hud.css", "README.md")
FIELD_FILES = ("neural_field.py", "panel.xml", "panel.css", "field.vert", "field.frag", "README.md")

CLOTH_HELP = """Hotfish Python cloth sample

Use a Hotfish build that includes physics.Surface and physics.SurfaceProjection.
Run these commands from the extracted folder:

    python cloth.py --stage mesh
    python cloth.py --stage fall
    python cloth.py

Run the Offset Geometric Contact example with a sphere or try cloth self-contact
in the fold stage. Both commands use procedural assets.

    python cloth_ogc.py
    python cloth_ogc.py --stage fold

Middle mouse drag orbits the camera. Scroll to zoom.
Both scripts accept --character with the path to basic-male-cc.blend in the
repository's samples folder. They bake bone-local colliders from the model at
startup. Set --voxel-size to adjust the grid spacing, or use --fields with the
path to basic-male-collision.sdf to load the original character grids.
Use --show-colliders to start with the collider surfaces visible. Space toggles
the surfaces and Up/Down adjust collision clearance.
"""

SHOWCASE_HELP = """Hotfish Python testing showcase

Use a Hotfish build that includes Scene.add_triangle_mesh and physics.SurfaceProjection. Run from this folder:

    python showcase.py
    python showcase.py --headless
    python showcase.py --frames 120

The window displays cloth, a skinned pennant, and an offscreen texture.
Try clicking Pause or typing into the Canvas panel. Headless mode checks
Vulkan compute, tensors, and transforms without opening a window.
Fixed-frame mode also checks the simulated coordinates and exits.

Use --interop torch or --interop tensorflow to check a DLPack handoff.
Add --cuda on Linux with a CUDA-enabled build of Hotfish and a matching GPU.
"""


def package_archive(filename, sources, help_text, *, check, extra_sources=()):
    paths = {path.name: path for path in (*sources, *NOTICES)}
    paths.update(extra_sources)
    # Normalize text checkouts without changing binary assets.
    entries = {}
    for name, path in paths.items():
        data = path.read_bytes()
        entries[name] = data if path.suffix in {".blend", ".sdf", ".png"} else data.replace(b"\r\n", b"\n")
    entries["README.txt"] = help_text.encode("utf-8")
    target = TUTORIAL / filename
    if check:
        verify_archive(target, entries)
        print(f"Verified {filename}")
        return
    with ZipFile(target, "w") as archive:
        for name, content in sorted(entries.items()):
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    print(f"Packaged {target.relative_to(ROOT)}")


def verify_archive(target, entries):
    path = target.relative_to(ROOT)
    refresh = f"Run python doc/package_examples.py and commit the regenerated {path}."
    try:
        with ZipFile(target) as archive:
            counts = Counter(archive.namelist())
            problems = [f"Missing {name}" for name in sorted(entries.keys() - counts.keys())]
            problems.extend(f"Unexpected {name}" for name in sorted(counts.keys() - entries.keys()))
            problems.extend(f"Duplicate {name}" for name, count in sorted(counts.items()) if count > 1)
            problems.extend(f"Changed {name}" for name in sorted(entries.keys() & counts.keys())
                            if counts[name] == 1 and archive.read(name) != entries[name])
    except FileNotFoundError:
        raise ValueError(f"{path} is missing. {refresh}") from None
    except BadZipFile as error:
        raise ValueError(f"{path} is unreadable ({error}). {refresh}") from None
    if problems:
        details = "\n".join(f"  {problem}" for problem in problems)
        raise ValueError(f"{path} is out of date.\n{details}\n{refresh}")


class SampleGallery(HTMLParser):
    def __init__(self):
        super().__init__()
        self.linked = False
        self.in_gallery = False
        self.downloads = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "section" and attrs.get("id") == "samples":
            self.in_gallery = True
        if not self.in_gallery:
            if tag == "a" and attrs.get("href") == "#samples":
                self.linked = True
            return
        if tag not in ("a", "img"):
            return
        url = attrs.get("href" if tag == "a" else "src", "")
        if tag == "img" or url.endswith((".zip", ".webp")):
            asset = TUTORIAL.parent / url
            if not asset.is_file():
                raise ValueError(f"Missing sample asset linked from doc/index.html: {url}")
            if tag == "a" and "download" in attrs:
                self.downloads.add(asset)

    def handle_endtag(self, tag):
        if tag == "section":
            self.in_gallery = False


def check_homepage():
    gallery = SampleGallery()
    gallery.feed((TUTORIAL.parent / "index.html").read_text(encoding="utf-8"))
    gallery.close()
    if not gallery.linked:
        raise ValueError("Missing homepage link to #samples in doc/index.html")
    missing = sorted(path.name for path in TUTORIAL.glob("hotfish-*.zip") if path not in gallery.downloads)
    if missing:
        raise ValueError(f"Missing downloads in the homepage gallery: {', '.join(missing)}")
    print("Verified homepage sample links")


def package_splines(check):
    samples = ROOT / "samples"
    package_archive("hotfish-spline-cloth.zip", [samples / "spline_cloth.py", samples / "inverse_fabric.py"],
                    "Use a Hotfish build with geom.BSplineSurface and ShaderGraph.sheen. Run python spline_cloth.py for a curtain.\n"
                    "Add --skirt for a two-panel skirt. Drag to orbit, press Space to pause or R to restart.\n"
                    "Add --check --frames 30 to test either demo without a window.\n"
                    "Run python inverse_fabric.py with NumPy to fit warp stiffness from a tensile test.\n",
                    check=check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify archive contents and homepage links without repacking")
    check = parser.parse_args().check
    package_archive("hotfish-cloth.zip", CLOTH_TUTORIAL, CLOTH_HELP, check=check)
    walk = ROOT / "samples" / "learn_to_walk"
    package_archive("hotfish-tutorial.zip", [*(EXAMPLES / name for name in INTRO), *CLOTH_TUTORIAL],
                    "Run python teapot.py from this folder to start the tutorial.\n"
                    "See learn_to_walk/README.md for the live walking demo setup.\n\n" + CLOTH_HELP, check=check,
                    extra_sources=((f"learn_to_walk/{name}", walk / name) for name in WALK_FILES))
    package_archive("hotfish-showcase.zip", [*(EXAMPLES / name for name in SHOWCASE), *CLOTH], SHOWCASE_HELP,
                    check=check)
    samples = ROOT / "samples"
    package_splines(check)
    package_archive("hotfish-fragment-materials.zip", [samples / "fragment_materials.py", samples / "hdr_environment.py"],
                    "Run python fragment_materials.py with a build supporting ShaderGraph.sum_lights.\n"
                    "The upper row shows sheen, anisotropy and clearcoat. The lower row shows custom rim light,\n"
                    "tinted transmission and a standalone diffuse shader. Use --output gallery.ppm for a still.\n",
                    check=check)
    package_archive("hotfish-visibility.zip", [samples / "visibility.py"],
                    "Use a Hotfish build with direct.InstanceCuller. Run python visibility.py --output columns.ppm\n"
                    "to save the partial view. Add --validation to check the count and original indices too.\n",
                    check=check)
    package_archive("hotfish-sensors.zip", [samples / "sensors.py", samples / "image_operations.py"],
                    "Use a Hotfish build with storage images and multisampled sensors.\n"
                    "Run python sensors.py --samples 4 --output sensors.ppm to test two cameras and save a preview.\n"
                    "Run python image_operations.py for the render, compute, sampling and tensor checks.\n",
                    check=check)
    package_archive("hotfish-jelly-cube.zip", [samples / "jelly_cube.py"],
                    "Use Hotfish 1.4.1 or later. Run python jelly_cube.py from this folder.\n"
                    "Drag to orbit, press Space to pause or R to repeat the toss.\n"
                    "Try --young 3500 for a softer cube or --cells 3 for a finer mesh.\n"
                    "Run python jelly_cube.py --check --frames 30 to test both impacts without a window.\n",
                    check=check)
    package_archive("hotfish-background-loading.zip", [samples / "background_loading.py", samples / "dragon.png"],
                    "Use Hotfish 1.4.1 or later. Keep dragon.png beside background_loading.py.\n"
                    "Run python background_loading.py and drag to orbit the rotating models.\n"
                    "Run python background_loading.py --headless --workers 4 --loads 24 to measure\n"
                    "frame times and staging memory while four workers prepare 24 models.\n"
                    "Add --require-separate-queue to test a device with a second Vulkan queue.\n",
                    check=check)
    for name, files, instructions in (
        ("sph-bowl", ("sph_bowl.py", "duck.blend"),
         "Run python sph_bowl.py --duck to drop a rubber duck into the bowl.\n"
         "With the 1.4.1 changes, use --balls 16 instead of --duck for floating balls.\n"
         "Add --density 2 to double the number of water particles per unit volume (range 1 to 8).\n"
         "Drag to orbit, Space to pause, R to reset and D to toggle diffraction.\n"
         "For a still image use python sph_bowl.py --duck --headless --frames 52 --output bowl.ppm."),
        ("ray-query", ("ray_query.py",),
         "Run python ray_query.py to trace reflections and shadows.\n"
         "Add --software to force GPU traversal or --output scene.ppm for a still image."),
        ("rods", ("cosserat_rods.py", "inverse_rods.py"),
         "Run python cosserat_rods.py to tighten an overhand knot. Drag to orbit.\n"
         "Run python inverse_rods.py --implicit to fit a cantilever's bending stiffness.\n"
         "Omit --implicit to differentiate a fixed number of solver sweeps."),
        ("cloth-belt", ("cloth_belt.py", "benchmark_poncho.py", "cloth_dat.py", "cosserat_rods.py",
                        "basic-male-cc.blend", "basic-male-collision.sdf"),
         "Run python cloth_belt.py to cinch a rope belt around a B-spline poncho. Drag to orbit.\n"
         "With NumPy, run python benchmark_poncho.py to compare resolutions.\n"
         "Run python cloth_dat.py to drape a sheet over the character, or add --stage fold\n"
         "to see the sheet fold onto itself. Compare --mode planar and --mode isotropic."),
    ):
        sources = [samples / file for file in files]
        setup = "Install Hotfish 1.4 or later and run from the extracted folder."
        if name == "cloth-belt":
            sources.extend(CLOTH_TUTORIAL)
            setup = "Use a Hotfish build with physics.Model.fabric_solve and run from the extracted folder."
        package_archive(f"hotfish-{name}.zip", sources, setup + "\n\n" + instructions + "\n", check=check)

    field = samples / "neural_field"
    package_archive("hotfish-neural-field.zip", [field / name for name in FIELD_FILES],
                    "Run python neural_field.py. See README.md for GPU requirements and controls.\n", check=check)

    if check:
        check_homepage()


if __name__ == "__main__":
    try:
        main()
    except (BadZipFile, OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
