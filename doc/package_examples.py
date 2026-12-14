# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Refresh or verify the downloadable sample archives."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "doc" / "tutorial"
EXAMPLES = TUTORIAL / "examples"
NOTICES = [ROOT / filename for filename in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.txt")]

INTRO = ("teapot.py", "teapot.obj", "canvas_panel.py", "panel.xml", "panel.css",
         "scene_gallery.py", "scene_independent.py", "tensor_scale.py", "tensor_teapot.py", "torch_teapot.py")
CLOTH = [EXAMPLES / name for name in ("cloth.py", "cloth_collision.py", "cloth_walk.py")]
CLOTH.append(ROOT / "samples" / "cloth_collision.comp")
CLOTH_TUTORIAL = [*CLOTH, EXAMPLES / "cloth_ogc.py", EXAMPLES / "cloth_ogc.comp"]
SHOWCASE = ("showcase.py", "showcase.xml", "showcase.css", "showcase_rig.py")
WALK_FILES = ("demo.py", "train.py", "view.py", "walker.py", "hud.xml", "hud.css", "README.md")
FIELD_FILES = ("neural_field.py", "panel.xml", "panel.css", "field.vert", "field.frag", "README.md")

CLOTH_HELP = """Hotfish Python cloth sample

Use a Hotfish build that includes geom.SignedDistanceField.from_mesh.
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

Use a Hotfish build that includes Scene.add_triangle_mesh. Run from this folder:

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
    # The packaged sources are text. Keep their line endings independent of Git's checkout settings.
    entries = {name: path.read_bytes().replace(b"\r\n", b"\n") for name, path in paths.items()}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify archive contents without repacking")
    check = parser.parse_args().check
    package_archive("hotfish-cloth.zip", CLOTH_TUTORIAL, CLOTH_HELP, check=check)
    walk = ROOT / "samples" / "learn_to_walk"
    package_archive("hotfish-tutorial.zip", [*(EXAMPLES / name for name in INTRO), *CLOTH_TUTORIAL],
                    "Run python teapot.py from this folder to start the tutorial.\n"
                    "See learn_to_walk/README.md for the live walking demo setup.\n\n" + CLOTH_HELP, check=check,
                    extra_sources=((f"learn_to_walk/{name}", walk / name) for name in WALK_FILES))
    package_archive("hotfish-showcase.zip", [*(EXAMPLES / name for name in SHOWCASE), *CLOTH], SHOWCASE_HELP,
                    check=check)
    field = ROOT / "samples" / "neural_field"
    package_archive("hotfish-neural-field.zip", [field / name for name in FIELD_FILES],
                    "Run python neural_field.py. See README.md for GPU requirements and controls.\n", check=check)


if __name__ == "__main__":
    try:
        main()
    except (BadZipFile, OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
