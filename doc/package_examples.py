# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Refresh the downloadable samples after editing their source files."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "doc" / "tutorial"
EXAMPLES = TUTORIAL / "examples"
NOTICES = [ROOT / filename for filename in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.txt")]

INTRO = ("teapot.py", "teapot.obj", "canvas_panel.py", "panel.xml", "panel.css",
         "scene_gallery.py", "scene_independent.py", "tensor_scale.py", "tensor_teapot.py", "torch_teapot.py")
CLOTH = [EXAMPLES / name for name in ("cloth.py", "cloth_collision.py", "cloth_walk.py")]
CLOTH.append(ROOT / "samples" / "cloth_collision.comp")
SHOWCASE = ("showcase.py", "showcase.xml", "showcase.css", "showcase_rig.py")
WALK_FILES = ("demo.py", "train.py", "view.py", "walker.py", "hud.xml", "hud.css", "README.md")
FIELD_FILES = ("neural_field.py", "panel.xml", "panel.css", "field.vert", "field.frag", "README.md")

CLOTH_HELP = """Hotfish Python cloth sample

Use a Hotfish build that includes Scene.add_triangle_mesh and OrbitControl.
Run these commands from the extracted folder:

    python cloth.py --stage mesh
    python cloth.py --stage fall
    python cloth.py

Middle mouse drag orbits the camera. Scroll to zoom.
To use the C++ sample's character, pass --character followed by the path to
basic-male-cc.blend in the repository's samples folder. Keep the original
basic-male-collision.sdf beside the model, or give its path with --fields.
"""

SHOWCASE_HELP = """Hotfish Python testing showcase

Use a Hotfish build that includes Scene.add_triangle_mesh. Run from this folder:

    python showcase.py
    python showcase.py --headless
    python showcase.py --frames 120

The window displays cloth, a skinned pennant, and an offscreen texture.
Try clicking Pause or typing into the Canvas panel. Headless mode checks
Vulkan compute, tensors, DLPack, and transforms without opening a window.
Fixed-frame mode also checks the simulated coordinates and exits.

Use --interop torch or --interop tensorflow to check an installed consumer.
Add --cuda on Linux with a CUDA-enabled build of Hotfish and a matching GPU.
"""


def write_archive(filename, sources, help_text, *, extra_sources=()):
    entries = {path.name: path.read_bytes() for path in (*sources, *NOTICES)}
    entries.update((name, path.read_bytes()) for name, path in extra_sources)
    entries["README.txt"] = help_text.encode("utf-8")
    with ZipFile(TUTORIAL / filename, "w") as archive:
        for name, content in sorted(entries.items()):
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)


def main():
    write_archive("hotfish-cloth.zip", CLOTH, CLOTH_HELP)
    walk = ROOT / "samples" / "learn_to_walk"
    write_archive("hotfish-tutorial.zip", [*(EXAMPLES / name for name in INTRO), *CLOTH],
                  "Run python teapot.py from this folder to start the tutorial.\n"
                  "See learn_to_walk/README.md for the live walking demo setup.\n\n" + CLOTH_HELP,
                  extra_sources=((f"learn_to_walk/{name}", walk / name) for name in WALK_FILES))
    write_archive("hotfish-showcase.zip", [*(EXAMPLES / name for name in SHOWCASE), *CLOTH], SHOWCASE_HELP)
    field = ROOT / "samples" / "neural_field"
    write_archive("hotfish-neural-field.zip", [field / name for name in FIELD_FILES],
                  "Run python neural_field.py. See README.md for GPU requirements and controls.\n")


if __name__ == "__main__":
    main()
