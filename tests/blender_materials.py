# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Check Blender tangent-space lighting on mirrored panels of a poncho pattern."""

import math
from pathlib import Path
import sys

from hotfish import direct, pyscene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samples"))
from gltf_materials import render


def check(device, mode):
    scene = pyscene.Scene()
    root = scene.load_blender(Path(__file__).parent / "assets/blender/tangents.blend")
    scene.view_settings = pyscene.ViewSettings()  # Compare scene-linear values before AgX.
    light = (0, -1, -.2)

    def reference(y, z):
        # The packed texture encodes a normal with RGB (128, 230, 204).
        # Its tiny X component changes sign across the seam and is below the tolerance.
        graph = pyscene.ShaderGraph()
        length = math.hypot(y, z)
        graph.fragment(graph.pbr(normal=(0, y/length, z/length), base_color=(1, 1, 1),
                                 roughness=1, metallic=0, ior=1.4))
        surface = scene.add_technique(graph).create_material()
        mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)],
                                       [(0, 1, 2), (0, 2, 3)], normals=[(0, 0, 1)]*4)
        return render(device, scene, scene.add_apply().set(surface).then(mesh), mode, light)

    raised = reference(205, 153)
    inverted = reference(-205, 153)
    flat = reference(0, 1)
    half = reference(205, 255+153)  # At half strength Z is halfway from 1 to decoded blue.
    assert raised[0][0] > half[0][0] > flat[0][0] > inverted[0][0]
    split = raised[:2] + inverted[2:]
    background = [(0, 0, 0, 1)] * 4
    for name, expected in (("Mirrored", raised), ("Reflected", raised), ("Two materials", split),
                           ("DirectX", inverted), ("Flat", flat), ("Half", half), ("Missing", flat),
                           ("Displaced", raised), ("Stripe", split), ("No UV", flat),
                           ("Reverse", raised), ("Culled", background)):
        actual = render(device, scene, root.find(name), mode, light)
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            if not all(abs(x-y) < .003 for x, y in zip(a, b, strict=True)):
                raise AssertionError((mode, name, index, a, b))


def main():
    try:
        device = direct.Device(graphics=True, validation=True)
    except RuntimeError as error:
        if str(error) != "no Vulkan graphics and compute device found":
            raise
        print(error)
        return 77
    for mode in (pyscene.ShadowMode.PER_LIGHT, pyscene.ShadowMode.DEFERRED):
        check(device, mode)
        print(mode.name, "Blender material checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
