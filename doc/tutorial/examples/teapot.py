# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from math import cos, sin
from pathlib import Path
from time import perf_counter

from hotfish import direct, pyscene

TEAPOT = Path(__file__).resolve().with_name("teapot.obj")


def rotation_z(angle):
    c, s = cos(angle), sin(angle)
    return ((c, s, 0, 0), (-s, c, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def main():
    window = direct.Window(title="Tutorial · Teapot", width=960, height=600)

    # Create a scene graph and load the teapot model.
    scene = pyscene.Scene()
    model = scene.loadWavefrontObj(TEAPOT)

    # Create a renderer for the scene graph and get a drawable object for the teapot.
    renderer, teapot = scene.createDrawables(window, [model])
    
    # Camera at XYZ (0, -49, 24), looking at XYZ (0, 0, 0). By default, +Z is up,
    # +Y is forward, and +X is right.
    renderer.camera((0, -49, 24), (0, 0, 0))

    start = perf_counter()
    while not window.shouldClose():
        window.pollEvents()

        # Create a DrawScope for the current frame. When the `with` block ends, our 
        # drawing commands are submitted to the GPU for execution.
        with direct.DrawScope(window) as frame:
            angle = 0.8 * (perf_counter() - start)
            teapot.draw(frame, rotation_z(angle))

    # Ideally we want to let the GPU finish drawing before we exit cleanly.
    window.waitIdle()


if __name__ == "__main__":
    main()
