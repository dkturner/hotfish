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
    window = direct.Window(title="Tutorial \u00b7 Teapot", width=960, height=600)

    scene = pyscene.Scene()
    model = scene.load_wavefront_obj(TEAPOT)

    renderer, teapot = scene.create_drawables(window, [model])
    # Look toward the origin from above the teapot. The Z axis points up.
    renderer.camera((0, -49, 24), (0, 0, 0))

    start = perf_counter()
    while not window.should_close():
        window.poll_events()

        # Leaving the scope submits the drawing commands and presents this frame.
        with direct.DrawScope(window) as frame:
            angle = 0.8 * (perf_counter() - start)
            teapot.draw(frame, rotation_z(angle))

    window.wait_idle()


if __name__ == "__main__":
    main()
