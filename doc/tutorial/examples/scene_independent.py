# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from time import perf_counter

from hotfish import direct, pyscene
from scene_gallery import instance
from teapot import TEAPOT, rotation_z


def rotate_at_x(angle, x):
    return (*rotation_z(angle)[:3], (x, 0, 0, 1))


def main():
    window = direct.Window(title="Tutorial \u00b7 Independent motion", width=960, height=600)
    scene = pyscene.Scene()
    mesh = scene.load_wavefront_obj(TEAPOT)["Teapot01"]
    left_node = instance(scene, mesh, "left teapot", 0, (0.18, 0.62, 0.92, 1))
    right_node = instance(scene, mesh, "right teapot", 0, (1, 0.45, 0.24, 1))
    graph, left, right = scene.create_drawables(window, [left_node, right_node])
    graph.camera((0, -84, 37), (0, 0, 0))

    start = perf_counter()
    while not window.should_close():
        window.poll_events()
        elapsed = perf_counter() - start
        with direct.DrawScope(window) as frame:
            left.draw(frame, rotate_at_x(0.8 * elapsed, -18))
            right.draw(frame, rotate_at_x(-0.55 * elapsed, 18))
    window.wait_idle()


if __name__ == "__main__":
    main()
