# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from array import array
from math import sin
from time import perf_counter

from hotfish import direct, pyscene, tensor
from teapot import TEAPOT, rotation_z


def main():
    window = direct.Window(title="Tutorial \u00b7 Hotfish Tensor", width=960, height=600)
    scene = pyscene.Scene()
    mesh = scene.load_wavefront_obj(TEAPOT)["Teapot01"]

    raw = mesh.get_vertex_stream("position").read()
    base = array("f")
    base.frombytes(raw)
    shape = (len(base) // 3, 3)
    offsets = array("f")
    for x in base[::3]:
        offsets.extend((0, 0, 2.0 * sin(x / 4.0)))

    positions = tensor.Tensor(window, shape)
    positions.view.buffer.set_data(0, raw)
    displacements = tensor.Tensor(window, shape)
    displacements.view.buffer.set_data(0, offsets)
    vertices = tensor.Tensor(window, shape)

    p = tensor.input("position", shape)
    d = tensor.input("displacement", shape)
    wave = tensor.parameter("wave")
    deform = tensor.compile(window, inputs=[p, d, wave], outputs=[p + wave * d])

    builder = scene.add_renderer()
    teapot_id = builder.add_drawable(mesh)
    builder.bind_vertex_buffer(mesh, "position", vertices.view)
    graph = builder.create(window)
    teapot = graph.drawable(teapot_id)
    graph.camera((0, -49, 24), (0, 0, 0))

    start = perf_counter()
    while not window.should_close():
        window.poll_events()
        elapsed = perf_counter() - start
        with direct.DrawScope(window) as frame:
            deform.record(frame, [positions.view, displacements.view, sin(3 * elapsed)], [vertices.view])
            teapot.draw(frame, rotation_z(0.8 * elapsed))
    window.wait_idle()


if __name__ == "__main__":
    main()
