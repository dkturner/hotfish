# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from array import array
from math import sin
from time import perf_counter

from hotfish import direct, pyscene, tensor
from teapot import TEAPOT, rotation_z


def main():
    window = direct.Window(title="Tutorial · Hotfish Tensor", width=960, height=600)
    scene = pyscene.Scene()
    mesh = scene.loadWavefrontObj(TEAPOT)["Teapot01"]

    raw = mesh.getVertexStream("position").read()
    base = array("f")
    base.frombytes(raw)
    shape = (len(base) // 3, 3)
    offsets = array("f")
    for x in base[::3]:
        offsets.extend((0, 0, 2.0 * sin(x / 4.0)))

    positions = tensor.Tensor(window, shape)
    positions.view.buffer.setData(0, raw)
    displacements = tensor.Tensor(window, shape)
    displacements.view.buffer.setData(0, offsets)
    vertices = tensor.Tensor(window, shape)

    p = tensor.input("position", shape)
    d = tensor.input("displacement", shape)
    wave = tensor.parameter("wave")
    deform = tensor.compile(window, inputs=[p, d, wave], outputs=[p + wave * d])

    builder = scene.addRenderer()
    teapot_id = builder.addDrawable(mesh)
    builder.bindVertexBuffer(mesh, "position", vertices.view.buffer)
    graph = builder.create(window)
    teapot = graph.drawable(teapot_id)
    graph.camera((0, -49, 24), (0, 0, 0))

    start = perf_counter()
    while not window.shouldClose():
        window.pollEvents()
        elapsed = perf_counter() - start
        with direct.DrawScope(window) as frame:
            deform.record(frame, [positions.view, displacements.view, sin(3 * elapsed)], [vertices.view])
            teapot.draw(frame, rotation_z(0.8 * elapsed))
    window.waitIdle()


if __name__ == "__main__":
    main()
