from math import sin
from time import perf_counter

import torch

from hotfish import direct, pyscene, tensor
from teapot import TEAPOT, rotation_z
from torch_bridge import upload


def main(frame_limit=None):
    window = direct.Window(title="Tutorial · PyTorch", width=960, height=600)
    scene = pyscene.Scene()
    mesh = scene.loadWavefrontObj(TEAPOT)["Teapot01"]

    raw = bytearray(mesh.getVertexStream("position").read())
    base = torch.frombuffer(raw, dtype=torch.float32).reshape(-1, 3)
    offsets = torch.zeros_like(base)
    offsets[:, 2] = 2.0 * torch.sin(base[:, 0] / 4.0)
    positions, displacements = upload(window, base), upload(window, offsets)
    vertices = tensor.Tensor(window, base.shape)

    p = tensor.input("position", base.shape)
    d = tensor.input("displacement", base.shape)
    wave = tensor.parameter("wave")
    deform = tensor.compile(window, inputs=[p, d, wave], outputs=[p + wave * d])

    builder = scene.addRenderer()
    teapot_id = builder.addDrawable(mesh)
    builder.bindVertexBuffer(mesh, "position", vertices.view.buffer)
    graph = builder.create(window)
    teapot = graph.drawable(teapot_id)
    graph.camera((0, -49, 24), (0, 0, 0))

    start = perf_counter()
    frames = 0
    while not window.shouldClose():
        window.pollEvents()
        t = perf_counter() - start
        with direct.DrawScope(window) as frame:
            deform.record(frame, [positions.view, displacements.view, sin(3 * t)], [vertices.view])
            teapot.draw(frame, rotation_z(0.8 * t))
        frames += 1
        if frame_limit is not None and frames >= frame_limit:
            break
    window.waitIdle()


if __name__ == "__main__":
    main()
