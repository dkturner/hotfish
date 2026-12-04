from math import sin

import torch

from hotfish import direct, pyscene, tensor
from teapot import TEAPOT, rotation_z
from torch_bridge import upload


def main():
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

    angle = 0.0
    while not window.shouldClose():
        window.pollEvents()
        with direct.DrawScope(window) as frame:
            deform.record(frame, [positions.view, displacements.view, sin(4 * angle)], [vertices.view])
            teapot.draw(frame, rotation_z(angle))
        angle += 0.01
    window.waitIdle()


if __name__ == "__main__":
    main()
