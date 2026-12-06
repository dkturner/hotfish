# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

import sys
from time import perf_counter

import torch

from hotfish import direct, pyscene, tensor
from teapot import TEAPOT, rotation_z


def main():
    if sys.platform != "linux" or not torch.cuda.is_available():
        raise SystemExit("This example requires Linux and a CUDA-enabled PyTorch installation.")

    window = direct.Window(title="Tutorial \u00b7 PyTorch", width=960, height=600)
    scene = pyscene.Scene()
    mesh = scene.load_wavefront_obj(TEAPOT)["Teapot01"]

    raw = bytearray(mesh.get_vertex_stream("position").read())
    base = torch.frombuffer(raw, dtype=torch.float32).reshape(-1, 3)
    shape = tuple(base.shape)
    positions = tensor.Tensor(window, shape)
    positions.view.buffer.set_data(0, raw)
    offsets = tensor.Tensor(window, shape, cuda_shared=True)
    vertices = tensor.Tensor(window, shape)

    with offsets.external_access() as shared:
        torch_offsets = torch.from_dlpack(shared)
        torch_offsets.zero_()
        phase = base[:, 0].to(torch_offsets.device) / 4.0

    p = tensor.input("position", shape)
    d = tensor.input("offset", shape)
    deform = tensor.compile(window, inputs=[p, d], outputs=[p + d])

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
        with offsets.external_access():
            torch_offsets[:, 2].copy_(2.0 * torch.sin(phase + 3 * elapsed))
        with direct.DrawScope(window) as frame:
            deform.record(frame, [positions.view, offsets.view], [vertices.view])
            teapot.draw(frame, rotation_z(0.8 * elapsed))
    window.wait_idle()


if __name__ == "__main__":
    main()
