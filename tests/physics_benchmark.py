# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Measure headless frame submission and completion for eight pre-recorded AVBD steps."""

from statistics import median
from struct import iter_unpack
from time import perf_counter

from hotfish import direct, geom, physics


def measure(device, label, model, batch=1):
    world = model.compile(device, batch_size=batch, solver=physics.AVBD(iterations=8))
    times = []
    warmup_until = perf_counter() + 1.5
    while len(times) < 15:
        world.reset()
        frame = device.draw_context()
        for _ in range(8):
            world.record(frame, 1 / 240)
        start = perf_counter()
        frame.submit().wait()
        if start >= warmup_until:
            times.append((perf_counter() - start) * 1e6 / 8)
    stats = world.collision_stats_tensor.view
    if any(overflow or rollback for _, _, overflow, rollback in
           iter_unpack("=4I", stats.buffer.get_data(stats.offset, stats.byte_size))):
        raise RuntimeError("timed physics step overflowed")
    print(f"{label}, batch={batch}: {median(times):.1f} us/step", flush=True)


if __name__ == "__main__":
    device = direct.Device(graphics=True)
    rigid = physics.Model()
    rigid.add_static(physics.Plane())
    for level in range(3):
        for stack in range(24):
            rigid.add_rigid(physics.Sphere(.1), mass=.5, position=(stack * .5, 0, .098 + level * .198))
    measure(device, "24 three-sphere stacks", rigid)
    measure(device, "24 three-sphere stacks", rigid, 8)

    soft = physics.Model()
    side = 16
    vertices = [(x * .025, y * .025, .25) for y in range(side) for x in range(side)]
    triangles = []
    for y in range(side - 1):
        for x in range(side - 1):
            a = y * side + x
            triangles.extend(((a, a + 1, a + side + 1), (a, a + side + 1, a + side)))
    shell = soft.add_shell(geom.TriangleMesh(vertices, triangles), thickness=.005)
    soft.pin_vertices(shell, [0, side - 1])
    measure(device, "pinned 16x16 shell", soft)
