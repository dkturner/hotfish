# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Measure dense and sparse particle queries and swept impacts, excluding graph compilation."""

from statistics import median
from time import perf_counter

from hotfish import direct, physics, tensor


def latency(run, prepare=lambda: None):
    samples = []
    for _ in range(19):
        prepare()
        start = perf_counter()
        run()
        samples.append((perf_counter() - start) * 1e6)
    return median(samples[4:])


def particles(device, count, bodies, export_pairs, capacity=None):
    model = physics.Model(gravity=(0, 0, 0))
    for i in range(bodies):
        model.add_rigid(physics.Sphere(.2), mass=1, position=(i * .5, 0, 0))
    points = [(i % bodies * .5, .205, .0001 * (i % 128)) for i in range(count)]
    fluid = physics.Particles(device, points, mass=.01, radius=.01)
    graph = tensor.StreamGraph(device)

    def force(hit):
        return (100 * tensor.maximum(.01 - hit.gap, 0))[:, :, None] * hit.normal

    buffers, outputs = [], []
    if capacity is None:
        hit = model.particle_contacts(model.initial_state(), graph.input(fluid.positions), .01, radius=fluid.radius)
        outputs.extend(hit.couple(force(hit)))
    else:
        query = physics.ParticleRigidQuery(graph, fluid, model, model.initial_state(), .01, capacity=capacity)
        indices, hit, overflow = query.read()
        buffers = [tensor.Tensor(device, s) for s in [(count, 3), (bodies, 1, 3), (bodies, 1, 3)]]
        query.couple(force, out=buffers)
    if export_pairs:
        outputs.extend([hit.distance, hit.gap, hit.active, hit.normal, hit.point, hit.velocity, hit.arm])
        if capacity is not None:
            outputs.extend([indices, overflow])
    for field in outputs:
        result = tensor.Tensor(device, field.shape, dtype=field.dtype)
        graph.output(field, result)
        buffers.append(result)
    program = graph.compile()
    us = latency(lambda: program.run(device))
    size = sum(buffer.view.byte_size for buffer in buffers)
    candidates, overflowed = count * bodies, False
    if capacity is not None:
        stats = tensor.StreamGraph(device)
        counts = tensor.Tensor(device, (bodies,), dtype=query.counts.view.dtype, host_visible=True)
        stats.output(stats.input(query.counts), counts)
        stats.compile().run(device)
        lengths = memoryview(counts.view.buffer.get_data()).cast("I")
        candidates, overflowed = sum(lengths), max(lengths) > capacity
    print(f"{count} particles x {bodies} bodies, export_pairs={export_pairs}, capacity={capacity}, overflow={overflowed}: "
          f"{us:.1f} us, {candidates:,} candidates, {size:,} output bytes, "
          f"{program.writable_bytes-size:,} temporary bytes", flush=True)


def impact(device, continuous):
    model = physics.Model(gravity=(0, 0, 0))
    model.add_static(physics.Box((1, 1, .04)))
    body = model.add_rigid(physics.Sphere(.05), mass=1)
    world = model.compile(device, physics.AVBD(continuous=continuous))
    def launch():
        world.set_rigid_state(body, physics.Pose((0, 0, .4)), (0, 0, -80))

    us = latency(lambda: world.step(.01), launch)
    print(f"Sphere crossing slab, continuous={continuous}: {us:.1f} us", flush=True)


if __name__ == "__main__":
    device = direct.Device()
    print(device.adapter.name, flush=True)
    for enabled in (False, True):
        impact(device, enabled)
    for bodies in (1, 4, 16):
        for export in (False, True):
            particles(device, 4096, bodies, export)
            if bodies > 1:
                particles(device, 4096, bodies, export, 4096//bodies)
    particles(device, 4096, 16, False, 128)  # forced overflow
