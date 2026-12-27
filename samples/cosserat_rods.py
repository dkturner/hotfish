# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Pull an overhand knot tight using Stable Cosserat Rods and planar DAT.

Drag to orbit. Use --headless for a fixed-rate numerical run.
"""

import argparse
from array import array
from itertools import accumulate
from math import cos, dist, hypot, isfinite, pi, sin
from time import perf_counter

from hotfish import direct, physics, pyscene, tensor

DT = 1 / 120
SEGMENTS = 80
RADIUS = .032


def constant(graph, values):
    t = tensor.Tensor(graph.device, (len(values),))
    t.view.buffer.set_data(0, array("f", values))
    return graph.input(t)


def knot():
    """Cut one loop of a trefoil, add two handles and sample by arc length."""
    curve = []
    for i in range(-400, 401):
        t = 2.36 * i / 400
        curve.append((.22 * (sin(t) + 2*sin(2*t)), .10 * sin(3*t), .22 * (2*cos(2*t) - cos(t))))
    x, y, z = curve[-1]
    for i in range(1, 101):
        u = i / 100
        tip = (x - .76*u*u - .04*u, y * (1-u)**2, z + .35*u*(2-u))
        curve.append(tip)
        curve.insert(0, (-tip[0], -tip[1], tip[2]))
    lengths = list(accumulate((dist(a, b) for a, b in zip(curve, curve[1:])), initial=0.))
    points = []
    j = 0
    for i in range(SEGMENTS + 1):
        d = lengths[-1] * (i / SEGMENTS)
        while lengths[j + 1] < d:
            j += 1
        t = (d - lengths[j]) / (lengths[j + 1] - lengths[j])
        points.append(tuple(a + t*(b-a) for a, b in zip(curve[j], curve[j+1])))
    return points


def simulation(device):
    points = knot()
    lengths = [dist(a, b) for a, b in zip(points, points[1:])]
    rest = [(x, 0, 0) for x in accumulate(lengths, initial=0.)]
    rods = physics.Rods(device, rest, pinned=[0, SEGMENTS], stretch=140, bend=.012, density=.10)
    rods.set_pose(points)
    contact = rods.index(2.15 * RADIUS)
    barrier = physics.NormalBarrier(3000)
    friction = physics.Coulomb(.28, .02)
    shape = (len(points), 3)
    previous, velocity, target, trial = (tensor.Tensor(device, shape) for _ in range(4))
    velocity.view.buffer.set_data(0, bytes(12 * len(points)))
    clock = tensor.Tensor(device, (1,))
    clock.view.buffer.set_data(0, bytes(4))

    graph = tensor.StreamGraph(device)
    x = graph.input(rods.positions)
    graph.output(x, previous)
    time = graph.input(clock) + DT
    # Move only the handles. Start the solve from the limited inertial
    # prediction so that rigid translation needs no solver iterations.
    pull = .65 * (1 - tensor.cos(1.5 * time))
    handles = constant(graph, [1] + [0]*(SEGMENTS-1) + [-1])[:, None]
    grip_x, _, grip_z = points[0]
    ends = handles * (grip_x + pull) * constant(graph, [1, 0, 0])
    ends += tensor.abs(handles) * constant(graph, [0, 0, grip_z])
    # Reduced gravity keeps the knot in view as the grips move together.
    free = x + DT * (.993 * graph.input(velocity) + DT * constant(graph, [0, 0, -1.5]))
    graph.output(ends + (1 - tensor.abs(handles)) * free, target)
    graph.output(time, clock)
    graph.stage(contact.truncate(target))
    with graph.repeat(5) as step:
        step.stage(contact.contacts(previous, DT, barrier, friction))
        step.output(step.input(rods.positions), trial)
        step.stage(rods.position_sweep(target, DT, trial=trial, blocks=contact.blocks))
        step.stage(contact.truncate(trial))
        step.stage(rods.orientation_sweep())
    graph.output((x - graph.input(previous)) / DT, velocity)
    return rods, graph.compile(), lengths


def headless(frames):
    device = direct.Device(graphics=True)
    rods, solve, lengths = simulation(device)
    for _ in range(frames):
        solve.run(device, 2)
    graph = tensor.StreamGraph(device)
    positions = tensor.Tensor(device, (SEGMENTS + 1, 3), host_visible=True)
    frames_out = tensor.Tensor(device, (SEGMENTS, 4), host_visible=True)
    graph.output(graph.input(rods.positions), positions)
    graph.output(graph.input(rods.orientations), frames_out)
    graph.compile().run(device)
    xyz = memoryview(positions.view.buffer.get_data()).cast("f")
    q = memoryview(frames_out.view.buffer.get_data()).cast("f")
    if not all(map(isfinite, xyz)) or not all(abs(hypot(*q[i:i+4]) - 1) < 1e-4 for i in range(0, len(q), 4)):
        raise ArithmeticError("invalid rod state")
    strain = max(abs(dist(xyz[i:i+3], xyz[i+3:i+6]) / length - 1)
                 for i, length in zip(range(0, len(xyz), 3), lengths))
    print(f"{frames} frames · grip span {xyz[0]-xyz[-3]:.3f} m · maximum axial strain {strain:.2%}")


def tube(device, rods, sides, radius=RADIUS):
    """Sweep a ring along the rod using the two transverse material directors."""
    segments = len(rods.edges)
    graph = tensor.StreamGraph(device)
    q = graph.input(rods.orientations)
    x, y, z, w = (q[:, i] for i in range(4))
    u = tensor.stack([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)])
    v = tensor.stack([2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)])

    def average(axis):
        a = tensor.materialize(axis)
        return tensor.materialize(tensor.concat([a[0, None, :], a]) + tensor.concat([a, a[segments - 1, None, :]]))

    angles = [2*pi*j/sides for j in range(sides + 1)]
    radial = (average(u)[:, None, :] * constant(graph, [cos(a) for a in angles])[None, :, None]
              + average(v)[:, None, :] * constant(graph, [sin(a) for a in angles])[None, :, None])
    radial = tensor.materialize(radial.reshape(-1, 3))
    normal = radial / tensor.maximum(tensor.norm(radial, axis=1)[:, None], 1e-8)
    shape = ((segments + 1)*(sides + 1), 3)
    positions, normals = (tensor.Tensor(device, shape) for _ in range(2))
    graph.output(normal, normals)
    rings = graph.input(normals).reshape(segments + 1, sides + 1, 3)
    graph.output((graph.input(rods.positions)[:, None, :] + radius * rings).reshape(-1, 3), positions)
    return positions, normals, graph.compile()


def braid(scene):
    # A longitudinal tracer follows twist. The two dark end bands mark the grips.
    width, height = 64, 1024
    pixels = bytearray()
    for i in range(height):
        for j in range(width):
            stripe = j % 32
            rgb = (243, 91, 20)
            if stripe < 9:
                rgb = (22, 45, 69) if stripe < 2 or stripe > 6 else (255, 239, 180)
            if min(i, height-1-i) < 24:
                rgb = (22, 45, 69)
            weave = .85 + .15*cos((j + (i if j//4 % 2 else -i))*pi/4)
            pixels.extend(int(channel * weave) for channel in rgb)
    return scene.add_texture(scene.add_resource(f"P6\n{width} {height}\n255\n".encode() + pixels))


def rope_mesh(scene, device, rods, radius=RADIUS, sides=16):
    """Build a textured tube and return its dynamic position and normal buffers."""
    segments = len(rods.edges)
    positions, normals, update = tube(device, rods, sides, radius)
    uv = [(j/sides, i/segments) for i in range(segments + 1) for j in range(sides + 1)]
    faces = []
    for i in range(segments):
        for j in range(sides):
            a = i*(sides+1) + j
            b = a + sides + 1
            faces.extend([(a, a+1, b), (b, a+1, b+1)])
    end = segments*(sides+1)
    for j in range(1, sides-1):
        faces.extend([(0, j+1, j), (end, end+j, end+j+1)])
    mesh = scene.add_triangle_mesh([(0, 0, 0)] * len(uv), faces, normals=[(0, 0, 1)] * len(uv), texcoords=uv)
    material = scene.add_material("pbr").set_param("metallicFactor", 0.).set_param("roughnessFactor", .62)
    material.set_param("baseColorFactor", (1, 1, 1, 1))
    material.bind_texture("baseColorTexture", braid(scene))
    return mesh, material, positions, normals, update


def create_scene(device, rods):
    scene = pyscene.Scene()
    mesh, material, positions, normals, update = rope_mesh(scene, device, rods)
    background = scene.add_parallel()
    background.add(scene.add_horizon(scene.add_material("skybox").set_param("groundZ", -3.0)))
    background.add(scene.add_light("Key", color=(1., .95, .85), intensity=3.5, direction=(.35, .45, -.82)))
    background.add(scene.add_light("Fill", intensity=1.4, direction=(-.5, .8, .3)))
    builder = scene.add_renderer()
    background_id = builder.add_drawable(background)
    rope = builder.add_drawable(scene.add_apply("Rope").set(material).then(mesh))
    builder.bind_vertex_buffer(mesh, "position", positions.view)
    builder.bind_vertex_buffer(mesh, "normal", normals.view)
    renderer = builder.create(device)
    renderer.camera((0, -4.4, -1.15), (0, 0, -.65))
    orbit = pyscene.OrbitControl(renderer, hypot(4.4, .5))
    return renderer.drawable(background_id), renderer.drawable(rope), orbit, update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, help="Run this many frames at 60 Hz")
    parser.add_argument("--headless", action="store_true", help="Run without a window and report axial strain")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("expected a positive frame count")
    if args.headless:
        headless(args.frames or 120)
        return

    window = direct.Window(title="Hotfish · Cosserat rods", width=1200, height=750)
    rods, solve, _ = simulation(window)
    background, rope, orbit, update = create_scene(window, rods)
    shown = 0
    last = perf_counter()
    remainder = 0.
    try:
        while not window.should_close() and (args.frames is None or shown < args.frames):
            window.poll_events()
            orbit.update()
            now = perf_counter()
            elapsed = 1 / 60 if args.frames else now - last
            last = now
            remainder = min(remainder + elapsed, 6 * DT)
            steps = int(remainder / DT)
            remainder -= steps * DT
            with direct.DrawScope(window) as frame:
                if steps:
                    solve.record(frame, steps)
                if steps or not shown:
                    update.record(frame)
                background.draw(frame)
                rope.draw(frame)
            shown += 1
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
