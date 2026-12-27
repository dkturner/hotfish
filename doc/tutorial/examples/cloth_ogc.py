# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Simulate cloth self-contact with Offset Geometric Contact and Vertex Block Descent.

Run with --stage fold for self-contact in a single sheet. The solver starts
from an intersection-free mesh, as required by OGC's displacement bounds.
Self-contact uses normal forces and regularized Coulomb friction.
Use --self-friction 0 for frictionless self-contact.
Floor contact can stick; use --floor-friction to adjust its grip.
The sphere and character use the shared moving SDF projection.
"""

import argparse
from array import array
from itertools import chain
from math import cos, hypot, isfinite, pi, sin
from pathlib import Path
from time import perf_counter

from hotfish import direct, physics, pyscene, tensor, uint32

from cloth import DT as CHARACTER_DT
from cloth import (EPSILON, build_drawables, make_background, make_face_normals, make_grid, make_sphere,
                   make_springs, make_vertex_normals, sphere_pose)
from cloth_collision import (DEFAULT_CLEARANCE, DEFAULT_VOXEL_SIZE, ColliderPreview, Collision,
                             add_collider_options, bake_character_fields, collider_path, read_fields)
from cloth_walk import Walk

CELLS = 40
DT = 1 / 180
MAX_SUBSTEPS = 9
MAX_FRAME_TIME = MAX_SUBSTEPS * DT
ITERATIONS = 3
SELF_FRICTION = 0.65
SLIP_SPEED = 0.02  # Smooth the friction force over 2 cm/s of relative slip.
FLOOR_FRICTION = 0.8


def upload(resources, shape, values, typecode="f"):
    dtype = uint32 if typecode == "I" else direct.DType.float32
    target = tensor.Tensor(resources, shape, dtype=dtype)
    target.view.buffer.set_data(0, array(typecode, values))
    return target


def spring_data(cells):
    edges, properties = make_springs(cells)
    springs = [[] for _ in range((cells + 1) ** 2)]
    for (source, neighbor), material in zip(edges, properties):
        springs[source].append((neighbor, *material))

    # For this regular spring stencil, dx + 2*dy is nonzero modulo five for
    # every axial, diagonal and two-vertex spring. VBD can sweep five colors.
    stride = cells + 1
    colors = [[] for _ in range(5)]
    for vertex in range(len(springs)):
        y, x = divmod(vertex, stride)
        colors[(x + 2 * y) % len(colors)].append(vertex)

    degree = max(map(len, springs))
    for vertex, links in enumerate(springs):
        links.extend([(vertex, 0.0, 0.0, 0.0)] * (degree - len(links)))
    return springs, degree, [group for group in colors if group]


class Cloth:
    def __init__(self, resources, rest, positions, velocities, faces, cells, *, character=False,
                 self_friction=SELF_FRICTION, floor_friction=FLOOR_FRICTION, dat=None):
        count, face_count = len(positions), len(faces)
        self.count = count
        # Use the original character sample's pose rate to reduce obstacle
        # motion between SDF projections and keep each correction small.
        dt = CHARACTER_DT if character else DT
        self.dt = dt
        self.max_substeps = round(MAX_FRAME_TIME / dt)
        self.iterations = 2 if character else ITERATIONS
        shape = (count, 3)
        self.positions = upload(resources, shape, chain.from_iterable(positions))
        self.velocities = upload(resources, shape, chain.from_iterable(velocities))
        self.state = tensor.Tensor(resources, shape)
        self.inertia = tensor.Tensor(resources, shape)
        self.obstacle_positions = tensor.Tensor(resources, shape)
        self.obstacle_velocities = tensor.Tensor(resources, shape)
        surface = physics.Surface(resources, rest, faces)
        self.contact = surface.index(self.state, radius=min(0.03, 0.9 / cells), floor=DEFAULT_CLEARANCE)
        barrier = physics.NormalBarrier(stiffness=20000)
        friction = physics.Coulomb(self_friction, SLIP_SPEED)

        basis = upload(resources, (3, 3), (1, 0, 0, 0, 1, 0, 0, 0, 1))
        springs, degree, colors = spring_data(cells)
        neighbors = upload(resources, (count, degree), (link[0] for links in springs for link in links), "I")
        material = upload(resources, (count, degree, 3),
                          (value for links in springs for _, *properties in links for value in properties))
        # The inline limiter can update in place. DAT needs the proposed motion
        # of both primitives, so finish all colors in scratch before truncation.
        trial = self.state if dat is None else tensor.Tensor(resources, shape)
        sweep = physics.spring_sweep(
            resources, trial, self.positions, self.inertia, neighbors, material, tensor.Coloring(colors, count),
            blocks=self.contact.blocks, dt=dt,
            reference=self.contact.reference if dat is None else None,
            squared_distances=self.contact.squared_distances if dat is None else None,
            floor=DEFAULT_CLEARANCE, floor_friction=floor_friction)

        graph = tensor.StreamGraph(resources)
        x, v = graph.input(self.positions), graph.input(self.velocities)
        target = x + dt * ((1 - 1.5 * dt) * v - 9.81 * dt * graph.input(basis)[2])
        # Start from feasible positions while retaining the unconstrained target (OGC §4.3.2).
        graph.output(target, self.inertia)
        graph.output(x, self.state)
        with graph.repeat(self.iterations) as iteration:
            iteration.stage(self.contact.contacts(self.positions, dt, barrier, friction))
            if dat is not None:
                iteration.output(iteration.input(self.state), trial)
            iteration.stage(sweep)
            if dat is not None:
                iteration.stage(self.contact.truncate(trial, dat))
        self.solve = graph.compile()

        # Only the moving-obstacle pass needs a copy of the old positions.
        graph = tensor.StreamGraph(resources)
        graph.stage(self.solve)
        graph.output(graph.input(self.positions), self.obstacle_positions)
        self.before_projection = graph.compile()

        # An external obstacle correction is also a cloth displacement.
        graph = tensor.StreamGraph(resources)
        if dat is None:
            graph.stage(self.contact.bounds(self.obstacle_positions))
            graph.stage(self.contact.commit(self.obstacle_positions))
        else:
            graph.stage(self.contact.truncate(self.obstacle_positions, dat))
        x, v = graph.state(self.positions), graph.state(self.velocities)
        result = graph.input(self.state)
        projected = graph.input(self.obstacle_positions)
        corrected_velocity = graph.input(self.obstacle_velocities)
        pre_projection = graph.input(self.contact.reference)
        # Preserve the sample's SDF velocity response in proportion to the
        # obstacle projection that fits within the self-contact bound.
        requested = tensor.norm(projected - pre_projection, axis=1)
        remaining = tensor.norm(result - projected, axis=1)
        fraction = tensor.maximum(0.0, 1.0 - remaining / tensor.maximum(requested, EPSILON))
        velocity = (pre_projection - x.value) / dt
        velocity = velocity + fraction[:, None] * (corrected_velocity - velocity)
        v.update(velocity)
        x.update(result)
        self.finish = graph.compile()

        graph = tensor.StreamGraph(resources)
        graph.stage(self.solve)
        x, v = graph.state(self.positions), graph.state(self.velocities)
        result = graph.input(self.state)
        v.update((result - x.value) / dt)
        x.update(result)
        self.floor_step = graph.compile()

        self.normals = tensor.Tensor(resources, shape)
        triangles = upload(resources, (face_count, 3), chain.from_iterable(faces), "I")
        incidence = upload(resources, (3 * face_count, 2),
                           (i for face, triangle in enumerate(faces) for vertex in triangle for i in (vertex, face)),
                           "I")
        face_vectors = tensor.Tensor(resources, (face_count, 3))
        self.shade = tensor.Sequence()
        self.shade.append(make_face_normals(resources, count, face_count),
                          [self.positions.view, triangles.view, basis.view], [face_vectors.view])
        self.shade.append(make_vertex_normals(resources, count, face_count),
                          [face_vectors.view, incidence.view], [self.normals.view])
        # Initialize the normals even before the first simulation tick.
        self.shade.run(resources)

    def bind(self, builder, mesh):
        builder.bind_vertex_buffer(mesh, "position", self.positions.view)
        builder.bind_vertex_buffer(mesh, "normal", self.normals.view)

    def set_obstacles(self, resources, fields, faces, clearance=DEFAULT_CLEARANCE):
        self.collision = Collision(resources, fields, faces, self.obstacle_positions.view,
                                   self.obstacle_velocities.view, self.state.view, self.max_substeps, clearance)

    def record(self, frame, poses, *, floor_only=False):
        if floor_only:
            self.floor_step.record(frame, len(poses) - 1)
        else:
            self.collision.prepare(frame.frame_slot(), poses)
            for step in range(1, len(poses)):
                self.before_projection.record(frame)
                self.collision.record(frame, step, self.dt)
                self.finish.record(frame)
        self.shade.record(frame)


def make_fold(rest):
    # Bend the middle into a half-circle so opposing parts of the same sheet
    # approach each other with no initial intersection or deliberate overlap.
    radius = 0.13
    half_arc = 0.5 * pi * radius
    positions, velocities = [], []
    for x, y, _ in rest:
        angle = max(-0.5 * pi, min(0.5 * pi, y / radius))
        depth = radius * cos(angle) - max(0.0, abs(y) - half_arc) + 0.32
        positions.append((x, depth, 0.87 + radius * sin(angle)))
        velocities.append((0, 0, -2.0 * sin(angle)))
    return positions, velocities


def create_scene(window, stage, character_path, fields_path, cells, *, voxel_size=DEFAULT_VOXEL_SIZE,
                 clearance=DEFAULT_CLEARANCE, show_colliders=False, self_friction=SELF_FRICTION,
                 floor_friction=FLOOR_FRICTION, dat=None):
    scene = pyscene.Scene()
    rest, uv, faces = make_grid(cells)
    positions, velocities = (make_fold(rest) if stage == "fold"
                             else (rest, [(0, 0, 0)] * len(rest)))
    mesh = scene.add_triangle_mesh(positions, faces, normals=[(0, 0, 1)] * len(positions), texcoords=uv)
    fabric = scene.add_material("wireframe")
    fabric.set_param("baseColorFactor", (0.2, 0.3, 0.9, 1))
    fabric_node = scene.add_apply("Cloth").set(fabric).then(mesh)
    background = make_background(scene)

    obstacle_node = None
    fields = []
    if character_path is not None:
        obstacle_node = scene.load_blender(character_path)
    elif stage == "drape":
        obstacle_node, sphere_field = make_sphere(scene, voxel_size)
        fields = [sphere_field]

    cloth = None
    if stage != "mesh":
        cloth = Cloth(window, rest, positions, velocities, faces, cells, character=character_path is not None,
                      self_friction=self_friction, floor_friction=floor_friction, dat=dat)
    builder, background_id, cloth_id, obstacle_id = build_drawables(
        scene, background, fabric_node, obstacle_node, cloth, mesh)
    graph = builder.create(window)
    walk = None
    if character_path is not None:
        rigs = [graph.rig(obstacle_id, i) for i in range(graph.rig_count(obstacle_id))]
        if not rigs:
            raise RuntimeError("The Blender file does not contain the cloth sample's armature")
        walk = Walk(window, rigs)
        fields = (read_fields(fields_path, rigs[0]) if fields_path is not None
                  else bake_character_fields(obstacle_node, walk, voxel_size))
    preview = None
    if cloth is not None:
        cloth.set_obstacles(window, fields, faces, clearance)
        if obstacle_id is not None and show_colliders:
            builder, background_id, cloth_id, obstacle_id = build_drawables(
                scene, background, fabric_node, obstacle_node, cloth, mesh)
            preview = ColliderPreview(window, scene, builder, cloth.collision)
            graph = builder.create(window)
            preview.attach(graph)
            if walk is not None:
                walk.rigs = [graph.rig(obstacle_id, i) for i in range(graph.rig_count(obstacle_id))]
    graph.camera((2.15, -3.35, 1.9), (0, 0, 0.9))
    orbit = pyscene.OrbitControl(graph, hypot(2.15, -3.35, 1))
    obstacle = graph.drawable(obstacle_id) if obstacle_id is not None else None
    return cloth, graph.drawable(background_id), graph.drawable(cloth_id), obstacle, walk, orbit, preview


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--stage", choices=("mesh", "fall", "drape", "fold"), default="drape",
                        help="Use fold to bring two parts of the same sheet into contact")
    parser.add_argument("--cells", type=int, default=CELLS, help="Grid resolution per side (default: %(default)s)")
    parser.add_argument("--self-friction", type=float, default=SELF_FRICTION,
                        help="Cloth-on-cloth Coulomb friction coefficient (default: %(default)s)")
    parser.add_argument("--floor-friction", type=float, default=FLOOR_FRICTION,
                        help="Static and sliding friction against the floor (default: %(default)s)")
    parser.add_argument("--character", type=Path, help="Path to the C++ sample's Blender model")
    add_collider_options(parser)
    parser.add_argument("--frames", type=int, help="Render this many frames at a fixed 60 Hz before exiting")
    args = parser.parse_args()
    if args.cells < 2:
        parser.error("--cells must be at least 2")
    if not isfinite(args.self_friction) or args.self_friction < 0:
        parser.error("--self-friction must be finite and nonnegative")
    if not isfinite(args.floor_friction) or args.floor_friction < 0:
        parser.error("--floor-friction must be finite and nonnegative")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.character and args.stage != "drape":
        parser.error("--character is available in the drape stage")
    fields_path = collider_path(parser, args)

    window = direct.Window(title="Hotfish · Cloth OGC", width=1200, height=750)
    scene = create_scene(
        window, args.stage, args.character, fields_path, args.cells, voxel_size=args.voxel_size,
        clearance=args.clearance, show_colliders=args.show_colliders, self_friction=args.self_friction,
        floor_friction=args.floor_friction)
    animate(window, scene, args.stage, args.frames)


def animate(window, scene, stage, frames):
    cloth, background, fabric, obstacle, walk, orbit, preview = scene
    dt = cloth.dt if cloth is not None else DT
    sample_pose = walk.fixed_step_sampler(dt) if walk is not None else lambda tick: sphere_pose(tick * dt)
    max_substeps = cloth.max_substeps if cloth is not None else 0

    last = perf_counter()
    remainder = 0.0
    ticks = 0
    shown = 0
    try:
        while not window.should_close() and (frames is None or shown < frames):
            window.poll_events()
            orbit.update()
            if preview is not None:
                preview.update()
            with direct.DrawScope(window) as frame:
                now = perf_counter()
                elapsed = 1 / 60 if frames is not None else now - last
                last = now
                remainder = min(remainder + elapsed, max_substeps * dt)
                steps = min(int(remainder / dt), max_substeps)
                remainder -= steps * dt

                if steps and cloth is not None:
                    poses = [sample_pose(ticks + step) for step in range(steps + 1)]
                    cloth.record(frame, poses, floor_only=stage in ("fall", "fold"))
                    ticks += steps

                if walk is not None:
                    walk.record(frame, ticks * dt)
                background.draw(frame)
                if walk is not None:
                    obstacle.draw(frame)
                elif obstacle is not None:
                    transform = tuple(tuple(column) for column in sample_pose(ticks)[0])
                    obstacle.draw(frame, transform)
                if preview is not None and preview.visible:
                    preview.draw(frame, sample_pose(ticks))
                fabric.draw(frame)
            shown += 1
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
