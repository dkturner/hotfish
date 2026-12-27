# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Simulate cloth self-contact with Offset Geometric Contact and Vertex Block Descent.

Run with --stage fold for self-contact in a single sheet. The solver starts
from an intersection-free mesh, as required by OGC's displacement bounds.
Self-contact uses normal forces and regularized Coulomb friction.
Use --self-friction 0 for frictionless self-contact.
Floor contact can stick; use --floor-friction to adjust its grip.
The sphere and character use the original sample's obstacle collision shader.
"""

import argparse
from array import array
from itertools import chain
from math import cos, hypot, isfinite, pi, sin
from pathlib import Path
from struct import Struct
from time import perf_counter

from hotfish import direct, pyscene, tensor, uint32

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


def morton_order(positions, primitive):
    # The rest sheet is in [-1, 1]². A fixed Morton order keeps nearby primitives
    # in the same BVH subtree, which is refitted as the sheet moves.
    coordinates = [int(256 * (1 + sum(positions[v][axis] for v in primitive) / len(primitive)))
                   for axis in range(2)]
    return sum((value >> bit & 1) << (2 * bit + axis)
               for axis, value in enumerate(coordinates) for bit in range(10))


def contact_topology(rest, faces):
    faces = sorted(faces, key=lambda face: morton_order(rest, face))
    opposites = {}
    edge_owner = {}
    vertex_owner = [0xFFFFFFFF] * len(rest)
    face_edges = []
    for face_id, face in enumerate(faces):
        sides = []
        for a, b, c in (face, face[1:] + face[:1], face[2:] + face[:2]):
            key = (min(a, b), max(a, b))
            sides.append(key)
            opposites.setdefault(key, []).append(c)
            edge_owner.setdefault(key, face_id)
            vertex_owner[a] = min(vertex_owner[a], face_id)
        face_edges.append(sides)

    edges = sorted(opposites, key=lambda edge: morton_order(rest, edge))
    edge_ids = {edge: i for i, edge in enumerate(edges)}
    links = [[] for _ in rest]
    topology = array("I")
    for face, sides in zip(faces, face_edges):
        topology.extend((*face, *(edge_ids[side] for side in sides)))
    edge_offset = len(topology)
    for i, edge in enumerate(edges):
        a, b = edge
        across = opposites[edge]
        topology.extend((a, b, across[0], across[1] if len(across) == 2 else 0xFFFFFFFF, edge_owner[edge]))
        links[a].append(i)
        links[b].append(i)
    vertex_offset = len(topology)
    topology.extend([0] * (len(rest) + 1))
    for vertex, (owner, incident) in enumerate(zip(vertex_owner, links)):
        topology[vertex_offset + vertex] = len(topology)
        topology.extend((owner, *incident))
    topology[vertex_offset + len(rest)] = len(topology)
    return topology, edge_offset, vertex_offset, len(edges)


def compile_ogc_shader(*, color_sweep=False):
    source = Path(__file__).with_suffix(".comp").read_text(encoding="utf-8")
    if color_sweep:
        version, _, body = source.partition("\n")
        source = version + "\n#define VBD_COLOR_SWEEP\n" + body
    return direct.Shader.compile(source, direct.ShaderType.COMPUTE)


class SelfContact:
    SEED, REFIT, QUERY, COMMIT, CHECK = range(5)
    PUSH = Struct("<7I5f5I")

    def __init__(self, resources, rest, faces, state, radius, *, dt=DT,
                 previous=None, friction=SELF_FRICTION, cache_capacity=64):
        if not isfinite(friction) or friction < 0:
            raise ValueError("self-friction must be finite and nonnegative")
        if cache_capacity < 0:
            raise ValueError("candidate capacity must be nonnegative")
        vertex_count, face_count = len(rest), len(faces)
        data, edge_offset, vertex_offset, edge_count = contact_topology(rest, faces)
        self.leaves = tuple(1 << (count - 1).bit_length() for count in (face_count, edge_count))
        self.refit_levels = []
        level = self.leaves
        while max(level) > 64:
            level = tuple(count // 64 if count > 64 else 0 for count in level)
            self.refit_levels.append(level)
        self.params = (vertex_count, face_count, edge_count, *self.leaves, edge_offset, vertex_offset,
                       radius, 2.5 * radius, dt * dt, friction, dt * SLIP_SPEED)
        self.pipeline = resources.add_compute_pipeline(compile_ogc_shader(), binding_count=9,
                                                       push_constant_bytes=self.PUSH.size)

        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.WRITABLE
        self.hierarchy = resources.allocate_buffer(2 * sum(self.leaves) * 32, usage)
        self.distances = resources.allocate_buffer(4 * vertex_count, usage)
        self.topology = upload(resources, (len(data),), data, "I")
        # Bound the optional cache independently of the mesh size. Oversized meshes use the BVH.
        words = 2 + 3 * vertex_count + (vertex_count + edge_count) * (1 + cache_capacity)
        self.capacity = cache_capacity if words * 4 <= 32 * 1024**2 else 0
        self.cache = resources.allocate_buffer(4 * words if self.capacity else 8, usage)
        self.cache.set_data(0, array("I", [0, 0]))
        self.blocks = tensor.Tensor(resources, (vertex_count, 3, 3))
        self.reference = tensor.Tensor(resources, (vertex_count, 3))
        read, write, read_write = direct.ComputeAccess.READ, direct.ComputeAccess.WRITE, direct.ComputeAccess.READ_WRITE
        bind = direct.ComputeBinding
        topology = self.topology.view.buffer
        previous = previous.view.buffer if previous is not None else state.view.buffer
        state, reference, blocks = state.view.buffer, self.reference.view.buffer, self.blocks.view.buffer
        unused = bind(topology, read)
        self.unused = unused
        self.seed = [bind(state, read), bind(topology, read), bind(self.hierarchy, write), bind(blocks, write),
                     bind(self.distances, write), bind(reference, write), unused, unused]
        self.seed_bounds = [*self.seed]
        self.seed_bounds[3] = unused
        self.refit = [unused, unused, bind(self.hierarchy, read_write), unused,
                      unused, unused, unused, unused]
        self.query = [bind(state, read), unused, bind(self.hierarchy, read), bind(blocks, read_write),
                      bind(self.distances, read_write), unused, unused, bind(previous, read)]
        self.query_bounds = [*self.query]
        self.query_bounds[3] = unused
        self.query_bounds[7] = unused
        self.commit_bindings = [bind(state, write), unused, unused, unused,
                                bind(self.distances, read), bind(reference, read)]

        self.cache_read = bind(self.cache, read)
        self.cache_write = bind(self.cache, read_write)
        self.full = tensor.Sequence()
        self.append_detection(self.full.append_dispatch)

    def dispatch(self, record, bindings, mode, first_count, second_count=0, *, bounds_mode=0, capacity=0):
        constants = self.PUSH.pack(*self.params, mode, first_count, second_count, capacity, bounds_mode)
        groups = (first_count + 63) // 64 + (second_count + 63) // 64
        if mode == self.SEED:
            groups += (self.params[0] + 63) // 64
        width = min(groups, 65535)
        record(self.pipeline, bindings, groups=(width, (groups + width - 1) // width, 1),
               push_constants=constants)

    def append_detection(self, record, *, bounds_only=False, updates=None):
        vertices, _, edges = self.params[:3]
        mode = int(bounds_only)
        seed = self.seed_bounds if bounds_only else self.seed
        query = self.query_bounds if bounds_only else self.query
        if updates is not None:
            mode = 2
            candidates = direct.ComputeBinding(updates.view.buffer, direct.ComputeAccess.READ)
            seed = [*self.seed_bounds[:6], candidates, self.unused]
            query = [*self.query_bounds[:6], candidates, self.unused]
        capacity = self.capacity if mode == 0 else 0
        if capacity:
            check = [seed[0], *([self.unused] * 7), self.cache_write]
            self.dispatch(record, check, self.CHECK, 1, capacity=capacity)
        cache = self.cache_write if capacity else self.unused
        self.dispatch(record, [*seed, cache], self.SEED, *self.leaves, bounds_mode=mode, capacity=capacity)
        for level in self.refit_levels:
            self.dispatch(record, [*self.refit, self.cache_read if capacity else self.unused],
                          self.REFIT, *level, capacity=capacity)
        self.dispatch(record, [*query, cache], self.QUERY, vertices, edges, bounds_mode=mode, capacity=capacity)

    def detect(self, frame, *, bounds_only=False, updates=None):
        if bounds_only or updates is not None:
            self.append_detection(frame.dispatch, bounds_only=bounds_only, updates=updates)
        else:
            self.full.record(frame)

    def append_commit(self, record, candidate, count):
        updates = direct.ComputeBinding(candidate.view.buffer, direct.ComputeAccess.READ)
        self.dispatch(record, [*self.commit_bindings, updates, self.unused, self.unused], self.COMMIT, count)

    def commit(self, frame, candidate, count):
        self.append_commit(frame.dispatch, candidate, count)


class ColorSweep:
    PUSH = Struct("<3I2f")

    def __init__(self, resources, state, previous, inertia, neighbors, material, contact, colors, *, dt, floor_friction):
        self.pipeline = resources.add_compute_pipeline(compile_ogc_shader(color_sweep=True), binding_count=9,
                                                       push_constant_bytes=self.PUSH.size)
        read, read_write = direct.ComputeAccess.READ, direct.ComputeAccess.READ_WRITE
        bind = direct.ComputeBinding
        inputs = (previous, inertia, neighbors, material, contact.blocks, contact.reference)
        count = sum(map(len, colors))
        indices = upload(resources, (count,), chain.from_iterable(colors), "I")
        self.bindings = [bind(state.view.buffer, read_write), *(bind(t.view.buffer, read) for t in inputs),
                         bind(contact.distances, read), bind(indices.view.buffer, read)]
        degree = neighbors.view.shape[1]
        self.passes = []
        offset = 0
        for group in colors:
            count = len(group)
            self.passes.append(((count + 63) // 64, self.PUSH.pack(count, degree, offset, dt, floor_friction)))
            offset += count
        self.sequence = tensor.Sequence()
        self.append(self.sequence)

    def append(self, sequence):
        for groups, constants in self.passes:
            sequence.append_dispatch(self.pipeline, self.bindings, groups=(groups, 1, 1), push_constants=constants)

    def record(self, frame):
        self.sequence.record(frame)


class Cloth:
    def __init__(self, resources, rest, positions, velocities, faces, cells, *, character=False,
                 self_friction=SELF_FRICTION, floor_friction=FLOOR_FRICTION):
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
        self.contact = SelfContact(resources, rest, faces, self.state, radius=min(0.03, 0.9 / cells), dt=dt,
                                   previous=self.positions, friction=self_friction)

        basis = upload(resources, (3, 3), (1, 0, 0, 0, 1, 0, 0, 0, 1))
        springs, degree, colors = spring_data(cells)
        neighbors = upload(resources, (count, degree), (link[0] for links in springs for link in links), "I")
        material = upload(resources, (count, degree, 3),
                          (value for links in springs for _, *properties in links for value in properties))
        self.sweep = ColorSweep(resources, self.state, self.positions, self.inertia, neighbors, material, self.contact,
                                colors, dt=dt, floor_friction=floor_friction)

        self.solve = tensor.Sequence()
        self.contact.append_detection(self.solve.append_dispatch)
        self.sweep.append(self.solve)
        self.project = tensor.Sequence()
        self.contact.append_detection(self.project.append_dispatch, updates=self.obstacle_positions)
        self.contact.append_commit(self.project.append_dispatch, self.obstacle_positions, count)

        x = tensor.input("position", shape)
        v = tensor.input("velocity", shape)
        projected = tensor.input("obstaclePosition", shape)
        corrected_velocity = tensor.input("obstacleVelocity", shape)
        pre_projection = tensor.input("preProjection", shape)
        result = tensor.input("result", shape)
        axes = tensor.input("basis", (3, 3))
        target = x + dt * ((1 - 1.5 * dt) * v - 9.81 * dt * axes[2])
        self.initialize = tensor.Sequence()
        # Use the old positions as the feasible initializer and keep the
        # untruncated inertial target for the implicit solve (OGC §4.3.2).
        self.initialize.append(tensor.compile(resources, [x, v, axes], [target, x, x]),
                               [self.positions.view, self.velocities.view, basis.view],
                               [self.inertia.view, self.state.view, self.obstacle_positions.view])

        # Preserve the sample's SDF velocity response in proportion to the
        # obstacle projection that fits within the self-contact bound.
        requested = tensor.norm(projected - pre_projection, axis=1)
        remaining = tensor.norm(result - projected, axis=1)
        fraction = tensor.maximum(0.0, 1.0 - remaining / tensor.maximum(requested, EPSILON))
        velocity = (pre_projection - x) / dt
        velocity = velocity + fraction[:, None] * (corrected_velocity - velocity)
        next_velocity = tensor.Tensor(resources, shape)
        publish = tensor.compile(resources, [x, v], [x, v])
        result_views = [self.positions.view, self.velocities.view]
        next_views = [self.state.view, next_velocity.view]
        self.finish = tensor.Sequence()
        self.finish.append(tensor.compile(resources, [x, projected, corrected_velocity, pre_projection, result],
                                           [velocity]),
                           [self.positions.view, self.obstacle_positions.view, self.obstacle_velocities.view,
                            self.contact.reference.view, self.state.view], [next_velocity.view])
        self.finish.append(publish, next_views, result_views)
        self.finish_floor = tensor.Sequence()
        self.finish_floor.append(tensor.compile(resources, [x, result], [(result - x) / dt]),
                                 [self.positions.view, self.state.view], [next_velocity.view])
        self.finish_floor.append(publish, next_views, result_views)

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
        if not floor_only:
            self.collision.prepare(frame.frame_slot(), poses)
        for step in range(1, len(poses)):
            self.initialize.record(frame)
            # Every iteration re-evaluates exact distances and contact blocks before the five colors.
            self.solve.record(frame, self.iterations)

            if floor_only:
                # The VBD blocks already handle floor contact. Only an external
                # SDF projection needs a fresh displacement bound.
                self.finish_floor.record(frame)
                continue

            # An external obstacle correction is also a cloth displacement.
            # Bound it against the latest sheet so it cannot bypass self-contact.
            self.collision.record(frame, step, self.dt)
            self.project.record(frame)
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
                 floor_friction=FLOOR_FRICTION):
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
                      self_friction=self_friction, floor_friction=floor_friction)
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
    cloth, background, fabric, obstacle, walk, orbit, preview = create_scene(
        window, args.stage, args.character, fields_path, args.cells, voxel_size=args.voxel_size,
        clearance=args.clearance, show_colliders=args.show_colliders, self_friction=args.self_friction,
        floor_friction=args.floor_friction)
    dt = cloth.dt if cloth is not None else DT
    sample_pose = walk.fixed_step_sampler(dt) if walk is not None else lambda tick: sphere_pose(tick * dt)
    max_substeps = cloth.max_substeps if cloth is not None else 0

    last = perf_counter()
    remainder = 0.0
    ticks = 0
    shown = 0
    try:
        while not window.should_close() and (args.frames is None or shown < args.frames):
            window.poll_events()
            orbit.update()
            if preview is not None:
                preview.update()
            with direct.DrawScope(window) as frame:
                now = perf_counter()
                elapsed = 1 / 60 if args.frames is not None else now - last
                last = now
                remainder = min(remainder + elapsed, max_substeps * dt)
                steps = min(int(remainder / dt), max_substeps)
                remainder -= steps * dt

                if steps and cloth is not None:
                    poses = [sample_pose(ticks + step) for step in range(steps + 1)]
                    cloth.record(frame, poses, floor_only=args.stage in ("fall", "fold"))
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
