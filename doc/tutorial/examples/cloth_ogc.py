# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Simulate cloth self-contact with Offset Geometric Contact and Vertex Block Descent.

Run with --stage fold for self-contact in a single sheet. The solver starts
from an intersection-free mesh, as required by OGC's displacement bounds.
Self-contact uses normal forces with a positive normal Hessian approximation.
The sphere and character use the original sample's obstacle collision shader.
"""

import argparse
from array import array
from itertools import chain
from math import cos, hypot, pi, sin
from pathlib import Path
from struct import Struct
from time import perf_counter

from hotfish import direct, pyscene, tensor, uint32

from cloth import DT as CHARACTER_DT
from cloth import (EPSILON, RADIUS, make_face_normals, make_grid, make_sphere,
                   make_springs, make_vertex_normals, sphere_pose)
from cloth_collision import Collision, read_fields, sphere_field
from cloth_walk import Walk

CELLS = 40
DT = 1 / 180
MAX_SUBSTEPS = 9
MAX_FRAME_TIME = MAX_SUBSTEPS * DT
ITERATIONS = 3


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

    # VBD §3.9 colors vertices connected by material forces. Each color reads a
    # snapshot and commits its updates together, including across self-contact.
    colors = []
    assigned = []
    for vertex, links in enumerate(springs):
        used = {assigned[neighbor] for neighbor, *_ in links if neighbor < vertex}
        color = next(i for i in range(len(colors) + 1) if i not in used)
        if color == len(colors):
            colors.append([])
        colors[color].append(vertex)
        assigned.append(color)

    degree = max(map(len, springs))
    for vertex, links in enumerate(springs):
        links.extend([(vertex, 0.0, 0.0, 0.0)] * (degree - len(links)))
    return springs, degree, colors


def make_elastic_blocks(resources, count, batch, degree, dt=DT):
    x = tensor.input("position", (count, 3))
    old = tensor.input("previousPosition", (count, 3))
    vertices = tensor.input("color", (batch,), dtype=uint32)
    neighbors_input = tensor.input("neighbors", (count, degree), dtype=uint32)
    material_input = tensor.input("springProperties", (count, degree, 3))
    basis = tensor.input("basis", (3, 3))
    neighbors, material = neighbors_input[vertices], material_input[vertices]

    separation = x[neighbors] - x[vertices][:, None, :]
    distance = tensor.norm(separation, axis=2)
    safe_distance = tensor.maximum(distance, EPSILON)
    normal = separation / safe_distance[:, :, None]
    old_separation = old[neighbors] - old[vertices][:, None, :]
    extension = tensor.sum((separation - old_separation) * normal, axis=2)

    rest, stiffness, damping = material[:, :, 0], material[:, :, 1], material[:, :, 2]
    # Multiply the local force and Hessian by dt². The inertial block then
    # becomes the identity for a unit vertex mass (VBD equations 7–9).
    stiffness = dt * dt * stiffness
    damping = dt * damping
    force = stiffness * (distance - rest) + damping * extension
    force = tensor.sum(force[:, :, None] * normal, axis=1)
    # Project the compressed spring's tangential curvature to zero.
    tangent = stiffness * tensor.maximum(0.0, 1.0 - rest / safe_distance)
    axial = stiffness + damping - tangent
    outer = normal[:, :, :, None] * normal[:, :, None, :]
    hessian = (tensor.sum(tangent, axis=1)[:, None, None] * basis
               + tensor.sum(axial[:, :, None, None] * outer, axis=1))
    return tensor.compile(resources, [x, old, vertices, neighbors_input, material_input, basis],
                          [force, hessian])


def cross_rows(u, v, basis):
    return ((u[:, 1, None] * v[:, 2, None] - u[:, 2, None] * v[:, 1, None]) * basis[0]
            + (u[:, 2, None] * v[:, 0, None] - u[:, 0, None] * v[:, 2, None]) * basis[1]
            + (u[:, 0, None] * v[:, 1, None] - u[:, 1, None] * v[:, 0, None]) * basis[2])


def make_block_step(resources, count, batch):
    x = tensor.input("position", (count, 3))
    target = tensor.input("inertia", (count, 3))
    color = tensor.input("color", (batch,), dtype=uint32)
    force = tensor.input("elasticForce", (batch, 3))
    hessian = tensor.input("elasticHessian", (batch, 3, 3))
    contacts = tensor.input("contactBlocks", (count, 4, 3))
    basis = tensor.input("basis", (3, 3))

    current = x[color]
    local = contacts[color]
    rhs = target[color] - current + force + local[:, 0]
    rows = [hessian[:, i] + local[:, i + 1] + basis[i] for i in range(3)]
    cofactors = [cross_rows(rows[(i + 1) % 3], rows[(i + 2) % 3], basis) for i in range(3)]
    determinant = tensor.sum(rows[0] * cofactors[0], axis=1)
    step = sum(tensor.sum(rhs * cofactor, axis=1)[:, None] * basis[i]
               for i, cofactor in enumerate(cofactors))
    return tensor.compile(resources, [x, target, color, force, hessian, contacts, basis],
                          [current + step / tensor.maximum(determinant[:, None], EPSILON)])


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


class SelfContact:
    RESET, LEAVES, PARENTS, VERTEX_FACET, EDGE_EDGE, COMMIT_COLOR, COMMIT_ALL = range(7)
    PUSH = Struct("<7I3f4I")

    def __init__(self, resources, rest, faces, state, radius, *, dt=DT):
        vertex_count, face_count = len(rest), len(faces)
        data, edge_offset, vertex_offset, edge_count = contact_topology(rest, faces)
        self.leaves = tuple(1 << (count - 1).bit_length() for count in (face_count, edge_count))
        self.params = (vertex_count, face_count, edge_count, *self.leaves, edge_offset, vertex_offset,
                       radius, 2.5 * radius, dt * dt)
        source = Path(__file__).with_suffix(".comp").read_text(encoding="utf-8")
        shader = direct.Shader.compile(source, direct.ShaderType.COMPUTE)
        self.pipeline = resources.add_compute_pipeline(shader, binding_count=8, push_constant_bytes=self.PUSH.size)

        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.WRITABLE
        self.hierarchy = resources.allocate_buffer(2 * sum(self.leaves) * 32, usage)
        self.distances = resources.allocate_buffer(4 * vertex_count, usage)
        self.topology = upload(resources, (len(data),), data, "I")
        self.blocks = tensor.Tensor(resources, (vertex_count, 4, 3))
        self.reference = tensor.Tensor(resources, (vertex_count, 3))
        read, write, read_write = direct.ComputeAccess.READ, direct.ComputeAccess.WRITE, direct.ComputeAccess.READ_WRITE
        bind = direct.ComputeBinding
        topology = self.topology.view.buffer
        state, reference, blocks = state.view.buffer, self.reference.view.buffer, self.blocks.view.buffer
        unused = bind(topology, read)
        self.reset = [bind(state, read), unused, unused, bind(blocks, write),
                      bind(self.distances, write), bind(reference, write), unused, unused]
        self.reset_bounds = [*self.reset]
        self.reset_bounds[3] = unused
        self.refit = [bind(state, read), unused, bind(self.hierarchy, read_write), unused,
                      unused, unused, unused, unused]
        self.query = [bind(state, read), unused, bind(self.hierarchy, read), bind(blocks, read_write),
                      bind(self.distances, read_write), unused, unused, unused]
        self.query_bounds = [*self.query]
        self.query_bounds[3] = unused
        self.commit_bindings = [bind(state, write), unused, unused, unused,
                                bind(self.distances, read), bind(reference, read)]

    def dispatch(self, frame, bindings, mode, count, *, edge_tree=False, bounds_only=False):
        constants = self.PUSH.pack(*self.params, mode, count, edge_tree, bounds_only)
        frame.dispatch(self.pipeline, bindings, groups=((count + 63) // 64, 1, 1), push_constants=constants)

    def detect(self, frame, *, bounds_only=False):
        vertices, _, edges = self.params[:3]
        reset = self.reset_bounds if bounds_only else self.reset
        query = self.query_bounds if bounds_only else self.query
        self.dispatch(frame, reset, self.RESET, vertices, bounds_only=bounds_only)
        for edge_tree, count in enumerate(self.leaves):
            self.dispatch(frame, self.refit, self.LEAVES, count, edge_tree=edge_tree)
            while count > 64:
                count //= 64
                self.dispatch(frame, self.refit, self.PARENTS, count, edge_tree=edge_tree)
        self.dispatch(frame, query, self.VERTEX_FACET, vertices, bounds_only=bounds_only)
        self.dispatch(frame, query, self.EDGE_EDGE, edges, bounds_only=bounds_only)

    def commit(self, frame, candidate, count, color=None):
        mode = self.COMMIT_ALL if color is None else self.COMMIT_COLOR
        bind, read = direct.ComputeBinding, direct.ComputeAccess.READ
        indices = self.topology.view.buffer if color is None else color.view.buffer
        bindings = [*self.commit_bindings, bind(indices, read), bind(candidate.view.buffer, read)]
        self.dispatch(frame, bindings, mode, count)


class Cloth:
    def __init__(self, resources, rest, positions, velocities, faces, cells, *, character=False):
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
        self.contact = SelfContact(resources, rest, faces, self.state, radius=min(0.03, 0.9 / cells), dt=dt)

        basis = upload(resources, (3, 3), (1, 0, 0, 0, 1, 0, 0, 0, 1))
        springs, degree, colors = spring_data(cells)
        batch = max(map(len, colors))
        neighbors = upload(resources, (count, degree), (link[0] for links in springs for link in links), "I")
        material = upload(resources, (count, degree, 3),
                          (value for links in springs for _, *properties in links for value in properties))
        force = tensor.Tensor(resources, (batch, 3))
        hessian = tensor.Tensor(resources, (batch, 3, 3))
        self.candidate = tensor.Tensor(resources, (batch, 3))
        elastic = make_elastic_blocks(resources, count, batch, degree, dt)
        block_step = make_block_step(resources, count, batch)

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
        self.finish = tensor.Sequence()
        self.finish.append(tensor.compile(resources, [x, projected, corrected_velocity, pre_projection, result],
                                           [velocity]),
                           [self.positions.view, self.obstacle_positions.view, self.obstacle_velocities.view,
                            self.contact.reference.view, self.state.view], [next_velocity.view])
        self.finish.append(tensor.compile(resources, [x, v], [x, v]),
                           [self.state.view, next_velocity.view], [self.positions.view, self.velocities.view])

        self.sweep = []
        for group in colors:
            size = len(group)
            vertices = upload(resources, (batch,), group + [group[0]] * (batch - size), "I")
            sequence = tensor.Sequence()
            sequence.append(elastic, [self.state.view, self.positions.view, vertices.view,
                                      neighbors.view, material.view, basis.view], [force.view, hessian.view])
            sequence.append(block_step, [self.state.view, self.inertia.view, vertices.view, force.view,
                                         hessian.view, self.contact.blocks.view, basis.view], [self.candidate.view])
            self.sweep.append((sequence, size, vertices))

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

    def set_obstacles(self, resources, fields, faces):
        self.collision = Collision(resources, fields, faces, self.obstacle_positions.view,
                                   self.obstacle_velocities.view, self.state.view, self.max_substeps)

    def record(self, frame, poses, *, floor_only=False):
        self.collision.prepare(frame.frame_slot(), poses, floor_only=floor_only)
        for step in range(1, len(poses)):
            self.initialize.record(frame)
            for _ in range(self.iterations):
                # Refresh the OGC contact blocks and conservative reference at
                # every sweep. Within the sweep, spring blocks are Gauss–Seidel
                # by color and contact force/Hessian blocks are lagged.
                self.contact.detect(frame)
                for solve, size, vertices in self.sweep:
                    solve.record(frame)
                    self.contact.commit(frame, self.candidate, size, vertices)

            # An external obstacle correction is also a cloth displacement.
            # Bound it against the latest sheet so it cannot bypass self-contact.
            self.contact.detect(frame, bounds_only=True)
            self.collision.record(frame, step, self.dt)
            self.contact.commit(frame, self.obstacle_positions, self.count)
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


def create_scene(window, stage, character_path, fields_path, cells):
    scene = pyscene.Scene()
    rest, uv, faces = make_grid(cells)
    positions, velocities = (make_fold(rest) if stage == "fold"
                             else (rest, [(0, 0, 0)] * len(rest)))
    mesh = scene.add_triangle_mesh(positions, faces, normals=[(0, 0, 1)] * len(positions), texcoords=uv)
    fabric = scene.add_material("wireframe")
    fabric.set_param("baseColorFactor", (0.2, 0.3, 0.9, 1))
    fabric_node = scene.add_apply("Cloth").set(fabric).then(mesh)
    horizon = scene.add_horizon(scene.add_material("skybox"))

    builder = scene.add_renderer()
    background_id = builder.add_drawable(horizon)
    cloth_id = builder.add_drawable(fabric_node)
    obstacle_id = None
    if character_path is not None:
        obstacle_id = builder.add_drawable(scene.load_blender(character_path))
    elif stage == "drape":
        obstacle_id = builder.add_drawable(make_sphere(scene))

    cloth = None
    if stage != "mesh":
        cloth = Cloth(window, rest, positions, velocities, faces, cells, character=character_path is not None)
        cloth.bind(builder, mesh)
    graph = builder.create(window)
    graph.camera((2.15, -3.35, 1.9), (0, 0, 0.9))
    orbit = pyscene.OrbitControl(graph, hypot(2.15, -3.35, 1))
    walk = None
    if character_path is not None:
        rigs = [graph.rig(obstacle_id, i) for i in range(graph.rig_count(obstacle_id))]
        if not rigs:
            raise RuntimeError("The Blender file does not contain the cloth sample's armature")
        fields = read_fields(fields_path, rigs[0])
        walk = Walk(window, rigs)
    elif cloth is not None:
        fields = [sphere_field(RADIUS)]
    if cloth is not None:
        cloth.set_obstacles(window, fields, faces)
    obstacle = graph.drawable(obstacle_id) if obstacle_id is not None else None
    return cloth, graph.drawable(background_id), graph.drawable(cloth_id), obstacle, walk, orbit


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--stage", choices=("mesh", "fall", "drape", "fold"), default="drape",
                        help="Use fold to bring two parts of the same sheet into contact")
    parser.add_argument("--cells", type=int, default=CELLS, help="Grid resolution per side (default: %(default)s)")
    parser.add_argument("--character", type=Path, help="Path to the C++ sample's Blender model")
    parser.add_argument("--fields", type=Path, help="Path to its baked collision grids")
    parser.add_argument("--frames", type=int, help="Render this many frames at a fixed 60 Hz before exiting")
    args = parser.parse_args()
    if args.cells < 2:
        parser.error("--cells must be at least 2")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.fields and not args.character:
        parser.error("--fields requires --character")
    if args.character and args.stage != "drape":
        parser.error("--character is available in the drape stage")
    fields_path = args.fields
    if args.character and fields_path is None:
        fields_path = args.character.with_name("basic-male-collision.sdf")

    window = direct.Window(title="Hotfish · Cloth OGC", width=1200, height=750)
    cloth, background, fabric, obstacle, walk, orbit = create_scene(
        window, args.stage, args.character, fields_path, args.cells)
    sample_pose = walk.sample if walk is not None else sphere_pose
    dt = cloth.dt if cloth is not None else DT
    max_substeps = cloth.max_substeps if cloth is not None else 0

    last = perf_counter()
    remainder = 0.0
    ticks = 0
    shown = 0
    try:
        while not window.should_close() and (args.frames is None or shown < args.frames):
            window.poll_events()
            orbit.update()
            with direct.DrawScope(window) as frame:
                now = perf_counter()
                elapsed = 1 / 60 if args.frames is not None else now - last
                last = now
                remainder = min(remainder + elapsed, max_substeps * dt)
                steps = min(int(remainder / dt), max_substeps)
                remainder -= steps * dt

                if steps and cloth is not None:
                    poses = [sample_pose((ticks + step) * dt) for step in range(steps + 1)]
                    cloth.record(frame, poses, floor_only=args.stage in ("fall", "fold"))
                    ticks += steps

                if walk is not None:
                    walk.record(frame, ticks * dt)
                background.draw(frame)
                if walk is not None:
                    obstacle.draw(frame)
                elif obstacle is not None:
                    transform = tuple(tuple(column) for column in sphere_pose(ticks * dt)[0])
                    obstacle.draw(frame, transform)
                fabric.draw(frame)
            shown += 1
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
