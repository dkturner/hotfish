# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Drop a simulated cloth onto a moving sphere or the C++ sample's walking rig."""

import argparse
from array import array
from itertools import chain
from math import cos, hypot, pi, sin
from pathlib import Path
from time import perf_counter

from hotfish import direct, linalg, pyscene, tensor, uint32

from cloth_collision import Collision, read_fields, sphere_field
from cloth_walk import Walk

CELLS = 40
DT = 1 / 480
MAX_SUBSTEPS = 24
EPSILON = 1e-6
RADIUS = 0.47


def make_grid(cells):
    stride = cells + 1
    positions = [(2 * x / cells - 1, 2 * y / cells - 1, 2)
                 for y in range(stride) for x in range(stride)]
    uv = [(x / cells, y / cells) for y in range(stride) for x in range(stride)]
    faces = []
    for y in range(cells):
        for x in range(cells):
            a = y * stride + x
            faces.extend(((a, a + 1, a + stride), (a + 1, a + stride + 1, a + stride)))
    return positions, uv, faces


def make_springs(cells):
    # Horizontal and vertical, diagonal, then two-vertex connections.
    connections = ((1, 0, 9000, 20), (0, 1, 9000, 20),
                   (1, 1, 4500, 8), (1, -1, 4500, 8),
                   (2, 0, 650, 4), (0, 2, 650, 4))
    edges, properties = [], []
    stride = cells + 1
    for y in range(stride):
        for x in range(stride):
            for dx, dy, stiffness, damping in connections:
                if 0 <= x + dx < stride and 0 <= y + dy < stride:
                    a, b = y * stride + x, (y + dy) * stride + x + dx
                    rest_length = 2 * hypot(dx, dy) / cells
                    edges.extend(((a, b), (b, a)))
                    properties.extend(((rest_length, stiffness, damping),) * 2)
    return edges, properties


def make_step(resources, vertex_count, spring_count):
    x = tensor.input("position", (vertex_count, 3))
    v = tensor.input("velocity", (vertex_count, 3))
    edges = tensor.input("springs", (spring_count, 2), dtype=uint32)
    spring = tensor.input("springProperties", (spring_count, 3))
    basis = tensor.input("basis", (3, 3))

    source, neighbor = edges[:, 0], edges[:, 1]
    displacement = x[neighbor] - x[source]
    length = tensor.norm(displacement, axis=1)
    direction = displacement / tensor.maximum(length[:, None], EPSILON)
    relative_speed = tensor.sum((v[neighbor] - v[source]) * direction, axis=1)
    force = (length - spring[:, 0]) * spring[:, 1] + relative_speed * spring[:, 2]
    acceleration = tensor.scatter_sum(source, direction * force[:, None], size=vertex_count)
    acceleration = acceleration - 9.81 * basis[2] - 1.5 * v

    predicted = x + DT * (v + DT * acceleration)
    return tensor.compile(resources, [x, v, edges, spring, basis], [predicted])


def unit_rows(values):
    return values / tensor.maximum(tensor.norm(values, axis=1)[:, None], EPSILON)


def make_face_normals(resources, vertex_count, face_count):
    x = tensor.input("position", (vertex_count, 3))
    faces = tensor.input("triangles", (face_count, 3), dtype=uint32)
    basis = tensor.input("basis", (3, 3))
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    u, v = b - a, c - a
    cross = ((u[:, 1, None] * v[:, 2, None] - u[:, 2, None] * v[:, 1, None]) * basis[0]
             + (u[:, 2, None] * v[:, 0, None] - u[:, 0, None] * v[:, 2, None]) * basis[1]
             + (u[:, 0, None] * v[:, 1, None] - u[:, 1, None] * v[:, 0, None]) * basis[2])
    return tensor.compile(resources, [x, faces, basis], [unit_rows(cross)])


def make_vertex_normals(resources, vertex_count, face_count):
    normals = tensor.input("faceNormals", (face_count, 3))
    corners = tensor.input("corners", (3 * face_count, 2), dtype=uint32)
    totals = tensor.scatter_sum(corners[:, 0], normals[corners[:, 1]], size=vertex_count)
    return tensor.compile(resources, [normals, corners], [unit_rows(totals)])


class Cloth:
    def __init__(self, window, positions, faces, cells):
        vertex_count, face_count = len(positions), len(faces)
        shape = (vertex_count, 3)
        flat_normals = [(0, 0, 1)] * vertex_count
        corners = [(vertex, face) for face, triangle in enumerate(faces) for vertex in triangle]
        edges, properties = make_springs(cells)

        def upload(rows, typecode="f"):
            dtype = uint32 if typecode == "I" else direct.DType.float32
            target = tensor.Tensor(window, (len(rows), len(rows[0])), dtype=dtype)
            target.view.buffer.setData(target.view.offset, array(typecode, chain.from_iterable(rows)))
            return target

        self.positions = upload(positions)
        self.velocities = upload([(0, 0, 0)] * vertex_count)
        self.predicted = tensor.Tensor(window, shape)
        self.normals = upload(flat_normals)
        self.edges = upload(edges, "I")
        self.properties = upload(properties)
        self.basis = upload([(1, 0, 0), (0, 1, 0), (0, 0, 1)])

        self.integrate = make_step(window, vertex_count, len(edges))

        triangles = upload(faces, "I")
        incidence = upload(corners, "I")
        face_vectors = tensor.Tensor(window, (face_count, 3))
        self.shade = tensor.Sequence()
        self.shade.append(make_face_normals(window, vertex_count, face_count),
                          [self.positions.view, triangles.view, self.basis.view], [face_vectors.view])
        self.shade.append(make_vertex_normals(window, vertex_count, face_count),
                          [face_vectors.view, incidence.view], [self.normals.view])

    def bind(self, builder, mesh):
        for attribute, data in (("position", self.positions.view), ("normal", self.normals.view)):
            builder.bindVertexBuffer(mesh, attribute, data.buffer, offset=data.offset, size=data.byteSize)

    def record(self, frame, collision, poses, *, floor_only=False):
        collision.prepare(frame.frameSlot(), poses, floor_only=floor_only)
        inputs = [self.positions.view, self.velocities.view, self.edges.view,
                  self.properties.view, self.basis.view]
        for step in range(1, len(poses)):
            self.integrate.record(frame, inputs, [self.predicted.view])
            collision.record(frame, step, DT)
        self.shade.record(frame)


def sphere_pose(seconds):
    center = linalg.Vec3f(0.23 * sin(2 * seconds), 0, 0.82)
    return [linalg.translation(center)]


def make_sphere(scene):
    rings, sides = 16, 32
    normals = [(0, 0, -1)]
    for ring in range(1, rings):
        latitude = pi * (ring / rings - 0.5)
        for side in range(sides):
            longitude = 2 * pi * side / sides
            normals.append((cos(latitude) * cos(longitude), cos(latitude) * sin(longitude), sin(latitude)))
    normals.append((0, 0, 1))

    faces = []
    for side in range(sides):
        following = (side + 1) % sides
        faces.append((0, 1 + following, 1 + side))
        for ring in range(rings - 2):
            a, b = 1 + ring * sides + side, 1 + ring * sides + following
            faces.extend(((a, b, a + sides), (b, b + sides, a + sides)))
        last = 1 + (rings - 2) * sides
        faces.append((last + side, last + following, len(normals) - 1))

    vertices = [tuple(RADIUS * value for value in normal) for normal in normals]
    mesh = scene.addTriangleMesh(vertices, faces, normals=normals, texcoords=[(0, 0)] * len(vertices))
    material = scene.addMaterial("pbr")
    material.setParam("baseColorFactor", (0.9, 0.34, 0.12, 1))
    return scene.addApply("Sphere").set(material).then(mesh)


def create_scene(window, stage, character_path, fields_path):
    scene = pyscene.Scene()
    positions, uv, faces = make_grid(CELLS)
    mesh = scene.addTriangleMesh(positions, faces, normals=[(0, 0, 1)] * len(positions), texcoords=uv)
    fabric = scene.addMaterial("wireframe")
    fabric.setParam("baseColorFactor", (0.2, 0.3, 0.9, 1))
    fabric_node = scene.addApply("Cloth").set(fabric).then(mesh)
    horizon = scene.addHorizon(scene.addMaterial("skybox"))

    builder = scene.addRenderer()
    background_id = builder.addDrawable(horizon)
    cloth_id = builder.addDrawable(fabric_node)
    obstacle_id = None
    if character_path is not None:
        obstacle_id = builder.addDrawable(scene.loadBlender(character_path))
    elif stage == "drape":
        obstacle_id = builder.addDrawable(make_sphere(scene))

    cloth = None
    if stage != "mesh":
        cloth = Cloth(window, positions, faces, CELLS)
        cloth.bind(builder, mesh)
    graph = builder.create(window)
    graph.camera((2.15, -3.35, 1.9), (0, 0, 0.9))
    orbit = pyscene.OrbitControl(graph, hypot(2.15, -3.35, 1))
    walk = None
    if character_path is not None:
        rigs = [graph.rig(obstacle_id, i) for i in range(graph.rigCount(obstacle_id))]
        if not rigs:
            raise RuntimeError("The Blender file does not contain the cloth sample's armature")
        fields = read_fields(fields_path, rigs[0])
        walk = Walk(window, rigs)
    elif cloth is not None:
        fields = [sphere_field(RADIUS)]
    collision = None
    if cloth is not None:
        collision = Collision(window, fields, faces, cloth.positions.view, cloth.velocities.view,
                              cloth.predicted.view, MAX_SUBSTEPS)
    obstacle = graph.drawable(obstacle_id) if obstacle_id is not None else None
    return cloth, collision, graph.drawable(background_id), graph.drawable(cloth_id), obstacle, walk, orbit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("mesh", "fall", "drape"), default="drape")
    parser.add_argument("--character", type=Path, help="Path to the C++ sample's Blender model")
    parser.add_argument("--fields", type=Path, help="Path to its baked collision grids")
    parser.add_argument("--frames", type=int, help="Render this many frames at a fixed 60 Hz before exiting")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.fields and not args.character:
        parser.error("--fields requires --character")
    if args.character and args.stage != "drape":
        parser.error("--character is available in the drape stage")
    fields_path = args.fields
    if args.character and fields_path is None:
        fields_path = args.character.with_name("basic-male-collision.sdf")

    window = direct.Window(title="Hotfish · Cloth", width=1200, height=750)
    cloth, collision, background, fabric, obstacle, walk, orbit = create_scene(
        window, args.stage, args.character, fields_path)
    sample_pose = walk.sample if walk is not None else sphere_pose

    last = perf_counter()
    remainder = 0.0
    ticks = 0
    shown = 0
    try:
        while not window.shouldClose() and (args.frames is None or shown < args.frames):
            window.pollEvents()
            orbit.update()
            with direct.DrawScope(window) as frame:
                now = perf_counter()
                elapsed = 1 / 60 if args.frames is not None else now - last
                last = now
                remainder = min(remainder + elapsed, MAX_SUBSTEPS * DT)
                steps = min(int(remainder / DT), MAX_SUBSTEPS)
                remainder -= steps * DT

                if steps and args.stage != "mesh":
                    poses = [sample_pose((ticks + step) * DT) for step in range(steps + 1)]
                    cloth.record(frame, collision, poses, floor_only=args.stage == "fall")
                    ticks += steps

                if walk is not None:
                    walk.record(frame, ticks * DT)
                background.draw(frame)
                if walk is not None:
                    obstacle.draw(frame)
                elif obstacle is not None:
                    transform = tuple(tuple(column) for column in sphere_pose(ticks * DT)[0])
                    obstacle.draw(frame, transform)
                fabric.draw(frame)
            shown += 1
    finally:
        window.waitIdle()


if __name__ == "__main__":
    main()
