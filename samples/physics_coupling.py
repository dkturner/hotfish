# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Drop a dynamic rigid box onto a pinned elastic shell in a headless Vulkan world."""

import argparse
from math import hypot
from struct import unpack

from hotfish import direct, geom, physics


def patch(cells=8):
    stride = cells + 1
    points = [(x / cells - .5, y / cells - .5, 0) for y in range(stride) for x in range(stride)]
    faces = []
    for y in range(cells):
        for x in range(cells):
            a = y * stride + x
            faces.extend(((a, a + 1, a + stride + 1), (a, a + stride + 1, a + stride)))
    corners = [0, cells, stride * cells, stride * stride - 1]
    return geom.TriangleMesh(points, faces), corners


def read(view):
    data = view.buffer.get_data(view.offset, view.byte_size)
    return unpack(f"={len(data) // 4}f", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf", action="store_true", help="Use a voxel SDF for the rigid collider")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch size must be positive")

    device = direct.Device(validation=args.validation)
    model = physics.Model(gravity=(0, 0, 0))
    mesh, corners = patch()
    cloth = model.add_shell(mesh, physics.ElasticMaterial(young_modulus=700000), thickness=.002)
    model.pin_vertices(cloth, corners)
    size, mass = (.31, .24, .18), .25
    start = (.12, .07, .24)
    if args.sdf:
        proxy = geom.PolygonMesh.cuboid(*size)
        field = geom.SignedDistanceField.from_mesh(proxy, voxel_size=.025, padding=.06)
        box = model.add_rigid(physics.SDFCollider(field, margin=.005),
                              mass_properties=physics.MassProperties.from_mesh(proxy, mass), position=start)
    else:
        box = model.add_rigid(physics.Box(size), mass=mass, position=start)

    world = model.compile(device, solver=physics.AVBD(iterations=8), batch_size=args.batch_size)
    for instance in range(world.batch_size):
        world.set_rigid_state(box, physics.Pose(start), linear_velocity=(0, 0, -1.5), instance=instance)
    for _ in range(args.steps):
        world.step(1 / 240)
    pose = read(world.pose(box))
    xyz = read(world.positions(cloth))
    print(f"Box position (m)  {tuple(round(x, 5) for x in pose[:3])}")
    print(f"Box rotation (quaternion vector magnitude)  {hypot(*pose[3:6]):.5f}")
    print(f"Lowest cloth vertex (m)  {min(xyz[2::3]):.5f}")


if __name__ == "__main__":
    main()
