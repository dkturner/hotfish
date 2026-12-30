# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Bake the cloth sample fields with Blender.

blender -b samples/basic-male-cc.blend --python-exit-code 1 --python samples/bake_cloth_sdf.py -- samples/basic-male-collision.sdf
"""

import math
import struct
import sys
import tempfile
from array import array
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


VOXEL_SIZE = 0.012
PADDING = 0.065
REGIONS = {
    "Head": {"Head", "Neck1", "Neck"},
    "Spine1": {"Spine", "Spine1", "LeftShoulder", "RightShoulder"},
    "Hips": {"Hips", "LowerBack", "LHipJoint", "RHipJoint"},
    "LeftHand": {"LeftHand", "LThumb", "LeftFingerBase", "LeftHandFinger1"},
    "RightHand": {"RightHand", "RThumb", "RightFingerBase", "RightHandFinger1"},
    **{side + part: {side + part} for side in ("Left", "Right")
       for part in ("Arm", "ForeArm", "UpLeg", "Leg", "Foot")},
}
RAYS = [Vector(direction).normalized() for direction in
        ((.371, .829, .419), (-.617, .251, -.745), (.839, -.505, .203))]


def closed_surface(obj, *, hull_points=None):
    mesh = bmesh.new()
    try:
        if hull_points is not None:
            for point in hull_points:
                mesh.verts.new(point)
            bmesh.ops.convex_hull(mesh, input=list(mesh.verts), use_existing_faces=False)
        else:
            # Close the skin and clothing in the bake copy.
            mesh.from_mesh(obj.data)
            bmesh.ops.remove_doubles(mesh, verts=list(mesh.verts), dist=0.00005)
            bmesh.ops.holes_fill(mesh, edges=[e for e in mesh.edges if e.is_boundary], sides=0)
        if any(not edge.is_manifold for edge in mesh.edges):
            raise ValueError(f"{obj.name} could not be closed for a signed-distance bake")
        mesh.verts.index_update()
        vertices = [obj.matrix_world @ v.co for v in mesh.verts]
        faces = [[loop.vert.index for loop in tri] for tri in mesh.calc_loop_triangles()]
        return BVHTree.FromPolygons(vertices, faces, all_triangles=True)
    finally:
        mesh.free()


def inside_surface(tree, point, ray):
    origin = point
    inside = False
    while True:
        hit, _, _, _ = tree.ray_cast(origin, ray)
        if hit is None:
            return inside
        inside = not inside
        origin = hit + 0.00001 * ray


def signed_distance(tree, point):
    _, _, _, distance = tree.find_nearest(point)
    # A ray grazing a vertex can miss a crossing or count it twice. Break
    # disagreements with a third ray so a single miss cannot flip the sign.
    a = inside_surface(tree, point, RAYS[0])
    b = inside_surface(tree, point, RAYS[1])
    inside = a if a == b else inside_surface(tree, point, RAYS[2])
    return -distance if inside else distance


def weighted_points(obj, groups):
    indices = {g.index for g in obj.vertex_groups if g.name in groups}
    return (vertex.co for vertex in obj.data.vertices
            if sum(weight.weight for weight in vertex.groups if weight.group in indices) >= 0.35)


def bake_region(joint_world, groups, objects, surfaces):
    world_to_joint = joint_world.inverted()
    points = []
    for obj in objects:
        to_joint = world_to_joint @ obj.matrix_world
        points.extend(to_joint @ point for point in weighted_points(obj, groups))
    origin = Vector([min(p[axis] for p in points) - PADDING for axis in range(3)])
    size = [1 + math.ceil((max(p[axis] for p in points) + PADDING - origin[axis]) / VOXEL_SIZE)
            for axis in range(3)]
    values = array("f")
    # Sample the shared exterior field over each overlapping window. Cropping
    # the grid leaves distance gradients pointing to the mesh, not a cut plane.
    for z in range(size[2]):
        for y in range(size[1]):
            for x in range(size[0]):
                point = joint_world @ (origin + VOXEL_SIZE * Vector((x, y, z)))
                values.append(min(signed_distance(surface, point) - skin for surface, skin in surfaces))
    if sys.byteorder != "little":
        values.byteswap()
    return origin, size, values


def main(output):
    human = bpy.data.objects["Human"]
    objects = [bpy.data.objects[name] for name in ("Body", "Shirt", "Jeans")]
    surfaces = [(closed_surface(obj), 0.0) for obj in objects]
    hair = bpy.data.objects["Hair"]
    # Enclose the open hair mesh with a closed crown.
    surfaces.append((closed_surface(hair, hull_points=(v.co for v in hair.data.vertices)), 0.0))
    objects.append(hair)
    body = bpy.data.objects["Body"]
    # The fingers are thinner than the spacing of the falling sheet's contact
    # samples. Enclose each hand so the cloth can slide over the fingers as a unit.
    hand_surfaces = {name: (closed_surface(body, hull_points=weighted_points(body, REGIONS[name])), 0.014)
                     for name in ("LeftHand", "RightHand")}
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / output.name
        with temporary.open("wb") as stream:
            stream.write(struct.pack("<8sI", b"HFCLSDF1", len(REGIONS)))
            for name, groups in REGIONS.items():
                joint_world = human.matrix_world @ human.data.bones[name].matrix_local
                region_surfaces = surfaces + [hand_surfaces[name]] if name in hand_surfaces else surfaces
                origin, size, values = bake_region(joint_world, groups, objects, region_surfaces)
                print(f"{name}: {size}, {len(values)} voxels", flush=True)
                encoded = name.encode("utf8")
                stream.write(struct.pack("<I", len(encoded)))
                stream.write(encoded)
                stream.write(struct.pack("<3If3f", *size, VOXEL_SIZE, *origin))
                values.tofile(stream)
        temporary.replace(output)


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))
