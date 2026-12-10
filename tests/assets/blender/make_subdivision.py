# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate subdivision.blend and subdivision.txt, Blender's own evaluation of its subdivided meshes.

Run with Blender 5.3: blender -b --factory-startup --python make_subdivision.py

subdivision.txt lists each object's evaluated mesh as
    object NAME VERTICES POLYGONS CORNERS
then one "v x y z" line per vertex and one "c x y z u v" line per corner (its vertex position and UV),
all in object space.
"""

import os
from math import radians, sin

import bmesh
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene


def add_object(name, build, location):
    mesh = bpy.data.meshes.new(name)
    work = bmesh.new()
    build(work)
    work.to_mesh(mesh)
    work.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    scene.collection.objects.link(obj)
    return obj


def grid(work):
    # A bumpy open grid: interior, boundary, and corner vertices, with a UV seam down the middle.
    uv = work.loops.layers.uv.new("UVMap")
    rows = [[work.verts.new((x * 0.5, y * 0.5, 0.15 * sin(x * 1.7 + y))) for x in range(4)] for y in range(4)]
    for y in range(3):
        for x in range(3):
            face = work.faces.new((rows[y][x], rows[y][x + 1], rows[y + 1][x + 1], rows[y + 1][x]))
            shift = 0.5 if x >= 2 else 0.0
            for loop in face.loops:
                co = loop.vert.co
                loop[uv].uv = (co.x / 1.5 * 0.4 + shift, co.y / 1.5)


def mixed(work):
    # A closed shape with a triangle fan, an n-gon, and extraordinary vertices, unwrapped with seams.
    work.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cube(work, size=1.0, calc_uvs=True)
    work.faces.ensure_lookup_table()
    top = max(work.faces, key=lambda face: face.calc_center_median().z)
    bmesh.ops.poke(work, faces=[top], offset=0.2)
    side = [e for e in work.edges if all(abs(v.co.z) < 0.6 for v in e.verts)
            and abs(e.verts[0].co.x - e.verts[1].co.x) < 1e-6 and abs(e.verts[0].co.y - e.verts[1].co.y) < 1e-6]
    bmesh.ops.dissolve_edges(work, edges=side[:1], use_verts=False)
    for vert in work.verts:
        vert.co.x *= 1.3


def strip(work):
    # Two quads in a row: every boundary vertex is a corner or a boundary vertex.
    uv = work.loops.layers.uv.new("UVMap")
    verts = [work.verts.new((x * 0.5, y * 0.5, 0.1 * x * y)) for y in range(2) for x in range(3)]
    for x in range(2):
        face = work.faces.new((verts[x], verts[x + 1], verts[x + 4], verts[x + 3]))
        for loop in face.loops:
            loop[uv].uv = (loop.vert.co.x, loop.vert.co.y)


objects = [
    # name, build, location, levels, type, limit, uv smoothing, boundary smoothing
    ("Grid", grid, (0, 0, 0), 2, 'CATMULL_CLARK', True, 'PRESERVE_BOUNDARIES', 'ALL'),
    ("Mixed", mixed, (3, 0, 0), 1, 'CATMULL_CLARK', True, 'PRESERVE_BOUNDARIES', 'ALL'),
    ("Corners", strip, (0, 3, 0), 1, 'CATMULL_CLARK', False, 'NONE', 'PRESERVE_CORNERS'),
    ("Simple", mixed, (3, 3, 0), 1, 'SIMPLE', True, 'PRESERVE_BOUNDARIES', 'ALL'),
]
for name, build, location, levels, kind, limit, uv_smooth, boundary in objects:
    obj = add_object(name, build, location)
    modifier = obj.modifiers.new("Subdivision", 'SUBSURF')
    modifier.subdivision_type = kind
    modifier.levels = 0  # the viewport level; the loader follows the render level
    modifier.render_levels = levels
    modifier.use_limit_surface = limit
    modifier.uv_smooth = uv_smooth
    modifier.boundary_smooth = boundary

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "subdivision.blend"), compress=True)

# Evaluate at the render levels.
lines = []
for name, *_ in objects:
    obj = bpy.data.objects[name]
    modifier = obj.modifiers["Subdivision"]
    modifier.levels = modifier.render_levels
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    uvs = mesh.uv_layers.active.data if mesh.uv_layers else None
    lines.append(f"object {name} {len(mesh.vertices)} {len(mesh.polygons)} {len(mesh.loops)}")
    lines += [f"v {v.co.x:.6f} {v.co.y:.6f} {v.co.z:.6f}" for v in mesh.vertices]
    for loop in mesh.loops:
        co = mesh.vertices[loop.vertex_index].co
        u, v = uvs[loop.index].uv if uvs else (0.0, 0.0)
        lines.append(f"c {co.x:.6f} {co.y:.6f} {co.z:.6f} {u:.6f} {v:.6f}")
    obj.to_mesh_clear()
with open(os.path.join(HERE, "subdivision.txt"), "w") as out:
    out.write("\n".join(lines) + "\n")
print("WROTE", [line for line in lines if line.startswith("object")])
