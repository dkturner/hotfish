# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate translucent.blend: surfaces that let what is behind them show through.

Run with Blender 5.3: blender -b --factory-startup --python make_translucent.py

Each object is a 2 x 2 plane facing +Z, with its own material named after it.
    Screen   Blended, at the origin: a packed 4 x 4 magenta placeholder image, "RT | Screen", feeds base
             color, emission and alpha, standing in for a render target that a program draws
    Monitor  The same nodes as Screen, with its own placeholder image, "RT | Monitor"
    Glass    Blended, with a constant alpha of 0.25
    Frosted  Dithered, with a constant alpha of 0.5
    Panel    Blended, but opaque: alpha is 1 and unlinked
"""

import os
import tempfile

import bmesh
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene


def plane(name, x, method, alpha=1.0):
    mesh = bpy.data.meshes.new(name)
    work = bmesh.new()
    uv = work.loops.layers.uv.new("UVMap")
    bmesh.ops.create_grid(work, x_segments=1, y_segments=1, size=1, calc_uvs=True)
    work.to_mesh(mesh)
    work.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (x, 0, 0)
    scene.collection.objects.link(obj)
    result = bpy.data.materials.new(name)
    result.surface_render_method = method
    obj.data.materials.append(result)
    bsdf = result.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Alpha"].default_value = alpha
    return result.node_tree.nodes, result.node_tree.links, bsdf




def screen(name, x):
    nodes, links, bsdf = plane(name, x, "BLENDED")
    # Pack the placeholder as a PNG file, as artists do with an image they paint or save.
    generated = bpy.data.images.new("Generated", 4, 4, alpha=True)
    generated.generated_color = (1, 0, 1, 1)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "placeholder.png")
        generated.save(filepath=path)
        placeholder = bpy.data.images.load(path)
        placeholder.name = "RT | " + name
        placeholder.pack()
        placeholder.filepath_raw = "//placeholder.png"
    bpy.data.images.remove(generated)
    image = nodes.new("ShaderNodeTexImage")
    image.name = "GAME_DATA_TEXTURE"
    image.image = placeholder
    links.new(image.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(image.outputs["Color"], bsdf.inputs["Emission Color"])
    links.new(image.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Emission Strength"].default_value = 1


screen("Screen", 0)
screen("Monitor", 12)

plane("Glass", 3, "BLENDED", alpha=.25)
plane("Frosted", 6, "DITHERED", alpha=.5)
plane("Panel", 9, "BLENDED")

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "translucent.blend"), relative_remap=True)
