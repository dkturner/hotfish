# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Regenerate tangents.blend with Blender 5.3 in background mode."""
from pathlib import Path

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene

# A flat poncho pattern, split at the centre seam. Leave the neck open.
mesh = bpy.data.meshes.new("Poncho")
points = [(x, y, 0) for y in (-1, .6, 1) for x in (-1, -.2, 0, .2, 1)]
faces = [(i, i+1, i+6, i+5) for i in (0, 1, 2, 3, 5, 8)]
mesh.from_pydata(points, [], faces)
for name in ("Lining", "Weave", "Print"):
    mesh.uv_layers.new(name=name, do_init=False)
for face in mesh.polygons:
    for i in face.loop_indices:
        x, y, _ = points[mesh.loops[i].vertex_index]
        # Weave mirrors U, Print reverses V. Neither is the editor's active layer.
        mesh.uv_layers["Lining"].data[i].uv = (y, x)
        mesh.uv_layers["Weave"].data[i].uv = (1-abs(x), .5+.5*y)
        mesh.uv_layers["Print"].data[i].uv = (.5+.5*x, .5-.5*y)
mesh.uv_layers.active_index = 0
mesh.uv_layers["Print"].active_render = True

image = bpy.data.images.new("Raised thread", width=4, height=4)
image.colorspace_settings.name = "Non-Color"
image.pixels[:] = [128/255, 230/255, 204/255, 1] * 16
image.pack()


def material(name, uv, strength=1, convention="OPENGL"):
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (1, 1, 1, 1)
    shader.inputs["Roughness"].default_value = 1
    shader.inputs["IOR"].default_value = 1.4
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    normal = tree.nodes.new("ShaderNodeNormalMap")
    normal.uv_map = uv
    normal.convention = convention
    normal.inputs["Strength"].default_value = strength
    tree.links.new(texture.outputs["Color"], normal.inputs["Color"])
    tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    return mat


def pattern(name, *materials):
    obj = bpy.data.objects.new(name, mesh.copy())
    scene.collection.objects.link(obj)
    for mat in materials:
        obj.data.materials.append(mat)
    if len(materials) > 1:
        for face in obj.data.polygons:
            face.material_index = int(face.center.x > 0)
    return obj


weave = material("Weave", "Weave")
default = material("Default", "")
pattern("Mirrored", weave)
pattern("Reflected", weave).scale = (-1, .8, 1)
pattern("Reverse", weave).rotation_euler.x = 3.14159265
culled = material("Culled", "Weave")
culled.use_backface_culling = True
pattern("Culled", culled).rotation_euler.x = 3.14159265
pattern("Two materials", weave, default)
pattern("DirectX", material("DirectX", "Weave", convention="DIRECTX"))
pattern("Half", material("Half", "Weave", .5))
pattern("Flat", material("Flat", "Weave", 0))
pattern("Missing", material("Missing", "Absent"))
unwrapped = pattern("No UV", default)
while unwrapped.data.uv_layers:
    unwrapped.data.uv_layers.remove(unwrapped.data.uv_layers[0])

# A vertex displacement needs the default frame. The fragment shader still needs Weave.
displaced = material("Displaced", "Weave")
tree = displaced.node_tree
offset = tree.nodes.new("ShaderNodeVectorDisplacement")
offset.space = "TANGENT"
offset.inputs["Vector"].default_value = (0, 0, 0, 1)
offset.inputs["Midlevel"].default_value = 0
tree.links.new(offset.outputs[0], tree.nodes["Material Output"].inputs["Displacement"])
pattern("Displaced", displaced)

# A separate Image Texture UV choice changes only the sampled colour, never the tangent basis.
stripe = material("Stripe", "Weave")
tree = stripe.node_tree
uv = tree.nodes.new("ShaderNodeUVMap")
uv.uv_map = "Print"
texture = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
tree.links.new(uv.outputs[0], texture.inputs["Vector"])
striped = bpy.data.images.new("Alternating thread", width=32, height=4)
striped.colorspace_settings.name = "Non-Color"
striped.pixels[:] = ([128/255, 230/255, 204/255, 1]*16 + [128/255, 25/255, 204/255, 1]*16)*4
striped.pack()
texture.image = striped
pattern("Stripe", stripe)

fold = pattern("Fold", weave)
fold.shape_key_add(name="Basis")
key = fold.shape_key_add(name="Fold")
for point in key.data:
    point.co.z = abs(point.co.x) * .5

bpy.ops.wm.save_as_mainfile(filepath=str(Path(__file__).with_name("tangents.blend").resolve()), compress=True)
