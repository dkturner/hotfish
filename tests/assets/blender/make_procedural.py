# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate procedural.blend: materials built from procedural texture and shader-mixing nodes.

Run with Blender 5.3: blender -b --factory-startup --python make_procedural.py

Each object has its own material. The constants are exact binary fractions, so the importer test can
find them in the compiled shaders.
    Bronze   generated coordinates scaled by Vector Math, through Noise and Map Range into roughness
    Manual   Noise on default (generated) coordinates of a mesh with an explicit texture space
    Marble   object coordinates through Wave and Color Ramp into base color, and Noise into Bump
    Glazing  Mix Shader of Transparent and Principled BSDFs
    Glow     Principled emission
    Screen   an HSV-adjusted image sampled through DisplayUV, set to (1/4 + x/8, 3/4 - y/8)
"""

import os

import bmesh
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene


def box(name, low, high, location):
    mesh = bpy.data.meshes.new(name)
    work = bmesh.new()
    bmesh.ops.create_cube(work, size=1)
    for vertex in work.verts:
        vertex.co = [lo + (hi - lo) * (c + .5) for lo, hi, c in zip(low, high, vertex.co)]
    work.to_mesh(mesh)
    work.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    scene.collection.objects.link(obj)
    return obj


def material(obj):
    result = bpy.data.materials.new(obj.name)
    obj.data.materials.append(result)
    nodes = result.node_tree.nodes
    return result, nodes, result.node_tree.links, nodes["Principled BSDF"]


def bronze():
    obj = box("Bronze", (-1, -2, 0), (3, 2, 1), (0, 0, 0))
    _, nodes, links, bsdf = material(obj)
    coords = nodes.new("ShaderNodeTexCoord")
    stretch = nodes.new("ShaderNodeVectorMath")
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = (22, 22, 180)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.75
    noise.inputs["Detail"].default_value = 2.5
    remap = nodes.new("ShaderNodeMapRange")
    remap.inputs["To Min"].default_value = .21875
    remap.inputs["To Max"].default_value = .390625
    links.new(coords.outputs["Generated"], stretch.inputs[0])
    links.new(stretch.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], remap.inputs["Value"])
    links.new(remap.outputs["Result"], bsdf.inputs["Roughness"])


def manual():
    obj = box("Manual", (-1, -2, 0), (3, 2, 1), (6, 0, 0))
    obj.data.use_auto_texspace = False
    obj.data.texspace_location = (.5, 0, .25)
    obj.data.texspace_size = (2, 4, .5)
    _, nodes, links, bsdf = material(obj)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.625
    links.new(noise.outputs["Color"], bsdf.inputs["Base Color"])


def marble():
    obj = box("Marble", (-1, -1, -1), (1, 1, 1), (0, 6, 0))
    _, nodes, links, bsdf = material(obj)
    coords = nodes.new("ShaderNodeTexCoord")
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.inputs["Scale"].default_value = .65625
    wave.inputs["Distortion"].default_value = 13
    wave.inputs["Detail"].default_value = 5
    wave.inputs["Detail Scale"].default_value = 2.25
    ramp = nodes.new("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    elements[0].color = (.015625, .015625, .015625, 1)
    elements[1].color = (.828125, .828125, .8125, 1)
    middle = elements.new(.40625)
    middle.color = (.0625, .0625, .0625, 1)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.5625
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .0703125
    bump.inputs["Distance"].default_value = .0234375
    links.new(coords.outputs["Object"], wave.inputs["Vector"])
    links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(coords.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def glazing():
    obj = box("Glazing", (-1, -.0625, -1), (1, .0625, 1), (6, 6, 0))
    result, nodes, links, bsdf = material(obj)
    result.surface_render_method = "DITHERED"
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = .0546875
    output = nodes["Material Output"]
    links.new(clear.outputs["BSDF"], mix.inputs[1])
    links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])


def glow():
    obj = box("Glow", (-1, -1, -1), (1, 1, 1), (12, 0, 0))
    _, _, _, bsdf = material(obj)
    bsdf.inputs["Emission Color"].default_value = (1, .5, .25, 1)
    bsdf.inputs["Emission Strength"].default_value = 3.5


def screen():
    obj = box("Screen", (-2, -1, 0), (2, 1, .125), (12, 6, 0))
    mesh = obj.data
    mesh.uv_layers.new(name="UVMap")
    display = mesh.uv_layers.new(name="DisplayUV")
    for loop in mesh.loops:
        x, y, _ = mesh.vertices[loop.vertex_index].co
        display.data[loop.index].uv = (.25 + x / 8, .75 - y / 8)
    _, nodes, links, bsdf = material(obj)
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "DisplayUV"
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(os.path.join(HERE, "textures", "color.png"))
    links.new(uv.outputs["UV"], image.inputs["Vector"])
    hsv = nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = .09375
    hsv.inputs["Saturation"].default_value = .46875
    hsv.inputs["Value"].default_value = 1.53125
    factor = nodes.new("ShaderNodeValue")
    factor.outputs[0].default_value = .78125
    links.new(factor.outputs[0], hsv.inputs["Fac"])
    links.new(image.outputs["Color"], hsv.inputs["Color"])
    links.new(hsv.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.25


for build in (bronze, manual, marble, glazing, glow, screen):
    build()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "procedural.blend"), relative_remap=True)
