# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate lights.blend: one Blender light of each kind, and color management, with the settings the
importer reads.

Run with Blender 5.3: blender -b --factory-startup --python make_lights.py

Each object and its light share a name.
    Sun    sun, strength 2.5, tilted
    Bulb   point, 314 W, radius 0.25 with soft falloff, object scale 2
    Hard   point, 50 W, radius 0.25 without soft falloff, custom distance 12
    Spot   spot, 80 W, size 1.2 rad, blend 0.25
    Disk   disk area, 40 W, size 3
    Panel  rectangle area, 30 W, 2 x 0.5, not normalized, exposure 1, object scale (1, 3, 1)
    Plate  a mesh, so the file has something to light
The scene's view transform is Khronos PBR Neutral, with exposure 1.5 and gamma 1.25.
"""

import os

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene


def light(name, kind, energy, location, color=(1, 1, 1), rotation=(0, 0, 0), scale=(1, 1, 1), **settings):
    data = bpy.data.lights.new(name, kind)
    data.energy = energy
    data.color = color
    for key, value in settings.items():
        setattr(data, key, value)
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = rotation
    obj.scale = scale
    scene.collection.objects.link(obj)


light("Sun", 'SUN', 2.5, (0, 0, 10), color=(1, .875, .75), rotation=(.5, 0, 0))
light("Bulb", 'POINT', 314, (2, 0, 3), scale=(2, 2, 2), shadow_soft_size=.25, use_soft_falloff=True)
light("Hard", 'POINT', 50, (-2, 0, 3), shadow_soft_size=.25, use_soft_falloff=False,
      use_custom_distance=True, cutoff_distance=12)
light("Spot", 'SPOT', 80, (0, 2, 3), spot_size=1.2, spot_blend=.25)
light("Disk", 'AREA', 40, (0, -2, 3), shape='DISK', size=3)
light("Panel", 'AREA', 30, (0, 0, 4), scale=(1, 3, 1), shape='RECTANGLE', size=2, size_y=.5, normalize=False,
      exposure=1)

scene.view_settings.view_transform = 'Khronos PBR Neutral'
scene.view_settings.exposure = 1.5
scene.view_settings.gamma = 1.25

bpy.ops.mesh.primitive_plane_add(size=10)
bpy.context.object.name = "Plate"
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "lights.blend"))
