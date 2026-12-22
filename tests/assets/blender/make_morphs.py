# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate morphs.blend with Blender 5.x in background mode."""
from pathlib import Path

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene
mesh = bpy.data.meshes.new("Sheet")
mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], [], [(0, 1, 2), (1, 3, 2)])
obj = bpy.data.objects.new("Sheet", mesh)
scene.collection.objects.link(obj)
for name in ("Red", "Blue"):
    mesh.materials.append(bpy.data.materials.new(name))
mesh.polygons[1].material_index = 1
obj.shape_key_add(name="Basis")
lift = obj.shape_key_add(name="Lift")
for point in lift.data:
    point.co.z += 1
fold = obj.shape_key_add(name="Fold")
fold.relative_key = lift
for v, point in enumerate(fold.data):
    point.co = lift.data[v].co
    if v == 3:
        point.co.z += 1
lift.value = 0.25
for frame, value in [(1, 0), (25, 1)]:
    fold.value = value
    fold.keyframe_insert(data_path="value", frame=frame)
mesh.shape_keys.animation_data.action.name = "Fold sheet"
scene.render.fps = 24
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(__file__).with_name("morphs.blend").resolve()), compress=True)
