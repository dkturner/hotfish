# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate point_cache.blend using blender -b --factory-startup -P make_point_cache.py."""
from pathlib import Path

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_plane_add()
plane = bpy.context.object
cloth = plane.modifiers.new("Cloth", "CLOTH")
cloth.point_cache.frame_end = 2
with bpy.context.temp_override(point_cache=cloth.point_cache):
    bpy.ops.ptcache.bake(bake=True)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(__file__).with_name("point_cache.blend")), compress=True)
