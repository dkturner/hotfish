# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate poses.blend and poses.glb, and print the values blender_tests.cc expects.

Run with Blender 5.3: blender -b --factory-startup --python make_poses.py
"""

import os
from math import radians

import bpy
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene
scene.render.fps = 24

# A four-bone chain with a rotated armature object and one rotation mode per bone.
armature = bpy.data.armatures.new("Rig")
rig = bpy.data.objects.new("Rig", armature)
rig.location = (0.25, 0, 0)
rig.rotation_euler = (0, 0, radians(30))
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
bones = {}
for name, parent, head, tail, roll in (
        ("root", None, (0, 0, 0), (0, 0, 0.5), 0),
        ("spine", "root", (0, 0, 0.5), (0, 0, 1.2), 0),
        ("arm", "spine", (0, 0, 1.1), (0.6, 0, 1.1), 0),
        ("hand", "arm", (0.6, 0, 1.1), (0.8, 0.1, 1.1), 0.3)):
    bone = armature.edit_bones.new(name)
    bone.head, bone.tail, bone.roll = head, tail, roll
    if parent:
        bone.parent = bones[parent]
    bones[name] = bone
bpy.ops.object.mode_set(mode='OBJECT')
modes = {"root": 'QUATERNION', "spine": 'XYZ', "arm": 'ZXY', "hand": 'AXIS_ANGLE'}
for name, mode in modes.items():
    rig.pose.bones[name].rotation_mode = mode

# A column of quads skinned to the chain, with two masks.
bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=8, size=1)
body = bpy.context.active_object
body.name = "Body"
body.rotation_euler = (radians(90), 0, 0)
body.location = (0, 0, 0.6)
bpy.ops.object.transform_apply(location=True, rotation=True)
groups = {name: body.vertex_groups.new(name=name)
          for name in ("root", "spine", "arm", "hand", "keep", "cut", "soft")}
for vertex in body.data.vertices:
    z = vertex.co.z
    owner = "root" if z < 0.5 else "spine" if z < 0.8 else "arm" if z < 1.0 else "hand"
    groups[owner].add([vertex.index], 1.0, 'REPLACE')
    if z < 0.8:
        groups["soft"].add([vertex.index], 0.25, 'REPLACE')
    if vertex.co.x > 0.4:
        continue  # absent from "keep"
    weight = 0.5 if 0.3 < z < 0.5 else 1.0  # exactly the threshold
    groups["keep"].add([vertex.index], weight, 'REPLACE')
    if z > 1.0:
        groups["cut"].add([vertex.index], 1.0, 'REPLACE')

# Shape keys: a partial value, a key relative to another key, a vertex group, and a muted key.
body.shape_key_add(name="Basis")


def shape(name, value, offset, relative=None, scale_x=1.0):
    block = body.shape_key_add(name=name, from_mix=False)
    if relative:
        block.relative_key = relative
    for point, base in zip(block.data, (relative or body.data.shape_keys.reference_key).data):
        point.co = Vector((base.co.x * scale_x, base.co.y, base.co.z)) + Vector(offset)
    block.value = value
    return block


lift = shape("Lift", 0.5, (0, 0, 0.2))
shape("OnLift", 1.0, (0, 0.3, 0), relative=lift)
shape("Widen", 0.8, (0, 0, 0), scale_x=1.5).vertex_group = "soft"
shape("Muted", 1.0, (0, 0, 5)).mute = True

body.parent = rig
skin = body.modifiers.new("Armature", 'ARMATURE')
skin.object = rig
keep = body.modifiers.new("Keep", 'MASK')
keep.vertex_group = "keep"
keep.threshold = 0.5
cut = body.modifiers.new("Cut", 'MASK')
cut.vertex_group = "cut"
cut.invert_vertex_group = True


def reset_pose():
    for bone in rig.pose.bones:
        bone.location = (0, 0, 0)
        bone.rotation_quaternion = (1, 0, 0, 0)
        bone.rotation_euler = (0, 0, 0)
        bone.rotation_axis_angle = (0, 0, 1, 0)
        bone.scale = (1, 1, 1)


def key(bone, path, frame, value, interpolation=None):
    pose = rig.pose.bones[bone]
    setattr(pose, path, value)
    pose.keyframe_insert(path, frame=frame)
    if interpolation:
        for curve in fcurves(rig.animation_data.action):
            if curve.data_path == f'pose.bones["{bone}"].{path}':
                for point in curve.keyframe_points:
                    point.interpolation = interpolation


def fcurves(action):
    return [curve for layer in action.layers for strip in layer.strips
            for bag in strip.channelbags for curve in bag.fcurves]


rig.animation_data_create()
reset_pose()
point = bpy.data.actions.new("Point")
rig.animation_data.action = point
key("arm", "rotation_euler", 1, (0.2, -0.4, 0.9))
key("hand", "rotation_axis_angle", 1, (0.7, 0.3, 0.9, 0.3))
point.asset_mark()

reset_pose()
wave = bpy.data.actions.new("Wave")
rig.animation_data.action = wave
for frame, angles in ((1, (0, 0, 0)), (13, (0.3, -0.2, 0.5)), (25, (-0.1, 0.4, 0.2))):
    key("spine", "rotation_euler", frame, angles)
key("arm", "rotation_euler", 1, (0, 0.5, 0))
key("arm", "rotation_euler", 25, (0.6, -0.3, 1.1))  # bezier, evaluated between keys at frame 13
key("root", "location", 1, (0, 0, 0), 'LINEAR')
key("root", "location", 25, (0.2, -0.1, 0.3), 'LINEAR')
key("root", "rotation_quaternion", 1, Quaternion((1, 0, 0), 0.0))
key("root", "rotation_quaternion", 25, Quaternion((0.2, 0.3, 0.9), 1.2))
key("root", "scale", 13, (1.2, 0.9, 1.1))  # one key, constant everywhere
key("hand", "rotation_axis_angle", 1, (0.4, 0, 0, 1), 'CONSTANT')
key("hand", "rotation_axis_angle", 13, (1.0, 0, 1, 0), 'CONSTANT')  # held past its last key

# An action for another object is not a pose of the rig.
body.animation_data_create()
other = bpy.data.actions.new("Other")
other.use_fake_user = True
body.animation_data.action = other
body.keyframe_insert("location", frame=1)

# The Blender playback test exercises object and bone curves in one Action.
# Give the body's assigned slot a different name from the object.
body.animation_data.action = wave
body_slot = wave.slots.new(id_type='OBJECT', name="Body Motion")
body.animation_data.action_slot = body_slot
for frame, x in ((1, 0), (25, 2)):
    body.location.x = x
    body.keyframe_insert("location", index=0, frame=frame)
for curve in fcurves(wave):
    if curve.data_path == "location":
        for keyframe in curve.keyframe_points:
            keyframe.interpolation = 'LINEAR'
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "poses.blend"), compress=True)

# Keep the glTF fixture and the pose expectations focused on the bone channels.
body.animation_data.action = other
wave.slots.remove(body_slot)

# Masked counts from Blender's evaluated mesh.
evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
print(f"MASKED vertices={len(evaluated.vertices)} polygons={len(evaluated.polygons)} "
      f"of {len(body.data.vertices)} and {len(body.data.polygons)}")

# Positions after shape keys and masks, before skinning.
skin.show_viewport = False
evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
print("// shaped and masked positions")
for vertex in evaluated.vertices:
    print(f"{{{vertex.co.x:.6f}f, {vertex.co.y:.6f}f, {vertex.co.z:.6f}f}},")
skin.show_viewport = True


def local_pose(bone):
    rest = bone.bone.matrix_local
    if bone.parent:
        rest = bone.parent.bone.matrix_local.inverted() @ rest
    return rest @ bone.matrix_basis


for action, frames in ((point, (1,)), (wave, (1, 13, 25))):
    rig.animation_data.action = action
    for frame in frames:
        reset_pose()
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        print(f"// {action.name} at frame {frame}")
        for bone in rig.pose.bones:
            t, q, s = local_pose(bone).decompose()
            print(f'{{"{bone.name}", {{{t.x:.6f}f, {t.y:.6f}f, {t.z:.6f}f}}, '
                  f'{{{q.x:.6f}f, {q.y:.6f}f, {q.z:.6f}f, {q.w:.6f}f}}, '
                  f'{{{s.x:.6f}f, {s.y:.6f}f, {s.z:.6f}f}}}},')

rig.animation_data.action = wave
bpy.ops.export_scene.gltf(filepath=os.path.join(HERE, "poses.glb"), export_format='GLB',
                          export_animation_mode='ACTIONS', export_morph=False, use_selection=False)
