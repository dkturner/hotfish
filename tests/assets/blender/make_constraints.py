# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate constraints.blend and print the posed joints that blender_tests.cc expects.

Run with Blender 5.3: blender -b --factory-startup --python make_constraints.py
"""

import os
from math import radians

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene

# An armature object that is moved and turned, so that world space differs from armature space.
armature = bpy.data.armatures.new("Rig")
rig = bpy.data.objects.new("Rig", armature)
rig.location = (0.3, -0.2, 0.1)
rig.rotation_euler = (radians(10), 0, radians(35))
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
bones = {}
for name, parent, head, tail, roll, connected in (
        ("root", None, (0, 0, 0), (0, 0, 0.4), 0, False),
        ("upper", "root", (0, 0, 1.0), (0.5, 0.05, 1.05), 0.2, False),
        ("lower", "upper", (0.5, 0.05, 1.05), (1.0, 0, 0.95), 0.1, True),
        ("hand", "lower", (1.0, 0, 0.95), (1.2, 0, 0.95), 0, True),
        ("goal", "root", (0.7, 0.3, 0.6), (0.7, 0.3, 0.8), 0, False),
        ("tail", "root", (0, -0.2, 0.4), (0, -0.6, 0.5), 0.4, False),
        ("ear", "tail", (0, -0.6, 0.5), (0.1, -0.7, 0.7), 0, True)):
    bone = armature.edit_bones.new(name)
    bone.head, bone.tail, bone.roll = head, tail, roll
    if parent:
        bone.parent = bones[parent]
        bone.use_connect = connected
    bones[name] = bone
bpy.ops.object.mode_set(mode='OBJECT')
pose = rig.pose.bones
pose["tail"].rotation_mode = 'XZY'
pose["ear"].rotation_mode = 'ZYX'

# A two-bone arm reaching for "goal" with three free axes in all, so that the solution is unique: the upper
# bone does not twist, and the lower bone bends only about its x axis.
pose["upper"].lock_ik_y = True
pose["upper"].ik_stiffness_x = 0.2
pose["upper"].ik_stiffness_z = 0.1
pose["lower"].lock_ik_y = True
pose["lower"].lock_ik_z = True
pose["lower"].use_ik_limit_x = True
pose["lower"].ik_min_x = radians(-170)
pose["lower"].ik_max_x = radians(5)
ik = pose["lower"].constraints.new('IK')
ik.target = rig
ik.subtarget = "goal"
ik.chain_count = 2
ik.iterations = 500

# The hand adds some of the goal's local rotation to its own.
hand = pose["hand"].constraints.new('COPY_ROTATION')
hand.target = rig
hand.subtarget = "goal"
hand.owner_space = 'LOCAL'
hand.target_space = 'LOCAL'
hand.euler_order = 'YZX'
hand.use_y = False
hand.invert_z = True
hand.mix_mode = 'ADD'
hand.influence = 0.7

# The tail turns by the upper arm's world rotation before its own, in its own Euler order.
tail = pose["tail"].constraints.new('COPY_ROTATION')
tail.target = rig
tail.subtarget = "upper"
tail.mix_mode = 'BEFORE'

# The ear follows the tail's local rotation after its own, measured in world space.
ear = pose["ear"].constraints.new('COPY_ROTATION')
ear.target = rig
ear.subtarget = "tail"
ear.owner_space = 'WORLD'
ear.target_space = 'LOCAL'
ear.use_x = False
ear.mix_mode = 'AFTER'
ear.influence = 0.5

# Muted and disabled constraints change nothing.
muted = pose["ear"].constraints.new('COPY_ROTATION')
muted.target = rig
muted.subtarget = "goal"
muted.mute = True


# A mesh skinned to every bone, as the loader reads skins from skinned meshes.
bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=len(pose), size=1)
body = bpy.context.active_object
body.name = "Body"
for vertex, bone in zip(body.data.vertices, [b.name for b in pose for _ in range(2)]):
    group = body.vertex_groups.get(bone) or body.vertex_groups.new(name=bone)
    group.add([vertex.index], 1.0, 'REPLACE')
body.parent = rig
body.modifiers.new("Armature", 'ARMATURE').object = rig


def reset_pose():
    for bone in pose:
        bone.location = (0, 0, 0)
        bone.rotation_quaternion = (1, 0, 0, 0)
        bone.rotation_euler = (0, 0, 0)
        bone.scale = (1, 1, 1)


rig.animation_data_create()
reset_pose()
reach = bpy.data.actions.new("Reach")
rig.animation_data.action = reach
for name, path, value in (("goal", "location", (0.15, -0.1, 0.2)),
                          ("root", "rotation_quaternion", (0.96, 0.1, -0.2, 0.15)),
                          ("goal", "rotation_quaternion", (0.9, 0.3, 0.2, -0.25)),
                          ("tail", "rotation_euler", (0.2, -0.3, 0.4)),
                          ("ear", "rotation_euler", (0.1, 0.5, -0.2))):
    setattr(pose[name], path, value)
    pose[name].keyframe_insert(path, frame=1)
reach.asset_mark()

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "constraints.blend"), compress=True)

reset_pose()
scene.frame_set(1)
bpy.context.view_layer.update()
print("// Reach, posed by Blender's constraints")
for bone in pose:
    local = bone.parent.matrix.inverted() @ bone.matrix if bone.parent else bone.matrix
    t, q, s = local.decompose()
    print(f'{{"{bone.name}", {{{t.x:.6f}f, {t.y:.6f}f, {t.z:.6f}f}}, '
          f'q({q.x:.6f}f, {q.y:.6f}f, {q.z:.6f}f, {q.w:.6f}f), '
          f'{{{s.x:.6f}f, {s.y:.6f}f, {s.z:.6f}f}}}},')
