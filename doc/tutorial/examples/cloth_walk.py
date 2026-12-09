# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""The C++ cloth sample's four-key walk, shared by skinning and collision."""

from array import array
from functools import lru_cache
from math import cos, hypot, isclose, pi, sin

from hotfish import linalg, tensor


def joint_matrix(pose):
    x, y, z, qx, qy, qz, qw, sx, sy, sz = pose
    length = hypot(qx, qy, qz, qw)
    rotation = linalg.rotation_from_quaternion(linalg.Vec4f(qx / length, qy / length, qz / length, qw / length))
    for axis, scale in enumerate((sx, sy, sz)):
        rotation[axis] = rotation[axis] * scale
    rotation[3] = linalg.Vec4f(x, y, z, 1)
    return rotation


class Walk:
    PERIOD = 1.05

    def __init__(self, window, rigs):
        self.rigs = rigs
        rig = rigs[0]
        self.parents = rig.joint_parents
        self.parent_transforms = [
            linalg.Mat4f(*(linalg.Vec4f(*column) for column in matrix))
            for matrix in rig.joint_parent_transforms
        ]
        self.names = rig.joint_names
        rest = []
        for index in range(len(self.names)):
            pose = rig.joint_pose(index)
            rest.append([*pose.translation, *pose.rotation, *pose.scale])
        self.rest_world = self.world_transforms(rest)
        self.keys = [self.make_key(rest, self.rest_world, beat) for beat in range(4)]

        self.shape = (len(self.names), 10)
        self.key_buffers = []
        for key in self.keys:
            target = tensor.Tensor(window, self.shape)
            data = array("f", (value for pose in key for value in pose))
            target.view.buffer.set_data(target.view.offset, data)
            self.key_buffers.append(target)

        a = tensor.input("poseA", self.shape)
        b = tensor.input("poseB", self.shape)
        blend = tensor.parameter("blend")
        self.interpolate = tensor.compile(window, [a, b, blend], [a + blend * (b - a)])

    def world_transforms(self, poses):
        transforms = []
        for parent, fixed, pose in zip(self.parents, self.parent_transforms, poses):
            local = fixed * joint_matrix(pose)
            transforms.append(local if parent == -1 else transforms[parent] * local)
        return transforms

    def make_key(self, rest, rest_world, beat):
        stride = cos(pi * beat / 2)
        lift = sin(pi * beat / 2)
        pose = [row.copy() for row in rest]

        def bend(name, angle):
            if name not in self.names:
                return
            index = self.names.index(name)
            # Express the scene's X axis in this joint's local coordinates.
            local = linalg.inverse(rest_world[index]) * linalg.Vec4f(1, 0, 0, 0)
            length = hypot(local.x, local.y, local.z)
            axis = linalg.Vec3f(local.x / length, local.y / length, local.z / length)
            rest_rotation = linalg.rotation_from_quaternion(linalg.Vec4f(*rest[index][3:7]))
            rotation = linalg.quaternion_from_rotation(rest_rotation * linalg.rotation_from_axis_angle(axis, angle))
            # Quaternions q and -q encode the same rotation. Keep nearby keys on the same side.
            if sum(a * b for a, b in zip(rotation, rest[index][3:7])) < 0:
                rotation = -1.0 * rotation
            pose[index][3:7] = list(rotation)

        bend("LeftUpLeg", -0.37 * stride + 0.16 * max(lift, 0))
        bend("RightUpLeg", 0.37 * stride + 0.16 * max(-lift, 0))
        bend("LeftLeg", 0.10 + 0.70 * max(-lift, 0))
        bend("RightLeg", 0.10 + 0.70 * max(lift, 0))
        bend("LeftFoot", -0.22 * max(-lift, 0))
        bend("RightFoot", -0.22 * max(lift, 0))
        bend("LeftArm", 0.27 * stride)
        bend("RightArm", -0.27 * stride)
        bend("LeftForeArm", -0.20 - 0.10 * stride)
        bend("RightForeArm", -0.20 + 0.10 * stride)
        if "Hips" in self.names:
            hips = pose[self.names.index("Hips")]
            hips[0] += 0.028 * stride
            hips[2] += 0.035 * abs(lift)
        return pose

    @staticmethod
    def phase(seconds):
        cycle = (seconds * 4 / Walk.PERIOD) % 4
        beat = int(cycle)
        return beat, (beat + 1) % 4, cycle - beat

    def sample(self, seconds):
        first, second, blend = self.phase(seconds)
        poses = [
            [a + blend * (b - a) for a, b in zip(left, right)]
            for left, right in zip(self.keys[first], self.keys[second])
        ]
        return self.world_transforms(poses)

    def fixed_step_sampler(self, dt):
        """Return a tick sampler that reuses collider transforms for the looping walk."""
        steps = round(self.PERIOD / dt)
        if not isclose(steps * dt, self.PERIOD, rel_tol=1e-12):
            return lambda tick: self.sample(tick * dt)

        @lru_cache(maxsize=steps)
        def sample_phase(tick):
            return tuple(self.sample(tick * dt))

        return lambda tick: sample_phase(tick % steps)

    def record(self, frame, seconds):
        first, second, blend = self.phase(seconds)
        inputs = [self.key_buffers[first].view, self.key_buffers[second].view, blend]
        for rig in self.rigs:
            target = rig.pose_view(frame)
            self.interpolate.record(frame, inputs, [target])
            rig.record(frame, pose=target)
