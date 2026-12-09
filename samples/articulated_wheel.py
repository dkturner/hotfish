# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Differentiate a motor-driven 3D wheel's traction through Hotfish."""

import argparse
from math import isclose

from hotfish import direct, geom, physics, tensor


DT = 1 / 400
STEPS = 24


def cart(use_sdf):
    model = physics.Model()
    chassis = model.add_rigid(physics.Box((.60, .24, .24)), mass=.9, position=(0, 0, .45))
    contact = physics.ContactMaterial(friction=.8)
    for i, axle in enumerate(((.22, 0, .196), (-.24, 0, .196))):
        wheel = model.add_rigid(physics.Sphere(.2), mass=.32, position=axle, contact=contact)
        hinge = model.add_joint(physics.JointType.HINGE, chassis, wheel, anchor=axle, axis=(0, 1, 0))
        if i == 0:
            model.add_motor(hinge, max_effort=.65)
    if use_sdf:
        floor = geom.PolygonMesh.cuboid(1.8, 1.2, .3)
        field = geom.SignedDistanceField.from_mesh(floor, voxel_size=.025, padding=.06)
        model.add_static(physics.SDFCollider(field), position=(0, 0, -.15), contact=contact)
    else:
        model.add_static(physics.Plane(), contact=contact)
    return model


def make_rollout(device, model, *, cuda_shared=False):
    n = len(model.rigid_rest_poses)
    x = tensor.input("origin", (n, 1, 3))
    q = tensor.input("orientation", (n, 1, 4))
    v = tensor.input("velocity", (n, 1, 3))
    w = tensor.input("angular_velocity", (n, 1, 3))
    command = tensor.input("motor", (model.action_count, 1))
    friction_scale = tensor.input("friction_scale", ())
    state = x, q, v, w
    next_state = model.rigid_step(*state, command, DT, friction_scale=friction_scale)
    angles = model.joint_coordinates(*next_state[:2])
    return tensor.compile_rollout(device, state, command, next_state,
                                  observations=(next_state[0][0, 0, 0], angles[0, 0]),
                                  parameters=(friction_scale,), cuda_shared=cuda_shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf", action="store_true", help="Use a finite signed-distance-field floor")
    parser.add_argument("--cuda", action="store_true", help="Keep framework tensors on the Vulkan device's matching CUDA GPU")
    parser.add_argument("--validation", action="store_true", help="Enable Vulkan validation")
    args = parser.parse_args()
    import torch

    device = direct.Device(validation=args.validation)
    if args.cuda and device.cuda_sharing.device_index is None:
        parser.error(device.cuda_sharing.unavailable_reason)
    torch_device = torch.device("cuda", device.cuda_sharing.device_index) if args.cuda else torch.device("cpu")

    model = cart(args.sdf)
    rest = model.rigid_rest_poses
    rollout = make_rollout(device, model, cuda_shared=args.cuda).as_torch()
    origins = torch.tensor([pose.position for pose in rest], dtype=torch.float32, device=torch_device)[:, None]
    orientations = origins.new_tensor([pose.orientation for pose in rest])[:, None]
    initial = origins, orientations, torch.zeros_like(origins), torch.zeros_like(origins)
    motor = origins.new_tensor(.65).requires_grad_()
    friction = origins.new_tensor(1.).requires_grad_()

    def response(motor_value, friction_value):
        _, (distance, angle) = rollout(initial, motor_value.expand(STEPS, 1, 1), (friction_value,))
        return distance[-1], angle[-1]

    distance, angle = response(motor, friction)
    derivatives = torch.autograd.grad(distance, (motor, friction))
    delta = .002
    with torch.no_grad():
        reference = ((response(motor + delta, friction)[0] - response(motor - delta, friction)[0]) / (2 * delta),
                     (response(motor, friction + delta)[0] - response(motor, friction - delta)[0]) / (2 * delta))
        frictionless = response(motor, torch.zeros_like(friction))[0]
    if angle.item() < .01 or distance.item() - frictionless.item() < .0004:
        raise AssertionError("the motor did not drive the cart through floor friction")
    print(f"Powered hinge angle {angle.item():.6f} rad")
    print(f"Chassis travel {distance.item():.6f} m (friction disabled {frictionless.item():.6f} m)")
    for name, actual, expected in zip(("motor command", "friction scale"), derivatives, reference):
        a, b = actual.item(), expected.item()
        if abs(a) < 1e-5 or not isclose(a, b, rel_tol=.06, abs_tol=2e-5):
            raise AssertionError(f"{name} derivative {a:.6g} disagrees with finite difference {b:.6g}")
        print(f"Travel derivative for {name} {a:.6g} (finite difference {b:.6g})")


if __name__ == "__main__":
    main()
