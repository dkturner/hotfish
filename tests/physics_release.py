# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Headless articulated physics cases run by release_checks.py physics."""

import argparse
from contextlib import nullcontext
from math import hypot, isclose, isfinite
from pathlib import Path
from struct import unpack
import sys

from hotfish import direct, physics


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read(view):
    data = view.buffer.get_data(view.offset, view.byte_size)
    return unpack(f"={len(data) // 4}f", data)


def check_forward(device):
    radius = .14
    lower, upper = -.4, 1.15
    model = physics.Model()
    ball = model.add_rigid(physics.Sphere(radius), mass=.45, position=(.5, 0, .48))
    model.add_static(physics.Plane())
    hinge = model.add_joint(physics.JointType.HINGE, None, ball, anchor=(0, 0, .48), axis=(0, 1, 0),
                            limits=(lower, upper),
                            settings=physics.JointSettings(angular_stiffness=900, angular_damping=10))
    model.add_motor(hinge, max_effort=6)
    world = model.compile(device, solver=physics.AVBD(iterations=12), batch_size=2)

    def snapshot(instance):
        return (read(world.pose(ball, instance)), read(world.rigid_velocity(ball, instance)),
                read(world.joint_state(hinge, instance)))

    def step():
        world.step(1 / 30, substeps=12)

    def error(a, b):
        return max(abs(x - y) for group_a, group_b in zip(a, b) for x, y in zip(group_a, group_b))

    def drive():
        world.set_motor_commands([.55], instance=0)
        trace = []
        stops = []
        for frame in range(150):
            step()
            for instance, history in enumerate((trace, stops)):
                pose, velocity, joint = snapshot(instance)
                require(all(isfinite(value) for value in (*pose, *velocity, *joint)),
                        f"non-finite arm state in environment {instance} at frame {frame}")
                require(abs(hypot(*pose[3:]) - 1) < 1e-4, f"non-unit orientation at frame {frame}")
                require(lower - .18 < joint[0] < upper + .03,
                        f"hinge exceeded its compliant limit at frame {frame}: {joint[0]:.6f} rad")
                require(pose[2] >= radius - .02, f"arm penetrated the floor at frame {frame}: z={pose[2]:.6f} m")
                history.append((pose, velocity, joint))

        # Hold contact and the compliant lower stop for the last simulated second.
        for history in (trace, stops):
            require(max(hypot(*velocity[:3]) for _, velocity, _ in history[-30:]) < .02,
                    "arm failed to settle below .02 m/s in the final second")
            require(max(abs(joint[1]) for _, _, joint in history[-30:]) < .03,
                    "hinge failed to settle below .03 rad/s in the final second")
        require(all(abs(pose[2] - radius) < .002 for pose, _, _ in trace[-30:]),
                "driven arm did not remain in floor contact")
        require(all(lower - .065 < joint[0] < lower + .01 for _, _, joint in stops[-30:]),
                "reverse-driven arm did not remain near the lower joint stop")
        return trace

    rest = snapshot(0)
    step()
    passive_step = snapshot(0)
    world.reset()
    world.set_motor_commands([-1], instance=1)
    first = drive()
    other = snapshot(1)
    world.reset([0])
    require(error(snapshot(0), rest) <= 1e-7, "partial reset did not restore the original arm state")
    require(snapshot(1) == other, "partial reset changed the other environment")
    step()
    require(error(snapshot(0), passive_step) <= 1e-6, "partial reset retained the previous motor command")
    world.reset([0])
    replay = drive()
    replay_error = max(error(a, b) for a, b in zip(first, replay))
    require(replay_error <= 2e-5, f"maximum reset and replay error {replay_error:.3g} exceeds 2e-5")
    print(f"Forward physics passed: 5 s runs, sustained floor contact and joint stop, replay error {replay_error:.3g}")


MOTOR = .65
FRICTION = 1.


def check_traction(label, response, distance, angle, gradients):
    frictionless, _ = response(MOTOR, 0.)
    require(angle > .01 and distance - float(frictionless) > .0004,
            f"{label}: the motor did not drive the cart through floor friction")
    delta = .002
    motor_difference = float(response(MOTOR + delta, FRICTION)[0]) - float(response(MOTOR - delta, FRICTION)[0])
    friction_difference = float(response(MOTOR, FRICTION + delta)[0]) - float(response(MOTOR, FRICTION - delta)[0])
    print(f"{label}: chassis travel {distance:.6f} m, powered hinge angle {angle:.6f} rad")
    for name, actual, difference in zip(("motor", "friction"), gradients, (motor_difference, friction_difference)):
        expected = difference / (2 * delta)
        require(min(abs(actual), abs(expected)) > 1e-5 and isclose(actual, expected, rel_tol=.06, abs_tol=2e-6),
                f"{label}: {name} gradient {actual:.6g} disagrees with finite difference {expected:.6g}")
        print(f"  {name} gradient {actual:.6g}, finite difference {expected:.6g}")


def check_torch(rollout, rest, steps, ordinal, label):
    import torch

    rollout = rollout.as_torch()
    place = torch.device("cpu" if ordinal is None else f"cuda:{ordinal}")
    stream = nullcontext() if ordinal is None else torch.cuda.stream(torch.cuda.Stream(device=place))
    with stream:
        origins = torch.tensor([pose.position for pose in rest], dtype=torch.float32, device=place)[:, None]
        orientations = origins.new_tensor([pose.orientation for pose in rest])[:, None]
        initial = origins, orientations, torch.zeros_like(origins), torch.zeros_like(origins)

        def response(motor, friction):
            command = torch.as_tensor(motor, dtype=torch.float32, device=place).expand(steps, 1, 1)
            scale = torch.as_tensor(friction, dtype=torch.float32, device=place)
            final, (distance, angle) = rollout(initial, command, (scale,))
            require(all(value.device == place for value in (*final, distance, angle)),
                    f"{label}: rollout outputs must be on {place}")
            return distance[-1], angle[-1]

        motor = origins.new_tensor(MOTOR).requires_grad_()
        friction = origins.new_tensor(FRICTION).requires_grad_()
        distance, angle = response(motor, friction)
        gradients = torch.autograd.grad(distance, (motor, friction))
        require(all(value.device == place for value in gradients), f"{label}: gradients must be on {place}")
        with torch.no_grad():
            check_traction(label, response, distance.item(), angle.item(), tuple(value.item() for value in gradients))


def check_tensorflow(rollout, rest, steps, ordinal, label):
    import tensorflow as tf

    rollout = rollout.as_tensorflow()
    place = "CPU:0" if ordinal is None else f"GPU:{ordinal}"
    with tf.device(f"/{place}"):
        origins = tf.constant([pose.position for pose in rest], dtype=tf.float32)[:, None]
        orientations = tf.constant([pose.orientation for pose in rest], dtype=tf.float32)[:, None]
        initial = origins, orientations, tf.zeros_like(origins), tf.zeros_like(origins)

        def response(motor, friction):
            command = tf.broadcast_to(tf.convert_to_tensor(motor, dtype=tf.float32), (steps, 1, 1))
            scale = tf.convert_to_tensor(friction, dtype=tf.float32)
            final, (distance, angle) = rollout(initial, command, (scale,))
            require(all(value.device.endswith(place) for value in (*final, distance, angle)),
                    f"{label}: rollout outputs must be on {place}")
            return distance[-1], angle[-1]

        motor, friction = tf.constant(MOTOR, dtype=tf.float32), tf.constant(FRICTION, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch((motor, friction))
            distance, angle = response(motor, friction)
        gradients = tape.gradient(distance, (motor, friction))
        require(all(value is not None and value.device.endswith(place) for value in gradients),
                f"{label}: both gradients must be on {place}")
        check_traction(label, response, float(distance), float(angle), tuple(map(float, gradients)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("forward", "torch", "tensorflow"))
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    args = parser.parse_args()
    if args.cuda and args.case == "forward":
        parser.error("--cuda requires torch or tensorflow; use --adapter to select a Vulkan device for forward physics")
    device = direct.Device(validation=True, adapter=args.adapter)
    if args.case == "forward":
        check_forward(device)
        return

    ordinal = device.cuda_sharing.device_index if args.cuda else None
    if args.cuda and ordinal is None:
        raise RuntimeError(device.cuda_sharing.unavailable_reason)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samples"))
    from articulated_wheel import STEPS, cart, make_rollout

    check = check_torch if args.case == "torch" else check_tensorflow
    for use_sdf in (False, True):
        label = f"{args.case} {'CUDA' if args.cuda else 'CPU'} with {'SDF' if use_sdf else 'analytic'} contact"
        model = cart(use_sdf)
        rollout = make_rollout(device, model, cuda_shared=args.cuda)
        check(rollout, model.rigid_rest_poses, STEPS, ordinal, label)


if __name__ == "__main__":
    main()
