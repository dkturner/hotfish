# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Train a PyTorch controller through Hotfish dynamics and replay its walker."""

import argparse
from math import ceil, cos, hypot, isclose, sin, tau
from time import perf_counter

from hotfish import direct, geom, physics, pyscene, tensor

import torch
from torch import nn


TORSO, HIP, LEFT_KNEE, LEFT_FOOT, RIGHT_KNEE, RIGHT_FOOT = range(6)
DT = 1 / 300
BATCH = 2
STRIDE_HZ = 1.56


def walker():
    model = physics.PlanarModel(ground=physics.PlanarGround(), drag=.05)
    for position, mass, radius in (
        ((0, .98), 2, .05), ((0, .74), 1.3, .05),
        ((.23, .4), .35, .04), ((.16, .06), .38, .06),
        ((.055, .4), .35, .04), ((-.16, .06), .38, .06),
    ):
        model.add_particle(position, mass, radius)
    model.add_link(TORSO, HIP, 4500, 25)
    for knee, foot in ((LEFT_KNEE, LEFT_FOOT), (RIGHT_KNEE, RIGHT_FOOT)):
        model.add_link(HIP, knee, 4500, 25)
        model.add_link(knee, foot, 4500, 25)
        model.add_motor(model.add_hinge(TORSO, HIP, knee, stiffness=9, damping=2), max_torque=15)
        model.add_motor(model.add_hinge(HIP, knee, foot, stiffness=16, damping=1.4), max_torque=18)
    return model


def networks():
    policy = nn.Linear(4, 4)
    readout = nn.Sequential(nn.Linear(3, 2), nn.Tanh(), nn.Linear(2, 1, bias=False))
    # Opposite leg phases swing the feet in turn. Torso feedback stabilizes the initial gait.
    offset = -2.2
    knee_sin = .89*cos(offset) + .43*sin(offset)
    knee_cos = .89*sin(offset) - .43*cos(offset)
    with torch.no_grad():
        policy.weight.copy_(torch.tensor([
            [.52, .20, -7.72, -1.39], [knee_sin, knee_cos, 0, 0],
            [-.52, -.20, -7.72, -1.39], [-knee_sin, -knee_cos, 0, 0],
        ]))
        policy.bias.copy_(torch.tensor([0, -.23, 0, -.23]))
        readout[0].weight.copy_(torch.tensor([[1., .05, 0.], [0., 0., 1.]]))
        readout[0].bias.zero_()
        readout[2].weight.copy_(torch.tensor([[1., .08]]))
    readout.requires_grad_(False)
    return policy, readout


def simulate(step, policy, initial, phases):
    positions, velocities = initial
    history, feedback = [positions], []
    for phase in phases:
        tilt = positions[TORSO, :, 0] - positions[HIP, :, 0]
        tilt_rate = velocities[TORSO, :, 0] - velocities[HIP, :, 0]
        observation = torch.cat((phase.expand(BATCH, 2), tilt[:, None], tilt_rate[:, None]), dim=1)
        commands = policy(observation).T
        positions, velocities = step(positions, velocities, commands)
        history.append(positions)
        feedback.append(observation)
    return torch.stack(history), torch.stack(feedback)


def check_gait(trace):
    if not torch.isfinite(trace).all() or trace[:, HIP, :, 1].min() < .55:
        raise AssertionError("the walker lost its upright gait")
    distance = trace[-1, HIP, :, 0] - trace[0, HIP, :, 0]
    left = trace[:, LEFT_FOOT, :, 1]
    right = trace[:, RIGHT_FOOT, :, 1]
    left_support = (left <= .06) & (right > .105)
    right_support = (right <= .06) & (left > .105)
    support = left_support.to(torch.int8) - right_support.to(torch.int8)
    switches = []
    for lane in support.T:
        stance = lane[lane != 0]
        switches.append(int((stance[1:] != stance[:-1]).sum()))
    if (distance < .4).any() or min(switches) < 2:
        raise AssertionError(f"expected forward motion and alternating foot support, got {distance.tolist()}, {switches}")
    return distance, switches


def train_check(rollout, policy, readout, initial, feedback):
    def evaluate():
        commands = policy(feedback).transpose(1, 2)
        _, (hip, horizontal_speed) = rollout(initial, commands)
        displacement = hip - initial[0][HIP]
        observation = torch.stack((displacement[..., 0], horizontal_speed, displacement[..., 1]), dim=-1)
        return readout(observation)

    with torch.no_grad():
        target = evaluate() + .05

    def objective():
        return (evaluate() - target).square().mean()

    initial_loss = objective()
    initial_loss.backward()
    gradient = policy.weight.grad
    if not torch.isfinite(gradient).all() or gradient.abs().max() <= 1e-5:
        raise AssertionError("the loss did not produce a usable policy gradient")

    index = int(gradient.abs().argmax())
    analytic = gradient.flatten()[index].item()
    parameter = policy.weight.view(-1)
    delta = .0004
    with torch.no_grad():
        original = parameter[index].item()
        try:
            parameter[index] = original + delta
            positive = objective().item()
            parameter[index] = original - delta
            negative = objective().item()
        finally:
            parameter[index] = original
    numerical = (positive - negative) / (2 * delta)
    if not isclose(analytic, numerical, rel_tol=.06, abs_tol=2e-5):
        raise AssertionError(f"policy gradient {analytic:.6g} disagrees with finite difference {numerical:.6g}")

    optimizer = torch.optim.SGD(policy.parameters(), lr=.01 / gradient.norm().item())
    optimizer.step()
    with torch.no_grad():
        updated_loss = objective().item()
    if updated_loss >= initial_loss.item():
        raise AssertionError(f"the policy update increased the loss to {updated_loss:.6g}")
    return analytic, numerical, initial_loss.item(), updated_loss


def play_walker(trace, validation, frame_limit):
    poses = trace[:, :, 0].tolist()
    flags = direct.WindowCreateFlags.DEFAULT
    if validation:
        flags |= direct.WindowCreateFlags.ENABLE_VALIDATION
    window = direct.Window(flags, title="Differentiable walker", width=1000, height=600)
    scene = pyscene.Scene()
    mesh = scene.add_mesh(geom.PolygonMesh.cuboid())

    def material(color):
        return (scene.add_material("pbr").set_param("baseColorFactor", (*color, 1))
                .set_param("metallicFactor", 0.).set_param("roughnessFactor", .7))

    def box(surface, placement=None):
        node = scene.add_apply().set(surface)
        if placement is not None:
            node.set(placement)
        return node.then(mesh)

    torso = material((.70, .79, .88))
    hip = material((.27, .35, .44))
    left = material((.15, .64, .66))
    right = material((.93, .45, .18))
    floor = material((.16, .20, .25))
    marks = material((.31, .39, .46))
    runway = scene.add_parallel()
    runway.add(box(floor, scene.add_transform().scale(2.7, 1.35, .05).translate(.4, 0, -.025)))
    for index in range(-3, 7):
        tick = scene.add_transform().scale(.012, .12, .004).translate(index * .25, -.47, .002)
        runway.add(box(marks, tick))

    # Values are the proximal joint, distal joint, sideways offset, width and depth.
    segments = (
        (HIP, TORSO, 0., .19, .24, torso),
        (HIP, LEFT_KNEE, .085, .085, .095, left),
        (LEFT_KNEE, LEFT_FOOT, .085, .062, .075, left),
        (HIP, RIGHT_KNEE, -.085, .085, .095, right),
        (RIGHT_KNEE, RIGHT_FOOT, -.085, .062, .075, right),
    )
    parts = [box(surface) for *_, surface in segments]
    subpass = window.add_render_pass().add_subpass()
    subpass.clear_color((.024, .036, .058, 1))
    graph, stage, pelvis, left_foot, right_foot, *limbs = scene.create_drawables(
        window, [runway, box(hip), box(left), box(right), *parts], subpass)
    graph.camera((.95, -2.18, 1.04), (.4, 0, .43))

    def draw_box(drawable, frame, x, y, z, width, depth, height):
        drawable.draw(frame, ((width, 0, 0, 0), (0, depth, 0, 0), (0, 0, height, 0), (x, y, z, 1)))

    start = perf_counter()
    period = (len(poses) - 1) * DT + .3
    frames = 0
    try:
        while frame_limit is None or frames < frame_limit:
            window.poll_events()
            if window.should_close():
                break
            pose = poses[min(int(((perf_counter() - start) % period) / DT), len(poses) - 1)]
            with direct.DrawScope(window) as frame:
                stage.draw(frame)
                x, z = pose[HIP]
                draw_box(pelvis, frame, x, 0, z, .16, .28, .10)
                for drawable, joint, y in ((left_foot, LEFT_FOOT, .085), (right_foot, RIGHT_FOOT, -.085)):
                    x, z = pose[joint]
                    draw_box(drawable, frame, x + .037, y, z - .027, .17, .105, .066)
                for drawable, (a, b, y, width, depth, _) in zip(limbs, segments):
                    x0, z0 = pose[a]
                    x1, z1 = pose[b]
                    dx, dz = x1 - x0, z1 - z0
                    scale = width / hypot(dx, dz)
                    drawable.draw(frame, (
                        (dz * scale, 0, -dx * scale, 0), (0, depth, 0, 0), (dx, 0, dz, 0),
                        ((x0 + x1) / 2, y, (z0 + z1) / 2, 1),
                    ))
            frames += 1
    finally:
        window.wait_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true", help="Enable Vulkan validation")
    parser.add_argument("--cuda", action="store_true", help="Keep simulation and controller tensors on one NVIDIA GPU")
    playback = parser.add_mutually_exclusive_group()
    playback.add_argument("--headless", action="store_true", help="Run the checks without opening a window")
    playback.add_argument("--frames", type=int, help="Close the replay after this many rendered frames")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")

    device = direct.Device(validation=args.validation)
    if args.cuda:
        ordinal = device.cuda_sharing.device_index
        if ordinal is None:
            parser.error(device.cuda_sharing.unavailable_reason)
        torch_device = torch.device("cuda", ordinal)
    else:
        torch_device = torch.device("cpu")
    model = walker()
    rest = torch.tensor(model.rest_positions, dtype=torch.float32, device=torch_device)
    positions = rest[:, None, :].expand(-1, BATCH, -1)
    velocities = torch.zeros_like(positions)
    velocities[:, :, 0] = rest.new_tensor([.145, .155])
    initial = positions, velocities
    x = tensor.input("positions", tuple(positions.shape))
    v = tensor.input("velocities", tuple(velocities.shape))
    action = tensor.input("commands", (model.action_count, BATCH))
    next_state = model.step(x, v, action, DT)
    step = tensor.as_torch(device, [x, v, action], next_state, cuda_shared=args.cuda)
    phases = rest.new_tensor([(sin(tau*STRIDE_HZ*i*DT), cos(tau*STRIDE_HZ*i*DT)) for i in range(360)])
    policy, readout = networks()
    policy.to(torch_device)
    readout.to(torch_device)

    with torch.no_grad():
        trace, feedback = simulate(step, policy, initial, phases)
    distance, switches = check_gait(trace)
    print(f"Hip travel over {len(phases) * DT:g} s (m)  {[round(float(x), 3) for x in distance]}")
    print(f"Foot support switches  {switches}")
    observations = (next_state[0][HIP], next_state[1][HIP, :, 0])
    rollout = tensor.compile_rollout(device, (x, v), action, next_state, observations=observations,
                                    cuda_shared=args.cuda).as_torch()
    training_feedback = feedback[:ceil(1 / (STRIDE_HZ * DT))]
    analytic, numerical, before, after = train_check(rollout, policy, readout, initial, training_feedback)
    print(f"Policy gradient over {len(training_feedback)} steps  {analytic:.6g} (finite difference {numerical:.6g})")
    print(f"Loss after one SGD update  {before:.6g} → {after:.6g}")
    if not args.headless:
        play_walker(trace, args.validation, args.frames)


if __name__ == "__main__":
    main()
