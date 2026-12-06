# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Replay fixed policies on the original Hotfish Blender character."""

import argparse
from math import cos, sin
from pathlib import Path
from time import perf_counter

import numpy as np

from hotfish import canvas, direct, pyscene
from walker import DT, GOAL, REPLAY_NOISE, REPLAY_WALK_DELAY, Walker, load_snapshot, make_model


HERE = Path(__file__).resolve().parent
FALL_SETTLE_TICKS = round(0.8 / DT)
BONES = ("LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot")
PARENTS = {
    "Hips": None, "LHipJoint": "Hips", "LeftUpLeg": "LHipJoint", "LeftLeg": "LeftUpLeg", "LeftFoot": "LeftLeg",
    "RHipJoint": "Hips", "RightUpLeg": "RHipJoint", "RightLeg": "RightUpLeg", "RightFoot": "RightLeg",
}


def multiply(a, b):
    av, bv = np.asarray(a[:3]), np.asarray(b[:3])
    xyz = a[3] * bv + b[3] * av + np.cross(av, bv)
    return (*xyz, a[3] * b[3] - float(np.dot(av, bv)))


def conjugate(q):
    return (-q[0], -q[1], -q[2], q[3])


class Character:
    def __init__(self, rigs):
        self.rigs = rigs
        rest = {name: rigs[0].joint_pose(name) for name in PARENTS}
        globals = {}
        self.axis = {}
        for name, parent in PARENTS.items():
            local = rest[name].rotation
            world = local if parent is None else multiply(globals[parent], local)
            globals[name] = world
            self.axis[name] = np.asarray(multiply(multiply(conjugate(world), (1, 0, 0, 0)), world)[:3])
        self.rest = rest

    def pose(self, qpos):
        for name, angle in zip(("Hips", *BONES), qpos[2:]):
            rest = self.rest[name]
            rotation = multiply(rest.rotation, (*tuple(self.axis[name] * sin(angle / 2)), cos(angle / 2)))
            x, y, z = rest.translation
            translation = (x, y, z + qpos[1]) if name == "Hips" else (x, y, z)
            pose = pyscene.JointPose(translation, rotation, rest.scale)
            for rig in self.rigs:
                rig.set_joint_pose(name, pose)

    def record(self, frame):
        for rig in self.rigs:
            rig.record(frame)


class Replay:
    def __init__(self, checkpoint, seconds, seed):
        self.path = checkpoint
        self.ticks = round(seconds / DT)
        self.end_tick = self.ticks
        self.seed = seed
        self.env = Walker(make_model())
        self.env.reset(seed, walking=False, delay=REPLAY_WALK_DELAY, noise=0)
        self.snapshot = None
        self.accumulator = 0.0
        self.revision = 0

    def advance(self, elapsed):
        if self.snapshot is None or self.env.steps >= self.end_tick:
            try:
                self.snapshot = load_snapshot(self.path)
            except FileNotFoundError:
                if self.snapshot is None:
                    return
            walking = self.snapshot.phase == "walk"
            self.obs = self.env.reset(self.seed, walking, delay=REPLAY_WALK_DELAY, noise=REPLAY_NOISE if walking else 1)
            self.end_tick = self.ticks
            self.revision += 1
            self.accumulator = 0.0
            print(f"Replay {self.revision} \u00b7 {self.snapshot.phase} policy {self.snapshot.update} "
                  f"\u00b7 up to {self.ticks * DT:.1f} simulated seconds", flush=True)
        self.accumulator += min(elapsed, 0.20)
        while self.accumulator >= DT and self.env.steps < self.end_tick:
            upright = self.env.fallen_at is None
            action = self.snapshot.action(self.obs) if upright else np.zeros(len(BONES))
            self.obs, _, fell = self.env.step(action)
            self.accumulator -= DT
            if upright and fell:
                # Let the body fall to the floor under gravity before restarting.
                self.end_tick = min(self.ticks, self.env.steps + FALL_SETTLE_TICKS)

    def bindings(self, live=False):
        env = self.env
        if self.snapshot is None:
            phase = "Awaiting first policy"
            status = "The trainer will publish the first policy" if live else "Waiting for a checkpoint"
            time, score = "Waiting", ""
        else:
            snapshot = self.snapshot
            phase = f"Replaying {snapshot.phase} policy #{snapshot.update}"
            if env.fallen_at is not None:
                status = f"Fell at {env.fallen_at:.1f} s"
            elif env.goal_at is not None:
                status = "Target reached \u00b7 stand command"
            else:
                status = "Walk command" if env.command else "Stand command"
            time = f"{env.steps * DT:04.1f} / {self.ticks * DT:.0f} s"
            score = (f"Validated hold  {snapshot.upright:.1f} s" if snapshot.phase == "stand"
                     else f"Validated avg  {snapshot.distance:.2f} m")
        muscles = {f"muscle{i}": float(value * 82) for i, value in enumerate(env.data.act)}
        return dict(phase=phase, status=status, time=time, score=score,
                    travel=f"{env.distance:+.2f} m", goal=f"Target  {GOAL:.1f} m",
                    work=f"{env.work:.0f} J", **muscles)


def add_viewer_arguments(parser):
    parser.add_argument("--model", type=Path, default=HERE.parent / "basic-male-cc.blend")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--seed", type=int, default=1002, help="fixed starting perturbation for replay")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--validation", action="store_true")


def run_viewer(args, checkpoint, training=None):
    if not np.isfinite(args.seconds) or args.seconds < DT:
        raise SystemExit("--seconds must be finite and at least one simulation tick")
    replay = Replay(checkpoint, args.seconds, args.seed)
    flags = direct.WindowCreateFlags.ENABLE_VALIDATION if args.validation else direct.WindowCreateFlags.DEFAULT
    window = direct.Window(flags, title="Learning to walk", width=1280, height=720)
    scene = pyscene.Scene()
    body = scene.load_blender(args.model)
    horizon = scene.add_horizon(scene.add_material("skybox"))
    render_pass = window.add_render_pass()
    builder = scene.add_renderer()
    horizon_id, body_id = builder.add_drawable(horizon), builder.add_drawable(body)
    graph = builder.create(window, render_pass)
    character = Character([graph.rig(body_id, index) for index in range(graph.rig_count(body_id))])
    background, figure = graph.drawable(horizon_id), graph.drawable(body_id)
    scene_pass = render_pass.get_subpass(render_pass.subpass_count() - 1)
    document = canvas.Canvas.load(HERE / "hud.xml")
    renderer = canvas.CanvasRenderer(document, window, scene_pass, render_pass.add_subpass(), render_pass.add_subpass())

    frames, previous = 0, perf_counter()
    try:
        while args.frames is None or frames < args.frames:
            window.poll_events()
            if window.should_close():
                break
            if training is not None:
                training.poll()
            now = perf_counter()
            replay.advance(now - previous)
            previous = now
            y = -replay.env.distance
            graph.camera((2.55, y - 3.45, 1.85), (-0.30, y, 0.93))
            character.pose(replay.env.data.qpos)
            transform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, y, 0, 1))
            bindings = replay.bindings(live=training is not None)
            bindings.update(training.bindings() if training is not None else {"training_visible": False})
            with direct.DrawScope(window) as frame:
                character.record(frame)
                renderer.update(frame, bindings)
                background.draw(frame)
                figure.draw(frame, transform)
                renderer.draw(frame)
            if frames == 0 and training is not None:
                training.start()
            frames += 1
    finally:
        window.wait_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("walker-best.npz"))
    add_viewer_arguments(parser)
    args = parser.parse_args()
    run_viewer(args, args.checkpoint)


if __name__ == "__main__":
    main()
