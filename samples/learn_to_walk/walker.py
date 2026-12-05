# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""The articulated biped and the checkpoint format shared by training and playback."""

from dataclasses import dataclass
from pathlib import Path
import os
import tempfile

import mujoco
import numpy as np


DT = 0.02
SUBSTEPS = 5
GOAL = 3.0
REPLAY_WALK_DELAY = 0.75
REPLAY_NOISE = 0.45
HIPS_HEIGHT = 1.036
JOINTS = ("left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle")
NEUTRAL = np.array([-0.10, 0.20, -0.10] * 2)


def make_model():
    legs = []
    actuators = []
    sensors = []
    for side, x in (("left", 0.12), ("right", -0.12)):
        legs.append(f"""
        <body name="{side}_thigh" pos="{x} 0 0">
          <joint name="{side}_hip" range="-1.15 1.15" stiffness="5"/>
          <geom type="capsule" fromto="0 0 -0.04 0 0 -0.425" size="0.058" mass="6.0"/>
          <body name="{side}_shin" pos="0 0 -0.47">
            <joint name="{side}_knee" range="-0.025 1.7" stiffness="12" springref="0.16"/>
            <geom type="capsule" fromto="0 0 -0.035 0 0 -0.435" size="0.043" mass="3.0"/>
            <body name="{side}_foot" pos="0 0 -0.47">
              <joint name="{side}_ankle" range="-0.8 0.8" stiffness="8"/>
              <geom type="box" pos="0 -0.065 -0.064" size="0.055 0.146 0.037" mass="1.0"/>
              <site name="{side}_sole" type="box" pos="0 -0.065 -0.10" size="0.058 0.150 0.012"/>
            </body>
          </body>
        </body>
        """)
        sensors.append(f'<touch site="{side}_sole"/>')
        for joint, strength in (("hip", 180), ("knee", 170), ("ankle", 95)):
            for gear in (strength, -strength):
                actuators.append(f'<general joint="{side}_{joint}" gear="{gear}" '
                                 'dyntype="filterexact" dynprm="0.035" ctrlrange="0 1"/>')
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco model="Hotfish sagittal biped">
      <compiler angle="radian"/>
      <option timestep="{DT / SUBSTEPS}" gravity="0 0 -9.81" integrator="implicitfast"
              iterations="12"/>
      <default>
        <joint type="hinge" axis="1 0 0" damping="1.6" armature="0.12"/>
        <geom contype="2" conaffinity="1" friction="0.95 0.01 0.001" solref="0.01 1"/>
      </default>
      <worldbody>
        <geom type="plane" size="0 0 0.1" contype="1" conaffinity="2"/>
        <body name="pelvis" pos="0 0 {HIPS_HEIGHT}">
          <joint name="forward" type="slide" axis="0 -1 0" damping="0" armature="0"/>
          <joint name="rise" type="slide" axis="0 0 1" damping="0" armature="0"/>
          <joint name="pitch" damping="0.4" armature="0"/>
          <geom type="ellipsoid" size="0.17 0.105 0.12" mass="8"/>
          <geom type="capsule" fromto="0 0 0.12 0 0 0.47" size="0.14" mass="27"/>
          <geom type="sphere" pos="0 -0.04 0.74" size="0.104" mass="4"/>
          {''.join(legs)}
        </body>
      </worldbody>
      <actuator>{''.join(actuators)}</actuator>
      <sensor>{''.join(sensors)}</sensor>
    </mujoco>
    """)


class Walker:
    """One independent state. A signed command excites one muscle in each antagonistic pair."""

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)

    def reset(self, seed, walking, delay, noise=1.0):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = noise * rng.uniform(-0.045, 0.045)
        self.data.qpos[3:] = NEUTRAL + noise * rng.uniform(-0.023, 0.023, len(JOINTS))
        self.data.qvel[:] = noise * rng.uniform(-0.045, 0.045, self.model.nv)
        mujoco.mj_forward(self.model, self.data)
        self.walking = walking
        self.delay = delay
        self.stopped_at = None
        self.fallen_at = None
        self.goal_at = None
        self.phase = 0.0
        self.command = 0.0
        self.steps = 0
        self.work = 0.0
        self.activation = 0.0
        self.single_support = np.zeros(2, dtype=int)
        return self.observe()

    @property
    def distance(self):
        return float(self.data.qpos[0])

    @property
    def height(self):
        return HIPS_HEIGHT + float(self.data.qpos[1])

    def observe(self):
        q, v = self.data.qpos, self.data.qvel
        hold = 0.0 if self.stopped_at is None else self.stopped_at
        clock = self.phase * 2 * np.pi
        return np.concatenate((
            [q[1] * 4, q[2] * 2, v[0], v[1], v[2] * 0.2,
             np.clip(self.distance - hold, -1, 1) * (1 - self.command)],
            q[3:], v[3:] * 0.15, self.data.act,
            self.data.sensordata > 2, [self.command, np.sin(clock) * self.command,
                                       np.cos(clock) * self.command],
        )).astype(np.float32)

    def step(self, action):
        # Both muscles are pull-only. Activation persists in MuJoCo across control ticks.
        self.data.ctrl[::2] = np.clip(action, 0, 1)
        self.data.ctrl[1::2] = np.clip(-action, 0, 1)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self.steps += 1
        speed, vertical, pitch_speed = self.data.qvel[:3]
        pitch = self.data.qpos[2]
        contacts = self.data.sensordata > 2
        effort = float(np.mean(self.data.act ** 2))
        power = float(np.abs(self.data.actuator_force * self.data.actuator_velocity).sum())
        self.work += DT * power
        self.activation += effort
        healthy = (0.69 < self.height < 1.24 and abs(pitch) < 0.85
                   and np.isfinite(self.data.qpos).all())
        t = self.steps * DT
        if not healthy and self.fallen_at is None:
            self.fallen_at = t

        if self.command:
            # Speed and alternating support shape the training signal. They apply no forces.
            swing = int(self.phase >= 0.5)
            if np.count_nonzero(contacts) == 1:
                self.single_support += contacts
            feet = self.data.site_xpos
            clock = self.phase * 2 * np.pi
            separation = feet[1, 1] - feet[0, 1]
            stride_error = separation + 0.26 * np.cos(clock)
            swing_height = 0.09 * abs(np.sin(clock))
            lift_error = feet[swing, 2] - feet[1 - swing, 2] - swing_height
            stepping = np.exp(-(stride_error / 0.13) ** 2 - (lift_error / 0.08) ** 2)
            reward = 1.8 * np.clip(speed, -0.7, 1.25) + 0.65 * stepping
            reward += 0.25 * float(contacts[1 - swing])
            reward -= 0.35 * float(not contacts.any()) + 0.09 * abs(vertical) + 0.4
        else:
            hold = 0.0 if self.stopped_at is None else self.stopped_at
            drift = self.distance - hold
            reward = 1.45 * np.exp(-5 * drift ** 2 - 0.65 * speed ** 2)
            reward += 0.1 * np.mean(contacts)
            reward -= 0.22 * abs(self.height - 1.0) + 0.035 * np.linalg.norm(self.data.qpos[3:] - NEUTRAL)
        reward -= 0.22 * pitch ** 2 + 0.01 * abs(pitch_speed) + 0.35 * effort + 0.0012 * power

        if self.walking and self.stopped_at is None and self.distance >= GOAL and healthy:
            self.stopped_at = self.distance
            self.goal_at = t
        self.command = float(self.walking and t >= self.delay and self.stopped_at is None)
        if self.command:
            self.phase = (self.phase + DT * 1.35) % 1.0
        fall_penalty = -1.5 if self.command else -5.0
        return self.observe(), float(reward if healthy else fall_penalty), not healthy


@dataclass
class Snapshot:
    phase: str
    update: int
    score: float
    distance: float
    upright: float
    weights: tuple
    biases: tuple
    gait: np.ndarray | None = None

    def action(self, observations):
        layer = observations.copy() if self.gait is not None else observations
        if self.gait is not None:
            command, sine, cosine = layer[-3:]
            layer[-3:] = 0
            feedback = np.array([command, command * np.clip(0.75 - layer[2], -1, 1),
                                 command * np.clip(layer[1] + layer[4], -1, 1)])
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            layer = np.tanh(layer @ weight.T + bias)
        logits = layer @ self.weights[-1].T + self.biases[-1]
        if self.gait is not None and command:
            common = feedback @ self.gait[[0, 3, 4]]
            alternating = np.array([sine, cosine]) @ self.gait[1:3]
            logits[:3] += common + alternating
            logits[3:] += common - alternating
        return np.tanh(logits)


def publish(path, snapshot):
    fields = {key: getattr(snapshot, key) for key in ("phase", "update", "score", "distance", "upright")}
    for i, (weight, bias) in enumerate(zip(snapshot.weights, snapshot.biases)):
        fields.update({f"weight{i}": weight, f"bias{i}": bias})
    if snapshot.gait is not None:
        fields["gait"] = snapshot.gait
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez(file, **fields)
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as data:
        return Snapshot(str(data["phase"]), int(data["update"]), float(data["score"]),
                        float(data["distance"]), float(data["upright"]),
                        tuple(data[f"weight{i}"] for i in range(3)),
                        tuple(data[f"bias{i}"] for i in range(3)),
                        data["gait"] if "gait" in data else None)
