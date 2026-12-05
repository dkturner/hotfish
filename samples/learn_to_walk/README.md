<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

# Learning to walk

The sample trains a 2,421-parameter policy while you watch it on the skinned Blender figure in Hotfish.

## Run from the sample ZIP

Use a Python environment with Hotfish installed. Copy `basic-male-cc.blend` from the source checkout's `samples/` directory into the extracted folder beside `learn_to_walk/`. From the extracted folder, run the following commands.

```sh
python -m pip install "mujoco>=3.3,<4" torch
python learn_to_walk/demo.py
```

You can also pass `--model` followed by the path to the Blender file in your checkout.

## Run from a source checkout

Run the live demo from the repository root.

```sh
python -m pip install 'mujoco>=3.3,<4' torch
cmake -S . -B build/walk-demo -DHOTFISH_BUILD_PYTHON=ON \
  -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build/walk-demo --target _hotfish
PYTHONPATH=build/walk-demo/python python samples/learn_to_walk/demo.py
```

Use the same Python environment for the Hotfish build and the demo. The viewer opens first and starts the PyTorch trainer in a background process. Physics and policy inference run on the CPU. Hotfish renders the character and Canvas panels with Vulkan. Each run saves its best policy under `build/walker-runs/`. Closing the window stops the trainer and keeps the checkpoint.

Pass trainer options after `--`, for example `demo.py -- --envs 16 --walk-updates 40`.

## Training

- **Stand.** Proximal policy optimization trains a 2,406-weight network to stay upright near its starting point under gravity. The reward penalizes drift, muscle activation, and absolute mechanical work. Training advances after it stands for ten seconds in all three validation trials with no more than 25 cm of drift.
- **Walk.** A cross-entropy search fits a 15-weight output branch on the standing policy. It receives a walk command after a short standing interval. The search rewards forward travel, alternating foot support, upright stopping, and lower muscle work. The standing branch still runs on the stand command.

MuJoCo simulates two legs and a rigid upper body with floor contact, friction, and joint limits. The pelvis moves forward, vertically, and in pitch. Each hip, knee, and ankle has two opposing pull-only actuators with activation lag. The network controls their excitation from joint state, torso motion, foot contacts, actuator state, and the walk command. The walking branch combines a gait clock with torso and speed feedback. The clock drives the two legs in opposite phases. The rig retargets those simulated angles to the original Blender figure. Side-to-side balance, steering, and arm control are outside the planar exercise.

This sample uses MuJoCo for articulated contact dynamics. Hotfish's existing rig and Canvas are sufficient for the viewer. A Hotfish-native training backend would need articulated joint constraints, stable frictional contacts, and a batched reset and step API.

## Playback

The live training panel shows optimizer updates, sampled steps, value loss, and validation history. It continues to update while the replay panel shows a fixed policy, elapsed time, distance, accumulated work, and muscle activation. Each replay runs for up to 30 simulated seconds. After a fall, the viewer gives the body a brief moment to settle and ends the replay early. The next replay loads the latest best checkpoint. Use the viewer's `--seed` to set the starting perturbation for comparisons.

Use `python samples/learn_to_walk/train.py --checkpoint build/walker-best.npz` to train without a window. To review a saved checkpoint, use `PYTHONPATH=build/walk-demo/python python samples/learn_to_walk/view.py --checkpoint build/walker-best.npz`. The standalone viewer needs MuJoCo and NumPy.

Training is randomized and the result depends on the seed. `--stand-updates`, `--walk-updates`, and `--seed` control how long the trainer searches. The console reports goal arrivals and upright stops separately. The walking search uses independent CPU processes controlled by `--workers`. The trainer can finish its search budget with an intermediate policy, which the viewer can still replay.
