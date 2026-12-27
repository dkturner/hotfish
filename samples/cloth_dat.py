# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Drape cloth over a walking character using Divide and Truncate.

Try --mode isotropic for the distance-only limiter, or --stage fold for
self-contact without a character. Use --headless for a numerical comparison
and a fixed-rate simulation without a window.
"""

import argparse
from array import array
from itertools import chain
from math import isfinite
from pathlib import Path
import sys

from hotfish import direct, physics, pyscene, tensor

# CMake places the tutorial helpers beside this sample in the build tree.
HERE = Path(__file__).resolve().parent
if not (HERE / "cloth_ogc.py").is_file():
    sys.path.insert(0, str(HERE.parent / "doc" / "tutorial" / "examples"))
from cloth_ogc import Cloth, animate, create_scene, make_fold, make_grid
from cloth_collision import read_fields
from cloth_walk import Walk

CHARACTER = HERE / "basic-male-cc.blend"
FIELDS = HERE / "basic-male-collision.sdf"


def compare_slide(device, relaxation):
    """Slide a point 20 mm along a triangle with a 10 mm gap."""
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (.25, .25, .01)]
    state = tensor.Tensor(device, (4, 3), host_visible=True)
    proposal = tensor.Tensor(device, (4, 3), host_visible=True)
    index = physics.Surface(device, points, [(0, 1, 2)]).index(state, radius=.03)
    start = array("f", chain.from_iterable(points))
    goal = start[:]
    goal[-3] += .02
    proposal.view.buffer.set_data(0, goal)
    for mode in ("isotropic", "planar"):
        state.view.buffer.set_data(0, start)
        graph = tensor.StreamGraph(device)
        graph.stage(index.truncate(proposal, physics.DAT(mode, relaxation)))
        graph.compile().run(device)
        end = memoryview(state.view.buffer.get_data()).cast("f")
        print(f"{mode:9} slide  {1000 * (end[-3] - start[-3]):.3f} mm")


def simulate(device, cells, stage, dat, frames):
    rest, _, faces = make_grid(cells)
    walking = stage == "walk"
    initial = (rest, [(0, 0, 0)] * len(rest)) if walking else make_fold(rest)
    cloth = Cloth(device, rest, *initial, faces, cells, character=walking, dat=dat)
    if walking:
        scene = pyscene.Scene()
        builder = scene.add_renderer()
        character = builder.add_drawable(scene.load_blender(CHARACTER))
        target = device.allocate_image(64, 64)
        renderer = builder.create(device, device.add_render_pass(target))
        rigs = [renderer.rig(character, i) for i in range(renderer.rig_count(character))]
        walk = Walk(device, rigs)
        pose = walk.fixed_step_sampler(cloth.dt)
        cloth.set_obstacles(device, read_fields(FIELDS, rigs[0]), faces)

    steps = round(1 / (60 * cloth.dt))
    for tick in range(frames):
        poses = [pose(tick * steps + i) if walking else None for i in range(steps + 1)]
        frame = device.draw_context()
        cloth.record(frame, poses, floor_only=not walking)
        frame.submit().wait()

    result = tensor.Tensor(device, (len(rest), 3), host_visible=True)
    graph = tensor.StreamGraph(device)
    graph.output(graph.input(cloth.positions), result)
    graph.compile().run(device)
    xyz = memoryview(result.view.buffer.get_data()).cast("f")
    if not all(map(isfinite, xyz)):
        raise ArithmeticError("nonfinite cloth positions")
    print(f"{stage} · {dat.mode} · {frames} frames · lowest vertex {min(xyz[2::3]):.4f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("planar", "isotropic"), default="planar")
    parser.add_argument("--stage", choices=("walk", "fold"), default="walk")
    parser.add_argument("--relaxation", type=float, default=.9, help="Safety factor strictly between 0 and 1")
    parser.add_argument("--cells", type=int, default=32, help="Grid resolution per side")
    parser.add_argument("--frames", type=int, help="Run at a fixed 60 Hz and stop after this many frames")
    parser.add_argument("--headless", action="store_true", help="Print a sliding comparison and run without a window")
    args = parser.parse_args()
    if args.cells < 2 or (args.frames is not None and args.frames < 1):
        parser.error("expected at least two cells and a positive frame count")
    if not 0 < args.relaxation < 1:
        parser.error("--relaxation must be strictly between zero and one")

    dat = physics.DAT(args.mode, args.relaxation)
    if args.headless:
        device = direct.Device(graphics=True)
        compare_slide(device, dat.relaxation)
        simulate(device, args.cells, args.stage, dat, args.frames or 40)
        return

    window = direct.Window(title=f"Hotfish · {dat.mode.title()} DAT", width=1200, height=750)
    stage = "drape" if args.stage == "walk" else "fold"
    character, fields = (CHARACTER, FIELDS) if stage == "drape" else (None, None)
    scene = create_scene(window, stage, character, fields, args.cells, dat=dat)
    animate(window, scene, stage, args.frames)


if __name__ == "__main__":
    main()
