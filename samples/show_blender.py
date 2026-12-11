# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Show a Blender or glTF model under the cloth tutorial's sky, cycling through its poses.

Pass --no-sky to show the model against a plain background instead.

The view transform comes from the file's color management, as Blender shows it: AgX for a new Blender
file. Pass --view to choose another, and --exposure to brighten or darken the view in stops.

The model is lit by its own lights. A model without lights is lit by the cloth tutorial's lights.

Poses come from the file: Blender actions (pose library assets and keyframed actions) or glTF
animations. An animation plays through its keys; each pose, and the end of each animation, holds
for a moment before blending into the next.
"""

import argparse
from bisect import bisect_right
from math import hypot
from pathlib import Path
import time

from hotfish import direct, pyscene

DEFAULT_MODEL = Path(__file__).with_name("basic-male-cc.blend")
VIEWS = {"none": pyscene.ViewTransform.NONE, "standard": pyscene.ViewTransform.STANDARD,
         "agx": pyscene.ViewTransform.AGX, "neutral": pyscene.ViewTransform.KHRONOS_PBR_NEUTRAL}
CAMERA = (2.15, -3.35, 1.9)
TARGET = (0, 0, 0.9)


def make_background(scene, sky=True, lights=True):
    """The sky and lights of make_background in the tutorial's cloth example, each optional."""
    background = scene.add_parallel()
    if sky:
        background.add(scene.add_horizon(scene.add_material("skybox")))
    if lights:
        background.add(scene.add_light("Overhead key", color=(1.0, 0.95, 0.85), intensity=3.14,
                                       direction=(0.2, 0.1, -0.99)))
        background.add(scene.add_light("Front fill", intensity=1.3, direction=(0, 1, 0)))
    return background


def find_lights(node):
    """The light nodes in a scene tree."""
    if isinstance(node, pyscene.Light):
        return [node]
    if isinstance(node, pyscene.ContainerBase):
        return [light for child in node.children for light in find_lights(child)]
    return []


def load_model(scene, path):
    if path.suffix.lower() in (".gltf", ".glb"):
        return scene.load_gltf(path)
    return scene.load_blender(path)


def clips(poses):
    """Group poses by source, keeping their order: {name: [index into poses, ...]}."""
    result = {}
    for index, pose in enumerate(poses):
        result.setdefault(pose.name, []).append(index)
    return result


def make_timeline(poses, names, hold, blend):
    """Key times for a looping show of the named clips, as parallel lists of times and pose indices.

    Between two entries the rig blends from one pose to the next; an entry repeated after `hold`
    seconds keeps its pose still.
    """
    sources = clips(poses)
    times, indices = [], []
    now = 0.0
    for name in names:
        keys = sources[name]
        start = now
        for index in keys:
            times.append(start + poses[index].time)
            indices.append(index)
        times.append(times[-1] + hold)
        indices.append(keys[-1])
        now = times[-1] + blend
    times.append(now)  # blend back into the first pose
    indices.append(indices[0])
    return times, indices


class PosePlayer:
    """Plays a timeline on every rig whose poses match the first posed rig's."""

    def __init__(self, rigs, names, hold, blend):
        self.rigs = []
        reference = None
        for rig in rigs:
            poses = rig.poses  # a copy: read it once
            keys = [(pose.name, pose.time) for pose in poses]
            if not poses or (reference is not None and keys != reference):
                continue
            reference = keys
            self.rigs.append((rig, poses))
        self.times, self.indices = ([], [])
        if self.rigs:
            self.times, self.indices = make_timeline(self.rigs[0][1], names, hold, blend)
        self.start = time.perf_counter()

    def update(self):
        if not self.rigs:
            return
        if self.times[-1] <= 0:  # one still pose
            for rig, poses in self.rigs:
                rig.apply_pose(poses[self.indices[0]])
            return
        t = (time.perf_counter() - self.start) % self.times[-1]
        segment = min(bisect_right(self.times, t), len(self.times) - 1) - 1
        t0, t1 = self.times[segment], self.times[segment + 1]
        u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        a, b = self.indices[segment], self.indices[segment + 1]
        for rig, poses in self.rigs:
            rig.blend_poses(poses[a], poses[b], u)


def print_joints(rig):
    depth = []
    for index, (name, parent) in enumerate(zip(rig.joint_names, rig.joint_parents)):
        depth.append(0 if parent < 0 else depth[parent] + 1)
        print(f"{index:4} {'  ' * depth[index]}{name}")


def print_poses(poses):
    for name, keys in clips(poses).items():
        animated = sum(poses[keys[0]].animated)
        if len(keys) == 1:
            print(f"  {name}: pose of {animated} joint(s)")
        else:
            print(f"  {name}: {len(keys)} keys over {poses[keys[-1]].time:.2f} s, {animated} joint(s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", type=Path, default=DEFAULT_MODEL,
                        help="Blender, glTF or GLB file to show")
    parser.add_argument("--poses", nargs="+", metavar="NAME", help="Poses or animations to show, in order "
                        "(default: all of them)")
    parser.add_argument("--rest", action="store_true", help="Show the rest pose only")
    parser.add_argument("--hold", type=float, default=1.0, help="Seconds to hold each pose (default 1)")
    parser.add_argument("--blend", type=float, default=0.6,
                        help="Seconds to blend from one pose to the next (default 0.6)")
    parser.add_argument("--camera", nargs=3, type=float, default=CAMERA, metavar=("X", "Y", "Z"),
                        help="Camera position")
    parser.add_argument("--target", nargs=3, type=float, default=TARGET, metavar=("X", "Y", "Z"),
                        help="Point the camera looks at")
    parser.add_argument("--no-sky", action="store_true", help="Leave out the sky, showing a plain background")
    parser.add_argument("--view", choices=VIEWS, help="View transform (default: the file's)")
    parser.add_argument("--exposure", type=float, help="View exposure in stops (default: the file's)")
    parser.add_argument("--list-joints", action="store_true", help="Print the joint hierarchy of the first rig")
    parser.add_argument("--frames", type=int, help="Render this many frames, then exit")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.hold < 0 or args.blend < 0:
        parser.error("--hold and --blend cannot be negative")

    window = direct.Window(title=f"Hotfish · {args.model.name}", width=1200, height=750)
    scene = pyscene.Scene()
    model_node = load_model(scene, args.model)
    if args.view:
        scene.view_settings = scene.view_settings.replace(transform=VIEWS[args.view])
    if args.exposure is not None:
        scene.view_settings = scene.view_settings.replace(exposure=args.exposure)
    lights = find_lights(model_node)
    background_node = make_background(scene, sky=not args.no_sky, lights=not lights)
    builder = scene.add_renderer()
    background_id = builder.add_drawable(background_node)
    model_id = builder.add_drawable(model_node)
    graph = builder.create(window)
    background, model = graph.drawable(background_id), graph.drawable(model_id)

    rigs = [graph.rig(model_id, i) for i in range(graph.rig_count(model_id))]
    view = graph.view_settings
    print(f"{args.model.name}: {len(rigs)} rig(s)" + (f", {len(rigs[0].joint_names)} joints" if rigs else "")
          + f", {len(lights) or 'no'} light(s), view {view.transform.name.lower()}"
          + (f" at {view.exposure:+g} stops" if view.exposure else ""))
    player = None
    if rigs:
        if args.list_joints:
            print_joints(rigs[0])
        poses = next((rig.poses for rig in rigs if rig.poses), [])
        available = list(clips(poses))
        print(f"{len(available)} pose source(s)" + (":" if available else ""))
        print_poses(poses)
        names = args.poses or available
        missing = [name for name in names if name not in available]
        if missing:
            parser.error(f"no pose named {', '.join(missing)}")
        if names and not args.rest:
            player = PosePlayer(rigs, names, args.hold, args.blend)

    graph.camera(tuple(args.camera), tuple(args.target))
    orbit = pyscene.OrbitControl(graph, hypot(*(c - t for c, t in zip(args.camera, args.target))))

    shown = 0
    try:
        while not window.should_close() and (args.frames is None or shown < args.frames):
            window.poll_events()
            orbit.update()
            if player:
                player.update()
            with direct.DrawScope(window) as frame:
                # Skinning runs every frame; it uploads the CPU pose the player set.
                for rig in rigs:
                    rig.record(frame)
                background.draw(frame)
                model.draw(frame)
            shown += 1
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
