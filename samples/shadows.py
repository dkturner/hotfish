# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Cast a moving cutout's shadow across a rippling B-spline sheet.

Middle-drag to orbit, scroll to zoom, Space to pause, S to toggle shadows
and F to switch between hard and filtered shadows.
"""

import argparse
from math import cos, dist, sin
import struct
from time import perf_counter

from hotfish import direct, geom, physics, pyscene, tensor
from gltf_materials import import_panel


def make_sheet(scene, device, resolution):
    model = physics.Model()
    body = model.add_shell(geom.BSplineSurface.rectangle(5, 4, spans=(3, 3), degree=2))
    world = model.compile(device)
    sheet = world.sample_surface(body, resolution=resolution)
    mesh = scene.add_triangle_mesh(sheet.rest_positions, sheet.triangles, normals=sheet.rest_normals)
    return sheet, mesh


def lattice(scene):
    """Tile a star and diamond cutout across the two UV strips of the skinned panel."""
    pixels = []
    for j in range(256):
        for i in range(128):
            x, y = abs(i%64-31.5), abs(j%64-31.5)
            # Two overlapping squares form each eight-pointed star.
            star = min(max(x, y), (x+y)/2**.5)
            edge = min(star-17, 64-x-y-14)
            rim = min(i, 127-i, j, 255-j)
            brass = rim < 3 or 0 <= edge < 2
            color = (253, 183, 77) if brass else (22, 108, 123)
            pixels.append((*color, 255 if rim < 6 or edge >= 0 else 0))
    return import_panel(scene, {"alphaMode": "MASK", "doubleSided": True, "pbrMetallicRoughness": {
        "baseColorTexture": {"index": 0}, "metallicFactor": .15, "roughnessFactor": .45}},
        [pixels], skinned=True, texture_width=128)


def settings(filtered):
    return pyscene.ShadowSettings(resolution=2048, slope_bias=3, filter_radius=1 if filtered else 0)


def make_scene(device, mode, target=None):
    group = device.add_resource_group()
    scene = pyscene.Scene()
    scene.shadow_mode = mode
    scene.shadow_settings = settings(True)
    builder = scene.add_renderer()
    sun = scene.add_light("Sun", direction=(1.32, -.35, -1), intensity=4.5, casts_shadows=True)
    builder.add_drawable(sun)
    builder.add_drawable(scene.add_light("Fill", direction=(-.5, -.2, -1), color=(.6, .76, 1.), intensity=.7))

    floor = scene.add_triangle_mesh([(-12, -10, -.3), (15, -10, -.3), (15, 17, -.3), (-12, 17, -.3)],
                                    [(0, 1, 2), (0, 2, 3)], normals=[(0, 0, 1)]*4)
    slate = scene.add_material("pbr").set_param("baseColorFactor", (.035, .06, .10, 1.))
    slate.set_param("metallicFactor", 0.).set_param("roughnessFactor", .85)
    base = builder.add_drawable(scene.add_apply().set(slate).then(floor))
    sheet, mesh = make_sheet(scene, device, (96, 72))
    paper = scene.add_material("pbr").set_param("baseColorFactor", (.78, .68, .51, 1.))
    paper.set_param("metallicFactor", 0.).set_param("roughnessFactor", .85)
    receiver = builder.add_drawable(scene.add_apply().set(paper).then(mesh))
    caster = builder.add_drawable(lattice(scene))

    # Evaluate the wave and its normal together. Only the time changes on the CPU.
    shape = sheet.positions.view.shape
    positions, normals = tensor.Tensor(group, shape), tensor.Tensor(group, shape)
    src, time = tensor.input("sheet", shape), tensor.parameter("time")
    x, y = src[:, 0], src[:, 1]
    phase = 3*x + 1.5*y - 2*time
    amplitude = .08
    slope = amplitude*tensor.cos(phase)
    normal = tensor.stack([-3*slope, -1.5*slope, tensor.full(x.shape, 1.)])
    wave = tensor.compile(group, [src, time], [tensor.stack([x, y, amplitude*tensor.sin(phase)]),
                                               normal/tensor.norm(normal, axis=1)[:, None]])
    builder.bind_vertex_buffer(mesh, "position", positions.view)
    builder.bind_vertex_buffer(mesh, "normal", normals.view)
    graph = builder.create(group, target) if target else builder.create(group)
    rig = graph.rig(caster)
    objects = [graph.drawable(i) for i in (base, receiver, caster)]

    def draw(frame, t):
        pose = rig.joint_pose("rail")
        pose.translation = (1.45 + .42*sin(t), 2.18 + .45*cos(.8*t), 1.38 + .16*sin(.7*t))
        rig.set_joint_pose("rail", pose)
        rig.record(frame)
        sheet.record(frame)
        wave.record(frame, [sheet.positions.view, t], [positions.view, normals.view])
        for drawable in objects:
            drawable.draw(frame)

    return graph, sun, draw


def display(window, mode, frames):
    graph, sun, draw = make_scene(window, mode)
    eye, aim = (4.6, -2.95, 5.96), (2.5, 2, .36)
    graph.camera(eye, aim)
    orbit = pyscene.OrbitControl(graph, dist(eye, aim))
    paused, filtered = False, True
    t, shown, last = 0., 0, perf_counter()
    while not window.should_close() and (frames is None or shown < frames):
        window.poll_events()
        orbit.update()
        for event in window.input_events():
            key = event.data
            if isinstance(key, direct.KeyEvent) and key.action == direct.KeyAction.PRESS:
                if key.key == direct.Key.SPACE:
                    paused = not paused
                elif key.key == direct.Key.S:
                    sun.casts_shadows = not sun.casts_shadows
                elif key.key == direct.Key.F:
                    filtered = not filtered
                    graph.shadow_settings = settings(filtered)
        now = perf_counter()
        if not paused:
            t += 1/60 if frames else now-last
        last = now
        with direct.DrawScope(window) as frame:
            draw(frame, t)
        shown += 1


def check(device, mode, fixed_bounds=False):
    group = device.add_resource_group()
    scene = pyscene.Scene()
    scene.shadow_mode = mode
    scene.shadow_settings = pyscene.ShadowSettings(resolution=256, filter_radius=0)
    light = scene.add_light(direction=(1, 0, -1), casts_shadows=True)
    # The opaque half of each strip is exactly at the default glTF cutoff.
    row = [(255, 255, 255, 255)]*8 + [(255, 255, 255, 0)]*8
    panel = import_panel(scene, {"alphaMode": "MASK", "pbrMetallicRoughness": {
        "baseColorTexture": {"index": 0}, "baseColorFactor": [1, 1, 1, .5]}}, [row], skinned=True)

    sheet, mesh = make_sheet(scene, device, (32, 24))
    shape = (len(sheet.rest_positions), 3)
    vertices = tensor.Tensor(group, shape)
    direction = tensor.Tensor(group, shape)
    direction.view.buffer.set_data(0, struct.pack("=3f", 1, 0, 0)*shape[0])
    src, axis, dx = tensor.input("sheet", shape), tensor.input("axis", shape), tensor.parameter("dx")
    move = tensor.compile(group, [src, axis, dx], [src + axis*dx])

    size = 193
    image = group.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(group, (size, size, 4), host_visible=True)
    builder = scene.add_renderer()
    receiver = builder.add_drawable(mesh)
    caster = builder.add_drawable(panel)
    builder.add_drawable(light)
    builder.bind_vertex_buffer(mesh, "position", vertices.view)
    try:
        builder.set_mesh_bounds(mesh, (1, 0, 0), (-1, 1, 1))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted inverted bounds")
    if fixed_bounds:
        builder.set_mesh_bounds(mesh, (-10, 0, -1), (15, 4, 1))
    graph = builder.create(group, group.add_render_pass(image))
    rig = graph.rig(caster)

    def render(shift):
        pose = rig.joint_pose("rail")
        pose.translation = (shift, 2, 2.5)
        rig.set_joint_pose("rail", pose)
        center = shift + 2.5
        graph.camera((center, 2, 5), (center, 2, 0), (0, 1, 0))
        with direct.DrawScope(device) as frame:
            sheet.record(frame)
            move.record(frame, [sheet.positions.view, direction.view, shift], [vertices.view])
            rig.record(frame)
            graph.drawable(receiver).draw(frame)
            graph.drawable(caster).draw(frame)
            tensor.copy_from_image(frame, image, pixels.view)
            frame.submit().wait()
        # Read only the rendered pixels. The geometry stays on the device.
        at = graph.screen_coordinate(center, 2, 0)
        scan = pixels.view.buffer.get_data(int(at.y)*size*16, size*16)
        red = [r for r, g, b, a in struct.iter_unpack("=4f", scan)]
        probes = [red[int(graph.screen_coordinate(center+x, 2, 0).x)] for x in (-.75, -.25, .25, .75)]
        return probes, red

    for shift in (-9., 9.):
        probes, hard = render(shift)
        if not (max(probes[::2]) < .002 and min(probes[1::2]) > .1):
            raise AssertionError((mode, shift, "cutout", probes))

    graph.shadow_settings = pyscene.ShadowSettings(resolution=256, slope_bias=4, filter_radius=2)
    probes, soft = render(9.)
    if not any(.01 < s < .9*h for h, s in zip(hard, soft)):
        raise AssertionError("PCF did not soften the shadow")
    graph.shadow_settings = pyscene.ShadowSettings(resolution=256, depth_bias=1)
    probes, _ = render(9.)
    if min(probes) < .1:
        raise AssertionError(("depth bias", probes))
    for settings in (dict(resolution=512), dict(filter_radius=5), dict(depth_bias=-1), dict(slope_bias=float("nan"))):
        try:
            graph.shadow_settings = pyscene.ShadowSettings(**({"resolution": 256} | settings))
        except (ValueError, RuntimeError):
            continue
        raise AssertionError(settings)
    print(mode.name, "fixed sheet bounds" if fixed_bounds else "GPU bounds", "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", "--headless", action="store_true", help="Run the offscreen shadow checks")
    parser.add_argument("--deferred", action="store_true", help="Use deferred lighting in the window")
    parser.add_argument("--frames", type=int, help="Show a fixed number of frames at 60 Hz")
    parser.add_argument("--validation", action="store_true", help="Enable Vulkan validation")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("expected a positive frame count")
    if not args.check:
        options = {"flags": direct.WindowCreateFlags.ENABLE_VALIDATION} if args.validation else {}
        window = direct.Window(title="Hotfish · Shadows", width=1100, height=800, **options)
        mode = pyscene.ShadowMode.DEFERRED if args.deferred else pyscene.ShadowMode.PER_LIGHT
        try:
            display(window, mode, args.frames)
        finally:
            window.wait_idle()
        return 0
    try:
        device = direct.Device(graphics=True, validation=args.validation)
    except RuntimeError as error:
        if str(error) != "no Vulkan graphics and compute device found":
            raise
        print(error)
        return 77
    print(device.adapter.name)
    for mode in (pyscene.ShadowMode.PER_LIGHT, pyscene.ShadowMode.DEFERRED):
        check(device, mode)
    check(device, pyscene.ShadowMode.PER_LIGHT, fixed_bounds=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
