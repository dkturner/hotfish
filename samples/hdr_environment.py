# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""HDR studio with a roughness sweep. Supply a Radiance .hdr panorama or use the built-in studio."""

import argparse
import math
from pathlib import Path
import struct

from hotfish import direct, pyscene, tensor


def studio(resolution=128):
    """Generate a linear panorama with three softboxes and a dim horizon."""
    rgb = []
    for j in range(128):
        latitude = math.pi * (.5 - (j+.5)/128)
        z = math.sin(latitude)
        for i in range(256):
            azimuth = 2*math.pi*((i+.5)/256 - .5)
            x = math.cos(azimuth)*math.cos(latitude)
            y = math.sin(azimuth)*math.cos(latitude)
            if y < 0 and -.78 < x < -.18 and .04 < z < .58:
                rgb.extend((13, 9, 5))
            elif x > .7 and -.58 < y < -.43 and -.25 < z < .66:
                rgb.extend((2, 6, 14))
            elif z > .9 and abs(x) < .35 and abs(y) < .08:
                rgb.extend((5, 6, 7))
            else:
                light = .04 + .15*max(z, 0) + .025*(1-z*z)
                rgb.extend((light*.65, light*.8, light))
    return pyscene.Environment.from_rgb(256, 128, rgb, resolution=resolution)


def sphere(scene):
    positions, triangles = [], []
    rings, sides = 48, 96
    for j in range(rings+1):
        theta = math.pi*j/rings
        for i in range(sides):
            phi = 2*math.pi*i/sides
            positions.append((math.sin(theta)*math.cos(phi), math.sin(theta)*math.sin(phi), math.cos(theta)))
            if j < rings:
                a, b = j*sides+i, j*sides+(i+1)%sides
                if j > 0:
                    triangles.append((a, a+sides, b))
                if j < rings-1:
                    triangles.append((b, a+sides, b+sides))
    return scene.add_triangle_mesh(positions, triangles, normals=positions)


def sweep(scene):
    root = scene.add_parallel()
    ball = sphere(scene)
    for row, metal in enumerate((1, 0)):
        for col, roughness in enumerate((.05, .23, .45, .7, 1)):
            transform = scene.add_transform().scale(.5).translate((col-2)*1.12, 0, .57-row*1.14)
            color = (.91, .56, .23, 1) if metal else (.14, .49, .68, 1)
            material = (scene.add_material("pbr").set_param("baseColorFactor", color)
                        .set_param("metallicFactor", float(metal)).set_param("roughnessFactor", float(roughness)))
            root.add(scene.add_apply().set(transform).set(material).then(ball))
    return root


def headless(device, env, deferred):
    scene = pyscene.Scene()
    scene.environment = env
    scene.shadow_mode = pyscene.ShadowMode.DEFERRED if deferred else pyscene.ShadowMode.PER_LIGHT
    group = device.add_resource_group()
    width, height = 240, 128
    target = group.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    graph, draw = scene.create_drawables(group, [sweep(scene)], group.add_render_pass(target))
    graph.camera((0, -4, 0), (0, 0, 0), (0, 0, 1))
    pixels = tensor.Tensor(group, (height, width, 4), host_visible=True)

    def capture(**settings):
        graph.environment_settings = pyscene.EnvironmentSettings(**settings)
        with direct.DrawScope(device) as frame:
            draw.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
            frame.submit().wait()
        def read(x, y):
            return struct.unpack("=4f", pixels.view.buffer.get_data(16*(int(y)*width + int(x)), 16))[:3]
        def center(x, z):
            p = graph.screen_coordinate(x, 0, z)
            return read(p.x, p.y)
        return [read(0, 0)] + [center(1.12*(i-2), .57-j*1.14) for j in range(2) for i in range(5)]

    baseline = capture()
    dim = capture(intensity=.5)
    hidden = capture(background=False)
    rotated = capture(rotation=math.pi/2)
    if max(hidden[0]) != 0 or max(baseline[0]) <= 0:
        raise AssertionError("background visibility")
    for i, expected in enumerate(baseline):
        for c in range(3):
            if not math.isclose(dim[i][c]*2, expected[c], abs_tol=.001):
                raise AssertionError("linear intensity")
            if i and not math.isclose(hidden[i][c], expected[c], abs_tol=.0001):
                raise AssertionError("background changed shading")
    if max(abs(a-b) for x, y in zip(baseline[1:], rotated[1:]) for a, b in zip(x, y)) < .1:
        raise AssertionError("environment rotation did not affect reflections")
    if abs(baseline[1][0] - baseline[5][0]) < .02 or min(max(c) for c in baseline[1:]) <= 0:
        raise AssertionError(("roughness sweep", baseline))
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panorama", type=Path, nargs="?")
    parser.add_argument("--check", action="store_true", help="Check the built-in studio headlessly")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--no-taa", action="store_true")
    parser.add_argument("--bloom", type=float, default=.14)
    parser.add_argument("--flare", type=float, default=.045)
    parser.add_argument("--rotation", type=float, default=0, help="Studio rotation in radians")
    parser.add_argument("--intensity", type=float, default=1)
    parser.add_argument("--hide-background", action="store_true")
    args = parser.parse_args()
    if args.check:
        try:
            device = direct.Device(graphics=True, validation=args.validation)
        except RuntimeError as error:
            if str(error) == "no Vulkan graphics and compute device found":
                return 77
            raise
        env = studio(32)
        forward, deferred = (headless(device, env, mode) for mode in (False, True))
        for x, y in zip(forward, deferred):
            if not all(math.isclose(a, b, abs_tol=.015, rel_tol=.02) for a, b in zip(x, y)):
                raise AssertionError(("forward/deferred", x, y))
        print(device.adapter.name, "HDR roughness sweep passed")
        return 0

    scene = pyscene.Scene()
    scene.environment = pyscene.Environment(args.panorama) if args.panorama else studio()
    scene.environment_settings = pyscene.EnvironmentSettings(args.intensity, args.rotation, not args.hide_background)
    scene.post_processing = pyscene.PostProcessing(samples=args.samples, temporal_aa=not args.no_taa,
                                                  bloom=args.bloom, lens_flare=args.flare)
    scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.AGX, exposure=.4)
    options = {"flags": direct.WindowCreateFlags.ENABLE_VALIDATION} if args.validation else {}
    window = direct.Window(title="Hotfish · HDR studio", width=1200, height=640, **options)
    group = window.add_resource_group()
    graph, draw = scene.create_drawables(group, [sweep(scene)])
    graph.camera((0, -4, 0), (0, 0, 0), (0, 0, 1))
    while not window.should_close():
        window.poll_events()
        with direct.DrawScope(window) as frame:
            draw.draw(frame)
    window.wait_idle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
