# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Inline ShaderGraph ray queries. Use --software to force the BVH shader,
or --output spheres.ppm to render a single frame without a display.
"""

import argparse
from math import sin
from pathlib import Path
from time import perf_counter

from hotfish import direct, geom, linalg, pyscene, tensor


def build_scene(device, target, software):
    rays = device.ray_scene(software=software)
    floor = geom.TriangleMesh([(-15, -10, 0), (15, -10, 0), (15, 15, 0), (-15, 15, 0)],
                              [(0, 1, 2), (0, 2, 3)])
    rays.add_instance(device.ray_geometry(floor))
    sphere = direct.RayGeometry.sphere((0, 0, 0), 1)
    for x, y, radius, material in [(-1.35, .2, .78, 1), (.45, .55, 1.02, 2), (1.4, -.7, .45, 3)]:
        pose = linalg.Mat4f.identity()
        pose[0].x = pose[1].y = pose[2].z = radius
        pose[3].x, pose[3].y, pose[3].z = x, y, radius
        rays.add_instance(sphere, pose, material=material)
    rays.build()
    print(device.adapter.name, "·", "Vulkan ray queries" if rays.native else "shader BVH")

    g = pyscene.ShaderGraph()
    light = g.constant((-3, -4, 6))

    def shade(ray, hit):
        p = hit.position
        checker = g.mod(g.floor(p[0]) + g.floor(p[1]), 2)
        tiles = g.mix((.20, .26, .36), (.65, .73, .82), checker)
        paint = g.mix((.94, .18, .055), (.08, .65, .69), g.step(1.5, hit.material))
        paint = g.mix(paint, (1., .62, .08), g.step(2.5, hit.material))
        albedo = g.mix(tiles, paint, g.step(.5, hit.material))
        to_light = g.normalize(light - p)
        diffuse = g.max(0, g.dot(hit.normal, to_light))
        specular = g.pow(g.max(0, g.dot(g.reflect(ray.direction, hit.normal), to_light)), 96)
        lit = albedo * .24 + g.visible(rays, p, light) * (albedo * diffuse + specular)
        sky = g.mix((.75, .88, 1.), (.08, .16, .35), g.smoothstep(-.2, .6, ray.direction[2]))
        return g.mix(sky, lit, hit.hit)

    ray = g.ray(g.camera_position(), g.camera_ray())
    hit = g.trace(rays, ray)
    reflected = g.ray(hit.position, g.reflect(ray.direction, hit.normal))
    bounce = g.trace(rays, reflected)
    fresnel = g.pow(1 + g.dot(hit.normal, ray.direction), 5)
    gloss = g.mix(shade(ray, hit), shade(reflected, bounce), hit.hit * (.20 + .75 * fresnel))
    g.fragment(g.rgba(*g.split(gloss)))

    # A single rasterized quad supplies the camera rays for every pixel.
    scene = pyscene.Scene()
    material = scene.add_technique(g).create_material()
    quad = scene.add_triangle_mesh([(-20, 0, -20), (20, 0, -20), (20, 0, 20), (-20, 0, 20)],
                                   [(0, 1, 2), (0, 2, 3)])
    node = scene.add_apply().set(material).then(quad)
    return scene.create_drawables(device, [node], target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--software", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    width, height = 960, 540
    if args.output:
        device = direct.Device(graphics=True)
        image = device.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
        target = device.add_render_pass(image)
        pixels = tensor.Tensor(device, (height, width, 4), host_visible=True)
    else:
        device = direct.Window(title="Hotfish · Inline ray queries", width=width, height=height)
        target = device.add_render_pass()

    graph, drawable = build_scene(device, target, args.software)
    start = perf_counter()
    while True:
        if not args.output:
            device.poll_events()
            if device.should_close():
                break
        x = 0 if args.output else 2.5 * sin(.5 * (perf_counter() - start))
        graph.camera((x, -6, 2.6), (0, 0, .84))
        with direct.DrawScope(device) as frame:
            drawable.draw(frame)
            if args.output:
                tensor.copy_from_image(frame, image, pixels.view)
                frame.submit().wait()
        if args.output:
            data = memoryview(pixels.view.buffer.get_data()).cast("f")
            rgb = bytes(round(255 * max(0., min(1., c))**(1/2.2)) for i, c in enumerate(data) if i % 4 != 3)
            args.output.write_bytes(f"P6\n{width} {height}\n255\n".encode() + rgb)
            break
    device.wait_idle()


if __name__ == "__main__":
    main()
