# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Six ShaderGraph materials in the same rotating studio. Use --output for a headless PPM."""

import argparse
from array import array
import math
from pathlib import Path
import time

from hotfish import direct, pyscene, tensor
from hdr_environment import sphere, studio


def velvet(g):
    return g.pbr((.32, .012, .045), metallic=0, roughness=.76, modifiers=[
        g.sheen(color=(1, .42, .53), roughness=.55, weight=g.param("nap", .83)),
    ])


def brass(g):
    return g.pbr((.94, .52, .14), metallic=1, roughness=.27, modifiers=[
        g.anisotropy(strength=.88, rotation=.45, tangent=(0, 0, 1)),
    ])


def paint(g):
    return g.pbr((.012, .29, .34), metallic=.58, roughness=.45, modifiers=[
        g.clearcoat(weight=1, roughness=.09),
    ])


def rim(g):
    def edge(p):
        p.add_emission((1-p.nv)**3 * (.48, .62, 1.6))

    return g.pbr((.065, .038, .21), roughness=.64, modifiers=[edge])


def glass(g):
    # A lit strip behind the studio illustrates the refracted direction.
    n = g.normalize(g.attribute("normal"))
    ray = g.refract(-g.view_direction(), n, 1/1.52)
    strip = 1 - g.smoothstep(.06, .14, g.abs(ray.x + .35*ray.z - .13))
    incident = g.radiance(ray, .12) + strip * (2., 2.5, 3.)
    return g.pbr(roughness=.12, metallic=0, ior=1.52, normal=n, modifiers=[
        g.transmission(incident=incident),
        g.absorption(color=(.25, .92, .75), distance=1, path_length=.65),
    ])


def chalk(g):
    # A complete custom diffuse shader. There is no PBR node in this graph.
    n = g.normalize(g.attribute("normal"))
    albedo = g.constant((.93, .32, .086))

    def illuminate(light):
        return g.lambert(albedo) * light.radiance * light.visibility * light.cosine

    color = g.sum_lights(illuminate, normal=n) + g.irradiance(n)*albedo
    return g.rgba(*g.split(color))


def gallery(scene):
    root = scene.add_parallel()
    ball = sphere(scene)
    for i, shader in enumerate((velvet, brass, paint, rim, glass, chalk)):
        g = pyscene.ShaderGraph()
        g.fragment(shader(g))
        material = scene.add_technique(g, shader.__name__).create_material()
        place = scene.add_transform().scale(.48).translate(1.08*(i % 3 - 1), 0, .54-1.08*(i//3))
        root.add(scene.add_apply().set(place).set(material).then(ball))
    root.add(scene.add_light(direction=(.58, 1, -.78), intensity=2.4, color=(1, .89, .79)))
    root.add(scene.add_light(direction=(-1, -.45, -.4), intensity=2.9, color=(.65, .82, 1)))
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    width, height = 960, 640
    scene = pyscene.Scene()
    scene.environment = studio()
    scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.AGX, exposure=.4)
    scene.environment_settings = pyscene.EnvironmentSettings(background=False, rotation=.5)
    scene.post_processing = pyscene.PostProcessing(samples=4)
    model = gallery(scene)
    if args.output:
        device = direct.Device(graphics=True, validation=args.validation, adapter=args.adapter)
        group = device.add_resource_group()
        target = group.allocate_image(width, height, direct.ImageFormat.RGBA_FLOAT32)
        graph, draw = scene.create_drawables(group, [model], group.add_render_pass(target))
    else:
        flags = {"flags": direct.WindowCreateFlags.ENABLE_VALIDATION} if args.validation else {}
        device = direct.Window(title="Hotfish | Fragment materials", width=width, height=height, adapter=args.adapter, **flags)
        group = device.add_resource_group()
        graph, draw = scene.create_drawables(group, [model])
    graph.camera((0, -2.95, 0), (0, 0, 0), (0, 0, 1))
    if args.output:
        pixels = tensor.Tensor(group, (height, width, 4), host_visible=True)
        with direct.DrawScope(device) as frame:
            draw.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
            frame.submit().wait()
        colors = array("f", pixels.view.buffer.get_data())
        assert all(map(math.isfinite, colors))
        rgb = bytes(round(255*min(1., max(0., c))**(1/2.2)) for i, c in enumerate(colors) if i % 4 != 3)
        args.output.write_bytes(f"P6\n{width} {height}\n255\n".encode()+rgb)
    else:
        start = time.monotonic()
        while not device.should_close():
            device.poll_events()
            angle = .5+.35*(time.monotonic()-start)
            graph.environment_settings = pyscene.EnvironmentSettings(background=False, rotation=angle)
            with direct.DrawScope(device) as frame:
                draw.draw(frame)
    device.wait_idle()


if __name__ == "__main__":
    main()
