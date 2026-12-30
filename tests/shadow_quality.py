# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Check moving directional cascades and screen-space indirect diffuse occlusion."""

from array import array
import math
import unittest

from hotfish import direct, pyscene, tensor


SIZE = 193


def plane(scene, left, right, height=0):
    return scene.add_triangle_mesh([(left, -5, height), (right, -5, height),
                                    (right, 5, height), (left, 5, height)],
                                   [(0, 1, 2), (0, 2, 3)], normals=[(0, 0, 1)]*4)


class Target:
    def __init__(self, device, scene, *nodes):
        self.device = device
        group = self.group = device.add_resource_group()
        self.image = group.allocate_image(SIZE, SIZE, direct.ImageFormat.RGBA_FLOAT32)
        self.pixels = tensor.Tensor(group, (SIZE, SIZE, 4), host_visible=True)
        self.graph, *self.draws = scene.create_drawables(group, nodes, group.add_render_pass(self.image))

    def row(self, z=4, x=0):
        self.graph.camera((x, 0, z), (x, 0, 0), (0, 1, 0))
        with direct.DrawScope(self.device) as frame:
            for drawable in self.draws:
                drawable.draw(frame)
            tensor.copy_from_image(frame, self.image, self.pixels.view)
            frame.submit().wait()
        data = array("f", self.pixels.view.buffer.get_data((SIZE//2)*SIZE*16, SIZE*16))
        assert all(map(math.isfinite, data))
        return data


def cascades(device, mode):
    scene = pyscene.Scene()
    scene.shadow_mode = mode
    settings = dict(resolution=256, cascade_count=3, cascade_distance=12, cascade_lambda=0, filter_radius=1)
    scene.shadow_settings = pyscene.ShadowSettings(**settings)
    light = scene.add_light(direction=(1, 0, -1), casts_shadows=True)
    # A wide floor makes a single scene-wide map too coarse for this shadow.
    floor = plane(scene, -500, 500)
    caster = plane(scene, -1.4, -.6, 1)
    target = Target(device, scene, floor, caster, light)
    graph = target.graph
    mid = SIZE//2
    # Sweep both sides of the split depths 4.067 and 8.033. The central
    # receiver stays in shadow, including across the overlap of the two maps.
    for z in (2, 3.7, 4, 4.1, 6, 7.9, 8.1, 10):
        row = target.row(z)[::4]
        lit = row[int(graph.screen_coordinate(.8, 0, 0).x)]
        assert row[mid] < .002 and lit > .1, (mode, z, row[mid], lit)

    # Translate by whole screen pixels, each smaller than a shadow texel.
    # Compare the same world positions along the filtered right shadow edge.
    z = 3
    reference = target.row(z)[::4]
    start = int(graph.screen_coordinate(.25, 0, 0).x)
    end = int(graph.screen_coordinate(.55, 0, 0).x)
    assert len(set(round(c, 2) for c in reference[start:end])) >= 4

    def normalized(line):
        return [x/line[-1] for x in line]

    a = normalized(reference[start:end])
    for pixels in (1, 2, 5, 9):
        shift = pixels * 2*z*math.tan(math.pi/8)/SIZE
        moved = target.row(z, shift)[::4]
        b = normalized(moved[start-pixels:end-pixels])
        error = max(abs(l-r) for l, r in zip(a, b))
        assert error < .015, (mode, pixels, error, a, b)

    # The final band should fade smoothly into unshadowed illumination.
    fade = [target.row(z)[mid*4] for z in (11.5, 11.7, 11.8, 11.9, 12.1)]
    assert fade[0] < .002 and fade[-1] > .1 and all(a < b for a, b in zip(fade, fade[1:])), fade
    graph.shadow_settings = pyscene.ShadowSettings(**(settings | dict(cascade_distance=2)))
    assert target.row(3)[mid*4] > .1
    check = unittest.TestCase()
    for invalid in (dict(cascade_count=0), dict(cascade_count=5), dict(cascade_lambda=1.1),
                    dict(cascade_distance=math.inf), dict(ssao_radius=0), dict(ssao_strength=math.nan)):
        with check.assertRaises(ValueError):
            graph.shadow_settings = pyscene.ShadowSettings(**(settings | invalid))
    for rebuild in (dict(cascade_count=4), dict(ssao_strength=1)):
        with check.assertRaises(RuntimeError):
            graph.shadow_settings = pyscene.ShadowSettings(**(settings | rebuild))
    print(mode.name, "cascade stability, split coverage and fade passed")


def occlusion(device, mode, environment):
    scene = pyscene.Scene()
    scene.shadow_mode = mode
    scene.environment = environment
    settings = dict(resolution=256, cascade_count=4, cascade_distance=16, ssao_strength=1, ssao_radius=.8)
    scene.shadow_settings = pyscene.ShadowSettings(**settings)
    shader = pyscene.ShaderGraph()
    # Only the red channel has diffuse reflectance. Green and blue include
    # the dielectric specular term, and blue also carries emission.
    shader.fragment(shader.pbr(base_color=(1, 0, 0), metallic=0, emission=(0, 0, 2)))
    material = scene.add_technique(shader).create_material()
    floor = scene.add_apply().set(material).then(plane(scene, -5, 5))
    wall = plane(scene, -2, -.05, .18)
    light = scene.add_light(direction=(1, 0, -1), casts_shadows=True)
    spot = scene.add_light(type=pyscene.LightType.SPOT, direction=(0, 0, -1),
                           position=(0, 0, 3), casts_shadows=True)
    target = Target(device, scene, floor, wall, light, spot)

    def render(strength, radius=.8):
        options = settings | dict(ssao_strength=strength, ssao_radius=radius)
        target.graph.shadow_settings = pyscene.ShadowSettings(**options)
        return target.row()

    baseline, shaded = render(0), render(1)
    center = 4*(SIZE//2)
    loss = baseline[center]-shaded[center]
    assert loss > .05, (mode, loss)
    assert min(baseline[center+1:center+3]) > 0 and shaded[center+2] >= 2
    for channel in (1, 2, 3):
        assert baseline[channel::4] == shaded[channel::4]
    assert abs(shaded[-4]-baseline[-4]) < .001
    assert abs(render(.5)[center] - (baseline[center] - .5*loss)) < .001
    assert abs(render(1, .1)[center] - baseline[center]) < .001
    target.graph.environment_settings = pyscene.EnvironmentSettings(intensity=0)
    direct_only = render(1)
    assert direct_only == render(0), "SSAO changed direct lighting or emission"
    light.casts_shadows = False
    unshadowed = render(1)
    assert unshadowed[center] > direct_only[center] + .1
    spot.intensity = 0
    assert render(1)[center] < unshadowed[center]
    print(mode.name, "SSAO indirect diffuse loss", round(loss, 4))
    return loss


def batched_views(device, environment):
    scene = pyscene.Scene()
    scene.environment = environment
    scene.shadow_settings = pyscene.ShadowSettings(resolution=128, cascade_count=2, cascade_distance=8,
                                                  ssao_strength=1)
    sun = scene.add_light(direction=(1, 0, -1), casts_shadows=True)
    size = 65
    channel = pyscene.SensorChannel.COLOR
    target = pyscene.SensorTarget(device, size, size, batch=2, channels=[channel], host_visible=True)
    nodes = [plane(scene, -5, 5), plane(scene, -.8, -.05, .3), sun]
    graph, *draws = scene.create_drawables(device, nodes, target.subpass)

    def capture(views):
        with direct.DrawScope(device) as frame:
            for i, (x, z) in enumerate(views):
                graph.camera((x, 0, z), (x, 0, 0), (0, 1, 0))
                for draw in draws:
                    draw.draw(frame)
                target.record(frame, i)
            frame.submit().wait()
        return target.tensor(channel).view.buffer.get_data()

    views = [(0, 2), (1, 5)]
    stride = size*size*16
    first, second = (capture([view])[:stride] for view in views)
    assert first != second
    assert capture(views) == first + second


if __name__ == "__main__":
    try:
        device = direct.Device(graphics=True, validation=True)
    except RuntimeError as error:
        if str(error) == "no Vulkan graphics and compute device found":
            raise SystemExit(77)
        raise
    print(device.adapter.name)
    env = pyscene.Environment.from_rgb(8, 4, [1., 1., 1.]*32, resolution=16)
    modes = (pyscene.ShadowMode.PER_LIGHT, pyscene.ShadowMode.DEFERRED)
    for mode in modes:
        cascades(device, mode)
    a, b = (occlusion(device, mode, env) for mode in modes)
    assert abs(a-b) < .002
    batched_views(device, env)

    # The default diffuse fallback also supports SSAO without any scene lights.
    scene = pyscene.Scene()
    scene.shadow_mode = pyscene.ShadowMode.NONE
    scene.shadow_settings = pyscene.ShadowSettings(ssao_strength=1, ssao_radius=.8)
    target = Target(device, scene, plane(scene, -5, 5), plane(scene, -2, -.05, .18))
    shaded = target.row()[4*(SIZE//2)]
    target.graph.shadow_settings = pyscene.ShadowSettings()
    assert target.row()[4*(SIZE//2)] > shaded
