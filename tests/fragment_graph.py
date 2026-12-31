# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Check graph structure, scope isolation and linear scene lighting before tone mapping."""

import math
from pathlib import Path
import sys
import unittest

from hotfish import direct, pyscene
from shadow_quality import Target, plane, SIZE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samples"))
import hdr_environment
import spline_cloth

check = unittest.TestCase()
frag = direct.ShaderType.FRAGMENT


def structure():
    g = pyscene.ShaderGraph()
    g.fragment(g.pbr())
    program = g.compile()
    assert program.deferred_pbr
    for primitive in ("D_GGX", "V_SmithGGXCorrelated", "F_Schlick", "diffuseLambert", "Sum lights", "hfBrdf"):
        assert primitive in program.dot_graph(), primitive

    calls = []

    def cloth(p):
        calls.append(p)
        assert p.graph is g
        p.diffuse = g.burley(p.base_color, p.roughness, p.nv, p.light.cosine, p.vh)
        p.add_emission((1-p.nv)**4 * (.2, .3, .4))

    g = pyscene.ShaderGraph()
    amount = g.param("amount", .8)
    uv = g.attribute("texcoord")
    t = g.uv_tangent(g.normalize(g.attribute("normal")), uv)
    g.fragment(g.pbr(g.texture("albedo", uv), modifiers=[
        cloth, g.anisotropy(.8, tangent=t), g.sheen(weight=amount), g.clearcoat(roughness=.3)]))
    program = g.compile()
    assert not program.deferred_pbr
    assert program.spirv(frag) == g.compile().spirv(frag)
    assert len(calls) == 1
    with check.assertRaisesRegex(ValueError, "inside its modifier"):
        calls[0].add_emission((1, 1, 1))
    body = program.glsl(frag).split("void main()")[1]
    assert body.count("hfSampleLight(") == body.count("for (int hfIndex") == 1
    assert body.index("sampleSceneTexture(") < body.index("for (int hfIndex") < body.index("hfBurley(")
    assert "hfAnisotropicGGX" in body and "hfCharlie" in body
    assert program.texture_slots == ["albedo"] and program.parameters["amount"] == "float"

    with check.assertRaisesRegex(ValueError, "different graphs"):
        pyscene.ShaderGraph().pbr(modifiers=[g.sheen()])
    with check.assertRaisesRegex(ValueError, "before"):
        g.pbr(modifiers=[g.sheen(), g.anisotropy(.5)])
    with check.assertRaisesRegex(ValueError, "different graphs"):
        g.schlick((1, 1, 1), pyscene.ShaderGraph().constant(.1))
    with check.assertRaises(TypeError):
        g.ggx((1, 2), .5)

    g = pyscene.ShaderGraph()
    leak = []
    g.sum_lights(lambda l: leak.append(l) or l.radiance)
    g.fragment(g.rgba(*g.split(leak[0].radiance)))
    with check.assertRaisesRegex(Exception, "escaped"):
        g.compile()

    g = pyscene.ShaderGraph()
    g.fragment(g.pbr(modifiers=[lambda p: setattr(p, "diffuse", g.lambert(
        g.texture("varying", g.vec2(p.light.cosine, 0))))]))
    with check.assertRaisesRegex(Exception, "derivatives"):
        g.compile()

    g = pyscene.ShaderGraph()
    first = []
    g.sum_lights(lambda l: first.append(l) or l.radiance)
    mixed = g.sum_lights(lambda l: l.radiance + first[0].radiance)
    g.fragment(g.rgba(*g.split(mixed)))
    with check.assertRaisesRegex(Exception, "different light scopes"):
        g.compile()

    g = pyscene.ShaderGraph()
    surface = g.texture("opaque", g.screen_uv(g.world_position()))
    g.fragment(g.pbr(modifiers=[g.transmission(incident=surface)]))
    assert g.compile().spirv(frag)


def render(device, g, lights, mode=pyscene.ShadowMode.PER_LIGHT, env=None):
    scene = pyscene.Scene()
    scene.shadow_mode = mode
    if env is not None:
        scene.environment = env
    material = scene.add_technique(g).create_material()
    mesh = scene.add_apply().set(material).then(plane(scene, -5, 5))
    nodes = [scene.add_light(direction=d, color=c, intensity=i) for d, c, i in lights]
    target = Target(device, scene, mesh, *nodes)
    return target.row()


def center(*args):
    start = 4*(SIZE//2)
    return render(*args)[start:start+3]


def pixels(device):
    sun = [((0, 0, -1), (1, 1, 1), 1.)]
    g = pyscene.ShaderGraph()
    rgb = g.sum_lights(lambda l: g.lambert((1, .5, .25))*l.radiance*l.visibility*l.cosine)
    g.fragment(g.rgba(*g.split(rgb)))
    lights = [((0, 0, -1), (1, 0, 0), math.pi), ((0, .6, -.8), (0, 1, 0), math.pi)]
    for actual, expected in zip(center(device, g, lights), (1, .4, 0)):
        check.assertAlmostEqual(actual, expected, places=5)

    def model(*modifiers):
        g = pyscene.ShaderGraph()
        g.fragment(g.pbr((.6, .3, .1), roughness=.5, metallic=0, emission=(0, 0, .2),
                         modifiers=[m(g) for m in modifiers]))
        return g

    plain = model()
    base = center(device, plain, sun)
    # Normal incidence. D = 1/(pi*alpha^2), Smith = 0.5/(2+1e-5), F = .04.
    spec = .04 / (math.pi*.25**2) * .5/(2+1e-5)
    for i, c in enumerate((.6, .3, .1)):
        check.assertAlmostEqual(base[i], c*.96/math.pi + spec + (.2 if i == 2 else 0), places=5)

    zero = model(lambda g: g.anisotropy(0), lambda g: g.sheen(weight=0),
                 lambda g: g.clearcoat(weight=0), lambda g: g.transmission(0))
    env = hdr_environment.studio(32)
    for illumination, environment in [(sun, None), ([], env), ([], None)]:
        refs = render(device, plain, illumination, pyscene.ShadowMode.PER_LIGHT, environment)
        for mode in (pyscene.ShadowMode.PER_LIGHT, pyscene.ShadowMode.DEFERRED):
            modified = render(device, zero, illumination, mode, environment)
            assert max(abs(x-y) for x, y in zip(modified, refs)) < .001

    def anisotropic(angle):
        return model(lambda g: g.anisotropy(.92, rotation=angle))

    wide, narrow = [render(device, anisotropic(a), sun) for a in (0, math.pi/2)]
    check.assertAlmostEqual(wide[4*(SIZE//2)], narrow[4*(SIZE//2)], places=5)
    assert wide[0] > narrow[0] + .006
    assert center(device, model(lambda g: g.clearcoat(roughness=.25)), sun)[0] > base[0]+.1
    fabric = model(lambda g: g.sheen(color=(1, 0, 0), roughness=.75))
    assert abs(center(device, fabric, sun)[0] - base[0]) > .001

    def layer(tint):
        def wrap(g):
            def apply(p):
                p.layer(tint, (.5, .5, .5), (0, 0, 0), (1, 1, 1))
            return apply
        return wrap

    red, blue = layer((1, 0, 0)), layer((0, 0, 1))
    outside = center(device, model(blue, red), sun)
    inside = center(device, model(red, blue), sun)
    for a, b, difference in zip(outside, inside, (.5, 0, -.5)):
        check.assertAlmostEqual(a - b, difference, places=5)

    dark = [((0, 0, -1), (1, 1, 1), 0.)]
    optics = pyscene.ShaderGraph()
    eta = (1.5, 1.5, 1.5)
    optics.fragment(optics.rgba(optics.dielectric(1., 1., 1.5), optics.dielectric(.1, 1.5, 1.),
                                optics.conductor(1., eta, (0, 0, 0)).x))
    for actual, expected in zip(center(device, optics, dark), (.04, 1., .04)):
        check.assertAlmostEqual(actual, expected, places=5)
    glass = model(lambda g: g.transmission(incident=(1, 1, 1)),
                  lambda g: g.absorption((.5, .25, 1), distance=.5, path_length=1))
    for actual, expected in zip(center(device, glass, dark), (.24, .06, 1.16)):
        check.assertAlmostEqual(actual, expected, places=5)
    glass = model(lambda g: g.transmission())
    assert max(center(device, glass, [], pyscene.ShadowMode.DEFERRED, env)[:2]) > .01


def cloth(device):
    world, surfaces, pins = spline_cloth.simulation(device, False)
    group = device.add_resource_group()
    image = group.allocate_image(80, 60, direct.ImageFormat.RGBA_FLOAT32)
    graph, draws, _ = spline_cloth.make_scene(group, surfaces, False, group.add_render_pass(image))
    for i in range(2):
        spline_cloth.drive(world, pins, (i+1)/60, False)
        with direct.DrawScope(device) as frame:
            world.record(frame, 1/60, substeps=4)
            for s in surfaces:
                s.record(frame)
            for draw in draws:
                draw.draw(frame)
            frame.submit().wait()


if __name__ == "__main__":
    structure()
    try:
        device = direct.Device(graphics=True, validation=True)
    except RuntimeError as error:
        if str(error) == "no Vulkan graphics and compute device found":
            sys.exit(77)
        raise
    pixels(device)
    cloth(device)
    print(device.adapter.name, "fragment primitives, layered PBR and spline fabric passed")
