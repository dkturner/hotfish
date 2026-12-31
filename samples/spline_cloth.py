# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Pleated curtain or two-panel skirt. Drag to orbit, Space pauses and R restarts."""

import argparse
from math import cos, dist, isfinite, pi, sin
from struct import iter_unpack

from hotfish import direct, geom, physics, pyscene


def panel(skirt, side):
    flat = geom.BSplineSurface.rectangle(1, 1, spans=(6, 5) if skirt else (10, 6), degree=2)
    controls = []
    for u, v, _ in flat.control_points:
        if skirt:
            a = pi * (u + side)
            radius = .22 + .24*(1-v) + .035*(1-v)*cos(6*a)
            controls.append((radius*cos(a), radius*sin(a), .22+.75*v))
        else:
            controls.append((1.4*(u-.5), .085*cos(8*pi*u), .12+1.1*v))
    return geom.BSplineSurface(controls, flat.knots_u, flat.knots_v, flat.degree)


def simulation(device, skirt):
    material = physics.FabricMaterial(area_density=.24, warp_stiffness=450, weft_stiffness=800,
                                      shear_stiffness=85, bending_stiffness=.0012, damping=.003)
    m = physics.Model()
    bodies, pins = [], []
    for side in range(2 if skirt else 1):
        s = panel(skirt, side)
        b = m.add_shell(s, material)
        bodies.append(b)
        # Fix the upper band, with a smooth transition to a completely free hem.
        def weight(u, v):
            t = min(1., max(0., (v-.58)/.34))
            return t*t*(3-2*t)

        pin = m.attach_surface(b, target=s.control_points, weight=weight, stiffness=1600)
        pins.append((pin, s.control_points))
    if skirt:
        for a, b in (bodies, bodies[::-1]):
            m.add_seam(a, "u_max", b, "u_min", samples=10)
    world = m.compile(device, physics.AVBD(iterations=5))
    return world, [world.sample_surface(b, (72, 48)) for b in bodies], pins


def drive(world, pins, t, skirt):
    """Move the waist or rail. Only the attachment targets need updating."""
    if skirt:
        angle = .56*sin(4*t)
        c, s = cos(angle), sin(angle)
        move = lambda x, y, z: (c*x-s*y+.10*sin(3*t), s*x+c*y, z)
    else:
        move = lambda x, y, z: (x*(.83+.17*cos(3*t)), y+.15*sin(4*t+.6*x)-.15*sin(.6*x), z)
    for pin, controls in pins:
        world.set_constraint_targets(pin, [move(*p) for p in controls])


def textile(scene, skirt):
    """Thin gold stripes and a diamond border make stretching visible."""
    image = bytearray()
    for y in range(256):
        for x in range(256):
            d = min(y, 255-y)
            color = (22, 103, 124) if skirt else (157, 45, 64)
            if d < 18:
                diamond = abs(x % 16 - 8) + abs(d-9)
                color = (236, 194, 114) if d in (1, 2, 16) or 4 <= diamond <= 6 else (27, 34, 51)
            elif x % 32 in (0, 2):
                color = (219, 149, 86)
            image.extend(int(v*(.84+.08*(x%2+y%2))) for v in color)
    texture = scene.add_texture(scene.add_resource(b"P6\n256 256\n255\n"+image))
    g = pyscene.ShaderGraph()
    uv = g.attribute("texcoord")
    normal = g.normalize(g.attribute("normal"))
    # Follow the U direction of the deformed panel without uploading a tangent stream.
    warp = g.uv_tangent(normal, uv)
    g.fragment(g.pbr(g.texture("fabric", uv), metallic=0., roughness=.58, normal=normal, modifiers=[
        g.anisotropy(strength=.7, tangent=warp),
        g.sheen(color=(.9, .73, .54), weight=.46, roughness=.54),
    ]))
    return scene.add_technique(g).create_material().bind_texture("fabric", texture)


def make_scene(window, surfaces, skirt, target=None):
    scene = pyscene.Scene()
    scene.shadow_settings = pyscene.ShadowSettings(resolution=1024, filter_radius=2, slope_bias=3)
    builder = scene.add_renderer()
    background = scene.add_parallel()
    background.add(scene.add_horizon(scene.add_material("skybox").set_param("groundZ", -.02)))
    floor = scene.add_triangle_mesh([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)],
                                    [(0, 1, 2), (0, 2, 3)], normals=[(0, 0, 1)]*4)
    matte = scene.add_material("pbr").set_param("baseColorFactor", (.24, .26, .3, 1.))
    background.add(scene.add_apply().set(matte).then(floor))
    background.add(scene.add_light("Key", direction=(.55, .6, -.8), intensity=3.5, casts_shadows=True))
    background.add(scene.add_light("Rim", direction=(-.6, -.5, -.4), intensity=3., color=(.7,.85,1.)))
    objects = [builder.add_drawable(background)]
    material = textile(scene, skirt)
    for surface in surfaces:
        mesh = scene.add_triangle_mesh(surface.rest_positions, surface.triangles, normals=surface.rest_normals,
                                       texcoords=surface.texcoords)
        objects.append(builder.add_drawable(scene.add_apply().set(material).then(mesh)))
        builder.bind_vertex_buffer(mesh, "position", surface.positions.view)
        builder.bind_vertex_buffer(mesh, "normal", surface.normals.view)
    renderer = builder.create(window, target) if target else builder.create(window)
    eye, aim = ((.8, -1.6, 1.12), (0., 0., .58)) if skirt else ((.75, -2.55, .98), (0., 0., .65))
    renderer.camera(eye, aim)
    return renderer, [renderer.drawable(obj) for obj in objects], dist(eye, aim)


def display(window, world, surfaces, pins, skirt, frames):
    renderer, drawables, distance = make_scene(window, surfaces, skirt)
    orbit = pyscene.OrbitControl(renderer, distance)
    shown, tick, paused = 0, 0, False
    while not window.should_close() and (not frames or shown < frames):
        window.poll_events()
        orbit.update()
        for event in window.input_events():
            key = event.data
            if isinstance(key, direct.KeyEvent) and key.action == direct.KeyAction.PRESS:
                if key.key == direct.Key.SPACE:
                    paused = not paused
                if key.key == direct.Key.R:
                    tick = 0
                    world.reset()
        if not paused:
            tick += 1
            drive(world, pins, tick/60, skirt)
        with direct.DrawScope(window) as frame:
            if not paused:
                world.record(frame, 1/60, substeps=4)
            for surface in surfaces:
                surface.record(frame)
            for drawable in drawables:
                drawable.draw(frame)
        shown += 1


def check(world, surfaces, pins, skirt, frames):
    displacement = 0.
    for i in range(frames):
        drive(world, pins, (i+1)/60, skirt)
        world.step(1/60, substeps=4)
        for surface in surfaces:
            surface.update()
            v = surface.positions.view
            points = list(iter_unpack("=fff", v.buffer.get_data(v.offset, v.byte_size)))
            if not all(isfinite(x) and abs(x)<3 for p in points for x in p):
                raise ArithmeticError(f"invalid surface at frame {i}")
            displacement = max(displacement, dist(points[0], surface.rest_positions[0]))
    if displacement < .0001:
        raise ArithmeticError("stationary cloth")
    print(f"{frames} frames, {len(surfaces)} panels, maximum corner displacement {displacement:.4f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skirt", action="store_true", help="Join two curved panels at the side seams")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--check", "--headless", action="store_true")
    parser.add_argument("--adapter", default="")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("expected a positive frame count")
    device = (direct.Device(validation=True, adapter=args.adapter) if args.check else
              direct.Window(title="Hotfish · Spline cloth", width=1000, height=760, adapter=args.adapter))
    try:
        sim = simulation(device, args.skirt)
        if args.check:
            check(*sim, args.skirt, args.frames or 60)
        else:
            display(device, *sim, args.skirt, args.frames)
    finally:
        device.wait_idle()


if __name__ == "__main__":
    main()
