# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Cast a moving, cutout panel's shadow onto a tensor-driven B-spline sheet."""

import argparse
import struct

from hotfish import direct, geom, physics, pyscene, tensor
from gltf_materials import import_panel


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

    model = physics.Model()
    body = model.add_shell(geom.BSplineSurface.rectangle(5, 4, spans=(3, 3), degree=2))
    world = model.compile(device)
    sheet = world.sample_surface(body, resolution=(32, 24))
    mesh = scene.add_triangle_mesh(sheet.rest_positions, sheet.triangles, normals=sheet.rest_normals)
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
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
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
