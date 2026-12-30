# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Measure a cube from two cameras and mask its depth on the GPU in one frame."""

import argparse
from array import array
from math import isclose
from pathlib import Path

from hotfish import direct, geom, pyscene, tensor


def measure(device, level):
    target = pyscene.SensorTarget(device, 81, 61, batch=2, multisample_level=level)
    print(f"Sensor raster samples per pixel: {target.sample_count}")
    scene = pyscene.Scene()
    cube = scene.add_mesh(geom.PolygonMesh.cuboid(.4, .4, .4).to_triangle_mesh())
    paint = pyscene.ShaderGraph()
    paint.fragment((4, .5, .25, 1))
    model = scene.add_apply().set(scene.add_technique(paint).create_material()).then(cube)
    graph, draw = scene.create_drawables(device, [model], target.subpass)
    draw.object_id = 7

    # Only the derived distances cross to the host. Inputs stay on the device.
    views = [target.tensor(c).view for c in target.channels]
    inputs = [tensor.input(c.name, v.shape, dtype=v.dtype) for c, v in zip(target.channels, views)]
    color, depth, normals, labels = inputs
    mask = tensor.where(labels > 0, normals[:, :, :, 3], 0.)
    distance = tensor.where(color[:, :, :, 0] > 1, depth * mask, 0.)
    program = tensor.compile(device, inputs, [distance])
    result = tensor.Tensor(device, depth.shape, host_visible=True)

    with direct.DrawScope(device) as frame:
        for index, (eye, up) in enumerate([((0, -2, 0), (0, 0, 1)), ((0, 0, 3), (0, 1, 0))]):
            graph.camera(eye, (0, 0, 0), up)
            target.begin(frame)
            draw.draw(frame)
            target.record(frame, index)
        program.record(frame, views, [result.view])
        frame.submit().wait()

    pixels = array("f", result.view.buffer.get_data())
    for index, expected in enumerate((1.8, 2.8)):
        start = index * 61 * 81
        center = pixels[start + 30 * 81 + 40]
        assert pixels[start] == 0 and isclose(center, expected, abs_tol=1e-5), center
        print(f"Camera {index} measured {center:.3f} m to the cube")


def preview(device, path, level):
    """Show colour, near-to-far depth, world normals and object IDs in reading order."""
    width, height = 480, 320
    target = pyscene.SensorTarget(device, width, height, host_visible=True, multisample_level=level)
    scene = pyscene.Scene()
    nodes = []
    for position, size, rgb, smooth in [
        ((-.9, .3, .6), (1.2, 1.2, 1.2), (.10, .51, .82), False),
        ((.38, .6, .85), (1., 1., 1.7), (1., .43, .06), False),
        ((.15, -.67, .62), (1.5, 1.5, 1.5), (.89, .12, .22), True),
        ((1.27, -.25, .36), (.72, .72, .72), (.05, .65, .44), False),
    ]:
        mesh = geom.PolygonMesh.cuboid(*size)
        if smooth:
            mesh = mesh.edit().subdivide(4).recompute_normals().finish()
        model = scene.add_mesh(mesh.to_triangle_mesh())
        material = scene.add_material("pbr").set_param("baseColorFactor", (*rgb, 1))
        place = scene.add_transform().translate(*position)
        nodes.append(scene.add_apply().set(place).set(material).then(model))
    nodes.append(scene.add_light(direction=(.6, .4, -1), intensity=3))
    nodes.append(scene.add_light(direction=(-1, .2, -.45), intensity=.65))
    graph, *draws = scene.create_drawables(device, nodes, target.subpass)
    graph.camera((2, -3.36, 2.75), (0, 0, .75))
    with direct.DrawScope(device) as frame:
        for draw in draws:
            draw.draw(frame)
        target.record(frame)
        frame.submit().wait()

    color, depth, normals, ids = [array(code, target.tensor(c).view.buffer.get_data())
                                  for c, code in zip(target.channels, "fffi")]
    palette = [(0, 0, 0), (89, 160, 255), (255, 204, 73), (219, 100, 200), (41, 220, 170)]
    panels = [bytearray() for _ in range(4)]
    for i, label in enumerate(ids):
        if label == 0:
            for panel in panels:
                panel.extend((19, 28, 43))
            continue
        panels[0].extend(round(255 * min(1, max(0, x))**(1/2.2)) for x in color[4*i:4*i+3])
        panels[1].extend([round(255 * min(1, max(0, (6 - depth[i])/3.5)))] * 3)
        panels[2].extend(round(127.5 * (1+x)) for x in normals[4*i:4*i+3])
        panels[3].extend(palette[label])
    with path.open("wb") as file:
        file.write(f"P6\n{2*width} {2*height}\n255\n".encode())
        for row in (panels[:2], panels[2:]):
            for offset in range(0, width*height*3, width*3):
                for panel in row:
                    file.write(panel[offset:offset+width*3])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--samples", type=int, choices=(1, 2, 4, 8), default=1, help="Requested MSAA sample count")
    parser.add_argument("--output", type=Path, help="Write a four-panel PPM preview")
    args = parser.parse_args()
    try:
        device = direct.Device(graphics=True, validation=args.validation)
    except RuntimeError as error:
        if str(error) == "no Vulkan graphics and compute device found":
            raise SystemExit(77)
        raise
    level = {1: direct.MultisampleLevel.NONE, 2: direct.MultisampleLevel.X2,
             4: direct.MultisampleLevel.X4, 8: direct.MultisampleLevel.X8}[args.samples]
    measure(device, level)
    if args.output:
        preview(device, args.output, level)
