# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Render the Hotfish curtain sample into a reusable planar YUV420 test clip."""

import argparse
from math import cos, sin
from pathlib import Path
import sys

import numpy as np
from hotfish import direct, tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "samples"))
import spline_cloth as cloth


def write_i420(output, rgba):
    # Convert linear RGB to sRGB, then limited-range BT.601 with 2x2 chroma averaging.
    rgb = np.clip(rgba[..., :3], 0, 1)
    if not np.isfinite(rgb).all():
        raise ValueError("invalid rendered pixel")
    rgb = np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb**(1/2.4) - .055)
    r, g, b = rgb.transpose(2, 0, 1)
    y = .299*r + .587*g + .114*b
    output.write(np.rint(16 + 219*y).astype(np.uint8).tobytes())
    for diff in ((b-y)/1.772, (r-y)/1.402):
        plane = diff.reshape(y.shape[0]//2, 2, y.shape[1]//2, 2).mean(axis=(1, 3))
        output.write(np.rint(128 + 224*plane).astype(np.uint8).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--orbit", action="store_true")
    args = parser.parse_args()
    w, h = args.width, args.height
    if min(w, h, args.frames, args.fps) <= 0 or (w | h) & 1:
        parser.error("expected positive values and even dimensions")
    device = direct.Device(graphics=True)
    print(device.adapter.name)
    group = device.add_resource_group()
    image = group.allocate_image(w, h, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(group, (h, w, 4), host_visible=True)
    world, surfaces, pins = cloth.simulation(device, False)
    graph, draws, _ = cloth.make_scene(group, surfaces, False, group.add_render_pass(image))
    with args.output.open("wb") as output:
        for i in range(args.frames):
            t = (i + 1) / args.fps
            if args.orbit:
                graph.camera((2.4*sin(t), -2.4*cos(t), 1.12), (0, 0, .65))
            cloth.drive(world, pins, t, False)
            with direct.DrawScope(device) as frame:
                world.record(frame, 1/args.fps, substeps=4)
                for surface in surfaces:
                    surface.record(frame)
                for draw in draws:
                    draw.draw(frame)
                tensor.copy_from_image(frame, image, pixels.view)
                frame.submit().wait()
            rgba = np.frombuffer(pixels.view.buffer.get_data(), dtype=np.float32).reshape(h, w, 4)
            write_i420(output, rgba)
    print(f"{w}x{h} at {args.fps} fps, {args.frames} frames in {args.output}")


if __name__ == "__main__":
    main()
