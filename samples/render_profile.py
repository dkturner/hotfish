# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Profile a headless frame and check linear pixels against known scene values."""

import argparse
from math import isclose, isfinite
from statistics import median
import struct

from hotfish import direct, pyscene, tensor


def quad(scene, x, y, z, radius):
    points = [(x + radius*u, y + radius*v, z) for u, v in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    return scene.add_triangle_mesh(points, [(0, 1, 2), (0, 2, 3)], normals=[(0, 0, 1)]*4,
                                   texcoords=[(0, 0), (1, 0), (1, 1), (0, 1)])


class Fixture:
    def __init__(self, device, size, deferred):
        self.device = device
        self.size = size
        group = self.group = device.add_resource_group()
        scene = self.scene = pyscene.Scene()
        scene.shadow_mode = pyscene.ShadowMode.DEFERRED if deferred else pyscene.ShadowMode.PER_LIGHT
        self.sun = scene.add_light(direction=(1, 0, -1), color=(1, 0, 0), casts_shadows=True)
        floor = quad(scene, 0, 0, 0, 2)
        caster = quad(scene, -.8, 1, 1, .3)

        # Texture and glass use unlit colours so their reference values are analytic.
        tile = quad(scene, 0, 0, .15, .65)
        tex = scene.add_texture(scene.add_resource(b"P6\n1 1\n255\n\x00\x80\xff"))
        paint = pyscene.ShaderGraph()
        paint.fragment(paint.texture("paint"))
        material = scene.add_technique(paint).create_material().bind_texture("paint", tex)
        textured = scene.add_apply().set(material).then(tile)
        glass = pyscene.ShaderGraph()
        glass.fragment((1, 0, 0, .25), coverage="blended")
        overlay = scene.add_apply().set(scene.add_technique(glass).create_material()).then(quad(scene, 0, 0, .3, .16))

        shape = (4, 3)
        positions = tensor.input("positions", shape)
        scale = tensor.parameter("scale")
        self.deform = tensor.compile(group, [positions, scale], [positions * scale])
        self.rest = tensor.Tensor(group, shape)
        self.rest.view.buffer.set_data(0, tile.get_vertex_stream("position").read())
        self.vertices = tensor.Tensor(group, shape)
        builder = scene.add_renderer()
        self.ids = [builder.add_drawable(node) for node in (floor, caster, textured, overlay)]
        builder.add_drawable(self.sun)
        builder.bind_vertex_buffer(tile, "position", self.vertices.view)
        self.image = group.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
        self.pixels = tensor.Tensor(group, (size, size, 4), host_visible=True)
        self.graph = builder.create(group, group.add_render_pass(self.image))
        self.graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))

    def submit(self, scale=1., profile=True, copy=True):
        with direct.DrawScope(self.device) as frame:
            if profile:
                frame.enable_profiling()
            self.deform.record(frame, [self.rest.view, scale], [self.vertices.view])
            for identifier in self.ids:
                self.graph.drawable(identifier).draw(frame)
            if copy:
                tensor.copy_from_image(frame, self.image, self.pixels.view)
            return frame.submit()

    def pixel(self, x, y, z):
        at = self.graph.screen_coordinate(x, y, z)
        offset = (int(at.y)*self.size + int(at.x))*16
        return struct.unpack("=4f", self.pixels.view.buffer.get_data(offset, 16))

    def check(self, deferred):
        report = self.submit().profile()
        if report.gpu_milliseconds is not None:
            expected = ["compute", "shadow bounds", "shadow bounds", "shadow fit", "shadow 0"]
            expected += ["gbuffer", "deferred lighting"] if deferred else ["forward"]
            expected += ["transparency", "image copy"]
            labels = [part.label for part in report.passes]
            if labels != expected:
                raise AssertionError((labels, expected))
            times = [part.gpu_milliseconds for part in report.passes]
            if not all(isfinite(t) and t >= 0 for t in times) or not isclose(sum(times), report.gpu_milliseconds):
                raise AssertionError(times)
        if not 0 <= report.cpu_submit_milliseconds < float("inf"):
            raise AssertionError(report.cpu_submit_milliseconds)

        def compare(point, expected, tolerance):
            actual = self.pixel(*point)
            if not all(abs(a-b) <= tolerance for a, b in zip(actual, expected)):
                raise AssertionError((point, actual, expected))

        green = ((128/255 + .055)/1.055)**2.4
        compare((.48, 0, .15), (0, green, 1, 1), .003)
        compare((0, 0, .3), (.25, .75*green, .75, 1), .003)
        compare((.2, 1, 0), (0, 0, 0, 1), .002)
        self.sun.casts_shadows = False
        plain = self.submit(scale=.5, profile=False)
        plain.wait()
        if plain.profile() is not None:
            raise AssertionError("profiling leaked into the next frame")
        # Halving the tile exposes the red-lit floor. Turning off the shadow
        # also exposes the floor under the caster, without changing the camera.
        for point in ((.48, 0, 0), (.2, 1, 0)):
            r, g, b, a = self.pixel(*point)
            if not (r > .1 and g == b == 0 and a == 1):
                raise AssertionError((point, r, g, b, a))
        self.sun.casts_shadows = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=30, help="measured frames after warmup")
    parser.add_argument("--size", type=int, default=256, help="square output size in pixels")
    parser.add_argument("--draw-only", action="store_true", help="omit the image copy from measured frames")
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    if args.frames < 1 or args.size < 64:
        parser.error("use at least one frame and a size of at least 64")
    try:
        device = direct.Device(graphics=True, validation=args.validation)
    except RuntimeError as error:
        if str(error) != "no Vulkan graphics and compute device found":
            raise
        print(error)
        return 77
    print(f"{device.adapter.name}, {args.size} × {args.size}, medians over {args.frames} frames (ms)")
    print("Drawing only" if args.draw_only else "Drawing and copying to a host-visible tensor")
    for deferred in (False, True):
        fixture = Fixture(device, args.size, deferred)
        fixture.check(deferred)
        fixture.submit(copy=not args.draw_only).wait()
        reports = [fixture.submit(copy=not args.draw_only).profile() for _ in range(args.frames)]
        cpu = median(p.cpu_submit_milliseconds for p in reports)
        print(f"{'Deferred' if deferred else 'Forward'}    CPU submit {cpu:.4f}")
        if reports[0].gpu_milliseconds is None:
            print("  GPU timestamps unavailable on this queue")
            continue
        print(f"  GPU frame          {median(p.gpu_milliseconds for p in reports):9.4f}")
        for i, part in enumerate(reports[0].passes):
            ms = median(p.passes[i].gpu_milliseconds for p in reports)
            print(f"  {part.label:<18} {ms:9.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
