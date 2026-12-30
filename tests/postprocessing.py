# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Headless Vulkan checks for HDR import, antialiasing and optical effects."""

from array import array
import math
from pathlib import Path
import tempfile

from hotfish import direct, pyscene, tensor

SIZE = 96


class Target:
    def __init__(self, device, scene, nodes, *, level=direct.MultisampleLevel.NONE):
        self.device = device
        group = self.group = device.add_resource_group()
        self.image = group.allocate_image(SIZE, SIZE, format=direct.ImageFormat.RGBA_FLOAT32)
        self.pixels = tensor.Tensor(group, (SIZE, SIZE, 4), host_visible=True)
        render_pass = group.add_render_pass(self.image, level)
        self.graph, *self.draws = scene.create_drawables(group, nodes, render_pass)
        self.graph.camera((0, 0, 4), (0, 0, 0), (0, 1, 0))

    def capture(self):
        with direct.DrawScope(self.device) as frame:
            for draw in self.draws:
                draw.draw(frame)
            tensor.copy_from_image(frame, self.image, self.pixels.view)
            frame.submit().wait()
        result = array('f', self.pixels.view.buffer.get_data(0, SIZE*SIZE*16))
        if not all(map(math.isfinite, result)):
            raise AssertionError("nonfinite output")
        return result[::4]


def panel(device, *, level=direct.MultisampleLevel.NONE, view=False, deferred=False, **settings):
    scene = pyscene.Scene()
    scene.post_processing = pyscene.PostProcessing(**settings)
    if deferred:
        scene.shadow_mode = pyscene.ShadowMode.DEFERRED
    if view:
        scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.STANDARD, exposure=-4)
    shader = pyscene.ShaderGraph()
    shader.fragment((8, 8, 8, 1))
    paint = scene.add_technique(shader).create_material()
    mesh = scene.add_triangle_mesh([(-1.04, -.3, 0), (-.38, -.3, 0), (-.84, .35, 0)], [(0, 1, 2)])
    return Target(device, scene, [scene.add_apply().set(paint).then(mesh)], level=level)


def check(device):
    with tempfile.TemporaryDirectory() as folder:
        # Constant linear RGB (4, 1, 0.5), stored as Radiance RGBE.
        path = Path(folder) / "probe.hdr"
        path.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n" + bytes((128, 32, 16, 131))*8)
        scene = pyscene.Scene()
        scene.environment = pyscene.Environment(path, resolution=16)
        mesh = scene.add_triangle_mesh([(-1,-1,0), (1,-1,0), (0,1,0)], [(0,1,2)], normals=[(0,0,1)]*3)
        light = scene.add_light(direction=(0, 0, -1))
        target = Target(device, scene, [mesh, light])
        both = target.capture()
        target.graph.environment_settings = pyscene.EnvironmentSettings(intensity=0)
        direct_only = target.capture()
        center = SIZE*SIZE//2 + SIZE//2
        if abs(both[0]-4) > .002 or direct_only[0] or not 0 < direct_only[center] < both[center]-3:
            raise AssertionError(("HDR and direct light", both[0], both[center], direct_only[center]))

    plain = panel(device).capture()
    if set(plain) != {0., 8.}:
        raise AssertionError("unexpected unfiltered coverage")
    for kwargs in (dict(level=direct.MultisampleLevel.X4), dict(samples=4)):
        target = panel(device, **kwargs)
        if target.graph.sample_count > 1 and not any(0 < c < 8 for c in target.capture()):
            raise AssertionError("multisampled edges were not resolved")
    bloom = panel(device, bloom=.4).capture()
    flare = panel(device, lens_flare=.3).capture()
    dark = panel(device, bloom=1, lens_flare=1, threshold=10).capture()
    if dark != plain:
        raise AssertionError("threshold leaked light")
    if max(c for p, c in zip(plain, bloom) if p == 0) < .1:
        raise AssertionError("no glow around bright triangle")
    if max(flare[y*SIZE+x] for y in range(SIZE) for x in range(60, SIZE)) < .02:
        raise AssertionError("no reflected ghost")
    if not math.isclose(max(panel(device, bloom=.4, view=True).capture()), max(bloom)/16, abs_tol=.002):
        raise AssertionError("view transform must follow bloom")
    for settings in (dict(), dict(deferred=True), dict(samples=4, bloom=.1, lens_flare=.1)):
        target = panel(device, temporal_aa=True, **settings)
        first = target.capture()
        for _ in range(5):
            accumulated = target.capture()
        if first == accumulated or not any(.02 < c < 7.98 for c in accumulated):
            raise AssertionError(("missing temporal accumulation", settings))
        target.graph.reset_history()
        if target.capture() != first:
            raise AssertionError("reset did not restore the first jitter sample")
        target.graph.camera((4, 0, 4), (4, 0, 0), (0, 1, 0))
        if max(target.capture()) > .001:
            raise AssertionError("stale light after camera move")
    for invalid in (dict(samples=3), dict(bloom=-1), dict(lens_flare=math.inf), dict(threshold=math.nan)):
        try:
            panel(device, **invalid)
        except ValueError:
            continue
        raise AssertionError(("accepted invalid controls", invalid))


if __name__ == "__main__":
    try:
        device = direct.Device(graphics=True, validation=True)
    except RuntimeError as error:
        if str(error) == "no Vulkan graphics and compute device found":
            raise SystemExit(77)
        raise
    check(device)
    print(device.adapter.name, "HDR and postprocessing checks passed")
