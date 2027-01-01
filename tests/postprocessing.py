# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Headless Vulkan checks for HDR import, antialiasing and optical effects."""

from array import array
import json
import math
from pathlib import Path
from struct import pack
import tempfile
import time

from hotfish import direct, linalg, pyscene, tensor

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

    def capture(self, transform=None):
        with direct.DrawScope(self.device) as frame:
            for draw in self.draws:
                draw.draw(frame, transform)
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


def custom_passes(device):
    """Render stripes with a custom shader, depth pass, and optional velocity pass."""
    group = device.add_resource_group()
    color = group.allocate_image(SIZE, SIZE, direct.ImageFormat.RGBA_FLOAT16)
    depth = group.allocate_image(SIZE, SIZE, direct.ImageFormat.D32_FLOAT)
    motion = group.allocate_image(SIZE, SIZE, direct.ImageFormat.RGBA_FLOAT32)
    output = group.allocate_image(SIZE, SIZE, direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(group, (SIZE, SIZE, 4), host_visible=True)

    def pipeline(image, body):
        builder = group.add_pipeline()
        builder.vertex_shader("""#version 450
            void main() {
                gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1, gl_VertexIndex == 2 ? 3 : -1, .5, 1);
            }""")
        builder.fragment_shader("""#version 450
            layout(push_constant) uniform Values {float value;};
        """ + body)
        builder.add_push_constants(4)
        builder.backface_cull(False)
        return builder.attach(group.add_render_pass(image).add_subpass())

    paint = pipeline(color, """
        layout(location=0) out vec4 result;
        void main() {
            result = vec4(vec3(4 * mod(floor(gl_FragCoord.x) + value, 2)), 1);
        }""")
    distance = pipeline(depth, "void main() { gl_FragDepth = value; }")
    velocity = pipeline(motion, """
        layout(location=0) out vec4 result;
        void main() { result = vec4(value, 0, 0, 0); }""")

    def processor(vectors):
        return pyscene.PostProcessor(group, group.add_render_pass(output).add_subpass(),
                                     color, depth, motion if vectors else None)

    def capture(post, phase, z=.5, active=None, **camera):
        with direct.DrawScope(device) as frame:
            for shader, value in ((paint, phase), (distance, z), (velocity, -1/SIZE)):
                frame.pipeline(shader)
                frame.push_constants(pack("=f", value))
                frame.draw_vertices(3)
            if active is not None:
                frame.render_pass(active)
            post.draw(frame, **camera)
            tensor.copy_from_image(frame, output, pixels.view)
            frame.submit().wait()
        data = array('f', pixels.view.buffer.get_data(0, SIZE*SIZE*16))
        return data[4*(SIZE//2 * SIZE + SIZE//2)]

    identity = linalg.Mat4f.identity()
    post = processor(False)
    first_jitter = post.jitter()
    assert capture(post, 0) == 0
    assert post.jitter() != first_jitter
    assert math.isclose(capture(post, 1), 2, abs_tol=.01)
    post.reset_history()
    assert post.jitter() == first_jitter
    singular = linalg.Mat4f.identity()
    singular[0].x = 0
    for invalid_camera in (dict(current=singular), dict(jitter=(math.nan, 0))):
        try:
            capture(post, 0, **invalid_camera)
        except ValueError:
            assert post.jitter() == first_jitter
        else:
            raise AssertionError("accepted invalid reprojection inputs")
    assert capture(post, 0) == 0
    assert capture(post, 1, z=.25) == 4  # Different depth rejects history.

    # Reproject to the stripe immediately on the left. Then do the same
    # with independently supplied motion while leaving the camera still.
    previous = linalg.translation(linalg.Vec3f(-2/SIZE, 0, 0))
    post.reset_history()
    capture(post, 0)
    assert math.isclose(capture(post, 1, current=identity, previous=previous), 4, abs_tol=.01)
    post.reset_history()
    capture(post, 0, current=previous)
    assert math.isclose(capture(post, 1, current=identity), 4, abs_tol=.01)
    # Scaling around the image centre changes which depth sample is
    # reconstructed. A half-pixel jitter places the test point at the centre.
    scale = linalg.Mat4f.identity()
    scale[0].x = 2
    post.reset_history()
    capture(post, 0)
    assert math.isclose(capture(post, 1, previous=scale, jitter=(.5, 0)), 2, abs_tol=.01)
    moving = processor(True)
    capture(moving, 0)
    assert math.isclose(capture(moving, 1), 4, abs_tol=.01)
    moving.set_optics(bloom=.5, threshold=1)
    assert capture(moving, 0) > .1
    moving.set_optics(threshold=10)
    assert math.isclose(capture(moving, 1), 4, abs_tol=.01)
    assert moving.post_processing.bloom == .5

    # The composite can be a later subpass of an already selected destination.
    destination = group.add_render_pass(output)
    destination.add_subpass().clear_color((0, 0, 0, 1))
    later = pyscene.PostProcessor(group, destination.add_subpass(), color, depth, motion)
    later.set_optics(bloom=.25)
    assert capture(later, 0, active=destination) > .1
    assert capture(later, 1, active=destination) > 4

    # Reuse the optics path without requiring temporal inputs.
    plain = pyscene.PostProcessor(group, group.add_render_pass(output).add_subpass(), color)
    assert plain.jitter() == [0, 0]
    assert capture(plain, 0) == 0
    plain.set_optics(lens_flare=.3)
    assert capture(plain, 0) > 0
    plain.set_optics(lens_flare=0)
    assert capture(plain, 0) == 0

    try:
        pyscene.PostProcessor(group, group.add_render_pass(color).add_subpass(), color)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted colour feedback on the same image")

    for invalid in (dict(depth=group.allocate_image(8, 8, direct.ImageFormat.D32_FLOAT)),
                    dict(depth=group.allocate_image(SIZE, SIZE)), dict(motion=motion)):
        try:
            pyscene.PostProcessor(group, group.add_render_pass(output).add_subpass(), color, **invalid)
        except ValueError:
            continue
        raise AssertionError("invalid postprocessing attachments")


def check_flare_edges(device):
    # Uniform highlights isolate the edge of the reflected image from scene detail.
    group = device.add_resource_group()
    color = group.allocate_image(SIZE, SIZE, direct.ImageFormat.RGBA_FLOAT16)
    source = group.add_render_pass(color)
    source.add_subpass().clear_color((4, 4, 4, 1))
    output = group.allocate_image(SIZE, SIZE, direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(group, (SIZE, SIZE, 4), host_visible=True)
    post = pyscene.PostProcessor(group, group.add_render_pass(output).add_subpass(), color)

    def capture(**settings):
        post.set_optics(threshold=1, **settings)
        with direct.DrawScope(device) as frame:
            frame.render_pass(source)
            post.draw(frame)
            tensor.copy_from_image(frame, output, pixels.view)
            frame.submit().wait()
        return array('f', pixels.view.buffer.get_data())[::4]

    flare = capture(lens_flare=1)
    mid = SIZE // 2
    # The 1.3x reflection crosses its source boundary about 11 pixels in.
    # The other reflections and halo are constant along these short profiles.
    for line in (flare[mid*SIZE:(mid+1)*SIZE], flare[mid::SIZE]):
        for profile in (line, line[::-1]):
            outside, inside = profile[10], profile[16]
            assert inside > outside + 1
            assert outside < profile[12] < profile[13] < inside, profile[9:17]
            assert max(abs(b-a) for a, b in zip(profile[9:16], profile[10:17])) < .5*(inside-outside)

    # Ordinary bloom should still reach the very edge of the viewport.
    bloom = capture(lens_flare=0, bloom=1)
    assert min(bloom) > 6.9 and max(bloom) - min(bloom) < .01


def check_camera_transition(device):
    target = panel(device, temporal_aa=True)
    graph = target.graph
    start = graph.view()
    destination = ((2, 1, 4), (1, 1, 5), (0, 1, 0))
    with direct.DrawScope(device) as frame:
        graph.camera(*destination, transition_seconds=1)
        graph.prepare_projection(frame)
        assert graph.view() == start

    # Infer the actual frame fraction from vertical travel. The view must rotate
    # -135 degrees about Y over the full flight, even across the quaternion sign change.
    time.sleep(.02)
    with direct.DrawScope(device) as frame:
        graph.prepare_projection(frame)
        pose = graph.view()
        t = -pose[3][1]
        assert 0 < t < 1
        angle = -3 * math.pi / 4 * t
        c, s = math.cos(angle), math.sin(angle)
        expected = ((c, 0, -s, 0), (0, 1, 0, 0), (s, 0, c, 0),
                    (-2*t*c - 4*s, -t, 2*t*s - 4*c, 1))
        for column, reference in zip(pose, expected):
            assert math.dist(column, reference) < 1e-5, (pose, expected)
        _, ray = graph.world_ray(direct.WindowCoordinate(SIZE/2, SIZE/2))
        assert math.dist(ray, (s, 0, -c)) < 1e-5
        target.draws[0].draw(frame)
        assert graph.view() == pose

    graph.camera((0, 0, 4), (0, 0, 0), (0, 1, 0), transition_seconds=1e-6)
    assert graph.view() == pose
    time.sleep(.001)
    target.capture()
    assert graph.view() == start

    graph.camera(*destination, transition_seconds=1)
    graph.camera(start)
    target.capture()
    assert graph.view() == start
    graph.camera(*destination, transition_seconds=1)
    graph.camera(*destination)
    end = graph.view()
    assert end != start
    target.capture()
    assert graph.view() == end


def check_motion(device):
    # Displace the triangle by many pixels. Its new edges should retain
    # bright samples from its previous position instead of blending with black.
    for kwargs in (dict(), dict(deferred=True), dict(samples=4)):
        target = panel(device, temporal_aa=True, **kwargs)
        target.capture()
        transform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 1))
        moved = target.capture(transform)
        assert any(6 < x < 8 for x in moved), ("missing object reprojection", kwargs)
        assert not any(moved[y*SIZE+x] for y in range(SIZE) for x in range(35))
        target.graph.reset_history()
        assert target.capture(transform) == panel(device, temporal_aa=True, **kwargs).capture(transform)



def moving_triangle(scene, mode):
    """Stretch and translate a triangle with skin weights, morph deltas or a model matrix."""
    data, views, accessors = bytearray(), [], []

    def stream(values, width, fmt="f"):
        block = pack("<" + fmt*len(values), *values)
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(block)))
        accessors.append(dict(bufferView=len(views)-1, componentType=5126 if fmt == "f" else 5123,
                              count=len(values)//width, type="SCALAR" if width == 1 else f"VEC{width}"))
        data.extend(block)
        return len(views)-1

    attributes = dict(POSITION=stream([-1, 0, .5, -.25, 0, .5, -.75, 0, -.5], 3),
                      NORMAL=stream([0, 1, 0]*3, 3))
    accessors[0].update(min=[-1, 0, -.5], max=[-.25, 0, .5])
    primitive = dict(attributes=attributes, material=0)
    model = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
                 materials=[dict(emissiveFactor=[1, 1, 1], doubleSided=True)],
                 meshes=[dict(primitives=[primitive])], bufferViews=views, accessors=accessors)
    # Each vertex moves by (1 + position.x / 2) times the animation parameter.
    weights = [.5, .875, .625]
    if mode == "skin":
        attributes["JOINTS_0"] = stream([0, 1, 0, 0]*3, 4, "H")
        attributes["WEIGHTS_0"] = stream([v for w in weights for v in (w, 1-w, 0, 0)], 4)
        model["nodes"][0]["skin"] = 0
        model["nodes"].extend([dict(name="slide"), dict(name="fixed")])
        model["scenes"][0]["nodes"].extend([1, 2])
        model["skins"] = [dict(joints=[1, 2])]
    elif mode == "morph":
        primitive["targets"] = [dict(POSITION=stream([v for w in weights for v in (w, 0, 0)], 3))]
        accessors[-1].update(min=[min(weights), 0, 0], max=[max(weights), 0, 0])
        model["meshes"][0]["weights"] = [0]
    primitive["indices"] = stream([0, 1, 2], 1, "H")
    model["buffers"] = [dict(uri="points.bin", byteLength=len(data))]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "triangle.gltf"
        (path.parent / "points.bin").write_bytes(data)
        path.write_text(json.dumps(model))
        return scene.load_gltf(path, morph_mode=pyscene.MorphMode.RETAIN)


def check_deformed_motion(device):
    def sequence(mode):
        scene = pyscene.Scene()
        scene.post_processing = pyscene.PostProcessing(temporal_aa=True)
        node = moving_triangle(scene, mode)
        target = Target(device, scene, [node, scene.add_light(intensity=0)])
        graph = target.graph

        def render(x):
            shift = x if mode == "model" else 0
            # First move vertices alone, then combine root motion with deformation.
            root = .125 if 0 < x < 1 else 0
            transform = linalg.translation(linalg.Vec3f(shift + root, 0, 0))
            transform[0].x = 1 + shift*.5
            with direct.DrawScope(device) as frame:
                if mode == "skin":
                    rig = graph.rig(0)
                    pose = rig.joint_pose("slide")
                    pose.translation = (x, 0, 0)
                    rig.set_joint_pose("slide", pose)
                    rig.record(frame)
                elif mode == "morph":
                    morph = graph.morph(0)
                    morph.weights = [x]
                    morph.record(frame)
                target.draws[0].draw(frame, transform)
                tensor.copy_from_image(frame, target.image, target.pixels.view)
                frame.submit().wait()
            return array("f", target.pixels.view.buffer.get_data())[::4]

        frames = [render(x) for x in (0, 1, .5, .25, .875)]
        graph.reset_history()
        assert render(0) == frames[0]
        return frames

    reference = sequence("model")
    assert any(.7 < c < .99 for c in reference[1])
    for mode in ("skin", "morph"):
        for expected, actual in zip(reference, sequence(mode)):
            error = max(abs(a-b) for a, b in zip(expected, actual))
            assert error < .002, (mode, error)


def check_blender(device):
    # Opaque and translucent subpasses share colour before the depth resolve.
    for mode in (pyscene.ShadowMode.PER_LIGHT, pyscene.ShadowMode.DEFERRED):
        scene = pyscene.Scene()
        model = scene.load_blender(Path(__file__).parent / "assets/blender/translucent.blend")
        scene.post_processing = pyscene.PostProcessing(temporal_aa=True)
        scene.shadow_mode = mode
        light = scene.add_light(direction=(0, 0, -1))
        target = Target(device, scene, [model, light])
        first = target.capture()
        target.graph.set_optics(bloom=.1, lens_flare=.2, threshold=.1)
        moved = target.capture(((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (.35, 0, 0, 1)))
        assert max(first) > 0 and max(moved) > 0 and first != moved


def check(device):
    custom_passes(device)
    check_flare_edges(device)
    check_blender(device)
    check_camera_transition(device)
    check_motion(device)
    check_deformed_motion(device)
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
        # Short Radiance scanlines use the flat RGBE decoder. Compare the
        # entire image with the equivalent linear panorama, including the sky.
        scene.environment = pyscene.Environment.from_rgb(4, 2, [4., 1., .5]*8, resolution=16)
        reference = Target(device, scene, [mesh, light]).capture()
        if max(abs(a-b) for a, b in zip(both, reference)) > .002:
            raise AssertionError("Decoded HDR environment disagrees with its linear RGB reference")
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
    runtime = panel(device, dynamic_optics=True)
    assert runtime.capture() == plain
    runtime.graph.set_optics(bloom=.4)
    assert runtime.capture() == bloom
    runtime.graph.set_optics(bloom=0, lens_flare=.3)
    assert runtime.capture() == flare
    runtime.graph.set_optics(threshold=10)
    assert runtime.capture() == plain
    try:
        runtime.graph.set_optics(threshold=0, bloom=math.nan)
    except ValueError:
        assert runtime.graph.post_processing.threshold == 10
    else:
        raise AssertionError("invalid runtime bloom")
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
