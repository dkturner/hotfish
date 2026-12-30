# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Headless Vulkan checks for Direct and scene sensor attachments."""

from array import array
import math
import struct
import unittest

import hotfish
from hotfish import direct, geom, physics, pyscene, tensor
from hotfish.pyscene import SensorChannel as C

check = unittest.TestCase()
LABEL = 2**24 + 1  # Detect accidental conversion to float.


def direct_pass(device):
    group = device.add_resource_group()
    target = pyscene.SensorTarget(group, 7, 5, batch=2, channels=[C.OBJECT_ID, C.DEPTH], host_visible=True)
    assert target.channels == [C.OBJECT_ID, C.DEPTH]
    with check.assertRaises(ValueError):
        target.subpass.clear_color((1, 0, 0, 0))
    with check.assertRaises(ValueError):
        target.tensor(C.COLOR)
    with check.assertRaises(ValueError):
        target.image(C.NORMALS)
    for args in (dict(channels=[]), dict(batch=0), dict(channels=[C.COLOR, C.COLOR])):
        with check.assertRaises(ValueError):
            pyscene.SensorTarget(group, 4, 4, **args)

    builder = group.add_pipeline()
    builder.vertex_shader("""#version 450
        void main() {
            gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1, gl_VertexIndex == 2 ? 3 : -1, .5, 1);
        }""")
    builder.fragment_shader("""#version 450
        layout(location=0) out int label;
        layout(location=1) out float depth;
        void main() {
            if (gl_FragCoord.x > 4) discard;
            label = 16777217;
            depth = gl_FragCoord.y;
        }""")
    builder.backface_cull(False)
    pipeline = builder.attach(target.subpass)
    labels = target.tensor(C.OBJECT_ID).view
    depth = target.tensor(C.DEPTH).view
    assert labels.dtype == hotfish.int32 and depth.dtype == hotfish.float32
    assert labels.shape == depth.shape == [2, 5, 7]

    # Reuse the attachments for odd-sized batch slices and across in-flight frames.
    for _ in range(device.frame_slot_count() + 1):
        with direct.DrawScope(device) as frame:
            with check.assertRaises(RuntimeError):
                target.record(frame)
            frame.pipeline(pipeline)
            frame.draw_vertices(3)
            with check.assertRaises(IndexError):
                target.record(frame, 2)
            target.record(frame, 1)
            with check.assertRaises(RuntimeError):
                target.record(frame)
            target.begin(frame)
            target.record(frame, 0)
            submission = frame.submit()
    submission.wait()
    assert list(array("i", labels.buffer.get_data())) == [0]*35 + ([LABEL]*4 + [0]*3)*5
    assert list(array("f", depth.buffer.get_data())) == [0]*35 + [
        y + .5 if x < 4 else 0 for y in range(5) for x in range(7)]


def multisampled(device):
    group = device.add_resource_group()
    # Put the integer attachment first. A nonzero label must never pass through float.
    channels = [C.OBJECT_ID, C.NORMALS, C.COLOR, C.DEPTH]
    target = pyscene.SensorTarget(group, 4, 1, channels=channels, batch=2, host_visible=True,
                                  multisample_level=direct.MultisampleLevel.X4, storage=True)
    count = target.sample_count
    assert count in (1, 2, 4)
    builder = group.add_pipeline()
    builder.vertex_shader("""#version 450
        void main() {
            gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1, gl_VertexIndex == 2 ? 3 : -1, .5, 1);
        }""")
    builder.fragment_shader("""#version 450
        layout(push_constant) uniform Params { int layer; };
        layout(location=0) out int label;
        layout(location=1) out vec4 normal;
        layout(location=2) out vec4 color;
        layout(location=3) out float depth;
        void main() {
            int x = int(gl_FragCoord.x);
            if (x == 3 || (layer == 0 && x == 0)) discard;
            // Sample zero is farther except for a tie at pixel two.
            gl_SampleMask[0] = 1 << layer;
            gl_FragDepth = layer == 0 || x == 2 ? .75 : .25;
            label = 16777217 + layer;
            normal = layer == 0 ? vec4(1,0,0,1) : vec4(0,1,0,1);
            color = layer == 0 ? vec4(4,0,0,1) : vec4(0,2,0,1);
            depth = layer == 0 ? 6 : 2;
        }""")
    builder.add_push_constants(4)
    builder.backface_cull(False)
    pipeline = builder.attach(target.subpass)

    # Consume the resolved signed integer image directly in compute, then copy
    # again. The original sensor tensors must retain the unmodified labels.
    shader = direct.Shader.compile("""#version 450
        layout(local_size_x=4) in;
        layout(r32i, binding=0) uniform iimage2D ids;
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            imageStore(ids, p, imageLoad(ids, p) + 7);
        }""", direct.ShaderType.COMPUTE)
    with check.assertRaises(ValueError):
        group.add_compute_pipeline(shader, 1, storage_image_count=2)
    for fmt, cube in ((direct.ImageFormat.RGBA32_SRGB, False), (direct.ImageFormat.D32_FLOAT, False),
                      (direct.ImageFormat.RGBA_FLOAT32, True)):
        with check.assertRaises(ValueError):
            group.allocate_image(4, 4, fmt, cubemap=cube, storage=True)
    modify = group.add_compute_pipeline(shader, 1, storage_image_count=1)
    updated = tensor.Tensor(group, (1, 4), host_visible=True, dtype=hotfish.int32)
    labels = target.image(C.OBJECT_ID)
    ordinary = group.allocate_image(4, 1, direct.ImageFormat.R32_SINT)
    for invalid in (ordinary, group.allocate_buffer(16)):
        with check.assertRaises(ValueError):
            device.dispatch(modify, [direct.ComputeBinding(invalid, direct.ComputeAccess.READ_WRITE)])
    with direct.DrawScope(device) as frame:
        with check.assertRaises(ValueError):
            tensor.copy_from_image(frame, labels, updated.view)
        frame.pipeline(pipeline)
        for layer in range(min(2, count)):
            frame.push_constants(struct.pack("i", layer))
            frame.draw_vertices(3)
        target.record(frame, 0)
        frame.dispatch(modify, [direct.ComputeBinding(labels, direct.ComputeAccess.READ_WRITE)])
        tensor.copy_from_image(frame, labels, updated.view)
        target.begin(frame)
        target.record(frame, 1)
        frame.submit().wait()
    ids, normals, colors, depths = [array(fmt, target.tensor(c).view.buffer.get_data())
                                    for fmt, c in zip("ifff", channels)]
    expected = [LABEL+1, LABEL+1, LABEL, 0] if count > 1 else [0, LABEL, LABEL, 0]
    assert list(ids) == expected + [0]*4, ids
    assert list(array("i", updated.view.buffer.get_data())) == [label+7 for label in expected]
    for i, label in enumerate(ids):
        assert depths[i] == {0: 0, LABEL: 6, LABEL+1: 2}[label]
        assert list(normals[4*i:4*i+4]) == {0: [0]*4, LABEL: [1,0,0,1], LABEL+1: [0,1,0,1]}[label]
        a, b = int(i in (1, 2)), int(i < 3 and count > 1)
        assert list(colors[4*i:4*i+4]) == [4*a/count, 2*b/count, 0, (a+b)/count]
    print("Sensor sample count", count)


def prepared_scene(device):
    # Specialise a prepared graph for an out-of-order subset without a colour output.
    scene = pyscene.Scene()
    target = pyscene.SensorTarget(device, 9, 9, channels=[C.OBJECT_ID, C.DEPTH])
    node = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
    builder = scene.add_renderer()
    key = builder.add_drawable(node)
    builder.prepare(device)
    graph = builder.create(device, target.subpass)
    graph.camera((0, 0, 2), (0, 0, 0), (0, 1, 0))
    draw = graph.drawable(key)
    draw.object_id = LABEL

    # Resample both attachments after their transfer reads, including the integer texture.
    group = device.add_resource_group()
    ds = group.add_descriptor_set()
    for channel in target.channels:
        ds.add_texture(target.image(channel))
    textures = ds.create()
    output = group.allocate_image(9, 9, direct.ImageFormat.R32_FLOAT)
    pixels = tensor.Tensor(group, (9, 9), host_visible=True)
    builder = group.add_pipeline()
    builder.add_descriptor_set(textures)
    builder.vertex_shader("""#version 450
        void main() {
            gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1, gl_VertexIndex == 2 ? 3 : -1, .5, 1);
        }""")
    builder.fragment_shader("""#version 450
        layout(set=0, binding=0) uniform isampler2D ids;
        layout(set=0, binding=1) uniform sampler2D depths;
        layout(location=0) out float result;
        void main() {
            ivec2 p = ivec2(gl_FragCoord.xy);
            result = texelFetch(ids, p, 0).r == 16777217 ? texelFetch(depths, p, 0).r : 0;
        }""")
    builder.backface_cull(False)
    pipeline = builder.attach(group.add_render_pass(output).add_subpass())
    with direct.DrawScope(device) as frame:
        draw.draw(frame)
        target.record(frame)
        frame.pipeline(pipeline)
        frame.descriptor_set(0, textures)
        frame.draw_vertices(3)
        tensor.copy_from_image(frame, output, pixels.view)
        frame.submit().wait()
    assert math.isclose(array("f", pixels.view.buffer.get_data())[40], 2, abs_tol=1e-5)


def robot_reference(device):
    # Reuse the known cube and camera setup from test_pose_camera_from_replayed_poses.
    mesh = geom.PolygonMesh.cuboid(.4, .4, .4).to_triangle_mesh()
    poses = tensor.Tensor(device, (1, 1, 7), host_visible=True)
    poses.view.buffer.set_data(0, struct.pack("7f", 0, 0, 0, 0, 0, 0, 1))
    camera = physics.PoseCamera(device, poses.view, [physics.BodyMesh(0, mesh, "cube")],
                                width=21, height=21, host_visible=True)
    camera.set_view(0, (0, -2, 0), (0, 0, 0))
    scene = pyscene.Scene()
    scene.post_processing = pyscene.PostProcessing(temporal_aa=True, samples=4, bloom=1)
    scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.STANDARD)
    target = pyscene.SensorTarget(device, 21, 21, batch=2, host_visible=True)
    cube = scene.add_mesh(mesh)
    graph, draw = scene.create_drawables(device, [cube], target.subpass)
    assert draw.object_id == camera.labels["cube"]
    draw.object_id = LABEL

    for _ in range(2):
        with direct.DrawScope(device) as frame:
            reference = camera.record(frame)
            for index, (eye, up) in enumerate([((0, -2, 0), (0, 0, 1)), ((0, 0, 3), (0, 1, 0))]):
                graph.camera(eye, (0, 0, 0), up)
                draw.draw(frame)
                target.record(frame, index)
            frame.submit().wait()
        color, depth, normals, labels = [array(fmt, target.tensor(c).view.buffer.get_data())
                                         for fmt, c in zip("fffi", target.channels)]
        for i, (link, distance, _, valid) in enumerate(struct.iter_unpack("4f", reference.view.buffer.get_data())):
            assert labels[i] == (LABEL if link else 0)
            assert math.isclose(depth[i], distance, abs_tol=1e-5)
            assert normals[i*4+3] == valid
            if not valid:
                assert not any(color[i*4:i*4+4]) and not any(normals[i*4:i*4+4])
        for i, z, normal in ((220, 1.8, (0, -1, 0, 1)), (661, 2.8, (0, 0, 1, 1))):
            assert labels[i] == LABEL and math.isclose(depth[i], z, abs_tol=1e-5)
            assert math.dist(normals[i*4:i*4+4], normal) < 1e-5


def visibility(device):
    scene = pyscene.Scene()
    target = pyscene.SensorTarget(device, 17, 13, host_visible=True)

    def triangle(z, value, coverage):
        mesh = scene.add_triangle_mesh([(-1, -1, z), (1, -1, z), (0, 1, z)], [(0, 1, 2)])
        shader = pyscene.ShaderGraph()
        shader.fragment((value, 0, 0, .25), coverage=coverage)
        return scene.add_apply().set(scene.add_technique(shader).create_material()).then(mesh)

    nodes = [triangle(0, 1, "solid"), triangle(1, 4, "solid"), triangle(2, 8, "clip"), triangle(2, 9, "blended")]
    graph, *draws = scene.create_drawables(device, nodes, target.subpass)
    graph.camera((0, 0, 4), (0, 0, 0), (0, 1, 0))
    with direct.DrawScope(device) as frame:
        for draw in reversed(draws):
            draw.draw(frame)
        target.record(frame)
        frame.submit().wait()
    assert struct.unpack_from("i", target.tensor(C.OBJECT_ID).view.buffer.get_data(), 110*4)[0] == 2
    assert struct.unpack_from("f", target.tensor(C.DEPTH).view.buffer.get_data(), 110*4)[0] == 3
    assert struct.unpack_from("f", target.tensor(C.COLOR).view.buffer.get_data(), 110*16)[0] == 4


if __name__ == "__main__":
    try:
        device = direct.Device(graphics=True, validation=True)
    except RuntimeError as error:
        if str(error) == "no Vulkan graphics and compute device found":
            raise SystemExit(77)
        raise
    direct_pass(device)
    multisampled(device)
    prepared_scene(device)
    robot_reference(device)
    visibility(device)
    print(device.adapter.name, "sensor checks passed")
