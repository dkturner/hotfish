# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Cull a field of columns on the GPU and compare both indirect draw paths with CPU culling."""

import argparse
from array import array
from math import cos, hypot, sin, sqrt
from pathlib import Path
import struct

from hotfish import direct, float32, linalg, tensor


VERTEX = """#version 450
layout(location=0) in vec3 corner;
layout(location=1) in vec4 column;
layout(location=0) out vec3 position;
layout(location=1) flat out float height;
layout(push_constant) uniform Camera { mat4 clipFromWorld; };
void main() {
    height = column.w;
    position = column.xyz + corner * vec3(.45, .45, height * .5);
    gl_Position = clipFromWorld * vec4(position, 1);
}
"""

FRAGMENT = """#version 450
layout(location=0) in vec3 position;
layout(location=1) flat in float height;
layout(location=0) out vec4 pixel;
void main() {
    vec3 normal = abs(normalize(cross(dFdy(position), dFdx(position))));
    vec3 base = mix(vec3(.06,.20,.50), vec3(.08,.84,.79), smoothstep(.4,3.6,height));
    base = mix(base, vec3(1,.72,.25), smoothstep(3.7,5.2,height));
    pixel = vec4(base * dot(normal, vec3(.63,.35,1)), 1);
}
"""


def columns():
    for row in range(48):
        for col in range(48):
            x, y = col - 23.5, row - 23.5
            h = .5 + 4.9 * (.5 + .5*cos(.66*hypot(x, y) + .6*sin(.4*y)))**2
            yield (x, y, h/2, h), (x, y, h/2, sqrt(.45**2 * 2 + (h/2)**2))


def camera(scale, offset):
    # Orthographic projection. The last row keeps w=1 and Z maps to [0,1].
    v = linalg.Vec4f
    return linalg.Mat4f(v(.8*scale, .36*1.5*scale, -.0048, 0),
                        v(-.6*scale, .48*1.5*scale, -.0064, 0),
                        v(0, -.8*1.5*scale, -.006, 0),
                        v(offset, 2.4*scale, .5, 1))


def cpu_visible(matrix, sphere):
    x, y, z, radius = sphere
    p = matrix * linalg.Vec4f(x, y, z, 1)
    for axis, low in enumerate((-1, -1, 0)):
        projected_radius = radius * hypot(*(matrix[i][axis] for i in range(3)))
        if p[axis] < low - projected_radius or p[axis] > 1 + projected_radius:
            return False
    return True


def check(device, output, validation):
    group = device.add_resource_group()
    width, height = (960, 640) if output else (240, 160)
    image = group.allocate_image(width, height, direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(group, (height, width, 4), host_visible=True)
    subpass = group.add_render_pass(image).add_subpass()
    subpass.clear_color((.035, .06, .11, 1))
    builder = group.add_pipeline()
    builder.vertex_shader(VERTEX)
    builder.fragment_shader(FRAGMENT)
    builder.add_push_constants(64)
    builder.backface_cull(False)
    builder.add_vertex_binding(0, float32, [3])
    builder.add_vertex_binding(1, float32, [4], rate=direct.VertexInputRate.INSTANCE)
    pipeline = builder.attach(subpass)

    def upload(data):
        buffer = group.allocate_buffer(len(data))
        buffer.set_data(0, data)
        return buffer

    corners = [struct.pack("=3f", *(1 if i & bit else -1 for bit in (1, 2, 4))) for i in range(8)]
    triangles = [0,1,3, 0,3,2, 4,6,7, 4,7,5, 0,4,5, 0,5,1,
                 2,3,7, 2,7,6, 0,2,6, 0,6,4, 1,5,7, 1,7,3]
    indexed_vertices = upload(b"".join(corners))
    indices = upload(struct.pack("=37I", 0, *(i+1 for i in triangles)))
    vertices = upload(bytes(12) + b"".join(corners[i] for i in triangles))

    records, spheres = zip(*columns())
    stream = upload(b"".join(struct.pack("=4f", *record) for record in records))
    bounds = upload(b"".join(struct.pack("=4f", *sphere) for sphere in spheres))
    culler = direct.InstanceCuller(group, len(records), 16, host_visible=validation)
    reference = group.allocate_buffer(stream.size)

    def render(clip, selected, indexed, indirect):
        # The CPU list is used only to generate a reference draw.
        if not indirect and selected:
            reference.set_data(0, b"".join(struct.pack("=4f", *records[i]) for i in selected))
        with direct.DrawScope(device) as frame:
            if indirect:
                if indexed:
                    culler.record_indexed(frame, clip, bounds, stream, len(records), 36,
                                          first_index=1, vertex_offset=-1)
                else:
                    culler.record(frame, clip, bounds, stream, len(records), 36, first_vertex=1)
            frame.pipeline(pipeline)
            frame.push_constants(bytes(clip))
            frame.vertex_buffer(0, indexed_vertices if indexed else vertices)
            frame.vertex_buffer(1, culler.instances if indirect else reference)
            if indexed:
                frame.index_buffer(indices)
                if indirect:
                    frame.draw_indices_indirect(culler.arguments)
                else:
                    frame.draw_indices(36, len(selected), first_index=1, vertex_offset=-1)
            elif indirect:
                frame.draw_vertices_indirect(culler.arguments)
            else:
                frame.draw_vertices(36, len(selected), first_vertex=1)
            tensor.copy_from_image(frame, image, pixels.view)
            frame.submit().wait()
        if indirect and validation:
            # Diagnostic readback occurs only after the GPU has consumed the command.
            count, = struct.unpack("=I", culler.arguments.get_data(4, 4))
            assert count == len(selected)
            if count:
                assert list(array("I", culler.source_indices.get_data(0, 4*count))) == selected
        return pixels.view.buffer.get_data()

    for name, clip in [("full", camera(.018, 0)), ("empty", camera(.018, 2)), ("partial", camera(.083, 0))]:
        selected = [i for i, sphere in enumerate(spheres) if cpu_visible(clip, sphere)]
        assert name == ("empty" if not selected else "full" if len(selected) == len(records) else "partial")
        for indexed in (True, False):
            expected = render(clip, selected, indexed, False)
            actual = render(clip, selected, indexed, True)
            assert expected == actual, (name, indexed)
            assert (actual == struct.pack("=4f", .035, .06, .11, 1) * (width*height)) == (name == "empty")
        print(f"{name} view matched CPU culling ({len(selected)} of {len(records)} instances)")
        if output and name == "partial":
            rgb = bytes(round(min(1, max(0, x))*255) for i, x in enumerate(array("f", actual)) if i % 4 != 3)
            output.write_bytes(f"P6\n{width} {height}\n255\n".encode() + rgb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--output", type=Path, help="Save the partially visible view as a PPM image")
    args = parser.parse_args()
    try:
        device = direct.Device(graphics=True, validation=args.validation)
    except RuntimeError as error:
        if str(error) == "no Vulkan graphics and compute device found":
            raise SystemExit(77)
        raise
    print(device.adapter.name)
    check(device, args.output, args.validation)
