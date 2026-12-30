# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Compare compute-generated Direct draws with indexed instancing, without reading back commands."""

import argparse
import struct

from hotfish import direct, float32, tensor


VERTEX = """#version 450
layout(location=0) in vec2 position;
layout(location=1) in vec2 center;
layout(location=2) in vec2 tint;
layout(location=0) out vec3 color;
void main() {
    gl_Position = vec4(position + center, 0.5, 1);
    color = vec3(tint, 1 - tint.x - tint.y);
}
"""

FRAGMENT = """#version 450
layout(location=0) in vec3 color;
layout(location=0) out vec4 result;
void main() { result = vec4(color, 1); }
"""

# A single workgroup generates the instance stream, indices and up to three commands.
# Each command starts on a 24-byte stride after one padding word.
GENERATE = """#version 450
layout(local_size_x=3) in;
layout(binding=0, std430) writeonly buffer Instances { vec4 instance[]; };
layout(binding=1, std430) writeonly buffer Indices { uint index[]; };
layout(binding=2, std430) writeonly buffer Arguments { uint args[]; };
layout(binding=3, std430) writeonly buffer Count { uint draws[]; };
layout(push_constant) uniform Options {
    uint visible;
    bool indexed;
    bool split;
    bool counted;
    uint first;
} pc;

void main() {
    uint i = gl_LocalInvocationIndex;
    instance[1+i] = vec4((float(i)-1)*.625, 0, float(i==0), float(i==1));
    index[2+i] = 2+i;
    if (i == 0)
        draws[1] = pc.split ? pc.visible : min(pc.visible, 1u);

    uint base = 1 + 6*i;
    args[base] = 3;
    // Counted multi-draw always contains three valid records. Only the GPU
    // count determines which ones execute, including the empty frame.
    args[base+1] = pc.split ? uint(pc.counted || i < pc.visible) : pc.visible;
    args[base+2] = 1;  // firstIndex or firstVertex
    if (pc.indexed)
        args[base+3] = uint(-1); // signed vertexOffset
    args[base+(pc.indexed ? 4 : 3)] = pc.first + (pc.split ? i : 0);
}
"""


def check(device):
    adapter = device.adapter
    group = device.add_resource_group()
    image = group.allocate_image(96, 32, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(group, (32, 96, 4), host_visible=True)
    subpass = group.add_render_pass(image).add_subpass()
    subpass.clear_color((0, 0, 0, 1))
    builder = group.add_pipeline()
    builder.vertex_shader(VERTEX)
    builder.fragment_shader(FRAGMENT)
    builder.backface_cull(False)
    builder.depth_test(False)
    builder.add_vertex_binding(0, float32, [2])
    builder.add_vertex_binding(16, [direct.VertexLayout(1, 0, 2), direct.VertexLayout(2, 8, 2)],
                               rate=direct.VertexInputRate.INSTANCE)
    pipeline = builder.attach(subpass)
    generate = group.add_compute_pipeline(direct.Shader.compile(GENERATE, direct.ShaderType.COMPUTE), 4, 20)
    usage = direct.BufferUsageFlag
    output = usage.STORAGE | usage.WRITABLE
    vertices = group.allocate_buffer(32)
    vertices.set_data(0, struct.pack("=8f", 0, 0, -.25, -.75, .25, -.75, 0, .75))
    instances = group.allocate_buffer(64, output | usage.VERTICES)
    indices = group.allocate_buffer(20, output | usage.INDICES)
    arguments = group.allocate_buffer(72, output | usage.INDIRECT)
    count = group.allocate_buffer(8, output | usage.INDIRECT)
    writes = [direct.ComputeBinding(b, direct.ComputeAccess.WRITE) for b in (instances, indices, arguments, count)]

    def render(n, indirect=False, indexed=True, split=False, counted=False, use_offset=False):
        first = int(not indirect or (adapter.draw_indirect_first_instance and not use_offset))
        with direct.DrawScope(device) as frame:
            frame.dispatch(generate, writes, push_constants=struct.pack("=5I", n, indexed, split, counted, first))
            frame.pipeline(pipeline)
            frame.vertex_buffer(vertices)
            frame.vertex_buffer(1, instances, offset=0 if first else 16)
            if indexed:
                frame.index_buffer(indices, offset=4)
            if indirect:
                draw = frame.draw_indices_indirect if indexed else frame.draw_vertices_indirect
                draw(arguments, 3 if split else 1, offset=4, stride=24,
                     count_buffer=count if counted else None, count_offset=4 if counted else 0)
            else:
                frame.draw_indices(3, instance_count=n, first_index=1, vertex_offset=-1, first_instance=1)
            tensor.copy_from_image(frame, image, pixels.view)
            frame.submit().wait()
        return pixels.view.buffer.get_data()

    multi = adapter.max_draw_indirect_count >= 3 and adapter.draw_indirect_first_instance
    for n in (3, 0, 1):
        reference = render(n)
        for i, x in enumerate((18, 48, 78)):
            rgb = struct.unpack_from("=3f", reference, (16*96+x)*16)
            if rgb != tuple(float(i == channel and i < n) for channel in range(3)):
                raise AssertionError(("instance color", n, i, rgb))
        for indexed in (False, True):
            if render(n, indirect=True, indexed=indexed, use_offset=True) != reference:
                raise AssertionError(("zero firstInstance", n, indexed))
            for split in (False, True) if multi else (False,):
                for counted in (False, True) if adapter.draw_indirect_count else (False,):
                    if render(n, True, indexed, split, counted) != reference:
                        raise AssertionError(("indirect draw mismatch", n, indexed, split, counted))
    print(f"Zero, one and three instances passed. Multi-draw {multi}, GPU count {adapter.draw_indirect_count}")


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
    check(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
