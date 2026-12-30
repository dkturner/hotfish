# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Render, filter a storage image in compute, sample it and read the resulting pixels."""

from array import array
import struct

from hotfish import direct, tensor


VERTEX = """#version 450
void main() {
    gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1, gl_VertexIndex == 2 ? 3 : -1, .5, 1);
}
"""

FILTER = """#version 450
layout(local_size_x=8, local_size_y=8) in;
layout(std430, binding=0) readonly buffer Parameters { float gain; };
layout(rgba32f, binding=1) uniform readonly image2D source;
layout(rgba32f, binding=2) uniform writeonly image2D destination;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, imageSize(destination)))) return;
    vec4 color = imageLoad(source, p);
    imageStore(destination, p, vec4(color.bgr * gain, color.a));
}
"""


def check(device):
    group = device.add_resource_group()
    width, height = 37, 19
    fmt = direct.ImageFormat.RGBA_FLOAT32
    a = group.allocate_image(width, height, fmt, storage=True)
    b = group.allocate_image(width, height, fmt, storage=True)
    output = group.allocate_image(width, height, fmt)
    source = group.add_render_pass(a)
    source.add_subpass().clear_color((1, 2, 3, 1))
    gain = group.allocate_buffer(4)
    gain.set_data(0, struct.pack("=f", 2))
    kernel = group.add_compute_pipeline(direct.Shader.compile(FILTER, direct.ShaderType.COMPUTE),
                                        binding_count=3, storage_image_count=2)
    bind, access = direct.ComputeBinding, direct.ComputeAccess

    def bindings(src, dst):
        return [bind(gain, access.READ), bind(src, access.READ), bind(dst, access.WRITE)]

    groups = ((width+7)//8, (height+7)//8, 1)
    textures = group.add_descriptor_set()
    textures.add_texture(b)
    inputs = textures.create()
    builder = group.add_pipeline()
    builder.vertex_shader(VERTEX)
    builder.fragment_shader("""#version 450
        layout(set=0, binding=0) uniform sampler2D filtered;
        layout(location=0) out vec4 result;
        void main() { result = texelFetch(filtered, ivec2(gl_FragCoord.xy), 0); }
    """)
    builder.add_descriptor_set(inputs)
    builder.backface_cull(False)
    draw = builder.attach(group.add_render_pass(output).add_subpass())
    pixels = tensor.Tensor(group, (height, width, 4), host_visible=True)
    with direct.DrawScope(device) as frame:
        frame.render_pass(source)
        frame.dispatch(kernel, bindings(a, b), groups)
        frame.dispatch(kernel, bindings(b, a), groups)
        frame.dispatch(kernel, bindings(a, b), groups)
        frame.pipeline(draw)
        frame.descriptor_set(0, inputs)
        frame.draw_vertices(3)
        tensor.copy_from_image(frame, output, pixels.view)
        frame.submit().wait()
    assert array("f", pixels.view.buffer.get_data()) == array("f", [24, 16, 8, 1]) * (width*height)

    # A separate compute submission and a following transfer use the same images.
    pending = device.submit_compute(kernel, bindings(b, a), groups)
    with direct.DrawScope(device) as frame:
        tensor.copy_from_image(frame, a, pixels.view)
        frame.submit().wait()
    assert pending.ready()
    assert array("f", pixels.view.buffer.get_data()) == array("f", [16, 32, 48, 1]) * (width*height)


if __name__ == "__main__":
    try:
        device = direct.Device(graphics=True, validation=True)
    except RuntimeError as error:
        if str(error) == "no Vulkan graphics and compute device found":
            raise SystemExit(77)
        raise
    check(device)
    print(device.adapter.name, "storage image checks passed")
