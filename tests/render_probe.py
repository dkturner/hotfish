import os
import struct
import sys

from hotfish import DType, direct, pyscene, tensor

if "--window" in sys.argv:
    device = direct.Window(flags=direct.WindowCreateFlags.ENABLE_VALIDATION,
                           title="Hotfish render probe", width=160, height=160)
else:
    device = direct.Device(graphics=True, validation=True)
holder = device.add_resource_group()
print(device.adapter.name, flush=True)
width = 33
image = holder.allocate_image(width, width, format=direct.ImageFormat.RGBA_FLOAT32)
pixels = tensor.Tensor(holder, (width, width, 4), host_visible=True)
positions = [
    (-0.9, -0.9, 0.625), (0.9, -0.9, 0.625), (0.0, 0.9, 0.625),
]
vertices = holder.allocate_buffer(36, usage=direct.BufferUsageFlag.VERTICES | direct.BufferUsageFlag.WRITABLE)
vertices.set_data(0, struct.pack("=9f", *(coord for position in positions for coord in position)))
index_buffer = holder.allocate_buffer(12, usage=direct.BufferUsageFlag.INDICES | direct.BufferUsageFlag.WRITABLE)
index_buffer.set_data(0, struct.pack("=3I", 0, 1, 2))
identity = struct.pack("=16f", *(int(i % 5 == 0) for i in range(16)))
uniform_bytes = identity * 4 + struct.pack("=f", 0)
push_bytes = identity * 2 + struct.pack("=iii", 0, 0, 0)
vertex_uniform = """
layout(std140, set=0, binding=0) uniform Scene {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
    float time;
} scene;
"""
vertex_push = """
layout(push_constant) uniform Draw {
    mat4 model;
    mat4 modelInv;
    int material;
    int textureIndex;
    int jointTableIndex;
} object;
"""
fragment = """#version 450
layout(location=0) out vec4 color;
void main() { color = vec4(1, 0, 0, 1); }
"""


def report(name, frame):
    tensor.copy_from_image(frame, image, pixels.view)
    frame.submit().wait()
    data = list(struct.iter_unpack("=4f", pixels.view.buffer.get_data()))
    count = sum(pixel[0] > 0.5 for pixel in data)
    mid = data[(width * width) // 2]
    print(f"{name}: center={mid}, red_pixels={count}", flush=True)
    return count


def direct_draw(name, *, vertex_buffer=False, indexed=False, depth=False, uniform=False, push=False):
    render_pass = holder.add_render_pass(image)
    subpass = render_pass.add_subpass()
    builder = holder.add_pipeline()
    source = "#version 450\n"
    if uniform:
        source += vertex_uniform
        db = holder.add_descriptor_set()
        binding = db.add_uniform(len(uniform_bytes))
        descriptors = db.create()
        builder.add_descriptor_set(descriptors)
    if push:
        source += vertex_push
        builder.add_push_constants(len(push_bytes))
    if vertex_buffer:
        source += "layout(location=0) in vec3 position;\n"
        builder.add_vertex_binding(0, DType.float32, [3])
    else:
        source += "const vec3 points[3] = vec3[](" + ", ".join(
            "vec3(" + ", ".join(map(str, position)) + ")" for position in positions[:3]) + ");\n"
    matrix = ("scene.proj * scene.view * " if uniform else "") + ("object.model * " if push else "")
    position = "position" if vertex_buffer else "points[gl_VertexIndex]"
    source += f"void main() {{ gl_Position = {matrix}vec4({position}, 1); }}\n"
    builder.vertex_shader(source)
    builder.fragment_shader(fragment)
    builder.backface_cull(False)
    builder.depth_test(depth)
    pipeline = builder.attach(subpass)
    with direct.DrawScope(device) as frame:
        frame.pipeline(pipeline)
        if uniform:
            frame.set_uniform(descriptors, binding, uniform_bytes)
            frame.descriptor_set(0, descriptors)
        if push:
            frame.push_constants(push_bytes)
        if vertex_buffer:
            frame.vertex_buffer(vertices)
        if indexed:
            frame.index_buffer(index_buffer, 0)
            frame.draw_indices(3)
        else:
            frame.draw_vertices(3)
        return report(name, frame)


for name, settings in [
    ("constant vertex shader", {}),
    ("depth", {"depth": True}),
    ("vertex attributes", {"vertex_buffer": True}),
    ("vertex attributes + depth", {"vertex_buffer": True, "depth": True}),
    ("index buffer only", {"indexed": True}),
    ("indexed vertex attributes", {"indexed": True, "vertex_buffer": True}),
    ("camera uniform", {"uniform": True}),
    ("model push constants", {"push": True}),
    ("camera + model", {"uniform": True, "push": True}),
    ("scene-like Direct draw", {"vertex_buffer": True, "indexed": True, "depth": True, "uniform": True, "push": True}),
]:
    direct_draw(name, **settings)

for mode in ("dump-buffers", "minimal-scene", "fragment-only", "clip-space", "clip-no-sets", "no-material", "nonindexed",
             "default-topology", "whole-vertex-buffer"):
    os.environ["HOTFISH_RENDER_PROBE"] = mode
    scene = pyscene.Scene()
    mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
    shader = pyscene.ShaderGraph()
    shader.fragment((1, 0, 0, 1))
    material = scene.add_technique(shader).create_material()
    node = scene.add_apply().set(material).then(mesh)
    graph, drawable = scene.create_drawables(holder, [node], holder.add_render_pass(image))
    graph.camera((0, 0, 4), (0, 0, 0), (0, 1, 0))
    with direct.DrawScope(device) as frame:
        drawable.draw(frame)
        report("scene graph " + mode, frame)
