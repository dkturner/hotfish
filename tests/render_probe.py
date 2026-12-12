import os
import struct

from hotfish import direct, pyscene, tensor


def probe(shader_mode, *, dedicated=False):
    pc = "dedicated" if dedicated else "standard"
    print(f"Scene probe {shader_mode}, {pc}", flush=True)
    os.environ["HOTFISH_RENDER_SHADER"] = shader_mode
    if dedicated:
        os.environ["HOTFISH_RENDER_DEDICATED"] = "1"
    device = direct.Device(graphics=True, validation=True)
    holder = device.add_resource_group()
    size = 33
    image = holder.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (size, size, 4), host_visible=True)
    scene = pyscene.Scene()
    mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
    shader = pyscene.ShaderGraph()
    shader.fragment((1, 0, 0, 1))
    material = scene.add_technique(shader).create_material()
    node = scene.add_apply().set(material).then(mesh)
    graph, drawable = scene.create_drawables(holder, [node], holder.add_render_pass(image))
    modes = ("indexed", "vertices", "indexed", "skip topology", "vertices", "indexed", "skip topology", "skip both")
    for i, mode in enumerate(modes):
        os.environ["HOTFISH_RENDER_MODE"] = mode
        z = 4.0 if i % 2 == 0 else 7.0
        graph.camera((0, 0, z), (0, 0, 0), (0, 1, 0))
        with direct.DrawScope(device) as frame:
            slot = frame.frame_slot()
            drawable.draw(frame)
            tensor.copy_from_image(frame, image, pixels.view)
            frame.submit().wait()
        data = list(struct.iter_unpack("=4f", pixels.view.buffer.get_data()))
        mid = data[(size * size) // 2]
        colored = sum(any(c != 0 for c in pixel[:3]) for pixel in data)
        print(f"  {mode}, slot {slot}, camera z {z}: center={mid}, colored_pixels={colored}", flush=True)
    if dedicated:
        del os.environ["HOTFISH_RENDER_DEDICATED"]


for mode in ("normal", "inspect vertex", "inspect fragment", "multiply"):
    probe(mode)
probe("normal", dedicated=True)
