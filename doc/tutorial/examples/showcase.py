# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Exercise Hotfish rendering, Canvas, GPU computation, and tensor interchange."""

import argparse
import sys
from math import cos, isfinite, sin
from pathlib import Path
from struct import pack, unpack
from time import perf_counter

from hotfish import canvas, direct, linalg, physics, pyscene, tensor

from cloth import Cloth, DT, MAX_SUBSTEPS, RADIUS, make_grid, make_sphere, sphere_pose
from cloth_collision import Collision, sphere_field
from showcase_rig import make_pennant

HERE = Path(__file__).resolve().parent
COMPUTE = """#version 450
layout(local_size_x = 4) in;
layout(std430, binding = 0) writeonly buffer Output { float values[]; } result;
void main() {
    uint i = gl_GlobalInvocationID.x;
    result.values[i] = float(i + 1u);
}
"""
FILL = """#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(push_constant) uniform Time { float seconds; } clock;
void main() {
    float wave = 0.5 + 0.5 * sin(26.0 * uv.x + 15.0 * uv.y - 3.0 * clock.seconds);
    vec3 deepBlue = vec3(0.04, 0.24, 0.46);
    vec3 hotOrange = vec3(0.98, 0.25, 0.09);
    color = vec4(mix(deepBlue, hotOrange, 0.8 * wave), 1.0);
}
"""
SAMPLE = """#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D preview;
void main() {
    color = texture(preview, uv);
}
"""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_compute(device, framework=None, cuda=False):
    state = tensor.Tensor(device, (4,), host_visible=not cuda, cuda_shared=cuda)
    scratch = tensor.Tensor(device, (4,))
    readback = tensor.Tensor(device, (4,), host_visible=True)
    shader = direct.Shader.compile(COMPUTE, direct.ShaderType.COMPUTE)
    pipeline = device.add_compute_pipeline(shader, binding_count=1)
    device.dispatch(pipeline, [direct.ComputeBinding(state.view.buffer, direct.ComputeAccess.WRITE)])

    values = tensor.input("values", (4,))
    sequence = tensor.Sequence()
    sequence.append(tensor.compile(device, [values], [2 * values]), [state.view], [scratch.view])
    sequence.append(tensor.compile(device, [values], [values + 1]), [scratch.view], [readback.view])

    # The CPU handoff uses Hotfish's physics tensor as the DLPack consumer.
    host_tensor = physics.Tensor.zeros((2, 3))
    require(host_tensor.shape == (2, 3) and host_tensor.dtype == direct.DType.float32,
            "Physics tensor has the wrong shape or type")
    expected = (3, 5, 7, 9)
    with state.external_access() as shared:
        if not cuda:
            alias = physics.Tensor.from_dlpack(shared)
            require(alias.shape == (4,), "The DLPack consumer got the wrong shape")
            del alias
        if framework == "torch":
            import torch

            values_from_torch = torch.from_dlpack(shared)
            values_from_torch.add_(1)
            expected = (5, 7, 9, 11)
        elif framework == "tensorflow":
            from tensorflow.experimental import dlpack

            values_from_tf = dlpack.from_dlpack(shared.__dlpack__())
            require(tuple((values_from_tf + 1).numpy()) == (2, 3, 4, 5), "TensorFlow read the wrong compute result")

    sequence.run(device)
    actual = unpack("=4f", readback.view.buffer.get_data())
    require(actual == expected, f"Expected {expected} from Vulkan compute, got {actual}")
    transform = linalg.translation(linalg.Vec3f(2, 3, 4))
    point = transform * linalg.Vec4f(1, 0, 0, 1)
    require(tuple(point) == (3, 3, 4, 1), "Unexpected matrix transform")
    print("PASS  Vulkan compute, Tensor sequence, physics tensors, DLPack, and transforms")


def quad_vertex(bounds):
    x0, y0, x1, y1 = bounds
    return f"""#version 450
layout(location = 0) out vec2 uv;
void main() {{
    const vec2 corners[6] = vec2[6](
        vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 0), vec2(1, 1), vec2(0, 1));
    uv = corners[gl_VertexIndex];
    gl_Position = vec4(mix(vec2({x0}, {y0}), vec2({x1}, {y1}), uv), 0.0, 1.0);
}}
"""


class Preview:
    """Write to a texture with one pipeline, then draw that texture with another."""

    def __init__(self, resources, scene_subpass):
        target = resources.allocate_image(256, 128)
        offscreen = resources.add_render_pass(target)
        subpass = offscreen.add_subpass()
        fill = resources.add_pipeline()
        fill.vertex_shader(quad_vertex((-1.0, -1.0, 1.0, 1.0)))
        fill.fragment_shader(FILL)
        fill.depth_test(False)
        fill.backface_cull(False)
        fill.add_push_constants(4)
        self.offscreen = fill.attach(subpass)

        descriptors = resources.add_descriptor_set()
        descriptors.add_texture(target)
        self.texture = descriptors.create()
        sample = resources.add_pipeline()
        sample.vertex_shader(quad_vertex((0.54, -0.94, 0.95, -0.61)))
        sample.fragment_shader(SAMPLE)
        sample.depth_test(False)
        sample.backface_cull(False)
        sample.add_descriptor_set(self.texture)
        self.onscreen = sample.attach(scene_subpass)

    def record(self, frame, seconds):
        frame.pipeline(self.offscreen)
        frame.push_constants(pack("=f", seconds))
        frame.draw_vertices(6)

    def draw(self, frame):
        frame.pipeline(self.onscreen)
        frame.descriptor_set(0, self.texture)
        frame.draw_vertices(6)


def run_window(window, frames):
    scene = pyscene.Scene()
    background = scene.add_horizon(scene.add_material("skybox"))
    cells = 22
    positions, uv, faces = make_grid(cells)
    mesh = scene.add_triangle_mesh(positions, faces, normals=[(0, 0, 1)] * len(positions), texcoords=uv)
    material = scene.add_material("wireframe").set_param("baseColorFactor", (0.28, 0.65, 1, 1))
    fabric = scene.add_apply("Sheet").set(material).then(mesh)
    sphere = make_sphere(scene)
    placement = scene.add_transform().translate(1.38, 0.05, 0.28)
    pennant = scene.add_apply("Skinned pennant").set(placement).then(make_pennant(scene))

    cloth = Cloth(window, positions, faces, cells)
    collision = Collision(window, [sphere_field(RADIUS)], faces, cloth.positions.view, cloth.velocities.view,
                          cloth.predicted.view, MAX_SUBSTEPS)
    render_pass = window.add_render_pass()
    builder = scene.add_renderer()
    drawables = [builder.add_drawable(node) for node in (background, fabric, sphere, pennant)]
    cloth.bind(builder, mesh)
    graph = builder.create(window, render_pass)
    back, sheet, ball, flag = (graph.drawable(identifier) for identifier in drawables)
    rig = graph.rig(drawables[-1])
    graph.camera((2.15, -3.65, 1.9), (0.24, 0, 0.9))

    # Several materials can produce several scene subpasses sharing one color attachment.
    scene_subpass = render_pass.get_subpass(render_pass.subpass_count() - 1)
    preview = Preview(window, scene_subpass)
    document = canvas.Canvas.load(HERE / "showcase.xml")
    ui = canvas.CanvasRenderer(document, window, scene_subpass, render_pass.add_subpass(), render_pass.add_subpass())
    bindings = canvas.PropertyBag(status="Running", action="Pause", label="")
    paused = False

    def toggle():
        nonlocal paused
        paused = not paused
        bindings.set("action", "Resume" if paused else "Pause")

    bindings.set_event_handler("toggle", toggle)
    shown, ticks = 0, 0
    debt = 0.0
    last = perf_counter()
    while not window.should_close() and (frames is None or shown < frames):
        window.poll_events()
        with direct.DrawScope(window) as frame:
            now = perf_counter()
            elapsed = 1 / 60 if frames is not None else now - last
            last = now
            bindings.set("status", "Paused" if paused else f"Simulation  {ticks * DT:.2f} s")
            ui.update(frame, bindings)

            if not paused:
                debt = min(debt + elapsed, MAX_SUBSTEPS * DT)
                steps = int(debt / DT)
                debt -= steps * DT
                if steps:
                    poses = [sphere_pose((ticks + step) * DT) for step in range(steps + 1)]
                    cloth.record(frame, collision, poses)
                    ticks += steps

            seconds = ticks * DT
            angle = 0.55 * sin(3 * seconds)
            pose = rig.joint_pose("tip")
            pose.rotation = (0, sin(angle / 2), 0, cos(angle / 2))
            rig.set_joint_pose("tip", pose)
            rig.record(frame)
            preview.record(frame, seconds)

            back.draw(frame)
            ball.draw(frame, tuple(tuple(col) for col in sphere_pose(seconds)[0]))
            sheet.draw(frame)
            flag.draw(frame)
            preview.draw(frame)
            ui.draw(frame)
        shown += 1

    window.wait_idle()
    if frames is not None:
        require(shown == frames, f"Only {shown} of {frames} requested frames were rendered")
        shape = cloth.positions.view.shape
        x = tensor.input("position", shape)
        readback = tensor.Tensor(window, shape, host_visible=True)
        tensor.compile(window, [x], [x]).run(window, [cloth.positions.view], [readback.view])
        actual = memoryview(readback.view.buffer.get_data()).cast("f")
        require(all(isfinite(value) for value in actual), "The cloth produced non-finite coordinates")
        if ticks:
            require(min(actual[2::3]) < 2 and min(actual[2::3]) >= -1e-5, "The cloth did not fall above the floor")
        print(f"PASS  {shown} rendered frames with cloth, rigging, offscreen rendering, and Canvas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Only run the compute and interchange checks")
    parser.add_argument("--frames", type=int, help="Render a fixed frame count and check the cloth output")
    parser.add_argument("--validation", action="store_true", help="Enable installed Vulkan validation layers")
    parser.add_argument("--interop", choices=("torch", "tensorflow"), help="Also check an installed DLPack consumer")
    parser.add_argument("--cuda", action="store_true", help="Use a CUDA-enabled Hotfish build for interchange")
    args = parser.parse_args()
    if args.frames is not None and (args.frames < 1 or args.headless):
        parser.error("--frames requires a positive count and a window")
    if args.cuda and (sys.platform != "linux" or args.interop is None):
        parser.error("--cuda requires Linux, a CUDA-enabled Hotfish build, and --interop")

    device = direct.Device(validation=args.validation)
    check_compute(device, args.interop, args.cuda)
    if args.headless:
        return
    del device

    flags = direct.WindowCreateFlags.ENABLE_VALIDATION if args.validation else direct.WindowCreateFlags.DEFAULT
    window = direct.Window(flags=flags, title="Hotfish showcase", width=1000, height=640)
    try:
        run_window(window, args.frames)
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
