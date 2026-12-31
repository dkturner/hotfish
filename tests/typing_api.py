# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Static checks for a consumer of the installed Hotfish wheel."""

# pyright: strict, reportUnnecessaryTypeIgnoreComment=error

from pathlib import Path
from typing_extensions import assert_type

from hotfish import DType, canvas, direct, float32, geom, linalg, physics, pyscene, tensor

assert_type(float32, DType)
assert_type(direct.Size2D(640, 480).width, int)
assert_type(canvas.Canvas().add_text("Hotfish"), canvas.Text)


def inspect_mesh(mesh: pyscene.Mesh, texture: pyscene.Texture) -> None:
    assert_type(mesh.fallback_material, pyscene.Material | None)
    assert_type(texture.uses_srgb, bool)


def configure_shadows(scene: pyscene.Scene, graph: pyscene.RenderGraph, mesh: pyscene.Mesh) -> None:
    scene.shadow_settings = pyscene.ShadowSettings(resolution=1024, filter_radius=2,
                                                  depth_bias=.0002, slope_bias=3.)
    graph.shadow_settings = scene.shadow_settings
    assert_type(graph.shadow_settings.resolution, int)
    assert_type(graph.shadow_settings.slope_bias, float)
    quality = pyscene.ShadowSettings(cascade_count=3, cascade_distance=40, cascade_lambda=.7,
                                     ssao_strength=1, ssao_radius=.4)
    assert_type(quality.cascade_count, int)
    assert_type(quality.ssao_strength, float)
    builder = scene.add_renderer()
    builder.add_drawable(mesh)
    assert_type(builder.set_mesh_bounds(mesh, (-1, -1, -1), (1, 1, 1)), None)


def configure_hdr(scene: pyscene.Scene, graph: pyscene.RenderGraph, group: direct.ResourceGroup,
                  image: direct.Image) -> None:
    assert_type(scene.environment, pyscene.Environment | None)
    scene.environment = pyscene.Environment.from_rgb(1, 1, [2, 1, .5])
    scene.environment_settings = pyscene.EnvironmentSettings(rotation=.4, background=False)
    scene.post_processing = pyscene.PostProcessing(samples=4, temporal_aa=True, bloom=.2, lens_flare=.1)
    assert_type(graph.sample_count, int)
    assert_type(graph.set_optics(bloom=0.1, lens_flare=0.2), None)
    assert_type(graph.post_processing.threshold, float)
    graph.environment_settings = scene.environment_settings
    assert_type(graph.reset_history(), None)
    assert_type(group.add_render_pass(image, direct.MultisampleLevel.X4), direct.RenderPass)


def image_pass(group: direct.ResourceGroup, frame: direct.DrawContext, shader: direct.Shader) -> None:
    image = group.allocate_image(80, 60, direct.ImageFormat.R32_FLOAT, storage=True)
    pipeline = group.add_compute_pipeline(shader, 1, storage_image_count=1)
    binding = direct.ComputeBinding(image, direct.ComputeAccess.READ_WRITE)
    assert_type(frame.dispatch(pipeline, [binding]), None)


def sensor_outputs(group: direct.ResourceGroup, frame: direct.DrawContext, draw: pyscene.Drawable) -> None:
    channel = pyscene.SensorChannel
    target = pyscene.SensorTarget(group, 80, 60, batch=2, channels=[channel.DEPTH, channel.OBJECT_ID],
                                  multisample_level=direct.MultisampleLevel.X4, storage=True)
    assert_type(target.sample_count, int)
    assert_type(target.subpass, direct.Subpass)
    assert_type(target.image(channel.DEPTH), direct.Image)
    assert_type(target.tensor(channel.OBJECT_ID), tensor.Tensor)
    draw.object_id = 7
    assert_type(target.begin(frame), None)
    assert_type(target.record(frame, 1), None)


def custom_post(group: direct.ResourceGroup, output: direct.Subpass, color: direct.Image, depth: direct.Image,
                motion: direct.Image, frame: direct.DrawContext, camera: linalg.Mat4f) -> None:
    post = pyscene.PostProcessor(group, output, color, depth, motion, view_settings=pyscene.ViewSettings())
    assert_type(post.set_optics(bloom=.1, threshold=2), None)
    assert_type(post.draw(frame, current=camera, previous=camera, jitter=post.jitter()), None)
    assert_type(post.reset_history(), None)


def cull_instances(group: direct.ResourceGroup, frame: direct.DrawContext, bounds: direct.Buffer,
                   data: direct.Buffer, clip: linalg.Mat4f) -> None:
    visible = direct.InstanceCuller(group, 512, 32)
    assert_type(visible.record(frame, clip, bounds, data, 510, 3), None)
    assert_type(visible.record_indexed(frame, clip, bounds, data, 510, 36, vertex_offset=-2), None)
    assert_type(visible.instances, direct.Buffer)
    assert_type(visible.source_indices, direct.Buffer)
    assert_type(visible.arguments, direct.Buffer)


def indirect_draws(adapter: direct.AdapterInfo, builder: direct.PipelineBuilder,
                   frame: direct.DrawContext, commands: direct.Buffer, count: direct.Buffer) -> None:
    assert_type(adapter.max_draw_indirect_count, int)
    assert_type(adapter.draw_indirect_first_instance, bool)
    assert_type(adapter.draw_indirect_count, bool)
    assert_type(direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.INDIRECT, direct.BufferUsageFlag)
    assert_type(builder.add_vertex_binding(1, float32, [3], rate=direct.VertexInputRate.INSTANCE), int)
    assert_type(builder.add_vertex_binding(4, [direct.VertexLayout()], direct.VertexInputRate.INSTANCE), int)
    assert_type(frame.draw_indices(3, instance_count=4, first_index=1, vertex_offset=-1, first_instance=2), None)
    assert_type(frame.draw_vertices_indirect(commands, offset=4), None)
    assert_type(frame.draw_indices_indirect(commands, 2, stride=24, count_buffer=count, count_offset=4), None)


def record_video(window: direct.Window, device: direct.Device, frame: direct.DrawContext, image: direct.Image) -> None:
    assert_type(device.adapter.video_encode_h264, bool)
    with window.record_video(Path("window.mp4"), timing=direct.VideoTiming.REALTIME) as video:
        assert_type(video.encoder, direct.VideoEncoder)
        assert_type(video.fallback_reason, str)
        assert_type(video.frame_count, int)
    with direct.VideoRecorder(device, Path("offscreen.mp4"), encoder=direct.VideoEncoder.SOFTWARE) as writer:
        assert_type(writer.capture(frame, image), None)


def read_profile(frame: direct.DrawContext) -> None:
    assert_type(frame.enable_profiling(), bool)
    profile = frame.submit().profile()
    assert_type(profile, direct.FrameProfile | None)
    if profile is not None:
        assert_type(profile.cpu_submit_milliseconds, float)
        assert_type(profile.gpu_milliseconds, float | None)
        for timing in profile.passes:
            assert_type(timing.label, str)
            assert_type(timing.gpu_milliseconds, float)


def load(group: direct.ResourceGroup, contents: bytes) -> direct.Image:
    with group.upload_batch() as batch:
        assert_type(batch, direct.UploadBatch)
        image = group.load_image(contents)
    return image


scene = pyscene.Scene()
box = geom.PolygonMesh.cuboid(x=2., y=3., z=1.)
assert_type(box, geom.PolygonMesh)
geom.PolygonMesh.cuboid(x="wide")  # pyright: ignore[reportArgumentType]
mesh = scene.add_mesh(box)
assert_type(mesh, pyscene.Mesh)
assert_type(scene.add_mesh(box.to_triangle_mesh()), pyscene.Mesh)

matrix = linalg.translation(linalg.Vec3f(2., 3., 4.))
assert_type(matrix, linalg.Mat4f)
transform = scene.add_transform(matrix, name="offset")
assert_type(transform, pyscene.Transform)
assert_type(transform.scale(s=0.5), pyscene.Transform)
assert_type(transform.scale(x=2, y=1, z=1), pyscene.Transform)
assert_type(transform.rotate(x=0, y=0, z=1, angle=0.5), pyscene.Transform)
assert_type(transform.rotate(axis=(0, 0, 1), angle=0.5), pyscene.Transform)
assert_type(transform.rotate_quaternion(x=0, y=0, z=0, w=1), pyscene.Transform)
assert_type(transform.translate(x=1, y=2, z=3), pyscene.Transform)
assert_type(scene.add_transform(transform.matrix), pyscene.Transform)
scene["root"] = scene.add_apply().set(transform).then(mesh)

panel = geom.BSplineSurface.rectangle(1., 1., spans=(4, 5))
assert_type(panel, geom.BSplineSurface)
assert_type(panel.basis([(.25, .75)]), geom.SplineBasis)
assert_type(physics.TetrahedralMesh.box((1., 1., 1.)), physics.TetrahedralMesh)
assert_type(tensor.Coloring([[0]], 1), tensor.Coloring)
fabric = physics.Model()
cloth = fabric.add_shell(panel, physics.FabricMaterial())
assert_type(cloth, physics.DeformableBody)
assert_type(fabric.fabric_point_count(cloth), int)
woven = physics.FabricMaterial(bending_damping=.003, warp_bending_stiffness=.0004, weft_compression_stiffness=250)
assert_type(woven.coefficients(), list[float])
assert_type(physics.AVBD(fabric_linear_iterations=6).fabric_linear_iterations, int)
panel_x = tensor.input("panel", (56, 3))
assert_type(fabric.fabric_tangent_product(cloth, panel_x, panel_x, panel_x, .01), tensor.Expr)
assert_type(fabric.fabric_solve(panel_x, panel_x, .01, physics.inertia_block(panel_x, panel_x)), tensor.Expr)
assert_type(fabric.fabric_step([tensor.input("p", (56, 1, 3)), tensor.input("v", (56, 1, 3))], .01),
            physics.DeformableState)
strain = tensor.parameter("strain")
assert_type(tensor.element_derivatives(strain*strain, [strain]), tuple[list[tensor.Expr], list[tensor.Expr]])
assert_type(fabric.set_fabric_energy(cloth, lambda s, c: c.warp*s.warp*s.warp), None)
assert_type(fabric.pin_surface(cloth, weight=.5), physics.Constraint)
assert_type(fabric.pin_vertices(cloth, [0]), None)
assert_type(fabric.pin_vertices(cloth, [1], weights=[.5]), physics.Constraint)
assert_type(fabric.pin_vertices(cloth, [2], weight=.7), physics.Constraint)

body = physics.Model().add_rigid(physics.Box((2., 3., 1.)), mass=1.)
assert_type(body, physics.RigidBody)
assert_type(physics.RigidState(1, 2, 3, 4), physics.RigidState)
assert_type(tensor.input("x", (2, 3)) * 2., tensor.Expr)


def compile_program(device: direct.Device, x: tensor.Expr) -> None:
    assert_type(device.upload_stats, direct.UploadStats)
    assert_type(scene.add_renderer().prepare(device), None)
    assert_type(tensor.compile(device, [x], [x + x]), tensor.Program)
    assert_type(tensor.StreamGraph(device), tensor.StreamGraph)
    shader = pyscene.ShaderGraph()
    assert_type(shader.compile(), pyscene.ShaderProgram)
    assert_type(shader.sum_lights(lambda light: light.radiance), pyscene.ShaderValue)
    assert_type(shader.pbr(modifiers=[shader.sheen(), shader.clearcoat()]), pyscene.ShaderValue)
