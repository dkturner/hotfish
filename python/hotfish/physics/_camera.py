# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Render batched robot observations directly from Vulkan rigid poses."""

from math import hypot, isfinite
from operator import index
from struct import pack
from types import MappingProxyType

from .. import DType, direct, pyscene, tensor


def _posed_positions(pose, local):
    x, y, z, w = (pose[:, i, None] for i in range(3, 7))
    px, py, pz = (local[:, i] for i in range(3))
    # Rotate by the unit XYZW quaternion, then translate by the body origin.
    tx, ty, tz = 2 * (y * pz - z * py), 2 * (z * px - x * pz), 2 * (x * py - y * px)
    return tensor.stack([
        pose[:, 0, None] + px + w * tx + y * tz - z * ty,
        pose[:, 1, None] + py + w * ty + z * tx - x * tz,
        pose[:, 2, None] + pz + w * tz + x * ty - y * tx,
    ])


class PoseCamera:
    """Render body-local meshes from a float32 pose view shaped (batch, bodies, 7).

    Observations are packed float32 (batch, height, width, 4). The channels hold
    label ID, camera-axis depth in metres, zero, and validity. Background is all zero.
    Distinct labels receive IDs starting at one, in order of appearance.
    """

    def __init__(self, resources, poses, meshes, *, width=160, height=120,
                 host_visible=False, cuda_shared=False):
        width, height = index(width), index(height)
        if width < 1 or height < 1:
            raise ValueError("camera width and height must be positive")
        if len(poses.shape) != 3 or poses.shape[-1] != 7 or poses.dtype != DType.float32:
            raise ValueError("poses must be a float32 tensor view with shape (batch, bodies, 7)")
        batch, bodies, _ = poses.shape
        bindings = tuple(meshes)
        if not bindings:
            raise ValueError("camera requires at least one mesh")
        self._resources = resources.add_resource_group()
        self._scene = scene = pyscene.Scene()
        self._observations = tensor.Tensor(self._resources, (batch, height, width, 4),
                                           host_visible=host_visible, cuda_shared=cuda_shared)
        shader = pyscene.ShaderGraph()
        link_id = shader.param("link_id", 0.0)
        shader.fragment(shader.rgba(link_id, 0.0 - shader.view_position()[2], 0.0, 1.0))
        technique = scene.add_technique(shader)
        pose_input = tensor.input("poses", poses.shape)
        inputs, outputs = [pose_input], []
        self._inputs = [poses]
        self._outputs = []
        render_meshes = []
        labels = {}
        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.VERTICES | direct.BufferUsageFlag.WRITABLE
        for mesh_index, binding in enumerate(bindings):
            body = index(binding.body)
            if body < 0 or body >= bodies:
                raise ValueError("camera mesh body is outside the pose tensor")
            if not isinstance(binding.label, str) or not binding.label:
                raise ValueError("camera mesh needs a nonempty label")
            label = labels.setdefault(binding.label, len(labels) + 1)
            geometry = binding.mesh
            if not geometry.num_triangles:
                raise ValueError("camera mesh needs at least one triangle")
            points = geometry.positions
            mesh = scene.add_triangle_mesh(points, geometry.triangles, name=f"mesh_{mesh_index}")
            material = technique.create_material().set_param("link_id", float(label))
            node = scene.add_apply().set(material).then(mesh)
            local = tensor.input(f"local_{mesh_index}", (len(points), 3))
            inputs.append(local)
            coordinates = tensor.Tensor(self._resources, local.shape)
            coordinates.view.buffer.set_data(0, pack(f"={len(points) * 3}f", *(v for p in points for v in p)))
            self._inputs.append(coordinates.view)
            vertices = _posed_positions(pose_input[:, body], local)
            outputs.append(vertices)
            buffer = self._resources.allocate_buffer(batch * len(points) * 12, usage=usage)
            view = tensor.TensorView(buffer, vertices.shape)
            self._outputs.append(view)
            render_meshes.append((mesh, node, buffer, local.shape, len(points) * 12))

        self._labels = MappingProxyType(labels)
        self._pose_program = tensor.compile(self._resources, inputs, outputs)
        self._views = []
        pixels = self._observations.view
        for instance in range(batch):
            image = self._resources.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
            render_pass = self._resources.add_render_pass(image)
            subpass = render_pass.add_subpass()
            subpass.clear_color((0, 0, 0, 0))
            builder = scene.add_renderer()
            draw_ids = []
            for mesh, node, buffer, shape, stride in render_meshes:
                draw_ids.append(builder.add_drawable(node))
                builder.bind_vertex_buffer(mesh, "position", tensor.TensorView(buffer, shape, offset=instance * stride))
            graph = builder.create(self._resources, subpass)
            graph.camera((2, -3, 2), (0, 0, 0), (0, 0, 1))
            drawables = tuple(graph.drawable(draw_id) for draw_id in draw_ids)
            destination = tensor.TensorView(pixels.buffer, (height, width, 4),
                                            offset=instance * height * width * 16)
            self._views.append((graph, drawables, render_pass, image, destination))

    @property
    def observations(self):
        """GPU allocation overwritten by each capture."""
        return self._observations

    @property
    def labels(self):
        """Read-only mapping from mesh labels to segmentation IDs. Zero is background."""
        return self._labels

    def set_view(self, instance, position, target, up=(0, 0, 1)):
        """Set one environment's camera pose in world coordinates."""
        graph = self._views[index(instance)][0]
        position, target, up = tuple(position), tuple(target), tuple(up)
        if any(len(v) != 3 or not all(map(isfinite, v)) for v in (position, target, up)):
            raise ValueError("camera position, target, and up must be finite 3-vectors")
        x, y, z = (b - a for a, b in zip(position, target))
        u, v, w = up
        if not hypot(y * w - z * v, z * u - x * w, x * v - y * u) > 0:
            raise ValueError("camera direction and up must be nonzero and nonparallel")
        graph.camera(position, target, up)

    def record(self, frame):
        """Capture the latest poses in the frame and return the observation tensor."""
        self._pose_program.record(frame, self._inputs, self._outputs)
        for _, drawables, render_pass, image, destination in self._views:
            frame.render_pass(render_pass)
            for drawable in drawables:
                drawable.draw(frame)
            tensor.copy_from_image(frame, image, destination)
        return self._observations


class RobotCamera(PoseCamera):
    """Render the collision geometry of a URDF robot from its world's poses."""

    def __init__(self, resources, robot, world, *, width=160, height=120,
                 host_visible=False, cuda_shared=False):
        super().__init__(resources, world.pose_tensor.view, robot.meshes, width=width, height=height,
                         host_visible=host_visible, cuda_shared=cuda_shared)
