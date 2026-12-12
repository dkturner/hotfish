# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Render batched robot observations directly from Vulkan rigid poses."""

from math import hypot, isfinite
from operator import index
from struct import pack
from types import MappingProxyType

from .. import direct, pyscene, tensor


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


class RobotCamera:
    """One simulated camera per environment in a world compiled from a URDF robot's model.

    Observations are packed float32 (batch, height, width, 4). The channels hold
    link ID, camera-axis depth in metres, zero, and validity. Background is all zero.
    """

    def __init__(self, resources, robot, world, *, width=160, height=120,
                 host_visible=False, cuda_shared=False):
        width, height = index(width), index(height)
        if width < 1 or height < 1:
            raise ValueError("camera width and height must be positive")
        self._world = world
        self._resources = resources.add_resource_group()
        self._scene = scene = pyscene.Scene()
        self._observations = tensor.Tensor(self._resources, (world.batch_size, height, width, 4),
                                           host_visible=host_visible, cuda_shared=cuda_shared)
        shader = pyscene.ShaderGraph()
        link_id = shader.param("link_id", 0.0)
        shader.fragment(shader.rgba(link_id, 0.0 - shader.view_position()[2], 0.0, 1.0))
        technique = scene.add_technique(shader)
        poses = tensor.input("poses", world.pose_tensor.view.shape)
        inputs, outputs = [poses], []
        self._inputs = [world.pose_tensor.view]
        self._outputs = []
        meshes = []
        labels = {}
        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.VERTICES | direct.BufferUsageFlag.WRITABLE
        for label, (name, shape) in enumerate(robot._shapes, 1):
            labels[name] = label
            body = int(robot.links[name])
            geometry = shape.mesh().to_triangle_mesh()
            points = geometry.positions
            mesh = scene.add_triangle_mesh(points, geometry.triangles, name=name)
            material = technique.create_material().set_param("link_id", float(label))
            node = scene.add_apply().set(material).then(mesh)
            local = tensor.input(f"local_{label}", (len(points), 3))
            inputs.append(local)
            coordinates = tensor.Tensor(self._resources, local.shape)
            coordinates.view.buffer.set_data(0, pack(f"={len(points) * 3}f", *(v for p in points for v in p)))
            self._inputs.append(coordinates.view)
            vertices = _posed_positions(poses[:, body], local)
            outputs.append(vertices)
            buffer = self._resources.allocate_buffer(world.batch_size * len(points) * 12, usage=usage)
            view = tensor.TensorView(buffer, vertices.shape)
            self._outputs.append(view)
            meshes.append((mesh, node, buffer, local.shape, len(points) * 12))

        self._labels = MappingProxyType(labels)
        self._pose_program = tensor.compile(self._resources, inputs, outputs)
        self._views = []
        pixels = self._observations.view
        for instance in range(world.batch_size):
            image = self._resources.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
            render_pass = self._resources.add_render_pass(image)
            subpass = render_pass.add_subpass()
            subpass.clear_color((0, 0, 0, 0))
            builder = scene.add_renderer()
            draw_ids = []
            for mesh, node, buffer, shape, stride in meshes:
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
        """Read-only mapping from link names to segmentation IDs. Zero is background."""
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
        """Capture the latest world state in the frame and return the observation tensor."""
        self._pose_program.record(frame, self._inputs, self._outputs)
        for _, drawables, render_pass, image, destination in self._views:
            frame.render_pass(render_pass)
            for drawable in drawables:
                drawable.draw(frame)
            tensor.copy_from_image(frame, image, destination)
        return self._observations
