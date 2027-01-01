# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Exercise the public Python package using built-in and packaged sample assets."""

from array import array
from concurrent.futures import ThreadPoolExecutor
import base64
import gc
import io
from itertools import chain
import json
from math import atan2, cos, hypot, isfinite, pi, sin, tan
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import hotfish
import hotfish.canvas as canvas
import hotfish.direct as direct
import hotfish.geom as geom
import hotfish.linalg as linalg
import hotfish.physics as physics
import hotfish.pyscene as pyscene
import hotfish.tensor as tensor

ASSETS = Path(sys.argv[1])
FONTS = ASSETS.parent / "hotfish" / "fonts"
VULKAN = "--vulkan" in sys.argv

VERTEX = """#version 450
void main() {
    const vec2 vertices[3] = vec2[3](vec2(-0.5,-0.5), vec2(0.5,-0.5), vec2(0,0.5));
    gl_Position = vec4(vertices[gl_VertexIndex], 0, 1);
}
"""
FRAGMENT = """#version 450
layout(location = 0) out vec4 color;
void main() { color = vec4(0.2, 0.8, 0.6, 1); }
"""
FULLSCREEN_VERTEX = """#version 450
void main() {
    const vec2 positions[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
    gl_Position = vec4(positions[gl_VertexIndex], 0, 1);
}
"""
PLOT = """<canvas vsize="320,180">
  <plot position="8,8" size="304,164" data="${run.samples}">
    <axis name="X" source="${x}" label="Step"/>
    <axis name="Y" source="${y}" label="Value" formatter="${formatters.value}"/>
    <area points="${x}, ${y}"/><line points="${x},${y}"/>
    <scatter points="${x},${y}" label="${meta.name} (${x}, ${y})"/>
  </plot>
</canvas>"""


class PythonBindings(unittest.TestCase):
    def test_linalg_transforms_and_buffers(self):
        offset = linalg.Vec3f(2, 3, 4)
        self.assertEqual(tuple(offset), (2, 3, 4))
        with self.assertRaises(IndexError):
            offset[3]
        translation = linalg.translation(offset)
        self.assertEqual(struct.unpack("=16f", bytes(translation))[-4:], (2, 3, 4, 1))
        translation[3][0] = 5
        self.assertEqual(translation[-1].x, 5)

        axis = linalg.Vec3f(0, 0, 1)
        identity = linalg.quaternion_from_rotation(linalg.Mat4f.identity())
        rotation = linalg.rotation_from_axis_angle(axis, pi / 2)
        halfway = linalg.slerp(identity, linalg.quaternion_from_rotation(rotation), 0.5)
        vector = linalg.rotation_from_quaternion(halfway) * linalg.Vec4f(1, 0, 0, 1)
        self.assertAlmostEqual(vector.x, 2 ** -0.5, places=6)
        self.assertAlmostEqual(vector.y, 2 ** -0.5, places=6)

        view = linalg.look_at(offset, linalg.Vec3f(), axis)
        projection = linalg.perspective(pi / 4, 16 / 9, 0.1, 1000)
        transform = projection * view
        for value, expected in zip(struct.unpack("=16f", bytes(linalg.inverse(transform) * transform)),
                                   struct.unpack("=16f", bytes(linalg.Mat4f.identity()))):
            self.assertAlmostEqual(value, expected, places=4)

    def test_scene_transform_matrix(self):
        scene = pyscene.Scene()
        matrix = linalg.translation(linalg.Vec3f(2, 3, 4))
        node = scene.add_transform(matrix, name="offset")
        columns = [list(column) for column in matrix]
        self.assertEqual(node.name, "offset")
        self.assertEqual(node.matrix, columns)
        matrix[3].x = 9
        self.assertEqual(node.matrix[3], [2, 3, 4, 1])
        self.assertEqual(scene.add_transform(matrix=columns).matrix, columns)
        self.assertEqual(scene.add_transform().matrix, scene.add_transform(linalg.Mat4f.identity()).matrix)

    def test_transform_operations(self):
        scene = pyscene.Scene()
        node = scene.add_transform()
        self.assertIs(node.translate(x=1, y=2, z=3).scale(x=2, y=3, z=4).scale(s=0.5), node)
        self.assertEqual(node.matrix[3], [1, 3, 6, 1])

        # A quarter turn about Z rotates the existing offset from (1, 3, 6) to (-3, 1, 6).
        self.assertIs(node.rotate(x=0, y=0, z=1, angle=pi / 2), node)
        node.translate(x=1, y=0, z=0)
        for actual, expected in zip(node.matrix[3], [-2, 1, 6, 1]):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_transform_axis_angle(self):
        scene = pyscene.Scene()
        node = scene.add_transform().translate(1, 2, 3)
        original = node.matrix
        self.assertIs(node.rotate(0, 0, 1, 0), node)
        self.assertEqual(node.matrix, original)
        node.rotate((0, 0, 0), pi)
        self.assertEqual(node.matrix, original)

        # Tiny increments must accumulate without flipping the axes.
        for _ in range(10):
            node.rotate(0, 0, 1, 1e-8)
        self.assertAlmostEqual(node.matrix[0][1], 1e-7, delta=1e-12)

        for magnitude in (1e-24, 2, 1e24):
            with self.subTest(magnitude=magnitude):
                node = scene.add_transform()
                self.assertIs(node.rotate(axis=(0, 0, magnitude), angle=-pi / 2), node)
                self.assertAlmostEqual(node.matrix[0][1], -1, places=6)
                self.assertAlmostEqual(node.matrix[1][0], 1, places=6)

    def test_transform_quaternion_half_turns(self):
        scene = pyscene.Scene()
        node = scene.add_transform().translate(1, 2, 3)
        original = node.matrix
        node.rotate_quaternion(0, 0, 0, 0)
        self.assertEqual(node.matrix, original)
        node.rotate_quaternion(0, 0, 1, 0)
        self.assertEqual(node.matrix[3], [-1, -2, 3, 1])
        node.rotate_quaternion(0, 0, 1, 0)
        self.assertEqual(node.matrix, original)

        # A quaternion's magnitude must not affect the rotation or introduce scale.
        for magnitude in (1, 1e-24, 1e24):
            with self.subTest(magnitude=magnitude):
                node = scene.add_transform()
                for _ in range(100):
                    node.rotate_quaternion(0, 0, magnitude, 0.01 * magnitude)
                angle = 100 * 2 * atan2(1, 0.01)
                x, y, z, _ = node.matrix[0]
                self.assertAlmostEqual(hypot(x, y, z), 1, delta=2e-5)
                self.assertAlmostEqual(x, cos(angle), delta=2e-5)
                self.assertAlmostEqual(y, sin(angle), delta=2e-5)

    def test_docstrings(self):
        self.assertIn("Vulkan presentation surface", direct.Window.__doc__)
        cursor_doc = direct.Window.cursor_mode.__doc__
        self.assertIn("Get the current cursor mode.", cursor_doc)
        self.assertIn("Set the cursor mode and return the previous mode.", cursor_doc)
        self.assertIn("from a file", pyscene.Scene.load_wavefront_obj.__doc__)
        self.assertIn("pbr | Physically-based rendering", pyscene.Scene.builtin_technique.__doc__)
        self.assertIn("radians", pyscene.Transform.rotate.__doc__)
        self.assertIn("quaternion", pyscene.Transform.rotate_quaternion.__doc__)
        for method in (pyscene.Material.param, pyscene.Material.set_param):
            for name in ("baseColorFactor", "metallicFactor", "roughnessFactor"):
                self.assertIn(name, method.__doc__)
        self.assertIn("Opacity of the whole overlay", canvas.Canvas.opacity.__doc__)
        self.assertIn("Register or replace a font family", canvas.Canvas.add_font.__doc__)
        self.assertIn("the entire canvas fits", canvas.Scale.__doc__)
        self.assertIn("named Canvas event", canvas.PropertyBag.set_event_handler.__doc__)

    def test_direct_types_and_shared_imports(self):
        self.assertIs(hotfish.direct, direct)
        self.assertIs(hotfish.pyscene, pyscene)
        self.assertIs(hotfish.canvas, canvas)
        self.assertIs(hotfish.DType, direct.DType)
        self.assertFalse(hasattr(direct.Window, "pollEvents"))
        self.assertFalse(hasattr(pyscene.Scene, "loadglTF"))
        self.assertEqual(direct.Size2D(12, 10), direct.Size2D(12, 10))
        self.assertNotEqual(direct.Size2D(12, 10), direct.Size2D(10, 12))
        shader = direct.Shader.compile(VERTEX, direct.ShaderType.VERTEX)
        self.assertGreater(shader.size_bytes(), 20)
        with self.assertRaises(direct.ShaderCompileError):
            direct.Shader.compile("#version 450\nthis is not GLSL", direct.ShaderType.VERTEX)

    def test_scene_nodes_and_mesh_streams(self):
        owner = pyscene.Scene()
        model = owner.load_wavefront_obj(ASSETS / "teapot.obj")
        mesh = model["Teapot01"]
        self.assertIsInstance(mesh, pyscene.Mesh)
        transform = owner.add_transform(name="offset").translate(1, 2, 3)
        self.assertEqual(transform.matrix[3], [1, 2, 3, 1])
        container = owner.add_container("root")
        container.add(owner.add_apply().set(transform).then(model))
        owner["root"] = container
        self.assertIs(owner.nodes["root"], owner["root"])
        self.assertIs(container.find("Teapot01"), mesh)
        self.assertEqual(len(container), 1)
        with self.assertRaises(ValueError):
            container.add(pyscene.Scene().add_container())

        material = owner.add_material("pbr").set_param("roughnessFactor", 0.3)
        self.assertAlmostEqual(material.param("roughnessFactor"), 0.3)
        material.bind_texture("baseColorTexture", ASSETS / "dragon.png")
        self.assertIsInstance(material.texture("baseColorTexture"), pyscene.Texture)
        with self.assertRaises(KeyError):
            material.param("missing")
        self.assertEqual([a.name for a in mesh.vertex_attributes()], ["position", "normal", "texcoord"])
        stream = mesh.get_index_stream()
        length = stream.bytes_remaining()
        self.assertEqual(length, mesh.index_count * 4)
        identifier = owner.add_resource(memoryview(b"abc")[::-1])
        resource = owner.resource(identifier)
        self.assertEqual(bytes(resource), b"cba")
        owner.release_resources()
        self.assertEqual(memoryview(resource).tobytes(), b"cba")
        self.assertEqual(len(stream.read(4)), 4)
        self.assertEqual(len(stream.read()), length - 4)

    def test_gltf_interleaved_mesh_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            vertices = struct.pack("<18f", 1, 2, 3, 0, 1, 0,
                                    4, 5, 6, 0, 1, 0, 7, 8, 9, 0, 1, 0)
            binary = b"head" + vertices + struct.pack("<3H", 0, 1, 2)
            (path / "vertices.bin").write_bytes(binary)
            data = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"name": "interleaved", "mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
                "buffers": [{"uri": "vertices.bin", "byteLength": len(binary)}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 4, "byteLength": len(vertices), "byteStride": 24},
                    {"buffer": 0, "byteOffset": 4 + len(vertices), "byteLength": 6},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
                ],
            }
            filename = path / "interleaved.gltf"
            filename.write_text(json.dumps(data), encoding="utf-8")
            owner = pyscene.Scene()
            owner.load_gltf(filename)
            mesh = next(node for node in owner.all if isinstance(node, pyscene.Mesh))
            self.assertEqual(struct.unpack("<9f", mesh.get_vertex_stream("position").read()),
                             (1, -3, 2, 4, -6, 5, 7, -9, 8))
            self.assertEqual(struct.unpack("<9f", mesh.get_vertex_stream("normal").read()), (0, 0, 1) * 3)

    def test_gltf_morph_modes(self):
        binary = bytearray()
        views, accessors = [], []

        def view(fmt, *values):
            binary.extend(bytes(-len(binary) % 4))
            start = len(binary)
            binary.extend(struct.pack("<" + fmt, *values))
            views.append(dict(buffer=0, byteOffset=start, byteLength=len(binary) - start))
            return len(views) - 1

        def accessor(kind, count, fmt, values, component=5126):
            accessors.append(dict(bufferView=view(fmt, *values), componentType=component, type=kind, count=count))
            return len(accessors) - 1

        position = accessor("VEC3", 3, "9f", [0, 0, 0, 1, 0, 0, 0, 1, 0])
        delta = len(accessors)
        accessors.append(dict(type="VEC3", count=3, componentType=5126, sparse=dict(count=1,
            indices=dict(bufferView=view("B", 1), componentType=5121), values=dict(bufferView=view("3f", 1, 2, 3)))))
        attrs = dict(POSITION=position, NORMAL=accessor("VEC3", 3, "9f", [0, 1, 0] * 3),
                     JOINTS_0=accessor("VEC4", 3, "12B", [0] * 12, 5121),
                     WEIGHTS_0=accessor("VEC4", 3, "12f", [1, 0, 0, 0] * 3))
        attrs["TANGENT"] = accessor("VEC4", 3, "12f", [1, 0, 0, -1] * 3)
        normals = accessor("VEC3", 3, "9f", [1, 0, 0] * 3)
        tangents = accessor("VEC3", 3, "9f", [0, 0, 1] * 3)
        # Five targets exercise variable-width scalar channels. Only the fifth weight is animated.
        primitive = dict(attributes=attrs, targets=[dict(POSITION=delta, NORMAL=normals, TANGENT=tangents)] * 5)
        defaults = [0, 0, 0, 0, 0.25]
        override = [0, 0, 0, 0, 0.75]
        times = accessor("SCALAR", 2, "2f", [0, 1])
        cubic = accessor("SCALAR", 30, "30f", [0] * 14 + [2] + [0] * 9 + [1] + [0] * 5)
        translations = accessor("VEC3", 2, "6f", [0, 0, 0, 0, 4, 0])
        clip = dict(name="Bend", samplers=[dict(input=times, output=cubic, interpolation="CUBICSPLINE"),
                                            dict(input=times, output=translations, interpolation="LINEAR")],
                    channels=[dict(sampler=0, target=dict(node=0, path="weights")),
                              dict(sampler=1, target=dict(node=2, path="translation"))])
        doc = dict(asset=dict(version="2.0"), scenes=[dict(nodes=[0, 1, 2])],
                   nodes=[dict(mesh=0, skin=0), dict(mesh=0, weights=override), dict(scale=[2, 1, 1])],
                   skins=[dict(joints=[2])], meshes=[dict(weights=defaults, primitives=[primitive, primitive])],
                   accessors=accessors, bufferViews=views, animations=[clip],
                   buffers=[dict(byteLength=len(binary), uri="data:application/octet-stream;base64," +
                                 base64.b64encode(binary).decode())])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shapes.gltf"
            path.write_text(json.dumps(doc))
            baked = pyscene.Scene()
            baked.load_gltf(path)
            meshes = [n for n in baked.all if isinstance(n, pyscene.Mesh)]
            self.assertTrue(all(not m.morph_targets for m in meshes))
            self.assertEqual([struct.unpack("=9f", m.get_vertex_stream("position").read())[3:6] for m in meshes],
                             [(1.25, -0.75, 0.5)] * 2 + [(1.75, -2.25, 1.5)] * 2)
            nx, ny, nz = struct.unpack("=3f", meshes[0].get_vertex_stream("normal").read(12))
            tx, ty, tz, sign = struct.unpack("=4f", meshes[0].get_vertex_stream("tangent").read(16))
            self.assertAlmostEqual(nx, 0.25 / hypot(0.25, 1))
            self.assertAlmostEqual(nx*tx + ny*ty + nz*tz, 0, places=6)
            self.assertEqual(sign, -1)
            self.assertEqual([c.name for c in baked.animations], ["Bend"])  # joint animation survives baking
            scene = pyscene.Scene()
            root = scene.load_gltf(path, morph_mode=pyscene.MorphMode.RETAIN)
            meshes = [n for n in scene.all if isinstance(n, pyscene.Mesh)]
            self.assertEqual(len(meshes), 2)
            self.assertEqual(len(meshes[0].morph_targets), 5)
            doc["nodes"][1]["weights"] = [1]
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(RuntimeError, "weight count"):
                pyscene.Scene().load_gltf(path)

        device = self._graphics_compute_device()
        group = device.add_resource_group()
        graph, draw = scene.create_drawables(group, [root], group.add_render_pass(group.allocate_image(16, 16)))
        self.assertEqual((graph.morph_count(0), graph.rig_count(0)), (2, 1))
        skinned, other = graph.morph(0), graph.morph(0, 1)
        self.assertEqual((skinned.weights, other.weights), (defaults, override))
        with self.assertRaises(ValueError):
            other.weights = [1]
        frame = device.draw_context()
        graph.bind_animation(scene.animations.find("Bend"), [draw]).apply(frame, 0.5)
        self.assertEqual(skinned.weights, [0, 0, 0, 0, 0.75])
        # Read one primitive of each instance. The joint scales X and translates Z after morphing.
        self.assertEqual(self._morph_positions(group, frame, skinned, 1)[1], (3.5, -2.25, 3.5))
        frame = device.draw_context()
        other.weights = [0, 0, 0, 0, -1]
        other.record(frame)
        self.assertEqual(self._morph_positions(group, frame, other, 0)[1], (0, 3, -2))

    def _morph_positions(self, group, frame, morph, primitive):
        buffer, offset, size = morph.deformed_vertices(frame, primitive, "position")
        shape = (size // 12, 3)
        points = tensor.input("points", shape)
        copy = tensor.compile(group, [points], [points])
        out = tensor.Tensor(group, shape, host_visible=True)
        copy.record(frame, [tensor.TensorView(buffer, shape, offset=offset)], [out.view])
        frame.submit().wait()
        return list(struct.iter_unpack("=3f", out.view.buffer.get_data()))

    def test_blender_subdivision_triangle_conversion(self):
        scene = pyscene.Scene()
        scene.load_blender(ASSETS.resolve().parent / "tests/assets/blender/subdivision.blend")
        meshes = [node for node in scene.all if isinstance(node, pyscene.Mesh)]
        self.assertTrue(meshes)
        for node in meshes:
            # The same diagonal must be used by Blender rendering and geometry
            # conversion, even when normal or UV seams split render vertices.
            mesh = node.geometry().to_triangle_mesh()
            self.assertEqual(3 * mesh.num_triangles, node.index_count)
            self.assertEqual(node.index_type(), hotfish.uint32)
            rendered = struct.unpack(f"={node.index_count}I", node.get_index_stream().read())
            indices = list(chain.from_iterable(mesh.triangles))
            for name, width, values in (("position", 3, mesh.positions),
                                        ("texcoord", 2, mesh.vertex_attributes["texcoord"])):
                stream = list(struct.iter_unpack(f"={width}f", node.get_vertex_stream(name).read()))
                self.assertEqual([tuple(values[i]) for i in indices], [stream[i] for i in rendered])

    def test_blender_morph_modes(self):
        path = ASSETS.resolve().parent / "tests/assets/blender/morphs.blend"
        baked, retained = pyscene.Scene(), pyscene.Scene()
        baked.load_blender(path)
        root = retained.load_blender(path, morph_mode=pyscene.MorphMode.RETAIN)
        self.assertEqual(list(baked.animations), [])
        self.assertEqual([(c.name, c.duration) for c in retained.animations], [("Fold sheet", 1)])
        def meshes(scene):
            return [n for n in scene.all if isinstance(n, pyscene.Mesh)]
        self.assertEqual(len(meshes(retained)), 2)
        for basis, saved in zip(meshes(retained), meshes(baked)):
            self.assertEqual(len(basis.morph_targets), 2)
            self.assertEqual(saved.morph_targets, [])
            for mesh, height in [(basis, 0), (saved, 0.25)]:
                vertices = struct.iter_unpack("=3f", mesh.get_vertex_stream("position").read())
                self.assertEqual({z for _, _, z in vertices}, {height})
        fold = meshes(retained)[1].morph_targets[1]
        self.assertTrue(any(n.x or n.y for n in fold.normals))
        device = self._graphics_compute_device()
        group = device.add_resource_group()
        graph, draw, other = retained.create_drawables(group, [root, root], group.add_render_pass(group.allocate_image(16, 16)))
        morph = graph.morph(0)
        self.assertEqual(morph.names, ["Lift", "Fold"])
        frame = device.draw_context()
        retained_clip = retained.animations.find("Fold sheet")
        graph.bind_animation(retained_clip, [draw]).apply(frame, 0.5)
        self.assertEqual(morph.weights, [0.25, 0.5])
        self.assertEqual(graph.morph(1).weights, [0.25, 0])
        self.assertIn((1, 1, 0.75), self._morph_positions(group, frame, morph, 1))

    def test_procedural_triangle_mesh(self):
        scene = pyscene.Scene()
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        mesh = scene.add_triangle_mesh(points, [(0, 1, 2)], normals=[(0, 0, 1)] * 3,
                                     texcoords=[(0, 0), (1, 0), (0, 1)], name="triangle")
        self.assertEqual(mesh.name, "triangle")
        self.assertEqual(mesh.index_count, 3)
        self.assertEqual(struct.unpack("=3I", mesh.get_index_stream().read()), (0, 1, 2))
        self.assertEqual(struct.unpack("=9f", mesh.get_vertex_stream("position").read()),
                         (0, 0, 0, 1, 0, 0, 0, 1, 0))
        self.assertEqual(struct.unpack("=9f", mesh.get_vertex_stream("normal").read()), (0, 0, 1) * 3)
        self.assertEqual(struct.unpack("=6f", mesh.get_vertex_stream("texcoord").read()), (0, 0, 1, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, "index"):
            scene.add_triangle_mesh(points, [(0, 1, 3)])
        with self.assertRaisesRegex(ValueError, "vertex attribute"):
            scene.add_triangle_mesh(points, [(0, 1, 2)], normals=[(0, 0, 1)])

    def test_scene_light_parameters(self):
        scene = pyscene.Scene()
        light = scene.add_light("Lamp")
        self.assertEqual(light.name, "Lamp")
        self.assertEqual(light.type, pyscene.LightType.DIRECTIONAL)
        light.type = pyscene.LightType.SPOT
        light.direction = (0, -2, 0)
        self.assertEqual(light.direction, [0, -1, 0])
        light.set_cone(0.3, 0.4)
        self.assertAlmostEqual(light.inner_angle, 0.3)
        self.assertAlmostEqual(light.outer_angle, 0.4)
        light.type = pyscene.LightType.AREA
        light.radius = .5
        self.assertEqual(light.radius, .5)
        self.assertEqual(scene.add_light(radius=2).radius, 2)
        for name, invalid in (("position", (0, 0, float("inf"))), ("direction", (0, 0, 0)),
                              ("color", (1, -1, 0)), ("intensity", -1), ("range", -1),
                              ("radius", -1), ("radius", float("inf")),
                              ("inner_angle", 1), ("outer_angle", float("nan"))):
            previous = getattr(light, name)
            with self.assertRaises(ValueError):
                setattr(light, name, invalid)
            self.assertEqual(getattr(light, name), previous)

    def test_shader_graph(self):
        graph = pyscene.ShaderGraph()
        with self.assertRaisesRegex(ValueError, "fragment output"):
            graph.compile()
        tint = graph.param("tint", (1, .5, .25))
        scale = graph.param("scale", .75)
        with self.assertRaisesRegex(ValueError, "already declared"):
            graph.param("scale", 2)
        with self.assertRaisesRegex(ValueError, "different graphs"):
            tint + pyscene.ShaderGraph().constant(1)
        with self.assertRaisesRegex(TypeError, "widths"):
            tint * graph.vec2(1, 2)
        with self.assertRaises(IndexError):
            tint[3]

        color = graph.mix(tint, (0, 1, 0), scale)
        normal = graph.normal_map((.5, .5, 1), tangent=(1, 0, 0))
        graph.fragment(graph.pbr(color, roughness=1 / (2 + scale), normal=normal))
        with self.assertRaisesRegex(ValueError, "already has a fragment output"):
            graph.fragment((0, 0, 0, 1))
        program = graph.compile()
        # Compiling again generates the same code, so materials with equal graphs can share a pipeline.
        again = graph.compile()
        for stage in (direct.ShaderType.VERTEX, direct.ShaderType.FRAGMENT):
            self.assertEqual(program.glsl(stage), again.glsl(stage))
        self.assertFalse(program.blended)
        self.assertEqual(program.parameters, {"tint": "vec3", "scale": "float"})
        self.assertEqual(program.vertex_inputs, {"normal": "vec3", "position": "vec3"})
        self.assertIn("digraph shader_graph", program.dot_graph())
        self.assertIn("m_tint", program.glsl(direct.ShaderType.FRAGMENT))
        self.assertEqual(program.spirv(direct.ShaderType.VERTEX)[0], 0x07230203)
        with self.assertRaisesRegex(ValueError, "no stage"):
            program.glsl(direct.ShaderType.COMPUTE)
        del graph, tint, scale, color, normal
        scene = pyscene.Scene()
        material = scene.add_technique(program, name="Test material").create_material()
        self.assertEqual(material.param("tint"), [1, .5, .25])
        self.assertEqual(material.param("scale"), .75)
        self.assertGreater(program.shader(direct.ShaderType.FRAGMENT).size_bytes(), 0)

        graph = pyscene.ShaderGraph()
        offset = graph.param("offset", 1.0)
        graph.fragment(graph.rgba(offset - (-1), offset + (-2), offset * -3, 1))
        self.assertEqual(graph.compile().spirv(direct.ShaderType.FRAGMENT)[0], 0x07230203)

    def test_shader_node_stages_and_types(self):
        graph = pyscene.ShaderGraph()
        space = pyscene.ShaderSpace
        x, y, z = graph.split(graph.object_position())
        snapped = graph.vec3(graph.floor(x), y, z)
        view = graph.transform_point(snapped, space.OBJECT, space.VIEW)
        local = graph.transform_point(view, space.VIEW, space.OBJECT)
        graph.vertex_position(graph.vec4(*graph.split(local), 1))
        width = graph.fwidth(graph.world_position())
        graph.fragment(graph.rgba(width[0], width[1], width[2]))
        program = graph.compile()
        self.assertIn("floor(", program.glsl(direct.ShaderType.VERTEX))
        self.assertNotIn("fwidth(", program.glsl(direct.ShaderType.VERTEX))
        self.assertIn("fwidth(", program.glsl(direct.ShaderType.FRAGMENT))
        self.assertEqual(program.spirv(direct.ShaderType.VERTEX)[0], 0x07230203)
        self.assertEqual(program.spirv(direct.ShaderType.FRAGMENT)[0], 0x07230203)

        for name, bad_value in (("fwidth", lambda g: g.fwidth(1)),
                                ("World Position", lambda g: g.world_position()[0]),
                                ("View Position", lambda g: g.view_position()[0])):
            graph = pyscene.ShaderGraph()
            graph.vertex_position(graph.vec4(bad_value(graph), 0, 0, 1))
            graph.fragment((1, 1, 1, 1))
            with self.assertRaisesRegex(direct.ShaderCompileError, f"{name}: non-vertex"):
                graph.compile()

        with self.assertRaisesRegex(TypeError, "requires 3-vectors"):
            graph.cross((0, 1), (1, 0))
        with self.assertRaisesRegex(TypeError, "requires vectors"):
            graph.normalize(1)
        with self.assertRaisesRegex(TypeError, "matching vector widths"):
            graph.smoothstep((0, 0), (1, 1, 1), .5)

    def test_procedural_shader_nodes(self):
        graph = pyscene.ShaderGraph()
        fac, color = graph.noise(scale=3, detail=2.5, distortion=.5, normalize=False)
        bands = graph.wave(graph.object_position() * 2, type="rings", direction="spherical", profile="saw")
        ramp, alpha = graph.color_ramp(fac, [(.8, (1, 0, 0)), (.2, (0, 0, 1, .5))], interpolation="ease")
        level = graph.map_range(bands, .2, .8, 0, 1, interpolation="smootherstep")
        graph.fragment(graph.rgba(ramp[0] * level, color[1], ramp[2], alpha))
        program = graph.compile()
        self.assertEqual(program.vertex_inputs, {"position": "vec3"})
        fragment = program.glsl(direct.ShaderType.FRAGMENT)
        for call in ("noiseTexture(", "waveTexture(", "mapRange(", "float perlinNoise("):
            self.assertIn(call, fragment)
        self.assertEqual(program.spirv(direct.ShaderType.FRAGMENT)[0], 0x07230203)

        plain = pyscene.ShaderGraph()
        plain.fragment((1, 1, 1, 1))
        self.assertNotIn("perlinNoise", plain.compile().glsl(direct.ShaderType.FRAGMENT))

        graph = pyscene.ShaderGraph()
        with self.assertRaisesRegex(ValueError, "'x', 'y', 'z', or 'diagonal'"):
            graph.wave(direction="spherical")
        with self.assertRaisesRegex(ValueError, "wave type"):
            graph.wave(type="stripes")
        with self.assertRaisesRegex(ValueError, "wave profile"):
            graph.wave(profile="square")
        with self.assertRaisesRegex(ValueError, "at least one stop"):
            graph.color_ramp(.5, [])
        with self.assertRaisesRegex(TypeError, "RGB or RGBA"):
            graph.color_ramp(.5, [(0, (1, 1))])
        with self.assertRaisesRegex(ValueError, "color ramp interpolation"):
            graph.color_ramp(.5, [(0, (1, 1, 1))], interpolation="b_spline")
        with self.assertRaisesRegex(ValueError, "map range interpolation"):
            graph.map_range(.5, interpolation="cubic")
        with self.assertRaisesRegex(TypeError, "expects vec3"):
            graph.noise(graph.vec2(1, 2))

    def test_geometry_edit_and_provenance(self):
        left = geom.PolygonMesh.cuboid()
        right = geom.PolygonMesh.cuboid()
        right.positions = [(x + 0.5, y, z) for x, y, z in right.positions]
        right.polygon_attributes.set("material_id", geom.AttributeType.INT, [7] * right.num_polygons)
        solid = geom.boolean(left, right.to_triangle_mesh(), geom.BooleanOp.DIFFERENCE)
        self.assertIsInstance(solid.mesh, geom.PolygonMesh)
        self.assertEqual(solid.mesh.num_polygons, len(solid.face_origins))
        materials = solid.mesh.polygon_attributes["material_id"]
        right_faces = [(origin, material) for origin, material in zip(solid.face_origins, materials)
                       if origin.operand == geom.MeshOperand.RIGHT]
        self.assertTrue(right_faces)
        self.assertTrue(all(origin.reversed and material == 7 for origin, material in right_faces))
        self.assertEqual(left.num_polygons, 6)

        result = ((geom.MeshEdit(left.to_triangle_mesh()) | right) - right.to_triangle_mesh()).finish()
        self.assertIsInstance(result, geom.TriangleMesh)
        self.assertGreater(result.num_vertices, len(set(result.topology_vertices)))
        self.assertIn("texcoord", result.vertex_attributes.names)
        self.assertEqual((result.edit() & right).finish().num_triangles, 0)
        scene = pyscene.Scene()
        self.assertEqual(scene.add_mesh(result).index_count, 3 * result.num_triangles)

    def test_geometry_subdivision(self):
        cube = geom.PolygonMesh.cuboid()
        smooth = cube.edit().subdivide(limit_surface=False).finish()
        self.assertEqual((smooth.num_vertices, smooth.num_polygons), (26, 24))
        for x, y, z in smooth.positions[:8]:
            for value in (x, y, z):
                self.assertAlmostEqual(abs(value), 5 / 18, places=5)
        twice = cube.edit().subdivide(levels=2, scheme=geom.SubdivisionScheme.BILINEAR).finish()
        self.assertEqual(twice.num_polygons, 96)
        self.assertEqual(twice.positions[:8], cube.positions)
        self.assertFalse(hasattr(cube.to_triangle_mesh().edit(), "subdivide"))

    def test_geometry_topology_and_spatial_queries(self):
        surface = geom.PolygonMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
        corner = surface.corner(2).next()
        self.assertEqual(corner.vertex().index, 0)
        self.assertIsNone(corner.opposite())
        self.assertEqual(len(surface.polygon(0).loops[0].corners), 3)
        with self.assertRaises(IndexError):
            surface.corner(3)
        tree = surface.bounding_volume_hierarchy()
        hit = tree.intersect((0.25, 0.25, 1), (0, 0, -1))
        self.assertEqual(hit, (0, 1.0))
        self.assertEqual(tree.overlaps(geom.BoundingBox((-1, -1, -1), (2, 2, 2))), [0])
        surface.positions = [(x, y, z + 1) for x, y, z in surface.positions]
        del surface
        gc.collect()
        self.assertEqual(corner.vertex().position, [0, 0, 1])
        self.assertEqual(tree.intersect((0.25, 0.25, 1), (0, 0, -1)), hit)

        edit = geom.PolygonMesh.cuboid().edit()
        invalid = geom.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
        with self.assertRaisesRegex(ValueError, "right operand.*closed"):
            edit | invalid
        self.assertEqual(edit.finish().num_polygons, 6)
        with self.assertRaisesRegex(RuntimeError, "already finished"):
            edit.finish()

    def test_geometry_bvh_refit(self):
        # Enough faces to exercise internal bounds when the first face moves past the last.
        positions = [(3 * i + x, y, 0) for i in range(8) for x, y in ((0, 0), (1, 0), (0, 1))]
        faces = [(i, i + 1, i + 2) for i in range(0, len(positions), 3)]
        moved = [(x + 30, y, 2) for x, y, _ in positions[:3]] + positions[3:]
        direction = (0, 0, -1)
        query = geom.BoundingBox((30, 0, 1), (31, 1, 3))
        for mesh_type in (geom.PolygonMesh, geom.TriangleMesh):
            with self.subTest(mesh=mesh_type):
                mesh = mesh_type(positions, faces)
                tree = mesh.bounding_volume_hierarchy()
                packed = array("f", chain.from_iterable(moved))
                rows = memoryview(packed).cast("B").cast("f", (len(moved), 3))
                interleaved = array("f", chain.from_iterable((v, -1) for v in packed))
                for pose in (moved, rows, memoryview(interleaved)[::2]):
                    tree.refit(positions=pose)
                    self.assertEqual(mesh.positions[0], list(positions[0]))
                    self.assertEqual(tree.intersect((30.25, .25, 3), direction), (0, 1))
                    self.assertIsNone(tree.intersect((.25, .25, 3), direction))
                    self.assertEqual(tree.overlaps(query), [0])
                    tree.refit(positions)
                    self.assertEqual(tree.intersect((.25, .25, 3), direction), (0, 3))
                    self.assertEqual(tree.overlaps(query), [])
                for invalid in (moved[:-1], [(float("nan"), 0, 0)] + moved[1:],
                                array("d", packed), rows.cast("B").cast("f", (3, len(moved)))):
                    with self.assertRaises(ValueError):
                        tree.refit(invalid)
                    self.assertEqual(tree.intersect((.25, .25, 3), direction), (0, 3))

    def test_geometry_boolean_polygon_loops_and_small_solids(self):
        outer = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        inner = [(x / 2, y / 2) for x, y in outer]
        positions = [(x, y, z) for z in (-1, 1) for x, y in outer + inner]
        faces = [[[8, 9, 10, 11], [15, 14, 13, 12]], [[3, 2, 1, 0], [4, 5, 6, 7]]]
        for i in range(4):
            j = (i + 1) % 4
            faces.extend([[[i, j, 8 + j, 8 + i]], [[4 + j, 4 + i, 12 + i, 12 + j]]])
        tube = geom.PolygonMesh.from_loops(positions, faces)
        plug = geom.PolygonMesh.cuboid(0.5, 0.5, 0.5)
        self.assertEqual((tube.edit() & plug).finish().num_polygons, 0)
        self.assertEqual(tube.polygon(0).loops[1].is_interior, True)

        small = geom.PolygonMesh.cuboid(1e-4, 1e-4, 1e-4)
        result = (small.edit() & small.to_triangle_mesh()).finish()
        self.assertEqual(result.num_polygons, 12)
        self.assertEqual(len(result.triangulate().triangles), result.num_polygons)

    def test_warped_quad_solid(self):
        mesh = geom.PolygonMesh.cuboid()
        points = mesh.positions
        points[6][2] += .2
        mesh.positions = points
        mesh.polygon_attributes.set("material_id", geom.AttributeType.INT, range(mesh.num_polygons))
        triangles = mesh.to_triangle_mesh()
        self.assertTrue(mesh.validate_solid())
        self.assertTrue(triangles.validate_solid())
        self.assertEqual(len(set(triangles.topology_vertices)), 8)
        self.assertEqual(triangles.triangle_attributes["material_id"], mesh.triangulate().polygon_indices)
        self.assertAlmostEqual(mesh.signed_volume(), 1 + .2/6)
        self.assertAlmostEqual(triangles.signed_volume(), mesh.signed_volume())
        self.assertAlmostEqual(mesh.edit().flip_orientation().finish().signed_volume(), -mesh.signed_volume())
        field = geom.SignedDistanceField.from_mesh(mesh, .125)
        self.assertLess(field.sample((0, 0, 0))[0], 0)

    def test_geometry_affine_transforms_and_orientation(self):
        mesh = geom.PolygonMesh.cuboid()
        mesh.corner_attributes.set("normal", geom.AttributeType.VEC3, mesh.calculate_corner_normals())
        mesh.corner_attributes.set("tangent", geom.AttributeType.VEC4, [(1, 0, 0, 1)] * mesh.num_corners)
        reflected = mesh.edit().scale((-2, 3, 4)).translate((10, 0, 0)).finish()
        self.assertEqual(reflected.bounds.min, [9, -1.5, -2])
        self.assertEqual(reflected.bounds.max, [11, 1.5, 2])
        self.assertAlmostEqual(reflected.signed_volume(), 24)
        self.assertTrue(reflected.validate_solid())
        self.assertTrue(all(tangent[3] == -1 for tangent in reflected.corner_attributes["tangent"]))
        self.assertEqual(reflected.corner_attributes["normal"][0], [0, -1, 0])

        shear = linalg.Mat4f.identity()
        shear[1][0] = 1
        sheared = mesh.edit().transform(shear).finish()
        face = sheared.polygon(2)
        normal = sheared.corner_attributes["normal"][face.corners[0].index]
        self.assertAlmostEqual(normal[0], 2 ** -0.5)
        self.assertAlmostEqual(normal[1], -(2 ** -0.5))
        self.assertAlmostEqual(sheared.signed_volume(), 1)
        turned = mesh.edit().rotate((0, 0, 1), pi / 2).finish()
        self.assertAlmostEqual(turned.signed_volume(), 1, places=6)
        with self.assertRaisesRegex(ValueError, "invertible"):
            mesh.edit().scale((0, 1, 1))
        shear[0][3] = 1
        with self.assertRaisesRegex(ValueError, "affine"):
            mesh.edit().transform(shear)

        inverted = mesh.edit().flip_orientation().finish()
        self.assertAlmostEqual(inverted.signed_volume(), -1)
        self.assertEqual(inverted.validate_solid().issues[0].code, geom.SolidIssueCode.INVERTED_SHELL)
        self.assertTrue(inverted.edit().orient_solid().finish().validate_solid())
        normals = inverted.edit().recompute_normals().finish().corner_attributes["normal"]
        self.assertTrue(all(abs(sum(value * value for value in n) - 1) < 1e-6 for n in normals))

    def test_geometry_validation_components_and_welding(self):
        cube = geom.PolygonMesh.cuboid()

        def combine(a, b):
            offset = a.num_vertices
            return geom.PolygonMesh.from_loops(
                a.positions + b.positions,
                a.faces + [[[v + offset for v in loop] for loop in face] for face in b.faces],
            )

        two_shells = combine(geom.PolygonMesh.cuboid(2, 2, 2), cube)
        self.assertEqual(two_shells.validate_solid().issues[0].code, geom.SolidIssueCode.INVERTED_SHELL)
        oriented = two_shells.edit().orient_solid().finish()
        self.assertTrue(oriented.validate_solid())
        self.assertAlmostEqual(oriented.signed_volume(), 7)
        self.assertEqual(sorted(component.signed_volume() for component in oriented.connected_components()), [-1, 8])

        crossing = combine(cube, cube.edit().translate((0.25, 0.25, 0.25)).finish())
        self.assertIn(geom.SolidIssueCode.SELF_INTERSECTION, {issue.code for issue in crossing.validate_solid().issues})
        with self.assertRaisesRegex(ValueError, "cross or overlap"):
            crossing.edit().orient_solid()

        rendered = cube.to_triangle_mesh()
        raw = geom.TriangleMesh(rendered.positions, rendered.triangles)
        uv = rendered.vertex_attributes["texcoord"]
        raw.vertex_attributes.set("texcoord", geom.AttributeType.VEC2, uv)
        raw.positions = [(x + (i % 3) * 1e-5, y, z) for i, (x, y, z) in enumerate(raw.positions)]
        self.assertIn(geom.SolidIssueCode.BOUNDARY_EDGE, {issue.code for issue in raw.validate_solid().issues})
        welded = raw.edit().weld(1e-4).finish()
        self.assertTrue(welded.validate_solid())
        self.assertEqual(welded.vertex_attributes["texcoord"], uv)
        self.assertEqual(len(set(welded.topology_vertices)), 8)
        self.assertAlmostEqual(welded.signed_volume(), 1, places=4)
        with self.assertRaisesRegex(ValueError, "collapse"):
            raw.edit().weld(2)

        triangles = rendered.triangles
        triangles[0] = triangles[0][::-1]
        scrambled = geom.TriangleMesh(rendered.positions, triangles)
        scrambled.topology_vertices = rendered.topology_vertices
        self.assertIn(geom.SolidIssueCode.INCONSISTENT_WINDING,
                      {issue.code for issue in scrambled.validate_solid().issues})
        self.assertTrue(scrambled.edit().orient_solid().finish().validate_solid())

        positions, faces = [], []
        for face in cube.faces:
            loop = face[0]
            faces.append(list(range(len(positions), len(positions) + len(loop))))
            positions.extend(cube.positions[v] for v in loop)
        detached = geom.PolygonMesh(positions, faces)
        uv = [(i / 24, 1) for i in range(len(positions))]
        detached.vertex_attributes.set("texcoord", geom.AttributeType.VEC2, uv)
        welded_polygons = detached.edit().weld().finish()
        self.assertEqual(welded_polygons.num_vertices, 8)
        self.assertTrue(welded_polygons.validate_solid())
        for got, expected in zip(welded_polygons.corner_attributes["texcoord"], uv):
            self.assertAlmostEqual(got[0], expected[0])
            self.assertEqual(got[1], expected[1])

        flat = geom.PolygonMesh([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)], [[0, 1, 2, 3]])
        self.assertTrue(any(issue.code == geom.SolidIssueCode.DEGENERATE_FACE and issue.face == 0
                            for issue in flat.validate_solid().issues))

    def test_geometry_capped_plane_clipping(self):
        cube = geom.PolygonMesh.cuboid()
        for name, source in (("polygon", cube), ("triangle", cube.to_triangle_mesh())):
            with self.subTest(mesh=name):
                positive, negative = (half.finish() for half in source.edit().split_by_plane(geom.Plane((2, 0, 0), 0.5)))
                self.assertIsInstance(positive, type(source))
                self.assertTrue(positive.validate_solid())
                self.assertTrue(negative.validate_solid())
                self.assertAlmostEqual(positive.bounds.min[0], 0.25)
                self.assertAlmostEqual(negative.bounds.max[0], 0.25)
                self.assertAlmostEqual(positive.signed_volume(), 0.25)
                self.assertAlmostEqual(negative.signed_volume(), 0.75)
                self.assertAlmostEqual((positive.edit() | negative).finish().signed_volume(), 1)
                self.assertAlmostEqual(source.edit().clip_by_plane((2, 0, 0), 0.5).finish().signed_volume(), 0.25)
                self.assertEqual(source.edit().clip_by_plane((1, 0, 0), 4).finish().num_vertices, 0)
                faces = positive.polygon_attributes if name == "polygon" else positive.triangle_attributes
                self.assertTrue(any(faces["cap"]))
                with self.assertRaisesRegex(ValueError, "nonzero finite normal"):
                    source.edit().split_by_plane((0, 0, 0))

    def test_signed_distance_field_round_trip(self):
        box = geom.PolygonMesh.cuboid()
        field = geom.SignedDistanceField.from_mesh(box, 0.125, padding=0.25)
        self.assertEqual(field.sample((0, 0, 0))[0], -0.5)
        self.assertAlmostEqual(field.sample((0.6, 0, 0))[0], 0.1)
        self.assertEqual(field.sample((0.6, 0, 0))[1], [1, 0, 0])
        view = memoryview(field)
        self.assertTrue(view.readonly)
        self.assertEqual(view.shape, tuple(reversed(field.size)))
        copy = geom.SignedDistanceField(field.origin, field.size, field.voxel_size, view)
        self.assertEqual(copy.sample((0, 0, 0)), field.sample((0, 0, 0)))
        expanded = field.to_mesh(0.125)
        self.assertTrue(expanded.validate_solid())
        self.assertEqual(expanded.bounds.max, [0.625] * 3)
        self.assertGreater(expanded.signed_volume(), 1)
        contracted = field.to_mesh(-0.125)
        self.assertTrue(contracted.validate_solid())
        self.assertEqual(contracted.bounds.max, [0.375] * 3)
        self.assertTrue(field.to_mesh().validate_solid())
        with self.assertRaisesRegex(ValueError, "boundary"):
            field.to_mesh(0.5)
        with self.assertRaisesRegex(ValueError, "oriented solid"):
            geom.SignedDistanceField.from_mesh(geom.TriangleMesh(box.positions[:3], [(0, 1, 2)]), 0.125)

        shell = (geom.PolygonMesh.cuboid(2, 2, 2).edit() - box).finish().to_triangle_mesh()
        hollow = geom.SignedDistanceField.from_mesh(shell, 0.125)
        self.assertEqual(hollow.sample((0, 0, 0))[0], 0.5)
        self.assertAlmostEqual(hollow.sample((0.75, 0, 0))[0], -0.25)
        surface = hollow.to_mesh()
        self.assertTrue(surface.validate_solid())
        self.assertEqual(len(surface.connected_components()), 2)

    def test_canvas_xml_and_programmatic_tree(self):
        document = canvas.Canvas.load(ASSETS / "canvas-ui.xml")
        self.assertEqual(document.scale, canvas.Scale.BESTFIT)
        self.assertEqual([binding.path for binding in document.binding_requirements()],
                         ["teapot.name", "renamePlanet", "teapot.price", "teapot.price[].x", "teapot.price[].y"])
        self.assertTrue(any(rule.active for rule in document.stylesheet))

        document = canvas.Canvas()
        rectangle = document.add_rectangle((3, 4), (200, 50))
        rectangle.style.background_gradient = canvas.LinearGradient((0, 0, 0, 1), (1, 1, 1, 1))
        text = rectangle.add_text("${label}")
        line = rectangle.add_polyline()
        line.add_point(("x", "y"), list_binding="samples")
        with self.assertRaises(TypeError):
            line.add_text("invalid child")
        self.assertIs(rectangle.children[0], text)
        del document, rectangle
        gc.collect()
        self.assertEqual(text.content, "${label}")

        model = canvas.PropertyBag(label="original")
        model.set_event_handler("rename", lambda: model.set("label", "renamed"))
        model.event_handler("rename")()
        self.assertEqual(model["label"], "renamed")

    def test_canvas_bezier_handles(self):
        ui = canvas.Canvas()
        line = ui.add_polyline()
        p = line.add_point((1, 2), "samples", handle_in=(-3, 0), handle_out=("dx", 4))
        self.assertEqual(tuple(p.handle_in), (-3, 0))
        self.assertEqual(tuple(p.handle_out), ("dx", 4))
        self.assertIn("samples[].dx", [b.path for b in ui.binding_requirements()])
        p.handle_in = None
        self.assertIsNone(p.handle_in)
        self.assertIsNone(line.add_point((5, 6)).handle_out)
        for xml in ('<rectangle handle-in="1,2"/>', '<polyline><point position="0,0" handle-out="2"/></polyline>'):
            with self.assertRaises(RuntimeError):
                canvas.parse_xml("<canvas>" + xml + "</canvas>")

    def test_canvas_list_binding_scopes(self):
        ui = canvas.parse_xml("""<canvas><rectangle list-binding="${people}" record-key="${id}">
            <input value="${name}"/>
            <text><span color="red" list-binding="${teams}">${name}</span></text>
            <plot data="${scores}">
                <axis list-binding="${axes}" name="X" source="${position}" formatter="${format}"/>
                <scatter points="${x},${y}"/>
                <bar list-binding="${bars}" points="${amount},${category}" label="${name}"/>
            </plot>
        </rectangle><text>${name}</text></canvas>""")
        self.assertEqual(ui.children[0].list_binding, "people")
        self.assertEqual(ui.children[0].record_key, "id")
        ui.children[0].list_binding = "staff"
        requirements = {item.path: item.writable for item in ui.binding_requirements()}
        self.assertEqual(set(requirements), {
            "staff", "staff[].id", "staff[].name", "staff[].teams", "staff[].teams[].name", "staff[].scores",
            "staff[].axes", "staff[].axes[].position", "staff[].axes[].format",
            "staff[].scores[].x", "staff[].scores[].y", "staff[].bars", "staff[].bars[].amount",
            "staff[].bars[].category", "staff[].bars[].name", "name",
        })
        self.assertTrue(requirements["staff[].name"])
        with self.assertRaisesRegex(RuntimeError, "list-binding"):
            canvas.parse_xml('<canvas list-binding="${people}"/>')
        with self.assertRaisesRegex(RuntimeError, "binding"):
            canvas.parse_xml('<canvas><button list-binding="people"/></canvas>')

    def test_canvas_attribute_templates(self):
        doc = canvas.parse_xml("""<canvas vsize="${w},${h}" scale="${scale}" stylesheet="${theme}">
          <grid rows="${rows}" columns="${cols}" gap="${gap}">
            <image list-binding="${people}" grid-row="${row}" column-span="${span}"
                   src="images/${file}" scale="${fit}" active-group="${selected}" active-key="${key}"/>
            <slider orientation="${direction}"/>
            <button format="${emphasis}" target="${notes}">Format</button>
            <textarea value="${notes}" placeholder="Enter ${hint}" format="${mode}" hide-marks="${hide}"/>
          </grid>
          <plot data="${scores}"><axis name="${dimension}" source="${x}" label="${title}"/>
            <area points="${x},${y}" stack="${stack}"/></plot>
          <plot data="${slices}"><pie points="${name},${weight}" inner-radius="${inner}" outer-radius="${outer}"/></plot>
        </canvas>""")
        paths = {item.path for item in doc.binding_requirements()}
        self.assertEqual(paths, {
            "w", "h", "scale", "theme", "rows", "cols", "gap", "people", "people[].row", "people[].span",
            "people[].file", "people[].fit", "people[].selected", "people[].key", "direction", "emphasis",
            "notes", "hint", "mode", "hide", "scores", "dimension", "title", "scores[].x", "scores[].y",
            "stack", "slices", "inner", "outer", "slices[].name", "slices[].weight",
        })
        self.assertEqual(canvas.parse_xml('<canvas stylesheet="${theme}"/>', "").binding_requirements(), [])

    def test_canvas_image(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "panel.xml"
            path.write_text('<canvas><image src="portrait.png" size="${width},32"/></canvas>')
            document = canvas.Canvas.load(path)
            image = document.children[0]
            self.assertIsInstance(image, canvas.Image)
            self.assertEqual(image.src, path.parent / "portrait.png")
            self.assertEqual(image.scale, canvas.Scale.BESTFIT)
            self.assertIsNone(image.src_bb)
            self.assertEqual([b.path for b in document.binding_requirements()], ["width"])
            for mode in (canvas.Scale.NONE, canvas.Scale.BESTFIT, canvas.Scale.MAXFIT):
                node = document.add_image(image.src, scale=mode, src_bb=(3, 4, 5, 6))
                self.assertEqual(node.scale, mode)
                self.assertEqual(node.src_bb, [3, 4, 5, 6])
            icon = canvas.parse_xml('<canvas><image src="icons.png" src-bb="24, 0, 24, 16"/></canvas>').children[0]
            self.assertEqual(icon.src_bb, [24, 0, 24, 16])
        for box in ("0,1,2", "0,,1,2", "-1,0,1,2", "0,0,0,2", "0,0,2,0", "0,0,2.5,1"):
            with self.subTest(box=box), self.assertRaisesRegex(RuntimeError, "src-bb"):
                canvas.parse_xml(f'<canvas><image src="icons.png" src-bb="{box}"/></canvas>')
        for tag in ('<image/>', '<image src=""/>', '<image src="x" scale="stretch"/>',
                    '<image src="x"><text/></image>'):
            with self.assertRaises(RuntimeError):
                canvas.parse_xml(f"<canvas>{tag}</canvas>")

    def test_canvas_xml_constructor(self):
        xml = '<canvas vsize="320,200" stylesheet="panel.css"><text>Été</text></canvas>'
        css = "canvas { --size: 16px; canvas-opacity: 0.5; } text { font-size: var(--size); }"
        for xml_source, css_source in (
            (xml, css),
            (xml.encode(), css.encode()),
            (io.StringIO(xml), io.BytesIO(css.encode())),
            (io.BytesIO(xml.encode()), io.StringIO(css)),
        ):
            with self.subTest(source=type(xml_source)):
                ui = canvas.Canvas(xml_source, stylesheet=css_source)
                self.assertEqual(ui.virtual_size, [320, 200])
                self.assertEqual(ui.children[0].content, "Été")
                self.assertEqual(ui.opacity, 0.5)
                self.assertEqual(ui.stylesheet[0].style.font_size, 16)

        ui = canvas.Canvas(stylesheet=css)
        self.assertEqual(ui.children, ())
        self.assertEqual(ui.stylesheet[0].tag_name, "text")
        self.assertEqual(canvas.Canvas(xml, stylesheet="").stylesheet, [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "panel.xml").write_text(xml, encoding="utf-8")
            (path / "panel.css").write_text(css, encoding="utf-8")
            with (path / "panel.xml").open("rb") as stream:
                ui = canvas.Canvas(stream)
            self.assertEqual(ui.source.file, path / "panel.xml")
            self.assertEqual(ui.stylesheet[0].style.font_size, 16)

        with self.assertRaisesRegex(RuntimeError, "expected a canvas root element"):
            canvas.Canvas("<rectangle/>")
        with self.assertRaisesRegex(RuntimeError, "DOCTYPE is unsupported"):
            canvas.Canvas("<!DOCTYPE canvas><canvas/>")
        with self.assertRaisesRegex(TypeError, "readable stream"):
            canvas.Canvas(42)

    def test_canvas_style_constructor(self):
        css = "/* panel */ background: var(--color, #ff0000); border-radius: 8px; font-family: 'Été';"
        for source in (css, css.encode(), io.StringIO(css), io.BytesIO(css.encode())):
            with self.subTest(source=type(source)):
                style = canvas.Style(source)
                self.assertEqual(style.background, [1, 0, 0, 1])
                self.assertEqual(style.corner_radius, 8)
                self.assertEqual(style.font_families, ["Été"])

        with self.assertRaisesRegex(RuntimeError, "unsupported CSS property"):
            canvas.Style("unsupported: 2")
        with self.assertRaisesRegex(RuntimeError, "expected a CSS declaration"):
            canvas.Style("background")
        with self.assertRaisesRegex(TypeError, "readable stream"):
            canvas.Style(42)

    def test_canvas_parse_and_load_css(self):
        declarations = "font-size: 16px; color: #008000;"
        style = canvas.parse_css(css_text=declarations)
        self.assertIsInstance(style, canvas.Style)
        self.assertEqual(style.font_size, 16)
        with io.BytesIO(declarations.encode()) as stream:
            self.assertEqual(canvas.parse_css(stream).color, style.color)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "style.css"
            path.write_text(declarations, encoding="utf-8")
            self.assertEqual(canvas.load_css(filename=str(path)).font_size, 16)
            self.assertEqual(canvas.load_css(path).color, style.color)
            path.write_text("undefined: 12px", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unsupported CSS property") as error:
                canvas.load_css(path)
            self.assertIn(str(path), str(error.exception))

    def test_canvas_parse_and_load_xml(self):
        xml = '<canvas stylesheet="linked.css"><text>Été</text></canvas>'
        stylesheet = "text { font-size: 20px; }"
        with io.StringIO(xml) as xml_stream, io.BytesIO(stylesheet.encode()) as css_stream:
            ui = canvas.parse_xml(xml_text=xml_stream, css_text=css_stream)
            self.assertFalse(xml_stream.closed)
            self.assertFalse(css_stream.closed)
        self.assertIsInstance(ui, canvas.Canvas)
        self.assertEqual(ui.children[0].content, "Été")
        self.assertEqual(ui.stylesheet[0].style.font_size, 20)
        self.assertEqual(canvas.parse_xml("<canvas/>").children, ())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xml_file = root / "ui.xml"
            linked_css = root / "linked.css"
            explicit_css = root / "theme.css"
            xml_file.write_text(xml, encoding="utf-8")
            linked_css.write_text("text { font-size: 12px; }", encoding="utf-8")
            explicit_css.write_text(stylesheet, encoding="utf-8")

            self.assertEqual(canvas.load_xml(str(xml_file)).stylesheet[0].style.font_size, 12)
            with xml_file.open(encoding="utf-8") as stream:
                self.assertEqual(canvas.parse_xml(stream).stylesheet[0].style.font_size, 12)
            linked_css.unlink()
            ui = canvas.load_xml(filename=xml_file, css_filename=str(explicit_css))
            self.assertEqual(ui.source.file, xml_file)
            self.assertEqual(ui.stylesheet[0].style.font_size, 20)

            explicit_css.write_text("", encoding="utf-8")
            self.assertEqual(canvas.load_xml(xml_file, explicit_css).stylesheet, [])
            explicit_css.write_text("text { undefined: 12px; }", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unsupported CSS property") as error:
                canvas.load_xml(xml_file, explicit_css)
            self.assertIn(str(explicit_css), str(error.exception))

    def test_canvas_plot_xml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plot.xml"
            path.write_text(PLOT, encoding="utf-8")
            doc = canvas.Canvas.load(path)
            plot, = doc.children
            self.assertIsInstance(plot, canvas.Plot)
            self.assertEqual(plot.data_binding, "run.samples")
            self.assertEqual(plot.children[1].dimension, canvas.PlotDimension.Y)
            self.assertEqual(plot.children[1].label, "Value")
            self.assertEqual(plot.children[1].formatter_binding, "formatters.value")
            self.assertEqual([series.kind for series in plot.children[2:]],
                             [canvas.PlotMark.AREA, canvas.PlotMark.LINE, canvas.PlotMark.SCATTER])
            self.assertEqual(plot.children[-1].fields, ["x", "y"])
            requirements = {(item.path, item.type) for item in doc.binding_requirements()}
            self.assertIn(("run.samples", canvas.BindingType.LIST), requirements)
            self.assertIn(("run.samples[].x", canvas.BindingType.NUMBER), requirements)
            self.assertIn(("run.samples[].y", canvas.BindingType.NUMBER), requirements)
            self.assertIn(("run.samples[].meta.name", canvas.BindingType.TEXT), requirements)
            self.assertIn(("formatters.value", canvas.BindingType.FORMATTER), requirements)
            plot.children[1].formatter = lambda value: f"{value:,.0f}"
            self.assertEqual(plot.children[1].formatter(18000), "18,000")
            self.assertFalse(any(item.type == canvas.BindingType.FORMATTER for item in doc.binding_requirements()))
            for markup, error in (
                ('<plot/>', 'plot requires a data binding'),
                ('<line points="${x},${y}"/>', 'invalid parent for line'),
                ('<plot data="${rows}"><axis name="Z" source="${x}"/></plot>', 'axis name must be X or Y'),
                ('<plot data="${rows}"><axis name="X" source="${x}"/>'
                 '<axis name="x" source="${y}"/></plot>', 'declare each axis only once'),
                ('<plot data="${rows}"><line points="${x}"/></plot>', 'two comma-separated bindings'),
                ('<plot data="${rows}"><axis name="X" source="${x}" formatter="fmt"/></plot>', 'expected a binding'),
                ('<plot data="${rows}"><text>Wrong parent</text></plot>', 'invalid parent for text'),
            ):
                with self.subTest(markup=markup):
                    path.write_text(f"<canvas>{markup}</canvas>", encoding="utf-8")
                    with self.assertRaisesRegex(RuntimeError, error):
                        canvas.Canvas.load(path)

    def test_canvas_categorical_plot_xml(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "chart.xml"
            document.write_text(
                '<canvas stylesheet="chart.css"><plot data="${rows}">'
                '<axis name="Y" source="${age}"/><bar points="${people},${age}" series="${group}" stack="pop"/>'
                '</plot></canvas>', encoding="utf-8")
            document.with_suffix(".css").write_text(
                'bar[series="Group A"]:negative { background: red; } :negative { color: blue; }',
                encoding="utf-8")
            ui = canvas.Canvas.load(document)
            bar = ui.children[0].children[1]
            self.assertEqual((bar.kind, bar.fields, bar.series_binding, bar.stack),
                             (canvas.PlotMark.BAR, ["people", "age"], "group", "pop"))
            rule = ui.stylesheet[0]
            self.assertEqual((rule.tag_name, rule.series_name, rule.negative), ("bar", "Group A", True))
            self.assertTrue(ui.stylesheet[1].negative)
            requirements = {(item.path, item.type) for item in ui.binding_requirements()}
            self.assertIn(("rows[].age", canvas.BindingType.TEXT), requirements)
            self.assertIn(("rows[].group", canvas.BindingType.TEXT), requirements)
            self.assertIn(("rows[].people", canvas.BindingType.NUMBER), requirements)

            document.write_text('<canvas><plot data="${rows}"><bar points="${x},${y}"/>'
                                '<column points="${x},${y}"/></plot></canvas>', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "mix horizontal bars and vertical columns"):
                canvas.Canvas.load(document)

    def test_canvas_pie_and_radial_gradients(self):
        xml = '<canvas><plot data="${rows}"><pie points="${name},${weight}" %s/></plot></canvas>'
        doc = canvas.Canvas(xml % 'inner-radius="25%" outer-radius=".75" outset="${gap}" series="group"')
        pie, = doc.children[0].children
        self.assertEqual((pie.kind, pie.inner_radius, pie.outer_radius, pie.outset), (canvas.PlotMark.PIE, .25, .75, "gap"))
        self.assertEqual({(item.path, item.type) for item in doc.binding_requirements()}, {
            ("rows", canvas.BindingType.LIST), ("rows[].name", canvas.BindingType.TEXT),
            ("rows[].group", canvas.BindingType.TEXT), ("rows[].weight", canvas.BindingType.NUMBER),
            ("rows[].gap", canvas.BindingType.NUMBER)})
        built = canvas.Canvas()
        plot = built.add_plot("rows")
        plot.add_pie(("name", "weight"), inner_radius=.25, outer_radius=.75, outset="gap", series_binding="group")
        self.assertEqual([(item.path, item.type) for item in built.binding_requirements()],
                         [(item.path, item.type) for item in doc.binding_requirements()])
        for attributes in ('inner-radius="-1"', 'outer-radius="0"', 'outer-radius="101%"', 'outset="-2"'):
            with self.subTest(attributes=attributes), self.assertRaises(RuntimeError):
                canvas.Canvas(xml % attributes)
        with self.assertRaisesRegex(RuntimeError, "only accepts pie"):
            canvas.Canvas((xml % "").replace("</plot>", '<line points="${x},${y}"/></plot>'))
        style = canvas.Style("background: radial-gradient(circle closest-side at 25% 75%, red, transparent);")
        self.assertEqual(style.radial_gradient.center, [.25, .75])
        self.assertTrue(style.radial_gradient.closest_side)
        self.assertEqual(style.radial_gradient.end, [0, 0, 0, 0])
        for override in ("red", "linear-gradient(blue, white)"):
            self.assertIsNone(canvas.Style("background: radial-gradient(red, white); background: " + override).radial_gradient)
        for value in ("red", "ellipse, red, blue", "at, red, blue", "red, blue, black, white"):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                canvas.Style(f"background: radial-gradient({value});")

    def test_canvas_stacked_area_xml(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "area.xml"
            document.write_text(
                '<canvas><plot data="${rows}"><area points="${year},${value}" '
                'series="${group}" stack="totals"/></plot></canvas>', encoding="utf-8")
            area = canvas.Canvas.load(document).children[0].children[0]
            self.assertEqual((area.kind, area.stack, area.series_binding),
                             (canvas.PlotMark.AREA, "totals", "group"))

    def test_canvas_tag_selectors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            document = path / "ui.xml"
            document.write_text('<canvas stylesheet="ui.css"><rectangle><text>Demo</text>'
                                '</rectangle></canvas>', encoding="utf-8")
            (path / "ui.css").write_text(
                "text { color: red; letter-spacing: 0; } text:hover { color: blue; letter-spacing: normal; } "
                "rectangle { background: black; } polyline:active { stroke-width: 4px; } "
                ".label { color: white; font-family: 'Interface Mono'; letter-spacing: -0.5px; } "
                "canvas { canvas-opacity: 0.75; font-size: 20px; letter-spacing: 1.25px; "
                "font-family: 'Interface Serif', sans-serif; }", encoding="utf-8")
            ui = canvas.Canvas.load(document)
            plain, hover, rectangle, polyline, named = ui.stylesheet
            self.assertEqual(plain.tag_name, "text")
            self.assertEqual(plain.style.color, [1, 0, 0, 1])
            self.assertEqual(plain.style.letter_spacing, 0)
            self.assertEqual(hover.tag_name, "text")
            self.assertTrue(hover.hover)
            self.assertEqual(hover.style.color, [0, 0, 1, 1])
            self.assertEqual(hover.style.letter_spacing, 0)
            self.assertEqual(rectangle.tag_name, "rectangle")
            self.assertEqual(polyline.tag_name, "polyline")
            self.assertTrue(polyline.active)
            self.assertEqual(named.class_name, "label")
            self.assertEqual(named.style.font_families, ["Interface Mono"])
            self.assertEqual(named.style.letter_spacing, -0.5)
            self.assertEqual(ui.opacity, 0.75)
            self.assertEqual(ui.style.font_size, 20)
            self.assertEqual(ui.style.letter_spacing, 1.25)
            self.assertEqual(ui.style.font_families, ["Interface Serif", "sans-serif"])
            self.assertEqual(canvas.StyleRule("", plain.style, tag_name="text").tag_name, "text")

    def test_canvas_visibility(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            document = path / "ui.xml"
            document.write_text(
                '<canvas stylesheet="ui.css" visibility="${window.overlay}">'
                '<rectangle class="panel" visibility="${ui.show}"><text visibility="hidden">Title</text>'
                '</rectangle></canvas>', encoding="utf-8")
            (path / "ui.css").write_text(
                'canvas { --duration: 180ms; } canvas:hidden { opacity: 0; } '
                '.panel { transition-duration: var(--duration); } '
                '.panel:visible { translate: none; opacity: 1; } '
                '.panel:hidden { translate: -8px 10px; opacity: 0; }', encoding="utf-8")
            ui = canvas.Canvas.load(document)
            panel = ui.children[0]
            self.assertEqual(ui.visibility, "window.overlay")
            self.assertEqual(panel.visibility, "ui.show")
            self.assertIs(panel.children[0].visibility, False)
            self.assertEqual([(item.path, item.type) for item in ui.binding_requirements()],
                             [("window.overlay", canvas.BindingType.BOOLEAN), ("ui.show", canvas.BindingType.BOOLEAN)])
            root_rule, base, visible, hidden = ui.stylesheet
            self.assertEqual(root_rule.tag_name, "canvas")
            self.assertIs(root_rule.visibility, False)
            self.assertIsNone(base.visibility)
            self.assertAlmostEqual(base.style.transition_duration, 0.18)
            self.assertIs(visible.visibility, True)
            self.assertEqual(visible.style.translation, [0, 0])
            self.assertIs(hidden.visibility, False)
            self.assertEqual(hidden.style.translation, [-8, 10])
            self.assertEqual(hidden.style.opacity, 0)
            panel.visibility = False
            self.assertIs(panel.visibility, False)
            self.assertEqual([item.path for item in ui.binding_requirements()], ["window.overlay"])
            self.assertIs(canvas.StyleRule("panel", base.style, visibility=False).visibility, False)

            document.write_text('<canvas><text visibility="maybe"/></canvas>', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "visibility binding"):
                canvas.Canvas.load(document)

    def test_canvas_bound_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "ui.xml"
            document.write_text(
                '<canvas><rectangle class="button ${panelActive} tone-${theme.mode}"/>'
                '<plot data="${rows}"><axis name="X" source="${x}" class="${theme.axis}"/>'
                '<line points="${x},${y}" class="${theme.series}"/></plot></canvas>', encoding="utf-8")
            ui = canvas.Canvas.load(document)
            self.assertEqual(ui.children[0].classes, ["button", "${panelActive}", "tone-${theme.mode}"])
            self.assertEqual(
                {item.path for item in ui.binding_requirements() if item.type == canvas.BindingType.TEXT},
                {"panelActive", "theme.mode", "theme.axis", "theme.series"})
            document.write_text('<canvas><rectangle class="button ${panelActive"/></canvas>', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unterminated text binding"):
                canvas.Canvas.load(document)

    def test_canvas_active_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ui.xml"
            css = path.with_suffix(".css")
            css.write_text(""".tab-panel { visibility: var(--inactive); }
                              canvas { --inactive: hidden; }
                              .active { visibility: visible; }
                              .tab-panel:hidden { opacity: 0; }""", encoding="utf-8")
            path.write_text("""<canvas stylesheet="ui.css">
              <button active-group="${ui.selected}" active-key="logs">Logs</button>
              <rectangle class="tab-panel" active-group="${ui.selected}" active-key="logs"/>
              <polyline><point list-binding="${samples}" position="0,0"
                active-group="${key}" active-key="logs"/></polyline>
            </canvas>""", encoding="utf-8")
            ui = canvas.Canvas.load(path)
            button, panel, polyline = ui.children
            self.assertEqual(button.active_group, "ui.selected")
            self.assertEqual(panel.active_key, "logs")
            self.assertEqual(polyline.children[0].active_group, "key")
            self.assertEqual({(item.path, item.type, item.writable) for item in ui.binding_requirements()}, {
                ("ui.selected", canvas.BindingType.TEXT, False),
                ("samples", canvas.BindingType.LIST, False),
                ("samples[].key", canvas.BindingType.TEXT, False),
            })
            self.assertIs(ui.stylesheet[0].style.visibility, False)
            self.assertIs(ui.stylesheet[1].style.visibility, True)
            self.assertIs(ui.stylesheet[2].visibility, False)
            self.assertIsNone(ui.stylesheet[2].style.visibility)

            panel.active_group = "other"
            panel.active_key = "settings"
            self.assertEqual((panel.active_group, panel.active_key), ("other", "settings"))
            panel.style.visibility = False
            self.assertIs(panel.style.visibility, False)

            path.write_text('<canvas><rectangle active-group="${selected}"/></canvas>', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "specified together"):
                canvas.Canvas.load(path)
            path.write_text('<canvas stylesheet="ui.css"><rectangle/></canvas>', encoding="utf-8")
            css.write_text("rectangle:hidden { visibility: visible; }", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "plain tag or class"):
                canvas.Canvas.load(path)

    def test_canvas_css_constants(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            document, css = path / "ui.xml", path / "ui.css"
            document.write_text('<canvas stylesheet="ui.css"/>', encoding="utf-8")
            css.write_text(
                "text { letter-spacing: var(--tracking); font-family: 'var(--literal)'; } "
                "rectangle { background: var(--missing, linear-gradient(90deg, var(--accent), white)); "
                "border: 2px solid var(--accent); box-shadow: 0 2px 4px var(--accent); } "
                "canvas { --tracking: var(--gap); --accent: red; canvas-opacity: var(--opacity, 0.5); } "
                "canvas { --gap: 1.25px; --accent: blue; letter-spacing: var(--gap); }", encoding="utf-8")
            ui = canvas.Canvas.load(document)
            text, rectangle = ui.stylesheet
            self.assertEqual(ui.opacity, 0.5)
            self.assertEqual(ui.style.letter_spacing, 1.25)
            self.assertEqual(text.style.letter_spacing, 1.25)
            self.assertEqual(text.style.font_families, ["var(--literal)"])
            self.assertEqual(rectangle.style.background_gradient.angle, 90)
            self.assertEqual(rectangle.style.background_gradient.start, [0, 0, 1, 1])
            self.assertEqual(rectangle.style.border.color, [0, 0, 1, 1])
            self.assertEqual(rectangle.style.box_shadows[0].color, [0, 0, 1, 1])

            for body, message in (
                ("text { --gap: 1px; }", "only be declared in a canvas rule"),
                ("text { letter-spacing: var(--gap); }", "undefined CSS constant '--gap'"),
                ("canvas { --gap: var(--other); --other: var(--gap); letter-spacing: var(--gap); }",
                 "cyclic CSS constant '--gap'"),
            ):
                with self.subTest(message=message):
                    css.write_text(body, encoding="utf-8")
                    with self.assertRaisesRegex(RuntimeError, message):
                        canvas.Canvas.load(document)

    def test_canvas_font_sources(self):
        document = canvas.Canvas()
        image = FONTS / "OpenSans-Regular.png"
        metrics = FONTS / "OpenSans-Regular.json"
        document.add_font("Interface Sans", image, metrics)
        document.add_font("interface sans", io.BytesIO(image.read_bytes()), io.StringIO(metrics.read_text()))
        with self.assertRaises(TypeError):
            document.add_font("Interface Sans", image, io.BytesIO(metrics.read_bytes()))
        metadata = json.loads(metrics.read_text())
        metadata["atlas"]["width"] += 1
        with self.assertRaisesRegex(RuntimeError, "image dimensions"):
            document.add_font("Interface Sans", io.BytesIO(image.read_bytes()), io.StringIO(json.dumps(metadata)))

    def test_canvas_text_spans(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "label.xml"
            path.write_text(
                '<canvas><text>é <span color="#f00">${first} &amp; <span color="blue">青</span> red</span>'
                ', white, <span color="#0000ff">${last}</span>.</text></canvas>', encoding="utf-8")
            document = canvas.Canvas.load(path)
            label = document.children[0]
            self.assertEqual(label.content, "é ${first} & 青 red, white, ${last}.")
            content = label.content.encode("utf-8")
            self.assertEqual([(content[span.start:span.end].decode("utf-8"), span.color) for span in label.spans],
                             [("${first} & ", [1, 0, 0, 1]), ("青", [0, 0, 1, 1]),
                              (" red", [1, 0, 0, 1]), ("${last}", [0, 0, 1, 1])])
            self.assertEqual([item.path for item in document.binding_requirements()], ["first", "last"])
            label.content = "plain replacement"
            self.assertEqual(label.spans, [])
            self.assertEqual(document.binding_requirements(), [])

            for source, error in (
                ('<span color="red">x</span>', 'a span must be inside text'),
                ('<text><span>x</span></text>', 'a span requires a color attribute'),
                ('<text><span color="#zzz">x</span></text>', 'invalid hex color'),
            ):
                path.write_text("<canvas>" + source + "</canvas>", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, error):
                    canvas.Canvas.load(path)

    def test_canvas_text_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            document = path / "ui.xml"
            document.write_text('<canvas stylesheet="ui.css"><text>${user.name}</text>'
                                '<input value="${user.name}" placeholder="Name" size="200,30"/></canvas>',
                                encoding="utf-8")
            (path / "ui.css").write_text("input:focus { border: 1px solid blue; }", encoding="utf-8")
            ui = canvas.Canvas.load(document)
            field = ui.children[1]
            self.assertIsInstance(field, canvas.TextInput)
            self.assertEqual(field.value_binding, "user.name")
            self.assertEqual(field.placeholder, "Name")
            self.assertTrue(ui.stylesheet[0].focus)
            [binding] = ui.binding_requirements()
            self.assertEqual(binding.path, "user.name")
            self.assertTrue(binding.writable)
            added = ui.add_text_input("email", (12, 40), (200, 30), placeholder="Email")
            self.assertEqual(added.value_binding, "email")
            document.write_text('<canvas><input placeholder="Name"/></canvas>', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "input requires a value binding"):
                canvas.Canvas.load(document)

    def test_canvas_multiline_markdown(self):
        document = canvas.parse_xml('<canvas><textarea format="markdown" value="${notes}"/>'
                                    '<button format="bold" target="${notes}">B</button></canvas>')
        area, button = document.children
        self.assertEqual(area.mode, canvas.TextMode.MARKDOWN)
        self.assertEqual((button.format, button.target_binding), (canvas.Emphasis.BOLD, "notes"))
        self.assertEqual([(b.path, b.writable) for b in document.binding_requirements()], [("notes", True)])
        self.assertEqual(document.add_text_area("notes").mode, canvas.TextMode.MULTILINE)
        self.assertEqual(document.add_text_area("notes", markdown=True).mode, canvas.TextMode.MARKDOWN)
        self.assertFalse(area.hide_marks)
        bound = document.add_text_area("notes", markdown=True, hide_marks="hidden")
        self.assertEqual(bound.hide_marks, "hidden")
        self.assertIn(("hidden", False), [(b.path, b.writable) for b in document.binding_requirements()])
        literal = canvas.parse_xml('<canvas><textarea value="${notes}" format="markdown" hide-marks="true"/></canvas>')
        self.assertIs(literal.children[0].hide_marks, True)
        for tag in ('<textarea/>', '<textarea value="${notes}" hide-marks="maybe"/>', '<textarea value="${notes}" format="html"/>',
                    '<button format="bold"/>', '<button target="${notes}" format="other"/>'):
            with self.assertRaises(RuntimeError):
                canvas.parse_xml(f"<canvas>{tag}</canvas>")

    def test_canvas_slider(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ui.xml"
            path.write_text('<canvas><slider orientation="vertical" value="${audio.volume}" '
                            'onchange="${setVolume}" size="24,140"/><slider/></canvas>', encoding="utf-8")
            ui = canvas.Canvas.load(path)
            vertical, horizontal = ui.children
            self.assertIsInstance(vertical, canvas.Slider)
            self.assertEqual(vertical.orientation, canvas.SliderOrientation.VERTICAL)
            self.assertEqual(vertical.value, "audio.volume")
            self.assertEqual(vertical.on_change, "setVolume")
            self.assertEqual(horizontal.orientation, canvas.SliderOrientation.HORIZONTAL)
            self.assertEqual(horizontal.value, 0.0)
            self.assertEqual({(item.path, item.type, item.writable) for item in ui.binding_requirements()}, {
                ("audio.volume", canvas.BindingType.NUMBER, True),
                ("setVolume", canvas.BindingType.CHANGE_EVENT, False),
            })
            added = ui.add_slider(0.5, position=(12, 12), size=(200, 24), on_change="change")
            self.assertEqual(added.value, 0.5)
            self.assertEqual(added.on_change, "change")

            path.write_text('<canvas><slider orientation="diagonal"/></canvas>', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "slider orientation"):
                canvas.Canvas.load(path)

    def test_canvas_buttons_checkboxes_and_scroll_panels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ui.xml"
            (path.parent / "ui.css").write_text(
                "button:disabled { opacity: 0.5; } checkbox:checked { color: blue; }", encoding="utf-8")
            path.write_text("""<canvas stylesheet="ui.css">
              <button onclick="${reset}" disabled="${ui.busy}"> Reset ${mode} </button>
              <scroll-panel content-size="200,${height}">
                <checkbox checked="${ui.enabled}" onchange="${toggle}"> Enable &amp; show </checkbox>
              </scroll-panel>
            </canvas>""", encoding="utf-8")
            ui = canvas.Canvas.load(path)
            button, panel = ui.children
            self.assertIsInstance(button, canvas.Button)
            self.assertEqual(button.label, "Reset ${mode}")
            self.assertEqual(button.on_click, "reset")
            self.assertEqual(button.disabled, "ui.busy")
            self.assertIsInstance(panel, canvas.ScrollPanel)
            self.assertEqual(list(panel.content_size), [200, "height"])
            [checkbox] = panel.children
            self.assertIsInstance(checkbox, canvas.Checkbox)
            self.assertEqual(checkbox.label, "Enable & show")
            self.assertEqual(checkbox.checked, "ui.enabled")
            self.assertEqual(checkbox.on_change, "toggle")
            self.assertTrue(ui.stylesheet[0].disabled)
            self.assertTrue(ui.stylesheet[1].checked)
            self.assertEqual({(item.path, item.type, item.writable) for item in ui.binding_requirements()}, {
                ("reset", canvas.BindingType.EVENT, False),
                ("ui.busy", canvas.BindingType.BOOLEAN, False),
                ("mode", canvas.BindingType.TEXT, False),
                ("height", canvas.BindingType.NUMBER, False),
                ("ui.enabled", canvas.BindingType.BOOLEAN, True),
                ("toggle", canvas.BindingType.CHECK_EVENT, False),
            })
            added = ui.add_scroll_panel(size=(120, 100))
            self.assertIsNone(added.content_size)
            self.assertIs(added.add_checkbox("Enabled", checked=True).checked, True)
            self.assertIs(added.add_button("Reset", disabled=True).disabled, True)

            for markup, message in (
                ('<checkbox checked="yes"/>', "expected true, false"),
                ('<scroll-panel content-size="-10,20"/>', "content-size cannot be negative"),
                ("<button><checkbox/></button>", "invalid parent"),
            ):
                path.write_text("<canvas>" + markup + "</canvas>", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, message):
                    canvas.Canvas.load(path)

    def test_canvas_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ui.xml"
            path.write_text("""<canvas><grid columns="auto 1fr 2fr" rows="24px 28" gap="4 6">
                <text column-span="3">Heading</text>
                <text grid-row="2" grid-column="2 / 4">Label</text>
                <button grid-column="1" grid-row="2 / span 2">Button</button>
                <rectangle grid-row="span 2" grid-column="auto"/>
              </grid></canvas>""", encoding="utf-8")
            ui = canvas.Canvas.load(path)
            [grid] = ui.children
            self.assertIsInstance(grid, canvas.Grid)
            self.assertEqual([track.kind for track in grid.columns],
                             [canvas.GridTrackKind.AUTO, canvas.GridTrackKind.FRACTION, canvas.GridTrackKind.FRACTION])
            self.assertEqual([track.value for track in grid.columns], [0, 1, 2])
            self.assertEqual([track.value for track in grid.rows], [24, 28])
            self.assertEqual(tuple(grid.gap), (6, 4))
            heading, label, button, rectangle = grid.children
            self.assertIsNone(heading.grid_column.start)
            self.assertEqual(heading.grid_column.span, 3)
            self.assertEqual((label.grid_column.start, label.grid_column.span), (2, 2))
            self.assertEqual((button.grid_row.start, button.grid_row.span), (2, 2))
            self.assertEqual((rectangle.grid_row.start, rectangle.grid_row.span), (None, 2))

            added = ui.add_grid(columns=[canvas.GridTrack(canvas.GridTrackKind.FRACTION, 1)])
            item = added.add_button("Placed")
            item.grid_row = canvas.GridPlacement(3, 2)
            self.assertEqual((item.grid_row.start, item.grid_row.span), (3, 2))

            for content, error in (
                ('<grid columns="-1fr"/>', "grid fractions must be nonnegative"),
                ('<grid><text grid-row="2 / 1"/></grid>', "grid end must follow"),
                ('<grid><text grid-column="1 / span 2" column-span="3"/></grid>', "conflicting grid spans"),
                ('<text grid-row="1"/>', "unsupported text attribute"),
            ):
                path.write_text("<canvas>" + content + "</canvas>", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, error):
                    canvas.Canvas.load(path)

    def test_headless_tensor_program(self):
        try:
            device = direct.Device(validation=True)
        except RuntimeError as error:
            if str(error) == "no Vulkan compute device found":
                self.skipTest(str(error))
            raise
        x = tensor.input("position", (2,))
        dt = tensor.parameter("dt")
        v = 2 * dt
        # Both outputs use the same dispatch domain.
        velocity = x + v
        program = tensor.compile(device, inputs=[x, dt], outputs=[x + dt * velocity, velocity])
        source = tensor.Tensor(device, (2,), host_visible=True)
        position = tensor.Tensor(device, (2,), host_visible=True)
        speed = tensor.Tensor(device, (2,), host_visible=True)
        shader = direct.Shader.compile("""#version 450
layout(local_size_x = 2) in;
layout(std430, binding = 0) writeonly buffer Source { float values[]; } output_data;
void main() { output_data.values[gl_GlobalInvocationID.x] = 4.0 + gl_GlobalInvocationID.x; }
""", direct.ShaderType.COMPUTE)
        producer = device.add_compute_pipeline(shader, binding_count=1)
        device.submit_compute(producer, [direct.ComputeBinding(source.view.buffer, direct.ComputeAccess.WRITE)])
        completed = program.submit(device, [source.view, 0.5], [position.view, speed.view])
        self.assertEqual(program.workgroups, [1, 1, 1])
        del program, source
        completed.wait()
        self.assertTrue(completed.ready())
        self.assertEqual(struct.unpack("=2f", position.view.buffer.get_data()), (6.5, 8.0))
        self.assertEqual(struct.unpack("=2f", speed.view.buffer.get_data()), (5.0, 6.0))

    def test_signed_distance_tensor_sampler(self):
        device = self._graphics_compute_device()
        values = array("f", (x * y + 2 * y - z for z in range(2) for y in range(2) for x in range(2)))
        field = geom.SignedDistanceField((-1, -1, -1), (2, 2, 2), 0.5, values)
        points = [(-0.8, -0.6, -0.7), (-0.4, -0.8, -1), (-0.7, -1.1, -0.2)]
        query = tensor.Tensor(device, (len(points), 3), host_visible=True)
        result = tensor.Tensor(device, (len(points), 4), host_visible=True)
        query.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
        sampler = tensor.SignedDistanceSampler(device, field)
        expected = [(distance, *gradient) for distance, gradient in map(field.sample, points)]
        sampler.run(device, query.view, result.view)
        values = list(memoryview(result.view.buffer.get_data()).cast("f"))
        recorded = tensor.Tensor(device, (len(points), 4), host_visible=True)
        frame = device.draw_context()
        sampler.record(frame, query.view, recorded.view)
        frame.submit().wait()
        self.assertEqual(values, list(memoryview(recorded.view.buffer.get_data()).cast("f")))
        graph = tensor.StreamGraph(device)
        graph.output(graph.sample_sdf(sampler, graph.input(query) + 0), recorded)
        sequence = graph.compile()
        del graph, sampler
        recorded.view.buffer.set_data(0, array("f", [0] * len(values)))
        sequence.run(device)
        self.assertEqual(values, list(memoryview(recorded.view.buffer.get_data()).cast("f")))
        for actual, target in zip(values, chain.from_iterable(expected)):
            self.assertAlmostEqual(actual, target, places=6)

    def test_async_compute_ranges(self):
        try:
            device = direct.Device(validation=True)
        except RuntimeError as error:
            if str(error) == "no Vulkan compute device found":
                self.skipTest(str(error))
            raise
        state = tensor.Tensor(device, (128,), host_visible=True)
        snapshot = tensor.Tensor(device, (128,), host_visible=True)
        fill = direct.Shader.compile("""#version 450
layout(local_size_x = 64) in;
layout(push_constant) uniform Fill { float value; } data;
layout(std430, binding = 0) writeonly buffer Output { float values[]; } output_data;
void main() { output_data.values[gl_GlobalInvocationID.x] = data.value; }
""", direct.ShaderType.COMPUTE)
        pipeline = device.add_compute_pipeline(fill, binding_count=1, push_constant_bytes=4)
        lower, upper = [direct.ComputeBinding(state.view.buffer, direct.ComputeAccess.WRITE, offset, 256)
                        for offset in (0, 256)]
        values = tensor.input("values", (128,))
        read = tensor.compile(device, [values], [2 * values])

        device.submit_compute(pipeline, [lower], push_constants=struct.pack("=f", 2))
        device.submit_compute(pipeline, [upper], push_constants=struct.pack("=f", 3))
        read.submit(device, [state.view], [snapshot.view])
        last = device.submit_compute(pipeline, [upper], push_constants=struct.pack("=f", 7))
        last.wait()
        self.assertTrue(last.ready())
        self.assertEqual(struct.unpack("=128f", snapshot.view.buffer.get_data()), (4,) * 64 + (6,) * 64)
        self.assertEqual(struct.unpack("=128f", state.view.buffer.get_data()), (2,) * 64 + (7,) * 64)

    def test_indexed_spring_expression(self):
        try:
            device = direct.Device(validation=True)
        except RuntimeError as error:
            if str(error) == "no Vulkan compute device found":
                self.skipTest(str(error))
            raise

        x = tensor.input("position", (3, 2))
        edges = tensor.input("edges", (4, 2), dtype=hotfish.DType.uint32)
        rest = tensor.parameter("rest")
        a, b = edges[:, 0], edges[:, -1]
        d = x[b] - x[a]
        length = tensor.norm(d, axis=1)
        force = (length - rest)[:, None] * d / tensor.maximum(length[:, None], 1e-6)
        net = tensor.scatter_sum(a, force, size=3) - tensor.scatter_sum(b, force, size=3)
        program = tensor.compile(device, [x, edges, rest], [length, net])

        positions = tensor.Tensor(device, (3, 2))
        connectivity = tensor.Tensor(device, (4, 2), dtype=hotfish.DType.uint32)
        lengths = tensor.Tensor(device, (4,), host_visible=True)
        forces = tensor.Tensor(device, (3, 2), host_visible=True)
        positions.view.buffer.set_data(0, struct.pack("=6f", 0, 0, 3, 0, 3, 4))
        connectivity.view.buffer.set_data(0, struct.pack("=8I", 0, 1, 1, 2, 0, 1, 2, 2))
        self.assertEqual(connectivity.view.dtype, hotfish.DType.uint32)
        self.assertEqual(net.shape, [3, 2])
        self.assertGreater(len(program.shaders), 1)
        program.run(device, [positions.view, connectivity.view, 1.0], [lengths.view, forces.view])
        for actual, expected in zip(struct.unpack("=4f", lengths.view.buffer.get_data()), (3, 4, 3, 0)):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(struct.unpack("=6f", forces.view.buffer.get_data()), (4, 0, -4, 3, 0, -3)):
            self.assertAlmostEqual(actual, expected, places=6)
        with self.assertRaises(IndexError):
            edges[:, 2]

    def test_tensor_sequence(self):
        try:
            device = direct.Device(validation=True)
        except RuntimeError as error:
            if str(error) == "no Vulkan compute device found":
                self.skipTest(str(error))
            raise
        x = tensor.input("x", (2,))
        state = tensor.Tensor(device, (2,), host_visible=True)
        scratch = tensor.Tensor(device, (2,))
        sequence = tensor.Sequence()
        bindings = [state.view]
        sequence.append(tensor.compile(device, [x], [x + 1]), bindings, [scratch.view])
        sequence.append(tensor.compile(device, [x], [x * 2]), [scratch.view], [state.view])
        bindings.clear()
        del scratch
        state.view.buffer.set_data(0, struct.pack("=2f", 1, 2))
        with self.assertRaisesRegex(ValueError, "CUDA-shared tensor storage"):
            with state.external_access(stream=0):
                pass
        with state.external_access() as access:
            self.assertEqual(access.__dlpack_device__(), (1, 0))
            self.assertIn('"dltensor"', repr(access.__dlpack__()))
            self.assertIn('"dltensor_versioned"', repr(access.__dlpack__(max_version=(1, 0))))

            with self.assertRaises(BufferError):
                access.__dlpack__(copy=True)
            with self.assertRaisesRegex(RuntimeError, "external tensor access"):
                sequence.run(device)
        with self.assertRaisesRegex(RuntimeError, "enter the external"):
            access.__dlpack__()
        sequence.submit(device, repetitions=3).wait()
        self.assertEqual(struct.unpack("=2f", state.view.buffer.get_data()), (22, 30))

    def test_tensor_sequence_replay_bindings(self):
        device = self._graphics_compute_device()
        state = tensor.Tensor(device, (65,), host_visible=True)
        a = tensor.TensorView(state.view.buffer, (1,))
        b = tensor.TensorView(state.view.buffer, (1,), offset=256)
        state.view.buffer.set_data(0, struct.pack("=f", 0))
        x = tensor.input("x", (1,))
        delta = tensor.parameter("delta")
        update = tensor.compile(device, [x, delta], [x + delta])
        sequence = tensor.Sequence()
        for source, value, target in ((a, 1, b), (b, 10, a), (a, 100, b), (b, 1000, a)):
            sequence.append(update, [source, float(value)], [target])

        frame = device.draw_context()
        sequence.record(frame, repetitions=2)
        sequence.append(update, [a, 10000.0], [b])
        sequence.append(update, [b, 0.0], [a])
        standalone = sequence.submit(device)
        self.assertIsNone(standalone.profile())
        standalone.wait()
        self.assertEqual(struct.unpack_from("=f", state.view.buffer.get_data()), (11111,))
        del sequence
        gpu = frame.enable_profiling()
        report = frame.submit().profile()
        self.assertEqual([p.label for p in report.passes], ["compute batch"] if gpu else [])
        self.assertEqual(struct.unpack_from("=f", state.view.buffer.get_data()), (13333,))

    def test_tensor_sequence_frame_cache(self):
        device = self._graphics_compute_device()
        state = tensor.Tensor(device, (1,), host_visible=True)
        scratch = tensor.Tensor(device, (1,))
        state.view.buffer.set_data(0, array("f", [0]))
        x = tensor.input("x", (1,))
        update = tensor.compile(device, [x], [x+1])
        seq = tensor.Sequence()

        def append_pair():
            seq.append(update, [state.view], [scratch.view])
            seq.append(update, [scratch.view], [state.view])

        append_pair()
        frame = device.draw_context()
        seq.record(frame)
        seq.record(frame)
        seq.record(frame, repetitions=2)
        append_pair()
        seq.record(frame)
        frame.submit().wait()
        self.assertEqual(struct.unpack("f", state.view.buffer.get_data()), (12.,))
        # Descriptor pools can be recycled between frames.
        frame = device.draw_context()
        seq.record(frame)
        seq.record(frame)
        frame.submit().wait()
        self.assertEqual(struct.unpack("f", state.view.buffer.get_data()), (20.,))

    def test_structured_shader(self):
        device = self._compute_device()
        # Offset, padded rows and non-unit channel stride. Channel zero is
        # x + 2*y + 4*z, channel one is ten times as large.
        buffer = device.allocate_buffer(256, shared=True)
        values = array("f", [-99.] * 64)
        for i in range(8):
            at = 1 + 20*(i//4) + 9*((i//2) % 2) + 4*(i % 2)
            values[at], values[at+2] = i, 10*i
        buffer.set_data(0, values)
        view = tensor.TensorView(buffer, (2, 2, 2, 2), (20, 9, 4, 2), offset=4)
        out = tensor.Tensor(device, (3, 6), host_visible=True)
        count = tensor.Tensor(device, (1,), dtype=hotfish.uint32, host_visible=True)
        count.view.buffer.set_data(0, struct.pack("=I", 0))
        g = pyscene.ShaderGraph.compute(3, local_size=8)
        field = g.field(view, ((-1, -2, 0), (1, 2, 8)))
        sample = field.sample(g.vec3(3*g.float(g.x)-3, 0, 4))
        result = g.storage(out, "write")
        counter = g.storage(count, "update")
        limit = g.uniform()

        def advance(state):
            a, b, n = state
            counter.atomic_add(0, 1)
            delta = g.iterate(0., lambda v: v+.5, max_iterations=2)
            return b, a, n+delta

        a, b, n = g.iterate((sample.x, sample.y, 0.), advance, lambda state: state[2] < limit, max_iterations=5)
        i = g.x * 6
        result[i], result[i+1], result[i+2] = a, b, n
        result[i+3] = g.fresnel(1., 1., 1.5)
        result[i+4] = g.refract((0, 0, -1), (0, 0, 1), 1/1.5).z
        result[i+5] = g.branch(g.x == 1, lambda: g.length(g.refract((1, 0, 0), (0, 0, 1), 1.5)),
                               lambda: g.exp(g.sin(0.) + g.cos(0.) - g.sqrt(1.)))
        self.assertEqual(g.glsl().count("for ("), 2)
        sequence = tensor.Sequence()
        g.compile(device).append(sequence, struct.pack("=f", 3))
        sequence.run(device)
        self.assertEqual(struct.unpack("=I", count.view.buffer.get_data()), (9,))
        for j, row in enumerate(struct.iter_unpack("=6f", out.view.buffer.get_data())):
            x = 3 + .5*j
            for actual, expected in zip(row, (10*x, x, 3, .04, -1, int(j != 1))):
                self.assertAlmostEqual(actual, expected)

    def test_shader_scopes(self):
        g = pyscene.ShaderGraph.compute(1)
        with g.when(g.x == 0):
            private = g.float(g.x)
        with self.assertRaisesRegex(ValueError, "closed scope"):
            g.exp(private)
        with self.assertRaisesRegex(ValueError, "another graph"):
            g.sin(pyscene.ShaderGraph.compute(1).float(1))
        with self.assertRaisesRegex(TypeError, "loop state"):
            g.iterate((0., 1.), lambda state: state[0], max_iterations=2)
        with self.assertRaisesRegex(TypeError, "expected float"):
            g.iterate(0., lambda _: g.vec2(0, 0), max_iterations=2)
        with self.assertRaisesRegex(ValueError, "iteration"):
            g.iterate(1., lambda x: x, max_iterations=-1)
        with self.assertRaisesRegex(TypeError, "shader condition"):
            bool(g.x == 1)

    def test_ray_shading_normal(self):
        device = self._compute_device()
        for software in (False, True):
            scene = device.ray_scene(software=software)
            mesh = geom.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
            geometry = device.ray_geometry(mesh)
            transform = linalg.Mat4f.identity()
            transform[0].x = 2
            scene.add_instance(geometry, transform)
            scene.build()
            g = pyscene.ShaderGraph.compute(1)
            hit = g.trace(scene, g.ray((.5, .25, 1), (0, 0, -1)))
            result = tensor.Tensor(device, (6,), host_visible=True)
            out = g.storage(result, "write")
            for i in range(3):
                out[i] = hit.normal[i]
                out[i+3] = hit.shading_normal[i]
            trace = g.compile(device)
            trace.run(device)
            self.assertEqual(struct.unpack("=6f", result.view.buffer.get_data()), (0, 0, 1, 0, 0, 1))

            # Interpolate at (.5, .25, .25) and apply inverse transpose scale.
            mesh.vertex_attributes.set("normal", geom.AttributeType.VEC3, [(0, 0, 1), (1, 0, 0), (0, 1, 0)])
            geometry.update(mesh)
            scene.build()
            trace.run(device)
            values = struct.unpack("=6f", result.view.buffer.get_data())
            self.assertEqual(values[:3], (0, 0, 1))
            for value, component in zip(values[3:], (1, 2, 4)):
                self.assertAlmostEqual(value, component / 21**.5, places=5)

    def test_ray_query(self):
        device = self._compute_device()

        def mesh(z):
            return geom.TriangleMesh([(5, 0, z), (6, 0, z), (5, 1, z),
                                      (-1, -1, z), (1, -1, z), (0, 1, z)], [(0, 1, 2), (3, 4, 5)])

        for software in (False, True):
            rays = device.ray_scene(software=software)
            self.assertEqual(rays.native, device.adapter.ray_query and not software)
            with self.assertRaisesRegex(RuntimeError, "build"):
                rays.glsl()
            triangles = device.ray_geometry(mesh(-2))
            sphere = direct.RayGeometry.sphere((0, 0, 0), 1)
            transform = linalg.Mat4f.identity()
            transform[2].z = 2
            rays.add_instance(sphere, transform, material=7, mask=1)
            rays.add_instance(triangles, material=9, mask=2)
            transform[3].x = 4
            rays.add_instance(sphere, transform, material=11, mask=1)
            plane = direct.RayGeometry.procedural((-1, -1, .9), (1, 1, 1.1), """
                normal = vec3(0, 0, 1);
                return d.z == 0. ? -1. : (1. - o.z) / d.z;
            """)
            rays.add_instance(plane, material=13, mask=4)
            rays.add_instance(direct.RayGeometry.sphere((0, 0, 0), .7), mask=8)
            rays.build()
            # The first sample crosses the sphere, the second hits the plane.
            shader = pyscene.ShaderGraph.compute(2)
            result = tensor.Tensor(device, (2,), host_visible=True)
            ray = shader.ray((0, 0, 5), (0, 0, -1))
            hit = shader.trace(rays, ray, t_min=3.5*shader.float(shader.x))
            shader.storage(result, "write")[shader.x] = shader.select(hit.hit, hit.material, -1.)
            shader.compile(device).run(device)
            self.assertEqual(struct.unpack("=2f", result.view.buffer.get_data()), (7, 13))
            with self.assertRaisesRegex(RuntimeError, "before building"):
                rays.add_instance(sphere)
            transform[0].x = 0
            with self.assertRaises(ValueError):
                rays.set_transform(0, transform)
            with self.assertRaises(ValueError):
                triangles.update(geom.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)]))

            source = "#version 460\n" + rays.glsl() + """
                layout(local_size_x = 1) in;
                layout(std430, binding = 1) writeonly buffer Results { vec4 results[]; };
                void main() {
                    vec3 eye = vec3(0, 0, 5), d = vec3(0, 0, -2);
                    HfHit a = hfTrace(eye, d, .001, 20., 255u);
                    HfHit b = hfTrace(eye, d, .001, 20., 2u);
                    HfHit c = hfTrace(vec3(0), d, .001, 20., 1u);
                    HfHit e = hfTrace(eye + vec3(4, 0, 0), d, .001, 20., 255u);
                    results[0] = vec4(a.distance, a.material, a.position.z, a.frontFacing);
                    results[1] = vec4(b.distance, b.material, b.instance, b.primitive);
                    results[2] = vec4(b.barycentric, b.normal.z);
                    results[3] = vec4(c.distance, c.normal.z, c.frontFacing, e.material);
                    results[4] = vec4(hfTrace(eye, d, 3.5, 20., 255u).material,
                                      hfTrace(eye, d, .001, 2., 255u).hit,
                                      hfVisible(eye, vec3(0), .001, 2u),
                                      hfVisible(eye, vec3(0), .001, 4u));
                    // A non-binary radius with both intersections exactly on the bounding box.
                    results[5] = vec4(hfTrace(vec3(0,0,6), d, .001, 20., 8u).distance,
                                      hfTrace(vec3(0,0,6), d, 6., 20., 8u).distance,
                                      hfTrace(eye, vec3(0), .001, 20., 255u).hit,
                                      hfVisible(eye, eye, .001, 255u));
                }
            """
            pipeline = device.add_compute_pipeline(direct.Shader.compile(source, direct.ShaderType.COMPUTE), 2)
            out = device.allocate_buffer(96, shared=True)
            bindings = [direct.ComputeBinding(rays.buffer, direct.ComputeAccess.READ),
                        direct.ComputeBinding(out, direct.ComputeAccess.WRITE)]
            for z in (-2, -3):
                if z == -3:
                    triangles.update(mesh(z))
                    rays.build()
                device.dispatch(pipeline, bindings, (1, 1, 1))
                result = struct.unpack("=24f", out.get_data())
                expected = (3, 7, 2, 1, 5 - z, 9, 1, 1, .25, .25, .5, 1, 2, -1, 0, 11,
                            13, 0, 1, 0, 5.3, 6.7, 0, 1)
                for actual, reference in zip(result, expected):
                    self.assertAlmostEqual(actual, reference, places=5, msg=str(result))

    def _compute_device(self):
        try:
            return direct.Device(validation=True)
        except RuntimeError as error:
            if str(error) == "no Vulkan compute device found":
                self.skipTest(str(error))
            raise

    def _numpy(self):
        try:
            import numpy
        except ImportError:
            self._skip_optional("numpy is unavailable")
        return numpy

    def _torch(self):
        try:
            import torch
        except ImportError:
            self._skip_optional("PyTorch is unavailable")
        return torch

    def _skip_optional(self, reason):
        self._optional_skip = True
        self.skipTest(reason)

    def test_tensor_math_and_shapes(self):
        np = self._numpy()
        device = self._compute_device()
        rng = np.random.default_rng(3)
        a_data = rng.uniform(-1, 1, (2, 3, 4)).astype(np.float32)
        b_data = rng.uniform(-1, 1, (4, 5)).astype(np.float32)
        a, b = tensor.input("a", (2, 3, 4)), tensor.input("b", (4, 5))
        ramp = tensor.constant(np.arange(4, dtype=np.float32))
        cases = [
            (tensor.exp(a) - tensor.log(a * a + 1) + tensor.sin(a) * tensor.cos(a) + tensor.tanh(a),
             np.exp(a_data) - np.log(a_data**2 + 1) + np.sin(a_data) * np.cos(a_data) + np.tanh(a_data)),
            (abs(a) ** 1.5 + 2 ** a - a ** 2, np.abs(a_data)**1.5 + 2**a_data - a_data**2),
            (tensor.where(a > 0, a, 0.5 * a) - tensor.minimum(a, 0) + -a,
             np.where(a_data > 0, a_data, .5 * a_data) - np.minimum(a_data, 0) - a_data),
            (tensor.mean(a, axis=-1), a_data.mean(-1)),
            (tensor.amax(a, axis=0), a_data.max(0)),
            (tensor.amin(a, axis=1), a_data.min(1)),
            (a @ b, a_data @ b_data),
            (tensor.einsum("bij,jk->kib", a, b), np.einsum("bij,jk->kib", a_data, b_data)),
            (a.reshape(4, -1).transpose(), a_data.reshape(4, -1).T),
            (a.permute(2, 0, 1) * ramp[:, None, None], a_data.transpose(2, 0, 1) * np.arange(4)[:, None, None]),
            (tensor.cast(tensor.constant([1, -2, 3]), hotfish.DType.float32) * a[0, :, 0],
             np.array([1, -2, 3], np.float32) * a_data[0, :, 0]),
        ]
        program = tensor.compile(device, [a, b], [expr for expr, _ in cases])
        results = run_program(device, program, [a_data, b_data], [expr for expr, _ in cases])
        for index, (actual, (expr, expected)) in enumerate(zip(results, cases)):
            with self.subTest(case=index):
                self.assertEqual(tuple(expr.shape), expected.shape)
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        with self.assertRaisesRegex(ValueError, "broadcast"):
            a + b
        with self.assertRaisesRegex(ValueError, "einsum"):
            tensor.einsum("ij->k", b)

    def test_tensor_concat(self):
        np = self._numpy()
        device = self._compute_device()
        a = tensor.input("a", (1, 2), dtype=hotfish.DType.int32)
        b = tensor.input("b", (2, 2), dtype=hotfish.DType.int32)
        joined = tensor.Tensor.concat([a, b])
        columns = tensor.concat((a.transpose(), b.transpose()), axis=-1)
        x = np.array([[2**24 + 1, -7]], np.int32)
        y = np.array([[5, -3], [6, 9]], np.int32)
        self.assertEqual(joined.shape, [3, 2])
        self.assertEqual(joined.dtype, hotfish.DType.int32)
        outputs = [joined, columns]
        actual = run_program(device, tensor.compile(device, [a, b], outputs), [x, y], outputs)
        np.testing.assert_array_equal(actual[0], np.concatenate((x, y)))
        np.testing.assert_array_equal(actual[1], np.concatenate((x.T, y.T), axis=-1))

        def owned(values):
            result = tensor.Tensor(device, values.shape, host_visible=True, dtype=hotfish.DType.int32)
            result.view.buffer.set_data(0, np.ascontiguousarray(values))
            return result

        storage = tensor.Tensor.concat([owned(x.T), owned(y.T)], axis=-1)
        self.assertEqual(storage.view.shape, [2, 3])
        self.assertEqual(storage.view.dtype, hotfish.DType.int32)
        np.testing.assert_array_equal(np.frombuffer(storage.view.buffer.get_data(), np.int32).reshape(2, 3),
                                      np.concatenate((x.T, y.T), axis=-1))

        many = np.arange(128, dtype=np.int32).reshape(64, 1, 2)
        packed = tensor.concat([owned(part) for part in many])
        np.testing.assert_array_equal(np.frombuffer(packed.view.buffer.get_data(), np.int32), many.ravel())
        declarations = [tensor.input(f"part{i}", (1, 2)) for i in range(len(many))]
        expression = tensor.concat(declarations)
        program = tensor.compile(device, declarations, [expression])
        many = many.astype(np.float32)
        actual, = run_program(device, program, many, [expression])
        np.testing.assert_array_equal(actual, many.reshape(64, 2))
        seed = tensor.input("seed", expression.shape)
        gradients = tensor.vjp([expression], declarations, [seed])
        backward = tensor.compile(device, [seed], gradients)
        actual = run_program(device, backward, [many.reshape(64, 2)], gradients)
        np.testing.assert_array_equal(np.stack(actual), many)

        left = tensor.input("left", ("rows", 1))
        right = tensor.input("right", ("rows", 2))
        self.assertEqual(tensor.concat([left]).shape, left.shape)
        result = tensor.concat([left, right], axis=1)
        self.assertEqual(result.shape, ["rows", 3])
        program = tensor.compile(device, [left, right], [result])
        for rows in (1, 5):
            x = np.arange(rows, dtype=np.float32)[:, None]
            y = np.arange(rows * 2, dtype=np.float32).reshape(rows, 2)
            actual, = run_program(device, program, [x, y], [(rows, 3)])
            np.testing.assert_array_equal(actual, np.concatenate((x, y), axis=1))

        for parts, axis in [([], 0), ([a], 2), ([a], -3), ([left, left], 0), ([tensor.input("scalar", ())], 0),
                            ([a, b], 1), ([a, a.reshape(2)], 0), ([a, a.astype(hotfish.DType.float32)], 0)]:
            with self.subTest(axis=axis, shapes=[part.shape for part in parts]), self.assertRaises(ValueError):
                tensor.concat(parts, axis)
        other = tensor.Tensor(self._compute_device(), (2, 3), dtype=hotfish.DType.int32)
        with self.assertRaisesRegex(ValueError, "device"):
            tensor.Tensor.concat([storage, other])

    def test_tensor_types_and_dynamic_extents(self):
        np = self._numpy()
        device = self._compute_device()
        half = tensor.input("half", (5,), dtype=hotfish.DType.float16)
        whole = tensor.input("whole", (5,), dtype=hotfish.DType.int32)
        h_data = np.array([.1, 1.5, -2.25, 1000.3, 6e-5], np.float16)
        i_data = np.array([-3, 0, 7, 100000, -2**20], np.int32)
        outputs = [half * 3 + 1, whole * 2 - 7, tensor.cast(whole, hotfish.DType.float32) * half,
                   tensor.where(whole > 0, whole, -whole), tensor.amax(whole, axis=0)]
        self.assertEqual([expr.dtype for expr in outputs], [hotfish.DType.float16, hotfish.DType.int32,
                         hotfish.DType.float32, hotfish.DType.int32, hotfish.DType.int32])
        program = tensor.compile(device, [half, whole], outputs)
        results = run_program(device, program, [h_data, i_data], outputs)
        widened = h_data.astype(np.float32)
        np.testing.assert_allclose(results[0], (widened * 3 + 1).astype(np.float16), rtol=1e-3)
        np.testing.assert_array_equal(results[1], i_data * 2 - 7)
        np.testing.assert_allclose(results[2], i_data * widened, rtol=1e-6)
        np.testing.assert_array_equal(results[3], np.abs(i_data))
        self.assertEqual(int(results[4]), 100000)
        with self.assertRaisesRegex(ValueError, "cast"):
            whole + half

        points = tensor.input("points", ("n", 3))
        weights = tensor.input("weights", (3,))
        self.assertEqual(points.shape, ["n", 3])
        outputs = [tensor.sum(points * weights, axis=1), tensor.mean(points, axis=0)]
        self.assertEqual(outputs[0].shape, ["n"])
        program = tensor.compile(device, [points, weights], outputs)
        w_data = np.array([1, -2, .5], np.float32)
        for rows in (1, 1025, 300):
            p_data = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3) / 7
            results = run_program(device, program, [p_data, w_data], [(rows,), (3,)])
            np.testing.assert_allclose(results[0], p_data @ w_data, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(results[1], p_data.mean(0), rtol=1e-5)
        with self.assertRaises(ValueError):
            run_program(device, program, [np.zeros((4, 3), np.float32), w_data], [(5,), (3,)])

    def test_tensor_sequence_control_flow(self):
        device = self._compute_device()
        x = tensor.input("x", (2,))
        halve = tensor.compile(device, [x], [tensor.stack([x[0] * .5, x[1] + 1])])
        copy = tensor.compile(device, [x], [x])
        test = tensor.compile(device, [x], [tensor.reshape(tensor.greater(x[0], 1), (1,))])
        state = tensor.Tensor(device, (2,), host_visible=True)
        scratch = tensor.Tensor(device, (2,))
        condition = tensor.Tensor(device, (1,), host_visible=True)
        body = tensor.Sequence()
        body.append(halve, [state.view], [scratch.view])
        body.append(copy, [scratch.view], [state.view])
        body.append(test, [state.view], [condition.view])
        for value, limit, expected in ((37, 20, (.578125, 6)), (1e9, 5, (1e9 / 32, 5)), (.5, 20, (.5, 0))):
            with self.subTest(value=value, limit=limit):
                loop = tensor.Sequence()
                loop.append(test, [state.view], [condition.view])
                loop.append_while(condition.view, body, max_iterations=limit)
                state.view.buffer.set_data(0, struct.pack("=2f", value, 0))
                loop.run(device)
                self.assertEqual(struct.unpack("=2f", state.view.buffer.get_data()), expected)
        once = tensor.Sequence()
        once.append(test, [state.view], [condition.view])
        once.append_if(condition.view, body)
        # Each repetition retests the condition, so the body runs at most twice.
        for value, expected in ((3, (.75, 2)), (1.5, (.75, 1)), (.75, (.75, 0))):
            state.view.buffer.set_data(0, struct.pack("=2f", value, 0))
            once.run(device, repetitions=2)
            self.assertEqual(struct.unpack("=2f", state.view.buffer.get_data()), expected)

    def test_tensor_stream_ordered_state(self):
        device = self._graphics_compute_device()
        values = tensor.Tensor(device, (2, 3), host_visible=True)
        values.view.buffer.set_data(0, array("f", range(6)))
        graph = tensor.StreamGraph(device)
        state = graph.state(values)
        initial = state.snapshot()
        with graph.repeat(2) as body:
            current = body.state(values)
            current.update(current.value + 1)
        with self.assertRaises(ValueError):
            tensor.Coloring([[0], [0]], 2)
        graph.colored(state, tensor.Coloring([[0], [1]], 2),
                      lambda x, ids: x[ids] + tensor.sum(x, axis=0))
        state.update(state.value - initial)
        sequence = graph.compile()
        del graph, state, initial, body, current
        sequence.run(device)
        self.assertEqual(struct.unpack("6f", values.view.buffer.get_data()), (9, 11, 13, 16, 20, 24))

    def test_tensor_scatter_extrema(self):
        device = self._graphics_compute_device()
        ids = tensor.Tensor(device, (5,), dtype=hotfish.int32, host_visible=True)
        data = tensor.Tensor(device, (5,), host_visible=True)
        ids.view.buffer.set_data(0, array("i", [0, 0, 0, 2, -1]))
        data.view.buffer.set_data(0, array("f", [-2, -2, 3, -4, 20]))
        graph = tensor.StreamGraph(device)
        i, x = graph.input(ids), graph.input(data)
        for op, empty, value, gradient in (
                (tensor.scatter_min, float("inf"), -2, (.5, .5, 0, 1, 0)),
                (tensor.scatter_max, -float("inf"), 3, (0, 0, 1, 1, 0))):
            y = op(i, x, 3)
            adjoint, = tensor.vjp([y], [x], [tensor.full((3,), 1)])
            rows = tensor.Tensor(device, (3,), host_visible=True)
            grad = tensor.Tensor(device, (5,), host_visible=True)
            graph.output(y, rows)
            graph.output(adjoint, grad)
            graph.compile().run(device)
            self.assertEqual(struct.unpack("3f", rows.view.buffer.get_data()), (value, empty, -4))
            self.assertEqual(struct.unpack("5f", grad.view.buffer.get_data()), gradient)

    def test_vertex_block_energy_and_solve(self):
        device = self._graphics_compute_device()
        state = tensor.Tensor(device, (2, 3), host_visible=True)
        state.view.buffer.set_data(0, array("f", [1, 2, 3, -2, 3, 1]))
        graph = tensor.StreamGraph(device)
        x = graph.input(state)
        # Include mixed second derivatives so an incorrect packing order changes the step.
        energy = tensor.sum(x*x, axis=1) + x[:, 0]*x[:, 2]
        local = physics.local_block(energy, x)
        combined = physics.VertexBlock.unpack(tensor.materialize(local.packed()))
        block = combined + physics.inertia_block(x, tensor.full((2, 3), 0))
        matrix = tensor.Tensor(device, (2, 6), host_visible=True)
        result = tensor.Tensor(device, (2, 3), host_visible=True)
        graph.output(block.hessian, matrix)
        graph.output(block.solve(), result)
        graph.compile().run(device)
        self.assertEqual(struct.unpack("12f", matrix.view.buffer.get_data()), (3, 0, 1, 3, 0, 3) * 2)
        self.assertEqual(struct.unpack("6f", result.view.buffer.get_data()), (-1, -2, -3, 2, -3, -1))

    def test_vertex_block_spring_energy(self):
        device = self._graphics_compute_device()
        state = tensor.Tensor(device, (2, 3), host_visible=True)
        state.view.buffer.set_data(0, array("f", [1, 2, 3, -2, 3, 1]))
        graph = tensor.StreamGraph(device)
        x = graph.input(state)
        extension = tensor.norm(x, axis=1) - 1
        derived = physics.local_block(0.5 * extension * extension, x)
        material = tensor.stack([tensor.full((2,), value) for value in (1, 100, 0)])
        analytic = physics.spring_block(-x, -x, material, .1)
        diff = tensor.Tensor(device, (2, 3, 3), host_visible=True)
        graph.output(derived.packed() - analytic.packed(), diff)
        graph.compile().run(device)
        for value in struct.unpack("18f", diff.view.buffer.get_data()):
            self.assertAlmostEqual(value, 0, places=5)

    def test_tensor_stream_fifo(self):
        device = self._graphics_compute_device()
        source = tensor.Tensor(device, (2,), host_visible=True)
        outputs = [tensor.Tensor(device, (2,), host_visible=True) for _ in range(4)]
        count = tensor.Tensor(device, (), dtype=hotfish.DType.uint32, host_visible=True)
        graph = tensor.StreamGraph(device)
        stream = graph.stream((2,), slots=2)
        x = graph.input(source.view)
        stream.write(x + 10)
        stream.write(x + 20)
        stream.write(x + 30, count=x[0].astype(hotfish.DType.uint32))
        first, second, third = stream.read(), stream.read(), stream.read()
        graph.output(first, outputs[0])
        graph.output(second, outputs[1])
        graph.output(third, outputs[2])
        graph.output(third.count, count)
        # This consumer still reads the first chunk after the third writer requested its slot.
        graph.output(first.items * 2, outputs[3])
        program = graph.compile()
        replay = graph.compile()
        del graph, stream, first, second, third
        for n in (0, 1, 7):
            source.view.buffer.set_data(0, struct.pack("=2f", n, 5))
            if n == 0:
                program.run(device)
            elif n == 1:
                replay.submit(device).wait()
            else:
                frame = device.draw_context()
                program.record(frame)
                frame.submit().wait()
            result = [struct.unpack("=2f", target.view.buffer.get_data()) for target in outputs]
            self.assertEqual(result[0], (n + 10, 15))
            self.assertEqual(result[1], (n + 20, 25))
            self.assertEqual(result[2][:min(n, 2)], (n + 30, 35)[:min(n, 2)])
            self.assertEqual(result[3], (2 * (n + 10), 30))
            self.assertEqual(struct.unpack("=I", count.view.buffer.get_data()), (min(n, 2),))

    def test_tensor_stream_reuse_and_alias(self):
        device = self._compute_device()
        state = tensor.Tensor(device, (1,), host_visible=True)
        result = tensor.Tensor(device, (1,), host_visible=True)
        condition = tensor.Tensor(device, (1,), host_visible=True)

        def build():
            graph = tensor.StreamGraph(device)
            stream = graph.stream((1,), slots=1)
            x = graph.input(state)
            bias = tensor.Tensor(device, (1,), host_visible=True)
            bias.view.buffer.set_data(0, struct.pack("=f", 1))
            stream.write(x + graph.input(bias))
            first = stream.read()
            stream.write(first + 3, count=first.count)
            second = stream.read()
            graph.output(x + 10, state.view)
            graph.output(second + x, result.view)
            return graph.compile()

        once = tensor.Sequence()
        once.append_if(condition.view, build())
        for enabled, expected_state, expected_result in ((0, 2, -1), (1, 22, 38)):
            state.view.buffer.set_data(0, struct.pack("=f", 2))
            result.view.buffer.set_data(0, struct.pack("=f", -1))
            condition.view.buffer.set_data(0, struct.pack("=f", enabled))
            once.run(device, repetitions=2)
            self.assertEqual(struct.unpack("=f", state.view.buffer.get_data()), (expected_state,))
            self.assertEqual(struct.unpack("=f", result.view.buffer.get_data()), (expected_result,))
        pending = [once.submit(device) for _ in range(2)]
        pending[-1].wait()
        self.assertEqual(struct.unpack("=f", result.view.buffer.get_data()), (78,))

    def test_tensor_stream_snapshot_before_overlapping_write(self):
        device = self._compute_device()
        state = tensor.Tensor(device, (128,), host_visible=True)
        result = tensor.Tensor(device, (128,), host_visible=True)
        graph = tensor.StreamGraph(device)
        first = graph.stream((128,), slots=1)
        relay = graph.stream((128,), slots=1)
        x = graph.input(state)
        first.write(x * 2)
        relay.write(first.read() + 1)
        # Overwrite just the second half before reading the relayed snapshot.
        tail = tensor.TensorView(state.view.buffer, (64,), offset=256)
        graph.output(tensor.full((64,), 10), tail)
        graph.output(relay.read() + x, result)
        program = graph.compile()
        state.view.buffer.set_data(0, struct.pack("=128f", *range(128)))
        program.run(device)
        expected = tuple(2 * i + 1 + (i if i < 64 else 10) for i in range(128))
        self.assertEqual(struct.unpack("=128f", result.view.buffer.get_data()), expected)

    def test_tensor_stream_rounds_narrow_payloads(self):
        device = self._graphics_compute_device()
        source = tensor.Tensor(device, (2,), host_visible=True)
        output = tensor.Tensor(device, (2,), host_visible=True)
        for dtype, large in ((hotfish.DType.float16, 2048), (hotfish.DType.bfloat16, 256)):
            with self.subTest(dtype=dtype):
                graph = tensor.StreamGraph(device)
                stream = graph.stream((2,), slots=1, dtype=dtype)
                stream.write(graph.input(source).astype(dtype) + 1)
                graph.output(stream.read().items.astype(hotfish.DType.float32), output)
                sequence = graph.compile()
                source.view.buffer.set_data(0, struct.pack("=2f", large, 1))
                frame = device.draw_context()
                sequence.record(frame)
                frame.submit().wait()
                self.assertEqual(struct.unpack("=2f", output.view.buffer.get_data()), (large, 2))

    def test_tensor_stream_fusion_respects_device_limits(self):
        device = self._compute_device()
        shape = (2,) * 8
        source = tensor.Tensor(device, shape, host_visible=True)
        result = tensor.Tensor(device, shape, host_visible=True)
        graph = tensor.StreamGraph(device)
        stream = graph.stream(shape, slots=1)
        stream.write(graph.input(source))
        # Each distinct declaration needs eight strides in the fused shader's push constants.
        for _ in range(16):
            stream.write(stream.read().items + graph.input(source))
        graph.output(stream.read(), result)
        source.view.buffer.set_data(0, struct.pack("=256f", *range(256)))
        graph.compile().run(device)
        self.assertEqual(struct.unpack("=256f", result.view.buffer.get_data()), tuple(17 * i for i in range(256)))

    def test_tensor_stream_validation(self):
        device = self._compute_device()
        graph = tensor.StreamGraph(device)
        with self.assertRaises(ValueError):
            graph.stream((2,), slots=0)
        stream = graph.stream((2,), slots=1)
        x = tensor.full((2,), 1)
        for bad in (tensor.full((3,), 1), x.astype(hotfish.DType.int32)):
            with self.assertRaises(ValueError):
                stream.write(bad)
        for bad in (tensor.Expr(1.), tensor.full((1,), 1, dtype=hotfish.DType.uint32)):
            with self.assertRaises(ValueError):
                stream.write(x, count=bad)
        stream.write(x)
        with self.assertRaises(ValueError):
            graph.compile()
        first = stream.read()
        stream.write(x)
        second = stream.read()
        # The single program needs both generations of the same physical slot at once.
        graph.output(first + second, tensor.Tensor(device, (2,)))
        with self.assertRaises(ValueError):
            graph.compile()
        other = tensor.StreamGraph(device)
        destination = tensor.Tensor(device, (2,))
        with self.assertRaises(ValueError):
            other.output(first, destination)
            other.compile()

    def test_tensor_torch_dynamic_and_half(self):
        torch = self._torch()
        device = self._compute_device()
        points = tensor.input("points", ("n", 3))
        weights = tensor.input("weights", (3,))
        energy = tensor.sum(tensor.exp(points * weights), axis=1)
        function = tensor.as_torch(device, [points, weights], [energy])
        for rows in (2, 5, 2):
            p = torch.rand(rows, 3, requires_grad=True)
            w = torch.rand(3, requires_grad=True)
            actual = function(p, w)
            expected = torch.exp(p * w).sum(1)
            torch.testing.assert_close(actual, expected)
            seed = torch.rand(rows)
            for got, want in zip(torch.autograd.grad(actual, (p, w), seed),
                                 torch.autograd.grad(expected, (p, w), seed)):
                torch.testing.assert_close(got, want)
        half = tensor.input("half", (4,), dtype=hotfish.DType.float16)
        square = tensor.as_torch(device, [half], [half * half])
        h = torch.tensor([.5, -1.25, 3, 7], dtype=torch.float16, requires_grad=True)
        result = square(h)
        self.assertEqual(result.dtype, torch.float16)
        torch.testing.assert_close(result, h.detach() * h.detach())
        (gradient,) = torch.autograd.grad(result.sum(), h)
        self.assertEqual(gradient.dtype, torch.float16)
        torch.testing.assert_close(gradient, 2 * h.detach())

    def test_tensor_torch_memory_pool(self):
        torch = self._torch()
        if not torch.cuda.is_available() or not hasattr(torch.cuda, "MemPool"):
            self._skip_optional("PyTorch CUDA memory pools are unavailable")
        device = self._compute_device()
        index = device.cuda_sharing.device_index
        if index is None:
            self._skip_optional(device.cuda_sharing.unavailable_reason)
        gpu = torch.device("cuda", index)
        pool = tensor.cuda_memory_pool()
        producer = torch.cuda.Stream(device=gpu)
        consumer = torch.cuda.Stream(device=gpu)
        with torch.cuda.stream(producer), torch.cuda.use_mem_pool(pool, device=gpu):
            # Start at an aligned, nonzero offset inside a pooled allocation.
            source = torch.empty(262, device=gpu)[256:].reshape(2, 3)
            target = torch.empty((3, 2), device=gpu)
            counts = torch.empty(3, dtype=torch.int32, device=gpu)
            pattern = torch.arange(6, dtype=torch.float32, device=gpu).reshape(2, 3)
        src = tensor.from_torch(device, source.t())
        self.assertGreater(src.offset, 0)
        dst = tensor.from_torch(device, target)
        sums = tensor.from_torch(device, counts)
        x = tensor.input("x", (3, 2))
        program = tensor.compile(device, [x], [x * 2 + 1, tensor.cast(tensor.sum(x, axis=1), hotfish.DType.int32)])
        results = []
        for step in range(4):
            with torch.cuda.stream(producer), src.external_access(stream=producer.cuda_stream) as access:
                alias = torch.from_dlpack(access)
                self.assertEqual(alias.data_ptr(), source.data_ptr())
                self.assertEqual(alias.stride(), source.t().stride())
                source.copy_(pattern + step)
                if step == 0:
                    with self.assertRaisesRegex(RuntimeError, "external tensor access"):
                        program.submit(device, [src], [dst, sums])
            program.submit(device, [src], [dst, sums])
            with torch.cuda.stream(consumer), dst.external_access(stream=consumer.cuda_stream), \
                    sums.external_access(stream=consumer.cuda_stream):
                results.append((target.clone(), counts.clone()))
        consumer.synchronize()
        for step, (actual, totals) in enumerate(results):
            expected = torch.arange(6, dtype=torch.float32).reshape(2, 3) + step
            torch.testing.assert_close(actual.cpu(), expected.t() * 2 + 1)
            torch.testing.assert_close(totals.cpu(), expected.sum(0).to(torch.int32))
        with self.assertRaisesRegex(ValueError, "cuda_memory_pool"):
            tensor.from_torch(device, torch.zeros(3, device=gpu))
        with self.assertRaisesRegex(ValueError, "float64"):
            tensor.from_torch(device, source.double())
        del program, source, target, counts


    def _graphics_compute_device(self):
        with patch.dict(os.environ):
            os.environ.pop("DISPLAY", None)
            os.environ.pop("WAYLAND_DISPLAY", None)
            try:
                return direct.Device(graphics=True, validation=True)
            except RuntimeError as error:
                if str(error) == "no Vulkan graphics and compute device found":
                    self.skipTest(str(error))
                raise

    def test_joint_collision_exclusions(self):
        np = self._numpy()

        device = self._graphics_compute_device()
        model = physics.Model(gravity=(0, 0, 0))
        a = model.add_rigid(physics.Sphere(.1), mass=1)
        b = model.add_rigid(physics.Sphere(.1), mass=1, position=(.19, 0, 0))
        xyz = np.array([[[0, 0, 0]], [[.19, 0, 0]]], dtype=np.float32)
        origin = tensor.input("origin", xyz.shape)
        q = tensor.constant(np.array([[[0, 0, 0, 1]]] * 2, dtype=np.float32))
        zero = tensor.constant(np.zeros_like(xyz))
        outputs = []
        for parent, child, collide in ((b, a, True), (a, b, False), (b, a, True)):
            model.add_joint(physics.JointType.FIXED, parent, child, anchor=(0, 0, 0),
                            settings=physics.JointSettings(stiffness=0, angular_stiffness=0, damping=0,
                                                           angular_damping=0, collide_connected=collide))
            world = model.compile(device)
            world.step(.001)
            stats = np.frombuffer(world.collision_stats_tensor.view.buffer.get_data(), dtype=np.uint32)
            self.assertEqual(stats[1], 1 if not outputs else 0)
            outputs.append(model.rigid_step(origin, q, zero, zero, None, .001)[2])

        program = tensor.compile(device, [origin], outputs)
        allowed, blocked, still_blocked = run_program(device, program, [xyz], outputs)
        self.assertGreater(allowed[1, 0, 0], 0)
        np.testing.assert_array_equal(blocked, np.zeros_like(xyz))
        np.testing.assert_array_equal(still_blocked, blocked)

    def test_attachment_response_and_triangle_witness(self):
        np = self._numpy()

        device = self._graphics_compute_device()
        model = physics.Model(gravity=(0, 0, 0))
        triangle = geom.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
        anchor = model.add_static(physics.Sphere(.05), position=(.2, .5, -.02))
        material = physics.ElasticMaterial(density=600)
        model.add_shell(triangle, material, thickness=.01, pose=physics.Pose((3, 0, 0)))
        shell = model.add_shell(triangle, material, thickness=.01)
        dt = .01
        # The sphere intersects the triangle between the differentiable solver's four samples.
        world = model.compile(device)
        world.step(dt)
        stats = np.frombuffer(world.collision_stats_tensor.view.buffer.get_data(), dtype=np.uint32)
        self.assertEqual(stats[1], 1)

        rigid = np.array([[[.2, .5, -.02]]], dtype=np.float32)
        rest = np.asarray(model.deformable_rest_positions, dtype=np.float32)[:, None, :]
        v = tensor.input("velocities", rest.shape)
        state = (tensor.constant(rigid), tensor.constant(np.array([[[0, 0, 0, 1]]], dtype=np.float32)),
                 tensor.constant(0 * rigid), tensor.constant(0 * rigid), tensor.constant(rest), v)
        free = model.coupled_step(state, None, dt)[5]
        # Each triangle vertex has unit mass. Both anchors are one metre ahead along X.
        for index, (stiffness, damping) in enumerate(((3, 2), (9, 0))):
            target = (index + .8, -.5, .02)
            model.attach_vertex(shell, index, anchor, target,
                                settings=physics.AttachmentSettings(stiffness=stiffness, damping=damping))
        with self.assertRaisesRegex(ValueError, "attachment stiffness"):
            model.attach_vertex(shell, 0, anchor, (0, 0, 0), settings=physics.AttachmentSettings(damping=-1))
        outputs = [free] + [model.coupled_step(state, None, dt, contact=contact)[5] for contact in (
            physics.RigidContactSettings(), physics.RigidContactSettings(stiffness=1200, damping=7))]
        program = tensor.compile(device, [v], outputs)
        velocities = np.zeros_like(rest)
        velocities[:, :, 0] = .5
        unbound, normal, retuned = run_program(device, program, [velocities], outputs)
        np.testing.assert_allclose(unbound, velocities, atol=1e-6)
        expected = velocities.copy()
        expected[3, 0, 0] += dt * (3 - 2 * .5)
        expected[4, 0, 0] += dt * 9
        np.testing.assert_allclose(normal, expected, atol=1e-6)
        np.testing.assert_array_equal(normal, retuned)

    def test_urdf_frames_and_motor(self):
        description = b"""<robot name="slide">
            <link name="tool">
                <collision>
                    <origin xyz=".1 0 0" rpy="0 0 -1.57079632679"/>
                    <geometry><sphere radius=".08"/></geometry>
                </collision>
                <inertial>
                    <origin xyz=".04 0 0" rpy=".2 .3 .4"/>
                    <mass value="1"/>
                    <inertia ixx=".03" iyy=".04" izz=".05" ixy=".002" ixz="0" iyz="0"/>
                </inertial>
            </link>
            <link name="world"/>
            <link name="base">
                <collision>
                    <origin xyz="0 1 0"/>
                    <geometry><cylinder radius=".1" length=".2"/></geometry>
                </collision>
            </link>
            <joint name="slide" type="prismatic">
                <parent link="base"/><child link="tool"/>
                <origin xyz=".3 0 .4" rpy="0 0 1.57079632679"/>
                <limit lower="0" upper=".4" effort="1" velocity="1"/>
            </joint>
            <joint name="mount" type="fixed">
                <parent link="world"/><child link="base"/>
                <origin xyz="1 0 0" rpy="0 0 1.57079632679"/>
            </joint>
        </robot>"""
        root_pose = physics.Pose((1, 2, 3), (0, 0, sin(pi / 4), cos(pi / 4)))
        robot = physics.load_urdf(io.BytesIO(description), base_pose=root_pose, gravity=(0, 0, 0))
        self.assertEqual(robot.root_link, "base")
        self.assertEqual(robot.motors, {"slide": 0})
        self.assertEqual(set(robot.joints), {"slide"})
        poses = robot.model.rigid_rest_poses
        for name, expected in (("base", (1, 2, 3)), ("tool", (.7, 2.9, 3.4))):
            pose = poses[int(robot.links[name])]
            for actual, wanted in zip(pose.position, expected):
                self.assertAlmostEqual(actual, wanted, places=5)
            self.assertAlmostEqual(abs(pose.orientation[2]), 1, places=5)

        device = self._compute_device()
        world = robot.model.compile(device)
        world.set_motor_commands([1])
        for _ in range(36):
            world.step(1 / 240)
        coordinate = world.joint_state(robot.joints["slide"])
        position, velocity = struct.unpack("=2f", coordinate.buffer.get_data(coordinate.offset, coordinate.byte_size))
        self.assertGreater(position, 0.005)
        self.assertGreater(velocity, 0)

        with self.assertRaisesRegex(ValueError, "unsupported collision geometry"):
            physics.load_urdf(io.BytesIO(description.replace(b'<sphere radius=".08"/>', b'<mesh filename="a.stl"/>')))
        with self.assertRaisesRegex(ValueError, "more than one parent"):
            duplicate_parent = description.replace(b"</robot>", b"""<joint name="duplicate" type="fixed">
                <parent link="world"/><child link="tool"/></joint></robot>""")
            physics.load_urdf(io.BytesIO(duplicate_parent))

    def test_import_urdf_into_existing_model(self):
        model = physics.Model(gravity=(0, 0, 0))
        model.add_static(physics.Plane(), position=(0, 0, -2))
        path = ASSETS / "robot_camera.urdf"
        left = physics.import_urdf(model, path, base_pose=physics.Pose((-2, 0, 0)))
        invalid = path.read_bytes().replace(b'upper="1.4"', b'upper="4"')
        with self.assertRaisesRegex(ValueError, "hinge limits"):
            physics.import_urdf(model, io.BytesIO(invalid))
        right = physics.import_urdf(model, path, base_pose=physics.Pose((2, 0, 0)))
        self.assertIs(right.model, model)
        self.assertEqual((int(left.links["base"]), int(right.links["base"])), (1, 4))
        self.assertEqual((left.motors["shoulder"], right.motors["shoulder"]), (0, 1))
        self.assertEqual((int(left.joints["shoulder"]), int(right.joints["shoulder"])), (0, 2))
        self.assertEqual([binding.body for binding in right.meshes], list(right.links.values()))
        self.assertEqual(len(model.rigid_rest_poses), 7)
        device = self._compute_device()
        world = model.compile(device)
        world.set_motor_commands([1, -1])
        for _ in range(12):
            world.step(1 / 240)

        def angle(robot):
            view = world.joint_state(robot.joints["shoulder"])
            return struct.unpack("=2f", view.buffer.get_data(view.offset, view.byte_size))[0]

        self.assertGreater(angle(left), 0.001)
        self.assertLess(angle(right), -0.001)

    def test_pose_camera_from_replayed_poses(self):
        device = self._graphics_compute_device()
        poses = tensor.Tensor(device, (1, 1, 7), host_visible=True)
        mesh = geom.PolygonMesh.cuboid(.4, .4, .4).to_triangle_mesh()
        camera = physics.PoseCamera(device, poses.view, [physics.BodyMesh(0, mesh, "cube")],
                                    width=21, height=21, host_visible=True)
        camera.set_view(0, (0, -2, 0), (0, 0, 0))

        def center_pixel(x):
            poses.view.buffer.set_data(0, struct.pack("=7f", x, 0, 0, 0, 0, 0, 1))
            with direct.DrawScope(device) as frame:
                pixels = camera.record(frame)
                frame.submit().wait()
            return struct.unpack("=4f", pixels.view.buffer.get_data((10 * 21 + 10) * 16, 16))

        label, depth, _, valid = center_pixel(0)
        self.assertEqual((label, valid), (camera.labels["cube"], 1))
        self.assertAlmostEqual(depth, 1.8, places=5)
        self.assertEqual(center_pixel(2), (0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "outside the pose tensor"):
            physics.PoseCamera(device, poses.view, [physics.BodyMesh(1, mesh, "cube")])

    def test_robot_camera_batch(self):
        device = self._graphics_compute_device()
        robot = physics.load_urdf(ASSETS / "robot_camera.urdf", gravity=(0, 0, 0))
        world = robot.model.compile(device, batch_size=2)
        camera = physics.RobotCamera(device, robot, world, width=81, height=61, host_visible=True)
        self.assertEqual(camera.labels, {"base": 1, "arm": 2, "tip": 3})
        camera.set_view(0, (0, -3, .55), (0, 0, .55))
        camera.set_view(1, (0, -4, .55), (0, 0, .55))
        commands = tensor.Tensor(device, (2, 1), host_visible=True)
        commands.view.buffer.set_data(0, struct.pack("=2f", -1, 1))

        def capture(advance=False):
            with direct.DrawScope(device) as frame:
                if advance:
                    world.record(frame, 1 / 12, substeps=20, commands=commands.view)
                pixels = camera.record(frame)
                frame.submit().wait()
            self.assertEqual(pixels.view.shape, [2, 61, 81, 4])
            values = list(struct.iter_unpack("=4f", pixels.view.buffer.get_data()))
            return values[:61 * 81], values[61 * 81:]

        for pixels, depth in zip(capture(), (2.92, 3.92)):
            self.assertEqual(pixels[0], (0, 0, 0, 0))
            label, distance, unused, valid = pixels[30 * 81 + 40]
            self.assertEqual((label, unused, valid), (2, 0, 1))
            self.assertAlmostEqual(distance, depth, places=5)
            self.assertEqual({pixel[0] for pixel in pixels}, {0, 1, 2, 3})

        camera.set_view(1, (0, -3, .55), (0, 0, .55))
        for _ in range(4):
            left, right = capture(advance=True)

        def tip_center(pixels):
            columns = [i % 81 for i, pixel in enumerate(pixels) if pixel[0] == camera.labels["tip"]]
            self.assertTrue(columns)
            return sum(columns) / len(columns)

        self.assertLess(tip_center(left) + 4, tip_center(right))

    def test_webcam_frame_upload(self):
        numpy = self._numpy()
        device = self._compute_device()
        frames = iter((numpy.array([[[64, 128, 255], [0, 32, 192]]], dtype=numpy.uint8),
                       numpy.zeros((1, 2, 3), dtype=numpy.uint8)))
        released = []

        def open_camera(device_index):
            self.assertEqual(device_index, 2)
            return SimpleNamespace(isOpened=lambda: True, read=lambda: (True, next(frames, None)),
                                   release=lambda: released.append(True))

        with patch.dict(sys.modules, {"cv2": SimpleNamespace(VideoCapture=open_camera)}):
            with pyscene.Webcam(device, 2, width=2, height=1) as camera:
                first = camera.read()
                second = camera.read()
                with self.assertRaisesRegex(RuntimeError, "could not read"):
                    camera.read()
            camera.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                camera.read()
        self.assertEqual(released, [True])
        self.assertEqual(first.view.shape, [1, 2, 3])
        pixels = struct.unpack("=6f", first.view.buffer.get_data())
        for actual, expected in zip(pixels, (255, 128, 64, 192, 32, 0)):
            self.assertAlmostEqual(actual, expected / 255)
        self.assertEqual(second.view.buffer.get_data(), bytes(24))

    def test_robot_camera_tracks_foreground(self):
        numpy = self._numpy()
        try:
            import cv2
        except ImportError:
            self._skip_optional("OpenCV is unavailable")
        with patch.object(sys, "path", [str(ASSETS), *sys.path]):
            from robot_camera import MovingShapeTracker

        tracker = MovingShapeTracker(cv2)
        background = numpy.full((240, 320, 3), 45, dtype=numpy.uint8)
        for _ in range(24):
            self.assertIsNone(tracker.update(background))
        for x in (72, 144, 235):
            frame = background.copy()
            cv2.circle(frame, (x, 120), 22, (198, 134, 80), -1)
            center, bounds = tracker.update(frame)
            self.assertAlmostEqual(center[0], x, delta=1)
            self.assertLess(bounds[0], x)
            self.assertGreater(bounds[2], x)
        self.assertIsNone(tracker.update(background))
        self.assertIsNone(tracker.update(numpy.full_like(background, 210)))
        tracker.recalibrate()
        self.assertIsNone(tracker.update(frame))

    def test_stream_vjp(self):
        device = self._graphics_compute_device()
        def vector(*values):
            v = tensor.Tensor(device, (2,), host_visible=True)
            v.view.buffer.set_data(0, array("f", values))
            return v

        x, y, gain = vector(1, 2), vector(0, 0), vector(2, 3)
        dx, dg, seed = vector(0, 0), vector(0, 0), vector(1, 2)
        graph = tensor.StreamGraph(device)
        initial = graph.snapshot(graph.input(x))
        with graph.repeat(3) as step:
            step.output(step.input(x) * step.input(gain), x)
        graph.output(graph.input(x) + initial, y)

        def read(v):
            return struct.unpack("2f", v.view.buffer.get_data())

        for interval in (None, 2):
            vjp = graph.compile_vjp([y], [x, gain], [seed], [dx, dg], checkpoint_interval=interval)
            for scale in (1, 2):
                x.view.buffer.set_data(0, array("f", [scale, 2*scale]))
                vjp.run(device)
                self.assertEqual(read(x), (8*scale, 54*scale))
                self.assertEqual(read(y), (9*scale, 56*scale))
                self.assertEqual(read(dx), (9, 56))
                self.assertEqual(read(dg), (12*scale, 108*scale))

        # A supplied VJP can use both versions of an overwritten output.
        body = tensor.StreamGraph(device)
        body.output(body.input(x) * body.input(x), x)
        def square_vjp(back, before, after, seeds):
            return [back.input(seeds[0]) * (back.input(before[0]) + tensor.sqrt(back.input(after[0])))]

        graph = tensor.StreamGraph(device)
        graph.stage(body.compile(), 2, inputs=[x], outputs=[x], vjp=square_vjp)
        x.view.buffer.set_data(0, array("f", [2, 3]))
        graph.compile_vjp([x], [x], [seed], [dx]).run(device)
        self.assertEqual(read(x), (16, 81))
        self.assertEqual(read(dx), (32, 216))
        graph.stage(body.compile())
        with self.assertRaisesRegex(ValueError, "no VJP"):
            graph.compile_vjp([x], [x], [seed], [dx])

    def test_stream_fixed_point_vjp(self):
        device = self._graphics_compute_device()
        x, p, seed, dx, dp = [tensor.Tensor(device, (2,), host_visible=True) for _ in range(5)]
        x.view.buffer.set_data(0, array("f", [1, 2]))
        p.view.buffer.set_data(0, array("f", [2, 3]))
        seed.view.buffer.set_data(0, array("f", [1, 2]))
        graph = tensor.StreamGraph(device)
        with graph.fixed_point([x], [p], iterations=20, adjoint_iterations=18) as step:
            step.output(.5 * step.input(x) + step.input(p), x)
        graph.compile_vjp([x], [x, p], [seed], [dx, dp]).run(device)
        # x* = 2p, independent of the initial guess.
        for v, expected in ((x, [4, 6]), (dx, [0, 0]), (dp, [2, 4])):
            for a, b in zip(struct.unpack("2f", v.view.buffer.get_data()), expected):
                self.assertAlmostEqual(a, b, delta=2e-5)

    def test_particle_neighbours(self):
        device = self._compute_device()
        # Coincident points are distinct particles. Include negative cells,
        # exact cutoff distances and isolated points in the same query.
        points = [(-1., 0, 0), (0., 0, 0), (0., 0, 0), (.75, .25, 0),
                  (1., 0, 0), (0., -.5, .25), (4., 3., -1.)]
        n = len(points)
        for capacity in (1, n):
            particles = physics.Particles(device, points, mass=1)
            collider = particles.index(1., query_radius=1.5, cache_capacity=capacity)
            graph = tensor.StreamGraph(device)
            query = collider.query(graph)
            pairs, overflow = query.read()
            status = tensor.Tensor(device, (), dtype=hotfish.uint32, host_visible=True)
            cached = tensor.Tensor(device, (n,), host_visible=True)
            graph.output(overflow, status)
            graph.output(tensor.sum(pairs.active, axis=1), cached)
            # A second reduction gathers the first one's result at both ends.
            degree = query.sum(lambda pair: 1.)
            response = query.sum(lambda pair, d: pair.delta * (d[pair.i] + d[pair.j])[:, :, None], degree)
            counts = tensor.Tensor(device, (n,), host_visible=True)
            vectors = tensor.Tensor(device, (n, 3), host_visible=True)
            graph.output(graph.input(degree), counts)
            graph.output(graph.input(response), vectors)
            run = graph.compile()
            for state in (points, [(3*i, 0, 0) for i in range(n)], points):
                particles.positions.view.buffer.set_data(0, array("f", chain.from_iterable(state)))
                run.run(device)
                neighbours = [[j for j, y in enumerate(state) if i != j and hypot(*(a-b for a, b in zip(x, y))) < 1]
                              for i, x in enumerate(state)]
                degrees = [len(row) for row in neighbours]
                truncated = struct.unpack("=I", status.view.buffer.get_data())[0]
                self.assertEqual(truncated, max(degrees) > capacity)
                if not truncated:
                    self.assertEqual(list(memoryview(cached.view.buffer.get_data()).cast("f")), degrees)
                expected = [sum((state[i][k] - state[j][k]) * (degrees[i] + degrees[j]) for j in row)
                            for i, row in enumerate(neighbours) for k in range(3)]
                self.assertEqual(list(memoryview(counts.view.buffer.get_data()).cast("f")), degrees)
                self.assertEqual(list(memoryview(vectors.view.buffer.get_data()).cast("f")), expected)

    def test_particle_overflow_tiles(self):
        # The final point falls in a partial tile and interacts with the
        # first two points. It must count exactly once in either direction.
        device = self._compute_device()
        points = [(2*i, 0, 0) for i in range(4096)] + [(.25, 0, 0)]
        particles = physics.Particles(device, points, mass=1)
        graph = tensor.StreamGraph(device)
        neighbours = particles.index(2.1, cache_capacity=1).query(graph)
        counts = tensor.Tensor(device, (len(points),), host_visible=True)
        graph.output(graph.input(neighbours.sum(lambda pair: 1.)), counts)
        graph.compile().run(device, 2)
        self.assertEqual(list(memoryview(counts.view.buffer.get_data()).cast("f")),
                         [2, 3] + [2]*4093 + [1, 2])

        # Differentiate the squared distances in the first row. Both
        # the first tile and the partial tile contribute to particle zero.
        graph = tensor.StreamGraph(device)
        pairs = particles.index(2.1, cache_capacity=1).query(graph)
        distances = pairs.sum(lambda pair: pair.squared_distance)
        seed = tensor.Tensor(device, (len(points),), host_visible=True)
        seed.view.buffer.set_data(0, array("f", [1.] + [0.]*(len(points)-1)))
        dx = tensor.Tensor(device, (len(points), 3), host_visible=True)
        graph.compile_vjp([distances], [particles.positions], [seed], [dx]).run(device)
        expected = [0.] * (3*len(points))
        expected[0], expected[3], expected[-3] = -4.5, 4., .5
        self.assertEqual(list(memoryview(dx.view.buffer.get_data()).cast("f")), expected)

    def test_particle_vjp(self):
        device = self._compute_device()
        initial = [(0, 0, 0), (.45, .04, 0), (1.7, 0, 0), (4, 0, 0)]
        points = physics.Particles(device, initial, mass=1, host_visible=True)
        x, v = points.positions, points.velocities
        gain = tensor.Tensor(device, (), host_visible=True)
        inputs = [x, v, gain]
        gradients = [tensor.Tensor(device, t.view.shape, host_visible=True) for t in inputs]
        seed = tensor.Tensor(device, x.view.shape, host_visible=True)
        weights = [sin(i+1) for i in range(12)]
        seed.view.buffer.set_data(0, array("f", weights))

        def response(pair, rho, velocity, k, drag):
            # Repeated inputs must accumulate both derivatives. The isolated
            # particle has only padding, where an unguarded gather gives 0/0.
            scale = k / (rho[pair.i] * rho[pair.j])
            return scale[:, :, None] * pair.delta - drag * pair.relative(velocity)

        def dot(t, factors):
            return sum(a*b for a, b in zip(memoryview(t.view.buffer.get_data()).cast("f"), factors))

        def evaluate(sequence, state, target=None, direction=None, h=0.):
            for t, data in zip(inputs, state):
                if t is target:
                    data = [a + h*b for a, b in zip(data, direction)]
                t.view.buffer.set_data(0, array("f", data))
            sequence.run(device)
            return dot(v, weights)

        # The third point moves into range during the rollout, triggering
        # overflow only in the narrow cache. Reuse the compiled reverse pass
        # with a second trajectory that stays entirely on the cached path.
        for capacity, interval in [(3, None), (1, None), (1, 3)]:
            index = points.index(1., query_radius=1.12, cache_capacity=capacity)
            graph = tensor.StreamGraph(device)
            with graph.repeat(3) as step:
                pairs = index.query(step)
                density = pairs.sum(lambda pair: (1 - pair.squared_distance)**2)
                rho = tensor.Tensor(device, (4,))
                step.output(1 + step.input(density), rho)
                force = pairs.sum(response, rho, v, gain, gain)
                points.integrate(step, step.input(force), .125)
            forward = graph.compile()
            reverse = graph.compile_vjp([v], inputs, [seed], gradients, checkpoint_interval=interval)
            for speed in (-3.5, 0.):
                state = [list(chain.from_iterable(initial)), [0.]*6 + [speed] + [0.]*5, [.3]]
                self.assertAlmostEqual(evaluate(reverse, state), evaluate(forward, state), delta=1e-5)
                for target, gradient, data in zip(inputs, gradients, state):
                    direction = [cos(i+1) for i in range(len(data))]
                    plus = evaluate(forward, state, target, direction, .001)
                    minus = evaluate(forward, state, target, direction, -.001)
                    self.assertAlmostEqual(dot(gradient, direction), (plus - minus) / .002, delta=5e-4)

    def test_particle_cache_motion(self):
        device = self._compute_device()
        particles = physics.Particles(device, [(0, 0, 0), (1.125, 0, 0)], mass=1)
        collider = particles.index(1., query_radius=1.5)
        graph = tensor.StreamGraph(device)
        distances = collider.query(graph).sum(lambda pair: pair.distance)
        seen = tensor.Tensor(device, (2,), host_visible=True)
        anchor = tensor.Tensor(device, (2, 3), host_visible=True)
        graph.output(graph.input(distances), seen)
        graph.output(graph.input(collider.reference), anchor)
        run = graph.compile()
        # Both points can move. Reuse candidates while rechecking exact
        # distances, rebuild at half the spare radius and after a large jump.
        for a, b, reference, result in ((0, 1.125, 0, 0), (.125, 1., 0, .875),
                                        (.25, 1., .25, .75), (4, 1., 4, 0), (1.5, 1., 1.5, .5)):
            particles.positions.view.buffer.set_data(0, array("f", [a, 0, 0, b, 0, 0]))
            run.run(device)
            for distance in struct.unpack("=2f", seen.view.buffer.get_data()):
                self.assertAlmostEqual(distance, result, delta=2e-7)
            self.assertEqual(struct.unpack_from("=f", anchor.view.buffer.get_data())[0], reference)

    def test_sparse_particle_loads(self):
        device = self._compute_device()
        model = physics.Model()
        model.add_rigid(physics.Sphere(.2), mass=1)
        model.add_rigid(physics.Box((.4,)*3), mass=2, position=(1,0,0))
        points = physics.Particles(device, [(0,.2,0), (1,.2,.02), (0,.204,.02), (2,0,0)],
                                   velocities=[(.1,.2,.3)]*3 + [(-10,0,0)], radius=.01, mass=.01)
        def evaluate(capacity):
            graph = tensor.StreamGraph(device)
            centers = tensor.Tensor(device, (2,1,3))
            centers.view.buffer.set_data(0, array("f", [0,0,0,1,0,0]))
            state = model.initial_state()._replace(origin=graph.input(centers))

            def law(h, speed):
                return (100*tensor.maximum(.01-h.gap, 0))[:, :, None]*h.normal - speed

            if capacity:
                query = physics.ParticleRigidQuery(graph, points, model, state, .01, capacity=capacity, dt=.1)
                ids, hit, overflow = query.read()
                self.assertEqual(tuple(ids.shape), (2, capacity))
                loads = query.couple(law, points.velocities)
                stats = tensor.Tensor(device, (2,), dtype=hotfish.uint32, host_visible=True)
                graph.output(graph.input(query.counts), stats)
            else:
                hit = model.particle_contacts(state, graph.input(points.positions), .01, radius=.01)
                loads = hit.couple(law(hit, graph.input(points.velocities)))
            outputs, seeds = [], []
            for field in loads:
                dest, seed = (tensor.Tensor(device, field.shape, host_visible=True) for _ in range(2))
                seed.view.buffer.set_data(0, array("f", (sin(i+1) for i in range(seed.view.byte_size//4))))
                graph.output(field, dest)
                outputs.append(dest)
                seeds.append(seed)
            inputs = [points.positions, points.velocities, centers]
            grads = [tensor.Tensor(device, t.view.shape, host_visible=True) for t in inputs]
            graph.compile_vjp(outputs, inputs, seeds, grads, checkpoint_interval=2).run(device)
            if capacity:
                # Includes the last particle's swept crossing, inactive at t=0.
                self.assertEqual(struct.unpack("=2I", stats.view.buffer.get_data()), (2,2))
            return [x for t in outputs + grads for x in memoryview(t.view.buffer.get_data()).cast("f")]

        dense = evaluate(None)
        for capacity in (3, 1):  # Padded cache and forced overflow.
            for a, b in zip(evaluate(capacity), dense, strict=True):
                self.assertAlmostEqual(a, b, delta=2e-5)

    def test_particle_rigid_reaction(self):
        device = self._compute_device()
        model = physics.Model(gravity=(0, 0, 0))
        props = physics.MassProperties(2, (1, 1, 1), center=(.25, 0, 0))
        model.add_rigid(physics.Sphere(1), mass_properties=props)
        particles = physics.Particles(device, [(1.25, 0, 0), (0, 2, 0)], mass=.5, radius=.125, host_visible=True)
        graph = tensor.StreamGraph(device)
        motion = tensor.Tensor(device, (2, 1, 1, 3))
        motion.view.buffer.set_data(0, array("f", [0, 1, 0, 0, 0, 2]))
        state = model.initial_state()._replace(linear_velocity=graph.input(motion)[0],
                                               angular_velocity=graph.input(motion)[1])
        contacts = model.particle_contacts(state, graph.input(particles.positions), .125, radius=particles.radius)
        # The first particle lies exactly on the threshold. The rotating point
        # at x=1 moves at 1 + 2*(1-.25) = 2.5. The other particle is out of range.
        loads = contacts.couple(contacts.normal + contacts.velocity - graph.input(particles.velocities))
        dt = .125
        following = model.rigid_step(*state, None, dt, forces=loads.forces, torques=loads.torques)
        linear, angular = (tensor.Tensor(device, (1, 1, 3), host_visible=True) for _ in range(2))
        graph.output(following[2], linear)
        graph.output(following[3], angular)
        particles.integrate(graph, loads.particles, dt)
        graph.compile().run(device)
        v = struct.unpack("=6f", particles.velocities.view.buffer.get_data())
        self.assertEqual(v[3:], (0, 0, 0))
        u = struct.unpack("=3f", linear.view.buffer.get_data())
        spin = struct.unpack("=3f", angular.view.buffer.get_data())
        for axis in range(3):
            self.assertAlmostEqual(v[axis], (.25, .625, 0)[axis], delta=5e-7)
            self.assertAlmostEqual(.5*v[axis] + 2*u[axis], (0, 2, 0)[axis], delta=5e-7)
            self.assertAlmostEqual(spin[axis], (0, 0, 2 - dt*.75*2.5)[axis], delta=5e-7)
        with self.assertRaises(ValueError):
            contacts.couple(loads.particles)
        with self.assertRaises(ValueError):
            model.step_state(state, None, dt, forces=loads.particles)
        with self.assertRaises(ValueError):
            model.particle_contacts(state, graph.input(particles.positions), -1)

    def test_particle_rigid_batches(self):
        device = self._compute_device()
        model = physics.Model()
        model.add_static(physics.Plane())
        turn = physics.Pose((0, 0, 1), (0, 0, sin(pi/4), cos(pi/4)))
        model.add_kinematic(physics.Box((2, 1, 1)), pose=turn)
        graph = tensor.StreamGraph(device)
        x = tensor.Tensor(device, (1, 2, 3))
        x.view.buffer.set_data(0, array("f", [0, 0, -.25, 0, 1.125, 1]))
        state = model.initial_state(2)
        contacts = model.particle_contacts(state, graph.input(x), .25)
        loads = contacts.couple(contacts.normal)
        result = model.step_state(state, None, .01, forces=loads.forces, torques=loads.torques)
        outputs = [loads.particles, loads.forces, loads.torques, result.linear_velocity, result.angular_velocity]
        buffers = [tensor.Tensor(device, e.shape, host_visible=True) for e in outputs]
        for e, dest in zip(outputs, buffers):
            graph.output(e, dest)
        graph.compile().run(device)
        expected = [[0, 0, 1, 0, 1, 0], [0, 0, -1, 0, 0, 0, 0, 0, 0, 0, -1, 0]] + [[0]*12]*3
        for dest, values in zip(buffers, expected):
            actual = memoryview(dest.view.buffer.get_data()).cast("f")
            self.assertEqual(len(actual), len(values))
            for a, b in zip(actual, values):
                self.assertAlmostEqual(a, b, places=5)

    def test_particle_coupling(self):
        device = self._compute_device()
        model = physics.Model(gravity=(0, 0, 0))
        model.add_rigid(physics.Sphere(.5), mass=1)
        particles = physics.Particles(device, [(0, 0, .605)], mass=1, radius=.1,
                                      velocities=[(0, 0, -1)], host_visible=True)
        system = physics.ParticleCoupling(particles, model, host_visible=True)
        graph = tensor.StreamGraph(device)
        contacts = system.contacts(graph, .01)
        loads = contacts.couple(10 * contacts.normal)
        system.step(graph, tensor.Expr(0.), .01, loads=loads)
        program = graph.compile()
        for _ in range(2):
            program.run(device)
            x, v = [struct.unpack("=3f", t.view.buffer.get_data()) for t in (particles.positions, particles.velocities)]
            rigid = struct.unpack("=13f", system.rigid.view.buffer.get_data())
            self.assertAlmostEqual(x[2], .6, places=6)
            self.assertAlmostEqual(v[2], -.45, places=6)
            self.assertAlmostEqual(v[2] + rigid[9], -1., places=6)
            self.assertAlmostEqual(rigid[2], .01*rigid[9], places=6)
            system.reset()

        # Run the same loads through the ordered forward World and read
        # back live state after the opaque dispatch in the same graph.
        particles.reset()
        coupled = physics.ParticleCoupling(particles, model, solver=physics.AVBD())
        graph = tensor.StreamGraph(device)
        contacts = coupled.contacts(graph, .01)
        coupled.step(graph, tensor.Expr(0.), .01, loads=contacts.couple(10 * contacts.normal))
        speed = tensor.Tensor(device, (1,1,3), host_visible=True)
        graph.output(coupled.state(graph).linear_velocity, speed)
        seq = graph.compile()
        for _ in range(2):
            seq.run(device)
            self.assertAlmostEqual(struct.unpack("=3f", speed.view.buffer.get_data())[2], -.55, places=5)
            self.assertAlmostEqual(struct.unpack("=3f", particles.velocities.view.buffer.get_data())[2], -.45, places=5)
            coupled.reset()

    def test_bowl_particle_density(self):
        with patch.object(sys, "path", [str(ASSETS), *sys.path]):
            from sph_bowl import Water

        base = Water()
        self.assertEqual((len(base.positions()), base.substeps, base.grid), (3461, 8, 65))
        for factor in (1.5, 2, 8):
            water = Water(factor)
            self.assertAlmostEqual(water.mass*factor, base.mass)
            self.assertAlmostEqual(water.h/water.spacing, 2.)
            self.assertAlmostEqual(water.substeps*water.dt, 1/60)
            self.assertLessEqual(water.dt/water.spacing, base.dt/base.spacing)
            self.assertGreater(water.grid, base.grid)
            # Smaller particles fit a little closer to the glass.
            self.assertAlmostEqual(len(water.positions())/(3461*factor), 1., delta=.08)
        for invalid in (0, -1, 9, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Water(invalid)

    def test_bowl_projection_matches_particle_solver(self):
        with patch.object(sys, "path", [str(ASSETS), *sys.path]):
            import sph_bowl as bowl

        device = self._compute_device()
        water = bowl.Water()
        mass = 2*water.mass
        model = physics.Model()
        for x in (0., .22):
            model.add_rigid(physics.Sphere(bowl.BALL_RADIUS), mass=mass, position=(x, 0, 0))
        # Two simultaneous impacts, one separating contact and one particle
        # pushed into the second ball by the first. Exercise a second lane pass.
        points = [(0., .10, 0.), (0., -.10, 0.), (.10, 0., 0.)] + [(0., 0., 1.)]*125 + [(0., 0., .10)]
        velocities = [(0., -1., 0.), (0., -2., 0.), (-1., 0., 0.)] + [(0., 0., 0.)]*125 + [(0., 0., -2.)]
        fluid = physics.Particles(device, points, mass=water.mass, radius=.5*water.spacing,
                                  velocities=velocities, host_visible=True)
        system = physics.ParticleCoupling(fluid, model)
        system.rigid.view.buffer.set_data(7*4, array("f", [.25, 0, 0, 0, 0, 1]))
        graph = tensor.StreamGraph(device)
        response = model.resolve_particles(system.state(graph), graph.input(fluid.positions),
                                           graph.input(fluid.velocities), water.dt, mass=fluid.mass, radius=fluid.radius)
        loads = tensor.Tensor(device, (1, 2, 6), host_visible=True)
        loads.view.buffer.set_data(0, array("f", [1])*12)
        reference = tensor.concat([response.forces, response.torques], axis=2) + 1.
        outputs = (response.positions, response.velocities, reference)
        expected = [tensor.Tensor(device, e.shape, host_visible=True) for e in outputs]
        for expr, dest in zip(outputs, expected):
            graph.output(expr, dest)
        graph.stage(bowl.project_balls(graph, fluid, system.rigid, loads, mass, water.dt))
        graph.compile().run(device)
        for actual, target in zip((fluid.positions, fluid.velocities, loads), expected):
            got, want = [memoryview(t.view.buffer.get_data()).cast("f") for t in (actual, target)]
            for a, b in zip(got, want, strict=True):
                self.assertAlmostEqual(a, b, places=5)

    def test_world_graph_loads(self):
        device = self._compute_device()
        model = physics.Model(gravity=(0,0,0))
        model.add_rigid(physics.Sphere(.5), mass_properties=physics.MassProperties(2, (1,1,1)))
        world = model.compile(device, batch_size=2)
        loads = tensor.Tensor(device, (2,1,6))
        loads.view.buffer.set_data(0, array("f", [2,0,0, 0,1,0, -2,0,0, 0,-1,0]))
        seq = tensor.Sequence()
        world.append_step(seq, .01, loads=loads.view)
        graph = tensor.StreamGraph(device)
        graph.stage(seq)
        state = world.graph_state(graph)
        out = tensor.Tensor(device, (1,2,6), host_visible=True)
        graph.output(tensor.concat([state.linear_velocity, state.angular_velocity], axis=2), out)
        graph.compile().run(device)
        for got, expected in zip(struct.unpack("=12f", out.view.buffer.get_data()),
                                 (.01,0,0, 0,.01,0, -.01,0,0, 0,-.01,0)):
            self.assertAlmostEqual(got, expected, places=5)
        with self.assertRaises(ValueError):
            world.step(.01, loads=out.view)

    def test_particle_step_gradient(self):
        device = self._compute_device()
        model = physics.Model(gravity=(0, 0, 0))
        model.add_rigid(physics.Sphere(.5), mass=1)
        particles = physics.Particles(device, [(0, 0, .605)], mass=1, radius=.1,
                                      velocities=[(0, 0, -1)], host_visible=True)
        graph = tensor.StreamGraph(device)
        _, _, state = physics.particle_step(model, model.initial_state(), graph.input(particles.positions),
                                            graph.input(particles.velocities), tensor.Expr(0.), .01, mass=1, radius=.1)
        out = tensor.Tensor(device, (1,1,3), host_visible=True)
        graph.output(state.linear_velocity, out)
        seed = tensor.Tensor(device, out.view.shape)
        seed.view.buffer.set_data(0, array("f", [0,0,1]))
        gradient = tensor.Tensor(device, (1,3), host_visible=True)
        graph.compile_vjp([out], [particles.velocities], [seed], [gradient]).run(device)
        self.assertAlmostEqual(struct.unpack("=3f", gradient.view.buffer.get_data())[2], .5, places=5)

    def test_particle_boundary_response(self):
        device = self._compute_device()
        graph = tensor.StreamGraph(device)
        model = physics.Model()
        model.add_kinematic(physics.Plane())
        def data(values):
            t = tensor.Tensor(device, (1, 2, 3))
            t.view.buffer.set_data(0, array("f", values))
            return graph.input(t)
        state = model.initial_state(2)._replace(linear_velocity=data([0,0,1, 0,0,0]))
        x, v = data([0,0,.105, 0,0,.105]), data([2,0,-1, 2,0,-1])
        hit = model.resolve_particles(state, x, v, .01, mass=1, radius=.1, friction=.25, restitution=.5)
        out = tensor.Tensor(device, (1, 2, 6), host_visible=True)
        graph.output(tensor.concat([hit.positions, hit.velocities], axis=2), out)
        graph.compile().run(device)
        for a, b in zip(struct.unpack("=12f", out.view.buffer.get_data()),
                        (0,0,.11, 1.25,0,2, 0,0,.105, 2,0,-1)):
            self.assertAlmostEqual(a, b, places=6)
        for options in (dict(friction=-1), dict(restitution=1.5), dict(sweep_steps=0)):
            with self.assertRaises(ValueError):
                model.resolve_particles(state, x, v, .01, mass=1, **options)

        # A particle crosses the entire slab in a single integration step.
        model = physics.Model()
        model.add_static(physics.Box((2, 2, .04)))
        particles = physics.Particles(device, [(0,0,.3)], mass=1, radius=.1,
                                      velocities=[(0,0,-60)], host_visible=True)
        coupling = physics.ParticleCoupling(particles, model)
        graph = tensor.StreamGraph(device)
        coupling.step(graph, tensor.Expr(0.), .01, sweep_steps=4)
        graph.compile().run(device)
        self.assertAlmostEqual(struct.unpack("=3f", particles.positions.view.buffer.get_data())[2], .12, places=6)
        self.assertEqual(struct.unpack("=3f", particles.velocities.view.buffer.get_data())[2], 0)

    def test_rigid_sweep(self):
        device = self._compute_device()
        grid = geom.SignedDistanceField.from_mesh(geom.PolygonMesh.cuboid(1, 1, .04), .02, padding=.1)
        for collider in (physics.SDFCollider(grid), physics.Box((1, 1, .04))):
            model = physics.Model(gravity=(0,0,0))
            model.add_static(collider)
            body = model.add_rigid(physics.Sphere(.05), mass=1)
            # Force the tree broad phase. Neither endpoint overlaps the wall.
            for i in range(15):
                model.add_static(physics.Sphere(.1), position=(3+i,0,0))
            world = model.compile(device, physics.AVBD(continuous=True), contact_report=True)
            world.set_rigid_state(body, physics.Pose((0,0,.4)), (0,0,-80))
            world.step(.01)
            hit, = world.contact_report()
            self.assertAlmostEqual(hit.impact_fraction, (.4 - .07) / .8, places=5)
            pose = world.pose(body)
            x, y, z = struct.unpack("=3f", pose.buffer.get_data(pose.offset, 12))
            self.assertAlmostEqual(z, .07, places=4)
            self.assertLess(hypot(x,y), 1e-5)
            velocity = world.rigid_velocity(body)
            speed = struct.unpack("=3f", velocity.buffer.get_data(velocity.offset, 12))[2]
            self.assertAlmostEqual(speed, 0, delta=1e-4)
            force = struct.unpack_from("=6f", world.contact_force_tensor.view.buffer.get_data())
            self.assertAlmostEqual(force[5] * .01, 80, delta=.01)
            self.assertAlmostEqual(force[2], -force[5], delta=.01)
            world.set_rigid_state(body, physics.Pose((0,0,.4)), (0,0,-80))
            world.step(.01, substeps=128)
            self.assertAlmostEqual(struct.unpack("=3f", pose.buffer.get_data(pose.offset, 12))[2], z, delta=1e-5)
            self.assertAlmostEqual(struct.unpack("=3f", velocity.buffer.get_data(velocity.offset, 12))[2],
                                   speed, delta=.001)

    def test_rigid_tree_and_plane_contacts(self):
        device = self._compute_device()
        model = physics.Model(gravity=(0, 0, 0))
        a = model.add_rigid(physics.Sphere(.5), mass=1, position=(0, 0, .49))
        floor = model.add_static(physics.Plane())
        b = model.add_rigid(physics.Sphere(.5), mass=1, position=(.99, 0, .49))
        # Sixteen finite bodies enable the tree. The plane sits between the
        # two spheres in body order, so both directions of the scan matter.
        for i in range(14):
            model.add_static(physics.Sphere(.5), position=(3 + 2*i, 0, 2))
        for batch in (1, 2):
            for broad in (True, False):
                with self.subTest(batch=batch, broad_phase=broad):
                    world = model.compile(device, physics.AVBD(broad_phase=broad),
                                          batch_size=batch, contact_report=True)
                    world.step(.001)
                    pairs = [{c.body_a, c.body_b} for c in world.contact_report()]
                    self.assertCountEqual(pairs, [{a, b}, {a, floor}, {b, floor}])

    def test_swept_momentum(self):
        device = self._compute_device()
        model = physics.Model(gravity=(0,0,0))
        a = model.add_rigid(physics.Sphere(.1), mass=1)
        b = model.add_rigid(physics.Sphere(.1), mass=3)
        world = model.compile(device, physics.AVBD(continuous=True), batch_size=2, contact_report=True)
        for instance, direction in enumerate((1, -1)):
            world.set_rigid_state(a, physics.Pose((-.4 * direction,0,0)), (80 * direction,0,0), instance=instance)
            world.set_rigid_state(b, physics.Pose((0,0,0)), instance=instance)
        world.step(.01)
        for instance, direction in enumerate((1, -1)):
            hit, = world.contact_report(instance)
            self.assertAlmostEqual(hit.impact_fraction, .25, places=5)
            speeds = []
            for body in (a, b):
                v = world.rigid_velocity(body, instance)
                speeds.append(struct.unpack("=f", v.buffer.get_data(v.offset, 4))[0])
            self.assertAlmostEqual(*speeds, delta=.001)
            # Allow 1% momentum error from the eight alternating pose sweeps.
            self.assertAlmostEqual(speeds[0] + 3 * speeds[1], 80 * direction, delta=.8)

    def test_rigid_contact_history(self):
        device = self._compute_device()
        model = physics.Model()
        model.add_static(physics.Plane())
        body = model.add_rigid(physics.Sphere(.5), mass=1, position=(0,0,.5))
        for batch in (1, 2):
            errors = []
            for warm in (False, True):
                world = model.compile(device, physics.AVBD(iterations=1, warm_start=warm), batch_size=batch)
                def height():
                    view = world.pose(body)
                    return struct.unpack("=3f", view.buffer.get_data(view.offset, 12))[2]
                world.step(.01)
                initial = height()
                world.step(.01)
                errors.append(abs(height()-.5))
                world.reset()
                world.step(.01)
                self.assertEqual(height(), initial)
                world.set_rigid_state(body, physics.Pose((0,0,.5)))
                world.step(.01)
                self.assertEqual(height(), initial)
            self.assertLess(errors[1], errors[0])

    def test_sdf_surface_sampling(self):
        # A hollow shell has two surfaces, and a separate solid in its cavity
        # contributes a third. No outer support direction reaches either inside one.
        axis = [i/16 for i in range(-12, 13)]
        def distance(x, y, z):
            r = hypot(x, y, z)
            return min(r - .11, max(.43 - r, r - .57))

        field = geom.SignedDistanceField((-.75,)*3, (25,)*3, 1/16, array("f", (
            distance(x, y, z) for z in axis for y in axis for x in axis)))
        counts = []
        for spacing in (1/8, None, 1/32):
            collider = physics.SDFCollider(field, sample_spacing=spacing)
            points = collider.surface_samples()
            self.assertEqual(collider.sample_spacing, spacing or field.voxel_size)
            self.assertEqual(len(points), collider.sample_count)
            counts.append(len(points))
            self.assertLess(max(abs(field.sample(p)[0]) for p in points), 1e-6)
            for radius in (.11, .43, .57):
                self.assertTrue(any(abs(hypot(*p) - radius) < .01 for p in points))
        self.assertLess(counts[0], counts[1])
        self.assertGreater(counts[1], 26)
        self.assertLess(counts[1], counts[2])
        for bad in (0, -.1, 1e-12, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                physics.SDFCollider(field, sample_spacing=bad)

    def test_sdf_recessed_contact(self):
        # A post inside a cup hits the middle of a plate. The cup's bounds
        # and all the plate's corners, edge centres and face centres miss.
        def distance(x, y, z):
            cup = max(abs(x)-.625, abs(y)-.625, abs(z)-.375, min(.5-abs(x), .5-abs(y), .25+z))
            post = max(abs(x-.125)-.075, abs(y-.125)-.075, z-.125, -.30-z)
            return min(cup, post)

        axis = [i/16 for i in range(-12, 13)]
        field = geom.SignedDistanceField((-.75,)*3, (25,)*3, 1/16, array("f", (
            distance(x, y, z) for z in axis for y in axis for x in axis)))
        device = self._compute_device()
        mesh = geom.PolygonMesh.cuboid(.75, .75, .125)
        mass = physics.MassProperties.from_mesh(mesh, 1.)
        grid = geom.SignedDistanceField.from_mesh(mesh, 1/16, padding=.125)
        for collider in (physics.Box((.75, .75, .125)), physics.SDFCollider(grid)):
            model = physics.Model(gravity=(0, 0, 0))
            cup = model.add_static(physics.SDFCollider(field))
            plate = model.add_rigid(collider, mass_properties=mass, position=(0, 0, .175))
            world = model.compile(device, contact_report=True)
            world.step(.001)
            contacts = world.contact_report()
            self.assertGreater(len(contacts), 0)
            reference = model.compile(device, physics.AVBD(broad_phase=False), contact_report=True)
            reference.step(.001)
            self.assertEqual([(c.point_a, c.point_b) for c in contacts],
                             [(c.point_a, c.point_b) for c in reference.contact_report()])
            for c in contacts:
                self.assertEqual({c.body_a, c.body_b}, {cup, plate})
                x, y, z = c.point_a if c.body_a == cup else c.point_b
                self.assertLessEqual(max(abs(x-.125), abs(y-.125)), .076)
                self.assertGreater(z, .11)

            graph = tensor.StreamGraph(device)
            state = model.step_state(model.initial_state(), None, .001)
            out = tensor.Tensor(device, (2, 1, 3), host_visible=True)
            graph.output(state.linear_velocity, out)
            graph.compile().run(device)
            self.assertGreater(struct.unpack("=6f", out.view.buffer.get_data())[5], .05)

    def test_sdf_contact_resolution(self):
        device = self._compute_device()
        box = geom.PolygonMesh.cuboid()
        field = geom.SignedDistanceField.from_mesh(box, .125, padding=.125)
        mass = physics.MassProperties.from_mesh(box, 1.)
        graph = tensor.StreamGraph(device)
        results = []
        for spacing in (.25, .125, .0625):
            model = physics.Model(gravity=(0, 0, 0))
            floor = model.add_static(physics.Plane())
            model.add_rigid(physics.SDFCollider(field, sample_spacing=spacing),
                            mass_properties=mass, position=(0, 0, .49))
            state = model.step_state(model.initial_state(), None, .001)
            results.append(state.linear_velocity[1, 0, 2])
        # A flat contact should retain its stiffness under refinement.
        out = tensor.Tensor(device, (3,), host_visible=True)
        graph.output(tensor.stack(results), out)
        graph.compile().run(device)
        for speed in struct.unpack("=3f", out.view.buffer.get_data()):
            self.assertAlmostEqual(speed, .001 * 6000 * .01**2 / .011, places=5)

        # The forward solver reduces a densely sampled face to a small,
        # distributed manifold, even when all penetration depths tie.
        world = model.compile(device, contact_report=True)
        world.step(.001)
        contacts = world.contact_report()
        self.assertEqual(len(contacts), 8)
        points = [c.point_a if c.body_a == floor else c.point_b for c in contacts]
        for axis in (0, 1):
            self.assertGreater(max(p[axis] for p in points) - min(p[axis] for p in points), .5)

    def test_particle_sdf_gradient(self):
        device = self._compute_device()
        field = geom.SignedDistanceField.from_mesh(geom.PolygonMesh.cuboid(), .125, padding=.25)
        model = physics.Model(gravity=(0, 0, 0))
        model.add_rigid(physics.SDFCollider(field, margin=.025),
                        mass_properties=physics.MassProperties(1, (1, 1, 1)))
        graph = tensor.StreamGraph(device)
        points = tensor.Tensor(device, (2, 3))
        origin = tensor.Tensor(device, (1, 1, 3))
        origin.view.buffer.set_data(0, array("f", [0, 0, 0]))
        state = model.initial_state()._replace(origin=graph.input(origin))
        # The second point is outside the grid, even though the clipped
        # interpolant is within the query threshold.
        query = model.particle_contacts(state, graph.input(points), .5, radius=.05)
        loads = query.couple((.5 - query.gap)[:, :, None] * query.normal)
        result = model.step_state(state, None, .1, forces=loads.forces, torques=loads.torques)
        spin = tensor.Tensor(device, (1, 1, 3), host_visible=True)
        graph.output(result.angular_velocity, spin)
        seed = tensor.Tensor(device, spin.view.shape)
        seed.view.buffer.set_data(0, array("f", [0, 0, 1]))
        dx, dp = (tensor.Tensor(device, t.view.shape, host_visible=True) for t in (points, origin))
        forward = graph.compile()
        backward = graph.compile_vjp([spin], [points, origin], [seed], [dx, dp])

        def evaluate(program, x=.6, y=.2):
            points.view.buffer.set_data(0, array("f", [x, y, .04, 1.5, .2, .04]))
            program.run(device)
            return struct.unpack("=3f", spin.view.buffer.get_data())[2]

        self.assertAlmostEqual(evaluate(backward), .1*.2*(.5 - (.1 - .025 - .05)), places=6)
        d = struct.unpack("=6f", dx.view.buffer.get_data())
        h = .001
        self.assertAlmostEqual(d[0], (evaluate(forward, x=.6+h) - evaluate(forward, x=.6-h))/(2*h), places=5)
        self.assertAlmostEqual(d[1], (evaluate(forward, y=.2+h) - evaluate(forward, y=.2-h))/(2*h), places=5)
        self.assertEqual(d[3:], (0, 0, 0))
        for a, b in zip(d, struct.unpack("=3f", dp.view.buffer.get_data())):
            self.assertAlmostEqual(a, -b, places=6)

    def test_particle_integration(self):
        device = self._graphics_compute_device()
        particles = physics.Particles(device, [(0, 0, 0), (1, 0, 0)], mass=2,
                                      velocities=[(0, 0, 1), (0, 0, -1)], host_visible=True)
        graph = tensor.StreamGraph(device)
        forces = particles.index(2).query(graph).sum(lambda pair: -pair.delta)
        particles.integrate(graph, graph.input(forces), .5)
        step = graph.compile()
        frame = device.draw_context()
        step.record(frame)
        frame.submit().wait()

        def state():
            return [struct.unpack("=6f", t.view.buffer.get_data()) for t in (particles.positions, particles.velocities)]

        expected = [(.125, 0, .5, .875, 0, -.5), (.25, 0, 1, -.25, 0, -1)]
        self.assertEqual(state(), expected)
        particles.reset()
        self.assertEqual(state(), [(0, 0, 0, 1, 0, 0), (0, 0, 1, 0, 0, -1)])
        step.submit(device).wait()
        self.assertEqual(state(), expected)
        with self.assertRaises(ValueError):
            particles.index(1, query_radius=.5)
        with self.assertRaises(ValueError):
            particles.integrate(graph, graph.input(forces), 0)
        with self.assertRaises(ValueError):
            physics.Particles(device, [(0, 0, 0)], mass=0)

    def test_cloth_rod_contact(self):
        device = self._graphics_compute_device()
        # Both endpoints miss the triangle. Only the segment interior can
        # transfer load to the two oblique edges of the cloth.
        points = [(-1, -1, 0), (1, -1, 0), (0, 1, 0), (-2, 0, .03), (2, 0, .03)]
        surface = physics.Surface(device, points, [(0, 1, 2)], segments=[(3, 4)])
        x, previous, dx = (tensor.Tensor(device, (5, 3), host_visible=True) for _ in range(3))
        # A tangential displacement equal to the friction regularization length.
        old = array("f", chain.from_iterable(points))
        old[9] -= .01
        old[12] -= .01
        previous.view.buffer.set_data(0, old)
        contact = surface.index(x, .04)
        barrier = physics.NormalBarrier(100)
        friction = physics.Coulomb(.5, 1.)
        graph = tensor.StreamGraph(device)
        pairs = contact.contact_blocks(graph, previous, .01, barrier, friction, capacity=8)
        count = tensor.Tensor(device, (1,), host_visible=True, dtype=hotfish.uint32)
        graph.output(graph.input(pairs.count), count)
        load, seed = (tensor.Tensor(device, (), host_visible=True) for _ in range(2))
        seed.view.buffer.set_data(0, array("f", [1]))
        blocks = graph.input(contact.blocks)
        graph.output(blocks[3, 0, 2] + blocks[4, 0, 2] - blocks[3, 0, 0] - blocks[4, 0, 0], load)
        forward = graph.compile()
        adjoint = graph.compile_vjp([load], [x], [seed], [dx], checkpoint_interval=1)

        def evaluate(program, dz):
            data = array("f", chain.from_iterable(points))
            data[11] += dz
            data[14] += dz
            x.view.buffer.set_data(0, data)
            program.run(device)
            return struct.unpack("f", load.view.buffer.get_data())[0]

        difference = (evaluate(forward, .0002) - evaluate(forward, -.0002)) / .0004
        self.assertAlmostEqual(evaluate(adjoint, 0), .0002 * (1 + .5 / 2**.5))
        self.assertEqual(struct.unpack("I", count.view.buffer.get_data()), (2,))
        derivative = struct.unpack("15f", dx.view.buffer.get_data())[2::3]
        self.assertAlmostEqual(sum(derivative[3:]), difference, places=5)
        self.assertAlmostEqual(sum(derivative), 0)

        graph = tensor.StreamGraph(device)
        graph.stage(contact.contacts(previous, .01, barrier, friction))
        result = tensor.Tensor(device, (5, 3, 3), host_visible=True)
        graph.output(graph.input(contact.blocks), result)
        graph.compile().run(device)
        packed = struct.unpack("45f", result.view.buffer.get_data())
        self.assertAlmostEqual(sum(packed[0:27:9]), .0001 / 2**.5)
        self.assertAlmostEqual(sum(packed[27::9]), -.0001 / 2**.5)
        forces = packed[2::9]
        self.assertAlmostEqual(sum(forces[:3]), -.0002)
        self.assertAlmostEqual(sum(forces[3:]), .0002)

        # The joint motion bound also applies to proposals from either solver.
        proposal = array("f", chain.from_iterable(points))
        proposal[11] = proposal[14] = -.02
        previous.view.buffer.set_data(0, proposal)
        contact.truncate(previous).run(device)
        for height in struct.unpack("15f", x.view.buffer.get_data())[11::3]:
            self.assertAlmostEqual(height, .03 - .9*(.03-2e-6))

    def test_cloth_rod_features(self):
        device = self._graphics_compute_device()
        faces = [(0, 1, 2)]
        rest = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        for segments in ([(1, 0)], [(3, 0)], [(1, 1)]):
            with self.assertRaises(ValueError):
                physics.Surface(device, rest, faces, segments=segments)
        for extra, segments in (
            # The free end is owned by the vertex-face query, even at the hem.
            ([(.4, -.01, .01), (.4, -.6, .01)], [(3, 4)]),
            # Two parallel free ends must still repel in the mixed tree.
            ([(2, 0, 0), (3, 0, 0), (3, 0, .02), (4, 0, .02)], [(3, 4), (5, 6)]),
        ):
            points = rest + extra
            surface = physics.Surface(device, points, faces, segments=segments)
            state = tensor.Tensor(device, (len(points), 3))
            state.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
            graph = tensor.StreamGraph(device)
            pairs = surface.index(state, .03).pairs(graph, 4, ogc=True)
            count = tensor.Tensor(device, (1,), host_visible=True, dtype=hotfish.uint32)
            graph.output(graph.input(pairs.count), count)
            graph.compile().run(device)
            self.assertEqual(struct.unpack("I", count.view.buffer.get_data()), (1,))

    def test_rod_surface_projection(self):
        device = self._graphics_compute_device()
        # Only the midpoint is inside the field, so endpoints alone miss it.
        grid = geom.SignedDistanceField((-.01, -.01, -.01), (3, 3, 3), .01,
                                        array("f", [z*.01 for z in (-1, 0, 1) for _ in range(9)]))
        fields = physics.SDFCollection(device, [physics.DistanceField(0, grid)], 1)
        old, velocity, predicted = (tensor.Tensor(device, (2, 3), host_visible=True) for _ in range(3))
        for v in (old, predicted):
            v.view.buffer.set_data(0, array("f", [-.1, 0, 0, .1, 0, 0]))
        projection = physics.SurfaceProjection(fields, [], old.view, velocity.view, predicted.view,
                                                segments=[(0, 1)], clearance=.005)
        fields.prepare(0, [[linalg.Mat4f.identity()]] * 2)
        projection.stage(0, 1, .01).run(device)
        for height in struct.unpack("6f", old.view.buffer.get_data())[2::3]:
            self.assertGreater(height, .004)
            self.assertLessEqual(height, .005)

    def test_surface_projection_floor_friction(self):
        device = self._graphics_compute_device()
        fields = physics.SDFCollection(device, [], 1)
        fields.prepare(0, [[], []], floor_only=True)
        old, velocity, predicted = (tensor.Tensor(device, (4, 3), host_visible=True) for _ in range(3))
        projection = physics.SurfaceProjection(fields, [], old.view, velocity.view, predicted.view,
                                               clearance=0., floor=0.)
        self.assertEqual(projection.floor_friction, 0.)
        # Relative speeds of 0.2 and 1 m/s with a 1 m/s normal approach.
        # The first point sticks, the second slides, the third is airborne
        # and the fourth hits the floor halfway through the step.
        dt = .01
        for vx, vy in ((0., 0.), (-.4, 1.4)):
            projection.floor_velocity = (vx, vy)
            for mu in (0., .5):
                projection.floor_friction = mu
                old.view.buffer.set_data(0, array("f", [0.] * 11 + [dt/2]))
                trial = [vx+.2, vy, -1., vx+.6, vy+.8, -1., vx+.2, vy, 1., vx+.2, vy, -.5]
                predicted.view.buffer.set_data(0, array("f", (dt*v for v in trial)))
                projection.stage(0, 1, dt).run(device)
                expected = [vx+max(0., .2-mu), vy, 0., vx+.6*(1-mu), vy+.8*(1-mu), 0., vx+.2, vy, 1.]
                for buf, scale, last_x in ((velocity, 1., expected[0]), (old, dt, .5*(vx+.2+expected[0]))):
                    for actual, speed in zip(struct.unpack("12f", buf.view.buffer.get_data()), expected+[last_x, vy, 0.]):
                        self.assertAlmostEqual(actual, speed*scale, places=6)

    def test_surface_projection_spatial_fields(self):
        device = self._graphics_compute_device()
        grid = geom.SignedDistanceField((-.01, -.01, -.01), (3, 3, 3), .01,
                                        array("f", [z*.01 for z in (-1, 0, 1) for _ in range(9)]))
        # The centroid alone reaches the translated grid. Field 31 exercises
        # the high mask bit. Field 32 uses the unrestricted list fallback.
        for count, x in ((32, .5), (33, .5), (1, 2.)):
            fields = physics.SDFCollection(device, [physics.DistanceField(j, grid) for j in range(count)], 1,
                                           region=((-1., -1., -1.), (1., 1., 1.)))
            old, velocity, predicted = (tensor.Tensor(device, (3, 3), host_visible=True) for _ in range(3))
            points = array("f", [x-.12, -.06, 0, x+.12, -.06, 0, x, .12, 0])
            for t in (old, predicted):
                t.view.buffer.set_data(0, points)
            projection = physics.SurfaceProjection(fields, [(0, 1, 2)], old.view, velocity.view,
                                                   predicted.view, clearance=.005)
            far, near = linalg.Mat4f.identity(), linalg.Mat4f.identity()
            far[3].x, near[3].x = -3., x
            fields.prepare(0, [[far]*count, [far]*(count-1)+[near]])
            projection.stage(0, 1, .01).run(device)
            for z in struct.unpack("9f", old.view.buffer.get_data())[2::3]:
                self.assertGreater(z, .004)
                self.assertLessEqual(z, .005)

    def test_cloth_contact_vjp(self):
        device = self._graphics_compute_device()
        for edges in (False, True):
            if edges:
                points = [(-1, 0, 0), (1, 0, 0), (0, -1, .04), (0, 1, .04)]
                rods = physics.Rods(device, points, [(0, 1), (2, 3)])
                x, contact = rods.positions, rods.index(.08)
            else:
                points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (.3, .25, .04)]
                x = tensor.Tensor(device, (4, 3))
                contact = physics.Surface(device, points, [(0, 1, 2)]).index(x, .08)
            graph = tensor.StreamGraph(device)
            pairs = contact.pairs(graph, 2, ogc=True, differentiable=True)
            y, seed = (tensor.Tensor(device, (2, 2, 4), host_visible=True) for _ in range(2))
            graph.output(graph.input(pairs.geometry), y)
            weights = [sin(i+3) for i in range(16)]
            seed.view.buffer.set_data(0, array("f", weights))
            dx = tensor.Tensor(device, (4, 3), host_visible=True)
            vjp = graph.compile_vjp([y], [x], [seed], [dx], checkpoint_interval=1)
            forward = graph.compile()
            direction = [sin(i+1) for i in range(12)]

            def dot(v, factors):
                return sum(a*b for a, b in zip(memoryview(v.view.buffer.get_data()).cast("f"), factors))

            def evaluate(h, sequence):
                values = [a+h*b for a, b in zip(chain.from_iterable(points), direction)]
                x.view.buffer.set_data(0, array("f", values))
                sequence.run(device)
                return dot(y, weights)

            evaluate(0, vjp)
            difference = (evaluate(.0001, forward) - evaluate(-.0001, forward)) / .0002
            self.assertAlmostEqual(dot(dx, direction), difference, delta=.001)
            # Removing the contact must also clear its derivative on replay.
            x.view.buffer.set_data(0, array("f", [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2]))
            vjp.run(device)
            self.assertEqual(dx.view.buffer.get_data(), bytes(48))

    def test_cloth_spring_vjp(self):
        device = self._graphics_compute_device()
        def make(shape, values, dtype=direct.DType.float32):
            v = tensor.Tensor(device, shape, host_visible=True, dtype=dtype)
            v.view.buffer.set_data(0, array("I" if dtype == hotfish.uint32 else "f", values))
            return v

        previous = make((2, 3), [0, 0, 1, 2, 0, 1])
        state = make((2, 3), [0]*6)
        neighbors = make((2, 1), [1, 0], hotfish.uint32)
        springs = make((2, 1, 3), [1, 100, 0]*2)
        blocks = make((2, 3, 3), [0]*18)
        seed = make((2, 3), [1, 0, 0, 1, 0, 0])
        grad = make((2, 3), [0]*6)
        material = make((2, 1, 3), [0]*6)
        graph = tensor.StreamGraph(device)
        graph.output(graph.input(previous), state)
        graph.stage(physics.spring_sweep(device, state, previous, previous, neighbors, springs,
                                         tensor.Coloring([[0], [1]], 2), blocks=blocks, dt=.1))
        graph.compile_vjp([state], [previous, springs], [seed], [grad, material]).run(device)
        for v, expected in ((state, (.5, 0, 1, 1.75, 0, 1)), (grad, (.75, 0, 0, 1.25, 0, 0)),
                            (material, (-.75, .00375, -.0375, .5, -.00125, .0375))):
            for a, b in zip(struct.unpack("6f", v.view.buffer.get_data()), expected):
                self.assertAlmostEqual(a, b, places=5)

    def test_rods_vjp(self):
        from math import prod
        from random import Random

        device = self._graphics_compute_device()
        rng = Random(1234)
        def random_row(v):
            return [rng.uniform(-1, 1) for _ in range(prod(v.view.shape))]

        def host(v):
            return tensor.Tensor(device, v.view.shape, host_visible=True)

        def read(v):
            return memoryview(v.view.buffer.get_data()).cast("f")

        def dot(a, b):
            return sum(x*y for x, y in zip(a, b))

        for n, refinements in ((5, 3), (2, 0)):
            rods = physics.Rods(device, [(.6*i, 0, 0) for i in range(n)], pinned=[0],
                                density=1, fixed_frames=[0] if n > 2 else [])
            p, q = rods.positions, rods.orientations
            target = host(p)
            blocks = tensor.Tensor(device, (n, 3, 3))
            inputs = [p, q, rods.material, target, rods.rest_orientations, blocks]
            gradients = list(map(host, inputs))
            seeds = [host(p), host(q)]
            for v in seeds:
                v.view.buffer.set_data(0, array("f", random_row(v)))
            values = [[.6*(i//3)*(i%3 == 0) + .19*u for i, u in enumerate(random_row(p))],
                      [.12*u + (0, .707, 0, .707)[i%4] for i, u in enumerate(random_row(q))],
                      [3, .6], [.6*(i//3)*(i%3 == 0) + .28*u for i, u in enumerate(random_row(p))],
                      [0, .707, 0, .707]*(n-1),
                      [.02*u + (.1 if i%9 in (3, 6, 8) else 0) for i, u in enumerate(random_row(blocks))]]
            graph = tensor.StreamGraph(device)
            with graph.repeat(3) as step:
                step.stage(rods.position_sweep(target, .24, blocks=blocks))
                step.stage(rods.orientation_sweep(refinements=refinements))
            outputs = [host(p), host(q)]
            for v, output in zip((p, q), outputs):
                graph.output(graph.input(v), output)
            forward = graph.compile()
            vjp = graph.compile_vjp(outputs, inputs, seeds, gradients, checkpoint_interval=3)

            def evaluate(sequence):
                for v, data in zip(inputs, values):
                    v.view.buffer.set_data(0, array("f", data))
                sequence.run(device)
                return sum(dot(read(a), read(b)) for a, b in zip(outputs, seeds))

            self.assertAlmostEqual(evaluate(forward), evaluate(vjp), places=5)
            # Include a single segment with no bend torque to exercise frame transport.
            for i, v in enumerate(inputs):
                direction = random_row(v)
                expected = dot(read(gradients[i]), direction)
                original = values[i]
                def shift(h):
                    values[i] = [a + h*b for a, b in zip(original, direction)]
                    return evaluate(forward)
                difference = (shift(.001) - shift(-.001)) / .002
                values[i] = original
                self.assertAlmostEqual(expected, difference, delta=.001)

    def test_rods_rest_and_stretch(self):
        device = self._graphics_compute_device()
        # Unequal lengths, a junction and an initial half-turn from local +z.
        rest = [(0, 0, 0), (0, 0, -2), (1, 0, -2), (0, 1, -1)]
        rods = physics.Rods(device, rest, [(0, 1), (1, 2), (1, 3)])
        graph = tensor.StreamGraph(device)
        target = tensor.Tensor(device, (4, 3))
        graph.output(graph.input(rods.positions), target)
        with graph.repeat(3) as step:
            step.stage(rods.orientation_sweep(refinements=2))
            step.stage(rods.position_sweep(target, .1))
        result = tensor.Tensor(device, (4, 3), host_visible=True)
        graph.output(graph.input(rods.positions), result)
        graph.compile().run(device)
        for x, expected in zip(struct.unpack("12f", result.view.buffer.get_data()), chain.from_iterable(rest)):
            self.assertAlmostEqual(x, expected, places=5)

        # One free vertex with mass 2 and dt^2 EA/L = 1.
        rods = physics.Rods(device, [(0, 0, 0), (0, 0, 2)], pinned=[0], density=2)
        rods.stretch, rods.bend = 8, .5
        self.assertEqual((rods.stretch, rods.bend), (8, .5))
        target = tensor.Tensor(device, (2, 3), host_visible=True)
        target.view.buffer.set_data(0, array("f", [1, 2, 3, 3, 0, 5]))
        graph = tensor.StreamGraph(device)
        graph.stage(rods.position_sweep(target, .5))
        graph.output(graph.input(rods.positions), target)
        graph.compile().run(device)
        self.assertEqual(struct.unpack("6f", target.view.buffer.get_data()), (0, 0, 0, 2, 0, 4))
        # No adjacent frames constrain twist. Reversing the segment should
        # still give a finite half-turn about the original material x axis.
        rods.positions.view.buffer.set_data(0, array("f", [0, 0, 0, 0, 0, -2]))
        graph = tensor.StreamGraph(device)
        graph.stage(rods.orientation_sweep())
        frame = tensor.Tensor(device, (1, 4), host_visible=True)
        graph.output(graph.input(rods.orientations), frame)
        graph.compile().run(device)
        self.assertEqual(struct.unpack("4f", frame.view.buffer.get_data()), (1, 0, 0, 0))
        with self.assertRaises(ValueError):
            physics.Rods(device, [(0, 0, 0)] * 2)
        with self.assertRaises(ValueError):
            physics.Rods(device, rest, [(0, 1), (1, 0), (2, 3)])

    def test_rods_twist_and_bend(self):
        device = self._graphics_compute_device()
        rods = physics.Rods(device, [(0, 0, 0), (0, 0, 1), (0, 0, 2)],
                            fixed_frames=[0], stretch=2, bend=1)
        graph = tensor.StreamGraph(device)
        graph.stage(rods.orientation_sweep(refinements=8))
        result = tensor.Tensor(device, (2, 4), host_visible=True)
        graph.output(graph.input(rods.orientations), result)
        solve = graph.compile()
        # A pure twist is transmitted exactly, including across opposite poles.
        twist = (0, 0, sin(.4), cos(.4))
        rods.orientations.view.buffer.set_data(0, array("f", [*twist, 0, 0, 0, -1]))
        solve.run(device)
        for x, expected in zip(struct.unpack("8f", result.view.buffer.get_data()), (*twist, *(-v for v in twist))):
            self.assertAlmostEqual(x, expected, places=6)
        # A right-angle bend balances shear against the clamped rest director.
        rods.positions.view.buffer.set_data(0, array("f", [0, 0, 0, 0, 0, 1, 1, 0, 1]))
        rods.orientations.view.buffer.set_data(0, array("f", [0, 0, 0, 1] * 2))
        solve.run(device)
        x, y, z, w = struct.unpack("8f", result.view.buffer.get_data())[4:]
        self.assertAlmostEqual(hypot(x, y, z, w), 1, places=6)
        self.assertEqual((x, z), (0, 0))
        self.assertTrue(0 < y < w)
        self.assertAlmostEqual(w*w - y*y, y, places=4)

    def test_rods_contact(self):
        device = self._graphics_compute_device()
        # Disjoint parallel segments meet at their free ends. The third
        # segment shares an endpoint and must not repel its neighbor.
        points = [(-1, 0, 0), (0, 0, 0), (0, 0, .02), (1, 0, .02), (2, 0, .02)]
        rods = physics.Rods(device, points, [(0, 1), (2, 3), (3, 4)])
        contact = rods.index(.04)
        trial = tensor.Tensor(device, (5, 3), host_visible=True)
        graph = tensor.StreamGraph(device)
        pairs = contact.pairs(graph, 3, ogc=True)
        count = tensor.Tensor(device, (1,), dtype=hotfish.uint32, host_visible=True)
        graph.output(graph.input(pairs.count), count)
        graph.output(graph.input(rods.positions), trial)
        graph.stage(contact.contacts(rods.positions, .01, physics.NormalBarrier(100)))
        graph.stage(rods.position_sweep(rods.positions, .01, blocks=contact.blocks, trial=trial))
        graph.stage(contact.truncate(trial))
        graph.output(graph.input(rods.positions), trial)
        graph.compile().run(device)
        self.assertEqual(struct.unpack("I", count.view.buffer.get_data()), (1,))
        heights = struct.unpack("15f", trial.view.buffer.get_data())[2::3]
        self.assertLess(heights[1], 0)
        self.assertGreater(heights[2], .02)
        self.assertAlmostEqual(heights[1] + heights[2], .02)

        # A crossing proposal for two interior points is shortened by DAT.
        rods.set_pose([(-1, 0, 0), (1, 0, 0), (0, -1, .02), (0, 1, .02), (0, 2, .02)])
        trial.view.buffer.set_data(0, array("f", [-1, 0, .04, 1, 0, .04, 0, -1, .02, 0, 1, .02, 0, 2, .02]))
        graph = tensor.StreamGraph(device)
        graph.stage(contact.truncate(trial, physics.DAT(relaxation=.8)))
        graph.output(graph.input(rods.positions), trial)
        graph.compile().run(device)
        self.assertAlmostEqual(struct.unpack("15f", trial.view.buffer.get_data())[2], .8 * (.02 - 2e-6))

    def test_cloth_dat_vertex_face(self):
        device = self._graphics_compute_device()
        start = array("f", [0, 0, 0, 1, 0, 0, 0, 1, 0, .25, .25, .01])
        state, proposal = (tensor.Tensor(device, (4, 3), host_visible=True) for _ in range(2))
        surface = physics.Surface(device, [start[i:i+3] for i in range(0, 12, 3)], [(0, 1, 2)])
        # Every contact in this test lies outside the force radius.
        index = surface.index(state, .005, query_radius=.1)
        graph = tensor.StreamGraph(device)
        graph.stage(index.truncate(proposal))
        planar = graph.compile()
        isotropic = index.truncate(proposal, physics.DAT("isotropic"))

        def project(stage, dx, dz, face_dz=0):
            goal = start[:]
            for k in (2, 5, 8):
                goal[k] += face_dz
            goal[9] += dx
            goal[11] += dz
            state.view.buffer.set_data(0, start)
            proposal.view.buffer.set_data(0, goal)
            stage.run(device)
            return struct.unpack("12f", state.view.buffer.get_data())

        gap = .01 - 2e-6
        self.assertAlmostEqual(project(isotropic, .02, 0)[9], .25 + .45 * gap)
        self.assertAlmostEqual(project(planar, .02, 0)[9], .27)
        self.assertAlmostEqual(project(planar, 0, .02)[11], .03)
        # A diagonal step stops on its own trajectory. No projection onto the plane.
        result = project(planar, .02, -.02)
        self.assertAlmostEqual(result[9], .25 + .9 * gap)
        self.assertAlmostEqual(result[11], .01 - .9 * gap)
        # The face approaches three times as fast, so it gets three quarters of the gap.
        result = project(planar, 0, -.01, .03)
        for k in (2, 5, 8):
            self.assertAlmostEqual(result[k], .75 * .9 * gap)
        self.assertAlmostEqual(result[11], .01 - .25 * .9 * gap)
        # The cap protects against primitives outside the BVH query.
        self.assertAlmostEqual(project(planar, .2, 0)[9], .25 + .45 * (.1 - 2e-6))
        with self.assertRaises(ValueError):
            index.truncate(state)
        with self.assertRaises(ValueError):
            surface.index(state, .01, query_radius=.005)
        for bad in (0, 1, float("nan")):
            with self.assertRaises(ValueError):
                physics.DAT(relaxation=bad)

    def test_cloth_dat_edge_edge(self):
        device = self._graphics_compute_device()
        # Two perpendicular edges with a closest point in the interior of both.
        # All vertices are outside the opposite face's query radius.
        points = [(-1, 0, 0), (1, 0, 0), (0, 0, -1), (0, -1, .02), (0, 1, .02), (0, 0, 1)]
        state, proposal = (tensor.Tensor(device, (6, 3), host_visible=True) for _ in range(2))
        surface = physics.Surface(device, points, [(0, 1, 2), (3, 4, 5)])
        index = surface.index(state, .01, query_radius=.2, cache_capacity=0)
        state.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
        dz = (.03, .001, 0, -.01, 0, 0)
        proposal.view.buffer.set_data(0, array("f", (v for (x, y, z), d in zip(points, dz) for v in (x, y, z + d))))
        index.truncate(proposal, physics.DAT(relaxation=.8)).run(device)
        heights = memoryview(state.view.buffer.get_data()).cast("f")[2::3]
        gap = .02 - 2e-6
        expected = (.8 * .75 * gap, .001, -1, .02 - .8 * .25 * gap, .02, 1)
        for z, target in zip(heights, expected):
            self.assertAlmostEqual(z, target)

    def test_cloth_dat_overflow_and_floor(self):
        device = self._graphics_compute_device()
        points = [(x, y, z) for z in (.20, .22) for x, y in ((0, 0), (1, 0), (0, 1))]
        points.append((.2, .3, .24))
        surface = physics.Surface(device, points, [(0, 1, 2), (3, 4, 5)])
        state, proposal = (tensor.Tensor(device, (7, 3), host_visible=True) for _ in range(2))
        index = surface.index(state, .05, cache_capacity=1, floor=.19)
        stage = index.truncate(proposal)
        goal = points[:-1] + [(.2, .3, .18)]
        proposal.view.buffer.set_data(0, array("f", chain.from_iterable(goal)))
        # The nearer plane must win on both cache build and overflow traversal.
        for _ in range(2):
            state.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
            stage.run(device)
            xyz = memoryview(state.view.buffer.get_data()).cast("f")
            self.assertAlmostEqual(xyz[-1], .24 - .9 * (.02 - 2e-6))
        points[-1] = (2, 2, .20)
        state.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
        goal[-1] = (2, 2, .16)
        proposal.view.buffer.set_data(0, array("f", chain.from_iterable(goal)))
        stage.run(device)
        self.assertAlmostEqual(memoryview(state.view.buffer.get_data()).cast("f")[-1], .19)

    def test_cloth_ogc_composed_response(self):
        device = self._graphics_compute_device()
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (.3, .2, .012), (.4, .2, .05)]
        size = len(points)
        shape = (size, 3)
        state, previous = (tensor.Tensor(device, shape, host_visible=True) for _ in range(2))
        state.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
        points[3] = (.29, .2, .012)
        previous.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
        index = physics.Surface(device, points, [(0, 1, 2)]).index(state, .03)
        graph = tensor.StreamGraph(device)
        raw = index.pairs(graph, 1, edge_edge=False)
        filtered = index.pairs(graph, 3, ogc=True)
        features = filtered.read(graph)
        barrier, friction, dt = physics.NormalBarrier(20000), physics.Coulomb(.65, .02), 1 / 180
        response, normal, load = barrier.response(features.delta, index.radius)
        relative = features.relative(graph.input(state) - graph.input(previous))
        response += friction.response(relative, normal, load, dt)
        composed = features.accumulate(response, size).packed() * (dt * dt)
        graph.stage(index.contacts(previous, dt, barrier, friction))
        diff = tensor.Tensor(device, (size, 3, 3), host_visible=True)
        graph.output(composed - graph.input(index.blocks), diff)
        counts = tensor.Tensor(device, (2,), dtype=hotfish.uint32, host_visible=True)
        graph.output(tensor.concat([graph.input(raw.count), graph.input(filtered.count)], 0), counts)
        graph.compile().run(device)
        # The raw enumeration reports overflow. Only the nearer pair applies a force.
        self.assertEqual(struct.unpack("2I", counts.view.buffer.get_data()), (2, 1))
        for value in memoryview(diff.view.buffer.get_data()).cast("f"):
            self.assertAlmostEqual(value, 0, places=5)

    def test_cloth_ogc_contact(self):
        examples = ASSETS.resolve().parent / "doc" / "tutorial" / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            from cloth_ogc import upload

        device = self._graphics_compute_device()
        cases = (
            ("vertex-facet", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.3, 0.2, 0.012)],
             [(0, 1, 2)], 0.012),
            ("edge-edge", [(-0.8, 0, 0), (0.8, 0, 0), (-0.4, -0.65, 0),
                           (0, -0.8, 0.014), (0, 0.8, 0.014), (0.65, 0.7, 0.014)],
             [(0, 1, 2), (3, 4, 5)], 0.014),
            ("outside the force radius", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.3, 0.2, 0.05)],
             [(0, 1, 2)], 0.05),
        )
        radius = 0.03
        for feature, points, faces, separation in cases:
            with self.subTest(feature=feature):
                count = len(points)
                shape = (count, 3)
                state = upload(device, shape, chain.from_iterable(points))
                candidate = upload(device, shape, (v for x, y, z in points for v in (x, y, z + 0.2)))
                contact = physics.Surface(device, points, faces).index(state, radius=radius)
                blocks = tensor.input("blocks", (count, 3, 3))
                position = tensor.input("position", shape)
                read = tensor.compile(device, [blocks, position], [blocks[:, 0], position])
                forces = tensor.Tensor(device, shape, host_visible=True)
                result = tensor.Tensor(device, shape, host_visible=True)
                frame = device.draw_context()
                contact.contacts(state, 1/180, physics.NormalBarrier(20000)).record(frame)
                contact.commit(candidate).record(frame)
                read.record(frame, [contact.blocks.view, state.view], [forces.view, result.view])
                frame.submit().wait()

                z_forces = memoryview(forces.view.buffer.get_data()).cast("f")[2::3]
                if separation < radius:
                    self.assertTrue(all(force < 0 for force in z_forces[:3]))
                    self.assertTrue(all(force > 0 for force in z_forces[3:]))
                    self.assertAlmostEqual(sum(z_forces), 0.0, places=6)
                else:
                    self.assertEqual(list(z_forces), [0.0] * count)
                heights = memoryview(result.view.buffer.get_data()).cast("f")[2::3]
                # The closest pair bounds its participants on both sides.
                for vertex in (0, 1, 2, 3):
                    self.assertAlmostEqual(heights[vertex] - points[vertex][2],
                                           0.45 * (separation - 2e-6), places=6)

    def test_background_loading(self):
        device = self._graphics_compute_device()
        path = ASSETS / "dragon.png"
        data = path.read_bytes()

        def load(index):
            group = device.add_resource_group()
            image = group.load_image((path, data, io.BytesIO(data))[index % 3])
            vertices = group.allocate_buffer(128)
            vertices.set_data(0, bytes([index]) * 128)
            scene = pyscene.Scene()
            scene.load_wavefront_obj(ASSETS / "teapot.obj")
            return group, image, vertices, scene

        with ThreadPoolExecutor(max_workers=4) as workers:
            tasks = [workers.submit(load, i) for i in range(6)]
            for _ in range(5):
                device.draw_context().submit().wait()
            assets = [task.result() for task in tasks]
            failed = workers.submit(device.add_resource_group().load_image, b"invalid")
            with self.assertRaises(RuntimeError):
                failed.result()
        for group, image, vertices, scene in assets:
            self.assertIsNotNone(group.parent)
            self.assertEqual(image.width, assets[0][1].width)
            self.assertGreater(image.mip_levels, 1)
            self.assertEqual(vertices.size, 128)

    def test_prepare_render_graph(self):
        device = self._graphics_compute_device()

        def build(background):
            group = device.add_resource_group()
            scene = pyscene.Scene()
            mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)],
                                           normals=[(0, 0, 1)] * 3, texcoords=[(0, 0), (1, 0), (.5, 1)])
            texture = scene.add_texture(scene.add_resource(b"P6\n1 1\n255\n\xff\x40\x20"))
            paint = scene.add_material("pbr").set_param("baseColorFactor", (1, 1, 1, 1))
            paint.bind_texture("baseColorTexture", texture)
            builder = scene.add_renderer()
            drawable = builder.add_drawable(scene.add_apply().set(paint).then(mesh))
            if background:
                builder.prepare(group)
            return group, builder, drawable

        def render(assets):
            group, builder, drawable = assets
            image = group.allocate_image(32, 32, format=direct.ImageFormat.RGBA_FLOAT32)
            graph = builder.create(group, group.add_render_pass(image))
            graph.camera((0, 0, 3), (0, 0, 0), (0, 1, 0))
            pixels = tensor.Tensor(group, (32, 32, 4), host_visible=True)
            with direct.DrawScope(device) as frame:
                graph.drawable(drawable).draw(frame)
                tensor.copy_from_image(frame, image, pixels.view)
                submission = frame.submit()
            submission.wait()
            return pixels.view.buffer.get_data()

        with ThreadPoolExecutor(max_workers=2) as workers:
            pending = [workers.submit(build, True) for _ in range(2)]
            reference = render(build(False))
            center = (16 * 32 + 16) * 16
            self.assertNotEqual(reference[center:center + 16], reference[:16])
            for task in pending:
                group, builder, drawable = task.result()
                with self.assertRaisesRegex(RuntimeError, "already prepared"):
                    builder.prepare(group)
                with self.assertRaisesRegex(RuntimeError, "same resource group"):
                    builder.create(device)
                self.assertEqual(render((group, builder, drawable)), reference)

    def test_upload_batch(self):
        device = self._graphics_compute_device()
        group = device.add_resource_group()
        data = b"P6\n1 1\n255\n" + bytes((255, 0, 0))
        with self.assertRaisesRegex(RuntimeError, "already has"):
            with group.upload_batch():
                group.load_image(data)
                group.upload_batch()
        before = device.upload_stats.submissions
        with group.upload_batch():
            group.allocate_buffer(5 * 1024 * 1024).set_data(0, bytes(5 * 1024 * 1024))
            group.load_image(data)
        self.assertEqual(device.upload_stats.submissions - before, 2)
        device.wait_idle()

    def test_odd_srgb_mips(self):
        device = self._graphics_compute_device()
        holder = device.add_resource_group()
        # A single white column at the right edge of an odd-sized black image.
        data = b"P6\n5 3\n255\n" + (bytes(12) + bytes([255])*3)*3
        # Sample through a descriptor owned by a different group. The image
        # starts at a nonzero staging offset and is submitted by a worker.
        def load():
            group = holder.add_resource_group()
            with group.upload_batch():
                group.allocate_buffer(4).set_data(0, b"test")
                return group, group.load_image(data)

        with ThreadPoolExecutor(max_workers=1) as workers:
            assets, texture = workers.submit(load).result()
        self.assertEqual(texture.mip_levels, 3)
        output = holder.allocate_image(3, 1, format=direct.ImageFormat.RGBA_FLOAT32)
        pixels = tensor.Tensor(device, (1, 3, 4), host_visible=True)
        descriptors = holder.add_descriptor_set()
        descriptors.add_texture(texture)
        textures = descriptors.create()
        shader = """#version 450
layout(set=0, binding=0) uniform sampler2D image;
layout(location=0) out vec4 result;
void main() {
    int x = int(gl_FragCoord.x);
    result = x < 2 ? texelFetch(image, ivec2(x,0), 1) : textureLod(image, vec2(.5), 2.);
}
"""
        vertex = direct.Shader.compile(FULLSCREEN_VERTEX, direct.ShaderType.VERTEX)
        pipeline = fullscreen_pipeline(holder, holder.add_render_pass(output).add_subpass(), vertex, shader, textures)
        with direct.DrawScope(device) as frame:
            frame.pipeline(pipeline)
            frame.descriptor_set(0, textures)
            frame.draw_vertices(3)
            tensor.copy_from_image(frame, output, pixels.view)
        device.wait_idle()
        colors = struct.iter_unpack("=4f", pixels.view.buffer.get_data())
        for rgba, expected in zip(colors, (0., .4, .2), strict=True):
            for channel in rgba[:3]:
                self.assertAlmostEqual(channel, expected, delta=.006)
            self.assertEqual(rgba[3], 1.)

    def test_gltf_animation_poses(self):
        # Keys in glTF's Y-up basis come back in hotfish's Z-up basis: (x, y, z) -> (x, -z, y),
        # scale (x, y, z) -> (x, z, y), and rotations about +Y become rotations about +Z.
        data = bytearray()
        views, accessors = [], []

        def accessor(fmt, values, component, kind, count, **metadata):
            chunk = struct.pack("<" + fmt, *values)
            data.extend(b"\0" * (-len(data) % 4))
            views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(chunk)))
            data.extend(chunk)
            accessors.append(dict(bufferView=len(views) - 1, componentType=component,
                                  type=kind, count=count, **metadata))
            return len(accessors) - 1

        def times(*values):
            return accessor(f"{len(values)}f", values, 5126, "SCALAR", len(values),
                            min=[min(values)], max=[max(values)])

        def vec3(*values):
            return accessor(f"{len(values)}f", values, 5126, "VEC3", len(values) // 3)

        positions = accessor("9f", [0, 0, 0, 1, 0, 0, 0, 1, 0], 5126, "VEC3", 3, min=[0, 0, 0], max=[1, 1, 0])
        joints = accessor("12B", [0, 1, 0, 0] * 3, 5121, "VEC4", 3)
        weights = accessor("12f", [1, 0, 0, 0] * 3, 5126, "VEC4", 3)
        indices = accessor("3H", [0, 1, 2], 5123, "SCALAR", 3)
        quarter = round(0.5 ** 0.5 * 32767)
        rotations = accessor("8h", [0, 0, 0, 32767, 0, quarter, 0, quarter], 5122, "VEC4", 2, normalized=True)
        # Cubic spline outputs are (in-tangent, value, out-tangent) for each key.
        scales = vec3(0, 0, 0, 1, 1, 1, 2, 0, 0,
                      0, 0, 4, 3, 1, 2, 0, 0, 0)
        samplers = [
            dict(input=times(0.5, 2.5), output=vec3(1, 2, 3, 4, 5, 6), interpolation="STEP"),
            dict(input=times(0.5, 2.5), output=rotations),
            dict(input=times(0.5, 2.5), output=scales, interpolation="CUBICSPLINE"),
            dict(input=times(2.0, 2.5), output=vec3(0, 2, 0, 0, 4, 0), interpolation="LINEAR"),
            dict(input=times(0.5, 2.5), output=vec3(0, 0, 0, 2, 0, 0)),
        ]
        channels = [dict(sampler=0, target=dict(node=0, path="translation")),
                    dict(sampler=1, target=dict(node=0, path="rotation")),
                    dict(sampler=2, target=dict(node=1, path="scale")),
                    dict(sampler=3, target=dict(node=1, path="translation")),
                    dict(sampler=4, target=dict(node=3, path="translation"))]
        document = dict(
            asset=dict(version="2.0"), scenes=[dict(nodes=[3, 2])],
            nodes=[dict(name="root", children=[1]), dict(name="child", translation=[0, 1, 0]),
                   dict(mesh=0, skin=0), dict(name="joint parent", children=[0])],
            skins=[dict(joints=[0, 1])],
            meshes=[dict(primitives=[dict(indices=indices, attributes=dict(POSITION=positions, JOINTS_0=joints,
                                                          WEIGHTS_0=weights))])],
            animations=[dict(name="Mixed", samplers=samplers, channels=channels),
                        dict(name="Mesh", samplers=[dict(input=times(0, 1), output=vec3(0, 0, 0, 1, 0, 0))],
                             channels=[dict(sampler=0, target=dict(node=2, path="translation"))])],
            buffers=[dict(byteLength=len(data), uri="data:application/octet-stream;base64,"
                          + base64.b64encode(data).decode())],
            bufferViews=views, accessors=accessors)

        def hermite(v0, out0, in1, v1, u, dt):
            return [(2 * u**3 - 3 * u**2 + 1) * a + (u**3 - 2 * u**2 + u) * dt * b
                    + (-2 * u**3 + 3 * u**2) * d + (u**3 - u**2) * dt * c
                    for a, b, c, d in zip(v0, out0, in1, v1)]

        def about_z(angle):
            return [0, 0, sin(angle / 2), cos(angle / 2)]

        def basis(x, y, z):
            return [x, -z, y]

        middle = hermite([1, 1, 1], [2, 0, 0], [0, 0, 4], [3, 1, 2], 0.75, 2)
        expected = [  # time, root translation, root rotation, child translation, child scale
            (0.0, basis(1, 2, 3), about_z(0), basis(0, 2, 0), [1, 1, 1]),
            (1.5, basis(1, 2, 3), about_z(0.75 * pi / 2), basis(0, 2, 0), [middle[0], middle[2], middle[1]]),
            (2.0, basis(4, 5, 6), about_z(pi / 2), basis(0, 4, 0), [3, 2, 1]),
        ]

        device = self._graphics_compute_device()
        holder = device.add_resource_group()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "poses.gltf"
            path.write_text(json.dumps(document), encoding="utf-8")
            scene = pyscene.Scene()
            node = scene.load_gltf(path)
            another = scene.load_gltf(path)

            # Use the same geometry and animation data in an ordinary unskinned asset.
            document["scenes"] = [dict(nodes=[2, 4, 6])]
            document["cameras"] = [dict(type="perspective", perspective=dict(yfov=.8, znear=.1)),
                                   dict(type="orthographic", orthographic=dict(xmag=2, ymag=2, znear=0, zfar=20))]
            document["nodes"].extend([dict(children=[5]), dict(name="Lens", translation=[.5,.4,4], camera=0),
                                      dict(name="Plan", camera=1)])
            document["animations"][1]["channels"].append(dict(sampler=0, target=dict(node=4, path="translation")))
            document["nodes"][2].pop("skin")
            document.pop("skins")
            document["animations"] = document["animations"][1:]
            document["meshes"][0]["primitives"][0]["attributes"] = dict(POSITION=positions)
            path.write_text(json.dumps(document), encoding="utf-8")
            unskinned = pyscene.Scene()
            mesh_node = unskinned.load_gltf(path)
        builder = scene.add_renderer()
        identifier = builder.add_drawable(node)
        second = builder.add_drawable(node)
        # Stage the mesh off-thread. Initial rig dispatches run during create.
        with ThreadPoolExecutor(max_workers=1) as workers:
            workers.submit(builder.prepare, holder).result()
        graph = builder.create(holder, holder.add_render_pass(holder.allocate_image(16, 16)))
        rig = graph.rig(identifier)

        def close(actual, wanted, places=4):
            self.assertEqual(len(actual), len(wanted))
            for a, b in zip(actual, wanted):
                self.assertAlmostEqual(a, b, places=places, msg=(actual, wanted))

        poses = rig.poses
        self.assertEqual([(pose.name, pose.time) for pose in poses], [("Mixed", t) for t, *_ in expected])
        for pose, (_, translation, rotation, child_translation, child_scale) in zip(poses, expected):
            with self.subTest(time=pose.time):
                self.assertEqual(pose.animated, [True, True])
                root, child = pose.joints
                close(root.translation, translation)
                close(root.rotation, rotation, places=3)  # normalized int16 keys
                close(child.translation, child_translation)
                close(child.scale, child_scale)
        self.assertEqual(repr(poses[1]), "SkinPose('Mixed', time=1.5)")

        rest = [rig.joint_pose(i) for i in range(2)]
        rig.apply_pose(poses[2])
        close(rig.joint_pose("root").translation, expected[2][1])
        rig.apply_pose(poses[0], weight=0.5)
        close(rig.joint_pose("root").translation, [2.5, -4.5, 3.5])
        rig.reset_pose()
        for i, pose in enumerate(rest):
            self.assertEqual(rig.joint_pose(i).translation, pose.translation)
            self.assertEqual(rig.joint_pose(i).rotation, pose.rotation)
        rig.blend_poses(poses[0], poses[2], 0.5)
        close(rig.joint_pose("root").rotation, about_z(pi / 4), places=3)
        close(rig.joint_pose("child").scale, [2, 1.5, 1])

        # A pose that animates only the root leaves the child alone; blending against it moves the child
        # between its rest pose and the other pose.
        custom = pyscene.SkinPose("Lift", joints=[pyscene.JointPose(translation=(0, 0, 1)), rest[1]],
                                  animated=[True, False])
        self.assertEqual(custom.animated, [True, False])
        rig.apply_pose(custom)
        close(rig.joint_pose("root").translation, [0, 0, 1])
        close(rig.joint_pose("child").scale, [2, 1.5, 1])
        rig.blend_poses(custom, poses[2], 0.25)
        close(rig.joint_pose("child").scale, [1.5, 1.25, 1])
        with self.assertRaisesRegex(ValueError, "one flag per joint"):
            pyscene.SkinPose("Bad", joints=[rest[0]], animated=[True, False])
        with self.assertRaises(Exception):
            rig.apply_pose(pyscene.SkinPose("Short", joints=[rest[0]]))
        self.assertEqual(pyscene.SkinPose("All", joints=rest).animated, [True, True])

        self.assertEqual([(c.name, c.duration) for c in scene.animations],
                         [("Mixed", 2.5), ("Mesh", 1.0)] * 2)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            scene.animations.find("Mixed")
        with self.assertRaisesRegex(ValueError, "no targets"):
            graph.bind_animation(scene.animations.find("Mixed", root=another))
        clip = scene.animations.find("Mixed", root=node)
        player = graph.bind_animation(clip, [graph.drawable(identifier)])
        other_player = graph.bind_animation(clip, [graph.drawable(second)])
        player.seek(1.5)
        self.assertEqual(player.time, 1.5)
        with self.assertRaisesRegex(ValueError, "finite"):
            player.seek(float("nan"))
        points = tensor.input("points", (3, 3))
        copy_points = tensor.compile(holder, [points], [points])
        output = tensor.Tensor(holder, (3, 3), host_visible=True)

        def read_deformed(frame):
            buffer, offset, _ = rig.deformed_vertices(frame, 0, "position")
            copy_points.record(frame, [tensor.TensorView(buffer, (3, 3), offset=offset)], [output.view])
            frame.submit().wait()
            return struct.unpack("=9f", output.view.buffer.get_data())[:3]

        frame = device.draw_context()
        player.apply(frame)
        other_player.apply(frame, time_seconds=9)
        self.assertEqual(other_player.time, 2.5)
        close(rig.joint_pose("root").translation, basis(1, 2, 3))
        close(rig.joint_pose("root").rotation, about_z(pi / 4), places=3)
        close(graph.rig(second).joint_pose("root").translation, basis(4, 5, 6))
        close(read_deformed(frame), [2, -3, 2])  # root pose plus its animated non-joint parent

        frame = device.draw_context()
        graph.bind_animation(scene.animations.find("Mesh", root=node)).apply(frame, 0.5)
        close(read_deformed(frame), [-0.5, 0, 0])  # current mesh-space inverse

        size = 32
        image = holder.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
        shader = pyscene.ShaderGraph()
        shader.fragment((1, 0, 0, 1))
        material = unskinned.add_technique(shader).create_material()
        painted = unskinned.add_apply().set(material).then(mesh_node)
        mesh_graph, drawable = unskinned.create_drawables(holder, [painted], holder.add_render_pass(image))
        lens = mesh_node.find("Lens").camera
        plan = mesh_node.find("Plan").camera
        self.assertTrue(plan.orthographic)
        self.assertEqual((plan.xmag, plan.ymag, plan.zfar), (2, 2, 20))
        self.assertIsNone(lens.zfar)
        self.assertAlmostEqual(lens.yfov, .8)
        motion = unskinned.animations.find("Mesh")
        close(lens.view(motion, .5)[3], [-1, -.4, -4, 1])
        with self.assertRaisesRegex(ValueError, "another scene"):
            mesh_graph.bind_animation(clip)
        mesh_player = mesh_graph.bind_animation(unskinned.animations.find("Mesh"))
        pixels = tensor.Tensor(holder, (size, size, 4), host_visible=True)

        def visible_center(time):
            frame = device.draw_context()
            mesh_player.apply(frame, time)
            drawable.draw(frame)
            with self.assertRaisesRegex(RuntimeError, "before drawing"):
                mesh_player.apply(frame)
            tensor.copy_from_image(frame, image, pixels.view)
            frame.submit().wait()
            red = memoryview(pixels.view.buffer.get_data()).cast("f")[::4]
            columns = [index % size for index, value in enumerate(red) if value > 0.5]
            self.assertTrue(columns)
            return sum(columns) / len(columns)

        for camera in (lens, plan):
            mesh_graph.set_projection(camera)
            mesh_graph.camera(lens.view(motion, 0))
            start = visible_center(0)
            mesh_graph.camera(lens.view(motion, 1))
            self.assertAlmostEqual(visible_center(1), start)
        mesh_graph.set_projection()
        mesh_graph.camera((1, -4, 0.4), (1, 0, 0.4), (0, 0, 1))
        self.assertLess(visible_center(-1) + 3, visible_center(1))

    def test_blender_animation_clips(self):
        fixture = ASSETS.resolve().parent / "tests" / "assets" / "blender" / "poses.blend"
        device = self._graphics_compute_device()
        holder = device.add_resource_group()
        scene = pyscene.Scene()
        node = scene.load_blender(fixture)
        graph, _ = scene.create_drawables(holder, [node], holder.add_render_pass(holder.allocate_image(16, 16)))
        self.assertCountEqual([(clip.name, clip.duration) for clip in scene.animations],
                              [("Point", 0), ("Wave", 1), ("Other", 0)])
        player = graph.bind_animation(scene.animations.find("Wave"))
        rig = graph.rig(0)
        frame = device.draw_context()
        player.apply(frame, 0.25)
        buffer, offset, size = rig.deformed_vertices(frame, 0, "position")
        shape = (size // 12, 3)
        points = tensor.input("points", shape)
        copy_points = tensor.compile(holder, [points], [points])
        output = tensor.Tensor(holder, shape, host_visible=True)
        copy_points.record(frame, [tensor.TensorView(buffer, shape, offset=offset)], [output.view])
        frame.submit().wait()
        for actual, expected in zip(rig.joint_pose("root").translation, (0.05, -0.075, -0.025)):
            self.assertAlmostEqual(actual, expected)
        # Blender's evaluated world-space vertices at frame 7 with the body slot also moving.
        c, s = cos(pi / 6), sin(pi / 6)
        vertices = [(0.25 + c * (x + 0.5) - s * y, s * (x + 0.5) + c * y, z)
                    for x, y, z in struct.iter_unpack("=3f", output.view.buffer.get_data())]
        for u, v, w in ((0.077686, 0.181774, 0.152961), (0.441223, 0.418360, 0.226907)):
            self.assertLess(min((x - u)**2 + (y - v)**2 + (z - w)**2 for x, y, z in vertices), 1e-8)

    def test_rig_apply_constraints(self):
        # constraints.blend reaches an arm for the "goal" bone by inverse kinematics and turns the hand by a
        # copied rotation; its one loaded pose has the constraints applied.
        fixture = ASSETS.resolve().parent / "tests" / "assets" / "blender" / "constraints.blend"
        device = self._graphics_compute_device()
        holder = device.add_resource_group()
        scene = pyscene.Scene()
        node = scene.load_blender(fixture)
        builder = scene.add_renderer()
        identifier = builder.add_drawable(node)
        graph = builder.create(holder, holder.add_render_pass(holder.allocate_image(16, 16)))
        rig = graph.rig(identifier)
        (reach,) = rig.poses

        def check_pose():
            for name in ("upper", "lower", "hand"):
                wanted = reach.joints[rig.joint_index(name)].rotation
                for got, want in zip(rig.joint_pose(name).rotation, wanted):
                    self.assertAlmostEqual(got, want, places=5, msg=name)

        # Key the root and the goal alone; the constraints then place the arm and hand as the loaded pose does.
        rig.reset_pose()
        for name in ("root", "goal"):
            rig.set_joint_pose(name, reach.joints[rig.joint_index(name)])
        rest = rig.joint_pose("upper").rotation
        rig.apply_constraints()
        self.assertNotAlmostEqual(rig.joint_pose("upper").rotation[0], rest[0], places=2)
        check_pose()

        frame = device.draw_context()
        graph.bind_animation(scene.animations.find("Reach")).apply(frame)
        frame.submit().wait()
        check_pose()

    def test_cloth_ogc_projection_bounds(self):
        examples = ASSETS.resolve().parent / "doc" / "tutorial" / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            from cloth_ogc import upload

        device = self._graphics_compute_device()
        cases = (
            ("vertex-facet", [(0, 0, .2), (1, 0, .2), (0, 1, .2), (.3, .2, .212)], [(0, 1, 2)]),
            ("edge-edge", [(-.8, 0, .2), (.8, 0, .2), (-.4, -.65, .2),
                           (0, -.8, .214), (0, .8, .214), (.65, .7, .214)], [(0, 1, 2), (3, 4, 5)]),
        )
        for feature, points, faces in cases:
            # Force an additional refit level for the edge tree only.
            for i in range(24):
                start = len(points)
                z = 1.0 + i * .2
                points.extend(((0, 0, z), (.1, 0, z), (0, .1, z)))
                faces.append((start, start + 1, start + 2))
            shape = (len(points), 3)
            original = upload(device, shape, chain.from_iterable(points))
            state = tensor.Tensor(device, shape)
            result = tensor.Tensor(device, shape, host_visible=True)
            positions = tensor.input("positions", shape)
            copy = tensor.compile(device, [positions], [positions])
            contact = physics.Surface(device, points, faces).index(state, radius=.03)

            def project(candidate, selective):
                frame = device.draw_context()
                copy.record(frame, [original.view], [state.view])
                contact.bounds(candidate if selective else None).record(frame)
                contact.commit(candidate).record(frame)
                copy.record(frame, [state.view], [result.view])
                frame.submit().wait()
                return result.view.buffer.get_data()

            for moved in (None, 0, 3):
                with self.subTest(feature=feature, moved=moved):
                    projected = [(x, y, z + .2 * (i == moved)) for i, (x, y, z) in enumerate(points)]
                    candidate = upload(device, shape, chain.from_iterable(projected))
                    actual = project(candidate, True)
                    self.assertEqual(actual, project(candidate, False))
                    if moved is not None:
                        height = memoryview(actual).cast("f")[3 * moved + 2]
                        self.assertGreater(height, points[moved][2])
                        self.assertLess(height, points[moved][2] + .01)

    def test_cloth_ogc_candidate_reuse_and_overflow(self):
        examples = ASSETS.resolve().parent / "doc" / "tutorial" / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            from cloth_ogc import upload

        device = self._graphics_compute_device()
        # The isolated vertex can approach either triangle. A one-entry list overflows.
        points = [(x, y, z) for z in (.20, .26) for x, y in ((0, 0), (1, 0), (0, 1))]
        points.append((.2, .3, .2305))
        faces = [(0, 1, 2), (3, 4, 5)]
        n = len(points)
        state = upload(device, (n, 3), chain.from_iterable(points))
        header = tensor.input("header", (2,), dtype=hotfish.uint32)
        blocks = tensor.input("blocks", (n, 3, 3))
        distances = tensor.input("distances", (n,))
        copy = tensor.compile(device, [blocks, distances, header], [blocks, distances, header])
        outputs = [tensor.Tensor(device, x.shape, dtype=x.dtype, host_visible=True)
                   for x in (blocks, distances, header)]

        def detect(contact):
            frame = device.draw_context()
            contact.contacts(state, 1/180, physics.NormalBarrier(20000)).record(frame)
            inputs = [contact.blocks.view, contact.squared_distances.view,
                      tensor.TensorView(contact.cache, (2,), dtype=hotfish.uint32)]
            copy.record(frame, inputs, [out.view for out in outputs])
            frame.submit().wait()
            return [list(memoryview(out.view.buffer.get_data()).cast(fmt))
                    for out, fmt in zip(outputs, ("f", "f", "I"))]

        direct_contact, cached, overflowing = [
            physics.Surface(device, points, faces).index(state, .03, cache_capacity=capacity) for capacity in (0, 32, 1)]
        # Cross the force radius within the cache budget, then leave it and rebuild.
        for z, rebuilt in ((.2305, True), (.229, False), (.35, True), (.229, True)):
            points[-1] = (.2, .3, z)
            state.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
            wanted, bounds, _ = detect(direct_contact)
            for contact, reuse_state in ((cached, 2), (overflowing, 3)):
                actual, actual_bounds, status = detect(contact)
                self.assertEqual(status[0], 1 if rebuilt else reuse_state)
                self.assertEqual(actual_bounds, bounds)
                for a, b in zip(actual, wanted):
                    self.assertAlmostEqual(a, b, delta=1e-5 * max(1, abs(b)))

    def test_cloth_local_rebuild_and_ordered_contacts(self):
        device = self._graphics_compute_device()
        # Keep a cluster of nearby faces and a distant patch in one tree.
        # One face jumps from the distant patch into an unchanged vertex's
        # search region, then moves inside the anchor budget and leaves again.
        points = [(x, y, .001*(i+1) if i < 12 else .5+i*.01)
                  for i in range(24) for x, y in ((0, 0), (.03, 0), (0, .03))]
        points.append((.01, .01, 0))
        n = len(points)
        surface = physics.Surface(device, points, [(i, i+1, i+2) for i in range(0, n-1, 3)])
        state = tensor.Tensor(device, (n, 3), host_visible=True)
        outputs = [tensor.Tensor(device, shape, host_visible=True) for shape in ((n, 3, 3), (n,))]
        header = tensor.Tensor(device, (2,), dtype=hotfish.uint32, host_visible=True)
        stages = []
        for capacity in (0, 128, 2):
            index = surface.index(state, .02, cache_capacity=capacity)
            graph = tensor.StreamGraph(device)
            graph.stage(index.contacts(state, 1/180, physics.NormalBarrier(20000)))
            for src, dst in zip((index.blocks, index.squared_distances), outputs):
                graph.output(graph.input(src), dst)
            graph.output(graph.input(tensor.TensorView(index.cache, (2,), dtype=hotfish.uint32)), header)
            stages.append((index, graph.compile()))

        for height, status in ((.73, 1), (.0008, 4), (.0006, 2), (.73, 4)):
            points[-4:-1] = [(x, y, height) for x, y, _ in points[-4:-1]]
            state.view.buffer.set_data(0, array("f", chain.from_iterable(points)))
            results = []
            for index, stage in stages:
                stage.run(device)
                results.append(tuple(bytes(t.view.buffer.get_data()) for t in outputs))
                if index.capacity == 128:
                    self.assertEqual(struct.unpack("2I", header.view.buffer.get_data())[0], status)
            self.assertEqual(results[1], results[0])
            self.assertEqual(results[2], results[0])
            self.assertAlmostEqual(struct.unpack_from("f", results[0][1], 4*(n-1))[0],
                                   min(height, .001)**2, delta=1e-10)
            self.assertLess(struct.unpack_from("f", results[0][0], 36*(n-1)+8)[0], 0.)

    def test_cloth_ogc_self_friction(self):
        examples = ASSETS.resolve().parent / "doc" / "tutorial" / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            from cloth_ogc import SELF_FRICTION, upload

        device = self._graphics_compute_device()
        cases = (
            ("vertex-facet", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.3, 0.2, 0.012)], [(0, 1, 2)]),
            ("edge-edge", [(-0.8, 0, 0), (0.8, 0, 0), (-0.4, -0.65, 0),
                           (0, -0.8, 0.014), (0, 0.8, 0.014), (0.65, 0.7, 0.014)], [(0, 1, 2), (3, 4, 5)]),
        )
        for feature, points, faces in cases:
            with self.subTest(feature=feature):
                count = len(points)
                state = upload(device, (count, 3), chain.from_iterable(points))
                previous = tensor.Tensor(device, (count, 3), host_visible=True)
                blocks = tensor.input("blocks", (count, 3, 3))
                read = tensor.compile(device, [blocks], [blocks])
                result = tensor.Tensor(device, blocks.shape, host_visible=True)
                contact = physics.Surface(device, points, faces).index(state, .03)
                contacts = [contact.contacts(previous, 1/180, physics.NormalBarrier(20000),
                                             physics.Coulomb(coefficient, .02))
                            for coefficient in (0.0, SELF_FRICTION)]

                def solve(stage, offsets):
                    samples = array("f", (value for (x, y, z), dx in zip(points, offsets) for value in (x - dx, y, z)))
                    previous.view.buffer.set_data(0, samples)
                    frame = device.draw_context()
                    stage.record(frame)
                    read.record(frame, [contact.blocks.view], [result.view])
                    frame.submit().wait()
                    return list(memoryview(result.view.buffer.get_data()).cast("f"))

                slip = [0.0] * 3 + [0.01] * (count - 3)
                frictionless = solve(contacts[0], slip)
                rough = solve(contacts[1], slip)
                translating = solve(contacts[1], [0.01] * count)
                extra_force = sum(rough[i * 9] - frictionless[i * 9] for i in range(3, count))
                normal = sum(frictionless[i * 9 + 2] for i in range(3, count))
                self.assertGreater(normal, 0)
                self.assertGreaterEqual(extra_force, -SELF_FRICTION * normal - 1e-6)
                self.assertLess(extra_force, -0.9 * SELF_FRICTION * normal)
                self.assertAlmostEqual(sum(rough[::9]), 0, places=6)
                for a, b in zip(frictionless[2::9], rough[2::9]):
                    self.assertAlmostEqual(a, b, places=6)
                for a, b in zip(frictionless[::9], translating[::9]):
                    self.assertAlmostEqual(a, b, places=5)
                self.assertGreater(sum(rough[6::9]), sum(frictionless[6::9]))

    def test_cloth_ogc_color_sweep(self):
        examples = ASSETS.resolve().parent / "doc" / "tutorial" / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            from cloth_ogc import spring_data, upload

        for cells in (2, 11, 40):
            springs, _, colors = spring_data(cells)
            by_vertex = {vertex: color for color, group in enumerate(colors) for vertex in group}
            self.assertEqual(len(by_vertex), len(springs))
            self.assertEqual(len(colors), 5)
            for vertex, links in enumerate(springs):
                self.assertTrue(all(neighbor == vertex or by_vertex[neighbor] != by_vertex[vertex]
                                    for neighbor, *_ in links))

        device = self._graphics_compute_device()
        initial = [0, 0, 1, 2, 0, 1]
        state = upload(device, (2, 3), initial)
        previous = upload(device, (2, 3), initial)
        neighbors = upload(device, (2, 1), [1, 0], "I")
        springs = upload(device, (2, 1, 3), [1, 100, 0] * 2)
        blocks = upload(device, (2, 3, 3), [0] * 18)
        distance = upload(device, (2,), [16, 16])
        sweep = physics.spring_sweep(device, state, previous, previous, neighbors, springs,
                                     tensor.Coloring([[0], [1]], 2), blocks=blocks, reference=previous,
                                     squared_distances=distance, dt=0.1, floor_friction=0.8)
        host = tensor.Tensor(device, (2, 3), host_visible=True)
        points = tensor.input("points", (2, 3))
        download = tensor.compile(device, [points], [points])
        frame = device.draw_context()
        sweep.record(frame)
        download.record(frame, [state.view], [host.view])
        frame.submit().wait()
        for actual, expected in zip(struct.unpack("=6f", host.view.buffer.get_data()), (0.5, 0, 1, 1.75, 0, 1)):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_cloth_ogc_floor_stiction(self):
        examples = ASSETS.resolve().parent / "doc" / "tutorial" / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            from cloth_ogc import DT, upload

        device = self._graphics_compute_device()
        height = 0.009
        initial = [0, 0, height, 0, 0, height, 0, 0, height + 0.02]
        previous = upload(device, (3, 3), initial)
        target = upload(device, (3, 3), [0.005, 0, height - 0.01,
                                         0.020, 0, height - 0.01,
                                         0.005, 0, height + 0.02])
        neighbors = upload(device, (3, 1), [0, 1, 2], "I")
        springs = upload(device, (3, 1, 3), [0] * 9)
        # A stiffer horizontal block makes the trial force differ from the trial displacement.
        blocks = upload(device, (3, 3, 3), [0, 0, 0, 1, 0, 0, 0, 0, 0] * 3)
        distance = upload(device, (3,), [1] * 3)
        result = tensor.Tensor(device, (3, 3), host_visible=True)
        positions = tensor.input("positions", (3, 3))
        download = tensor.compile(device, [positions], [positions])
        for coefficient, expected_x in ((0.0, (0.0025, 0.010, 0.0025)), (0.8, (0, 0.006, 0.0025))):
            with self.subTest(coefficient=coefficient):
                state = upload(device, (3, 3), initial)
                sweep = physics.spring_sweep(device, state, previous, target, neighbors, springs,
                                             tensor.Coloring([[0, 1, 2]], 3), blocks=blocks, reference=previous,
                                             squared_distances=distance, floor=height, dt=DT, floor_friction=coefficient)
                frame = device.draw_context()
                sweep.record(frame)
                download.record(frame, [state.view], [result.view])
                frame.submit().wait()
                actual = struct.unpack("=9f", result.view.buffer.get_data())
                graph = tensor.StreamGraph(device)
                old = graph.input(previous)
                block = physics.inertia_block(old, graph.input(target))
                block += physics.VertexBlock.unpack(graph.input(blocks))
                constrained = physics.floor_contact(block, old, old, height, coefficient)
                graph.output(physics.bound_displacement(old, constrained, graph.input(distance)), result)
                graph.compile().run(device)
                for fused, composed in zip(actual, struct.unpack("=9f", result.view.buffer.get_data())):
                    self.assertAlmostEqual(fused, composed, places=6)
                for index, expected in enumerate(expected_x):
                    self.assertAlmostEqual(actual[index * 3], expected, places=6)
                    self.assertAlmostEqual(actual[index * 3 + 1], 0, places=6)
                    expected_z = height + 0.02 if index == 2 else height
                    self.assertAlmostEqual(actual[index * 3 + 2], expected_z, places=6)

    def test_cloth_ogc_walking_character(self):
        examples = ASSETS.resolve().parent / "doc" / "tutorial" / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            from cloth_collision import bake_character_fields, read_fields
            from cloth_ogc import Cloth, make_grid
            from cloth_walk import Walk

        device = self._graphics_compute_device()
        scene = pyscene.Scene()
        builder = scene.add_renderer()
        character = scene.load_blender(ASSETS / "basic-male-cc.blend")
        drawable = builder.add_drawable(character)
        target = device.allocate_image(64, 64)
        graph = builder.create(device, device.add_render_pass(target))
        rigs = [graph.rig(drawable, i) for i in range(graph.rig_count(drawable))]
        walk = Walk(device, rigs)
        fields = read_fields(ASSETS / "basic-male-collision.sdf", rigs[0])
        baked = {walk.names[field.joint]: field for field in bake_character_fields(character, walk, 0.024)}
        self.assertIn("Head", baked)
        self.assertIn("LeftForeArm", baked)
        self.assertIn("RightLeg", baked)
        for region in ("Head", "LeftForeArm", "RightLeg"):
            surface = baked[region].grid.to_mesh(0.009)
            self.assertGreater(surface.num_triangles, 0)
            self.assertTrue(surface.validate_solid())
        cells = 20
        rest, _, faces = make_grid(cells)
        cloth = Cloth(device, rest, rest, [(0, 0, 0)] * len(rest), faces, cells, character=True)
        cloth.set_obstacles(device, fields, faces)
        pose_sampler = walk.fixed_step_sampler(cloth.dt)
        self.assertIs(pose_sampler(9), pose_sampler(round(walk.PERIOD / cloth.dt) + 9))
        self.assertEqual([bytes(matrix) for matrix in pose_sampler(9)],
                         [bytes(matrix) for matrix in walk.sample(9 * cloth.dt)])

        shape = (len(rest), 3)
        before, projected, after = (tensor.input(name, shape) for name in ("before", "projected", "after"))
        measure = tensor.compile(device, [before, projected, after],
                                 [tensor.norm(projected - before, axis=1), tensor.norm(projected - after, axis=1)])
        requested = tensor.Tensor(device, (len(rest),), host_visible=True)
        clipped = tensor.Tensor(device, (len(rest),), host_visible=True)
        substeps = round((1 / 60) / cloth.dt)
        largest_correction = 0.0
        for tick in range(33):
            poses = [pose_sampler(tick * substeps + step) for step in range(substeps + 1)]
            frame = device.draw_context()
            cloth.record(frame, poses)
            # Sample around shoulder contact, after the sheet has landed on the head.
            if tick >= 26:
                measure.record(frame, [cloth.contact.reference.view, cloth.obstacle_positions.view,
                                       cloth.positions.view], [requested.view, clipped.view])
            frame.submit().wait()
            if tick >= 26:
                corrections = memoryview(requested.view.buffer.get_data()).cast("f")
                largest_correction = max(largest_correction, max(corrections))
                self.assertLess(max(memoryview(clipped.view.buffer.get_data()).cast("f")), 0.005)
        self.assertGreater(largest_correction, 0.001)

    def test_headless_graphics(self):
        with patch.dict(os.environ):
            os.environ.pop("DISPLAY", None)
            os.environ.pop("WAYLAND_DISPLAY", None)
            try:
                device = direct.Device(graphics=True, validation=True)
            except RuntimeError as error:
                if str(error) == "no Vulkan graphics and compute device found":
                    self.skipTest(str(error))
                raise
            adapters = {adapter.uuid: adapter.name for adapter in direct.Device.adapters()}
            selected = device.adapter
            self.assertEqual(adapters[selected.uuid], selected.name)
            with self.assertRaisesRegex(ValueError, "no Vulkan adapter with UUID"):
                direct.Device(graphics=True, adapter="unknown-adapter")
            device = direct.Device(graphics=True, validation=True, adapter=selected.uuid)
            self.assertEqual(device.adapter.uuid, selected.uuid)
            sharing = device.cuda_sharing
            self.assertEqual(sharing.device_index is None, bool(sharing.unavailable_reason))
            holder = device.add_resource_group()
            self.assertIsNone(holder.window())
            with self.assertRaisesRegex(RuntimeError, "presentation pass requires a window"):
                holder.add_render_pass()
            render_to_tensor_test(device, holder)
            scene_lighting_test(device, holder)
            default_pbr_test(device, holder)
            shadow_modes_test(device, holder)
            scene_changes_test(device, holder)
            shader_graph_render_test(device, holder)
            ray_query_render_test(device, holder)
            structured_shader_render_test(device, holder)
            translucent_render_test(device, holder)
            view_transform_test(device, holder)
            color_format_test(device, holder)
            shader_node_render_test(device, holder)
            procedural_node_render_test(device, holder)
            physics_coupling_test(device, holder)
            image = holder.allocate_image(120, 64)
            rigging_render_test(device, holder, holder.add_render_pass(image))
            render_plot_test(device, holder)
            render_markdown_editor_test(device, holder)
            render_text_spans_test(device, holder)
            render_text_layout_test(device, holder)
            render_list_binding_test(device, holder)
            render_corner_shape_test(device, holder)
            render_bezier_test(device, holder)
            render_canvas_image_test(device, holder)
            render_bound_image_sources_test(device, holder)


def run_program(device, program, arguments, outputs):
    """Run a compiled program on host-visible copies of NumPy arrays and return NumPy results.

    Each output is an expression or a shape; shapes use float32.
    """
    import numpy as np

    keep, bindings = [], []
    for value in arguments:
        array = np.ascontiguousarray(value)
        storage = tensor.Tensor(device, array.shape, host_visible=True, dtype=getattr(hotfish.DType, array.dtype.name))
        storage.view.buffer.set_data(0, array)
        keep.append(storage)
        bindings.append(storage.view)
    specs = [(tuple(spec.shape), spec.dtype) if isinstance(spec, tensor.Expr) else (tuple(spec), hotfish.DType.float32)
             for spec in outputs]
    results = [tensor.Tensor(device, shape, host_visible=True, dtype=dtype) for shape, dtype in specs]
    program.run(device, bindings, [result.view for result in results])
    return [np.frombuffer(result.view.buffer.get_data(), dtype=dtype.name).reshape(shape)
            for result, (shape, dtype) in zip(results, specs)]


def fullscreen_pipeline(holder, subpass, vertex, fragment, descriptors=None, constants=0):
    builder = holder.add_pipeline()
    builder.vertex_shader(vertex)
    builder.fragment_shader(fragment)
    builder.backface_cull(False)
    builder.depth_test(False)
    if descriptors is not None:
        builder.add_descriptor_set(descriptors)
    if constants:
        builder.add_push_constants(constants)
    return builder.attach(subpass)


def render_targets(window, holder):
    faces = (direct.CubeFace.POSITIVE_X, direct.CubeFace.NEGATIVE_X,
             direct.CubeFace.POSITIVE_Y, direct.CubeFace.NEGATIVE_Y,
             direct.CubeFace.POSITIVE_Z, direct.CubeFace.NEGATIVE_Z)
    colors = ((1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1),
              (1, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1))
    cube = holder.allocate_image(64, 64, cubemap=True)
    tint = holder.allocate_image(80, 40)
    assert (tint.width, tint.height) == (80, 40)
    capture = holder.add_render_pass(target=cube)
    face, copied = capture.add_subpass(), capture.add_subpass()
    copied.wait_for(face)
    tint_pass = holder.add_render_pass(tint)
    tint_subpass = tint_pass.add_subpass()
    display = holder.add_render_pass()
    display_subpass = display.add_subpass()
    vertex = direct.Shader.compile(FULLSCREEN_VERTEX, direct.ShaderType.VERTEX)

    solid = """#version 450
layout(push_constant) uniform Solid { vec4 color; } fill;
layout(location = 0) out vec4 color;
void main() { color = fill.color; }
"""
    face_pipeline = fullscreen_pipeline(holder, face, vertex, solid, constants=16)
    tint_pipeline = fullscreen_pipeline(holder, tint_subpass, vertex, solid, constants=16)
    inputs = holder.add_descriptor_set()
    inputs.add_input_attachment(direct.PipelineAttachmentType.COLOR)
    copied_set = inputs.create()
    copy_pipeline = fullscreen_pipeline(holder, copied, vertex, """#version 450
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput previous;
layout(location = 0) out vec4 color;
void main() { color = subpassLoad(previous); }
""", copied_set)
    textures = holder.add_descriptor_set()
    textures.add_texture(cube)
    textures.add_texture(tint)
    sampled = textures.create()
    sample = """#version 450
layout(set = 0, binding = 0) uniform samplerCube faces;
layout(set = 0, binding = 1) uniform sampler2D tint;
layout(location = 0) out vec4 color;
void main() {
    const vec3 directions[6] = vec3[6](vec3(1,0,0), vec3(-1,0,0), vec3(0,1,0),
                                       vec3(0,-1,0), vec3(0,0,1), vec3(0,0,-1));
    color = texture(faces, directions[min(5, int(gl_FragCoord.x * 6.0 / 320.0))]) * texture(tint, vec2(0.5));
}
"""
    display_pipeline = fullscreen_pipeline(holder, display_subpass, vertex, sample, sampled)
    feedback = fullscreen_pipeline(holder, face, vertex, sample, sampled)

    # Include a face revisit and recycle both targets across frame slots without a host wait.
    for iteration in range(4):
        window.poll_events()
        with direct.DrawScope(window) as frame:
            frame.pipeline(tint_pipeline)
            frame.push_constants(struct.pack("=4f", 1, 1, 1, 1))
            frame.draw_vertices(3)
            if iteration == 0:
                frame.render_pass(capture, faces[0])
                frame.pipeline(feedback)
                frame.descriptor_set(0, sampled)
                try:
                    frame.draw_vertices(3)
                except RuntimeError as error:
                    assert "sample its own render target" in str(error)
                else:
                    raise AssertionError("the capture pass accepted a feedback loop")
            for index in (1, 0, 2, 3, 4, 5, 0):
                frame.render_pass(capture, faces[index])
                frame.pipeline(face_pipeline)
                frame.push_constants(struct.pack("=4f", *colors[index]))
                frame.draw_vertices(3)
                frame.pipeline(copy_pipeline)
                frame.descriptor_set(0, copied_set)
                frame.draw_vertices(3)
            frame.pipeline(display_pipeline)
            frame.descriptor_set(0, sampled)
            frame.draw_vertices(3)
    window.wait_idle()


def render_to_tensor_test(device, holder):
    width, height = 5, 3
    shape = (height, width, 4)
    source = holder.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    sampled = holder.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    paint_pass = holder.add_render_pass(source)
    sample_pass = holder.add_render_pass(sampled)
    vertex = direct.Shader.compile(FULLSCREEN_VERTEX, direct.ShaderType.VERTEX)
    paint_storage = holder.allocate_buffer(260)
    paint_value = tensor.TensorView(paint_storage, (), offset=256)
    value_parameter = tensor.parameter("value")
    write_value = tensor.compile(holder, [value_parameter], [value_parameter])
    paint_resources = holder.add_descriptor_set()
    value_binding = paint_resources.add_dynamic_buffer(paint_storage, 4)
    paint_set = paint_resources.create()
    paint = fullscreen_pipeline(holder, paint_pass.add_subpass(), vertex, """#version 450
layout(std430, set = 0, binding = 0) readonly buffer Paint { float value; } paint;
layout(location = 0) out vec4 color;
void main() { color = vec4(gl_FragCoord.xy, paint.value, 2.0); }
""", paint_set)
    textures = holder.add_descriptor_set()
    textures.add_texture(source)
    descriptors = textures.create()
    sample = fullscreen_pipeline(holder, sample_pass.add_subpass(), vertex, """#version 450
layout(set = 0, binding = 0) uniform sampler2D source;
layout(location = 0) out vec4 color;
void main() { color = texelFetch(source, ivec2(gl_FragCoord.xy), 0); }
""", descriptors)

    byte_size = width * height * 16
    offset = 256
    storage = holder.allocate_buffer(offset + byte_size + 16, shared=True)
    storage.set_data(0, b"\xf0" * storage.size)
    capture = tensor.TensorView(storage, shape, offset=offset)
    doubled = tensor.Tensor(holder, shape, host_visible=True)
    resampled = tensor.Tensor(holder, shape, host_visible=True)
    image = tensor.input("image", shape)
    scale = tensor.compile(holder, [image], [image * 2])

    check = unittest.TestCase()
    wrong_format = holder.allocate_image(width, height)
    read_only = holder.allocate_buffer(byte_size, usage=direct.BufferUsageFlag.STORAGE)
    invalid_views = (
        (tensor.TensorView(storage, (width, height, 4)), "packed float32 view"),
        (tensor.TensorView(storage, shape, dtype=hotfish.DType.uint32), "packed float32 view"),
        (tensor.TensorView(storage, shape, strides=(24, 4, 1)), "packed float32 view"),
        (tensor.TensorView(storage, shape, offset=4), "16-byte-aligned"),
        (tensor.TensorView(read_only, shape), "writable buffer"),
    )
    submissions = []
    for iteration in range(device.frame_slot_count() + 1):
        value = -(iteration + 0.25)
        if isinstance(device, direct.Window):
            device.poll_events()
        with direct.DrawScope(device) as frame:
            size = frame.render_target_size(paint_pass)
            assert (size.width, size.height) == (width, height)
            if not isinstance(device, direct.Window):
                assert frame.swapchain_index() == -1
            with check.assertRaisesRegex(ValueError, "render the source image in this frame"):
                tensor.copy_from_image(frame, source, capture)
            write_value.record(frame, [value], [paint_value])
            frame.pipeline(paint)
            paint_set.set_offset(frame, value_binding, 256)
            frame.descriptor_set(0, paint_set)
            frame.draw_vertices(3)
            if iteration == 0:
                with check.assertRaisesRegex(ValueError, "2D RGBA_FLOAT32"):
                    tensor.copy_from_image(frame, wrong_format, capture)
                for view, message in invalid_views:
                    with check.assertRaisesRegex(ValueError, message):
                        tensor.copy_from_image(frame, source, view)

            # Compute closes the pass and overwrites the graphics input only after the draw has read it.
            write_value.record(frame, [value - 10], [paint_value])
            tensor.copy_from_image(frame, source, capture)
            scale.record(frame, [capture], [doubled.view])
            frame.pipeline(sample)
            frame.descriptor_set(0, descriptors)
            frame.draw_vertices(3)
            tensor.copy_from_image(frame, sampled, resampled.view)

            # Render and capture the original target again without changing the earlier outputs.
            frame.pipeline(paint)
            frame.descriptor_set(0, paint_set)
            frame.draw_vertices(3)
            tensor.copy_from_image(frame, source, capture)
            submissions.append(frame.submit())
    submissions[-1].wait()
    assert all(submission.ready() for submission in submissions)

    data = storage.get_data()
    assert data[:offset] == b"\xf0" * offset
    assert data[offset + byte_size:] == b"\xf0" * 16
    fmt = f"={width * height * 4}f"
    expected = tuple(channel for y in range(height) for x in range(width)
                     for channel in (x + 0.5, y + 0.5, value, 2.0))
    assert struct.unpack(fmt, resampled.view.buffer.get_data()) == expected
    assert struct.unpack(fmt, doubled.view.buffer.get_data()) == tuple(channel * 2 for channel in expected)
    assert struct.unpack_from(fmt, data, offset)[2::4] == (value - 10,) * (width * height)


def scene_lighting_test(device, holder):
    for technique in (None, "pbr", "generated"):
        scene = pyscene.Scene()
        mesh = scene.add_triangle_mesh([(-2, -2, 0), (2, -2, 0), (0, 2, 0)], [(0, 1, 2)],
                                       normals=[(0, 0, 1)] * 3, texcoords=[(0, 0), (1, 0), (.5, 1)])
        model = mesh
        if technique == "generated":
            shader = pyscene.ShaderGraph()
            shader.fragment(shader.pbr((1, 1, 1), metallic=0))
            material = scene.add_technique(shader).create_material()
            model = scene.add_apply().set(material).then(mesh)
        elif technique:
            material = (scene.add_material(technique).set_param("baseColorFactor", (1, 1, 1, 1))
                        .set_param("roughnessFactor", .5).set_param("metallicFactor", 0))
            model = scene.add_apply().set(material).then(mesh)
        sun = scene.add_light("Sun", color=(1, 0, 0), intensity=0)
        bulb = scene.add_light("Bulb", type=pyscene.LightType.POINT, color=(0, 1, 0), intensity=0)
        spot = scene.add_light("Spot", type=pyscene.LightType.SPOT, color=(0, 0, 1), intensity=0,
                               direction=(1, 0, 0), inner_angle=.2, outer_angle=.5)
        panel = scene.add_light("Panel", type=pyscene.LightType.AREA, color=(0, 1, 0), intensity=0)
        turn = scene.add_transform().rotate(0, 1, 0, pi / 2)
        swivel = scene.add_apply().set(turn).then(bulb).then(spot)
        above = scene.add_apply().set(scene.add_transform().translate(0, 0, 2)).then(swivel).then(panel)
        image = holder.allocate_image(33, 33, format=direct.ImageFormat.RGBA_FLOAT32)
        graph, surface, _, _ = scene.create_drawables(holder, [model, sun, above], holder.add_render_pass(image))
        graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
        pixels = tensor.Tensor(holder, (33, 33, 4), host_visible=True)

        def pixel():
            with direct.DrawScope(device) as frame:
                surface.draw(frame)
                tensor.copy_from_image(frame, image, pixels.view)
                submission = frame.submit()
            submission.wait()
            return struct.unpack_from("=4f", pixels.view.buffer.get_data(), (16 * 33 + 16) * 16)

        ambient = pixel()
        assert ambient[3] == 1
        # The built-in sun and sky light only scenes without lights of their own.
        assert ambient[:3] == (0, 0, 0), (technique, ambient)
        sun.intensity = 1
        lit = pixel()
        assert lit[0] > ambient[0] + .1 and lit[1:] == ambient[1:], (technique, lit, ambient)
        sun.direction = (0, 0, 1)
        assert pixel() == ambient
        sun.intensity = 0

        bulb.intensity = 4
        near = pixel()
        assert near[1] > ambient[1] + .1 and near[2] == ambient[2]
        bulb.position = (-2, 0, 0)
        far = pixel()
        assert abs((near[1] - ambient[1]) - 4 * (far[1] - ambient[1])) < 1e-4
        bulb.range = 3
        assert pixel() == ambient
        bulb.range = 0
        bulb.position = (0, 0, 0)
        # On its axis, a radius softens the falloff from 1 / d² to 1 / (d² + radius²), at d = 2 here.
        bulb.radius = 1
        soft = pixel()
        assert abs((soft[1] - ambient[1]) - .8 * (near[1] - ambient[1])) < 1e-4, (soft, near)
        bulb.radius = 0
        bulb.intensity = 0

        # Straight below, a pointlike area light lights as a point light does; a disk softens it in
        # the same way. It does not light what is behind it.
        panel.intensity = 4
        assert all(abs(a - b) < 1e-5 for a, b in zip(pixel(), near)), (pixel(), near)
        panel.radius = 1
        assert all(abs(a - b) < 1e-5 for a, b in zip(pixel(), soft)), (pixel(), soft)
        panel.direction = (0, 0, 1)
        assert pixel() == ambient
        panel.intensity = 0

        spot.intensity = 4
        center = pixel()
        assert center[2] > ambient[2] + .1 and center[:2] == ambient[:2]
        spot.direction = (cos(.35), sin(.35), 0)
        edge = pixel()
        assert ambient[2] < edge[2] < center[2]
        spot.set_cone(.4, .4)
        assert pixel() == center
        spot.direction = (0, 1, 0)
        assert pixel() == ambient


def gltf_white_triangle(scene, with_uv):
    # Same triangle as the hand-built mesh below, in glTF's Y-up coordinates.
    vertices = struct.pack("<24f", -2, 0, 2, 0, 1, 0, 0, 0,
                           2, 0, 2, 0, 1, 0, 1, 0, 0, 0, -2, 0, 1, 0, .5, 1)
    binary = vertices + struct.pack("<3H", 0, 1, 2)
    attributes = {"POSITION": 0, "NORMAL": 1}
    if with_uv:
        attributes["TEXCOORD_0"] = 2
    data = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": 3, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": .5}}],
        "buffers": [{"uri": "vertices.bin", "byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(vertices), "byteStride": 32},
                        {"buffer": 0, "byteOffset": len(vertices), "byteLength": 6}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [-2, 0, -2], "max": [2, 0, 2]},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "vertices.bin").write_bytes(binary)
        (path / "white.gltf").write_text(json.dumps(data), encoding="utf-8")
        return scene.load_gltf(path / "white.gltf")


def default_pbr_test(device, holder):
    # Use the same mesh and camera so the linear output can be compared pixel for pixel.
    scene = pyscene.Scene()
    mesh = scene.add_triangle_mesh([(-2, -2, 0), (2, -2, 0), (0, 2, 0)], [(0, 1, 2)],
                                   normals=[(0, 0, 1)] * 3, texcoords=[(0, 0), (1, 0), (.5, 1)])
    pbr = (scene.add_material("pbr").set_param("baseColorFactor", (1, 1, 1, 1))
           .set_param("roughnessFactor", .5).set_param("metallicFactor", 0))
    shader = pyscene.ShaderGraph()
    shader.fragment(shader.pbr((1, 1, 1), metallic=0, roughness=.5, ior=1.4))
    custom = scene.add_technique(shader).create_material()
    models = [mesh, scene.add_apply().set(pbr).then(mesh), scene.add_apply().set(custom).then(mesh),
              gltf_white_triangle(scene, False), gltf_white_triangle(scene, True)]
    blocker = scene.add_triangle_mesh([(-1.2, -1.2, 1), (-.5, -1.2, 1), (-.5, -.5, 1), (-1.2, -.5, 1)],
                                      [(0, 1, 2), (0, 2, 3)], normals=[(0, 0, 1)] * 4)
    sun = scene.add_light(direction=(1, 0, -1), color=(1, 0, 0), casts_shadows=True)
    pixels = tensor.Tensor(holder, (17, 17, 4), host_visible=True)
    for lights in ([], [blocker, sun]):
        reference = None
        for mode in (pyscene.ShadowMode.PER_LIGHT, pyscene.ShadowMode.DEFERRED):
            scene.shadow_mode = mode
            image = holder.allocate_image(17, 17, format=direct.ImageFormat.RGBA_FLOAT32)
            graph, *draws = scene.create_drawables(holder, models + lights, holder.add_render_pass(image))
            assert graph.shadow_mode == mode
            graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))

            def capture(draw):
                with direct.DrawScope(device) as frame:
                    draw.draw(frame)
                    if lights:
                        draws[len(models)].draw(frame)
                    tensor.copy_from_image(frame, image, pixels.view)
                    frame.submit().wait()
                return array("f", pixels.view.buffer.get_data())

            for i, draw in enumerate(draws[:len(models)]):
                rgba = capture(draw)
                center = (8 * 17 + 8) * 4
                r, g, b, a = rgba[center:center + 4]
                assert r > .1 and a == 1 and ((g == b == 0) if lights else min(g, b) > .1)
                if reference is None:
                    reference = rgba
                # Deferred shading packs roughness and IOR into half-float attachments.
                tolerance = .002 if mode == pyscene.ShadowMode.DEFERRED else 1e-5
                error = max(abs(x-y) for x, y in zip(rgba, reference))
                assert error < tolerance, (mode, i, error)
            if lights:
                # Confirm there was a visible shadow on the imported receiver.
                sun.casts_shadows = False
                unshadowed = capture(draws[len(models)-1])
                sun.casts_shadows = True
                assert max(lit - dark for lit, dark in zip(unshadowed, rgba)) > .1


def shadow_modes_test(device, holder):
    scene = pyscene.Scene()
    scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.STANDARD)
    shader = pyscene.ShaderGraph()
    shader.fragment(shader.pbr((.8, .8, .8), metallic=0, roughness=.5))
    pbr = scene.add_technique(shader).create_material()
    glass_shader = pyscene.ShaderGraph()
    glass_shader.fragment((0, 0, 1, .4), coverage="blended")
    glass = scene.add_technique(glass_shader).create_material()

    def square(material, radius, z):
        points = [(-radius, -radius, z), (radius, -radius, z), (radius, radius, z), (-radius, radius, z)]
        mesh = scene.add_triangle_mesh(points, [(0, 1, 2), (0, 2, 3)], normals=[(0, 0, 1)] * 4)
        return scene.add_apply().set(material).then(mesh)

    floor = square(pbr, 2, 0)
    occluder = square(pbr, .4, .9)
    translucent = square(glass, .65, .5)
    sun = scene.add_light(direction=(1, 0, -1), color=(1, 0, 0), intensity=2, casts_shadows=True)
    fill = scene.add_light(color=(0, 1, 0), intensity=1, casts_shadows=True)
    lights = [sun, fill, *(scene.add_light(intensity=0) for _ in range(8))]
    size = 49
    pixels = tensor.Tensor(holder, (size, size, 4), host_visible=True)

    def create(mode, light_nodes):
        scene.shadow_mode = mode
        image = holder.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
        render_pass = holder.add_render_pass(image)
        graph, receiver, caster, overlay, *_ = scene.create_drawables(
            holder, [floor, occluder, translucent, *light_nodes], render_pass)
        assert render_pass.subpass_count() == 3 + (graph.shadow_mode == pyscene.ShadowMode.DEFERRED)
        graph.camera((0, -3, 5), (0, 0, 0), (0, 0, 1))

        def draw(with_glass=False):
            with direct.DrawScope(device) as frame:
                receiver.draw(frame)
                caster.draw(frame)
                if with_glass:
                    overlay.draw(frame)
                tensor.copy_from_image(frame, image, pixels.view)
                frame.submit().wait()
            return tuple(struct.iter_unpack("=4f", pixels.view.buffer.get_data()))

        return graph, draw

    mode = pyscene.ShadowMode
    forward, draw_forward = create(mode.AUTO, lights[:9])
    deferred, draw_deferred = create(mode.AUTO, lights)
    assert forward.shadow_mode == mode.PER_LIGHT
    assert deferred.shadow_mode == mode.DEFERRED
    assert create(mode.PER_LIGHT, lights)[0].shadow_mode == mode.PER_LIGHT
    assert create(mode.DEFERRED, lights[:2])[0].shadow_mode == mode.DEFERRED
    no_shadows, draw_no_shadows = create(mode.NONE, lights)
    assert no_shadows.shadow_mode == mode.NONE

    unshadowed = draw_no_shadows(with_glass=True)
    sun.casts_shadows = fill.casts_shadows = False
    expected = draw_forward(with_glass=True)
    sun.casts_shadows = fill.casts_shadows = True
    assert max(abs(x - y) for left, right in zip(unshadowed, expected) for x, y in zip(left, right)) < 1e-5

    unblended = draw_forward()
    for with_glass in (False, True):
        a, b = draw_forward(with_glass), draw_deferred(with_glass)
        error = max(abs(x - y) for left, right in zip(a, b) for x, y in zip(left, right))
        assert error < .01, error
        if with_glass:
            assert any(color[2] - base[2] > .3 for color, base in zip(a, unblended))

    for light_type in (pyscene.LightType.DIRECTIONAL, pyscene.LightType.SPOT):
        if light_type == pyscene.LightType.SPOT:
            sun.type = light_type
            sun.position = (0, 0, 4)
            sun.direction = (0, 0, -1)
            sun.intensity = 16
        for draw in (draw_forward, draw_deferred):
            shadowed = draw()
            sun.casts_shadows = False
            unshadowed = draw()
            sun.casts_shadows = True
            # Disabling the red map exposes the casters' shadows while preserving the green light.
            assert any(lit[0] - dark[0] > .2 for dark, lit in zip(shadowed, unshadowed)), light_type
            assert max(abs(lit[1] - dark[1]) for dark, lit in zip(shadowed, unshadowed)) < 1e-5


def scene_changes_test(device, holder):
    check = unittest.TestCase()
    scene = pyscene.Scene()

    def triangle():
        return scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)],
                                       normals=[(0, 0, 1)] * 3, texcoords=[(0, 0), (1, 0), (.5, 1)])

    def material(color):
        return (scene.add_material("pbr").set_param("baseColorFactor", color)
                .set_param("roughnessFactor", .5).set_param("metallicFactor", 0))

    red, blue = material((1, 0, 0, 1)), material((0, 0, 1, 1))
    left_place = scene.add_transform().translate(-2, 0, 0)
    left = scene.add_apply().set(left_place).then(triangle())
    right_mesh = triangle()
    right = scene.add_container()
    for node in (scene.add_transform().translate(2, 0, 0), red, right_mesh):
        right.add(node)
    root = scene.add_container()
    for node in (scene.add_light("Sun"), left, right):
        root.add(node)
    builder = scene.add_renderer()
    with check.assertRaisesRegex(ValueError, "another scene"):
        builder.add_drawable(pyscene.Scene().add_container())
    drawable_id = builder.add_drawable(root)
    # Registers blue with the right mesh, without drawing it.
    builder.add_drawable(scene.add_apply().set(blue).then(right_mesh))
    image = holder.allocate_image(64, 32, format=direct.ImageFormat.RGBA_FLOAT32)
    render_pass = holder.add_render_pass(image)
    graph = builder.create(holder, render_pass)
    # The default technique and pbr draw into one subpass.
    assert render_pass.subpass_count() == 1
    drawable = graph.drawable(drawable_id)
    graph.camera((0, 0, 6), (0, 0, 0), (0, 1, 0))
    pixels = tensor.Tensor(holder, (32, 64, 4), host_visible=True)

    def render():
        with direct.DrawScope(device) as frame:
            drawable.draw(frame)
            tensor.copy_from_image(frame, image, pixels.view)
            submission = frame.submit()
        submission.wait()
        values = array("f", pixels.view.buffer.get_data())
        image_pixels = [tuple(values[i:i + 4]) for i in range(0, len(values), 4)]
        rows = [image_pixels[row * 64:(row + 1) * 64] for row in range(32)]
        return [p for row in rows for p in row[:32]], [p for row in rows for p in row[32:]]

    start = render()
    background = start[0][0]

    def coverage(half):
        return sum(pixel != background for pixel in half)

    assert render() == start
    assert coverage(start[0]) > 20 and coverage(start[1]) > 20

    # Transforms changed after the graph was created move what it draws.
    left_place.translate(0, 10, 0)
    moved = render()
    assert coverage(moved[0]) == 0 and moved[1] == start[1]
    left_place.translate(0, -10, 0)
    assert render() == start

    # So do added and removed children, and materials the graph already draws.
    root.remove(right)
    assert coverage(render()[1]) == 0
    root.add(right)
    assert render() == start
    for node in (red, right_mesh):
        right.remove(node)
    right.add(blue)
    right.add(right_mesh)
    recolored = render()
    assert recolored[0] == start[0] and recolored[1] != start[1]
    assert coverage(recolored[1]) == coverage(start[1])

    # A mesh the graph has no buffers for needs a new graph.
    stray = triangle()
    root.add(stray)
    with direct.DrawScope(device) as frame:
        with check.assertRaisesRegex(RuntimeError, "needs a new render graph"):
            drawable.draw(frame)
    root.remove(stray)
    assert render() == recolored


def structured_shader_render_test(device, holder):
    check = unittest.TestCase()
    rays = device.ray_scene(software=True)
    rays.add_instance(direct.RayGeometry.sphere((0, 0, 0), 1))
    rays.build()
    field = tensor.Tensor(holder, (2, 2, 2, 4))
    field.view.buffer.set_data(0, array("f", range(32)))
    bounds = ((-1, -1, -1), (1, 1, 1))
    scene = pyscene.Scene()
    shader = pyscene.ShaderGraph()
    volume = shader.field(field, bounds)
    center = shader.constant((0, 0, 0))
    gain = -shader.param("gain", -1.)

    def march(state):
        p, mass = state
        hit = shader.trace(rays, shader.ray(p, (0, 0, 1)))
        return p, mass + gain * volume.sample(p).w * hit.distance

    _, mass = shader.iterate((center, 0.), march, max_iterations=2)
    sample = volume.sample(center)
    shader.fragment(shader.rgba(mass, sample.xyz.y, shader.sqrt(sample.w-1), shader.visible(rays, center, (0, 0, 2))))
    program = shader.compile()
    check.assertEqual(program.glsl(direct.ShaderType.FRAGMENT).count("readonly buffer HfInput"), 1)
    material = scene.add_technique(program).create_material()
    mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
    image = holder.allocate_image(9, 9, format=direct.ImageFormat.RGBA_FLOAT32)
    graph, draw = scene.create_drawables(holder, [scene.add_apply().set(material).then(mesh)],
                                         holder.add_render_pass(image))
    graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
    dst = tensor.Tensor(holder, (9, 9, 4), host_visible=True)

    def render(drawable):
        with direct.DrawScope(device) as frame:
            drawable.draw(frame)
            tensor.copy_from_image(frame, image, dst.view)
            frame.submit().wait()
        return struct.unpack_from("=4f", dst.view.buffer.get_data(), 40*16)

    check.assertEqual(render(draw), (34, 15, 4, 0))
    field.view.buffer.set_data(0, array("f", [10.] * 32))
    check.assertEqual(render(draw), (20, 10, 3, 0))

    g = pyscene.ShaderGraph.fullscreen()
    color = g.field(field, bounds).sample((0, 0, 0))
    g.fragment(g.vec4(g.pixel, color.w, g.trace(rays, g.ray((0, 0, 0), (1, 0, 0))).distance))
    check.assertEqual(render(g.compile(holder, holder.add_render_pass(image))), (4.5, 4.5, 10, 1))


def ray_query_render_test(device, holder):
    check = unittest.TestCase()
    for software in (False, True):
        rays = holder.ray_scene(software=software)
        sphere = rays.add_instance(direct.RayGeometry.sphere((0, 0, 0), 1), material=2)
        rays.add_instance(direct.RayGeometry.box((-2, -2, 6), (2, 2, 7)), material=3)
        rays.build()
        shader = pyscene.ShaderGraph()
        ray = shader.ray(shader.camera_position(), shader.camera_ray())
        hit = shader.trace(rays, ray)
        bounce = shader.trace(rays, shader.ray(hit.position, shader.reflect(ray.direction, hit.normal)))
        clear = shader.visible(rays, ray.origin, (0, 0, -2))
        shader.fragment(shader.rgba(hit.material, bounce.material, clear, shader.param("alpha", .75)))
        program = shader.compile()
        check.assertEqual("GL_EXT_ray_query" in program.glsl(direct.ShaderType.FRAGMENT), rays.native)
        scene = pyscene.Scene()
        material = scene.add_technique(program).create_material()
        mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
        node = scene.add_apply().set(material).then(mesh)
        image = holder.allocate_image(9, 9, format=direct.ImageFormat.RGBA_FLOAT32)
        graph, drawable = scene.create_drawables(holder, [node], holder.add_render_pass(image))
        graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
        pixels = tensor.Tensor(holder, (9, 9, 4), host_visible=True)

        def center():
            with direct.DrawScope(device) as frame:
                drawable.draw(frame)
                tensor.copy_from_image(frame, image, pixels.view)
                submission = frame.submit()
            submission.wait()
            return struct.unpack_from("=4f", pixels.view.buffer.get_data(), 40 * 16)

        check.assertEqual(center(), (2, 3, 0, .75))
        move = linalg.Mat4f.identity()
        move[3].x = 4
        rays.set_transform(sphere, move)
        rays.build()
        check.assertEqual(center(), (-1, -1, 1, .75))


def shader_graph_render_test(device, holder):
    scene = pyscene.Scene()
    shader = pyscene.ShaderGraph()
    gain = shader.param("gain", .5)
    tint = shader.param("tint", (.8, .6, .4))
    opacity = shader.param("opacity", .9)
    bias = shader.param("bias", (.1, .05))
    uv = shader.attribute("texcoord") + shader.vec2(bias[0], 0)
    base = shader.texture("base", uv, fallback=(.25, .5, .75, 1))
    weights = shader.split(gain * tint)
    shader.fragment(shader.rgba(base[0] * weights[0], base[1] * weights[1],
                                base[2] * weights[2] + bias[1], opacity))
    program = shader.compile()
    assert program.texture_slots == ["base"]
    technique = scene.add_technique(program)
    untextured = technique.create_material()
    tex = scene.add_texture(scene.add_resource(b"P6\n1 1\n255\n\xff\x00\xff"))
    textured = technique.create_material().set_param("gain", 1).bind_texture("base", tex)
    points = [(-.9, -.8, 0), (.9, -.8, 0), (0, .8, 0)]
    mesh = scene.add_triangle_mesh(points, [(0, 1, 2)], texcoords=[(0, 0), (1, 0), (.5, 1)])
    missing_uv = scene.add_triangle_mesh(points, [(0, 1, 2)])
    with unittest.TestCase().assertRaisesRegex(ValueError, "required vertex attribute: texcoord"):
        scene.add_renderer().add_drawable(scene.add_apply().set(untextured).then(missing_uv))
    left = scene.add_apply().set(scene.add_transform().translate(-1, 0, 0)).set(untextured).then(mesh)
    right = scene.add_apply().set(scene.add_transform().translate(1, 0, 0)).set(textured).then(mesh)
    width, height = 66, 33
    image = holder.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    graph, left, right = scene.create_drawables(holder, [left, right], holder.add_render_pass(image))
    graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
    pixels = tensor.Tensor(holder, (height, width, 4), host_visible=True)
    with direct.DrawScope(device) as frame:
        left.draw(frame)
        right.draw(frame)
        tensor.copy_from_image(frame, image, pixels.view)
        submission = frame.submit()
    submission.wait()
    data = pixels.view.buffer.get_data()
    for x, expected in ((-1, (.1, .15, .2, .9)), (1, (.8, 0, .45, .9))):
        coord = graph.screen_coordinate(x, 0, 0)
        offset = (int(coord.y) * width + int(coord.x)) * 16
        actual = struct.unpack_from("=4f", data, offset)
        assert all(abs(a - b) < 1e-5 for a, b in zip(actual, expected)), (actual, expected)


def translucent_render_test(device, holder):
    check = unittest.TestCase()
    # Another pass paints a screen image that the scene samples as it draws in the same frame.
    # These channels are exact in an 8-bit image.
    paint_color = (.2, .6, 1, .4)
    screen = holder.allocate_image(4, 4)
    paint_pass = holder.add_render_pass(screen)
    paint_subpass = paint_pass.add_subpass()
    vertex = direct.Shader.compile(FULLSCREEN_VERTEX, direct.ShaderType.VERTEX)

    def painter(color):
        return fullscreen_pipeline(holder, paint_subpass, vertex, "#version 450\nlayout(location = 0) out vec4 color;\n"
                                   "void main() { color = vec4%s; }\n" % (color,))

    paint, erase = painter(paint_color), painter((0, 0, 0, 0))

    scene = pyscene.Scene()
    solid = pyscene.ShaderGraph()
    solid.fragment(solid.rgba(1, 0, 0, 1))
    red = scene.add_technique(solid).create_material()
    sampled = pyscene.ShaderGraph()
    sampled.fragment(sampled.texture("screen"), coverage="blended")
    program = sampled.compile()
    assert program.blended and program.texture_slots == ["screen"]
    glass = scene.add_technique(program)
    assert glass.blended and glass.texture_slots == ["screen"]
    data = glass.create_material().bind_texture("screen", screen)
    assert data.texture("screen").image is screen
    tint = pyscene.ShaderGraph()
    tint.fragment(tint.rgba(0, 1, 0, .5), coverage="blended")
    green = scene.add_technique(tint).create_material()
    with check.assertRaisesRegex(ValueError, "coverage must be"):
        pyscene.ShaderGraph().fragment((1, 1, 1, 1), coverage="additive")

    points = [(-1, -1, 0), (1, -1, 0), (0, 1, 0)]
    mesh = scene.add_triangle_mesh(points, [(0, 1, 2)], texcoords=[(0, 0), (1, 0), (.5, 1)])

    def layer(material, z):
        return scene.add_apply().set(scene.add_transform().translate(0, 0, z)).set(material).then(mesh)

    # Exercise the same layers within one drawable and as independent drawables.
    near_node, middle_node = layer(green, 1), layer(data, 0)
    front = scene.add_container()
    for node in (near_node, middle_node):
        front.add(node)
    back_node = layer(red, -1)
    width, height = 33, 33
    image = holder.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    render_pass = holder.add_render_pass(image)
    graph, front, back, near, middle = scene.create_drawables(
        holder, [front, back_node, near_node, middle_node], render_pass)
    assert render_pass.subpass_count() == 2
    graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
    pixels = tensor.Tensor(holder, (height, width, 4), host_visible=True)

    def render(*drawables, target=image, painter=paint, record=None):
        with direct.DrawScope(device) as frame:
            frame.pipeline(painter)
            frame.draw_vertices(3)
            for drawable in drawables:
                drawable.draw(frame)
            if record is not None:
                record(frame)
            tensor.copy_from_image(frame, target, pixels.view)
            submission = frame.submit()
        submission.wait()
        values = pixels.view.buffer.get_data()
        center = struct.unpack_from("=4f", values, ((height // 2) * width + width // 2) * 16)
        corner = struct.unpack_from("=4f", values, 0)
        return center, corner

    def over(top, below):
        alpha = top[3]
        return tuple(t * alpha + b * (1 - alpha) for t, b in zip(top[:3], below[:3])) + (
            alpha + below[3] * (1 - alpha),)

    center, background = render(front, back)
    expected = over((0, 1, 0, .5), over(paint_color, (1, 0, 0, 1)))
    assert all(abs(a - b) < 1e-5 for a, b in zip(center, expected)), (center, expected)
    for drawables in ((near, back, middle), (middle, near, back)):
        center, _ = render(*drawables)
        assert all(abs(a - b) < 1e-5 for a, b in zip(center, expected)), (center, expected)

    # The frame owns the queued draws after their graph and resource group are released.
    target_pass = holder.add_render_pass(image)

    def draw_temporary_graph(frame):
        group = holder.add_resource_group()
        graph, *drawables = scene.create_drawables(group, [near_node, back_node, middle_node], target_pass)
        graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
        for drawable in drawables:
            drawable.draw(frame)

    def switch_pass(frame):
        draw_temporary_graph(frame)
        # The queued draws must use the screen before this later pass clears it.
        frame.pipeline(erase)
        frame.draw_vertices(3)

    center, _ = render(record=switch_pass)
    assert all(abs(a - b) < 1e-5 for a, b in zip(center, expected)), (center, expected)

    # Without the solid triangle, the translucent ones composite over the background.
    center, _ = render(front)
    expected = over((0, 1, 0, .5), over(paint_color, background))
    assert all(abs(a - b) < 1e-5 for a, b in zip(center, expected)), (center, expected)
    # The camera can reverse which mesh is behind the other.
    graph.camera((0, 0, -5), (0, 0, 0), (0, 1, 0))
    center, _ = render(middle, near)
    expected = over(paint_color, over((0, 1, 0, .5), background))
    assert all(abs(a - b) < 1e-5 for a, b in zip(center, expected)), (center, expected)

    # A program finds an imported placeholder image by name and samples another pass's target instead.
    imported = pyscene.Scene()
    model = imported.load_blender(ASSETS.resolve().parent / "tests" / "assets" / "blender" / "translucent.blend")
    placeholder, = (node for node in imported.all if isinstance(node, pyscene.Texture) and node.name == "RT | Screen")
    display, = (node for node in imported.all if isinstance(node, pyscene.Material) and node.name == "Screen")
    assert display.technique().blended and display.technique().texture_slots == ["tex_1"]
    assert display.texture("tex_1") is placeholder and placeholder.image is None
    # Blender's default view transform is AgX, and the graph adds a view subpass for it.
    assert imported.view_settings == pyscene.ViewSettings(pyscene.ViewTransform.AGX)
    view = holder.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    view_pass = holder.add_render_pass(view)
    graph, drawable = imported.create_drawables(holder, [model], view_pass)
    assert view_pass.subpass_count() == 3 and graph.view_settings == imported.view_settings
    graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
    magenta, background = render(drawable, target=view)
    assert magenta[3] == 1 and magenta[0] > magenta[1] + .1 and magenta[2] > magenta[1] + .1, magenta
    placeholder.image = screen
    graph, drawable = imported.create_drawables(holder, [model], holder.add_render_pass(view))
    graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
    blue, _ = render(drawable, target=view)
    # The screen's alpha of 0.4 lets the opaque background through, and it composites to opaque.
    assert blue[2] > blue[0] + .1 and blue[3] == 1, blue
    assert render(drawable, target=view, painter=erase) == (background, background)

    # A graph cannot sample the target it draws into.
    own = pyscene.Scene()
    texture = own.add_texture(image)
    assert texture.image is image
    with check.assertRaisesRegex(RuntimeError, "GPU image"):
        texture.image_resource()
    material = own.add_technique(program).create_material().bind_texture("screen", texture)
    triangle = own.add_triangle_mesh(points, [(0, 1, 2)], texcoords=[(0, 0), (1, 0), (.5, 1)])
    with check.assertRaisesRegex(ValueError, "draws into"):
        own.create_drawables(holder, [own.add_apply().set(material).then(triangle)], render_pass)
    with check.assertRaisesRegex(ValueError, "no scene resource"):
        texture.image = None

    # A subpass followed by another cannot take a translucent subpass after it, unless it is given one.
    shared = holder.add_render_pass(image)
    first, overlay = shared.add_subpass(), shared.add_subpass()
    builder = scene.add_renderer()
    drawable_id = builder.add_drawable(layer(data, 0))
    with check.assertRaisesRegex(RuntimeError, "subpass after the scene subpass"):
        builder.create(holder, first)
    with check.assertRaisesRegex(ValueError, "must follow"):
        builder.create(holder, overlay, first)
    graph = builder.create(holder, first, overlay)
    assert shared.subpass_count() == 2
    graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
    white = fullscreen_pipeline(holder, overlay, vertex,
                                "#version 450\nlayout(location = 0) out vec4 color;\nvoid main() { color = vec4(1); }\n")

    def draw_overlay(frame):
        frame.pipeline(white)
        frame.draw_vertices(3)

    # Direct drawing in the shared subpass follows the blended draws already queued there.
    assert render(graph.drawable(drawable_id), record=draw_overlay) == ((1, 1, 1, 1),) * 2


def srgb_encode(value):
    value = min(max(value, 0.0), 1.0)
    return 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055


def srgb_decode(value):
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def view_transform_test(device, holder):
    check = unittest.TestCase()
    T = pyscene.ViewTransform
    settings = pyscene.ViewSettings(T.AGX, exposure=1)
    assert settings.replace(gamma=2) == pyscene.ViewSettings(T.AGX, 1, 2) and settings.gamma == 1
    with check.assertRaises(AttributeError):
        settings.exposure = 2
    assert pyscene.Scene().view_settings == pyscene.ViewSettings(T.NONE)

    image = holder.allocate_image(8, 8, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (8, 8, 4), host_visible=True)

    def graph_of(color, view, alpha=1):
        scene = pyscene.Scene()
        scene.view_settings = view
        shader = pyscene.ShaderGraph()
        shader.fragment(shader.rgba(*color, alpha), coverage="blended" if alpha < 1 else "solid")
        triangle = scene.add_triangle_mesh([(-10, -10, 0), (10, -10, 0), (0, 10, 0)], [(0, 1, 2)])
        node = scene.add_apply().set(scene.add_technique(shader).create_material()).then(triangle)
        render_pass = holder.add_render_pass(image)
        graph, drawable = scene.create_drawables(holder, [node], render_pass)
        graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
        return graph, drawable, render_pass

    def draw(drawable, between=None):
        with direct.DrawScope(device) as frame:
            drawable.draw(frame)
            if between:
                between(frame)
                drawable.draw(frame)
            tensor.copy_from_image(frame, image, pixels.view)
            submission = frame.submit()
        submission.wait()
        return struct.unpack_from("=4f", pixels.view.buffer.get_data(), (4 * 8 + 4) * 16)

    def render(color, view):
        return draw(graph_of(color, view)[1])

    # Without a view transform, a float target keeps light brighter than 1.
    graph, drawable, render_pass = graph_of((4, 2, .5), pyscene.ViewSettings())
    assert render_pass.subpass_count() == 1 and draw(drawable) == (4, 2, .5, 1)
    with check.assertRaisesRegex(RuntimeError, "without a view transform"):
        graph.view_settings = pyscene.ViewSettings(T.STANDARD)

    # Blender's own sRGB display values for these colors of light, from its OpenColorIO configuration.
    blender = {
        T.AGX: {(.18, .18, .18): (.4613, .4613, .4613), (2.88, 2.88, 2.88): (.8863, .8863, .8863),
                (4, .5, .1): (.9772, .6975, .6122), (.05, .3, 2): (.4763, .6301, .8919),
                (.02, .9, .05): (.4379, .756, .3754)},
        T.KHRONOS_PBR_NEUTRAL: {(.18, .18, .18): (.4113, .4113, .4113), (2.88, 2.88, 2.88): (.989, .989, .989),
                                (4, .5, .1): (.9925, .6524, .5963), (.05, .3, 2): (.4009, .5266, .982),
                                (.02, .9, .05): (.0873, .9255, .211)},
        T.STANDARD: {(.18, .18, .18): (srgb_encode(.18),) * 3, (4, .5, .1): (1, srgb_encode(.5), srgb_encode(.1))},
    }
    # Levels of 255 that each transform may differ from Blender by: AgX is fitted to Blender's lookup table.
    tolerance = {T.AGX: 4, T.KHRONOS_PBR_NEUTRAL: 2, T.STANDARD: .5}
    for transform, expected in blender.items():
        for light, display in expected.items():
            got = render(light, pyscene.ViewSettings(transform))
            error = max(abs(srgb_encode(g) - d) * 255 for g, d in zip(got, display))
            assert error <= tolerance[transform] and got[3] == 1, (transform, light, got, display)

    # Exposure scales light in stops before the transform; gamma applies to the encoded result.
    graph, drawable, render_pass = graph_of((.18, .18, .18), pyscene.ViewSettings(T.AGX, exposure=2))
    assert render_pass.subpass_count() == 2
    with direct.DrawScope(device) as frame:
        drawable.draw(frame)
        gpu = frame.enable_profiling()
        submission = frame.submit()
    report = submission.profile()
    assert submission.ready() and (report.gpu_milliseconds is not None) == gpu
    if gpu:
        assert [entry.label for entry in report.passes] == ["forward", "view transform"]
    brighter = draw(drawable)
    assert all(abs(a - b) < 1e-5 for a, b in zip(brighter, render((.72, .72, .72), pyscene.ViewSettings(T.AGX))))
    graph.view_settings = pyscene.ViewSettings(T.STANDARD, gamma=2)
    gamma = draw(drawable)
    assert abs(gamma[0] - srgb_decode(srgb_encode(.18) ** .5)) < 1e-3, gamma
    graph.view_settings = pyscene.ViewSettings(T.STANDARD, exposure=-1)
    assert abs(draw(drawable)[0] - .09) < 1e-4  # the scene's light passes through a 16-bit float
    with check.assertRaisesRegex(RuntimeError, "cannot change to none|but not to none"):
        graph.view_settings = pyscene.ViewSettings()
    with check.assertRaisesRegex(ValueError, "gamma"):
        graph.view_settings = pyscene.ViewSettings(T.AGX, gamma=0)
    with check.assertRaisesRegex(ValueError, "exposure"):
        graph.view_settings = pyscene.ViewSettings(T.AGX, exposure=float("inf"))
    assert graph.view_settings == pyscene.ViewSettings(T.STANDARD, exposure=-1)

    # Translucent light blends in the float attachment before the transform clips it: 3 at half coverage
    # over black is 1.5, which clips to 1, where clipping before blending would give 0.5.
    graph, drawable, render_pass = graph_of((3, 3, 3), pyscene.ViewSettings(T.STANDARD), alpha=.5)
    assert render_pass.subpass_count() == 3 and draw(drawable) == (1, 1, 1, 1)
    graph.view_settings = pyscene.ViewSettings(T.STANDARD, exposure=-2)
    assert all(abs(c - .375) < 1e-3 for c in draw(drawable)[:3])

    # Drawing the graph again after another pass begins its pass again, and that draw needs the view too.
    other = holder.add_render_pass(holder.allocate_image(8, 8))
    vertex = direct.Shader.compile(FULLSCREEN_VERTEX, direct.ShaderType.VERTEX)
    paint = fullscreen_pipeline(holder, other.add_subpass(), vertex,
                                "#version 450\nlayout(location = 0) out vec4 color;\nvoid main() { color = vec4(1); }\n")

    def paint_other(frame):
        frame.pipeline(paint)
        frame.draw_vertices(3)

    graph, drawable, _ = graph_of((4, 2, 1), pyscene.ViewSettings(T.AGX))
    once = draw(drawable)
    assert max(once[:3]) < 1 and draw(drawable, paint_other) == once

    # A graph's view subpass follows its scene subpasses, which must end their pass.
    scene = pyscene.Scene()
    scene.view_settings = pyscene.ViewSettings(T.AGX)
    shader = pyscene.ShaderGraph()
    shader.fragment(shader.rgba(1, 1, 1, 1))
    node = scene.add_apply().set(scene.add_technique(shader).create_material()).then(
        scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)]))
    shared = holder.add_render_pass(holder.allocate_image(8, 8))
    first, _ = shared.add_subpass(), shared.add_subpass()
    builder = scene.add_renderer()
    builder.add_drawable(node)
    with check.assertRaisesRegex(RuntimeError, "after the scene subpasses"):
        builder.create(holder, first)


def color_format_test(device, holder):
    # An intermediate attachment in a float format carries values above 1 to a later subpass.
    check = unittest.TestCase()
    image = holder.allocate_image(4, 4, format=direct.ImageFormat.RGBA_FLOAT32)
    render_pass = holder.add_render_pass(image)
    bright, halve = render_pass.add_subpass(), render_pass.add_subpass()
    bright.color_format(direct.ImageFormat.RGBA_FLOAT16)
    halve.wait_for(bright)
    vertex = direct.Shader.compile(FULLSCREEN_VERTEX, direct.ShaderType.VERTEX)
    write = fullscreen_pipeline(holder, bright, vertex, "#version 450\nlayout(location = 0) out vec4 color;\n"
                                "void main() { color = vec4(3, 1.5, 0.25, 1); }\n")
    inputs = holder.add_descriptor_set()
    inputs.add_input_attachment(direct.PipelineAttachmentType.COLOR)
    previous = inputs.create()
    read = fullscreen_pipeline(holder, halve, vertex, """#version 450
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput previous;
layout(location = 0) out vec4 color;
void main() { color = subpassLoad(previous) * 0.5; }
""", previous)
    pixels = tensor.Tensor(holder, (4, 4, 4), host_visible=True)
    with direct.DrawScope(device) as frame:
        frame.pipeline(write)
        frame.draw_vertices(3)
        frame.pipeline(read)
        frame.descriptor_set(0, previous)
        frame.draw_vertices(3)
        tensor.copy_from_image(frame, image, pixels.view)
        submission = frame.submit()
    submission.wait()
    assert struct.unpack_from("=4f", pixels.view.buffer.get_data(), 0) == (1.5, .75, .125, .5)

    # The last subpasses draw into the target, in its format, and subpasses that share an attachment agree.
    last = holder.add_render_pass(holder.allocate_image(4, 4))
    last.add_subpass().color_format(direct.ImageFormat.RGBA_FLOAT16)
    with check.assertRaisesRegex(RuntimeError, "target's format"):
        last.finalize()
    mixed = holder.add_render_pass(holder.allocate_image(4, 4))
    a, b, c = mixed.add_subpass(), mixed.add_subpass(), mixed.add_subpass()
    a.color_format(direct.ImageFormat.RGBA_FLOAT16)
    b.color_format(direct.ImageFormat.RGBA32)
    c.wait_for(b)
    with check.assertRaisesRegex(RuntimeError, "same color format"):
        mixed.finalize()
    with check.assertRaisesRegex(RuntimeError, "finalized"):
        render_pass.get_subpass(0).color_format(direct.ImageFormat.RGBA32)


def shader_node_render_test(device, holder):
    scene = pyscene.Scene()
    shader = pyscene.ShaderGraph()
    space = pyscene.ShaderSpace
    local = shader.object_position()
    shader.vertex_position(shader.vec4(local[0], local[1], local[2] + .5, 1))
    world = shader.world_position()
    view = shader.view_position()

    def squared_error(value, expected):
        delta = value - expected
        return shader.dot(delta, delta)

    point_error = (squared_error(local, (0, 0, 0)) + squared_error(world, (1, -.5, 4))
                   + squared_error(view, (0, 0, -5))
                   + squared_error(shader.attribute("position"), (1, -.5, 2))
                   + squared_error(shader.transform_point(local, target=space.VIEW), (0, 0, -7))
                   + squared_error(shader.transform_point(view, space.VIEW, space.OBJECT), (0, 0, .5))
                   + squared_error(shader.transform_point(view, space.VIEW, space.WORLD), (1, -.5, 4)))
    normal = shader.transform_normal(shader.attribute("normal", raw=True))
    direction = shader.transform_direction((1, 1, 1))
    vector_error = (squared_error(direction, (2, 3, 4))
                    + squared_error(normal, (.5, 1 / 3, .25))
                    + squared_error(shader.attribute("normal"), (.5, 1 / 3, .25))
                    + squared_error(shader.normalize(direction), (2 / 29**.5, 3 / 29**.5, 4 / 29**.5))
                    + squared_error(shader.cross((1, 0, 0), (0, 1, 0)), (0, 0, 1))
                    + squared_error(shader.reflect((1, 0, -1), (0, 0, 1)), (1, 0, 1)))

    x = world[0] - 1.25
    floor = shader.floor(shader.vec3(x, x + 1, x + 2))
    fract = shader.fract(x)
    mod = shader.mod(x, 2)
    clamp = shader.clamp(shader.vec3(x, x + 1, x + 2), 0, 1)
    step = shader.step(.5, fract)
    smooth = shader.smoothstep(0, 1, 1 - fract)
    math_error = (squared_error(floor, (-1, 0, 1)) + squared_error(clamp, (0, .75, 1))
                  + squared_error(shader.vec3(fract, mod, step), (.75, 1.75, 1))
                  + (smooth - .15625) * (smooth - .15625))
    shader.fragment(shader.rgba(point_error, vector_error, math_error, shader.fwidth(world)[0]))

    material = scene.add_technique(shader).create_material()
    mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)],
                                   normals=[(1, 1, 1)] * 3)
    transform = scene.add_transform().scale(2, 3, 4).translate(1, -.5, 2)
    node = scene.add_apply().set(transform).set(material).then(mesh)
    size = 33
    image = holder.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
    graph, drawable = scene.create_drawables(holder, [node], holder.add_render_pass(image))
    graph.camera((1, -.5, 9), (1, -.5, 4), (0, 1, 0))
    pixels = tensor.Tensor(holder, (size, size, 4), host_visible=True)
    with direct.DrawScope(device) as frame:
        drawable.draw(frame)
        tensor.copy_from_image(frame, image, pixels.view)
        submission = frame.submit()
    submission.wait()
    actual = struct.unpack_from("=4f", pixels.view.buffer.get_data(), (size * (size // 2) + size // 2) * 16)
    assert all(abs(error) < 1e-5 for error in actual[:3]), actual
    assert abs(actual[3] - 10 * tan(pi / 8) / size) < 1e-5, actual


def procedural_node_render_test(device, holder):
    """Procedural textures at fixed points match Blender 5.3's Noise and Wave Texture nodes."""
    shader = pyscene.ShaderGraph()
    p, q = (.3, .7, 1.1), (-2.2, .45, -.8)

    def squared_error(value, expected):
        delta = value - expected
        return shader.dot(delta, delta) if isinstance(expected, tuple) else delta * delta

    noise_error = (
        squared_error(shader.noise(p, scale=3, detail=2)[0], .4546571)
        + squared_error(shader.noise(q, scale=3, detail=2)[0], .4456905)
        + squared_error(shader.noise(q, scale=5, detail=2.5, roughness=.6, lacunarity=2.3, distortion=1.5,
                                     normalize=False)[0], .2030634)
        + squared_error(shader.noise(p, scale=2.5, detail=3)[1], (.4446111, .5617366, .6418252)))
    wave_error = (
        squared_error(shader.wave(p, scale=.65, distortion=13, detail=5, detail_scale=2.2,
                                  direction="diagonal"), .09622005)
        + squared_error(shader.wave(q, scale=1.3, distortion=2, detail=1.5, phase=.3, type="rings",
                                    direction="spherical", profile="saw"), .9353428)
        + squared_error(shader.wave(q, scale=1.1, direction="z", profile="triangle"), .397758))

    stops = [(.2, (1, .1, .3)), (.45, (.2, .9, .5, .4)), (.45, (0, .3, 1, .8)), (.8, (.7, .7, .1, .2))]
    linear, linear_alpha = shader.color_ramp(.3, stops)
    upper, _ = shader.color_ramp(.5, stops)
    ease, _ = shader.color_ramp(.3, stops, interpolation="ease")
    constant, constant_alpha = shader.color_ramp(.6, stops, interpolation="constant")
    ramp_error = (squared_error(linear, (.68, .42, .38)) + squared_error(linear_alpha, .76)
                  + squared_error(upper, (.1, .3 + .4 / 7, 1 - .9 / 7))
                  + squared_error(ease[1], .1 + .8 * .352)
                  + squared_error(constant, (0, .3, 1)) + squared_error(constant_alpha, .8)
                  + squared_error(shader.color_ramp(.1, stops)[0], (1, .1, .3))
                  + squared_error(shader.color_ramp(.9, stops)[0], (.7, .7, .1)))

    ranges = dict(from_min=.35, from_max=.65, to_min=2, to_max=-1)
    map_error = (squared_error(shader.map_range(.5, **ranges), .5)
                 + squared_error(shader.map_range(.9, **ranges), -1)
                 + squared_error(shader.map_range(.9, clamp=False, **ranges), -3.5)
                 + squared_error(shader.map_range(.5, interpolation="stepped", steps=3, **ranges), 0)
                 + squared_error(shader.map_range(.44, interpolation="smoothstep", **ranges), 1.352)
                 + squared_error(shader.map_range(.44, interpolation="smootherstep", **ranges), 1.51076)
                 # An empty source range gives 0, as in Cycles and EEVEE.
                 + squared_error(shader.map_range(.5, .5, .5, to_min=3), 0))
    shader.fragment(shader.rgba(noise_error, wave_error, ramp_error, map_error))

    scene = pyscene.Scene()
    material = scene.add_technique(shader).create_material()
    mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
    size = 9
    image = holder.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
    graph, drawable = scene.create_drawables(holder, [scene.add_apply().set(material).then(mesh)],
                                             holder.add_render_pass(image))
    graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
    pixels = tensor.Tensor(holder, (size, size, 4), host_visible=True)
    with direct.DrawScope(device) as frame:
        drawable.draw(frame)
        tensor.copy_from_image(frame, image, pixels.view)
        submission = frame.submit()
    submission.wait()
    actual = struct.unpack_from("=4f", pixels.view.buffer.get_data(), (size * (size // 2) + size // 2) * 16)
    assert all(error < 1e-9 for error in actual), actual


def physics_coupling_test(device, holder):
    check = unittest.TestCase()

    def read(view):
        data = view.buffer.get_data(view.offset, view.byte_size)
        return struct.unpack(f"={len(data) // 4}f", data)

    cells = 8
    stride = cells + 1
    points = [(x / cells - .5, y / cells - .5, 0) for y in range(stride) for x in range(stride)]
    faces = []
    for y in range(cells):
        for x in range(cells):
            i = y * stride + x
            faces.extend(((i, i + 1, i + stride + 1), (i, i + stride + 1, i + stride)))
    pins = [0, cells, stride * cells, stride * stride - 1]
    patch = geom.TriangleMesh(points, faces)
    size = (.31, .24, .18)
    proxy = geom.PolygonMesh.cuboid(*size)
    x, y, z = size
    mass = .25
    inertia = tuple(mass * v / 12 for v in (y*y + z*z, z*z + x*x, x*x + y*y))
    properties = physics.MassProperties.from_mesh(proxy, mass)
    assert max(abs(a-b) for a, b in zip(properties.inertia, inertia)) < 1e-7
    assert hypot(*properties.center) < 1e-7
    offset = (.2, -.3, .4)
    rotated = proxy.edit().rotate((0, 0, 1), pi / 4).translate(offset).finish().to_triangle_mesh()
    rotated_properties = physics.MassProperties.from_mesh(rotated, mass)
    assert max(abs(a-b) for a, b in zip(rotated_properties.center, offset)) < 1e-7
    assert abs(rotated_properties.inertia_products[0] - (inertia[0] - inertia[1]) / 2) < 1e-7
    field = geom.SignedDistanceField.from_mesh(proxy, voxel_size=.025, padding=.06)
    with check.assertRaisesRegex(ValueError, "margin must fit"):
        physics.SDFCollider(field, margin=.5)

    for use_sdf in (False, True):
        model = physics.Model(gravity=(0, 0, 0))
        shell = model.add_shell(patch, physics.ElasticMaterial(young_modulus=700000), thickness=.002)
        model.pin_vertices(shell, pins)
        start = (.12, .07, .24)
        if use_sdf:
            box = model.add_rigid(physics.SDFCollider(field, margin=.005), position=start,
                                  mass_properties=properties)
        else:
            box = model.add_rigid(physics.Box(size), mass=mass, position=start)
        world = model.compile(holder, solver=physics.AVBD(iterations=8), batch_size=2)
        initial_positions = read(world.positions(shell, instance=1))
        initial_pose = read(world.pose(box, instance=1))
        world.set_rigid_state(box, physics.Pose(start), linear_velocity=(0, 0, -1.5))
        for _ in range(56):
            world.step(1 / 240)
        pose = read(world.pose(box))
        deformed = read(world.positions(shell))
        assert all(isfinite(v) for v in (*pose, *deformed))
        assert min(deformed[2::3]) < -.015
        assert hypot(*pose[3:6]) > .002 and abs(hypot(*pose[3:]) - 1) < 1e-5
        # An uncoupled box would be below -0.1 m after these steps.
        assert pose[2] > -.01
        for pin in pins:
            assert deformed[3*pin:3*pin+3] == initial_positions[3*pin:3*pin+3]
        assert read(world.pose(box, instance=1)) == initial_pose
        assert max(abs(a-b) for a, b in zip(read(world.positions(shell, instance=1)), initial_positions)) < 1e-6
        world.reset([0])
        assert read(world.pose(box)) == initial_pose
        assert read(world.positions(shell)) == initial_positions

    # Contact excites the constrained axes of a light driven arm.
    model = physics.Model(gravity=(0, 0, 0))
    shell = model.add_shell(patch, physics.ElasticMaterial(young_modulus=320_000), thickness=.002)
    model.pin_vertices(shell, pins)
    arm = model.add_rigid(physics.Box((.60, .15, .09)), mass=.26, position=(0, 0, .18))
    hinge = model.add_joint(physics.JointType.HINGE, None, arm, anchor=(-.27, 0, .18), axis=(0, 1, 0))
    model.add_motor(hinge, max_effort=.21)
    world = model.compile(holder)
    world.set_motor_commands([.75])
    for _ in range(96):
        world.step(1 / 240, substeps=2)
    angle, rate = read(world.joint_state(hinge))
    deformed = read(world.positions(shell))
    assert all(isfinite(value) for value in (*read(world.pose(arm)), *deformed, angle, rate))
    assert .15 < angle < .6 and min(deformed[2::3]) < -.01

    # An isolated collision should keep the two bodies separated and exchange momentum.
    model = physics.Model(gravity=(0, 0, 0))
    a = model.add_rigid(physics.Sphere(.1), mass=.4)
    b = model.add_rigid(physics.Sphere(.1), mass=.6)
    world = model.compile(holder, solver=physics.AVBD(iterations=24))
    world.set_rigid_state(a, physics.Pose((-.13, 0, 0)), linear_velocity=(.6, 0, 0))
    world.set_rigid_state(b, physics.Pose((.13, 0, 0)), linear_velocity=(-.2, 0, 0))
    for _ in range(48):
        world.step(1 / 240)
    va, vb = read(world.rigid_velocity(a))[0], read(world.rigid_velocity(b))[0]
    assert va < .3 and vb > 0
    assert abs(.4*va + .6*vb - .12) < .002, (va, vb)
    assert read(world.pose(b))[0] - read(world.pose(a))[0] > .199

    # A pinned tetrahedron follows a prescribed rigid anchor, with physics and draw
    # reading and writing the same vertex storage in a single Vulkan frame.
    model = physics.Model(gravity=(0, 0, 0))
    v = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    solid = model.add_solid(v, [(0, 1, 2, 3)], physics.ElasticMaterial(young_modulus=25000))
    model.pin_vertices(solid, [0, 1, 2])
    anchor = model.add_kinematic(physics.Sphere(.02), position=(0, 0, 1.3))
    model.attach_vertex(solid, 3, anchor, (0, 0, -.3))
    world = model.compile(holder)
    old = read(world.positions(solid))
    world.set_kinematic_pose(anchor, physics.Pose((0, 0, 1.36)))
    scene = pyscene.Scene()
    mesh = scene.add_triangle_mesh(v, [(0, 1, 3), (0, 3, 2), (1, 2, 3), (0, 2, 1)])
    shader = pyscene.ShaderGraph()
    shader.fragment((.25, .5, .75, 1))
    node = scene.add_apply().set(scene.add_technique(shader).create_material()).then(mesh)
    builder = scene.add_renderer()
    drawable = builder.add_drawable(node)
    builder.bind_vertex_buffer(mesh, "position", world.positions(solid))
    width, height = 32, 24
    image = holder.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    graph = builder.create(holder, holder.add_render_pass(image))
    graph.camera((2, -3, 2), (.3, .3, .4))
    capture = tensor.Tensor(holder, (height, width, 4), host_visible=True)
    with direct.DrawScope(device) as frame:
        world.record(frame, 1 / 240, substeps=4)
        graph.drawable(drawable).draw(frame)
        tensor.copy_from_image(frame, image, capture.view)
        submission = frame.submit()
    submission.wait()
    result = read(world.positions(solid))
    assert result[:9] == old[:9] and abs(result[11] - 1.06) < .002, result
    assert max(read(capture.view)[0::4]) >= .25


def rigging_render_test(device, holder, render_pass=None):
    # Two joints with a non-joint ancestor, inverse binds, and quantized weights.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        data = bytearray()
        views, accessors = [], []

        def accessor(fmt, values, component, kind, count, **metadata):
            chunk = struct.pack("<" + fmt, *values)
            data.extend(b"\0" * (-len(data) % 4))
            views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(chunk)))
            data.extend(chunk)
            accessors.append(dict(bufferView=len(views) - 1, componentType=component,
                                  type=kind, count=count, **metadata))
            return len(accessors) - 1

        positions = accessor("9f", [0, 0, 0, 1, 0, 0, 0, 1, 0], 5126, "VEC3", 3,
                             min=[0, 0, 0], max=[1, 1, 0])
        normals = accessor("9f", [0, 0, 1] * 3, 5126, "VEC3", 3)
        texcoords = accessor("6f", [0, 0, 1, 0, 0, 1], 5126, "VEC2", 3)
        joints = accessor("12B", [0, 1, 0, 0] * 3, 5121, "VEC4", 3)
        weights = accessor("12B", [255, 0, 0, 0, 0, 255, 0, 0, 127, 128, 0, 0], 5121, "VEC4", 3,
                           normalized=True)
        indices = accessor("3H", [0, 1, 2], 5123, "SCALAR", 3)

        def inverse_bind(up):
            return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -0.25, -up, 0, 1]

        binds = accessor("32f", inverse_bind(0.25) + inverse_bind(1.25), 5126, "MAT4", 2)
        document = dict(asset=dict(version="2.0"), scenes=[dict(nodes=[0, 3])],
                        nodes=[dict(translation=[0.25, 0.25, 0], children=[1]),
                               dict(name="root", children=[2]),
                               dict(name="child", translation=[0, 1, 0]),
                               dict(mesh=0, skin=0, translation=[2, 0, 0])],
                        skins=[dict(joints=[1, 2], inverseBindMatrices=binds)],
                        meshes=[dict(primitives=[dict(indices=indices, attributes=dict(
                            POSITION=positions, NORMAL=normals, TEXCOORD_0=texcoords,
                            JOINTS_0=joints, WEIGHTS_0=weights))])],
                        buffers=[dict(byteLength=len(data), uri="rig.bin")], bufferViews=views, accessors=accessors)
        (path / "rig.bin").write_bytes(data)
        (path / "rig.gltf").write_text(json.dumps(document), encoding="utf-8")
        scene = pyscene.Scene()
        node = scene.load_gltf(path / "rig.gltf")

    builder = scene.add_renderer()
    ids = [builder.add_drawable(node) for _ in range(4)]
    graph = builder.create(holder, render_pass)
    cpu, gpu, external, rest = (graph.rig(identifier) for identifier in ids)
    assert cpu.joint_names == ["root", "child"]
    assert cpu.joint_parents == [-1, 0]
    assert cpu.joint_parent_transforms[0][3] == [0.25, 0, 0.25, 1]
    pose = cpu.joint_pose("child")
    pose.translation = (0, 0, 1.5)
    pose.rotation = (0, 0, 0.5 ** 0.5, 0.5 ** 0.5)
    cpu.set_joint_pose("child", pose)
    assert rest.joint_pose("child").translation == [0, 0, 1]

    pose_offset = 256
    pose_storage = holder.allocate_buffer(pose_offset + 80)
    pose_source = tensor.TensorView(pose_storage, (2, 10), offset=pose_offset)
    values = []
    for name in cpu.joint_names:
        p = cpu.joint_pose(name)
        values.extend(p.translation + p.rotation + p.scale)
    pose_storage.set_data(pose_source.offset, struct.pack("=20f", *values))
    pose_input = tensor.input("pose", (2, 10))
    write_pose = tensor.compile(holder, [pose_input], [pose_input])
    points = tensor.input("points", (3, 3))
    copy_points = tensor.compile(holder, [points], [points])
    outputs = [tensor.Tensor(holder, (3, 3), host_visible=True) for _ in ids]
    normal_output = tensor.Tensor(holder, (3, 3), host_visible=True)

    check = unittest.TestCase()
    invalid_poses = (
        tensor.TensorView(pose_storage, (20,)),
        tensor.TensorView(pose_storage, (2, 10), dtype=hotfish.DType.uint32),
        tensor.TensorView(pose_storage, (2, 10), strides=(11, 1)),
    )
    first_pose = None
    for _ in range(device.frame_slot_count() + 1):
        if isinstance(device, direct.Window):
            device.poll_events()
        with direct.DrawScope(device) as frame:
            pose = gpu.pose_view(frame)
            assert pose.dtype == hotfish.DType.float32
            assert pose.shape == [2, 10] and pose.strides == [10, 1] and pose.byte_size == 80
            if first_pose is None:
                first_pose = pose
                for invalid in invalid_poses:
                    with check.assertRaisesRegex(ValueError, "packed float32"):
                        external.record(frame, pose=invalid)
                with check.assertRaisesRegex(ValueError, "originating frame"):
                    tensor.Sequence().append(write_pose, [pose_source], [pose])
            else:
                with check.assertRaisesRegex(ValueError, "originating frame"):
                    write_pose.record(frame, [pose_source], [first_pose])
                with check.assertRaisesRegex(ValueError, "originating frame"):
                    gpu.record(frame, pose=first_pose)
            write_pose.record(frame, [pose_source], [pose])
            cpu.record(frame)
            gpu.record(frame, pose=pose)
            external.record(frame, pose=pose_source)
            rest.record(frame)
            for rig, output in zip((cpu, gpu, external, rest), outputs):
                buffer, offset, size = rig.deformed_vertices(frame, 0, "position")
                assert size == 36
                copy_points.record(frame, [tensor.TensorView(buffer, (3, 3), offset=offset)], [output.view])
            buffer, offset, _ = gpu.deformed_vertices(frame, 0, "normal")
            copy_points.record(frame, [tensor.TensorView(buffer, (3, 3), offset=offset)], [normal_output.view])
            for identifier in ids:
                graph.drawable(identifier).draw(frame)
    device.wait_idle()
    a, b, c, d = [struct.unpack("=9f", output.view.buffer.get_data()) for output in outputs]
    weight = 128 / 255
    expected = [-2, 0, 0, -1.75, 0.75, 0.5, -2 + 0.25 * weight, -0.25 * weight, 1 + 0.5 * weight]
    expected_rest = [-2, 0, 0, -1, 0, 0, -2, 0, 1]
    assert all(abs(x - y) < 1e-5 for x, y in zip(a, expected)), a
    assert all(abs(x - y) < 1e-5 for x, y in zip(b, expected)), b
    assert all(abs(x - y) < 1e-5 for x, y in zip(c, expected)), c
    assert all(abs(x - y) < 1e-5 for x, y in zip(d, expected_rest)), d
    normals = struct.unpack("=9f", normal_output.view.buffer.get_data())
    assert all(abs(x - y) < 1e-5 for x, y in zip(normals[3:6], [1, 0, 0])), normals


def render_bezier_test(device, holder):
    document = canvas.Canvas("""<canvas vsize="128,64">
        <polyline>
          <point position="4,50" handle-out="0,-40"/>
          <point list-binding="${knots}" visibility="${show}" position="${pos}"
                 handle-in="${incoming}" handle-out="${dx},-40"/>
          <point position="84,50"/>
          <point position="124,60"/>
        </polyline>
        <polyline position="88,0" size="40,32">
          <point position="2,25"/>
          <point position="-2,25" handle-in="-18,-40"/>
        </polyline>
        <polyline>
          <point position="42,16" handle-out="0,-16"/>
          <point position="42,16" handle-in="32,-16"/>
        </polyline>
        </canvas>""", stylesheet="canvas { background: black; } polyline { color: white; stroke-width: 3px; background: red; }")
    target = holder.allocate_image(128, 64, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (64, 128, 4), host_visible=True)
    render_pass = holder.add_render_pass(target)
    renderer = canvas.CanvasRenderer(document, holder, *(render_pass.add_subpass() for _ in range(3)))

    def draw(items):
        with direct.DrawScope(device) as frame:
            renderer.update(frame, {"knots": items})
            frame.render_pass(render_pass)
            renderer.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
        device.wait_idle()
        rgba = memoryview(pixels.view.buffer.get_data()).cast("f")
        return lambda x, y: tuple(rgba[4 * (y * 128 + x):4 * (y * 128 + x) + 3])

    knot = dict(pos=[-84, 50], incoming="0,-40", dx=0, show=True)
    hidden = dict(pos=[60, 3], incoming=[-20, 0], dx=10, show=False)
    white, red, black = (1, 1, 1), (1, 0, 0), (0, 0, 0)
    pixel = draw([hidden, knot])
    assert pixel(24, 20) == white and pixel(24, 25) == red and pixel(24, 16) == black  # Cubic crest.
    assert pixel(54, 30) == white and pixel(104, 55) == white  # Outgoing quadratic, then line.
    assert pixel(108, 5) == white and pixel(108, 15) == red and pixel(108, 27) == black  # Incoming quadratic.
    assert pixel(54, 4) == white and pixel(50, 8) == red  # Coincident anchors with a visible loop.
    pixel = draw([hidden, dict(knot, show=False)])
    assert pixel(24, 30) == white and pixel(24, 20) == black  # Remaining anchors reconnect.


def render_corner_shape_test(device, holder):
    document = canvas.Canvas(
        '<canvas vsize="128,64"><rectangle size="48,48"/><rectangle position="64,0" size="48,48" class="cut"/></canvas>',
        stylesheet='canvas { background: black; } rectangle { border-radius: 16px; background: white; '
                   'border: 3px solid #0f0; box-shadow: 8px 8px red, inset 0 8px blue; } .cut { corner-shape: bevel; }')
    target = holder.allocate_image(128, 64, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (64, 128, 4), host_visible=True)
    render_pass = holder.add_render_pass(target)
    renderer = canvas.CanvasRenderer(document, holder, *(render_pass.add_subpass() for _ in range(3)))
    with direct.DrawScope(device) as frame:
        renderer.update(frame, None)
        frame.render_pass(render_pass)
        renderer.draw(frame)
        tensor.copy_from_image(frame, target, pixels.view)
    device.wait_idle()
    rgba = memoryview(pixels.view.buffer.get_data()).cast("f")

    def pixel(x, y):
        offset = (128 * y + x) * 4
        return tuple(rgba[offset:offset + 3])

    black, green, blue = (0, 0, 0), (0, 1, 0), (0, 0, 1)
    assert pixel(5, 5) == green and pixel(64 + 5, 5) == black
    assert pixel(64 + 8, 9) == green       # Diagonal border.
    assert pixel(64 + 11, 11) == blue      # Inset shadow along the diagonal.
    assert pixel(64 + 24, 24) == (1, 1, 1)
    assert pixel(50, 50) == (1, 0, 0) and pixel(64 + 50, 50) == black


def render_canvas_image_test(device, holder):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "panel.xml"
        # Top-down RGBA TGA with three vertical bands, a white bottom row, and half opacity.
        header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 8, 4, 32, 0x28)
        bands = [(0, 0, 255), (0, 0, 255)] + [(0, 255, 0)] * 4 + [(255, 0, 0)] * 2
        pixels = b"".join(bytes((*bgr, 128)) for bgr in bands * 3 + [(255, 255, 255)] * 8)
        path.with_suffix(".tga").write_bytes(header + pixels)
        path.write_text('<canvas vsize="16,16"><image src="panel.tga" position="2,2" size="12,12"/></canvas>')
        document = canvas.Canvas.load(path)
        image = document.children[0]
        target = holder.allocate_image(16, 16, format=direct.ImageFormat.RGBA_FLOAT32)
        result = tensor.Tensor(holder, (16, 16, 4), host_visible=True)
        render_pass = holder.add_render_pass(target)
        renderer = canvas.CanvasRenderer(document, holder, *(render_pass.add_subpass() for _ in range(3)))

        def draw(mode):
            image.scale = mode
            with direct.DrawScope(device) as frame:
                renderer.update(frame)
                frame.render_pass(render_pass)
                renderer.draw(frame)
                tensor.copy_from_image(frame, target, result.view)
            device.wait_idle()
            rgba = memoryview(result.view.buffer.get_data()).cast("f")

            def pixel(x, y):
                start = (16 * y + x) * 4
                return tuple(round(v, 2) for v in rgba[start:start + 3])

            return pixel

        black, red, green, blue, white = (0, 0, 0), (.5, 0, 0), (0, .5, 0), (0, 0, .5), (.5, .5, .5)
        pixel = draw(canvas.Scale.NONE)
        assert [pixel(2, 2), pixel(9, 2), pixel(2, 5), pixel(10, 2)] == [red, blue, white, black]
        path.with_suffix(".tga").unlink()  # Subsequent frames reuse the uploaded texture.
        pixel = draw(canvas.Scale.BESTFIT)
        assert [pixel(2, 4), pixel(2, 5), pixel(13, 5), pixel(2, 10)] == [black, red, blue, white]
        pixel = draw(canvas.Scale.MAXFIT)
        assert [pixel(1, 2), pixel(4, 2), pixel(11, 2), pixel(14, 2)] == [black, green, green, black]

        # Both crops use the cached atlas after its file has been removed.
        image.src_bb = (2, 1, 4, 2)
        document.add_image(image.src, position=(0, 0), size=(2, 2), src_bb=(6, 3, 1, 1))
        pixel = draw(canvas.Scale.NONE)
        assert [pixel(0, 0), pixel(2, 2), pixel(5, 3), pixel(6, 3)] == [white, green, green, black]
        pixel = draw(canvas.Scale.BESTFIT)
        assert [pixel(1, 1), pixel(2, 4), pixel(2, 5), pixel(13, 10), pixel(2, 11)] == [white, black, green, green, black]
        pixel = draw(canvas.Scale.MAXFIT)
        assert [pixel(2, 2), pixel(13, 13)] == [green, green]


def render_bound_image_sources_test(device, holder):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "panel.xml"
        for name, width, color in [("red", 4, (0, 0, 255)), ("blue", 8, (255, 0, 0))]:
            header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, width, 4, 24, 0x20)
            path.with_name(name + ".tga").write_bytes(header + bytes(color) * (width * 4))
        path.with_suffix(".css").write_text("canvas { background: white; }")
        path.write_text("""<canvas vsize="${dimensions}" scale="${fit}" stylesheet="${theme}">
            <grid columns="${tracks}" rows="4" gap="${gap}">
                <rectangle list-binding="${people}"><image src="${photo}" scale="${fit}" src-bb="${crop}"/></rectangle>
            </grid></canvas>""")
        ui = canvas.load_xml(path)
        model = dict(dimensions=[16, 4], fit="none", theme="panel.css", tracks=["auto", "auto"], gap=1,
                     photo="missing.tga", people=[dict(photo="red.tga", fit="none", crop=[0, 0, 4, 4]),
                                                  dict(photo="blue.tga", fit="none", crop=[0, 0, 8, 4])])
        target = holder.allocate_image(16, 4, format=direct.ImageFormat.RGBA_FLOAT32)
        result = tensor.Tensor(holder, (4, 16, 4), host_visible=True)
        render_pass = holder.add_render_pass(target)
        overlay = canvas.CanvasRenderer(ui, holder, *(render_pass.add_subpass() for _ in range(3)))
        def draw():
            with direct.DrawScope(device) as frame:
                overlay.update(frame, model)
                frame.render_pass(render_pass)
                overlay.draw(frame)
                tensor.copy_from_image(frame, target, result.view)
            device.wait_idle()
            row = memoryview(result.view.buffer.get_data()).cast("f")[:16 * 4]
            return [tuple(round(v) for v in row[i:i+3]) for i in range(0, len(row), 4)]
        red, blue, white = (1, 0, 0), (0, 0, 1), (1, 1, 1)
        assert draw() == [red] * 4 + [white] + [blue] * 8 + [white] * 3
        model["people"].reverse()
        assert draw() == [blue] * 8 + [white] + [red] * 4 + [white] * 3
        model["people"][0]["crop"] = [3, 1, 2, 2]
        assert draw() == [blue] * 2 + [white] + [red] * 4 + [white] * 9
        model["people"].clear()
        assert draw() == [white] * 16


def render_markdown_editor_test(device, holder):
    document = canvas.parse_xml('<canvas vsize="160,120"><textarea value="${notes}" format="markdown" hide-marks="${hidden}"/>'
                                '</canvas>', 'textarea { background: white; color: black; font-size: 20px; }')
    area = document.children[0]
    target = holder.allocate_image(160, 120, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (120, 160, 4), host_visible=True)
    render_pass = holder.add_render_pass(target)
    renderer = canvas.CanvasRenderer(document, holder, *(render_pass.add_subpass() for _ in range(3)))

    def draw(mode, notes="Notes\n**Bold**\n*Italic*", hidden=False):
        area.mode = mode
        with direct.DrawScope(device) as frame:
            renderer.update(frame, {"notes": notes, "hidden": hidden})
            frame.render_pass(render_pass)
            renderer.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
        device.wait_idle()
        return list(memoryview(pixels.view.buffer.get_data()).cast("f")[::4])

    plain = draw(canvas.TextMode.MULTILINE)
    formatted = draw(canvas.TextMode.MARKDOWN)
    def changed(top, bottom):
        return sum(abs(a - b) for a, b in zip(plain[top * 160:bottom * 160], formatted[top * 160:bottom * 160]))
    assert changed(0, 28) == 0, "unmarked line changed"
    assert changed(32, 53) > 1, "missing bold text"
    assert changed(58, 81) > 1, "missing italic text"

    heading = "# Long heading that wraps"
    strong = "**Long heading that wraps**"
    markdown = canvas.TextMode.MARKDOWN
    assert draw(markdown, heading, True) == draw(markdown, strong, True)
    assert draw(markdown, strong, True) != draw(markdown, strong, False)
    assert draw(markdown, r"\*literal*", True) == draw(canvas.TextMode.MULTILINE, "*literal*")


def render_list_binding_test(device, holder):
    width, height = 180, 96
    target = holder.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (height, width, 4), host_visible=True)
    css = ".first { background: blue; } .second { background: red; } text { color: white; }"

    def renderer(rows):
        xml = f'<canvas vsize="{width},{height}"><grid columns="1fr" rows="24 24 24 24">{rows}</grid></canvas>'
        document = canvas.parse_xml(xml, css)
        render_pass = holder.add_render_pass(target)
        return canvas.CanvasRenderer(document, holder, *(render_pass.add_subpass() for _ in range(3))), render_pass

    def draw(ui, bindings):
        overlay, render_pass = ui
        with direct.DrawScope(device) as frame:
            overlay.update(frame, bindings)
            frame.render_pass(render_pass)
            overlay.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
        device.wait_idle()
        return bytes(pixels.view.buffer.get_data())

    repeated = renderer('<rectangle list-binding="${people}" class="${color}"><text>${name}'
                        '<span color="white" list-binding="${teams}">[${name}'
                        '<span color="${ink}" list-binding="${tags}">${name}</span>]</span></text>'
                        '</rectangle><text>${name}</text>')
    ada = {"name": "Ada", "color": "first", "teams": [{"name": "A", "tags": [{"name": "x", "ink": "blue"}, {"name": "y", "ink": "blue"}]},
                                                      {"name": "B", "tags": []}]}
    lin = {"name": "Lin", "color": "second", "teams": []}
    ada_row = '<rectangle class="first"><text>Ada<span color="white">[A<span color="blue">xy</span>][B]</span></text></rectangle>'
    lin_row = '<rectangle class="second"><text>Lin</text></rectangle>'
    for people, explicit in [([ada, lin], ada_row + lin_row), ([], ""), ([lin], lin_row)]:
        actual = draw(repeated, {"name": "End", "people": people})
        expected = draw(renderer(explicit + "<text>End</text>"), {})
        assert actual == expected, "list instances should render exactly like explicit siblings"


    controls = ('<textarea grid-row="{row}" format="{mode}" value="${{notes}}" placeholder="{hint}"/>'
                '<slider grid-row="1" orientation="{direction}" value=".75"/>')
    model = dict(row=2, mode="markdown", notes="", hint="Notes", direction="vertical")
    values = {key: "${" + key + "}" for key in model}
    assert draw(renderer(controls.format_map(values)), model) == draw(renderer(controls.format_map(model)), model)

    ticks = [[], []]
    def formatter(index):
        def format_tick(value):
            ticks[index].append(value)
            return str(value)
        return format_tick
    axes = [dict(dimension="X", limit=10, title="First", format=formatter(0)),
            dict(dimension="Y", limit=30, title="Second", format=formatter(1))]
    chart = renderer('<plot row-span="4" data="${rows}"><axis list-binding="${axes}" name="${dimension}" '
                     'source="${limit}" label="${title}" formatter="${format}"/>'
                     '<scatter list-binding="${samples}" points="${x},${y}"/></plot>')
    draw(chart, {"rows": [], "axes": axes, "samples": [dict(x=2, y=3), dict(x=4, y=8)]})
    assert ticks[0] and ticks[1], "each repeated axis should call the formatter on its own item"


def render_text_layout_test(device, holder):
    width, height = 55, 112
    document = canvas.parse_xml(
        '<canvas vsize="55,112"><text><span color="red">${first}</span><span color="blue">${last}</span></text></canvas>',
        'canvas { text-wrap: wrap; } text { font-size: 18px; text-align: right; vertical-alignment: top; }')
    label = document.children[0]
    target = holder.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (height, width, 4), host_visible=True)
    render_pass = holder.add_render_pass(target)
    renderer = canvas.CanvasRenderer(document, holder, *(render_pass.add_subpass() for _ in range(3)))

    def draw(first, last):
        with direct.DrawScope(device) as frame:
            renderer.update(frame, {"first": first, "last": last})
            frame.render_pass(render_pass)
            renderer.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
        device.wait_idle()
        return bytes(pixels.view.buffer.get_data())

    def ink_bounds(image, channel):
        ink = memoryview(image).cast("f")[channel::4]
        rows = [i // width for i, value in enumerate(ink) if value > .5]
        return min(rows), max(rows)

    top = draw("Word ", "tail")
    assert top == draw("Word\r\n", "tail")
    assert ink_bounds(top, 0)[1] < ink_bounds(top, 2)[0]
    label.style.vertical_alignment = canvas.VerticalAlignment.CENTER
    center = draw("Word ", "tail")
    label.style.vertical_alignment = canvas.VerticalAlignment.BOTTOM
    bottom = draw("Word ", "tail")
    assert ink_bounds(top, 0)[0] < ink_bounds(center, 0)[0] < ink_bounds(bottom, 0)[0]
    assert ink_bounds(top, 2)[1] < ink_bounds(center, 2)[1] < ink_bounds(bottom, 2)[1]
    long_word = draw("WWW", "WWW")
    assert ink_bounds(long_word, 2)[1] > ink_bounds(long_word, 0)[1]
    label.style.text_wrap = canvas.TextWrap.NOWRAP
    single = draw("Word ", "tail")
    assert ink_bounds(single, 0)[1] >= ink_bounds(single, 2)[0]

    # The auto row reflows when a binding changes in a width-constrained cell.
    document = canvas.parse_xml(
        '<canvas vsize="55,112"><grid columns="1fr" rows="auto 4"><text>${first}</text>'
        '<rectangle/></grid></canvas>',
        'text { font-size: 18px; text-wrap: wrap; } rectangle { background: #0f0; }')
    render_pass = holder.add_render_pass(target)
    renderer = canvas.CanvasRenderer(document, holder, *(render_pass.add_subpass() for _ in range(3)))
    short = ink_bounds(draw("Word", ""), 1)
    wrapped = ink_bounds(draw("Word tail", ""), 1)
    assert wrapped[0] > short[1] and wrapped == ink_bounds(draw("Word\ntail", ""), 1)


def render_text_spans_test(device, holder):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "label.xml"
        path.write_text(
            '<canvas vsize="320,180"><text position="16,24" size="288,64">'
            'A<span color="#ff0000">V${word}</span>, white, <span color="#0000ff">blue</span>'
            '</text></canvas>', encoding="utf-8")
        document = canvas.Canvas.load(path)
    label = document.children[0]
    label.style.font_size = 32
    label.style.text_align = canvas.TextAlign.CENTER
    label.style.color = [1, 1, 1, 1]
    target = holder.allocate_image(320, 180, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (180, 320, 4), host_visible=True)
    render_pass = holder.add_render_pass(target)
    scene, layer, destination = (render_pass.add_subpass() for _ in range(3))
    renderer = canvas.CanvasRenderer(document, holder, scene, layer, destination)

    def draw_label():
        with direct.DrawScope(device) as frame:
            renderer.update(frame, {"word": "é"})
            frame.render_pass(render_pass)
            renderer.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
        device.wait_idle()
        rgba = memoryview(pixels.view.buffer.get_data()).cast("f")
        return list(zip(rgba[::4], rgba[1::4], rgba[2::4]))

    colored = draw_label()
    assert any(r > .8 and g < .1 and b < .1 for r, g, b in colored), "missing red span"
    assert any(r > .8 and g > .8 and b > .8 for r, g, b in colored), "missing default text color"
    assert any(r < .1 and g < .1 and b > .8 for r, g, b in colored), "missing blue span"
    label.content = label.content
    plain = draw_label()
    assert [max(pixel) > .5 for pixel in colored] == [max(pixel) > .5 for pixel in plain], "spans changed glyph positions"


def render_plot_test(device, holder):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "plot.xml"
        path.write_text(PLOT, encoding="utf-8")
        document = canvas.Canvas.load(path)
    offscreen = not isinstance(device, direct.Window)
    if offscreen:
        target = holder.allocate_image(320, 180, format=direct.ImageFormat.RGBA_FLOAT32)
        pixels = tensor.Tensor(holder, (180, 320, 4), host_visible=True)
        render_pass = holder.add_render_pass(target)
    else:
        render_pass = holder.add_render_pass()
    scene, layer, destination = (render_pass.add_subpass() for _ in range(3))
    renderer = canvas.CanvasRenderer(document, holder, scene, layer, destination)
    ticks = []

    def format_tick(value):
        ticks.append(value)
        return f"{value:,.0f}"

    model = canvas.PropertyBag(run={"samples": []}, formatters={"value": format_tick})
    samples = [{"x": x, "y": y, "meta": {"name": f"sample {x}"}}
               for x, y in enumerate([-4, 2, 2, None, 5, float("nan"), -3, 0])]
    population = [{"x": year, "y": value, "meta": {"name": str(year)}}
                  for year, value in enumerate((14315, 16123, 17423, 17823, 16923, 17423), 2026)]
    for values in ([], samples[1:2], samples, samples[4:], population):
        ticks.clear()
        model["run"]["samples"] = values
        if not offscreen:
            device.poll_events()
        with direct.DrawScope(device) as frame:
            renderer.update(frame, model)
            frame.render_pass(render_pass)
            renderer.draw(frame)
            if offscreen:
                tensor.copy_from_image(frame, target, pixels.view)
    assert max(ticks) == 18000, ticks
    device.wait_idle()
    if offscreen:
        rgba = memoryview(pixels.view.buffer.get_data()).cast("f")
        assert any(rgba[::4]), "Canvas did not render into the offscreen target"
        render_stacked_plot_test(device, holder)
        render_pie_test(device, holder)


def render_pie_test(device, holder):
    document = canvas.Canvas(
        '<canvas vsize="320,160"><plot size="160,160" data="${rows}">'
        '<pie class="inner" points="${name},${inner}" inner-radius="20%" outer-radius="45%"/>'
        '<pie class="outer" points="${name},${outer}" inner-radius="60%" outer-radius="85%" outset="${gap}"/>'
        '</plot><text position="180,20" size="120,80"/></canvas>',
        stylesheet='canvas { background: black; --light: white; } .inner { background: blue; } '
                   '.outer[series="A"] { background: radial-gradient(circle closest-side, var(--light), red); } '
                   '.outer[series="B"] { background: #0f0; } text { background: radial-gradient(white, black); }')
    target = holder.allocate_image(320, 160, format=direct.ImageFormat.RGBA_FLOAT32)
    pixels = tensor.Tensor(holder, (160, 320, 4), host_visible=True)
    render_pass = holder.add_render_pass(target)
    scene, layer, destination = (render_pass.add_subpass() for _ in range(3))
    renderer = canvas.CanvasRenderer(document, holder, scene, layer, destination)
    def draw(rows):
        with direct.DrawScope(device) as frame:
            renderer.update(frame, {"rows": rows})
            frame.render_pass(render_pass)
            renderer.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
        device.wait_idle()
        return memoryview(pixels.view.buffer.get_data()).cast("f")

    rgba = draw([{"name": "A", "inner": 1, "outer": 1e308, "gap": 12},
                 {"name": "B", "inner": 0, "outer": 1e308, "gap": 0},
                 {"name": "C", "inner": -1, "outer": float("nan"), "gap": 80}])
    def rgb(x, y):
        offset = 4 * (y * 320 + x)
        return tuple(rgba[offset:offset + 3])
    black = (0, 0, 0)
    assert rgb(80, 80) == black and rgb(100, 80) == (0, 0, 1)  # hole and single-slice inner ring
    assert rgb(24, 80) == (0, 1, 0) and rgb(125, 80) == black  # left slice and outset gap
    assert rgb(156, 80)[0] > .95 and 0 < rgb(156, 80)[1] < rgb(140, 80)[1]
    assert rgb(240, 60)[0] > .98 and abs(rgb(260, 60)[0] - rgb(240, 80)[0]) < .001
    rgba = draw([])
    assert rgb(100, 80) == black and rgb(24, 80) == black

    # The same renderer observes group and data changes. Each group now gets a full ring.
    document.children[0].children[1].series_binding = "name"
    rgba = draw([{"name": name, "inner": 0, "outer": 1, "gap": 0} for name in ("A", "B")])
    assert rgb(80, 80) == black
    for x in (26, 134):
        red, green, blue = rgb(x, 80)
        assert red > .95 and green < .2 and blue < .2
    for x in (16, 144):
        assert rgb(x, 80) == (0, 1, 0)


def render_stacked_plot_test(device, holder):
    rows = [
        {"age": "Young", "group": "Group A", "people": 8},
        {"age": "Older", "group": "Group A", "people": 6},
        {"age": "Young", "group": "Group B", "people": -9},
        {"age": "Adult", "group": "Group B", "people": -5},
        {"age": "Older", "group": "Group B", "people": -4},
        {"age": "Young", "group": "Group C", "people": 3},
        {"age": "Young", "group": "Group D", "people": -4},
    ]
    for mark in ("bar", "column", "area"):
        horizontal = mark == "bar"
        category_field = "position" if mark == "area" else "age"
        points = "${people},${age}" if horizontal else f"${{{category_field}}},${{people}}"
        measure = "X" if horizontal else "Y"
        category = "Y" if horizontal else "X"
        values = rows
        if mark == "area":
            positions = {"Young": 0, "Adult": 1, "Older": 2}
            values = [dict(row, position=positions[row["age"]]) for row in rows]
            values.extend((
                {"position": 2, "group": "Group C", "people": 3},
                {"position": 2, "group": "Group D", "people": -4},
            ))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chart.xml"
            path.write_text(
                '<canvas vsize="320,180" stylesheet="chart.css"><plot data="${rows}">'
                f'<axis name="{measure}" source="${{people}}" formatter="${{label}}" label=""/>'
                f'<axis name="{category}" source="${{{category_field}}}" label=""/>'
                f'<{mark} points="{points}" series="${{group}}" stack="population"/>'
                '</plot></canvas>', encoding="utf-8")
            path.with_suffix(".css").write_text(
                f'{mark} {{ background: blue; }} {mark}[series="Group A"] {{ background: #00ff00; }} '
                ':negative { background: red; }', encoding="utf-8")
            document = canvas.Canvas.load(path)
        target = holder.allocate_image(320, 180, format=direct.ImageFormat.RGBA_FLOAT32)
        pixels = tensor.Tensor(holder, (180, 320, 4), host_visible=True)
        render_pass = holder.add_render_pass(target)
        scene, layer, destination = (render_pass.add_subpass() for _ in range(3))
        renderer = canvas.CanvasRenderer(document, holder, scene, layer, destination)
        ticks = []

        def format_tick(value):
            ticks.append(value)
            return f"{value:g}"

        with direct.DrawScope(device) as frame:
            renderer.update(frame, {"rows": values, "label": format_tick})
            frame.render_pass(render_pass)
            renderer.draw(frame)
            tensor.copy_from_image(frame, target, pixels.view)
        device.wait_idle()
        assert min(ticks) <= -13 and max(ticks) >= 11, (mark, ticks)
        rgba = memoryview(pixels.view.buffer.get_data()).cast("f")
        colors = {tuple(channel > 0.95 for channel in pixel)
                  for pixel in zip(rgba[::4], rgba[1::4], rgba[2::4])}
        assert {(True, False, False), (False, True, False), (False, False, True)} <= colors, (mark, colors)


def scene_controls_test(graph, frame):
    check = unittest.TestCase()
    target = (1, 2, 3)
    graph.camera((0, 0, 6), (0, 0, 0), (0, 1, 0))
    orbit = pyscene.OrbitControl(graph, 6)
    view = graph.view()
    orbit.frame(target, 12)
    orbit.update(allow_input=False)
    assert graph.view()[:3] == view[:3]
    for actual, expected in zip(orbit.target, target):
        check.assertAlmostEqual(actual, expected)

    size = graph.window().size
    graph.prepare_projection(frame, offset=(.2, -.1))
    center = graph.screen_coordinate(*target)
    check.assertAlmostEqual(center.x / size.width, .6, places=5)
    check.assertAlmostEqual(center.y / size.height, .45, places=5)

    axis = (0, 0, 1)
    coord = direct.WindowCoordinate
    start = graph.screen_coordinate(2, 2, 3)
    drag = pyscene.AxisDrag(graph, pyscene.AxisDragMode.LINEAR, target, axis, start, coord(3, 4), .1)
    check.assertAlmostEqual(drag.update(coord(start.x + 6, start.y + 8)), 1)
    check.assertAlmostEqual(drag.update(coord(start.x - 6, start.y - 8)), -1)

    drag = pyscene.AxisDrag(graph, pyscene.AxisDragMode.ANGULAR, target, axis, start, coord(0, -1), .01)
    for point, angle in (((1, 3, 3), .5 * pi), ((0, 2, 3), pi), ((1, 1, 3), 1.5 * pi)):
        check.assertAlmostEqual(drag.update(graph.screen_coordinate(*point)), angle, places=4)

    drag = pyscene.AxisDrag(graph, pyscene.AxisDragMode.ANGULAR, target, (0, 1, 0), start, coord(1, 0), .01)
    check.assertAlmostEqual(drag.update(coord(start.x + 40, start.y)), .4)

    graph.prepare_projection(frame)
    center = graph.screen_coordinate(*target)
    check.assertAlmostEqual(center.x / size.width, .5)
    check.assertAlmostEqual(center.y / size.height, .5)


def render():
    try:
        window = direct.Window(flags=direct.WindowCreateFlags.ENABLE_VALIDATION,
                               title="Hotfish Python smoke test", width=320, height=180,
                               app_id="org.example.HotfishSmokeTest",
                               adapter=os.environ.get("HOTFISH_TEST_ADAPTER", ""))
    except RuntimeError as error:
        if str(error) in {"failed to initialize GLFW", "failed to create GLFW window",
                          "no suitable devices found", "failed to find GPUs with Vulkan support!"}:
            print(f"Skipping Vulkan bindings test because {error}")
            return 77
        raise

    assert window.adapter.uuid in {adapter.uuid for adapter in direct.Device.adapters()}
    icon_supported = window.set_icon(ASSETS.parent / "hotfish" / "checker.png")
    if sys.platform in {"win32", "darwin"}:
        assert icon_supported
    with unittest.TestCase().assertRaises(RuntimeError):
        window.set_icon(__file__)
    assert window.set_icon() == icon_supported
    assert not window.begin_file_drag([ASSETS / "dragon.png"])
    try:
        window.begin_file_drag([])
    except ValueError:
        pass
    else:
        raise AssertionError("an empty file drag was accepted")
    holder = window.add_resource_group()
    timeline = holder.create_semaphore(2)
    timeline.signal(3)
    assert timeline.value() == 3
    pass_ = holder.add_render_pass()
    subpass = pass_.add_subpass()
    camera_graph = pyscene.Scene().add_renderer().create(holder, pass_)
    builder = holder.add_pipeline()
    builder.vertex_shader(direct.Shader.compile(VERTEX, direct.ShaderType.VERTEX))
    builder.fragment_shader(FRAGMENT)
    builder.depth_test(False)
    builder.color_blend()
    pipeline = builder.attach(subpass)
    assert pipeline.render_pass() is pass_
    assert pass_.get_subpass(0) is subpass
    image = holder.load_image(io.BytesIO((ASSETS / "dragon.png").read_bytes()))
    assert image.width > 0
    buffer = holder.allocate_buffer(4, shared=True)
    buffer.set_data(0, memoryview(b"abcd")[::-1])
    try:
        buffer.set_data(2, b"too much data")
    except ValueError:
        pass
    else:
        raise AssertionError("oversized buffer write unexpectedly succeeded")

    window.poll_events()
    with direct.DrawScope(window) as empty:
        size = empty.framebuffer_size()
        assert size.width > 0 and size.height > 0
        scene_controls_test(camera_graph, empty)
    window.poll_events()
    with direct.DrawScope(window) as frame:
        frame.pipeline(pipeline)
        frame.draw_vertices(3)
    try:
        frame.draw_vertices(3)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a presented frame accepted drawing commands")

    overlay = canvas.parse_xml("<canvas vsize='320,180'><rectangle position='20,20' size='80,40'/></canvas>",
                               "rectangle { background: #ff0000; }")
    image_path = FONTS / "OpenSans-Regular.png"
    metrics_path = FONTS / "OpenSans-Regular.json"
    for ui in (canvas.CanvasRenderer(overlay, window),
               canvas.CanvasRenderer(overlay, window, multisample_level=direct.MultisampleLevel.X4,
                                     atlas_image=io.BytesIO(image_path.read_bytes()),
                                     atlas_metrics=io.StringIO(metrics_path.read_text()))):
        assert ui.render_pass.subpass_count() == 3
        assert ui.render_pass.get_subpass(0) is ui.scene_subpass
        assert not ui.render_pass.finalized()
        direct_draw = fullscreen_pipeline(holder, ui.render_pass, FULLSCREEN_VERTEX, FRAGMENT)
        assert direct_draw.render_pass() is ui.render_pass
        window.poll_events()
        with direct.DrawScope(window) as frame:
            ui.update(frame)
            frame.pipeline(direct_draw)
            frame.draw_vertices(3)
            ui.draw(frame)
    window.wait_idle()

    # A window's graph draws multisampled, so its view subpass transforms each sample. Canvas
    # composites over the transformed scene.
    scene = pyscene.Scene()
    scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.AGX)
    sky = scene.add_horizon(scene.add_material("skybox"))
    graph, sky = scene.create_drawables(window, [sky])
    ui = canvas.CanvasRenderer(overlay, graph)
    assert ui.render_pass.subpass_count() == 4 and ui.render_pass.sample_count() == 4
    for exposure in (0, -1):
        graph.view_settings = graph.view_settings.replace(exposure=exposure)
        window.poll_events()
        with direct.DrawScope(window) as frame:
            ui.update(frame)
            sky.draw(frame)
            ui.draw(frame)
    window.wait_idle()

    # The final composite must precede Canvas, even when the scene pass also
    # has a shadow preparation and the temporal resolve reads deferred depth.
    scene = pyscene.Scene()
    scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.AGX)
    scene.environment = pyscene.Environment.from_rgb(2, 1, [2, 1, .5]*2, resolution=8)
    scene.post_processing = pyscene.PostProcessing(temporal_aa=True, bloom=.12, lens_flare=.05)
    shader = pyscene.ShaderGraph()
    shader.fragment(shader.pbr((.6, .3, .2)))
    mesh = scene.add_triangle_mesh([(-2, -2, 0), (2, -2, 0), (0, 2, 0)], [(0, 1, 2)],
                                   normals=[(0, 0, 1)] * 3)
    model = scene.add_apply().set(scene.add_technique(shader).create_material()).then(mesh)
    lights = [scene.add_light(casts_shadows=True), *(scene.add_light(intensity=0) for _ in range(9))]
    graph, drawable, *_ = scene.create_drawables(holder, [model, *lights])
    assert graph.shadow_mode == pyscene.ShadowMode.DEFERRED
    graph.camera((0, 0, 5), (0, 0, 0), (0, 1, 0))
    ui = canvas.CanvasRenderer(overlay, graph)
    for _ in range(2):
        window.poll_events()
        with direct.DrawScope(window) as frame:
            ui.update(frame)
            drawable.draw(frame)
            ui.draw(frame)
    window.wait_idle()

    scene = pyscene.Scene()
    mesh = scene.load_wavefront_obj(ASSETS / "teapot.obj")["Teapot01"]
    source = mesh.get_vertex_stream("position").read()
    shape = (len(source) // 12, 3)
    positions = tensor.Tensor(holder, shape)
    positions.view.buffer.set_data(0, source)
    indices = tensor.Tensor(holder, (shape[0],), dtype=hotfish.DType.uint32)
    indices.view.buffer.set_data(0, struct.pack(f"={shape[0]}I", *range(shape[0])))
    vertex_offset = 256
    vertex_storage = holder.allocate_buffer(len(source) + vertex_offset)
    vertices = tensor.TensorView(vertex_storage, shape, offset=vertex_offset)
    deformed = tensor.Tensor(holder, shape)
    x = tensor.input("position", shape)
    index = tensor.input("index", (shape[0],), dtype=hotfish.DType.uint32)
    scale = tensor.parameter("scale")
    # Exercise multi-dispatch recording before rendering the output as vertices.
    scaled = tensor.scatter_sum(index, x * scale, size=shape[0])
    deform = tensor.compile(holder, inputs=[x, index, scale], outputs=[scaled])
    publish = tensor.compile(holder, inputs=[x], outputs=[x])
    deformation = tensor.Sequence()
    deformation.append(deform, [positions.view, indices.view, 1.05], [deformed.view])
    deformation.append(publish, [deformed.view], [vertices])
    builder = scene.add_renderer()
    wireframe = scene.builtin_technique("wireframe").create_material()
    wireframe.set_param("baseColorFactor", (0.2, 0.3, 0.9, 1.0))
    wireframe_id = builder.add_drawable(scene.add_apply().set(wireframe).then(mesh))
    drawable_id = builder.add_drawable(mesh)
    check = unittest.TestCase()
    invalid_vertices = (
        (tensor.TensorView(vertex_storage, shape, dtype=hotfish.DType.uint32), "dtype"),
        (tensor.TensorView(vertex_storage, (shape[0] * 3,)), "component count"),
        (tensor.TensorView(vertex_storage, (shape[0] - 1, 3)), "range does not match"),
        (tensor.TensorView(vertex_storage, (1, 3), strides=(4, 1)), "packed"),
    )
    for invalid, message in invalid_vertices:
        with check.assertRaisesRegex(ValueError, message):
            builder.bind_vertex_buffer(mesh, "position", invalid)
    storage_only = holder.allocate_buffer(len(source), usage=direct.BufferUsageFlag.STORAGE)
    with check.assertRaisesRegex(ValueError, "allocated for vertex input"):
        builder.bind_vertex_buffer(mesh, "position", tensor.TensorView(storage_only, shape))
    builder.bind_vertex_buffer(mesh, "position", vertices)
    normal_tensor = tensor.Tensor(holder, shape)
    normal_tensor.view.buffer.set_data(0, mesh.get_vertex_stream("normal").read())
    builder.bind_vertex_buffer(mesh, "normal", normal_tensor.view)
    normal_owner = weakref.ref(normal_tensor)
    del normal_tensor
    document = canvas.Canvas.load(ASSETS / "canvas-ui.xml")
    document.add_text_input("teapot.name", (30, 820), (240, 40), placeholder="Name")
    image = FONTS / "OpenSans-Regular.png"
    metrics = FONTS / "OpenSans-Regular.json"
    graph = builder.create(holder)
    ui = canvas.CanvasRenderer(document, graph,
                               atlas_image=io.BytesIO(image.read_bytes()), atlas_metrics=io.StringIO(metrics.read_text()))
    # Both techniques draw into one scene subpass, which Canvas follows with its layer and composite.
    assert ui.scene_subpass.index() == 0
    assert ui.render_pass.subpass_count() == 3
    with check.assertRaisesRegex(ValueError, "last scene subpass must end the pass"):
        canvas.CanvasRenderer(document, graph)
    assert ui.render_pass.subpass_count() == 3
    wireframe_drawable = graph.drawable(wireframe_id)
    drawable = graph.drawable(drawable_id)
    graph.camera((0, -30, 20), (0, 0, 0))
    document.add_font("Sample Face", io.BytesIO(image.read_bytes()), io.BytesIO(metrics.read_bytes()))
    document.style.font_families = ["Sample Face"]
    del document, graph, builder, scene, mesh
    gc.collect()
    assert normal_owner() is not None
    model = canvas.PropertyBag(teapot={"name": "Python teapot", "price": [{"x": 15, "y": 30}, {"x": 400, "y": 100}]})
    window.poll_events()
    with direct.DrawScope(window) as frame:
        deformation.record(frame)
        ui.update(frame, model)
        wireframe_drawable.draw(frame)
        drawable.draw(frame)
        ui.draw(frame)
    window.wait_idle()
    render_targets(window, holder)
    render_to_tensor_test(window, holder)
    rigging_render_test(window, holder)
    render_plot_test(window, holder)
    return 0


if __name__ == "__main__":
    if VULKAN:
        sys.exit(render())
    release = "--release" in sys.argv
    verbosity = 2 if release or os.environ.get("CI") else 1
    result = unittest.main(argv=[sys.argv[0]], verbosity=verbosity, exit=False).result
    if release:
        required_skips = [(test, reason) for test, reason in result.skipped
                          if not getattr(test, "_optional_skip", False)]
        for test, reason in required_skips:
            print(f"Required binding test {test.id()} skipped ({reason})", file=sys.stderr)
        if required_skips:
            sys.exit(1)
    sys.exit(not result.wasSuccessful())
