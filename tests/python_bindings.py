# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Exercise the public Python package using built-in and packaged sample assets."""

import gc
import io
import json
from math import pi
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import hotfish
import hotfish.canvas as canvas
import hotfish.direct as direct
import hotfish.linalg as linalg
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
PLOT = """<canvas vsize="320,180">
  <plot position="8,8" size="304,164" data="${run.samples}">
    <axis name="X" source="${x}" label="Step"/><axis name="Y" source="${y}" label="Value"/>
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
        identity = linalg.quaternionFromRotation(linalg.Mat4f.identity())
        rotation = linalg.rotationFromAxisAngle(axis, pi / 2)
        halfway = linalg.slerp(identity, linalg.quaternionFromRotation(rotation), 0.5)
        vector = linalg.rotationFromQuaternion(halfway) * linalg.Vec4f(1, 0, 0, 1)
        self.assertAlmostEqual(vector.x, 2 ** -0.5, places=6)
        self.assertAlmostEqual(vector.y, 2 ** -0.5, places=6)

        view = linalg.lookAt(offset, linalg.Vec3f(), axis)
        projection = linalg.perspective(pi / 4, 16 / 9, 0.1, 1000)
        transform = projection * view
        for value, expected in zip(struct.unpack("=16f", bytes(linalg.inverse(transform) * transform)),
                                   struct.unpack("=16f", bytes(linalg.Mat4f.identity()))):
            self.assertAlmostEqual(value, expected, places=4)

    def test_docstrings(self):
        self.assertIn("Vulkan presentation surface", direct.Window.__doc__)
        cursor_doc = direct.Window.cursorMode.__doc__
        self.assertIn("Get the current cursor mode.", cursor_doc)
        self.assertIn("Set the cursor mode and return the previous mode.", cursor_doc)
        self.assertIn("from a file", pyscene.Scene.loadWavefrontObj.__doc__)
        self.assertIn("pbr | Physically-based rendering", pyscene.Scene.builtinTechnique.__doc__)
        self.assertIn("Opacity of the whole overlay", canvas.Canvas.opacity.__doc__)
        self.assertIn("Register or replace a font family", canvas.Canvas.addFont.__doc__)
        self.assertIn("the entire canvas fits", canvas.Scale.__doc__)
        self.assertIn("named Canvas event", canvas.PropertyBag.setEventHandler.__doc__)

    def test_direct_types_and_shared_imports(self):
        self.assertIs(hotfish.direct, direct)
        self.assertIs(hotfish.pyscene, pyscene)
        self.assertIs(hotfish.canvas, canvas)
        self.assertIs(hotfish.DType, direct.DType)
        self.assertEqual(hotfish.physics.Tensor.zeros((2,)).dtype, direct.DType.float32)
        self.assertEqual(direct.Size2D(12, 10), direct.Size2D(12, 10))
        self.assertNotEqual(direct.Size2D(12, 10), direct.Size2D(10, 12))
        shader = direct.Shader.compile(VERTEX, direct.ShaderType.VERTEX)
        self.assertGreater(shader.sizeBytes(), 20)
        with self.assertRaises(direct.ShaderCompileError):
            direct.Shader.compile("#version 450\nthis is not GLSL", direct.ShaderType.VERTEX)

    def test_scene_nodes_and_mesh_streams(self):
        owner = pyscene.Scene()
        model = owner.loadWavefrontObj(ASSETS / "teapot.obj")
        mesh = model["Teapot01"]
        self.assertIsInstance(mesh, pyscene.Mesh)
        transform = owner.addTransform(name="offset").translate(1, 2, 3)
        self.assertEqual(transform.matrix[3], [1, 2, 3, 1])
        container = owner.addContainer("root")
        container.add(owner.addApply().set(transform).then(model))
        owner["root"] = container
        self.assertIs(owner.nodes["root"], owner["root"])
        self.assertIs(container.find("Teapot01"), mesh)
        self.assertEqual(len(container), 1)
        with self.assertRaises(ValueError):
            container.add(pyscene.Scene().addContainer())

        material = owner.addMaterial("pbr").setParam("roughnessFactor", 0.3)
        self.assertAlmostEqual(material.param("roughnessFactor"), 0.3)
        material.bindTexture("baseColorTexture", ASSETS / "dragon.png")
        self.assertIsInstance(material.texture("baseColorTexture"), pyscene.Texture)
        with self.assertRaises(KeyError):
            material.param("missing")
        self.assertEqual([a.name for a in mesh.vertexAttributes()], ["position", "normal", "texcoord"])
        stream = mesh.getIndexStream()
        length = stream.bytesRemaining()
        self.assertEqual(length, mesh.indexCount * 4)
        identifier = owner.addResource(memoryview(b"abc")[::-1])
        resource = owner.resource(identifier)
        self.assertEqual(bytes(resource), b"cba")
        owner.releaseResources()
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
            owner.loadglTF(filename)
            mesh = next(node for node in owner.all if isinstance(node, pyscene.Mesh))
            self.assertEqual(struct.unpack("<9f", mesh.getVertexStream("position").read()),
                             (1, -3, 2, 4, -6, 5, 7, -9, 8))
            self.assertEqual(struct.unpack("<9f", mesh.getVertexStream("normal").read()), (0, 0, 1) * 3)

    def test_procedural_triangle_mesh(self):
        scene = pyscene.Scene()
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        mesh = scene.addTriangleMesh(points, [(0, 1, 2)], normals=[(0, 0, 1)] * 3,
                                     texcoords=[(0, 0), (1, 0), (0, 1)], name="triangle")
        self.assertEqual(mesh.name, "triangle")
        self.assertEqual(mesh.indexCount, 3)
        self.assertEqual(struct.unpack("=3I", mesh.getIndexStream().read()), (0, 1, 2))
        self.assertEqual(struct.unpack("=9f", mesh.getVertexStream("position").read()),
                         (0, 0, 0, 1, 0, 0, 0, 1, 0))
        self.assertEqual(struct.unpack("=9f", mesh.getVertexStream("normal").read()), (0, 0, 1) * 3)
        self.assertEqual(struct.unpack("=6f", mesh.getVertexStream("texcoord").read()), (0, 0, 1, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, "index"):
            scene.addTriangleMesh(points, [(0, 1, 3)])
        with self.assertRaisesRegex(ValueError, "vertex attribute"):
            scene.addTriangleMesh(points, [(0, 1, 2)], normals=[(0, 0, 1)])

    def test_canvas_xml_and_programmatic_tree(self):
        document = canvas.Canvas.load(ASSETS / "canvas-ui.xml")
        self.assertEqual(document.scale, canvas.Scale.BESTFIT)
        self.assertEqual([binding.path for binding in document.bindingRequirements()],
                         ["teapot.name", "renamePlanet", "teapot.price", "teapot.price[].x", "teapot.price[].y"])
        self.assertTrue(any(rule.active for rule in document.stylesheet))

        document = canvas.Canvas()
        rectangle = document.addRectangle((3, 4), (200, 50))
        rectangle.style.backgroundGradient = canvas.LinearGradient((0, 0, 0, 1), (1, 1, 1, 1))
        text = rectangle.addText("${label}")
        line = rectangle.addPolyline()
        line.addPoint(("x", "y"), listBinding="samples")
        with self.assertRaises(TypeError):
            line.addText("invalid child")
        self.assertIs(rectangle.children[0], text)
        del document, rectangle
        gc.collect()
        self.assertEqual(text.content, "${label}")

        model = canvas.PropertyBag(label="original")
        model.setEventHandler("rename", lambda: model.set("label", "renamed"))
        model.eventHandler("rename")()
        self.assertEqual(model["label"], "renamed")

    def test_canvas_plot_xml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plot.xml"
            path.write_text(PLOT, encoding="utf-8")
            doc = canvas.Canvas.load(path)
            plot, = doc.children
            self.assertIsInstance(plot, canvas.Plot)
            self.assertEqual(plot.dataBinding, "run.samples")
            self.assertEqual(plot.children[1].dimension, canvas.PlotDimension.Y)
            self.assertEqual(plot.children[1].label, "Value")
            self.assertEqual([series.kind for series in plot.children[2:]],
                             [canvas.PlotMark.AREA, canvas.PlotMark.LINE, canvas.PlotMark.SCATTER])
            self.assertEqual(plot.children[-1].fields, ["x", "y"])
            requirements = {(item.path, item.type) for item in doc.bindingRequirements()}
            self.assertIn(("run.samples", canvas.BindingType.LIST), requirements)
            self.assertIn(("run.samples[].x", canvas.BindingType.NUMBER), requirements)
            self.assertIn(("run.samples[].y", canvas.BindingType.NUMBER), requirements)
            self.assertIn(("run.samples[].meta.name", canvas.BindingType.TEXT), requirements)
            for markup, error in (
                ('<plot/>', 'plot requires a data binding'),
                ('<line points="${x},${y}"/>', 'invalid parent for line'),
                ('<plot data="${rows}"><axis name="Z" source="${x}"/></plot>', 'axis name must be X or Y'),
                ('<plot data="${rows}"><axis name="X" source="${x}"/>'
                 '<axis name="x" source="${y}"/></plot>', 'declare each axis only once'),
                ('<plot data="${rows}"><line points="${x}"/></plot>', 'two comma-separated bindings'),
                ('<plot data="${rows}"><text>Wrong parent</text></plot>', 'invalid parent for text'),
            ):
                with self.subTest(markup=markup):
                    path.write_text(f"<canvas>{markup}</canvas>", encoding="utf-8")
                    with self.assertRaisesRegex(RuntimeError, error):
                        canvas.Canvas.load(path)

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
            self.assertEqual(plain.tagName, "text")
            self.assertEqual(plain.style.color, [1, 0, 0, 1])
            self.assertEqual(plain.style.letterSpacing, 0)
            self.assertEqual(hover.tagName, "text")
            self.assertTrue(hover.hover)
            self.assertEqual(hover.style.color, [0, 0, 1, 1])
            self.assertEqual(hover.style.letterSpacing, 0)
            self.assertEqual(rectangle.tagName, "rectangle")
            self.assertEqual(polyline.tagName, "polyline")
            self.assertTrue(polyline.active)
            self.assertEqual(named.className, "label")
            self.assertEqual(named.style.fontFamilies, ["Interface Mono"])
            self.assertEqual(named.style.letterSpacing, -0.5)
            self.assertEqual(ui.opacity, 0.75)
            self.assertEqual(ui.style.fontSize, 20)
            self.assertEqual(ui.style.letterSpacing, 1.25)
            self.assertEqual(ui.style.fontFamilies, ["Interface Serif", "sans-serif"])
            self.assertEqual(canvas.StyleRule("", plain.style, tagName="text").tagName, "text")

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
            self.assertEqual([(item.path, item.type) for item in ui.bindingRequirements()],
                             [("window.overlay", canvas.BindingType.BOOLEAN), ("ui.show", canvas.BindingType.BOOLEAN)])
            root_rule, base, visible, hidden = ui.stylesheet
            self.assertEqual(root_rule.tagName, "canvas")
            self.assertIs(root_rule.visibility, False)
            self.assertIsNone(base.visibility)
            self.assertAlmostEqual(base.style.transitionDuration, 0.18)
            self.assertIs(visible.visibility, True)
            self.assertEqual(visible.style.translation, [0, 0])
            self.assertIs(hidden.visibility, False)
            self.assertEqual(hidden.style.translation, [-8, 10])
            self.assertEqual(hidden.style.opacity, 0)
            panel.visibility = False
            self.assertIs(panel.visibility, False)
            self.assertEqual([item.path for item in ui.bindingRequirements()], ["window.overlay"])
            self.assertIs(canvas.StyleRule("panel", base.style, visibility=False).visibility, False)

            document.write_text('<canvas><text visibility="maybe"/></canvas>', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "visibility binding"):
                canvas.Canvas.load(document)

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
            self.assertEqual(ui.style.letterSpacing, 1.25)
            self.assertEqual(text.style.letterSpacing, 1.25)
            self.assertEqual(text.style.fontFamilies, ["var(--literal)"])
            self.assertEqual(rectangle.style.backgroundGradient.angle, 90)
            self.assertEqual(rectangle.style.backgroundGradient.start, [0, 0, 1, 1])
            self.assertEqual(rectangle.style.border.color, [0, 0, 1, 1])
            self.assertEqual(rectangle.style.boxShadows[0].color, [0, 0, 1, 1])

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
        document.addFont("Interface Sans", image, metrics)
        document.addFont("interface sans", io.BytesIO(image.read_bytes()), io.StringIO(metrics.read_text()))
        with self.assertRaises(TypeError):
            document.addFont("Interface Sans", image, io.BytesIO(metrics.read_bytes()))
        metadata = json.loads(metrics.read_text())
        metadata["atlas"]["width"] += 1
        with self.assertRaisesRegex(RuntimeError, "image dimensions"):
            document.addFont("Interface Sans", io.BytesIO(image.read_bytes()), io.StringIO(json.dumps(metadata)))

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
            self.assertEqual(field.valueBinding, "user.name")
            self.assertEqual(field.placeholder, "Name")
            self.assertTrue(ui.stylesheet[0].focus)
            [binding] = ui.bindingRequirements()
            self.assertEqual(binding.path, "user.name")
            self.assertTrue(binding.writable)
            added = ui.addTextInput("email", (12, 40), (200, 30), placeholder="Email")
            self.assertEqual(added.valueBinding, "email")
            document.write_text('<canvas><input placeholder="Name"/></canvas>', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "input requires a value binding"):
                canvas.Canvas.load(document)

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
        source = tensor.Tensor(device, (2,), hostVisible=True)
        position = tensor.Tensor(device, (2,), hostVisible=True)
        speed = tensor.Tensor(device, (2,), hostVisible=True)
        shader = direct.Shader.compile("""#version 450
layout(local_size_x = 2) in;
layout(std430, binding = 0) writeonly buffer Source { float values[]; } output_data;
void main() { output_data.values[gl_GlobalInvocationID.x] = 4.0 + gl_GlobalInvocationID.x; }
""", direct.ShaderType.COMPUTE)
        producer = device.addComputePipeline(shader, bindingCount=1)
        device.dispatch(producer, [direct.ComputeBinding(source.view.buffer, direct.ComputeAccess.WRITE)])
        program.run(device, [source.view, 0.5], [position.view, speed.view])
        self.assertEqual(program.workgroups, [1, 1, 1])
        self.assertEqual(struct.unpack("=2f", position.view.buffer.getData()), (6.5, 8.0))
        self.assertEqual(struct.unpack("=2f", speed.view.buffer.getData()), (5.0, 6.0))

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
        lengths = tensor.Tensor(device, (4,), hostVisible=True)
        forces = tensor.Tensor(device, (3, 2), hostVisible=True)
        positions.view.buffer.setData(0, struct.pack("=6f", 0, 0, 3, 0, 3, 4))
        connectivity.view.buffer.setData(0, struct.pack("=8I", 0, 1, 1, 2, 0, 1, 2, 2))
        self.assertEqual(connectivity.view.dtype, hotfish.DType.uint32)
        self.assertEqual(net.shape, [3, 2])
        self.assertGreater(len(program.shaders), 1)
        program.run(device, [positions.view, connectivity.view, 1.0], [lengths.view, forces.view])
        self.assertEqual(struct.unpack("=4f", lengths.view.buffer.getData()), (3, 4, 3, 0))
        self.assertEqual(struct.unpack("=6f", forces.view.buffer.getData()), (4, 0, -4, 3, 0, -3))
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
        state = tensor.Tensor(device, (2,), hostVisible=True)
        scratch = tensor.Tensor(device, (2,))
        sequence = tensor.Sequence()
        bindings = [state.view]
        sequence.append(tensor.compile(device, [x], [x + 1]), bindings, [scratch.view])
        sequence.append(tensor.compile(device, [x], [x * 2]), [scratch.view], [state.view])
        bindings.clear()
        del scratch
        state.view.buffer.setData(0, struct.pack("=2f", 1, 2))
        with state.external_access() as access:
            self.assertEqual(access.__dlpack_device__(), (1, 0))
            self.assertIn('"dltensor"', repr(access.__dlpack__()))
            self.assertIn('"dltensor_versioned"', repr(access.__dlpack__(max_version=(1, 0))))

            class VersionedExport:
                def __dlpack_device__(self):
                    return access.__dlpack_device__()

                def __dlpack__(self):
                    return access.__dlpack__(max_version=(1, 0))

            for producer in (access, VersionedExport()):
                alias = hotfish.physics.Tensor.from_dlpack(producer)
                self.assertEqual(alias.shape, (2,))
                del alias

            with self.assertRaises(BufferError):
                access.__dlpack__(copy=True)
            with self.assertRaisesRegex(RuntimeError, "external tensor access"):
                sequence.run(device)
        with self.assertRaisesRegex(RuntimeError, "enter the external"):
            access.__dlpack__()
        sequence.run(device, repetitions=3)
        self.assertEqual(struct.unpack("=2f", state.view.buffer.getData()), (22, 30))


def render_targets(window, holder):
    faces = (direct.CubeFace.POSITIVE_X, direct.CubeFace.NEGATIVE_X,
             direct.CubeFace.POSITIVE_Y, direct.CubeFace.NEGATIVE_Y,
             direct.CubeFace.POSITIVE_Z, direct.CubeFace.NEGATIVE_Z)
    colors = ((1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1),
              (1, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1))
    cube = holder.allocateImage(64, 64, cubemap=True)
    tint = holder.allocateImage(80, 40)
    assert (tint.width, tint.height) == (80, 40)
    capture = holder.addRenderPass(target=cube)
    face, copied = capture.addSubpass(), capture.addSubpass()
    copied.waitFor(face)
    tint_pass = holder.addRenderPass(tint)
    tint_subpass = tint_pass.addSubpass()
    display = holder.addRenderPass()
    display_subpass = display.addSubpass()
    vertex = direct.Shader.compile("""#version 450
void main() {
    const vec2 positions[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
    gl_Position = vec4(positions[gl_VertexIndex], 0, 1);
}
""", direct.ShaderType.VERTEX)

    def pipeline(subpass, fragment, descriptors=None, constants=0):
        builder = holder.addPipeline()
        builder.vertexShader(vertex)
        builder.fragmentShader(fragment)
        builder.backfaceCull(False)
        builder.depthTest(False)
        if descriptors is not None:
            builder.addDescriptorSet(descriptors)
        if constants:
            builder.addPushConstants(constants)
        return builder.attach(subpass)

    solid = """#version 450
layout(push_constant) uniform Solid { vec4 color; } fill;
layout(location = 0) out vec4 color;
void main() { color = fill.color; }
"""
    face_pipeline = pipeline(face, solid, constants=16)
    tint_pipeline = pipeline(tint_subpass, solid, constants=16)
    inputs = holder.addDescriptorSet()
    inputs.addInputAttachment(direct.PipelineAttachmentType.COLOR)
    copied_set = inputs.create()
    copy_pipeline = pipeline(copied, """#version 450
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput previous;
layout(location = 0) out vec4 color;
void main() { color = subpassLoad(previous); }
""", copied_set)
    textures = holder.addDescriptorSet()
    textures.addTexture(cube)
    textures.addTexture(tint)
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
    display_pipeline = pipeline(display_subpass, sample, sampled)
    feedback = pipeline(face, sample, sampled)

    # Include a face revisit and recycle both targets across frame slots without a host wait.
    for iteration in range(4):
        window.pollEvents()
        with direct.DrawScope(window) as frame:
            frame.pipeline(tint_pipeline)
            frame.pushConstants(struct.pack("=4f", 1, 1, 1, 1))
            frame.drawVertices(3)
            if iteration == 0:
                frame.renderPass(capture, faces[0])
                frame.pipeline(feedback)
                frame.descriptorSet(0, sampled)
                try:
                    frame.drawVertices(3)
                except RuntimeError as error:
                    assert "sample its own render target" in str(error)
                else:
                    raise AssertionError("the capture pass accepted a feedback loop")
            for index in (1, 0, 2, 3, 4, 5, 0):
                frame.renderPass(capture, faces[index])
                frame.pipeline(face_pipeline)
                frame.pushConstants(struct.pack("=4f", *colors[index]))
                frame.drawVertices(3)
                frame.pipeline(copy_pipeline)
                frame.descriptorSet(0, copied_set)
                frame.drawVertices(3)
            frame.pipeline(display_pipeline)
            frame.descriptorSet(0, sampled)
            frame.drawVertices(3)
    window.waitIdle()


def rigging_render_test(window, holder):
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
        node = scene.loadglTF(path / "rig.gltf")

    builder = scene.addRenderer()
    ids = [builder.addDrawable(node) for _ in range(3)]
    graph = builder.create(holder)
    cpu, gpu, rest = (graph.rig(identifier) for identifier in ids)
    assert cpu.jointNames == ["root", "child"]
    assert cpu.jointParents == [-1, 0]
    assert cpu.jointParentTransforms[0][3] == [0.25, 0, 0.25, 1]
    pose = cpu.jointPose("child")
    pose.translation = (0, 0, 1.5)
    pose.rotation = (0, 0, 0.5 ** 0.5, 0.5 ** 0.5)
    cpu.setJointPose("child", pose)
    assert rest.jointPose("child").translation == [0, 0, 1]

    pose_source = tensor.Tensor(holder, (2, 10))
    values = []
    for name in cpu.jointNames:
        p = cpu.jointPose(name)
        values.extend(p.translation + p.rotation + p.scale)
    pose_source.view.buffer.setData(0, struct.pack("=20f", *values))
    pose_input = tensor.input("pose", (2, 10))
    write_pose = tensor.compile(holder, [pose_input], [pose_input])
    points = tensor.input("points", (3, 3))
    copy_points = tensor.compile(holder, [points], [points])
    outputs = [tensor.Tensor(holder, (3, 3), hostVisible=True) for _ in ids]
    normal_output = tensor.Tensor(holder, (3, 3), hostVisible=True)

    for _ in range(window.frameSlotCount() + 1):
        window.pollEvents()
        with direct.DrawScope(window) as frame:
            buffer, offset, size = gpu.poseAnimation.region(frame)
            assert size == 80
            write_pose.record(frame, [pose_source.view], [tensor.TensorView(buffer, (2, 10), offset=offset)])
            cpu.record(frame)
            gpu.record(frame, uploadPose=False)
            rest.record(frame)
            for rig, output in zip((cpu, gpu, rest), outputs):
                buffer, offset, size = rig.deformedVertices(frame, 0, "position")
                assert size == 36
                copy_points.record(frame, [tensor.TensorView(buffer, (3, 3), offset=offset)], [output.view])
            buffer, offset, _ = gpu.deformedVertices(frame, 0, "normal")
            copy_points.record(frame, [tensor.TensorView(buffer, (3, 3), offset=offset)], [normal_output.view])
            for identifier in ids:
                graph.drawable(identifier).draw(frame)
    window.waitIdle()
    a, b, c = [struct.unpack("=9f", output.view.buffer.getData()) for output in outputs]
    weight = 128 / 255
    expected = [-2, 0, 0, -1.75, 0.75, 0.5, -2 + 0.25 * weight, -0.25 * weight, 1 + 0.5 * weight]
    expected_rest = [-2, 0, 0, -1, 0, 0, -2, 0, 1]
    assert all(abs(x - y) < 1e-5 for x, y in zip(a, expected)), a
    assert all(abs(x - y) < 1e-5 for x, y in zip(b, expected)), b
    assert all(abs(x - y) < 1e-5 for x, y in zip(c, expected_rest)), c
    normals = struct.unpack("=9f", normal_output.view.buffer.getData())
    assert all(abs(x - y) < 1e-5 for x, y in zip(normals[3:6], [1, 0, 0])), normals


def render_plot_test(window, holder):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "plot.xml"
        path.write_text(PLOT, encoding="utf-8")
        document = canvas.Canvas.load(path)
    render_pass = holder.addRenderPass()
    scene, layer, destination = (render_pass.addSubpass() for _ in range(3))
    renderer = canvas.CanvasRenderer(document, holder, scene, layer, destination)
    model = canvas.PropertyBag(run={"samples": []})
    samples = [{"x": x, "y": y, "meta": {"name": f"sample {x}"}}
               for x, y in enumerate([-4, 2, 2, None, 5, float("nan"), -3, 0])]
    for values in ([], samples[1:2], samples, samples[4:]):
        model["run"]["samples"] = values
        window.pollEvents()
        with direct.DrawScope(window) as frame:
            renderer.update(frame, model)
            frame.renderPass(render_pass)
            renderer.draw(frame)
    window.waitIdle()


def render():
    try:
        window = direct.Window(flags=direct.WindowCreateFlags.ENABLE_VALIDATION,
                               title="Hotfish Python smoke test", width=320, height=180)
    except RuntimeError as error:
        if str(error) in {"failed to initialize GLFW", "failed to create GLFW window",
                          "no suitable devices found", "failed to find GPUs with Vulkan support!"}:
            print(f"Skipping Vulkan bindings test because {error}")
            return 77
        raise

    holder = window.addResourceGroup()
    timeline = holder.createSemaphore(2)
    timeline.signal(3)
    assert timeline.value() == 3
    pass_ = holder.addRenderPass()
    subpass = pass_.addSubpass()
    builder = holder.addPipeline()
    builder.vertexShader(direct.Shader.compile(VERTEX, direct.ShaderType.VERTEX))
    builder.fragmentShader(FRAGMENT)
    builder.depthTest(False)
    builder.colorBlend()
    pipeline = builder.attach(subpass)
    assert pipeline.renderPass() is pass_
    assert pass_.getSubpass(0) is subpass
    image = holder.loadImage(io.BytesIO((ASSETS / "dragon.png").read_bytes()))
    assert image.width > 0
    buffer = holder.allocateBuffer(4, shared=True)
    buffer.setData(0, memoryview(b"abcd")[::-1])
    try:
        buffer.setData(2, b"too much data")
    except ValueError:
        pass
    else:
        raise AssertionError("oversized buffer write unexpectedly succeeded")

    window.pollEvents()
    with direct.DrawScope(window) as empty:
        size = empty.framebufferSize()
        assert size.width > 0 and size.height > 0
    window.pollEvents()
    with direct.DrawScope(window) as frame:
        frame.pipeline(pipeline)
        frame.drawVertices(3)
    try:
        frame.drawVertices(3)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a presented frame accepted drawing commands")

    scene = pyscene.Scene()
    mesh = scene.loadWavefrontObj(ASSETS / "teapot.obj")["Teapot01"]
    scene_pass = holder.addRenderPass(direct.MultisampleLevel.X4)
    source = mesh.getVertexStream("position").read()
    shape = (len(source) // 12, 3)
    positions = tensor.Tensor(holder, shape)
    positions.view.buffer.setData(0, source)
    indices = tensor.Tensor(holder, (shape[0],), dtype=hotfish.DType.uint32)
    indices.view.buffer.setData(0, struct.pack(f"={shape[0]}I", *range(shape[0])))
    vertices = tensor.Tensor(holder, shape)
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
    deformation.append(publish, [deformed.view], [vertices.view])
    builder = scene.addRenderer()
    wireframe = scene.builtinTechnique("wireframe").createMaterial()
    wireframe.setParam("baseColorFactor", (0.2, 0.3, 0.9, 1.0))
    wireframe_id = builder.addDrawable(scene.addApply().set(wireframe).then(mesh))
    drawable_id = builder.addDrawable(mesh)
    builder.bindVertexBuffer(mesh, "position", vertices.view.buffer)
    graph = builder.create(holder, scene_pass)
    wireframe_drawable = graph.drawable(wireframe_id)
    drawable = graph.drawable(drawable_id)
    graph.camera((0, -30, 20), (0, 0, 0))
    layer, destination = scene_pass.addSubpass(), scene_pass.addSubpass()
    document = canvas.Canvas.load(ASSETS / "canvas-ui.xml")
    document.addTextInput("teapot.name", (30, 820), (240, 40), placeholder="Name")
    image = FONTS / "OpenSans-Regular.png"
    metrics = FONTS / "OpenSans-Regular.json"
    ui = canvas.CanvasRenderer(document, holder, scene_pass.getSubpass(layer.index() - 1), layer, destination,
                               atlasImage=io.BytesIO(image.read_bytes()), atlasMetrics=io.StringIO(metrics.read_text()))
    document.addFont("Sample Face", io.BytesIO(image.read_bytes()), io.BytesIO(metrics.read_bytes()))
    document.style.fontFamilies = ["Sample Face"]
    del document, graph, builder, scene, mesh
    gc.collect()
    model = canvas.PropertyBag(teapot={"name": "Python teapot", "price": [{"x": 15, "y": 30}, {"x": 400, "y": 100}]})
    window.pollEvents()
    with direct.DrawScope(window) as frame:
        deformation.record(frame)
        ui.update(frame, model)
        wireframe_drawable.draw(frame)
        drawable.draw(frame)
        ui.draw(frame)
    window.waitIdle()
    render_targets(window, holder)
    rigging_render_test(window, holder)
    render_plot_test(window, holder)
    return 0


if __name__ == "__main__":
    if VULKAN:
        sys.exit(render())
    unittest.main(argv=[sys.argv[0]])
