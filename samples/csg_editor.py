# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""A one-file CSG editor. Run with Hotfish on PYTHONPATH. Middle-drag to orbit."""
import argparse
from array import array
from base64 import b64encode
from dataclasses import dataclass, replace
from itertools import chain
import json
from math import cos, hypot, pi, sin, tau
from pathlib import Path
from struct import pack

from hotfish import canvas, direct, geom, linalg, pyscene

V2, V3, V4 = linalg.Vec2f, linalg.Vec3f, linalg.Vec4f
AXES = (V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1))
AXIS_COLORS = ((1, .25, .26), (.35, .92, .50), (.29, .65, 1))
PALETTE = ((.26, .58, .79), (.91, .52, .23), (.61, .47, .86), (.26, .72, .63))
PANEL = 270
HANDLE_RADIUS = 92
VERTICES = direct.BufferUsageFlag.VERTICES
UPLOADED_VERTICES = VERTICES | direct.BufferUsageFlag.WRITABLE


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return V3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def xyz(v):
    return V3(v.x, v.y, v.z)


def point(matrix, v, w=1):
    return xyz(matrix * V4(*v, w))


def around(pivot, transform):
    return linalg.translation(pivot) * transform * linalg.translation(-1 * pivot)


def primitive(kind, sectors=40):
    if kind == "Box":
        return geom.PolygonMesh.cuboid(1.8, 1.65, 1.8).to_triangle_mesh()
    angles = [tau * i / sectors for i in range(sectors)]
    if kind == "Cylinder":
        positions = [(0.62 * cos(a), 0.62 * sin(a), z) for z in (-1.1, 1.1) for a in angles]
        faces = [list(reversed(range(sectors))), list(range(sectors, 2 * sectors))]
        for i in range(sectors):
            j = (i + 1) % sectors
            faces.append([i, j, j + sectors, i + sectors])
        return geom.PolygonMesh(positions, faces).to_triangle_mesh()
    rings = 20
    positions = [(0, 0, -1)]
    for ring in range(1, rings):
        lat = pi * (ring / rings - .5)
        positions.extend((cos(lat) * cos(a), cos(lat) * sin(a), sin(lat)) for a in angles)
    top = len(positions)
    positions.append((0, 0, 1))
    faces = []
    for i in range(sectors):
        j = (i + 1) % sectors
        faces.append((0, 1 + j, 1 + i))
        for ring in range(rings - 2):
            a, b = 1 + ring * sectors + i, 1 + ring * sectors + j
            faces.extend(((a, b, b + sectors), (a, b + sectors, a + sectors)))
        faces.append((top - sectors + i, top - sectors + j, top))
    return geom.TriangleMesh(positions, faces)


def facets(mesh):
    """Expand triangles for flat shading, with hard edges on the Boolean cuts."""
    positions = [V3(*p) for p in mesh.positions]
    for a, b, c in mesh.triangles:
        u, v, w = positions[a], positions[b], positions[c]
        normal = cross(v - u, w - u)
        length = hypot(*normal)
        if length > 0:
            yield (u, v, w), normal / length


class Geometry:
    def __init__(self, mesh):
        self.mesh = mesh
        self.bvh = mesh.bounding_volume_hierarchy()
        self.buffer = None
        self.count = 0

    def upload(self, window):
        vertices = array("f")
        for triangle, normal in facets(self.mesh):
            for p in triangle:
                vertices.extend((*p, *normal))
        self.count = len(vertices) // 6
        resources = window.add_resource_group()
        self.buffer = resources.allocate_buffer(len(vertices) * vertices.itemsize, UPLOADED_VERTICES)
        self.buffer.set_data(0, vertices)


@dataclass(frozen=True)
class Solid:
    name: str
    geometry: Geometry
    model: linalg.Mat4f
    color: tuple

    @property
    def pivot(self):
        return xyz(self.model[3])

    def world_mesh(self):
        return self.geometry.mesh.edit().transform(self.model).finish()


def export_gltf(solids, path):
    """Write glTF 2.0 JSON with its aligned binary buffer embedded as a data URI."""
    data = bytearray()
    views, accessors, meshes, materials, nodes = [], [], [], [], []

    def accessor(values, component, kind, count, target, **bounds):
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(values), target=target))
        data.extend(values)
        data.extend(b"\0" * (-len(data) % 4))
        accessors.append(dict(bufferView=len(views) - 1, componentType=component, count=count, type=kind, **bounds))
        return len(accessors) - 1

    def y_up(v):
        return (v.x, v.z, -v.y)

    for solid in solids:
        positions, normals = [], []
        for triangle, normal in facets(solid.world_mesh()):
            positions.extend(y_up(p) for p in triangle)
            normals.extend([y_up(normal)] * 3)
        count = len(positions)
        if not count:
            continue
        lo = [min(p[i] for p in positions) for i in range(3)]
        hi = [max(p[i] for p in positions) for i in range(3)]
        pos = accessor(pack(f"<{count * 3}f", *chain.from_iterable(positions)), 5126, "VEC3",
                       count, 34962, min=lo, max=hi)
        nor = accessor(pack(f"<{count * 3}f", *chain.from_iterable(normals)), 5126, "VEC3", count, 34962)
        idx = accessor(pack(f"<{count}I", *range(count)), 5125, "SCALAR", count, 34963)
        materials.append(dict(pbrMetallicRoughness=dict(baseColorFactor=[*solid.color, 1.0],
                                                       metallicFactor=0.0, roughnessFactor=.65)))
        meshes.append(dict(name=solid.name, primitives=[
            dict(attributes=dict(POSITION=pos, NORMAL=nor), indices=idx, material=len(materials)-1)]))
        nodes.append(dict(name=solid.name, mesh=len(meshes)-1))
    if not meshes:
        raise ValueError("Add a solid before exporting.")
    uri = "data:application/octet-stream;base64," + b64encode(data).decode("ascii")
    model = dict(asset=dict(version="2.0", generator="Hotfish CSG Editor"), scene=0,
                 scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, materials=materials,
                 buffers=[dict(uri=uri, byteLength=len(data))], bufferViews=views, accessors=accessors)
    text = json.dumps(model, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


class Camera:
    def __init__(self, window, render_pass):
        # The grid and solids use direct draw commands with the scene graph camera.
        self.graph = pyscene.Scene().add_renderer().create(window, render_pass)
        target, offset = V3(0, 0, 1), V3(3.50, -5.45, 3.79)
        self.graph.camera(tuple(target + offset), tuple(target))
        self.orbit = pyscene.OrbitControl(self.graph, hypot(*offset))

    def prepare(self, frame, size):
        self.w, self.h = max(size.width, 1), max(size.height, 1)
        self.graph.prepare_projection(frame, (min(.7, PANEL / self.w), 0))
        self.projection = linalg.Mat4f(*(V4(*column) for column in self.graph.projection()))
        self.update_view()

    def update_view(self):
        self.view = linalg.Mat4f(*(V4(*column) for column in self.graph.view()))
        self.vp = self.projection * self.view

    def ndc(self, pixel):
        return V2(2 * pixel.x / self.w - 1, 2 * pixel.y / self.h - 1)

    def project(self, p):
        if -(self.view * V4(*p, 1)).z <= .1:
            return None
        q = self.graph.screen_coordinate(*p)
        return V2(q.x, q.y)

    def ray(self, pixel):
        origin, direction = self.graph.world_ray(direct.WindowCoordinate(*pixel))
        return V3(*origin), V3(*direction)

    def world_per_pixel(self, p):
        depth = -(self.view * V4(*p, 1)).z
        return 2 * max(depth, .1) / (abs(self.projection[1].y) * self.h)


@dataclass
class Handle:
    axis: int
    pixels: list
    world_size: float


def handles(camera, pivot, mode):
    base = camera.project(pivot)
    if base is None:
        return []
    size = HANDLE_RADIUS * camera.world_per_pixel(pivot)
    result = []
    for i, axis in enumerate(AXES):
        if mode == "Rotate":
            u, v = AXES[(i + 1) % 3], AXES[(i + 2) % 3]
            points = [camera.project(pivot + size * (cos(tau * j / 48) * u + sin(tau * j / 48) * v))
                      for j in range(49)]
        else:
            tip = camera.project(pivot + size * axis)
            if tip is None or hypot(*(tip - base)) < 16:
                continue
            points = [base + (tip - base) * .13, tip]
        if all(p is not None for p in points):
            result.append(Handle(i, points, size))
    return result


def hit_handle(gizmos, mouse):
    best, hit = 10, None
    for item in gizmos:
        for a, b in zip(item.pixels, item.pixels[1:]):
            segment = b - a
            length = hypot(*segment)
            if length < 1e-3:
                continue
            tangent = segment / length
            t = max(0, min(length, dot(mouse - a, tangent)))
            distance = hypot(*(mouse - a - tangent * t))
            if distance < best:
                best, hit = distance, (item, tangent)
    return hit


class Drag:
    def __init__(self, solid, item, tangent, mouse, mode, camera):
        self.solid, self.item, self.mode = solid, item, mode
        self.axis = AXES[item.axis]
        self.pivot = solid.pivot
        if mode == "Rotate":
            kind, sensitivity = pyscene.AxisDragMode.ANGULAR, 1 / HANDLE_RADIUS
        else:
            kind = pyscene.AxisDragMode.LINEAR
            sensitivity = item.world_size / hypot(*(item.pixels[-1] - camera.project(self.pivot)))
        self.control = pyscene.AxisDrag(camera.graph, kind, tuple(self.pivot), tuple(self.axis),
                                       direct.WindowCoordinate(*mouse), direct.WindowCoordinate(*tangent),
                                       sensitivity)

    def update(self, mouse):
        delta = self.control.update(direct.WindowCoordinate(*mouse))
        if self.mode == "Rotate":
            operation = around(self.pivot, linalg.rotation_from_axis_angle(self.axis, delta))
        elif self.mode == "Move":
            operation = linalg.translation(self.axis * delta)
        else:
            scale = linalg.Mat4f.identity()
            factor = 1 + delta / self.item.world_size
            scale[self.item.axis][self.item.axis] = max(.08, min(24, factor))
            operation = around(self.pivot, scale)
        return replace(self.solid, model=operation * self.solid.model)


SOLID_VERTEX = """#version 450
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=0) out vec3 normal;
layout(location=1) out vec3 color;
layout(push_constant) uniform Params { mat4 mvp; vec4 nx; vec4 ny; vec4 nz; vec4 paint; } pc;
void main() {
    gl_Position = pc.mvp * vec4(p, 1);
    normal = mat3(pc.nx.xyz, pc.ny.xyz, pc.nz.xyz) * n;
    color = pc.paint.xyz;
}
"""
SOLID_FRAGMENT = """#version 450
layout(location=0) in vec3 normal;
layout(location=1) in vec3 color;
layout(location=0) out vec4 outputColor;
void main() {
    vec3 n = normalize(normal);
    float key = max(0, dot(n, normalize(vec3(-.45, -.55, .85))));
    float fill = max(0, dot(n, normalize(vec3(.65, .75, .36))));
    outputColor = vec4(color * (.36 + .55 * key + .24 * fill), 1);
}
"""
COLOR_VERTEX = """#version 450
layout(location=0) in vec3 p;
layout(location=1) in vec3 rgb;
layout(location=0) out vec3 color;
layout(push_constant) uniform Params { mat4 mvp; } pc;
void main() { gl_Position = pc.mvp * vec4(p, 1); color = rgb; }
"""
COLOR_FRAGMENT = """#version 450
layout(location=0) in vec3 color;
layout(location=0) out vec4 outputColor;
void main() { outputColor = vec4(color, 1); }
"""


def grid_vertices():
    for i in range(-12, 13):
        neutral = (.15, .18, .23) if i % 4 == 0 else (.091, .112, .150)
        x_color = (.28, .106, .12) if i == 0 else neutral
        y_color = (.095, .245, .15) if i == 0 else neutral
        yield from ((-12, i, 0, *x_color), (12, i, 0, *x_color),
                    (i, -12, 0, *y_color), (i, 12, 0, *y_color))


def gizmo_triangles(items, active_axis, mode):
    def line(a, b, width):
        d = b - a
        length = hypot(*d)
        if length < .1:
            return ()
        n = V2(-d.y, d.x) * (width * .5 / length)
        return a - n, b - n, b + n, a - n, b + n, a + n

    for item in items:
        hot = item.axis == active_axis
        color = (1, .83, .34) if hot else AXIS_COLORS[item.axis]
        width = 5 if hot else 3
        for a, b in zip(item.pixels, item.pixels[1:]):
            for p in line(a, b, width):
                yield p, color
        if mode != "Rotate":
            a, b = item.pixels
            d = (b - a) / hypot(*(b - a))
            n = V2(-d.y, d.x)
            if mode == "Move":
                tip, tail = b + d * 4, b - d * 12
                head = tip, tail + n * 7, tail - n * 7
            else:
                x, y = V2(6, 0), V2(0, 6)
                head = b - x - y, b + x - y, b + x + y, b - x - y, b + x + y, b - x + y
            for p in head:
                yield p, color


class Viewport:
    def __init__(self, window, ui):
        self.window = window
        ui.scene_subpass.clear_color((.038, .052, .079, 1))
        self.solids = self.pipeline(ui, SOLID_VERTEX, SOLID_FRAGMENT, 128)
        self.grid = self.pipeline(ui, COLOR_VERTEX, COLOR_FRAGMENT, 64, lines=True)
        self.gizmo = self.pipeline(ui, COLOR_VERTEX, COLOR_FRAGMENT, 64, depth=False)
        grid = array("f", chain.from_iterable(grid_vertices()))
        self.grid_count = len(grid) // 6
        self.grid_buffer = window.allocate_buffer(len(grid) * grid.itemsize, UPLOADED_VERTICES)
        self.grid_buffer.set_data(0, grid)
        self.handle_buffers = [
            window.allocate_buffer(32 * 1024, VERTICES | direct.BufferUsageFlag.SHARED)
            for _ in range(window.frame_slot_count())
        ]

    def pipeline(self, ui, vertex, fragment, push_size, *, depth=True, lines=False):
        builder = self.window.add_pipeline()
        builder.vertex_shader(vertex)
        builder.fragment_shader(fragment)
        builder.add_push_constants(push_size)
        builder.add_vertex_binding(0, direct.DType.float32, [3, 3])
        builder.depth_test(depth)
        builder.backface_cull(False)
        if lines:
            builder.topology(direct.PrimitiveTopology.LINE_LIST)
        return builder.attach(ui.render_pass)

    def draw(self, frame, editor, items, hot):
        camera = editor.camera
        frame.pipeline(self.grid)
        frame.vertex_buffer(self.grid_buffer)
        frame.push_constants(bytes(camera.vp))
        frame.draw_vertices(self.grid_count)
        frame.pipeline(self.solids)
        for key, solid in editor.solids.items():
            geometry = solid.geometry
            if geometry.buffer is None:
                geometry.upload(self.window)
            inverse = linalg.inverse(solid.model)
            normals = [component for i in range(3) for component in
                       (inverse[0][i], inverse[1][i], inverse[2][i], 0)]
            color = solid.color
            if key == editor.primary:
                color = tuple(.23 + .77 * v for v in color)
            elif key == editor.secondary:
                color = tuple(.5 * src + .5 * tint for src, tint in zip(color, (.98, .48, .20)))
            frame.push_constants(bytes(camera.vp * solid.model) + pack("=16f", *normals, *color, 1))
            frame.vertex_buffer(geometry.buffer)
            frame.draw_vertices(geometry.count)
        if items:
            pixels = array("f")
            for p, color in gizmo_triangles(items, hot, editor.mode):
                pixels.extend((*camera.ndc(p), 0, *color))
            buffer = self.handle_buffers[frame.frame_slot()]
            buffer.set_data(0, pixels)
            frame.pipeline(self.gizmo)
            frame.vertex_buffer(buffer)
            frame.push_constants(bytes(linalg.Mat4f.identity()))
            frame.draw_vertices(len(pixels) // 6)


CSS = """
.sidebar { background: #121b2a; border: 1px solid #26374e; }
text { color: #ebf1ff; font-size: 14px; }
.title { font-size: 24px; color: #f1f6ff; }
.section { font-size: 13px; color: #90abcd; }
.hint { font-size: 12px; color: #afbed5; }
.status { font-size: 13px; color: #d1e7ff; }
button { background: #202e42; color: #e1eafa; border: 1px solid #344864;
         border-radius: 6px; font-size: 13px; }
button:hover { background: #314965; }
button:active { background: #476987; }
button:disabled { background: #182336; color: #8292ac; border: 1px solid #28374e; }
.chosen { background: #234f67; border: 1px solid #5793ab; }
.operand { background: #523b2d; border: 1px solid #95774f; }
.export { background: #29536b; border: 1px solid #4e819b; }
input { background: #152237; color: #e1eafa; border: 1px solid #344864;
        border-radius: 6px; font-size: 13px; }
input:focus { border: 1px solid #80c5de; }
"""


class Editor:
    def __init__(self, window, path):
        self.window = window
        self.solids = {}
        self.primitives = {}
        self.next_id = 1
        self.primary = self.secondary = None
        self.mode = "Move"
        self.drag = None
        self.history = []
        self.picking_b = False
        self.mouse = V2(-1, -1)
        self.ui_values = {"path": str(path), "status": "", "selection": ""}
        self.events = {}
        self.document = canvas.parse_xml('<canvas scale="none" vsize="1200,760"/>', CSS)
        self.panel = self.document.add_rectangle((0, 0), (PANEL, 760), ["sidebar"])
        self.rows = []
        self.build_panel()
        self.ui = canvas.CanvasRenderer(self.document, window, multisample_level=direct.MultisampleLevel.X4)
        self.camera = Camera(window, self.ui.render_pass)
        self.viewport = Viewport(window, self.ui)
        self.add("Box", (-.32, 0, .92))
        box = self.primary
        self.add("Cylinder", (.23, -.12, 1.15))
        self.primary, self.secondary = box, self.primary
        self.history.clear()
        self.message("Try Subtract to drill the box.")

    def message(self, text):
        self.ui_values["status"] = text

    def button(self, parent, label, x, y, width, callback, css=""):
        event = f"action{len(self.events)}"
        self.events[event] = callback
        return parent.add_button(label, (x, y), (width, 30), on_click=event, classes=[css] if css else [])

    def build_panel(self):
        p = self.panel

        def text(label, y, css="section"):
            return p.add_text(label, (16, y), (238, 24), [css])

        text("CSG Editor", 15, "title").size = (238, 34)
        text("ADD SOLID", 61)
        for i, kind in enumerate(("Box", "Sphere", "Cylinder")):
            self.button(p, kind, 16 + 81 * i, 86, 76, lambda k=kind: self.add(k))
        text("TRANSFORM", 129)
        self.modes = {
            mode: self.button(p, mode, 16 + 81 * i, 154, 76, lambda m=mode: self.set_mode(m))
            for i, mode in enumerate(("Move", "Rotate", "Scale"))
        }
        text("${selection}", 191, "hint")
        text("BOOLEAN  A / B", 222)
        self.booleans = [
            self.button(p, name, 16 + 81 * i, 247, 76, lambda op=name: self.combine(op))
            for i, name in enumerate(("Union", "Intersect", "Subtract"))
        ]
        text("SOLIDS", 291)
        self.pick_button = self.button(p, "Pick B", 179, 282, 75, self.begin_pick)
        self.objects = p.add_scroll_panel((16, 319), (238, 190))
        self.footer = p.add_rectangle((16, 525), (238, 219))
        f = self.footer
        self.button(f, "Undo", 0, 0, 76, self.undo)
        self.button(f, "Delete", 81, 0, 76, self.delete)
        self.button(f, "Frame", 162, 0, 76, self.frame_selection)
        f.add_text("EXPORT", (0, 44), (238, 24), ["section"])
        f.add_text_input("path", (0, 69), (238, 30), placeholder="model.gltf")
        self.button(f, "Export glTF", 0, 107, 238, self.export, "export")
        f.add_text("${status}", (0, 145), (238, 22), ["status"])
        f.add_text("Middle drag: orbit    Scroll: zoom", (0, 171), (238, 20), ["hint"])
        f.add_text("Shift + middle drag: pan", (0, 193), (238, 20), ["hint"])

    def checkpoint(self):
        self.history.append((self.solids.copy(), self.primary, self.secondary))
        del self.history[:-32]

    def add(self, kind, at=None):
        if kind not in self.primitives:
            self.primitives[kind] = Geometry(primitive(kind))
        key = self.next_id
        self.next_id += 1
        g = self.primitives[kind]
        if at is None:
            x, y, _ = self.camera.orbit.target
            at = (x + .23 * (key % 3 - 1), y + .22 * (key % 2), -g.mesh.bounds.min[2] + .02)
        self.checkpoint()
        self.solids[key] = Solid(f"{kind} {key}", g, linalg.translation(V3(*at)), PALETTE[(key - 1) % len(PALETTE)])
        self.primary = key
        self.picking_b = False
        self.message(f"Added {self.solids[key].name}.")

    def set_mode(self, mode):
        self.mode = mode
        self.picking_b = False
        self.message(f"Drag an axis to {mode.lower()}.")

    def select(self, key):
        if self.picking_b or self.window.keyboard_modifiers().shift_pressed():
            if key == self.primary:
                self.message("Pick a different solid for B.")
                return
            if self.primary is None:
                self.primary = next((i for i in self.solids if i != key), None)
            self.secondary = key
            self.picking_b = False
        elif key is not None and key == self.secondary:
            self.primary, self.secondary = self.secondary, self.primary
        else:
            self.primary = key
        if key is not None:
            self.message(f"Selected {self.solids[key].name}.")

    def begin_pick(self):
        self.picking_b = not self.picking_b
        self.message("Click a solid to set B." if self.picking_b else "Pick B cancelled.")

    def combine(self, operation):
        if self.primary is None or self.secondary is None:
            return
        left, right = self.solids[self.primary], self.solids[self.secondary]
        try:
            a, b = left.world_mesh().edit(), right.world_mesh()
            result = {"Union": a.__or__, "Intersect": a.__and__, "Subtract": a.__sub__}[operation](b).finish()
            if not result.num_triangles:
                self.message("The result is empty.")
                return
            pivot = (V3(*result.bounds.min) + V3(*result.bounds.max)) * .5
            geometry = Geometry(result.edit().translate(tuple(-1 * pivot)).finish())
        except (RuntimeError, ValueError) as error:
            print(error)
            self.message("Boolean failed. See terminal.")
            return
        self.checkpoint()
        del self.solids[self.secondary]
        self.solids[self.primary] = Solid(f"{operation} {self.primary}", geometry, linalg.translation(pivot), left.color)
        self.secondary = None
        self.picking_b = False
        self.message(f"{operation}: {result.num_triangles} triangles.")

    def delete(self):
        if self.primary is None:
            return
        self.checkpoint()
        del self.solids[self.primary]
        self.primary = next((key for key in self.solids if key != self.secondary), self.secondary)
        if self.secondary == self.primary:
            self.secondary = None
        self.picking_b = False
        self.message("Deleted solid.")

    def undo(self):
        if self.history:
            self.solids, self.primary, self.secondary = self.history.pop()
            self.picking_b = False
            self.message("Undid last edit.")

    def export(self):
        try:
            path = Path(self.ui_values["path"].strip() or "model.gltf").expanduser()
            if path.suffix.lower() != ".gltf":
                path = path.with_suffix(".gltf")
            export_gltf(self.solids.values(), path)
        except FileExistsError:
            self.message("File exists. Choose a new name.")
        except (OSError, ValueError, RuntimeError) as error:
            print(error)
            self.message("Export failed. See terminal.")
        else:
            self.message(f"Saved {path.name}")
            print(f"Exported {path.resolve()}")

    def frame_selection(self):
        if self.primary is None:
            self.camera.orbit.frame((0, 0, 1), 7.5)
        else:
            solid = self.solids[self.primary]
            bounds = solid.geometry.mesh.bounds
            dims = V3(*bounds.max) - V3(*bounds.min)
            size = max(hypot(*point(solid.model, dims[i] * axis, 0)) for i, axis in enumerate(AXES))
            self.camera.orbit.frame(tuple(solid.pivot), max(1.8, size * 3))

    def sync_panel(self, width, height):
        self.document.virtual_size = (width, height)
        self.panel.size = (PANEL, height)
        self.footer.position = (16, max(403, height - 225))
        self.objects.size = (238, max(76, height - 552))
        self.objects.content_size = (238, max(1, 35 * len(self.solids)))
        while len(self.rows) < len(self.solids):
            row_index = len(self.rows)
            self.rows.append(self.button(self.objects, "", 0, 35 * row_index, 228,
                                         lambda i=row_index: self.select_row(i)))
        keys = list(self.solids)
        for index, row in enumerate(self.rows):
            row.visibility = index < len(keys)
            if index < len(keys):
                key = keys[index]
                tag = "A   " if key == self.primary else "B   " if key == self.secondary else "     "
                row.label = tag + self.solids[key].name
                row.classes = ["chosen"] if key == self.primary else ["operand"] if key == self.secondary else []
        for mode, button in self.modes.items():
            button.classes = ["chosen"] if mode == self.mode else []
        self.pick_button.classes = ["chosen"] if self.picking_b else []
        for button in self.booleans:
            button.disabled = self.primary is None or self.secondary is None
        solid = self.solids.get(self.primary)
        self.ui_values["selection"] = (f"{solid.name}  /  {solid.geometry.mesh.num_triangles} tris"
                                       if solid else "Select a solid")

    def select_row(self, row):
        keys = list(self.solids)
        if row < len(keys):
            self.select(keys[row])

    def pick(self, mouse):
        origin, ray = self.camera.ray(mouse)
        nearest, best = None, 1e12
        for key, solid in self.solids.items():
            inverse = linalg.inverse(solid.model)
            # Keep the local ray unnormalized so hit times stay comparable in world units.
            hit = solid.geometry.bvh.intersect(tuple(point(inverse, origin)), tuple(point(inverse, ray, 0)), best)
            if hit is not None and hit[1] < best:
                nearest, best = key, hit[1]
        return nearest

    def gizmos(self):
        solid = self.solids.get(self.primary)
        return handles(self.camera, solid.pivot, self.mode) if solid else []

    def input(self, frame, size):
        camera, window = self.camera, self.window
        q = window.mouse_position()
        self.mouse = V2(q.x, q.y)
        buttons = window.mouse_buttons()
        camera.orbit.update(allow_input=self.drag is None and self.mouse.x >= PANEL and not buttons.left_pressed())
        camera.prepare(frame, size)

        pointer = direct.PointerEventType
        for event in window.input_events():
            data = event.data
            if (isinstance(data, direct.KeyEvent) and data.key == direct.Key.ESCAPE
                    and data.action == direct.KeyAction.PRESS):
                if self.drag is not None:
                    self.solids[self.primary] = self.drag.solid
                    self.drag = None
                    self.history.pop()
                    self.message("Transform cancelled.")
                elif self.picking_b:
                    self.begin_pick()
            if not isinstance(data, direct.PointerEvent):
                continue
            position = V2(data.position.x, data.position.y)
            if self.drag is not None:
                if data.type in (pointer.MOVE, pointer.RELEASE):
                    self.solids[self.primary] = self.drag.update(position)
                if data.type in (pointer.RELEASE, pointer.CANCEL):
                    self.drag = None
                continue
            if data.type != pointer.PRESS or position.x < PANEL or buttons.middle_pressed():
                continue
            modified = window.keyboard_modifiers().shift_pressed()
            gizmo = hit_handle(self.gizmos(), position) if not self.picking_b and not modified else None
            if gizmo:
                self.checkpoint()
                self.drag = Drag(self.solids[self.primary], *gizmo, position, self.mode, camera)
                self.message(f"{self.mode} along {'XYZ'[gizmo[0].axis]}. Esc cancels.")
            else:
                key = self.pick(position)
                if key is not None or not (self.picking_b or modified):
                    self.select(key)

    def draw(self, frame):
        size = self.window.size
        self.input(frame, size)
        self.sync_panel(max(1, size.width), max(1, size.height))
        self.ui.update(frame, self.ui_values, self.events)
        self.camera.update_view()
        items = self.gizmos()
        hovered = hit_handle(items, self.mouse) if self.mouse.x >= PANEL else None
        axis = self.drag.item.axis if self.drag else (hovered[0].axis if hovered else None)
        self.viewport.draw(frame, self, items, axis)
        self.ui.draw(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("model.gltf"), help="Initial export filename")
    parser.add_argument("--frames", type=int, help="Exit after this many frames")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    window = direct.Window(title="Hotfish CSG Editor", width=1200, height=760)
    editor = Editor(window, args.output)
    frames = 0
    try:
        while not window.should_close() and (args.frames is None or frames < args.frames):
            window.poll_events()
            with direct.DrawScope(window) as frame:
                editor.draw(frame)
            frames += 1
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
