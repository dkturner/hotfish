# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Headless glTF material reference scenes. No external assets or image libraries required."""

import argparse
import base64
import json
import math
from pathlib import Path
import struct
import tempfile
import zlib

from hotfish import direct, pyscene, tensor


def uri(kind, data):
    return "data:" + kind + ";base64," + base64.b64encode(data).decode("ascii")


def texture(pixels, width=None):
    """Encode row-major RGBA pixels as a glTF PNG, defaulting to one row."""
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    width = len(pixels) if width is None else width
    if width <= 0 or not pixels or len(pixels) % width:
        raise ValueError("expected complete rows of pixels")
    header = struct.pack(">2I5B", width, len(pixels)//width, 8, 6, 0, 0, 0)
    rows = bytearray()
    for i in range(0, len(pixels), width):
        rows.append(0)  # PNG filter type None
        for pixel in pixels[i:i+width]:
            rows.extend(pixel)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return {"uri": uri("image/png", data)}


def import_panel(scene, material, images=(), tangent=None, mirror=False, reverse=False, normals=True, tint=None,
                 reflected=False, skinned=False, texture_width=None):
    # The two strips meet at x = 0. The right strip can have mirrored UVs.
    data = bytearray()
    views, accessors = [], []

    def stream(values, components, integer=False):
        data.extend(b"\0" * (-len(data) % 4))
        block = struct.pack("<" + ("H" if integer else "f") * len(values), *values)
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(block)})
        data.extend(block)
        accessors.append({"bufferView": len(views)-1, "componentType": 5123 if integer else 5126,
                          "type": "SCALAR" if components == 1 else f"VEC{components}", "count": len(values)//components})
        return len(accessors)-1

    points, uv, tangents, indices = [], [], [], []
    for side in range(2):
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            points.extend((side + u - 1, 0, 1 - 2*v))
            sign = -1 if side and mirror else 1
            uv.extend((u if sign == 1 else 1-u, v))
            tangents.extend((sign, 0, 0, sign * (tangent or 1)))
        indices.extend(4*side+i for i in (0, 1, 2, 0, 2, 3))
    attrs = {"POSITION": stream(points, 3)}
    accessors[0].update(min=[-1, 0, -1], max=[1, 0, 1])
    if normals:
        attrs["NORMAL"] = stream([0, -1 if reverse else 1, 0]*8, 3)
    if tangent is not None:
        attrs["TANGENT"] = stream(tangents, 4)
    if tint is not None:
        attrs["COLOR_0"] = stream(list(tint)*8, len(tint), True)
        accessors[-1]["normalized"] = True
    if skinned:
        attrs["JOINTS_0"] = stream([0, 0, 0, 0]*8, 4, True)
        attrs["WEIGHTS_0"] = stream([1, 0, 0, 0]*8, 4)
    attrs["TEXCOORD_0"] = stream(uv, 2)
    # Normalized integers exercise the conversion to the shader's float UV input.
    attrs["TEXCOORD_1"] = stream([49151, 32768]*8, 2, True)
    accessors[-1]["normalized"] = True
    primitive = {"attributes": attrs, "indices": stream(indices[::-1] if reverse else indices, 1, True), "material": 0}
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}], "meshes": [{"primitives": [primitive]}],
        "materials": [material], "images": [texture(pixels, texture_width) for pixels in images],
        "textures": [{"source": i} for i in range(len(images))],
        "bufferViews": views, "accessors": accessors,
        "buffers": [{"uri": uri("application/octet-stream", data), "byteLength": len(data)}],
    }
    if skinned:
        document["nodes"][0]["skin"] = 0
        document["nodes"].append({"name": "rail"})
        document["scenes"][0]["nodes"].append(1)
        document["skins"] = [{"joints": [1]}]
    if reflected:
        document["nodes"][0]["scale"] = [-1, 1, 1]
    if material is None:
        del primitive["material"], document["materials"]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "panel.gltf"
        path.write_text(json.dumps(document), encoding="utf-8")
        return scene.load_gltf(path)


def render(device, scene, node, mode, direction=(0, 0, -1), intensity=1):
    group = device.add_resource_group()
    scene.shadow_mode = mode
    nodes = [node]
    if direction is not None:
        nodes.append(scene.add_light(direction=direction, intensity=intensity))
    size = 65
    image = group.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
    graph, draw, *_ = scene.create_drawables(group, nodes, group.add_render_pass(image))
    graph.camera((0, 0, 4), (0, 0, 0), (0, 1, 0))
    pixels = tensor.Tensor(group, (size, size, 4), host_visible=True)
    with direct.DrawScope(device) as frame:
        draw.draw(frame)
        tensor.copy_from_image(frame, image, pixels.view)
        frame.submit().wait()
    result = []
    for x in (-.75, -.25, .25, .75):
        pixel = graph.screen_coordinate(x, 0, 0)
        offset = (int(pixel.y)*size + int(pixel.x))*16
        result.append(struct.unpack("=4f", pixels.view.buffer.get_data(offset, 16)))
    return result


def check(device, mode):
    def imported(material, images=(), direction=(0, 0, -1), intensity=1, **attributes):
        scene = pyscene.Scene()
        node = import_panel(scene, material, images, **attributes)
        return render(device, scene, node, mode, direction, intensity)

    def reference(direction=(0, 0, -1), **params):
        scene = pyscene.Scene()
        shader = pyscene.ShaderGraph()
        shader.fragment(shader.pbr(ior=1.4, **params))
        surface = scene.add_technique(shader).create_material()
        mesh = scene.add_triangle_mesh([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)],
                                       [(0, 1, 2), (0, 2, 3)], normals=[(0, 0, 1)]*4)
        return render(device, scene, scene.add_apply().set(surface).then(mesh), mode, direction)

    def compare(case, actual, expected, tolerance=.003):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            if not all(abs(x-y) <= tolerance for x, y in zip(a, b, strict=True)):
                raise AssertionError((mode, case, i, a, b))

    white = (1, 1, 1)
    black = (0, 0, 0, 1)
    plain = {"pbrMetallicRoughness": {"metallicFactor": 0}}
    matte = reference(base_color=white, metallic=0, roughness=1)
    defaults = reference(base_color=white, metallic=1, roughness=1)
    compare("defaults", imported({}), defaults)
    compare("unassigned primitive", imported(None), defaults)
    cutout = dict(plain, alphaMode="MASK")
    compare("vertex RGB", imported(cutout, tint=(65535, 0, 32768)),
            reference(base_color=(1, 0, .5), metallic=0, roughness=1))
    compare("vertex alpha", imported(cutout, tint=(65535, 65535, 65535, 32767)), [black]*4)
    compare("geometric normals", imported(plain, normals=False), matte)
    compare("back face", imported(plain, reverse=True), [black]*4)
    compare("two sided", imported(dict(plain, doubleSided=True), reverse=True), matte)

    # One image supplies sRGB colour on UV0 and linear material data on UV1.
    grey = 128/255
    linear = ((grey+.055)/1.055)**2.4
    row = [(128, 0, 0, 0)]*4 + [(0, 128, 128, 255)]*4
    color = {"index": 0}
    data = {"index": 0, "texCoord": 1}
    pbr = {"baseColorTexture": color, "baseColorFactor": [.5, 1, .5, .5],
           "metallicRoughnessTexture": data, "metallicFactor": .5}
    textured = {"pbrMetallicRoughness": pbr}
    scene = pyscene.Scene()
    import_panel(scene, textured, [row])
    surface, = (m for m in scene.all if isinstance(m, pyscene.Material))
    if not surface.texture("baseColorTexture").uses_srgb or surface.texture("metallicRoughnessTexture").uses_srgb:
        raise AssertionError("incorrect texture colour space")
    if surface.param("metallicRoughnessTextureUV") != 1:
        raise AssertionError("incorrect UV selection")
    rgb1, rgb2 = (.5*linear, 0, 0), (0, linear, .5*linear)
    first, second = [reference(base_color=c, metallic=.5*grey, roughness=grey) for c in (rgb1, rgb2)]
    compare("colour and data", imported(textured, [row]), [first[0], second[1], first[2], second[3]])
    compare("mask equality", imported(dict(textured, alphaMode="MASK"), [row]),
            [black, second[1], black, second[3]])
    compare("mask cutoff", imported(dict(textured, alphaMode="MASK", alphaCutoff=.6), [row]), [black]*4)
    compare("blend", imported(dict(textured, alphaMode="BLEND"), [row]),
            [black, (*[v*.5 for v in second[1][:3]], 1), black, (*[v*.5 for v in second[3][:3]], 1)])

    emitted = {"emissiveFactor": [1, .5, 1], "emissiveTexture": data}
    compare("emission", imported(emitted, [row], intensity=0), [(0, .5*linear, linear, 1)]*4)
    shaded = dict(plain, occlusionTexture=dict(data, strength=.5))
    compare("direct light unaffected", imported(shaded, [row]), matte)
    ambient = imported(shaded, [row], direction=None)
    unoccluded = imported(plain, direction=None)
    # Half of the zenith sky radiance is removed, leaving sunlight unchanged.
    compare("sky contribution", ambient,
            [(r-.09, g-.105, b-.135, a) for r, g, b, a in unoccluded])
    compare("indirect occlusion", ambient,
            reference(None, base_color=white, metallic=0, roughness=1, occlusion=.5))

    # The normal leans towards +V. Mirroring U reverses T and handedness
    # together, so illumination should match on both sides of the seam.
    normal = dict(plain, normalTexture=color)
    pixels = [[(128, 255, 255, 255)]]
    light = (0, -1, -.2)
    authored = imported(normal, pixels, direction=light, tangent=1, mirror=True)
    derived = imported(normal, pixels, direction=light, mirror=True)
    compare("reconstructed tangent frame", derived, authored)
    compare("mirrored island", authored, authored[::-1])
    if min(p[0] for p in authored) < .15:
        raise AssertionError(("normal map did not face the light", authored))
    compare("negative model determinant", imported(normal, pixels, direction=light, tangent=1, reflected=True),
            authored[::-1])
    # UV1 always selects the second half of this texture. The first half
    # would send the normal away from the light if UV0 were used instead.
    scaled = dict(plain, normalTexture=dict(data, scale=.5))
    direction = (.5/255, .5, 1)
    unit = tuple(v/math.hypot(*direction) for v in direction)
    compare("normal UV and scale",
            imported(scaled, [[(128, 0, 255, 255)]*4 + pixels[0]*4], direction=light, tangent=1),
            reference(light, base_color=white, metallic=0, roughness=1, normal=unit))
    compare("negative sign", imported(normal, pixels, direction=light, tangent=-1), [black]*4)
    compare("normal scale", imported(dict(plain, normalTexture=dict(color, scale=0)), pixels, tangent=1), matte)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    try:
        device = direct.Device(graphics=True, validation=args.validation)
    except RuntimeError as error:
        if str(error) != "no Vulkan graphics and compute device found":
            raise
        print(error)
        return 77
    print(device.adapter.name)
    for mode in (pyscene.ShadowMode.PER_LIGHT, pyscene.ShadowMode.DEFERRED):
        check(device, mode)
        print(mode.name, "material checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
