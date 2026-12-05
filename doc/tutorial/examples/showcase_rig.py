# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Generate a small two-joint glTF pennant for the showcase."""

import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory


def make_pennant(scene):
    data = bytearray()
    views, accessors = [], []

    def accessor(fmt, values, component, kind, count, **metadata):
        payload = pack("<" + fmt, *values)
        data.extend(b"\0" * (-len(data) % 4))
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(payload)))
        data.extend(payload)
        accessors.append(dict(bufferView=len(views) - 1, componentType=component,
                              type=kind, count=count, **metadata))
        return len(accessors) - 1

    positions = accessor("18f", [-0.15, 0, 0, 0.15, 0, 0,
                                 -0.15, 0.55, 0, 0.15, 0.55, 0,
                                 -0.15, 1.1, 0, 0.15, 1.1, 0],
                         5126, "VEC3", 6, min=[-0.15, 0, 0], max=[0.15, 1.1, 0])
    normals = accessor("18f", [0, 0, 1] * 6, 5126, "VEC3", 6)
    uv = accessor("12f", [0, 0, 1, 0, 0, 0.5, 1, 0.5, 0, 1, 1, 1], 5126, "VEC2", 6)
    joints = accessor("24B", [0, 0, 0, 0] * 2 + [0, 1, 0, 0] * 4, 5121, "VEC4", 6)
    weights = accessor("24f", [1, 0, 0, 0] * 2 + [0.5, 0.5, 0, 0] * 2 + [0, 1, 0, 0] * 2, 5126, "VEC4", 6)
    indices = accessor("12H", [0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4], 5123, "SCALAR", 12)
    basis = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
    binds = accessor("32f", basis + [0, 0, 0, 1] + basis + [0, -0.55, 0, 1], 5126, "MAT4", 2)

    shape = dict(attributes=dict(POSITION=positions, NORMAL=normals, TEXCOORD_0=uv,
                                 JOINTS_0=joints, WEIGHTS_0=weights),
                 indices=indices, material=0)
    gltf = dict(
        asset=dict(version="2.0"),
        scene=0, scenes=[dict(nodes=[0, 2])],
        nodes=[dict(name="base", children=[1]), dict(name="tip", translation=[0, 0.55, 0]),
               dict(name="pennant", mesh=0, skin=0)],
        meshes=[dict(primitives=[shape])],
        materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[0.95, 0.52, 0.12, 1],
                                                metallicFactor=0, roughnessFactor=0.7))],
        skins=[dict(joints=[0, 1], inverseBindMatrices=binds)],
        buffers=[dict(uri="pennant.bin", byteLength=len(data))],
        bufferViews=views, accessors=accessors,
    )
    with TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "pennant.bin").write_bytes(data)
        model = path / "pennant.gltf"
        model.write_text(json.dumps(gltf), encoding="utf-8")
        return scene.load_gltf(model)
