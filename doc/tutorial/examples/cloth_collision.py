# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Collider assets and contact settings for the cloth examples."""

from array import array
from bisect import bisect_left, bisect_right
from math import isfinite, prod
from pathlib import Path
from struct import Struct
from sys import byteorder

from hotfish import direct, geom, linalg, physics, pyscene
from hotfish.physics import DistanceField

CLOTH_BOUNDS = ((-1.12, -1.12, -0.02), (1.12, 1.12, 2.15))
DEFAULT_CLEARANCE = 0.009
MAX_CLEARANCE = 0.03
CLEARANCE_STEP = 0.003
DEFAULT_VOXEL_SIZE = 0.012


def read_fields(path, rig):
    word = Struct("<I")
    header = Struct("<3I4f")
    with path.open("rb") as file:
        def read(count):
            data = file.read(count)
            if len(data) != count:
                raise ValueError(f"Truncated collision field file {path}")
            return data

        if read(8) != b"HFCLSDF1":
            raise ValueError(f"Unrecognized collision field file {path}")
        count, = word.unpack(read(word.size))
        if not 1 <= count <= len(rig.joint_names):
            raise ValueError(f"Invalid field count in {path}")

        fields = []
        total = 0
        for _ in range(count):
            length, = word.unpack(read(word.size))
            if not 1 <= length <= 64:
                raise ValueError(f"Invalid joint name length in {path}")
            joint = rig.joint_index(read(length).decode("utf-8"))
            nx, ny, nz, spacing, x, y, z = header.unpack(read(header.size))
            size = (nx, ny, nz)
            if (not all(2 <= n <= 256 for n in size) or spacing <= 0
                    or not all(isfinite(value) for value in (spacing, x, y, z))):
                raise ValueError(f"Invalid distance grid in {path}")
            total += prod(size)
            if total > 16 * 1024 * 1024:
                raise ValueError(f"Too many distance samples in {path}")
            values = array("f")
            values.frombytes(read(4 * prod(size)))
            if byteorder != "little":
                values.byteswap()
            fields.append(DistanceField(joint, geom.SignedDistanceField((x, y, z), size, spacing, values)))
    return fields


def character_meshes(node, matrix=None, joints=()):
    """Yield rest geometry, mesh-to-scene matrix, and influence names."""
    if matrix is None:
        matrix = linalg.Mat4f.identity()
    if isinstance(node, pyscene.Apply):
        joints = node.skin_joint_names or joints
        for state in node.state:
            if isinstance(state, pyscene.Transform):
                matrix = matrix * linalg.Mat4f(*(linalg.Vec4f(*column) for column in state.matrix))
        for child in node.actions:
            yield from character_meshes(child, matrix, joints)
    elif isinstance(node, pyscene.Mesh) and joints:
        mesh = node.geometry()
        if mesh is not None:
            yield mesh, matrix, joints
    elif hasattr(node, "children"):
        for child in node.children:
            yield from character_meshes(child, matrix, joints)


def bake_character_fields(root, walk, voxel_size):
    """Bake a convex proxy around the influenced rest vertices for each bone region."""
    regions = {
        "Head": ("Neck", "Neck1"),
        "Spine1": ("Spine", "LeftShoulder", "RightShoulder"),
        "Hips": ("LowerBack", "LHipJoint", "RHipJoint"),
        "LeftHand": ("LThumb", "LeftFingerBase", "LeftHandFinger1"),
        "RightHand": ("RThumb", "RightFingerBase", "RightHandFinger1"),
        "LeftFoot": ("LeftToeBase",),
        "RightFoot": ("RightToeBase",),
    }
    aliases = {name: region for region, names in regions.items() if region in walk.names for name in names}
    bone_index = {name: i for i, name in enumerate(walk.names)}
    points = [[] for _ in walk.names]
    to_bone = [linalg.inverse(world) for world in walk.rest_world]
    for mesh, matrix, names in character_meshes(root):
        attributes = mesh.vertex_attributes
        influences = [zip(attributes[name], attributes["weights" + name[6:]]) for name in attributes.names
                      if name.startswith("joints[")]
        for position, *sets in zip(mesh.positions, *influences):
            totals = {}
            for indices, weights in sets:
                for index, weight in zip(indices, weights):
                    if weight > 0:
                        name = names[index]
                        region = bone_index.get(aliases.get(name, name))
                        if region is not None:
                            totals[region] = totals.get(region, 0) + weight
            scene_point = matrix * linalg.Vec4f(*position, 1)
            for joint, weight in totals.items():
                if weight >= 0.25:
                    local = to_bone[joint] * scene_point
                    points[joint].append((local.x, local.y, local.z))

    fields = []
    for joint, positions in enumerate(points):
        if len(positions) < 4:
            continue
        try:
            mesh = geom.TriangleMesh.convex_hull(positions)
        except ValueError:
            continue  # A region needs a three-dimensional hull to act as a solid collider.
        fields.append(DistanceField.from_mesh(joint, mesh, voxel_size))
    if not fields:
        raise ValueError("The character has no skin weights that bound a collider volume")
    return fields


def add_collider_options(parser):
    parser.add_argument("--fields", type=Path, help="Path to existing bone-local collision grids")
    parser.add_argument("--bake-fields", action="store_true", help="Bake colliders from the imported character (default)")
    parser.add_argument("--voxel-size", type=float, default=DEFAULT_VOXEL_SIZE, help="Voxel size for a new bake")
    parser.add_argument("--show-colliders", action="store_true", help="Start with collider surfaces visible")
    parser.add_argument("--clearance", type=float, default=DEFAULT_CLEARANCE, help="Collider clearance in scene units")


def collider_path(parser, args):
    if (args.fields or args.bake_fields) and not args.character:
        parser.error("--fields and --bake-fields require --character")
    if args.fields and args.bake_fields:
        parser.error("choose either --fields or --bake-fields")
    if not isfinite(args.voxel_size) or args.voxel_size <= 0:
        parser.error("--voxel-size must be positive and finite")
    if not 0 <= args.clearance <= MAX_CLEARANCE:
        parser.error(f"--clearance must be between 0 and {MAX_CLEARANCE}")
    return args.fields


class ColliderPreview:
    def __init__(self, window, scene, builder, collision):
        self.window = window
        self.collision = collision
        self.visible = True
        self.levels = sorted({collision.clearance, MAX_CLEARANCE, *(
            round(step * CLEARANCE_STEP, 6) for step in range(round(MAX_CLEARANCE / CLEARANCE_STEP))
        )})
        material = scene.add_material("wireframe")
        material.set_param("baseColorFactor", (0.1, 0.9, 0.45, 1))
        self.ids = {}
        # Keep the variants in the same render pass so they share the scene's depth buffer.
        for offset in self.levels:
            ids = self.ids[offset] = []
            for field in collision.fields:
                surface = field.grid.to_mesh(offset, allow_open=True)
                if surface.num_triangles:
                    node = scene.add_apply("Collider").set(material).then(scene.add_mesh(surface))
                    ids.append((field.joint, builder.add_drawable(node)))

    def attach(self, graph):
        self.drawables = {offset: [(joint, graph.drawable(drawable)) for joint, drawable in ids]
                          for offset, ids in self.ids.items()}

    def update(self):
        for event in self.window.input_events():
            key = event.data
            if not isinstance(key, direct.KeyEvent) or key.action == direct.KeyAction.RELEASE:
                continue
            if key.key == direct.Key.SPACE and key.action == direct.KeyAction.PRESS:
                self.visible = not self.visible
            elif key.key in (direct.Key.UP, direct.Key.DOWN):
                level = self.collision.clearance
                if key.key == direct.Key.UP:
                    index = min(len(self.levels) - 1, bisect_right(self.levels, level))
                else:
                    index = max(0, bisect_left(self.levels, level) - 1)
                self.collision.clearance = self.levels[index]
                print(f"Collider clearance: {self.collision.clearance:.3f}", flush=True)

    def draw(self, frame, pose):
        for joint, drawable in self.drawables[self.collision.clearance]:
            drawable.draw(frame, tuple(tuple(column) for column in pose[joint]))


class Collision(physics.SurfaceProjection):
    def __init__(self, window, fields, faces, positions, velocities, predicted, max_substeps,
                 clearance=DEFAULT_CLEARANCE):
        obstacles = physics.SDFCollection(window, fields, max_substeps, region=CLOTH_BOUNDS)
        super().__init__(obstacles, faces, positions, velocities, predicted,
                         clearance=clearance, floor=DEFAULT_CLEARANCE, friction=0.4)
