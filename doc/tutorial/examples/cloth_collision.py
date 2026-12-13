# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Host setup for the collision shader shared with the C++ cloth sample."""

from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import isfinite, prod, sqrt
from pathlib import Path
from struct import Struct
from sys import byteorder

from hotfish import direct, geom, linalg, pyscene

GRID = Struct("<4f4I")
STEP = Struct("<8fIIIfIf")
CLOTH_BOUNDS = (-1.12, -1.12, -0.02, 0, 1.12, 1.12, 2.15, 0)
DEFAULT_CLEARANCE = 0.009
MAX_CLEARANCE = 0.03
CLEARANCE_STEP = 0.003
DEFAULT_VOXEL_SIZE = 0.012


@dataclass
class DistanceField:
    joint: int
    size: tuple
    spacing: float
    origin: tuple
    distances: bytes

    def bounds(self):
        extent = tuple(0.5 * (n - 1) * self.spacing for n in self.size)
        center = tuple(x + e for x, e in zip(self.origin, extent))
        return center, extent

    def grid(self):
        values = array("f")
        values.frombytes(self.distances)
        if byteorder != "little":
            values.byteswap()
        return geom.SignedDistanceField(self.origin, self.size, self.spacing, values)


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
            fields.append(DistanceField(joint, size, spacing, (x, y, z), read(4 * prod(size))))
    return fields


def sphere_field(radius):
    spacing = 0.04
    size = 31
    coordinates = [(i - (size - 1) / 2) * spacing for i in range(size)]
    distances = array("f", (
        sqrt(x * x + y * y + z * z) - radius
        for z in coordinates for y in coordinates for x in coordinates
    ))
    return DistanceField(0, (size,) * 3, spacing, (coordinates[0],) * 3, distances.tobytes())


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
        grid = geom.SignedDistanceField.from_mesh(mesh, voxel_size, padding=MAX_CLEARANCE)
        fields.append(DistanceField(joint, grid.size, grid.voxel_size, grid.origin, memoryview(grid).tobytes()))
    if not fields:
        raise ValueError("The character has no skin weights that bound a collider volume")
    return fields


def add_collider_options(parser):
    parser.add_argument("--fields", type=Path, help="Path to existing bone-local collision grids")
    parser.add_argument("--bake-fields", action="store_true", help="Bake colliders from the imported character")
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
    if args.character and not args.bake_fields:
        bundled = args.character.with_name("basic-male-collision.sdf")
        return args.fields or (bundled if bundled.is_file() else None)
    return None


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
        grids = [(field.joint, field.grid()) for field in collision.fields]
        self.ids = {}
        # Keep the variants in the same render pass so they share the scene's depth buffer.
        for offset in self.levels:
            ids = self.ids[offset] = []
            for joint, grid in grids:
                surface = grid.to_mesh(offset, allow_open=True)
                if surface.num_triangles:
                    node = scene.add_apply("Collider").set(material).then(scene.add_mesh(surface))
                    ids.append((joint, builder.add_drawable(node)))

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


def surface_links(vertex_count, faces):
    neighbors = [set() for _ in range(vertex_count)]
    for a, b, c in faces:
        for vertex, first, second in ((a, b, c), (b, c, a), (c, a, b)):
            neighbors[vertex].update(((first, first), (second, second), tuple(sorted((first, second)))))

    # Header entries are offsets into the same array. Repeated indices mark edges.
    packed = array("I", [0]) * (vertex_count + 1)
    for vertex, links in enumerate(neighbors):
        packed[vertex] = len(packed)
        for pair in sorted(links):
            packed.extend(pair)
    packed[vertex_count] = len(packed)
    return packed


def overlaps_cloth(matrix, bounds):
    center, extent = bounds
    for row in range(3):
        middle = matrix[12 + row] + sum(matrix[4 * col + row] * center[col] for col in range(3))
        radius = sum(abs(matrix[4 * col + row]) * extent[col] for col in range(3))
        if middle + radius < CLOTH_BOUNDS[row] or middle - radius > CLOTH_BOUNDS[4 + row]:
            return False
    return True


def shader_source():
    here = Path(__file__).resolve()
    bundled = here.with_name("cloth_collision.comp")
    if bundled.is_file():
        return bundled.read_text(encoding="utf-8")
    for directory in here.parents:
        source = directory / "samples" / bundled.name
        if source.is_file():
            return source.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Extract {bundled.name} beside {here.name} from the cloth sample ZIP")


class Collision:
    def __init__(self, window, fields, faces, positions, velocities, predicted, max_substeps,
                 clearance=DEFAULT_CLEARANCE):
        self.fields = fields
        self.clearance = clearance
        self.bounds = [field.bounds() for field in fields]
        self.vertex_count = positions.shape[0]
        self.groups = ((self.vertex_count + 63) // 64, 1, 1)

        metadata = bytearray()
        distances = bytearray()
        for field in fields:
            metadata.extend(GRID.pack(*field.origin, 1 / field.spacing, *field.size, len(distances) // 4))
            distances.extend(field.distances)

        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.WRITABLE

        def upload(data):
            buffer = window.allocate_buffer(memoryview(data).nbytes, usage)
            buffer.set_data(0, data)
            return buffer

        shader = direct.Shader.compile(shader_source(), direct.ShaderType.COMPUTE)
        self.pipeline = window.add_compute_pipeline(shader, binding_count=9, push_constant_bytes=STEP.size)
        grids, samples = upload(metadata), upload(distances)
        links = upload(surface_links(self.vertex_count, faces))
        scratch = window.allocate_buffer(positions.byte_size, usage)
        per_frame = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.SHARED
        self.poses = [
            window.allocate_buffer(64 * len(fields) * (max_substeps + 1), per_frame)
            for _ in range(window.frame_slot_count())
        ]
        self.candidates = [
            window.allocate_buffer(4 * len(fields), per_frame)
            for _ in self.poses
        ]

        bind = direct.ComputeBinding
        read, write, read_write = direct.ComputeAccess.READ, direct.ComputeAccess.WRITE, direct.ComputeAccess.READ_WRITE
        self.bindings = []
        for poses, candidates in zip(self.poses, self.candidates):
            common = [bind(grids, read), bind(samples, read), bind(poses, read),
                      bind(candidates, read), bind(links, read)]
            self.bindings.append([
                [bind(predicted.buffer, read), bind(positions.buffer, position_access),
                 bind(velocities.buffer, read_write), *common, bind(scratch, scratch_access)]
                for position_access, scratch_access in ((read_write, write), (write, read), (read, write))
            ])

    def prepare(self, slot, world_poses, *, floor_only=False):
        # The shader needs the old pose and the pose at the end of every tick.
        packed = bytearray()
        candidates = set()
        for joints in world_poses:
            for index, field in enumerate(self.fields):
                matrix = bytes(joints[field.joint])
                packed.extend(matrix)
                if not floor_only and overlaps_cloth(memoryview(matrix).cast("f"), self.bounds[index]):
                    candidates.add(index)
        self.poses[slot].set_data(0, packed)
        if candidates:
            self.candidates[slot].set_data(0, array("I", sorted(candidates)))
        self.candidate_count = len(candidates)
        # With the floor-only stage, every point uses the empty candidate list.
        self.query_bounds = (-float("inf"),) * 4 + (float("inf"),) * 4 if floor_only else CLOTH_BOUNDS

    def record(self, frame, step, dt):
        initial, odd, even = self.bindings[frame.frame_slot()]
        for surface_pass, bindings in enumerate((initial, odd, even, odd)):
            constants = STEP.pack(*self.query_bounds, step, self.candidate_count, self.vertex_count, dt,
                                  surface_pass, self.clearance)
            frame.dispatch(self.pipeline, bindings, groups=self.groups, push_constants=constants)
