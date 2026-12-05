# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Host setup for the collision shader shared with the C++ cloth sample."""

from array import array
from dataclasses import dataclass
from math import isfinite, prod, sqrt
from pathlib import Path
from struct import Struct

from hotfish import direct

GRID = Struct("<4f4I")
STEP = Struct("<8fIIIfI")
CLOTH_BOUNDS = (-1.12, -1.12, -0.02, 0, 1.12, 1.12, 2.15, 0)


@dataclass
class DistanceField:
    joint: int
    size: tuple
    spacing: float
    origin: tuple
    distances: bytes

    def bounds(self):
        # A small margin covers the clearance applied by the shader.
        extent = tuple(0.5 * (n - 1) * self.spacing for n in self.size)
        center = tuple(x + e for x, e in zip(self.origin, extent))
        return center, tuple(e + 0.009 for e in extent)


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
    def __init__(self, window, fields, faces, positions, velocities, predicted, max_substeps):
        self.fields = fields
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
            constants = STEP.pack(*self.query_bounds, step, self.candidate_count, self.vertex_count, dt, surface_pass)
            frame.dispatch(self.pipeline, bindings, groups=self.groups, push_constants=constants)
