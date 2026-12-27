# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Moving signed-distance fields and iterative surface projection."""

from array import array
from dataclasses import dataclass
from math import isfinite
from struct import Struct

from .. import direct, geom, tensor
from .._hotfish.physics import _surface_sdf_pipeline

GRID = Struct("<4f4I")
STEP = Struct("<8fIIIfI3f")
_UNBOUNDED = (-float("inf"),) * 4 + (float("inf"),) * 4


@dataclass
class DistanceField:
    joint: int
    grid: geom.SignedDistanceField

    @classmethod
    def from_mesh(cls, joint, mesh, voxel_size, *, padding=0.03):
        grid = geom.SignedDistanceField.from_mesh(mesh, voxel_size, padding=padding)
        return cls(joint, grid)

    def bounds(self):
        extent = tuple(0.5 * (n - 1) * self.grid.voxel_size for n in self.grid.size)
        center = tuple(x + e for x, e in zip(self.grid.origin, extent))
        return center, extent


def surface_links(vertex_count, faces, segments=()):
    neighbors = [set() for _ in range(vertex_count)]
    for a, b, c in faces:
        if min(a, b, c) < 0 or max(a, b, c) >= vertex_count:
            raise ValueError("invalid surface index")
        for vertex, first, second in ((a, b, c), (b, c, a), (c, a, b)):
            neighbors[vertex].update(((first, first), (second, second), tuple(sorted((first, second)))))

    for a, b in segments:
        if a == b or min(a, b) < 0 or max(a, b) >= vertex_count:
            raise ValueError("invalid surface segment")
        neighbors[a].add((b, b))
        neighbors[b].add((a, a))

    # Header entries are offsets into the same array. Repeated indices mark edges.
    packed = array("I", [0]) * (vertex_count + 1)
    for vertex, links in enumerate(neighbors):
        packed[vertex] = len(packed)
        for pair in sorted(links):
            packed.extend(pair)
    packed[vertex_count] = len(packed)
    return packed


def _overlaps(matrix, bounds, region):
    center, extent = bounds
    for row in range(3):
        middle = matrix[12 + row] + sum(matrix[4 * col + row] * center[col] for col in range(3))
        radius = sum(abs(matrix[4 * col + row]) * extent[col] for col in range(3))
        if middle + radius < region[row] or middle - radius > region[4 + row]:
            return False
    return True


class SDFCollection:
    """Upload static bone-local grids once, then update rigid poses per frame slot."""

    def __init__(self, window, fields, max_substeps, *, region=None):
        self.window = window
        self.fields = tuple(fields)
        self.bounds = [field.bounds() for field in self.fields]
        self.max_substeps = max_substeps
        self.region = _UNBOUNDED if region is None else (*region[0], 0, *region[1], 0)
        if len(self.region) != 8 or max_substeps < 1:
            raise ValueError("expected 3D query bounds and a positive step count")
        metadata = bytearray()
        distances = bytearray()
        for field in self.fields:
            grid = field.grid
            metadata.extend(GRID.pack(*grid.origin, 1 / grid.voxel_size, *grid.size, len(distances) // 4))
            distances.extend(memoryview(grid).cast("B"))

        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.WRITABLE

        def upload(data):
            buffer = window.allocate_buffer(memoryview(data).nbytes, usage)
            buffer.set_data(0, data)
            return buffer

        self.grids, self.samples = upload(metadata or bytes(4)), upload(distances or bytes(4))
        per_frame = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.SHARED
        self.poses = [
            window.allocate_buffer(max(4, 64 * len(self.fields) * (max_substeps + 1)), per_frame)
            for _ in range(window.frame_slot_count())
        ]
        self.candidates = [
            window.allocate_buffer(max(4, 4 * len(self.fields)), per_frame)
            for _ in self.poses
        ]

        self.queries = [None] * len(self.poses)

    def prepare(self, slot, world_poses, *, floor_only=False):
        # The shader needs the old pose and the pose at the end of every tick.
        if len(world_poses) > self.max_substeps + 1:
            raise ValueError("too many obstacle poses")
        packed = bytearray()
        candidates = set()
        for joints in world_poses:
            for index, field in enumerate(self.fields):
                matrix = bytes(joints[field.joint])
                if len(matrix) != 64:
                    raise ValueError("expected a 4x4 float32 pose matrix")
                packed.extend(matrix)
                if not floor_only and _overlaps(memoryview(matrix).cast("f"), self.bounds[index], self.region):
                    candidates.add(index)
        if packed:
            self.poses[slot].set_data(0, packed)
        if candidates:
            self.candidates[slot].set_data(0, array("I", sorted(candidates)))
        self.queries[slot] = (len(world_poses), len(candidates), _UNBOUNDED if floor_only else self.region)


class SurfaceProjection:
    """Project points and samples of their incident edges and triangles against moving SDFs."""

    def __init__(self, collection, faces, positions, velocities, predicted, *,
                 clearance, floor=-float("inf"), friction=0.4, segments=()):
        window = collection.window
        self.collection = collection
        self.fields = collection.fields
        self.clearance, self.floor, self.friction = clearance, floor, friction
        self.vertex_count = positions.shape[0]
        for view in (positions, velocities, predicted):
            if (tuple(view.shape) != (self.vertex_count, 3) or view.dtype != direct.DType.float32
                    or view.byte_size != 12 * self.vertex_count):
                raise ValueError("expected packed float32 (N, 3) views")
        self.groups = ((self.vertex_count + 63) // 64, 1, 1)
        self.pipeline = _surface_sdf_pipeline(window)
        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.WRITABLE
        data = surface_links(self.vertex_count, faces, segments)
        links = window.allocate_buffer(memoryview(data).nbytes, usage)
        links.set_data(0, data)
        scratch = window.allocate_buffer(positions.byte_size, usage)

        def binding(view, access):
            return direct.ComputeBinding(view.buffer, access, view.offset, view.byte_size)

        bind = direct.ComputeBinding
        read, write, read_write = direct.ComputeAccess.READ, direct.ComputeAccess.WRITE, direct.ComputeAccess.READ_WRITE
        self.bindings = []
        for poses, candidates in zip(collection.poses, collection.candidates):
            common = [bind(collection.grids, read), bind(collection.samples, read), bind(poses, read),
                      bind(candidates, read), bind(links, read)]
            self.bindings.append([
                [binding(predicted, read), binding(positions, position_access),
                 binding(velocities, read_write), *common, bind(scratch, scratch_access)]
                for position_access, scratch_access in ((read_write, write), (write, read), (read, write))
            ])

    def prepare(self, slot, world_poses, *, floor_only=False):
        self.collection.prepare(slot, world_poses, floor_only=floor_only)

    def _dispatch(self, record, slot, step, dt):
        query = self.collection.queries[slot]
        if query is None or not 0 < step < query[0] or not isfinite(dt) or dt <= 0:
            raise ValueError("expected a prepared pose step and positive dt")
        _, count, bounds = query
        initial, odd, even = self.bindings[slot]
        for surface_pass, bindings in enumerate((initial, odd, even, odd)):
            constants = STEP.pack(*bounds, step, count, self.vertex_count, dt, surface_pass,
                                  self.clearance, self.floor, self.friction)
            record(self.pipeline, bindings, groups=self.groups, push_constants=constants)

    def stage(self, slot, step, dt):
        """Bind the prepared slot, candidate count and projection parameters for graph replay."""
        sequence = tensor.Sequence()
        self._dispatch(sequence.append_dispatch, slot, step, dt)
        return sequence

    def record(self, frame, step, dt):
        self._dispatch(frame.dispatch, frame.frame_slot(), step, dt)
