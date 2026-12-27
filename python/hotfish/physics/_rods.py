# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Colored vertex and material frame sweeps for Stable Cosserat Rods."""

from array import array
from itertools import chain
from math import dist, hypot, isfinite
from operator import index
from struct import Struct

from .. import direct, tensor, uint32
from .._hotfish.physics import _rod_pipeline
from ._surface import SurfaceIndex, _require


def _points(rows):
    rows = [tuple(map(float, row)) for row in rows]
    if len(rows) < 2 or any(len(row) != 3 or not all(map(isfinite, row)) for row in rows):
        raise ValueError("expected at least two finite 3D points")
    return rows


def _frames(points, edges):
    # Parallel transport along each consecutive strand. A half turn about
    # the material x axis resolves the ambiguous case of a reversed tangent.
    previous = None
    for a, b in edges:
        if a != previous:
            tangent = (0, 0, 1)
            q = (0, 0, 0, 1)
        length = dist(points[a], points[b])
        if not length:
            raise ValueError("rod segments must have positive length")
        u, v, w = tangent
        tangent = tuple((j - i) / length for i, j in zip(points[a], points[b]))
        x, y, z = tangent
        i, j, k, r = v*z - w*y, w*x - u*z, u*y - v*x, 1 + u*x + v*y + w*z
        X, Y, Z, W = q
        if hypot(i, j, k, r) < 1e-10:
            q = (W, Z, -Y, -X)
        else:
            q = (r*X + W*i + j*Z - k*Y, r*Y + W*j + k*X - i*Z,
                 r*Z + W*k + i*Y - j*X, r*W - i*X - j*Y - k*Z)
            norm = hypot(*q)
            q = tuple(t / norm for t in q)
        yield q
        previous = b


def _schedule(data, adjacency, fixed):
    fixed = set(map(index, fixed))
    if any(i < 0 or i >= len(adjacency) for i in fixed):
        raise ValueError("fixed index outside rod topology")
    colors = {}
    groups = []
    for i, neighbors in enumerate(adjacency):
        if i in fixed:
            continue
        used = {colors[j] for j in neighbors if j in colors}
        color = 0
        while color in used:
            color += 1
        colors[i] = color
        if color == len(groups):
            groups.append([])
        groups[color].append(i)
    schedule = []
    for group in groups:
        schedule.append((len(data), len(group)))
        data.extend(group)
    return schedule


class Rods:
    """A graph of extensible Cosserat rods with one xyzw frame per segment.

    By default consecutive rest points form an open strand. Supply directed
    vertex pairs for loops, junctions or multiple strands. Rest frames are
    parallel transported along consecutive edges, with local z along the
    edge. Density is mass per unit length, stretch is the axial and shear
    rigidity EA, and bend is the common bending and twisting rigidity EI.

    Pinned vertex indices and fixed frame indices are independent. Sweeps
    skip these rows, so their values may also be driven by other stages.
    """

    _push = Struct("<4I3f2I")

    def __init__(self, resources, rest, edges=None, *, stretch=100., bend=.001, density=.1,
                 pinned=(), fixed_frames=()):
        rest = _points(rest)
        if not all(map(isfinite, (stretch, bend, density))) or stretch <= 0 or density <= 0 or bend < 0:
            raise ValueError("expected positive stretch and density and nonnegative bend")
        n = len(rest)
        if edges is None:
            edges = zip(range(n - 1), range(1, n))
        self.edges = tuple((index(a), index(b)) for a, b in edges)
        m = len(self.edges)
        incident = [[] for _ in rest]
        neighbors = [set() for _ in rest]
        masses = [0.] * n
        lengths = []
        for s, (a, b) in enumerate(self.edges):
            if not (0 <= a < n and 0 <= b < n) or b in neighbors[a]:
                raise ValueError("expected distinct in-range rod segments")
            length = dist(rest[a], rest[b])
            lengths.append(length)
            for i, j in ((a, b), (b, a)):
                incident[i].append(s)
                neighbors[i].add(j)
                masses[i] += .5 * density * length
        if not all(incident):
            raise ValueError("isolated rod vertex")
        frames = array("f", chain.from_iterable(_frames(rest, self.edges)))
        adjacent = [[j for v in edge for j in incident[v] if j != s] for s, edge in enumerate(self.edges)]
        data = array("I", [0]) * (n + m + 1)
        for row, ids in enumerate(chain(incident, adjacent)):
            data[row] = len(data)
            data.extend(ids)
        data[n + m] = len(data)
        self._vertices = _schedule(data, neighbors, pinned)
        self._segments = _schedule(data, adjacent, fixed_frames)

        def upload(shape, values, dtype=direct.DType.float32):
            t = tensor.Tensor(resources, shape, dtype=dtype)
            t.view.buffer.set_data(0, values)
            return t

        self.resources = resources
        self.stretch, self.bend = stretch, bend
        self.counts = n, 0, m
        self.offsets = 0, 0
        self.topology = upload((m, 2), array("I", chain.from_iterable(self.edges)), uint32)
        self._links = upload((len(data),), data, uint32)
        self._measures = upload((n + m,), array("f", masses + lengths))
        self.positions = upload((n, 3), array("f", chain.from_iterable(rest)))
        self.orientations = upload((m, 4), frames)
        self.rest_orientations = upload((m, 4), frames)
        self._pipeline = _rod_pipeline(resources)

    def set_pose(self, points):
        """Initialize positions and transported frames without changing the rest shape."""
        points = _points(points)
        if len(points) != self.counts[0]:
            raise ValueError("pose must match the rod vertex count")
        frames = array("f", chain.from_iterable(_frames(points, self.edges)))
        self.orientations.view.buffer.set_data(0, frames)
        self.positions.view.buffer.set_data(0, array("f", chain.from_iterable(points)))

    def index(self, radius, *, cache_capacity=64, floor=-float("inf"), query_radius=None):
        """Index disjoint segment pairs. Radius denotes centerline contact distance."""
        return SurfaceIndex(self, self.positions, radius, cache_capacity, floor, query_radius)

    def _sweep(self, positions, target, dt, blocks, orientation, refinements):
        inputs = (positions, self.orientations, self.topology, self.rest_orientations,
                  self._measures, self._links, target, self._measures if blocks is None else blocks)
        access = direct.ComputeAccess
        bindings = [direct.ComputeBinding(t.view.buffer, access.READ_WRITE if i == orientation else access.READ)
                    for i, t in enumerate(inputs)]
        sequence = tensor.Sequence()
        for offset, count in self._segments if orientation else self._vertices:
            constants = self._push.pack(count, offset, self.counts[0], orientation, self.stretch, self.bend,
                                        dt * dt, blocks is not None, refinements)
            groups = (count + 63) // 64
            width = min(groups, 65535)
            sequence.append_dispatch(self._pipeline, bindings, groups=(width, (groups + width - 1) // width, 1),
                                     push_constants=constants)
        return sequence

    def position_sweep(self, target, dt, *, trial=None, blocks=None):
        """Update positions toward an inertial target, with optional lagged contact blocks.

        To limit motion with DAT, copy positions to trial before the sweep,
        then truncate trial into positions before the orientation sweep.
        """
        if not isfinite(dt) or dt <= 0:
            raise ValueError("expected positive time step")
        if trial is None:
            trial = self.positions
        n = self.counts[0]
        _require(trial, (n, 3))
        _require(target, (n, 3))
        if blocks is not None:
            _require(blocks, (n, 3, 3))
        return self._sweep(trial, target, dt, blocks, False, 0)

    def orientation_sweep(self, *, refinements=0):
        """Update quasi-static material frames, optionally refining the multiplier."""
        refinements = index(refinements)
        if refinements < 0:
            raise ValueError("expected a nonnegative refinement count")
        return self._sweep(self.positions, self._measures, 0., None, True, refinements)
