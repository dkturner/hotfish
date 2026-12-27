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

    The float32 tensor material contains [stretch, bend]. Its entries,
    positions, orientations, rest orientations and sweep targets can receive
    gradients from StreamGraph.compile_vjp.

    Pinned vertex indices and fixed frame indices are independent. Sweeps
    skip these rows, so their values may also be driven by other stages.
    """

    _push = Struct("<4If2I")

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
        self.material = tensor.Tensor(resources, (2,), host_visible=True)
        self.material.view.buffer.set_data(0, array("f", (stretch, bend)))
        self._backward = None
        self.counts = n, 0, m
        self.offsets = 0, 0
        self.topology = upload((m, 2), array("I", chain.from_iterable(self.edges)), uint32)
        self._links = upload((len(data),), data, uint32)
        self._measures = upload((n + m,), array("f", masses + lengths))
        self.positions = upload((n, 3), array("f", chain.from_iterable(rest)))
        self.orientations = upload((m, 4), frames)
        self.rest_orientations = upload((m, 4), frames)
        self._pipeline = _rod_pipeline(resources)

    @property
    def stretch(self):
        """Current axial and shear rigidity in N."""
        return memoryview(self.material.view.buffer.get_data()).cast("f")[0]

    @stretch.setter
    def stretch(self, value):
        if not isfinite(value) or value <= 0:
            raise ValueError("expected positive stretch")
        self.material.view.buffer.set_data(0, array("f", [value]))

    @property
    def bend(self):
        """Current bending and twisting rigidity in N m²."""
        return memoryview(self.material.view.buffer.get_data()).cast("f")[1]

    @bend.setter
    def bend(self, value):
        if not isfinite(value) or value < 0:
            raise ValueError("expected nonnegative bend")
        self.material.view.buffer.set_data(4, array("f", [value]))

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
        # Mutable inputs participate in the graph. Connectivity, lumped
        # masses and rest lengths are fixed when constructing the rod.
        inputs = [positions, self.orientations, self.material]
        inputs.append(self.rest_orientations if orientation else target)
        if blocks is not None:
            inputs.append(blocks)
        colors = self._segments if orientation else self._vertices
        access = direct.ComputeAccess

        def dispatch(sequence, pipeline, buffers, writable, reverse=False):
            bindings = [direct.ComputeBinding(v.buffer, access.READ_WRITE if i in writable else access.READ)
                        for i, v in enumerate(buffers)]
            for offset, count in reversed(colors) if reverse else colors:
                constants = self._push.pack(count, offset, self.counts[0], orientation,
                                            dt * dt, blocks is not None, refinements)
                groups = (count + 63) // 64
                width = min(groups, 65535)
                sequence.append_dispatch(pipeline, bindings, groups=(width, (groups + width - 1) // width, 1),
                                         push_constants=constants)

        def backward(graph, before, after, seeds):
            if self._backward is None:
                self._backward = _rod_pipeline(self.resources, True)
            # The reverse shader restores the swept rows color by color.
            # Neither the tape nor its incoming cotangent may be mutated.
            def work(view, source=None):
                result = tensor.Tensor(self.resources, view.shape)
                graph.output(graph.input(source) if source is not None else tensor.full(view.shape, 0), result)
                return result.view

            state = list(before[:2])
            state[orientation] = work(after[0], after[0])
            grads = [work(v, seeds[0] if i == orientation else None) for i, v in enumerate(before)]
            rest = before[3] if orientation else self.rest_orientations.view
            unused = grads[2]
            buffers = [*state, self.topology.view, rest, self._measures.view, self._links.view,
                       before[orientation], before[4] if blocks is not None else self._measures.view, before[2],
                       grads[3] if orientation else unused, grads[0], grads[1],
                       unused if orientation else grads[3], grads[4] if blocks is not None else unused, grads[2]]
            seq = tensor.Sequence()
            dispatch(seq, self._backward, buffers, {orientation, *range(9, 15)}, reverse=True)
            graph.stage(seq)
            return [graph.input(g) for g in grads]

        sequence = tensor.DifferentiableStage(inputs, [inputs[orientation]], backward)
        buffers = (positions, self.orientations, self.topology, self.rest_orientations,
                   self._measures, self._links, target, self._measures if blocks is None else blocks, self.material)
        dispatch(sequence, self._pipeline, [v.view for v in buffers], {orientation})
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
