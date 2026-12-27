# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Ordered updates of persistent tensors."""

from array import array
from contextlib import contextmanager
from itertools import chain
from operator import index

from .. import uint32
from .._hotfish import tensor as t


class State:
    """A live read of storage. Use snapshot() to preserve the value across writes."""

    def __init__(self, graph, storage):
        self.graph = graph
        self.storage = storage
        self.value = graph.input(storage)

    def snapshot(self):
        return self.graph.snapshot(self.value)

    def update(self, value):
        self.graph.output(value, self.storage)


def _indices(device, values):
    data = array("I", values)
    result = t.Tensor(device, (len(data),), dtype=uint32)
    result.view.buffer.set_data(0, data)
    return result


class Coloring:
    """Disjoint groups of row indices, in execution order. Rows may be omitted."""

    def __init__(self, groups, size):
        self.size = index(size)
        self.groups = tuple(tuple(map(index, group)) for group in groups)
        rows = list(chain.from_iterable(self.groups))
        if not rows or not all(self.groups) or min(rows) < 0 or max(rows) >= size or len(set(rows)) != len(rows):
            raise ValueError("colors need nonempty groups of distinct, in-range rows")

    def packed_indices(self, device):
        return _indices(device, chain.from_iterable(self.groups))


class StreamGraph(t.StreamGraph):
    """A stream graph with persistent state, ordered stages and fixed-trip loops."""

    def __init__(self, device):
        super().__init__(device)
        self.device = device

    def state(self, storage):
        return State(self, storage)

    @contextmanager
    def repeat(self, count):
        """Build the body once. Declare its inputs and state on the yielded graph."""
        body = StreamGraph(self.device)
        yield body
        self.stage(body.compile(), index(count))

    def colored(self, state, coloring, update):
        """Apply update(live_values, row_ids) to one group at a time.

        The callback returns replacement rows in group order. Within a color
        every row reads the same version, including all preceding colors.
        """
        if state.graph is not self or coloring.size != state.value.shape[0]:
            raise ValueError("coloring must address this graph's state")
        for group in coloring.groups:
            ids = self.input(_indices(self.device, group))
            rows = update(state.value, ids)
            if tuple(rows.shape) != (len(group), *state.value.shape[1:]):
                raise ValueError("expected one replacement row per index")
            # A one-based inverse map leaves zero for untouched rows.
            inverse = [0] * coloring.size
            for i, row in enumerate(group, 1):
                inverse[row] = i
            mapping = self.input(_indices(self.device, inverse))
            selected = mapping > t.full((), 0, uint32)
            selected = selected.reshape(coloring.size, *([1] * (len(rows.shape) - 1)))
            state.update(t.where(selected, rows[mapping - t.full((), 1, uint32)], state.value))

    def sample_sdf(self, sampler, points):
        """Return (distance, dx, dy, dz) rows at an expression or packed point buffer."""
        if isinstance(points, t.Expr):
            storage = t.Tensor(self.device, points.shape)
            self.output(points, storage)
            points = storage
        if isinstance(points, t.Tensor):
            points = points.view
        samples = t.Tensor(self.device, (points.shape[0], 4))
        sequence = t.Sequence()
        sequence.append_sdf(sampler, points, samples.view)
        self.stage(sequence)
        return self.input(samples)


def solve_symmetric_3x3(matrix, rhs, *, determinant_floor=1e-6):
    """Solve positive definite systems packed in xx, xy, xz, yy, yz, zz order."""
    if tuple(matrix.shape) != (*rhs.shape[:-1], 6) or tuple(rhs.shape[-1:]) != (3,):
        raise ValueError("expected (..., 6) matrices and (..., 3) right hand sides")
    a, b, c, d, e, f = (t.select(matrix, -1, i) for i in range(6))
    x, y, z = (t.select(rhs, -1, i) for i in range(3))
    aa, ab, ac = d*f - e*e, c*e - b*f, b*e - c*d
    bb, bc, cc = a*f - c*c, b*c - a*e, a*d - b*b
    det = t.maximum(a*aa + b*ab + c*ac, determinant_floor)
    return t.stack([(aa*x + ab*y + ac*z) / det, (ab*x + bb*y + bc*z) / det, (ac*x + bc*y + cc*z) / det])
