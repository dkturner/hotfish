# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Local spline interpolation and its transpose, including derivative operators."""


class SparseBasis:
    def __init__(self, size, count, indices, weights):
        if not count:
            raise ValueError("expected at least one parameter pair")
        self.size, self.count = size, count
        self.indices, self.weights = indices, weights
        self.width = len(indices) // count

    def _apply(self, values, transpose, device):
        from .. import tensor as t, uint32
        import numpy as np

        source, target = (self.count, self.size) if transpose else (self.size, self.count)
        concrete = isinstance(values, (t.Tensor, t.TensorView))
        if concrete:
            if device is None:
                raise ValueError("pass device= for a concrete GPU tensor")
            view = values.view if isinstance(values, t.Tensor) else values
            values = t.input("values", list(view.shape))
        symbolic = isinstance(values, t.Expr)
        if not symbolic:
            values = np.asarray(values)
        if not values.shape or values.shape[0] != source:
            raise ValueError(f"expected {source} rows")
        dims = tuple(values.shape[1:])
        ids = np.asarray(self.indices, dtype=np.uint32)
        weights = np.asarray(self.weights, dtype=np.float32).reshape((-1,) + (1,)*len(dims))
        if symbolic:
            ids, weights = t.constant(ids, uint32), t.constant(weights)
            if transpose:
                rows = t.constant(np.repeat(np.arange(source, dtype=np.uint32), self.width), uint32)
                result = t.scatter_sum(ids, t.gather(values, rows)*weights, size=target)
            else:
                result = t.sum((t.gather(values, ids)*weights).reshape(target, self.width, *dims), axis=1)
            if concrete:
                out = t.Tensor(device, (target, *dims), host_visible=True)
                t.compile(device, [values], [result]).run(device, [view], [out.view])
                return out
            return result
        if transpose:
            out = np.zeros((target, *dims), dtype=np.result_type(values, weights))
            np.add.at(out, ids, np.repeat(values, self.width, axis=0)*weights)
            return out
        return (values[ids]*weights).reshape(target, self.width, *dims).sum(axis=1)

    def apply(self, controls, *, device=None):
        """Interpolate control rows. Supply device for Tensor or TensorView inputs."""
        return self._apply(controls, False, device)

    def transpose_apply(self, forces, *, device=None):
        """Accumulate sample loads at their controls by virtual work."""
        return self._apply(forces, True, device)


class SplineBasis(SparseBasis):
    def __init__(self, size, count, indices, weights):
        super().__init__(size, count, indices, weights[0])
        self.du, self.dv, self.duu, self.duv, self.dvv = (
            SparseBasis(size, count, indices, column) for column in weights[1:]
        )
