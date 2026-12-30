# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Convert surface pin fields to u-fast control coefficients."""


def _sites(knots, degree):
    return [sum(knots[i + 1:i + 1 + degree]) / degree for i in range(len(knots) - degree - 1)]


def surface_weights(panel, weight, weights, weight_map):
    if sum(x is not None for x in (weight, weights, weight_map)) > 1:
        raise ValueError("specify only one of weight, weights or weight_map")
    nu, nv = panel.shape
    if weights is not None:
        import numpy as np
        a = np.asarray(weights)
        if a.shape not in ((nv, nu), (nv * nu,)):
            raise ValueError("weights must have shape (nv,nu) or (nv*nu,)")
        return a.ravel().tolist()
    if weight_map is not None:
        from pathlib import Path
        from .._hotfish.physics import _surface_weights
        return _surface_weights(panel, Path(weight_map).read_bytes())
    if not callable(weight):
        return [1.0 if weight is None else float(weight)] * (nu * nv)
    u = _sites(panel.knots_u, panel.degree[0])
    v = _sites(panel.knots_v, panel.degree[1])
    return [weight(x, y) for y in v for x in u]
