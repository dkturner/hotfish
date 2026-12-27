# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Local force and symmetric curvature expressions for vertex block descent."""

from dataclasses import dataclass

from .. import tensor as t


def _isotropic(diagonal):
    zero = t.full(diagonal.shape, 0)
    return t.stack([diagonal, zero, zero, diagonal, zero, diagonal])


def _outer(vector):
    x, y, z = (t.select(vector, -1, i) for i in range(3))
    return t.stack([x*x, x*y, x*z, y*y, y*z, z*z])


@dataclass(frozen=True)
class VertexBlock:
    """Negative energy gradient and upper Hessian (xx, xy, xz, yy, yz, zz)."""

    force: t.Expr
    hessian: t.Expr

    def __add__(self, other):
        return VertexBlock(self.force + other.force, self.hessian + other.hessian)

    def solve(self):
        return t.solve_symmetric_3x3(self.hessian, self.force)

    def scatter(self, vertices, size):
        """Sum incident local contributions into one block per vertex."""
        return VertexBlock(t.scatter_sum(vertices, self.force, size), t.scatter_sum(vertices, self.hessian, size))

    def packed(self):
        """Pack the force and six Hessian entries for the fused sweep."""
        return t.concat([self.force, self.hessian], -1).reshape(*self.force.shape, 3)

    @classmethod
    def unpack(cls, rows):
        return cls(t.select(rows, -2, 0), t.concat([t.select(rows, -2, i) for i in (1, 2)], -1))


def inertia_block(position, target, mass=1.0):
    """Inertial contribution to the time-step-squared scaled objective."""
    return VertexBlock((target - position) * mass, _isotropic(t.full(position.shape[:-1], mass)))


def spring_block(separation, old_separation, material, dt):
    """Damped spring contribution at the first endpoint, given neighbor minus self.

    Material rows contain rest length, stiffness and damping. Clamp negative
    tangential curvature under compression to match the fused sweep.
    """
    rest, stiffness, damping = (t.select(material, -1, i) for i in range(3))
    stiffness, damping = dt * dt * stiffness, dt * damping
    length = t.norm(separation, axis=-1)
    safe = t.maximum(length, 1e-6)
    normal = separation / t.unsqueeze(safe, -1)
    extension = t.sum((separation - old_separation) * normal, axis=-1)
    load = stiffness * (length - rest) + damping * extension
    tangent = stiffness * t.maximum(0, 1 - rest / safe)
    return VertexBlock(t.unsqueeze(load, -1) * normal,
                       _isotropic(tangent) + t.unsqueeze(stiffness + damping - tangent, -1) * _outer(normal))


def local_block(energy, position):
    """Differentiate independent per-row energies with respect to (N, 3) inputs.

    Compute this before gathering/scattering shared vertices. Cross-row
    dependencies invalidate the independent Hessian assumption.
    """
    if len(position.shape) != 2 or position.shape[1] != 3 or energy.shape != position.shape[:1]:
        raise ValueError("expected independent (N,) energies and (N, 3) positions")

    def derivative(value):
        return t.vjp([value], [position], [t.full(value.shape, 1)])[0]

    gradient = derivative(energy)
    rows = [derivative(gradient[:, i]) for i in range(3)]
    return VertexBlock(-gradient, t.stack([row[:, j] for i, row in enumerate(rows) for j in range(i, 3)]))


@dataclass(frozen=True)
class NormalBarrier:
    """Quadratic repulsion with a logarithmic barrier below half the contact radius."""
    stiffness: float

    def __post_init__(self):
        if not 0 <= self.stiffness < float("inf"):
            raise ValueError("expected finite nonnegative stiffness")

    def response(self, delta, radius):
        """Return the unscaled relative block, normal and compressive load."""
        # Reused by both the normal and friction responses. Keep the
        # reverse pass from expanding these expressions per Hessian entry.
        distance = t.materialize(t.norm(delta, axis=1))
        normal = t.materialize(delta / t.maximum(distance[:, None], 1e-20))
        d = t.maximum(distance, 2e-6)
        tau = radius / 2
        k = self.stiffness * tau * tau
        active = (distance > 0) * (distance < radius)
        load = t.materialize(active * t.where(d < tau, k / d, self.stiffness * (radius - d)))
        curvature = active * t.where(d < tau, k / (d*d), self.stiffness)
        return VertexBlock(load[:, None] * normal, curvature[:, None] * _outer(normal)), normal, load


@dataclass(frozen=True)
class Coulomb:
    """Regularized friction with frozen contact normal and normal load."""
    coefficient: float
    speed: float

    def __post_init__(self):
        if not (0 <= self.coefficient < float("inf") and 0 < self.speed < float("inf")):
            raise ValueError("expected nonnegative friction and positive regularization speed")

    def response(self, relative, normal, load, dt):
        slip = t.materialize(relative - t.sum(relative * normal, axis=1)[:, None] * normal)
        inverse = t.materialize(1 / t.sqrt(t.sum(slip * slip, axis=1) + (dt * self.speed)**2))
        direction = t.materialize(inverse[:, None] * slip)
        limit = self.coefficient * load
        tangent = _isotropic(t.full(load.shape, 1)) - _outer(normal) - _outer(direction)
        return VertexBlock(-limit[:, None] * direction, (limit * inverse)[:, None] * tangent)


def floor_contact(block, position, previous, height, friction):
    """Solve a vertex block on a horizontal floor with Coulomb stick and slide."""
    candidate = t.materialize(position + block.solve())
    xx, xy, xz, yy, yz, zz = (block.hessian[:, i] for i in range(6))
    det = t.maximum(xx * yy - xy * xy, 1e-6)
    rx, ry = (yy * xz - xy * yz) / det, (xx * yz - xy * xz) / det
    lift = height - candidate[:, 2]
    load = lift * t.maximum(0, zz - xz * rx - yz * ry)
    sx = candidate[:, 0] - lift * rx - previous[:, 0]
    sy = candidate[:, 1] - lift * ry - previous[:, 1]
    force = t.norm(t.stack([xx * sx + xy * sy, xy * sx + yy * sy]), axis=1)
    slide = t.maximum(0, force - friction * load) / t.maximum(force, 1e-20)
    fixed = t.stack([previous[:, 0] + sx * slide, previous[:, 1] + sy * slide, t.full(lift.shape, height)])
    return t.where(lift[:, None] > 0, fixed, candidate)


def bound_displacement(reference, candidate, squared_distances, *, fraction=0.45, margin=2e-6):
    """Limit each displacement to strictly less than half the nearest pair distance."""
    if not 0 <= fraction < .5 or margin < 0:
        raise ValueError("expected a fraction in [0, 0.5) and a nonnegative margin")
    step = candidate - reference
    bound = fraction * t.maximum(0, t.sqrt(squared_distances) - margin)
    scale = t.minimum(1, bound / t.maximum(t.norm(step, axis=1), 1e-20))
    return reference + scale[:, None] * step
