# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Python call signatures and ownership of particle reduction callbacks."""

from .._hotfish.physics import _Particles, _ParticleIndex, _ParticleQuery, _ParticleRigidQuery


class Particles(_Particles):
    """Equal-mass particles with packed (N, 3) positions and velocities."""

    def __init__(self, resources, positions, *, mass, velocities=None, radius=0., host_visible=False):
        super().__init__(resources, positions, mass, velocities, radius, host_visible)

    def index(self, radius, *, query_radius=None, cache_capacity=64):
        return ParticleIndex(self.resources, self.positions, radius, query_radius=query_radius,
                             cache_capacity=cache_capacity)


class ParticleIndex(_ParticleIndex):
    """Reusable point collider on packed float32 (N, 3) positions."""

    def __init__(self, resources, positions, radius, *, query_radius=None, cache_capacity=64):
        super().__init__(resources, positions, radius, query_radius, cache_capacity)

    def query(self, graph):
        self._refresh(graph)
        return ParticleQuery(graph, self)


class ParticleQuery(_ParticleQuery):
    """Reductions sharing a single index query. Keep positions fixed between sums."""

    def __init__(self, graph, collider):
        super().__init__(graph, collider)
        self.graph, self.collider = graph, collider

    def sum(self, term, *inputs):
        """Sum ``term(pairs, *inputs)`` inside the radius, with exact overflow recovery."""
        return self._sum(self.graph, term, *inputs)


class ParticleRigidQuery:
    """Swept candidates and exact force reductions for one packed particle set."""

    def __init__(self, graph, particles, model, state, threshold=0., *, capacity, dt=0.):
        self.graph, self.model, self.positions = graph, model, particles.positions
        self.count, self.radius = particles.count, particles.radius
        self._query = _ParticleRigidQuery(graph, particles, model, state, threshold, capacity, dt)

    def __getattr__(self, name):
        return getattr(self._query, name)

    def read(self):
        """Return particle indices, contact geometry and the overflow flag."""
        return self._query.read()

    def couple(self, law, *fields, out=None):
        """Apply ``law(contact, *particle_fields)`` and return exact ParticleLoads expressions."""
        return self._query._couple(self.graph, law, out, *fields)

    def sum(self, law, *fields):
        """Sum active scalar pair values per particle, with dense overflow recovery."""
        return self._query._sum(self.graph, law, *fields)
