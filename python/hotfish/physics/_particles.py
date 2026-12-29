# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Point particles and tensor reductions over moving neighbourhoods."""

from array import array
from dataclasses import dataclass
from math import isfinite
from operator import index
from struct import Struct

from .. import direct, tensor, uint32
from .._hotfish.physics import RigidState, _particle_pipeline


def _points(rows):
    data = array("f")
    for row in rows:
        if len(row) != 3:
            raise ValueError("expected 3D points")
        data.extend(row)
    if not data or not all(map(isfinite, data)):
        raise ValueError("expected nonempty finite 3D points")
    return data


class Particles:
    """A group of equal-mass particles with independent packed (N, 3) state."""

    def __init__(self, resources, positions, *, mass, velocities=None, radius=0., host_visible=False):
        if not isfinite(mass) or mass <= 0 or not isfinite(radius) or radius < 0:
            raise ValueError("expected positive mass and nonnegative radius")
        self.resources = resources
        self.mass, self.radius = mass, radius
        self._rest = _points(positions)
        self.count = len(self._rest) // 3
        self._velocity = _points(velocities) if velocities is not None else array("f", [0]) * len(self._rest)
        if len(self._velocity) != len(self._rest):
            raise ValueError("expected one initial velocity per particle")
        self.positions, self.velocities = (
            tensor.Tensor(resources, (self.count, 3), host_visible=host_visible) for _ in range(2))
        self.reset()

    def reset(self):
        """Restore initial positions and velocities after outstanding work completes."""
        self.positions.view.buffer.set_data(0, self._rest)
        self.velocities.view.buffer.set_data(0, self._velocity)

    def index(self, radius, *, query_radius=None, cache_capacity=64):
        """Index neighbours by centre distance, independently of particle radius."""
        return ParticleIndex(self.resources, self.positions, radius, query_radius=query_radius,
                             cache_capacity=cache_capacity)

    def integrate(self, graph, force, dt, *, project=None):
        """Semi-implicit Euler. An optional project(x, v) corrects the proposed state."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("expected positive finite time step")
        v = graph.input(self.velocities) + (dt / self.mass) * force
        if tuple(v.shape) != (self.count, 3):
            raise ValueError("force must broadcast to the particle velocity shape")
        v = graph.snapshot(v)
        x = graph.input(self.positions) + dt * v
        if project is not None:
            x, v = project(x, v)
        # Both expressions must see the same pre-update positions.
        graph.output(v, self.velocities)
        graph.output(x, self.positions)


def _particle_response(model, state, x, v, force, dt, mass, radius, loads, friction, restitution, sweep_steps, graph=None):
    if not isfinite(mass) or mass <= 0 or not isfinite(dt) or dt <= 0:
        raise ValueError("expected positive finite mass and time step")
    if loads is not None:
        force = force + loads.particles
    proposed = v + (dt / mass) * force
    if graph is not None:
        # Both projections and the wrench reduction consume this velocity.
        proposed = graph.snapshot(proposed)
    response = model.resolve_particles(state, x + dt * proposed, proposed, dt, mass=mass, radius=radius,
                                       friction=friction, restitution=restitution, sweep_steps=sweep_steps)
    forces, torques = response.forces, response.torques
    if loads is not None:
        forces, torques = forces + loads.forces, torques + loads.torques
    return response.positions, response.velocities, forces, torques


def particle_step(model, state, x, v, force, dt, *, mass, radius=0., loads=None, actions=None,
                  friction=0., restitution=0., sweep_steps=1, **rigid_options):
    """Functional two-way update. force excludes the particle side of loads."""
    x, v, forces, torques = _particle_response(model, state, x, v, force, dt, mass, radius, loads,
                                               friction, restitution, sweep_steps)
    following = model.step_state(state, actions, dt, forces=forces, torques=torques, **rigid_options)
    return x, v, following


class ParticleCoupling:
    """One packed particle set and a rigid model on a shared StreamGraph."""

    def __init__(self, particles, model, *, solver=None, host_visible=False):
        poses = model.rigid_rest_poses
        if not poses or model.deformable_rest_positions:
            raise ValueError("particle coupling requires a nonempty rigid-only model")
        self.particles, self.model = particles, model
        self.world = model.compile(particles.resources, solver) if solver is not None else None
        if self.world is not None:
            self.rigid = None
            return
        self.rigid = tensor.Tensor(particles.resources, (len(poses), 1, 13), host_visible=host_visible)
        self._rest = array("f")
        for pose in poses:
            self._rest.extend((*pose.position, *pose.orientation, 0, 0, 0, 0, 0, 0))
        self.rigid.view.buffer.set_data(0, self._rest)

    def reset(self):
        self.particles.reset()
        if self.world is not None:
            self.world.reset()
        else:
            self.rigid.view.buffer.set_data(0, self._rest)

    def state(self, graph):
        """Live pose and velocity expressions in model order."""
        if self.world is not None:
            return self.world.graph_state(graph)
        packed = graph.input(self.rigid)

        def field(start, size):
            return tensor.stack([packed[:, :, i] for i in range(start, start + size)])

        return RigidState(field(0, 3), field(3, 4), field(7, 3), field(10, 3))

    def contacts(self, graph, threshold=0.):
        return self.model.particle_contacts(self.state(graph), graph.input(self.particles.positions),
                                            threshold, radius=self.particles.radius)

    def step(self, graph, force, dt, *, loads=None, friction=0., restitution=0., sweep_steps=1, **options):
        """Record both sides from one state before committing any writes."""
        particles = self.particles
        state = self.state(graph)
        x, v, forces, torques = _particle_response(
            self.model, state, graph.input(particles.positions), graph.input(particles.velocities),
            force, dt, particles.mass, particles.radius, loads, friction, restitution, sweep_steps, graph)
        # Compile the two outputs together to share the contact queries.
        corrected = graph.snapshot(tensor.stack([x, v]))
        x, v = corrected[:, :, 0], corrected[:, :, 1]
        if self.world is None:
            following = self.model.step_state(state, options.pop("actions", None), dt,
                                             forces=forces, torques=torques, **options)
            graph.output(graph.snapshot(tensor.concat(following, axis=2)), self.rigid)
        else:
            packed = tensor.concat([forces, torques], axis=2).transpose(0, 1)
            boundary = tensor.Tensor(particles.resources, packed.shape)
            graph.output(packed, boundary)
            sequence = tensor.Sequence()
            self.world.append_step(sequence, dt, loads=boundary.view, **options)
            graph.stage(sequence)
        graph.output(v, particles.velocities)
        graph.output(x, particles.positions)


@dataclass(frozen=True)
class ParticlePairs:
    """Directed pairs in rows. Both orders occur, so sum only the response on i.

    The first two axes are particle and neighbour. The i and j index
    expressions broadcast over them. Only entries with active = 1 contribute.
    """

    i: tensor.Expr
    j: tensor.Expr
    delta: tensor.Expr
    squared_distance: tensor.Expr
    active: tensor.Expr

    @property
    def distance(self):
        return tensor.sqrt(self.squared_distance)

    def relative(self, values):
        """Return value[i] - value[j] for each directed pair."""
        return values[self.i] - values[self.j]


class ParticleIndex:
    """Reusable point collider on packed float32 (N, 3) positions.

    Call query once before any reductions on a state. Candidate lists include
    the query radius. Each reduction filters them at the current positions.
    """

    _push = Struct("=3I2f")

    def __init__(self, resources, positions, radius, *, query_radius=None, cache_capacity=64):
        shape = tuple(positions.view.shape)
        if len(shape) != 2 or shape[1] != 3 or positions.view.dtype != direct.DType.float32:
            raise ValueError("expected float32 (N, 3) particle positions")
        n = shape[0]
        query_radius = radius if query_radius is None else query_radius
        if not isfinite(radius) or radius <= 0 or not isfinite(query_radius) or query_radius < radius:
            raise ValueError("expected a positive radius and a finite query radius at least as large")
        cache_capacity = index(cache_capacity)
        if cache_capacity < 1:
            raise ValueError("expected positive cache capacity")
        self.positions = positions
        self.radius, self.query_radius = radius, query_radius
        self.capacity = min(cache_capacity, max(1, n-1))
        self.count = n
        self.reference = tensor.Tensor(resources, shape)
        if query_radius > radius:
            # Force the first motion check to rebuild, even at the origin.
            self.reference.view.buffer.set_data(0, array("f", [float("inf")]) * (3*n))
        self.candidates = tensor.Tensor(resources, (n, self.capacity), dtype=uint32)
        self._lengths = tensor.Tensor(resources, (n,), dtype=uint32)
        self._flags = tensor.Tensor(resources, (2,), dtype=uint32)
        self._rows = tensor.Tensor(resources, (n,), dtype=uint32)
        self._rows.view.buffer.set_data(0, array("I", range(n)))
        # Power-of-two grid with at least four buckets along each axis.
        side = 4
        while side**3 < n:
            side *= 2
        buckets = side**3
        heads = tensor.Tensor(resources, (buckets,), dtype=uint32)
        links = tensor.Tensor(resources, (n,), dtype=uint32)
        access = direct.ComputeAccess
        buffers = (positions, self.reference, heads, links, self.candidates, self._flags, self._lengths)
        bindings = [direct.ComputeBinding(t.view.buffer, access.READ if i == 0 else access.READ_WRITE)
                    for i, t in enumerate(buffers)]
        pipeline = _particle_pipeline(resources)
        self._query = tensor.Sequence()
        # Reset the motion flag, check the skin, clear, insert, enumerate.
        for mode, size in enumerate((1, n if query_radius > radius else 0, buckets, n, n)):
            if not size:
                continue
            groups = (size + 63) // 64
            width = min(groups, 65535)
            self._query.append_dispatch(pipeline, bindings, (width, (groups + width - 1)//width, 1),
                                        self._push.pack(mode, n, self.capacity, radius, query_radius))

    def query(self, graph):
        """Refresh the index in GPU order and return reductions for this state."""
        # Membership and enumeration order are discrete. Retain the exact
        # cache across checkpoint replay, including queries that reused it.
        def backward(back, inputs, outputs, seeds):
            return [tensor.full(inputs[0].shape, 0.)]

        graph.stage(self._query, inputs=[self.positions],
                    outputs=[self.candidates, self._lengths, self._flags, self.reference],
                    vjp=backward, replay=False)
        return ParticleQuery(graph, self)


class ParticleQuery:
    """Reductions sharing a single index query. Keep positions fixed between sums."""

    def __init__(self, graph, collider):
        self.graph = graph
        self.collider = collider

    def _pairs(self, x, j=None, *, raw=False):
        graph, collider = self.graph, self.collider
        i = graph.input(collider._rows)[:, None]
        if j is None:
            # The index excludes self during enumeration.
            j = graph.input(collider.candidates)
            valid = j < collider.count
        else:
            valid = (j < collider.count) * (1 - tensor.equal(i, j))
        if not raw:
            # Reverse mode also evaluates padded slots. Keep their gathers
            # in bounds so, e.g., 1 / rho[j] cannot poison a zero cotangent.
            j = tensor.minimum(j, collider.count - 1)
        delta = x[:, None, :] - x[j]
        d2 = tensor.sum(delta * delta, axis=2)
        active = valid * (d2 < collider.radius**2)
        return ParticlePairs(i, j, delta, d2, active)

    def read(self):
        """Return cached pairs and a scalar overflow expression.

        Use active to mask unused entries. If overflow is nonzero the list
        is incomplete. The sum method handles this case automatically.
        """
        pairs = self._pairs(self.graph.input(self.collider.positions), raw=True)
        return pairs, self.graph.input(self.collider._flags)[0]

    def _sum(self, term, args, j=None):
        pairs = self._pairs(args[0], j)
        value = term(pairs, *args[1:])
        if not isinstance(value, tensor.Expr):
            value = tensor.Expr(value)
        mask = pairs.active.reshape(*pairs.active.shape, *([1] * (len(value.shape) - 2)))
        values = tensor.where(mask, value, 0.)
        if j is None:
            return tensor.sum(values, axis=1, lengths=self.graph.input(self.collider._lengths))
        return tensor.sum(values, axis=1)

    def sum(self, term, *inputs):
        """Sum ``term(pairs, *inputs)`` over other particles inside the radius.

        The callable builds an expression over two leading axes (particle,
        neighbour) followed by any value axes. Additional tensor buffers are
        bound in both the cached and overflow programs. Reverse mode holds
        the neighbour selection fixed and differentiates the law with respect
        to positions and float32 inputs. Return a result tensor.
        """
        graph, collider = self.graph, self.collider
        args = (collider.positions, *inputs)
        result = self._sum(term, [graph.input(t) for t in args])
        output = tensor.Tensor(graph.device, result.shape, dtype=result.dtype)
        graph.output(result, output)
        if collider.capacity < collider.count - 1:
            scan = _PairScan(graph.device, collider, term)
            graph.stage(scan.conditional(args, [output]), inputs=[output, collider._flags, *args],
                        outputs=[output], vjp=scan.backward)
        return output


class _PairScan:
    """Exact all-pairs fallback. Both passes use the saved GPU overflow flag."""

    def __init__(self, device, collider, term):
        self.device, self.collider, self.term = device, collider, term

    def backward(self, back, inputs, outputs, seeds):
        # An overflow replaces the cached sum. Only the selected branch
        # receives the cotangent. The stream combines aliased input slots.
        _, flags, *args = inputs
        seed, = seeds
        if seed is None:  # A discrete reduction cuts the gradient.
            return [tensor.full(v.shape, 0.) if v.dtype == direct.DType.float32 else None for v in inputs]
        grads = [tensor.Tensor(self.device, v.shape) if v.dtype == direct.DType.float32 else None for v in args]
        back.stage(self.conditional(args, [g for g in grads if g is not None], seed))
        overflow = back.input(flags)[0]
        cached = tensor.where(overflow, 0., back.input(seed))
        scanned = [tensor.where(overflow, back.input(g), 0.) if g is not None else None for g in grads]
        return [cached, None, *scanned]

    def conditional(self, inputs, outputs, seed=None):
        def write(graph, j, accumulate):
            args = [graph.input(t) for t in inputs]
            values = [ParticleQuery(graph, self.collider)._sum(self.term, args, j)]
            if seed is not None:
                # Differentiate one tile at a time. Each partial sum sees
                # the same seed, so no tape of previous tiles is needed.
                wrt = [a for a in args if a.dtype == direct.DType.float32]
                values = tensor.vjp(values, wrt, [graph.input(seed)])
            for value, output in zip(values, outputs, strict=True):
                graph.output(graph.input(output) + value if accumulate else value, output)

        # Even inactive indirect dispatches have a cost. Fuse the entire
        # scan into one reduction for small systems.
        full = tensor.StreamGraph(self.device)
        n = self.collider.count
        if n <= 4096:
            write(full, full.input(self.collider._rows)[None, :], False)
        else:
            width = max(1024, 4096**2 // n)
            columns = tensor.Tensor(self.device, (width,), dtype=uint32)
            columns.view.buffer.set_data(0, array("I", range(width)))
            offset = tensor.Tensor(self.device, (1,), dtype=uint32)
            full.output(tensor.full((1,), 0, uint32), offset)
            for output in outputs:
                full.output(tensor.full(output.view.shape, 0, output.view.dtype), output)
            with full.repeat((n + width - 1)//width) as tile:
                start = tile.input(offset)
                write(tile, (tile.input(columns) + start)[None, :], True)
                tile.output(start + width, offset)
        sequence = tensor.Sequence()
        sequence.append_if(self.collider._flags.view, full.compile())
        return sequence


class ParticleRigidQuery:
    """Swept candidates and exact force reductions for one packed particle set.

    The query stores one row per rigid body. Positions, velocities and the
    rigid state must remain unchanged until all its reductions are recorded.
    Sweeps expand the broad phase only. Geometry is at the current pose.
    """

    def __init__(self, graph, particles, model, state, threshold=0., *, capacity, dt=0.):
        from .._hotfish.physics import _candidate_pipeline
        bounds = model.particle_bounds()
        n, b = particles.count, len(bounds)
        if not b or index(capacity) < 1 or not isfinite(dt) or dt < 0 or not isfinite(threshold) or threshold < 0:
            raise ValueError("expected rigid bodies, positive capacity and finite nonnegative threshold and dt")
        self.graph, self.model, self.positions = graph, model, particles.positions
        self.count, self.capacity = n, min(n, index(capacity))
        if b*self.capacity > 0xffffffff:
            raise ValueError("candidate table exceeds 32-bit indexing")
        self.threshold, self.radius = threshold, particles.radius
        device = graph.device
        self.state = tensor.Tensor(device, (b, 1, 13))
        graph.output(tensor.concat(state, axis=2), self.state)
        self.bounds = tensor.Tensor(device, (b, 4))
        self.bounds.view.buffer.set_data(0, array("f", (x for row in bounds for x in row)))
        self.indices = tensor.Tensor(device, (b, self.capacity), dtype=uint32)
        self.counts = tensor.Tensor(device, (b,), dtype=uint32)
        self.overflow = tensor.Tensor(device, (1,), dtype=uint32)
        inputs = (particles.positions, particles.velocities, self.state, self.bounds)
        outputs = (self.indices, self.counts, self.overflow)
        access = direct.ComputeAccess
        bindings = [direct.ComputeBinding(t.view.buffer, access.READ) for t in inputs]
        bindings.extend(direct.ComputeBinding(t.view.buffer, access.READ_WRITE) for t in outputs)
        sequence = tensor.Sequence()
        pipeline = _candidate_pipeline(device)
        for reset, length in ((1, b*self.capacity), (0, n)):
            groups = (length+63)//64
            width = min(65535, groups)
            sequence.append_dispatch(pipeline, bindings, (width, (groups+width-1)//width, 1),
                                     Struct("=4I2f").pack(reset, n, b, self.capacity, threshold+self.radius, dt))
        # Candidate order is discrete and can change across GPU executions.
        # Keep these exact indices and the overflow decision on the tape.
        def backward(back, args, results, seeds):
            return [tensor.full(t.shape, 0.) for t in args]

        graph.stage(sequence, inputs=inputs, outputs=outputs, vjp=backward, replay=False)

    def _contacts(self, packed, positions, ids):
        def field(start, size):
            return tensor.stack([packed[:, :, i] for i in range(start, start+size)])
        state = RigidState(field(0, 3), field(3, 4), field(7, 3), field(10, 3))
        if ids is None:
            return self.model.particle_contacts(state, positions, self.threshold, radius=self.radius)
        return self.model.indexed_particle_contacts(state, positions, ids, self.threshold, radius=self.radius)

    def read(self):
        """Return particle indices, geometry and overflow. Row number is the body index.

        Padding has index count and active=0. Only the reductions below handle
        overflow automatically.
        """
        ids = self.graph.input(self.indices)
        hit = self._contacts(self.graph.input(self.state), self.graph.input(self.positions), ids)
        return ids, hit, self.graph.input(self.overflow)[0]

    def couple(self, law, *fields, out=None):
        """Apply ``law(contact, *particle_fields)`` and return exact ParticleLoads expressions."""
        from .._hotfish.physics import ParticleLoads
        return ParticleLoads(*self._reduce(law, fields, True, out))

    def sum(self, law, *fields):
        """Sum active scalar pair values per particle, with dense overflow recovery."""
        return self._reduce(law, fields, False)[0]

    def _reduce(self, law, fields, loads, out=None):
        graph = self.graph
        args = (self.state, self.positions, *fields)
        for field in fields:
            if not field.view.shape or field.view.shape[0] != self.count or field.view.dtype != direct.DType.float32:
                raise ValueError("expected float32 particle fields")

        def evaluate(inputs, ids=None):
            state, positions, *values = inputs
            hit = self._contacts(state, positions, ids)
            gathered = [v[None, :] if ids is None else v[tensor.minimum(ids, self.count-1)] for v in values]
            value = law(hit, *gathered)
            if loads:
                return list(hit.couple(value))
            masked = tensor.where(hit.active, value, 0.)
            return [tensor.sum(masked, axis=0) if ids is None else tensor.scatter_sum(ids, masked, self.count)]

        reduced = evaluate([graph.input(t) for t in args], graph.input(self.indices))
        if self.capacity == self.count and out is None:
            return reduced
        outputs = out if out is not None else [tensor.Tensor(graph.device, e.shape) for e in reduced]
        for e, t in zip(reduced, outputs, strict=True):
            graph.output(e, t)
        if self.capacity == self.count:
            return [graph.input(t) for t in outputs]

        def conditional(inputs, targets, flag, seeds=None):
            full = tensor.StreamGraph(graph.device)
            variables = [full.input(t) for t in inputs]
            values = evaluate(variables)
            if seeds is not None:
                weights = [full.input(seed) if seed is not None else tensor.full(v.shape, 0.)
                           for seed, v in zip(seeds, values)]
                values = tensor.vjp(values, variables, weights)
            for value, target in zip(values, targets, strict=True):
                full.output(value, target)
            sequence = tensor.Sequence()
            sequence.append_if(flag, full.compile())
            return sequence

        def backward(back, inputs, results, seeds):
            flag, *data = inputs[len(outputs):]
            grads = [tensor.Tensor(graph.device, t.shape) for t in data]
            back.stage(conditional(data, grads, flag, seeds))
            overflow = back.input(flag)[0]
            cached = [tensor.where(overflow, 0., back.input(seed)) if seed is not None else tensor.full(t.shape, 0.)
                      for seed, t in zip(seeds, results)]
            return [*cached, None, *(tensor.where(overflow, back.input(t), 0.) for t in grads)]

        graph.stage(conditional(args, outputs, self.overflow.view), inputs=(*outputs, self.overflow, *args),
                    outputs=outputs, vjp=backward)
        return [graph.input(t) for t in outputs]
