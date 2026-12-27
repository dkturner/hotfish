# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Triangle surface proximity, cached OGC contact and colored vertex updates."""

from array import array
from dataclasses import dataclass
from math import isfinite
from struct import Struct

from .. import direct, tensor, uint32
from .._hotfish.physics import _dat_pipeline, _pair_adjoint_pipeline, _proximity_pipeline, _vertex_pipeline
from ._blocks import VertexBlock, bound_displacement, floor_contact, inertia_block, spring_block


def _require(t, shape, dtype=direct.DType.float32):
    if tuple(t.view.shape) != shape or t.view.dtype != dtype:
        raise ValueError(f"expected a {dtype} tensor with shape {shape}")


def _morton_order(positions, primitive):
    coordinates = [int(sum(positions[v][axis] for v in primitive) / len(primitive)) for axis in range(3)]
    return sum((value >> bit & 1) << (3 * bit + axis)
               for axis, value in enumerate(coordinates) for bit in range(10))


def _topology(rest, faces, segments):
    lower = [min(row) for row in zip(*rest)]
    scale = 512 / max(1e-12, max(max(row) - lo for row, lo in zip(zip(*rest), lower)))
    points = [tuple((x - lo) * scale for x, lo in zip(point, lower)) for point in rest]
    faces = sorted(faces, key=lambda face: _morton_order(points, face))
    opposites = {}
    edge_owner = {}
    vertex_owner = [0xFFFFFFFF] * len(rest)
    face_edges = []
    for face_id, face in enumerate(faces):
        sides = []
        for a, b, c in (face, face[1:] + face[:1], face[2:] + face[:2]):
            key = (min(a, b), max(a, b))
            sides.append(key)
            opposites.setdefault(key, []).append(c)
            edge_owner.setdefault(key, face_id)
            vertex_owner[a] = min(vertex_owner[a], face_id)
        face_edges.append(sides)

    # Bare segments have neither opposite corners nor an owner facet.
    # Keep their incident links so feature ownership works across bodies.
    for a, b in segments:
        key = min(a, b), max(a, b)
        if a == b or not (0 <= a < len(rest) and 0 <= b < len(rest)) or key in opposites:
            raise ValueError("expected distinct, in-range segments outside the triangle edges")
        opposites[key] = []
    edges = sorted(opposites, key=lambda edge: _morton_order(points, edge))
    edge_ids = {edge: i for i, edge in enumerate(edges)}
    links = [[] for _ in rest]
    topology = array("I")
    for face, sides in zip(faces, face_edges):
        topology.extend((*face, *(edge_ids[side] for side in sides)))
    edge_offset = len(topology)
    for i, edge in enumerate(edges):
        a, b = edge
        across = opposites[edge]
        topology.extend((a, b, across[0] if across else 0xFFFFFFFF,
                         across[1] if len(across) == 2 else 0xFFFFFFFF, edge_owner.get(edge, 0xFFFFFFFF)))
        links[a].append(i)
        links[b].append(i)
    vertex_offset = len(topology)
    topology.extend([0] * (len(rest) + 1))
    for vertex, (owner, incident) in enumerate(zip(vertex_owner, links)):
        topology[vertex_offset + vertex] = len(topology)
        topology.extend((owner, *incident))
    topology[vertex_offset + len(rest)] = len(topology)
    return topology, edge_offset, vertex_offset, len(edges)


class Surface:
    """Triangle meshes and optional rod segments in one contact index.

    Faces and segments address the same vertex array. Concatenate each
    body's positions in order and offset its indices by its starting row.
    A segment needs no incident triangles. All parts can also self-contact.
    """

    def __init__(self, resources, rest, faces, *, segments=()):
        faces = [tuple(face) for face in faces]
        if not len(rest) or not faces or any(len(p) != 3 or not all(map(isfinite, p)) for p in rest):
            raise ValueError("expected finite 3D rest points and a nonempty triangle mesh")
        if any(len(f) != 3 or len(set(f)) != 3 or min(f) < 0 or max(f) >= len(rest) for f in faces):
            raise ValueError("invalid triangle indices")
        data, edge_offset, vertex_offset, edges = _topology(rest, faces, segments)
        self.counts = len(rest), len(faces), edges
        self.offsets = edge_offset, vertex_offset
        self.topology = tensor.Tensor(resources, (len(data),), dtype=uint32)
        self.topology.view.buffer.set_data(0, data)
        self.resources = resources

    def index(self, state, radius, *, cache_capacity=64, floor=-float("inf"), query_radius=None):
        return SurfaceIndex(self, state, radius, cache_capacity, floor, query_radius)


@dataclass(frozen=True)
class DAT:
    """Divide and Truncate for linear vertex motion on an initially disjoint surface.

    Planar mode divides each gap according to approach speeds. Isotropic mode
    uses a ball around each vertex. Relaxation leaves a safety margin in both.
    """
    mode: str = "planar"
    relaxation: float = 0.9

    def __post_init__(self):
        if self.mode not in ("planar", "isotropic"):
            raise ValueError("DAT mode must be planar or isotropic")
        if not 0 < self.relaxation < 1:
            raise ValueError("DAT relaxation must lie strictly between zero and one")


@dataclass(frozen=True)
class ContactPairs:
    """Fixed storage for exact closest features. Count includes overflow.

    Unused rows are zero. Check count <= capacity before relying on a full
    enumeration. The fused solver and distance bounds always visit all pairs.
    """
    count: tensor.TensorView
    vertices: tensor.TensorView
    geometry: tensor.TensorView

    @property
    def capacity(self):
        return self.vertices.shape[0]

    def read(self, graph):
        ids = graph.input(self.vertices)
        data = graph.input(self.geometry)
        return Features(ids, data[:, 0], tensor.stack([data[:, 1, i] for i in range(3)]), data[:, 1, 3])


@dataclass(frozen=True)
class Features:
    """Four vertex indices and signed weights, closest-point difference and OGC weight."""
    vertices: tensor.Expr
    weights: tensor.Expr
    delta: tensor.Expr
    mollifier: tensor.Expr

    def relative(self, displacement):
        return tensor.sum(self.weights[:, :, None] * displacement[self.vertices], axis=1)

    def accumulate(self, response, size):
        """Map a relative force and Hessian to the four participants."""
        w = self.weights[:, :, None]
        scale = self.mollifier[:, None, None]
        return VertexBlock(scale * w * response.force[:, None],
                           scale * w * w * response.hessian[:, None]).scatter(self.vertices, size)


class SurfaceIndex:
    """Refittable face and edge trees and motion-validated candidate lists for one state.

    Each query writes reference and squared_distances for the current positions.
    The search defaults to 2.5 times the force radius, even with forces disabled.
    """
    SEED, REFIT, QUERY, COMMIT, CHECK = range(5)
    PLANAR, ISOTROPIC = 5, 6
    PUSH = Struct("<7I7f6I")
    RELAXATION = Struct("<f")

    def __init__(self, surface, state, radius, cache_capacity, floor, query_radius=None):
        if not isfinite(radius) or radius <= 0 or cache_capacity < 0:
            raise ValueError("expected positive radius and nonnegative cache capacity")
        resources = surface.resources
        self.surface = surface
        self.state = state
        self.floor = floor
        self.radius = radius
        self.query_radius = 2.5 * radius if query_radius is None else query_radius
        if not isfinite(self.query_radius) or self.query_radius < radius:
            raise ValueError("query radius must be finite and at least the contact radius")
        vertex_count, face_count, edge_count = surface.counts
        _require(state, (vertex_count, 3))
        self.leaves = tuple(1 << (count - 1).bit_length() if count else 0 for count in (face_count, edge_count))
        self.refit_levels = []
        level = self.leaves
        while max(level) > 64:
            level = tuple(count // 64 if count > 64 else 0 for count in level)
            self.refit_levels.append(level)
        self.params = (*surface.counts, *self.leaves, *surface.offsets, radius, self.query_radius)
        self.pipeline = _proximity_pipeline(resources, False)
        self.pair_pipeline = None
        self.dat_pipeline = None

        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.WRITABLE
        self.hierarchy = resources.allocate_buffer(2 * sum(self.leaves) * 32, usage)
        self.squared_distances = tensor.Tensor(resources, (vertex_count,))
        distances = self.squared_distances.view.buffer
        # Bound the optional cache independently of the mesh size. Oversized meshes use the BVH.
        words = 2 + 3 * vertex_count + (vertex_count + edge_count) * (1 + cache_capacity)
        self.capacity = cache_capacity if words * 4 <= 32 * 1024**2 else 0
        self.cache = resources.allocate_buffer(4 * words if self.capacity else 8, usage)
        self.cache.set_data(0, array("I", [0, 0]))
        self.blocks = tensor.Tensor(resources, (vertex_count, 3, 3))
        self.reference = tensor.Tensor(resources, (vertex_count, 3))
        read, write, read_write = direct.ComputeAccess.READ, direct.ComputeAccess.WRITE, direct.ComputeAccess.READ_WRITE
        bind = direct.ComputeBinding
        topology = surface.topology.view.buffer
        state, reference, blocks = state.view.buffer, self.reference.view.buffer, self.blocks.view.buffer
        unused = bind(topology, read)
        self.unused = unused
        self.seed = [bind(state, read), bind(topology, read), bind(self.hierarchy, write), bind(blocks, write),
                     bind(distances, write), bind(reference, write), unused, unused]
        self.seed_bounds = [*self.seed]
        self.seed_bounds[3] = unused
        self.refit = [unused, unused, bind(self.hierarchy, read_write), unused,
                      unused, unused, unused, unused]
        self.query = [bind(state, read), unused, bind(self.hierarchy, read), bind(blocks, read_write),
                      bind(distances, read_write), unused, unused, unused]
        self.query_bounds = [*self.query]
        self.query_bounds[3] = unused
        self.query_bounds[7] = unused
        self.commit_bindings = [bind(state, write), unused, unused, unused,
                                bind(distances, read), bind(reference, read)]

        self.cache_read = bind(self.cache, read)
        self.cache_write = bind(self.cache, read_write)

    def _dispatch(self, record, bindings, mode, first_count, second_count=0, *, bounds_mode=0, capacity=0,
                 law=(0, 0, 0, 0), pairs=0, dat=None):
        constants = self.PUSH.pack(*self.params, *law, self.floor, mode, first_count, second_count,
                                   capacity, bounds_mode, pairs)
        groups = (first_count + 63) // 64 + (second_count + 63) // 64
        if mode == self.SEED:
            groups += (self.params[0] + 63) // 64
        width = min(groups, 65535)
        if pairs and self.pair_pipeline is None:
            self.pair_pipeline = _proximity_pipeline(self.surface.resources, True)
        pipeline = self.pair_pipeline if pairs else self.pipeline
        if dat is not None:
            pipeline = self.dat_pipeline
            constants += self.RELAXATION.pack(dat.relaxation)
        record(pipeline, bindings, groups=(width, (groups + width - 1) // width, 1), push_constants=constants)

    def _query(self, mode, *, updates=None, previous=None, law=(0, 0, 0, 0), output=None, dat=None,
               vertex_face=True, edge_edge=True, private_bounds=False):
        vertices, faces, edges = self.surface.counts
        vertex_face = vertex_face and faces > 0
        if not (vertex_face or edge_edge):
            raise ValueError("select at least one pair type")
        result = tensor.Sequence()
        record = result.append_dispatch
        seed = list(self.seed_bounds if mode in (1, 2) else self.seed)
        query = list(self.query_bounds if mode in (1, 2) else self.query)
        if private_bounds:
            # This stage exposes only the pair list. Keep the scratch distance
            # reductions isolated from any published motion bounds.
            resources = self.surface.resources
            dist = tensor.Tensor(resources, (vertices,))
            anchor = tensor.Tensor(resources, (vertices, 3))
            seed[4] = direct.ComputeBinding(dist.view.buffer, direct.ComputeAccess.WRITE)
            seed[5] = direct.ComputeBinding(anchor.view.buffer, direct.ComputeAccess.WRITE)
            query[4] = direct.ComputeBinding(dist.view.buffer, direct.ComputeAccess.READ_WRITE)
        if updates is not None:
            _require(updates, (vertices, 3))
            seed[6] = query[6] = direct.ComputeBinding(updates.view.buffer, direct.ComputeAccess.READ)
        if previous is not None:
            _require(previous, (vertices, 3))
            query[7] = direct.ComputeBinding(previous.view.buffer, direct.ComputeAccess.READ)
        pairs = 0
        if output is not None:
            pairs = output.capacity
            seed[3] = query[3] = direct.ComputeBinding(output.count.buffer, direct.ComputeAccess.READ_WRITE)
        if dat is not None:
            if self.dat_pipeline is None:
                self.dat_pipeline = _dat_pipeline(self.surface.resources)
                self._fractions = tensor.Tensor(self.surface.resources, (vertices,))
            fractions = self._fractions.view.buffer
            seed[3] = direct.ComputeBinding(fractions, direct.ComputeAccess.WRITE)
            query[3] = direct.ComputeBinding(fractions, direct.ComputeAccess.READ_WRITE)
        # A partial query cannot populate a cache for both feature types.
        capacity = self.capacity if mode != 2 and (vertex_face or not faces) and edge_edge else 0
        if capacity:
            check = [seed[0], *([self.unused] * 7), self.cache_write]
            self._dispatch(record, check, self.CHECK, 1, capacity=capacity)
        cache = self.cache_write if capacity else self.unused
        self._dispatch(record, [*seed, cache], self.SEED, *self.leaves, bounds_mode=mode,
                       capacity=capacity, pairs=pairs, dat=dat)
        for level in self.refit_levels:
            self._dispatch(record, [*self.refit, self.cache_read if capacity else self.unused],
                          self.REFIT, *level, capacity=capacity)
        self._dispatch(record, [*query, cache], self.QUERY, vertices if vertex_face else 0, edges if edge_edge else 0,
                       bounds_mode=mode, capacity=capacity, law=law, pairs=pairs, dat=dat)
        return result

    def contacts(self, previous, dt, barrier, friction=None):
        """Fuse OGC filtering, response, scattering and full distance bounds."""
        coefficient, slip = (friction.coefficient, friction.speed) if friction else (0, 0)
        if not isfinite(dt) or dt <= 0:
            raise ValueError("expected positive time step")
        return self._query(0, previous=previous, law=(dt*dt, coefficient, dt*slip, barrier.stiffness))

    def contact_blocks(self, graph, previous, dt, barrier, friction=None, *, capacity):
        """Build differentiable contact blocks and return the active pairs.

        Check the pair count against capacity. Blocks include dt squared.
        Divide by vertex mass for solvers that use unit inertia. Use contacts
        for a fused forward query that also updates the motion bounds.
        """
        if not isfinite(dt) or dt <= 0:
            raise ValueError("expected positive time step")
        n = self.surface.counts[0]
        _require(previous, (n, 3))
        pairs = self.pairs(graph, capacity, ogc=True, differentiable=True)
        features = pairs.read(graph)
        response, normal, load = barrier.response(features.delta, self.radius)
        if friction is not None:
            relative = features.relative(graph.input(self.state) - graph.input(previous))
            response += friction.response(relative, normal, load, dt)
        blocks = features.accumulate(response, n)
        graph.output(blocks.packed() * (dt * dt), self.blocks)
        return pairs

    def pairs(self, graph, capacity, *, vertex_face=True, edge_edge=True, ogc=False, differentiable=False):
        """Emit raw or OGC-filtered pairs. Check count for overflow.

        Differentiable queries hold discrete supports fixed, differentiate
        the continuous closest features and leave public motion bounds alone.
        """
        if not 0 < capacity < 2**28:
            raise ValueError("invalid pair capacity")
        offset = 256 + 256 * ((capacity + 15) // 16)
        usage = direct.BufferUsageFlag.STORAGE | direct.BufferUsageFlag.WRITABLE
        buffer = self.surface.resources.allocate_buffer(offset + capacity * 32, usage)
        result = ContactPairs(tensor.TensorView(buffer, (1,), dtype=uint32),
                              tensor.TensorView(buffer, (capacity, 4), offset=256, dtype=uint32),
                              tensor.TensorView(buffer, (capacity, 2, 4), offset=offset))
        sequence = self._query(4 if ogc else 3, output=result, vertex_face=vertex_face, edge_edge=edge_edge,
                               private_bounds=differentiable)
        if not differentiable:
            graph.stage(sequence)
            return result

        def backward(back, inputs, outputs, seeds):
            resources = self.surface.resources
            dx = tensor.Tensor(resources, (capacity, 4, 3))
            read = direct.ComputeAccess.READ
            bind = direct.ComputeBinding
            bindings = [bind(inputs[0].buffer, read), bind(outputs[0].buffer, read), bind(seeds[2].buffer, read),
                        bind(dx.view.buffer, direct.ComputeAccess.WRITE)]
            groups = (capacity + 63) // 64
            width = min(groups, 65535)
            constants = Struct("<3I").pack(capacity, offset // 4, ogc and self.surface.counts[1] > 0)
            adjoint = tensor.Sequence()
            adjoint.append_dispatch(_pair_adjoint_pipeline(resources), bindings,
                                    groups=(width, (groups + width - 1) // width, 1), push_constants=constants)
            back.stage(adjoint)
            return [tensor.scatter_sum(back.input(outputs[1]), back.input(dx), self.surface.counts[0])]

        graph.stage(sequence, inputs=[self.state], outputs=[result.count, result.vertices, result.geometry],
                    vjp=backward, replay=False)
        return result

    def truncate(self, candidate, dat=DAT()):
        """Query the current state and commit a limited proposal as one replayable stage.

        Candidate contains absolute positions in a separate tensor. All incident
        vertex-face and edge-edge constraints see the same undeformed reference
        and proposal. This leaves the lagged force blocks intact.
        """
        if candidate is self.state or candidate is self.reference:
            raise ValueError("DAT needs a separate candidate tensor")
        mode = self.PLANAR if dat.mode == "planar" else self.ISOTROPIC
        result = self._query(mode, updates=candidate, dat=dat)
        bindings = list(self.commit_bindings)
        bindings[3] = direct.ComputeBinding(self._fractions.view.buffer, direct.ComputeAccess.READ)
        updates = direct.ComputeBinding(candidate.view.buffer, direct.ComputeAccess.READ)
        self._dispatch(result.append_dispatch, [*bindings, updates, self.unused, self.unused],
                       self.COMMIT, self.surface.counts[0], bounds_mode=mode, dat=dat)
        return result

    def bounds(self, updates=None):
        """Compute displacement limits, optionally only for pairs affected by updates."""
        return self._query(1 if updates is None else 2, updates=updates)

    def commit(self, candidate):
        """Clamp a proposed position to the last query's displacement bound and floor."""
        count = self.surface.counts[0]
        _require(candidate, (count, 3))
        result = tensor.Sequence()
        updates = direct.ComputeBinding(candidate.view.buffer, direct.ComputeAccess.READ)
        self._dispatch(result.append_dispatch, [*self.commit_bindings, updates, self.unused, self.unused],
                      self.COMMIT, count)
        return result


def spring_sweep(resources, state, previous, inertia, neighbors, material, coloring, *,
                 blocks, dt, reference=None, squared_distances=None, floor=-float("inf"), floor_friction=0):
    """Fuse inertia, padded directed springs, a lagged block and a frictional floor.

    Every non-self neighbor must belong to a different color. Each color
    writes in place, with a storage dependency before the next color.
    Omit both reference and squared_distances to generate a trial solution
    for a subsequent SurfaceIndex.truncate stage.
    """
    count = coloring.size
    degree = neighbors.view.shape[1]
    for points in (state, previous, inertia):
        _require(points, (count, 3))
    _require(neighbors, (count, degree), uint32)
    _require(material, (count, degree, 3))
    _require(blocks, (count, 3, 3))
    if (reference is None) != (squared_distances is None):
        raise ValueError("supply reference and squared_distances together")
    limit_motion = reference is not None
    if limit_motion:
        _require(reference, (count, 3))
        _require(squared_distances, (count,))
    else:
        # Descriptors must be bound even when the shader skips the limiter.
        reference = squared_distances = previous
    if not isfinite(dt) or dt <= 0 or not isfinite(floor_friction) or floor_friction < 0:
        raise ValueError("expected positive dt and nonnegative floor friction")
    pipeline = _vertex_pipeline(resources)
    indices = coloring.packed_indices(resources)
    inputs = (previous, inertia, neighbors, material, blocks, reference, squared_distances, indices)
    bind = direct.ComputeBinding
    bindings = [bind(state.view.buffer, direct.ComputeAccess.READ_WRITE),
                *(bind(t.view.buffer, direct.ComputeAccess.READ) for t in inputs)]
    # Replay the same per-color objective in tensor expressions for reverse
    # mode. The normal forward path retains the fused Vulkan kernel.
    variables = (state, previous, inertia, neighbors, material, blocks)
    if limit_motion:
        variables += (reference, squared_distances)

    def backward(back, before, after, seeds):
        # Use a private state so that previous and inertia may alias one
        # another or other constant inputs without doubling their gradients.
        graph = tensor.StreamGraph(resources)
        work = tensor.Tensor(resources, (count, 3))
        back.output(back.input(before[0]), work)
        old, target, links, springs, packed = map(graph.input, before[1:6])
        live = graph.state(work)

        def update(points, ids):
            rows = links[ids]
            current = points[ids]
            spring = spring_block(points[rows] - current[:, None], old[rows] - old[ids][:, None], springs[ids], dt)
            active = 1 - tensor.equal(rows, ids[:, None])
            force = tensor.sum(active[:, :, None] * spring.force, axis=1)
            hessian = tensor.sum(active[:, :, None] * spring.hessian, axis=1)
            block = inertia_block(current, target[ids]) + VertexBlock.unpack(packed[ids]) + VertexBlock(force, hessian)
            # Separate the assembly and local solve to bound expression size.
            block = VertexBlock(graph.snapshot(block.force), graph.snapshot(block.hessian))
            if isfinite(floor):
                point = floor_contact(block, current, old[ids], floor, floor_friction)
            else:
                point = current + block.solve()
            if limit_motion:
                anchor = graph.input(before[6])[ids]
                distance = graph.input(before[7])[ids]
                point = bound_displacement(anchor, tensor.materialize(point), distance)
            return point

        graph.colored(live, coloring, update)
        # Shared bindings represent a single variable in the inner graph.
        # Pass their sum back once, with zeros for subsequent occurrences.
        sources = [work.view, *before[1:]]
        targets = list(dict.fromkeys(v for i, v in enumerate(sources) if i != 3))
        gradients = {v: tensor.Tensor(resources, v.shape) for v in targets}
        back.stage(graph.compile_vjp([work], targets, seeds, list(gradients.values())))
        result = []
        for i, v in enumerate(sources):
            if i == 3:
                result.append(None)
            elif v in gradients:
                result.append(back.input(gradients.pop(v)))
            else:
                result.append(tensor.full(v.shape, 0))
        return result

    sequence = tensor.DifferentiableStage(variables, [state], backward)
    offset = 0
    push = Struct("<3I3fI")
    for group in coloring.groups:
        size = len(group)
        constants = push.pack(size, degree, offset, dt, floor_friction, floor, limit_motion)
        sequence.append_dispatch(pipeline, bindings, groups=((size + 63) // 64, 1, 1), push_constants=constants)
        offset += size
    return sequence
