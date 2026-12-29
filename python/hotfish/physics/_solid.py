# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Tetrahedral rest meshes and GPU interpolation of embedded triangle surfaces."""

from array import array
from itertools import combinations, permutations, product
from math import ceil, dist, floor, isfinite
from operator import index

from .. import float32, geom, tensor, uint32


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _det(a, b, c):
    return (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
            + a[2]*(b[0]*c[1]-b[1]*c[0]))


def _quality(points):
    a, b, c, d = points
    det = _det(_sub(b, a), _sub(c, a), _sub(d, a))
    if not isfinite(det) or abs(det) <= 1e-15:
        return 0., 0., 0.
    edges = [dist(x, y) for x, y in combinations(points, 2)]
    return det, 12*(abs(det)/2)**(2/3) / sum(e*e for e in edges), max(edges)


class TetrahedralMesh:
    """An oriented volume mesh. Quality is the mean ratio, one for a regular tet."""

    def __init__(self, vertices, tetrahedra, *, min_quality=1e-4):
        self.vertices = tuple(tuple(map(float, p)) for p in vertices)
        if not 0 <= min_quality <= 1 or any(len(p) != 3 or not all(map(isfinite, p)) for p in self.vertices):
            raise ValueError("expected finite XYZ positions and a quality threshold in [0, 1]")
        cells, volumes, faces = [], [], {}
        self.quality = 1.
        self._width = 0.
        for row in tetrahedra:
            ids = tuple(map(index, row))
            if len(ids) != 4 or min(ids) < 0 or max(ids) >= len(self.vertices):
                raise ValueError("expected four in-range vertex indices")
            det, quality, width = _quality([self.vertices[i] for i in ids])
            if det == 0:
                raise ValueError("degenerate tetrahedron")
            if quality < min_quality:
                raise ValueError(f"tetrahedron {len(cells)} has poor quality ({quality:g})")
            self.quality = min(self.quality, quality)
            self._width = max(self._width, width)
            i, j, k, l = ids
            if det < 0:
                j, k = k, j
            cells.append((i, j, k, l))
            volumes.append(abs(det)/6)
            for face in ((j,k,l), (i,l,k), (i,j,l), (i,k,j)):
                key = tuple(sorted(face))
                if key in faces:
                    old = faces[key]
                    if old is None or face in (old, old[1:]+old[:1], old[2:]+old[:2]):
                        raise ValueError("overlapping or non-manifold tetrahedral faces")
                    faces[key] = None
                else:
                    faces[key] = face
        if not cells or len({i for cell in cells for i in cell}) != len(self.vertices):
            raise ValueError("expected tetrahedra using every vertex")
        self.tetrahedra = tuple(cells)
        self.volumes = tuple(volumes)
        self.boundary = tuple(face for face in faces.values() if face is not None)

    @classmethod
    def _grid(cls, origin, spacing, cells):
        # The same body diagonal and face diagonals in every occupied cell.
        nodes, tets = {}, []
        for cell in cells:
            def corner(*axes):
                key = tuple(cell[i] + (i in axes) for i in range(3))
                return nodes.setdefault(key, len(nodes))
            for x, y, z in permutations(range(3)):
                tets.append((corner(), corner(x), corner(x,y), corner(x,y,z)))
        return cls([tuple(o+i*h for o, i, h in zip(origin, key, spacing)) for key in nodes], tets)

    @classmethod
    def box(cls, size, cells=(2, 2, 2), *, origin=(0, 0, 0)):
        """Subdivide an axis-aligned box into six tetrahedra per grid cell."""
        cells = tuple(map(index, cells))
        if len(origin) != 3 or not all(map(isfinite, origin)):
            raise ValueError("expected a finite XYZ origin")
        if len(cells) != 3 or len(size) != 3 or min(cells) < 1 or not all(s > 0 and isfinite(s) for s in size):
            raise ValueError("expected three positive side lengths and cell counts")
        return cls._grid(origin, [s/n for s, n in zip(size, cells)], product(*map(range, cells)))

    @classmethod
    def from_mesh(cls, mesh, cell_size):
        """Approximate a closed mesh by a covering grid, retaining boundary cells."""
        if not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be positive and finite")
        if not mesh.num_vertices or not mesh.validate_solid():
            raise ValueError("expected a closed oriented surface")
        box = mesh.bounds
        size = _sub(box.max, box.min)
        if min(size) <= 0:
            raise ValueError("expected a three-dimensional mesh")
        counts = [max(1, ceil(s/cell_size)) for s in size]
        spacing = [s/n for s, n in zip(size, counts)]
        field = geom.SignedDistanceField.from_mesh(mesh, cell_size/2, padding=cell_size)
        radius = .5*dist(spacing, (0, 0, 0))

        # A sampled distance may overestimate the clearance of a sharp tip.
        # Always retain the cells needed to embed the source vertices.
        required = {tuple(max(0, min(n-1, floor((x-o)/h)))
                          for x, o, h, n in zip(p, box.min, spacing, counts)) for p in mesh.positions}

        def occupied():
            for cell in product(*map(range, counts)):
                center = tuple(o+(i+.5)*h for o, i, h in zip(box.min, cell, spacing))
                if cell in required or field.sample(center)[0] <= radius:
                    yield cell

        return cls._grid(box.min, spacing, occupied())

    def improve_quality(self, iterations=3):
        """Smooth interior nodes only when the worst incident mean ratio improves."""
        if index(iterations) < 1:
            raise ValueError("iterations must be positive")
        fixed = {v for face in self.boundary for v in face}
        stars = {}
        for cell in self.tetrahedra:
            for v in cell:
                if v not in fixed:
                    stars.setdefault(v, []).append(cell)
        points = list(self.vertices)
        for _ in range(iterations):
            for v, cells in stars.items():
                def score(point):
                    worst = 1.
                    for cell in cells:
                        det, q, _ = _quality([point if i == v else points[i] for i in cell])
                        if det <= 0:
                            return 0.
                        worst = min(worst, q)
                    return worst

                adjacent = {i for cell in cells for i in cell if i != v}
                center = tuple(sum(axis)/len(adjacent) for axis in zip(*(points[i] for i in adjacent)))
                mid = tuple((x+y)/2 for x, y in zip(points[v], center))
                points[v] = max((points[v], center, mid), key=score)
        return TetrahedralMesh(points, self.tetrahedra, min_quality=0.)

    def add_to(self, model, **kwargs):
        """Add the rest mesh to a Model, forwarding material, pose and contact."""
        return model.add_solid(self.vertices, self.tetrahedra, **kwargs)

    def volume_ratios(self, positions):
        """Signed current/rest volume ratios, negative for inverted elements."""
        for ids, volume in zip(self.tetrahedra, self.volumes):
            a, b, c, d = (positions[i] for i in ids)
            yield _det(_sub(b, a), _sub(c, a), _sub(d, a))/(6*volume)

    def embed(self, points):
        """Locate rest points in a spatial hash and return indices and barycentric weights."""
        buckets = {}
        for cell, ids in enumerate(self.tetrahedra):
            xyz = zip(*(self.vertices[i] for i in ids))
            spans = [range(floor(min(x)/self._width-1e-6), floor(max(x)/self._width+1e-6)+1) for x in xyz]
            for key in product(*spans):
                buckets.setdefault(key, []).append(cell)
        rows, weights = [], []
        for p in points:
            key = tuple(floor(x/self._width) for x in p)
            for cell in buckets.get(key, ()):
                ids = self.tetrahedra[cell]
                a, b, c, d = (self.vertices[i] for i in ids)
                u, v, w, q = (_sub(x, a) for x in (b, c, d, p))
                det = 6*self.volumes[cell]
                x, y, z = _det(q,v,w)/det, _det(u,q,w)/det, _det(u,v,q)/det
                bary = (1-x-y-z, x, y, z)
                if min(bary) >= -1e-6:
                    rows.append(ids)
                    weights.append(bary)
                    break
            else:
                raise ValueError(f"render vertex {len(rows)} lies outside the tetrahedral mesh")
        return rows, weights

    def bind_surface(self, device, positions, surface):
        """Return position and normal tensors and an update sequence for a TriangleMesh."""
        if tuple(positions.shape) != (len(self.vertices), 3) or not surface.num_triangles:
            raise ValueError("expected matching world positions and a nonempty render surface")
        graph = tensor.StreamGraph(device)

        def upload(rows, dtype):
            t = tensor.Tensor(device, (len(rows), len(rows[0])), dtype=dtype)
            t.view.buffer.set_data(0, array('I' if dtype == uint32 else 'f', (x for row in rows for x in row)))
            return graph.input(t)

        ids, weights = self.embed(surface.positions)
        indices, bary = upload(ids, uint32), upload(weights, float32)
        shape = (len(ids), 3)
        xyz, normals = tensor.Tensor(device, shape), tensor.Tensor(device, shape)
        vertices = graph.input(positions)
        interpolated = sum(vertices[indices[:, i]] * bary[:, i, None] for i in range(4))
        graph.output(interpolated, xyz)
        faces = upload(surface.triangles, uint32)
        x = graph.input(xyz)
        a, b, c = (x[faces[:, i]] for i in range(3))
        u, v = b-a, c-a
        area = tensor.materialize(tensor.stack([u[:, i]*v[:, j]-u[:, j]*v[:, i] for i, j in ((1,2),(2,0),(0,1))]))
        total = tensor.materialize(sum(tensor.scatter_sum(faces[:, i], area, size=len(ids)) for i in range(3)))
        graph.output(total / tensor.maximum(1e-20, tensor.norm(total, axis=1))[:, None], normals)
        return xyz, normals, graph.compile()
