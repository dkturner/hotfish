// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <algorithm>
#include <hotfish/physics.hpp>
#include <map>
#include <numeric>
#include <set>

namespace hotfish::physics {
namespace {
using Mesh = TetrahedralMesh;
using P = Mesh::Point;
using Index = Mesh::Face;
P sub(P a, P b) {
    for (int i = 0; i < 3; i++) a[i] -= b[i];
    return a;
}

double det(P a, P b, P c) {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
}

double volume6(std::span<const P> p, Tetrahedron t) {
    auto [a, b, c, d] = t;
    return det(sub(p[b], p[a]), sub(p[c], p[a]), sub(p[d], p[a]));
}

double meanRatio(std::span<const P> p, Tetrahedron t, double v, double& width) {
    double sum = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < i; j++) {
            auto d = sub(p[t[i]], p[t[j]]);
            double l = std::inner_product(d.begin(), d.end(), d.begin(), 0.);
            sum += l;
            width = std::max(width, std::sqrt(l));
        }
    return 12 * std::pow(std::abs(v) / 2, 2. / 3) / sum;
}

// Freudenthal subdivision keeps face diagonals consistent across cells.
Mesh grid(P origin, P h, Index n, const std::function<bool(Index)>& occupied) {
    std::vector<P> points;
    std::vector<Tetrahedron> cells;
    std::map<Index, uint32_t> ids;
    auto corner = [&](Index key) {
        auto [it, added] = ids.emplace(key, points.size());
        if (added) {
            P p = origin;
            for (int i = 0; i < 3; i++) p[i] += key[i] * h[i];
            points.push_back(p);
        }
        return it->second;
    };
    for (uint32_t x = 0; x < n[0]; x++)
        for (uint32_t y = 0; y < n[1]; y++)
            for (uint32_t z = 0; z < n[2]; z++) {
                Index key{x, y, z}, axes{0, 1, 2};
                if (!occupied(key)) continue;
                do {
                    auto k = key;
                    Tetrahedron t{corner(k)};
                    for (int i = 0; i < 3; i++) {
                        ++k[axes[i]];
                        t[i + 1] = corner(k);
                    }
                    cells.push_back(t);
                } while (std::next_permutation(axes.begin(), axes.end()));
            }
    return Mesh(std::move(points), std::move(cells));
}
}  // namespace

Mesh::TetrahedralMesh(std::vector<Point> vertices, std::vector<Tetrahedron> cells, double minQuality)
    : nodes(std::move(vertices)), elements(std::move(cells)) {
    if (!(minQuality >= 0 && minQuality <= 1)) throw std::invalid_argument("expected a quality threshold in [0, 1]");
    for (auto p : nodes)
        for (double x : p)
            if (!std::isfinite(x)) throw std::invalid_argument("expected finite XYZ positions");
    std::vector<bool> used(nodes.size());
    std::map<Face, size_t> seen;
    std::vector<bool> internal;
    for (auto& t : elements) {
        for (auto i : t) {
            if (i >= nodes.size()) throw std::invalid_argument("expected four in-range vertex indices");
            used[i] = true;
        }
        double v = volume6(nodes, t);
        if (!std::isfinite(v) || std::abs(v) <= 1e-15) throw std::invalid_argument("degenerate tetrahedron");
        worst = std::min(worst, meanRatio(nodes, t, v, width));
        if (worst < minQuality)
            throw std::invalid_argument("tetrahedron " + std::to_string(measures.size()) + " has poor quality");
        measures.push_back(std::abs(v) / 6);
        if (v < 0) std::swap(t[1], t[2]);
        auto [a, b, c, d] = t;
        for (auto f : {Face{b, c, d}, Face{a, d, c}, Face{a, b, d}, Face{a, c, b}}) {
            auto key = f;
            std::sort(key.begin(), key.end());
            auto [it, added] = seen.emplace(key, faces.size());
            if (added) {
                faces.push_back(f);
                internal.push_back(false);
            } else {
                auto i = it->second;
                auto old = faces[i];
                std::rotate(old.begin(), std::find(old.begin(), old.end(), f[0]), old.end());
                if (internal[i] || old == f)
                    throw std::invalid_argument("overlapping or non-manifold tetrahedral faces");
                internal[i] = true;
            }
        }
    }
    if (elements.empty() || std::find(used.begin(), used.end(), false) != used.end())
        throw std::invalid_argument("expected tetrahedra using every vertex");
    size_t j = 0;
    for (size_t i = 0; i < faces.size(); i++)
        if (!internal[i]) faces[j++] = faces[i];
    faces.resize(j);
}

Mesh Mesh::box(P size, Index cells, P origin) {
    for (int i = 0; i < 3; i++) {
        if (!std::isfinite(origin[i]) || !std::isfinite(size[i]) || size[i] <= 0 || !cells[i])
            throw std::invalid_argument("expected finite origin and three positive side lengths and cell counts");
        size[i] /= cells[i];
    }
    return grid(origin, size, cells, [](Index) { return true; });
}

Mesh Mesh::fromMesh(const geom::TriangleMesh& mesh, double cellSize) {
    if (!std::isfinite(cellSize) || cellSize <= 0) throw std::invalid_argument("cell_size must be positive and finite");
    if (!mesh.numVertices() || !mesh.validateSolid().valid())
        throw std::invalid_argument("expected a closed oriented surface");
    auto bounds = mesh.bounds();
    P o, h;
    Index n;
    for (int i = 0; i < 3; i++) {
        o[i] = bounds.min[i];
        double s = bounds.max[i] - o[i];
        if (!(s > 0 && s / cellSize < UINT32_MAX)) throw std::invalid_argument("invalid grid dimensions");
        n[i] = std::max(1., std::ceil(s / cellSize));
        h[i] = s / n[i];
    }
    auto sdf = geom::SignedDistanceField::fromMesh(mesh, cellSize / 2, cellSize);
    double radius = .5 * std::hypot(h[0], h[1], h[2]);
    std::set<Index> required;
    for (int i = 0; i < mesh.numVertices(); i++) {
        Index k;
        for (int j = 0; j < 3; j++) k[j] = std::clamp((mesh.positions()[i][j] - o[j]) / h[j], 0., double(n[j] - 1));
        required.insert(k);
    }
    return grid(o, h, n, [&](Index key) {
        linalg::Vec3f p;
        for (int j = 0; j < 3; j++) p[j] = o[j] + (key[j] + .5) * h[j];
        return required.contains(key) || sdf.sample(p).distance <= radius;
    });
}

Mesh Mesh::improveQuality(uint32_t iterations) const {
    if (!iterations) throw std::invalid_argument("iterations must be positive");
    std::vector<bool> fixed(nodes.size());
    for (auto f : faces)
        for (auto i : f) fixed[i] = true;
    std::map<uint32_t, std::vector<Tetrahedron>> stars;
    for (auto t : elements)
        for (auto i : t)
            if (!fixed[i]) stars[i].push_back(t);
    auto p = nodes;
    while (iterations--)
        for (auto& [i, star] : stars) {
            std::set<uint32_t> neighbors;
            for (auto t : star) neighbors.insert(t.begin(), t.end());
            neighbors.erase(i);
            P center{}, mid{};
            for (int k = 0; k < 3; k++) {
                for (auto j : neighbors) center[k] += p[j][k] / neighbors.size();
                mid[k] = (p[i][k] + center[k]) * .5;
            }
            auto score = [&](P x) {
                p[i] = x;
                double q = 1, w = 0;
                for (auto t : star) {
                    auto v = volume6(p, t);
                    if (v <= 1e-15) return 0.;
                    q = std::min(q, meanRatio(p, t, v, w));
                }
                return q;
            };
            auto best = p[i];
            double q = score(best);
            for (auto x : {center, mid})
                if (auto s = score(x); s > q) {
                    best = x;
                    q = s;
                }
            p[i] = best;
        }
    return Mesh(std::move(p), elements, 0);
}

DeformableBody Mesh::addTo(Model& m, ElasticMaterial material, Pose pose, ContactMaterial contact) const {
    std::vector<Vec3> p;
    for (auto v : nodes) p.push_back({float(v[0]), float(v[1]), float(v[2])});
    return m.addSolid(p, elements, material, pose, contact);
}

std::vector<double> Mesh::volumeRatios(std::span<const P> p) const {
    if (p.size() != nodes.size()) throw std::invalid_argument("expected one position per vertex");
    std::vector<double> result;
    for (auto t : elements) result.push_back(volume6(p, t) / (6 * measures[result.size()]));
    return result;
}

Mesh::Embedding Mesh::embed(std::span<const P> points) const {
    std::map<P, std::vector<size_t>> buckets;
    auto key = [&](P p, double eps = 0.) {
        for (auto& x : p) {
            x = std::floor(x / width + eps);
            if (!std::isfinite(x) || std::abs(x) > 1e15) throw std::invalid_argument("invalid embedding coordinate");
        }
        return p;
    };
    for (size_t i = 0; i < elements.size(); i++) {
        auto t = elements[i];
        P a = nodes[t[0]], b = a;
        for (auto id : t)
            for (int j = 0; j < 3; j++) {
                a[j] = std::min(a[j], nodes[id][j]);
                b[j] = std::max(b[j], nodes[id][j]);
            }
        a = key(a, -1e-6);
        b = key(b, 1e-6);
        for (double x = a[0]; x <= b[0]; x++)
            for (double y = a[1]; y <= b[1]; y++)
                for (double z = a[2]; z <= b[2]; z++) buckets[{x, y, z}].push_back(i);
    }
    Embedding result;
    for (auto p : points) {
        auto count = result.indices.size();
        for (auto i : buckets[key(p)]) {
            auto [a, b, c, d] = elements[i];
            auto u = sub(nodes[b], nodes[a]), v = sub(nodes[c], nodes[a]), w = sub(nodes[d], nodes[a]),
                 q = sub(p, nodes[a]);
            double volume = 6 * measures[i], x = det(q, v, w) / volume, y = det(u, q, w) / volume,
                   z = det(u, v, q) / volume;
            if (std::min({1 - x - y - z, x, y, z}) >= -1e-6) {
                result.indices.push_back(elements[i]);
                result.weights.push_back({float(1 - x - y - z), float(x), float(y), float(z)});
                break;
            }
        }
        if (result.indices.size() == count)
            throw std::invalid_argument("render vertex " + std::to_string(count) +
                                        " lies outside the tetrahedral mesh");
    }
    return result;
}

Mesh::Surface Mesh::bindSurface(Device& device, const tensor::TensorView& positions,
                                const geom::TriangleMesh& mesh) const {
    using namespace tensor;
    if (positions.shape() != Shape{uint32_t(nodes.size()), 3} || !mesh.numTriangles())
        throw std::invalid_argument("expected matching world positions and a nonempty render surface");
    uint32_t n = mesh.numVertices(), m = mesh.numTriangles();
    std::vector<P> points(n);
    for (uint32_t i = 0; i < n; i++)
        for (int j = 0; j < 3; j++) points[i][j] = mesh.positions()[i][j];
    auto embedding = embed(points);
    std::vector<uint32_t> indices, triangles;
    std::vector<float> weights;
    for (auto row : embedding.indices) indices.insert(indices.end(), row.begin(), row.end());
    for (auto row : embedding.weights) weights.insert(weights.end(), row.begin(), row.end());
    for (uint32_t i = 0; i < m; i++)
        for (int j = 0; j < 3; j++) triangles.push_back(mesh.indices()[i][j]);
    StreamGraph graph(device);
    auto ids = constant({n, 4}, indices), bary = constant({n, 4}, weights), tri = constant({m, 3}, triangles);
    auto make = [&] {
        return std::make_unique<Tensor>(
            device, Shape{n, 3}, BufferUsageFlag::Storage | BufferUsageFlag::Vertices | BufferUsageFlag::Writable);
    };
    auto xyz = make(), normals = make();
    auto input = graph.input(positions);
    Expr x = 0.f;
    for (int i = 0; i < 4; i++) x = x + input[select(ids, 1, i)] * unsqueeze(select(bary, 1, i), 1);
    graph.output(x, xyz->view());
    auto v = graph.input(xyz->view());
    auto a = v[select(tri, 1, 0)], u = v[select(tri, 1, 1)] - a, w = v[select(tri, 1, 2)] - a;
    auto cross = [&](int i, int j) { return select(u, 1, i) * select(w, 1, j) - select(u, 1, j) * select(w, 1, i); };
    auto area = materialize(stack(std::array{cross(1, 2), cross(2, 0), cross(0, 1)}));
    Expr total = 0.f;
    for (int i = 0; i < 3; i++) total = total + scatter_sum(select(tri, 1, i), area, n);
    total = materialize(total);
    graph.output(total / unsqueeze(maximum(1e-20f, norm(total, 1)), 1), normals->view());
    return {std::move(xyz), std::move(normals), graph.compile()};
}
}  // namespace hotfish::physics
