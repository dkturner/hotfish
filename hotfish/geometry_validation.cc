// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "geometry_edit_internal.hpp"

#include <manifold/common.h>

#include <map>
#include <numbers>
#include <numeric>
#include <unordered_set>

namespace hotfish::geom {
namespace {
using Point = manifold::vec3;
namespace la = manifold::la;

Point point(const Vec3f& v) { return {v.x, v.y, v.z}; }

class Groups {
    std::vector<int> parent;

public:
    explicit Groups(int count) : parent(count) { std::iota(parent.begin(), parent.end(), 0); }

    int root(int i) {
        while (i != parent[i])
            i = parent[i] = parent[parent[i]];
        return i;
    }

    void merge(int a, int b) { parent[root(a)] = root(b); }
};

struct EdgeUse {
    int face;
    int first, next;
    int from, to;
};

class SurfaceTopology {
    int faces;
    int corners;
    std::map<std::pair<int, int>, std::vector<EdgeUse>> edges;
    SolidValidation reports;

public:
    SurfaceTopology(int faces, int corners) : faces(faces), corners(corners) {}

    void add(EdgeUse edge) {
        if (edge.from == edge.to) {
            reports.issues.push_back({SolidIssueCode::degenerate_face, edge.face, -1,
                                      "face contains a collapsed topological edge"});
            return;
        }
        edges[std::minmax(edge.from, edge.to)].push_back(edge);
    }

    detail::TopologyAnalysis finish() {
        Groups shells(faces), fans(corners);
        detail::TopologyAnalysis result;
        result.validation = std::move(reports);
        auto& issues = result.validation.issues;
        std::vector<std::vector<std::pair<int, bool>>> adjacent(faces);
        for (const auto& [_, uses] : edges) {
            const auto& a = uses.front();
            for (auto i = std::next(uses.begin()); i != uses.end(); ++i)
                shells.merge(a.face, i->face);
            if (uses.size() == 1) {
                issues.push_back({SolidIssueCode::boundary_edge, a.face, -1, "edge belongs to only one face"});
            } else if (uses.size() > 2) {
                issues.push_back({SolidIssueCode::non_manifold_edge, a.face, uses[2].face,
                                  "edge belongs to more than two faces"});
            } else {
                const auto& b = uses[1];
                const bool same = a.from == b.from;
                if (same)
                    issues.push_back({SolidIssueCode::inconsistent_winding, a.face, b.face,
                                      "adjacent faces traverse an edge in the same direction"});
                fans.merge(a.first, same ? b.first : b.next);
                fans.merge(a.next, same ? b.next : b.first);
                adjacent[a.face].push_back({b.face, same});
                adjacent[b.face].push_back({a.face, same});
            }
        }
        std::map<int, std::pair<int, int>> vertexFans;
        std::unordered_set<int> diagnosedVertices;
        for (const auto& [_, uses] : edges) {
            for (const auto& edge : uses) {
                const int fan = fans.root(edge.first);
                auto [it, inserted] = vertexFans.try_emplace(edge.from, fan, edge.face);
                if (!inserted && it->second.first != fan && diagnosedVertices.insert(edge.from).second)
                    issues.push_back({SolidIssueCode::non_manifold_vertex, it->second.second, edge.face,
                                      "vertex has multiple disconnected face fans"});
            }
        }
        std::vector<int> component(faces, -1);
        for (int i = 0; i < faces; ++i) {
            const int root = shells.root(i);
            if (component[root] < 0) {
                component[root] = static_cast<int>(result.components.size());
                result.components.emplace_back();
            }
            result.components[component[root]].push_back(i);
        }

        result.flip.resize(faces);
        std::vector<bool> visited(faces);
        std::vector<int> pending;
        for (int i = 0; i < faces; ++i) {
            if (visited[i])
                continue;
            visited[i] = true;
            pending.push_back(i);
            bool contradiction = false;
            while (!pending.empty()) {
                const int face = pending.back();
                pending.pop_back();
                for (const auto& [other, opposite] : adjacent[face]) {
                    const bool flip = result.flip[face] != opposite;
                    if (!visited[other]) {
                        result.flip[other] = flip;
                        visited[other] = true;
                        pending.push_back(other);
                    } else if (result.flip[other] != flip && !contradiction) {
                        contradiction = true;
                        issues.push_back({SolidIssueCode::non_orientable, face, other,
                                          "surface cannot be oriented consistently"});
                    }
                }
            }
        }
        return result;
    }
};

void checkVertex(const Vec3f* positions, int v, int size) {
    if (v < 0 || v >= size)
        throw std::invalid_argument("mesh vertex index is out of range");
    const auto& p = positions[v];
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
        throw std::invalid_argument("mesh positions must be finite");
}

detail::TopologyAnalysis buildTopology(const TriangleMesh& mesh) {
    if (mesh.numTriangles() > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument("too many triangle corners");
    SurfaceTopology topology(mesh.numTriangles(), 3 * mesh.numTriangles());
    const auto* labels = mesh.vertices.data<int>("topology_vertex");
    const auto* positions = mesh.positions();
    std::map<int, int> representatives;
    for (int v = 0; v < mesh.numVertices(); ++v) {
        checkVertex(positions, v, mesh.numVertices());
        if (labels) {
            if (labels[v] < 0)
                throw std::invalid_argument("topology labels must be nonnegative");
            const auto [it, inserted] = representatives.try_emplace(labels[v], v);
            if (!inserted && point(positions[v]) != point(positions[it->second]))
                throw std::invalid_argument("vertices sharing a topology label must have identical positions");
        }
    }
    const auto* indices = mesh.indices();
    for (int face = 0; face < mesh.numTriangles(); ++face) {
        const auto triangle = indices[face];
        for (int i = 0; i < 3; ++i)
            checkVertex(positions, triangle[i], mesh.numVertices());
        for (int i = 0; i < 3; ++i) {
            const int next = (i + 1) % 3, a = triangle[i], b = triangle[next];
            topology.add({face, 3 * face + i, 3 * face + next, labels ? labels[a] : a, labels ? labels[b] : b});
        }
    }
    return topology.finish();
}

detail::TopologyAnalysis buildTopology(const PolygonMesh& mesh) {
    auto valid = [](const std::vector<int>& offsets, int count, int end, int minimum) {
        if (offsets.size() != static_cast<std::size_t>(count) + 1 || offsets.front() != 0 || offsets.back() != end)
            return false;
        for (int i = 0; i < count; ++i)
            if (offsets[i + 1] < offsets[i] || offsets[i + 1] - offsets[i] < minimum)
                return false;
        return true;
    };
    if (!valid(mesh.p2l_ofs, mesh.numPolygons(), mesh.numLoops(), 1) ||
        !valid(mesh.l2c_ofs, mesh.numLoops(), mesh.numCorners(), 3))
        throw std::invalid_argument("invalid polygon or loop offsets");
    SurfaceTopology topology(mesh.numPolygons(), mesh.numCorners());
    const auto* vertex = mesh.c2v();
    const auto* positions = mesh.positions();
    for (int i = 0; i < mesh.numVertices(); ++i)
        checkVertex(positions, i, mesh.numVertices());
    for (int face = 0; face < mesh.numPolygons(); ++face) {
        for (int loop = mesh.p2l_ofs[face]; loop < mesh.p2l_ofs[face + 1]; ++loop) {
            const int first = mesh.l2c_ofs[loop], end = mesh.l2c_ofs[loop + 1];
            for (int corner = first; corner < end; ++corner) {
                const int next = corner + 1 == end ? first : corner + 1;
                const int a = vertex[corner], b = vertex[next];
                checkVertex(positions, a, mesh.numVertices());
                checkVertex(positions, b, mesh.numVertices());
                topology.add({face, corner, next, a, b});
            }
        }
    }
    return topology.finish();
}

template <typename Mesh>
detail::TopologyAnalysis topologyOf(const Mesh& mesh) {
    try {
        return buildTopology(mesh);
    } catch (const std::invalid_argument& error) {
        detail::TopologyAnalysis result;
        result.validation.issues.push_back({SolidIssueCode::invalid_geometry, -1, -1, error.what()});
        return result;
    }
}

struct Facet {
    int face;
    std::array<Point, 3> points;
    BoundingBox box;
    Point normal;
    double scale;

    Facet(int face, const Vec3f& a, const Vec3f& b, const Vec3f& c)
        : face(face), points{point(a), point(b), point(c)} {
        box.extend(a);
        box.extend(b);
        box.extend(c);
        const auto ab = points[1] - points[0], ac = points[2] - points[0];
        scale = std::max({la::length(ab), la::length(ac), la::length(ac - ab)});
        const auto n = la::cross(ab, ac);
        const auto length = la::length(n);
        normal = length > 0 ? n / length : Point{};
    }
};

std::vector<Facet> facets(const PolygonMesh& mesh) {
    const auto triangles = detail::triangulateSolidSurface(mesh);
    const auto* positions = mesh.positions();
    const auto* vertex = mesh.c2v();
    std::vector<Facet> result;
    result.reserve(triangles.triangles.size());
    for (std::size_t i = 0; i < triangles.triangles.size(); ++i) {
        const auto& triangle = triangles.triangles[i];
        result.emplace_back(triangles.polyIndices[i], positions[vertex[triangle[0]]],
                            positions[vertex[triangle[1]]], positions[vertex[triangle[2]]]);
    }
    return result;
}

std::vector<Facet> facets(const TriangleMesh& mesh) {
    std::vector<Facet> result;
    result.reserve(mesh.numTriangles());
    for (int i = 0; i < mesh.numTriangles(); ++i) {
        const auto triangle = mesh.triangle(i);
        result.emplace_back(i, triangle.v0(), triangle.v1(), triangle.v2());
    }
    return result;
}

double determinant(const Facet& facet, const Point& reference) {
    const auto a = facet.points[0] - reference;
    const auto b = facet.points[1] - reference;
    const auto c = facet.points[2] - reference;
    return la::dot(a, la::cross(b, c));
}

bool overlapsInPlane(const Facet& a, const Facet& b, double epsilon) {
    // Clip in the plane of triangle A and measure the overlap area.
    std::vector<Point> polygon(b.points.begin(), b.points.end()), clipped;
    for (int i = 0; i < 3 && !polygon.empty(); ++i) {
        const auto& base = a.points[i];
        const auto edge = a.points[(i + 1) % 3] - base;
        auto side = [&](const Point& p) { return la::dot(la::cross(edge, p - base), a.normal); };
        clipped.clear();
        auto previous = polygon.back();
        auto previousSide = side(previous);
        for (const auto& next : polygon) {
            const auto nextSide = side(next);
            if ((previousSide < 0) != (nextSide < 0))
                clipped.push_back(previous + (next - previous) * (previousSide / (previousSide - nextSide)));
            if (nextSide >= 0)
                clipped.push_back(next);
            previous = next;
            previousSide = nextSide;
        }
        polygon.swap(clipped);
    }
    double twiceArea = 0;
    for (std::size_t i = 1; i + 1 < polygon.size(); ++i)
        twiceArea += la::dot(la::cross(polygon[i] - polygon.front(), polygon[i + 1] - polygon.front()), a.normal);
    return std::abs(twiceArea) > epsilon * std::max(a.scale, b.scale);
}

struct Interval {
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    int onPlane = 0;
};

Interval planeInterval(const Facet& facet, const Facet& plane, const Point& origin, const Point& axis, double epsilon) {
    Interval result;
    std::array<double, 3> distances{};
    auto include = [&](const Point& p) {
        const auto t = la::dot(p - origin, axis);
        result.low = std::min(result.low, t);
        result.high = std::max(result.high, t);
    };
    for (int i = 0; i < 3; ++i) {
        const auto distance = la::dot(facet.points[i] - plane.points.front(), plane.normal);
        if (std::abs(distance) <= epsilon) {
            ++result.onPlane;
            include(facet.points[i]);
        } else {
            distances[i] = distance;
        }
    }
    for (int i = 0; i < 3; ++i) {
        const int next = (i + 1) % 3;
        const auto a = distances[i], b = distances[next];
        if ((a < 0 && b > 0) || (a > 0 && b < 0))
            include(facet.points[i] + (facet.points[next] - facet.points[i]) * (a / (a - b)));
    }
    return result;
}

bool facesIntersect(const Facet& a, const Facet& b) {
    // Distances are evaluated in a local frame in double precision.
    constexpr double rounding = 128 * std::numeric_limits<double>::epsilon();
    const double epsilon = rounding * std::max(a.scale, b.scale);
    const auto line = la::cross(a.normal, b.normal);
    const auto length = la::length(line);
    if (length <= rounding) {
        if (std::abs(la::dot(b.points[0] - a.points[0], a.normal)) > epsilon)
            return false;
        return overlapsInPlane(a, b, epsilon);
    }
    const auto axis = line / length;
    const auto x = planeInterval(a, b, a.points[0], axis, epsilon);
    const auto y = planeInterval(b, a, a.points[0], axis, epsilon);
    if (x.onPlane == 2 && y.onPlane == 2)
        return false; // Edge-to-edge contact has no overlapping interior.
    return std::min(x.high, y.high) - std::max(x.low, y.low) > epsilon;
}

void checkIntersections(std::span<const Facet> triangles, SolidValidation& validation) {
    std::vector<int> indices(triangles.size());
    std::iota(indices.begin(), indices.end(), 0);
    const BoundingVolumeHierarchy<int> tree(indices.begin(), indices.end(), [&triangles](int i) {
        return triangles[i].box;
    });
    std::set<std::pair<int, int>> found;
    for (int i : indices) {
        if (triangles[i].normal == Point{})
            continue;
        tree.visitOverlaps(triangles[i].box, [&](int other) {
            if (other <= i || triangles[other].normal == Point{})
                return;
            const auto& a = triangles[i];
            const auto& b = triangles[other];
            if (facesIntersect(a, b) && found.emplace(std::minmax(a.face, b.face)).second)
                validation.issues.push_back({SolidIssueCode::self_intersection, a.face, b.face,
                                             "faces cross or overlap"});
        });
    }
}

double solidAngle(const Facet& facet, const Point& reference) {
    const auto a = facet.points[0] - reference, b = facet.points[1] - reference, c = facet.points[2] - reference;
    const auto A = la::length(a), B = la::length(b), C = la::length(c);
    const auto denominator = A * B * C + la::dot(a, b) * C + la::dot(b, c) * A + la::dot(c, a) * B;
    return 2 * std::atan2(la::dot(a, la::cross(b, c)), denominator);
}

void orientShells(std::span<const Facet> triangles, detail::TopologyAnalysis& result) {
    std::vector<int> shellByFace(result.flip.size());
    std::vector<std::vector<const Facet*>> shells(result.components.size());
    std::vector<BoundingBox> bounds(shells.size());
    for (std::size_t i = 0; i < shells.size(); ++i)
        for (int face : result.components[i])
            shellByFace[face] = static_cast<int>(i);
    for (const auto& triangle : triangles) {
        const int shell = shellByFace[triangle.face];
        shells[shell].push_back(&triangle);
        bounds[shell] |= triangle.box;
    }
    auto oriented = [&](const Facet& facet, double value) { return result.flip[facet.face] ? -value : value; };
    for (std::size_t i = 0; i < shells.size(); ++i) {
        if (shells[i].empty())
            continue;
        const Facet& face = *shells[i].front();
        const auto reference = face.points.front();
        double volume = 0;
        for (const auto* triangle : shells[i])
            volume += oriented(*triangle, determinant(*triangle, reference));
        if (volume == 0) {
            result.validation.issues.push_back({SolidIssueCode::degenerate_face, face.face, -1,
                                                "closed shell encloses zero volume"});
            continue;
        }

        const auto query = (face.points[0] + face.points[1] + face.points[2]) / 3.0;
        int containing = 0;
        for (std::size_t other = 0; other < shells.size(); ++other) {
            if (i == other || !bounds[other].contains(bounds[i].min) || !bounds[other].contains(bounds[i].max))
                continue;
            double angle = 0;
            for (const auto* triangle : shells[other])
                angle += oriented(*triangle, solidAngle(*triangle, query));
            if (std::abs(angle) > 2 * std::numbers::pi)
                ++containing;
        }
        const bool positive = containing % 2 == 0;
        if ((volume > 0) != positive) {
            if (std::ranges::none_of(result.components[i], [&](int index) { return result.flip[index]; }))
                result.validation.issues.push_back({SolidIssueCode::inverted_shell, face.face, -1,
                                                    "shell orientation disagrees with its containment depth"});
            for (int index : result.components[i])
                result.flip[index] = !result.flip[index];
        }
    }
}

template <typename Mesh>
detail::TopologyAnalysis analyze(const Mesh& mesh) {
    auto result = topologyOf(mesh);
    if (std::ranges::any_of(result.validation.issues, [](const auto& issue) {
            return issue.code == SolidIssueCode::invalid_geometry;
        }))
        return result;

    std::vector<Facet> triangles;
    try {
        triangles = facets(mesh);
    } catch (const detail::FaceGeometryError& error) {
        result.validation.issues.push_back({error.code, error.face, -1, error.what()});
        return result;
    } catch (const std::invalid_argument& error) {
        result.validation.issues.push_back({SolidIssueCode::invalid_geometry, -1, -1, error.what()});
        return result;
    }
    for (const auto& triangle : triangles)
        if (triangle.normal == Point{})
            result.validation.issues.push_back({SolidIssueCode::degenerate_face, triangle.face, -1,
                                                "face contains a zero-area triangle"});
    checkIntersections(triangles, result.validation);
    if (std::ranges::all_of(result.validation.issues, [](const auto& issue) {
            return issue.code == SolidIssueCode::inconsistent_winding;
        }))
        orientShells(triangles, result);
    return result;
}

template <typename Mesh>
double volume(const Mesh& mesh) {
    if constexpr (std::is_same_v<Mesh, TriangleMesh>) {
        // Reject invalid indices before obtaining triangle position references.
        const auto* triangles = mesh.indices();
        for (int i = 0; i < mesh.numTriangles(); ++i)
            for (int j = 0; j < 3; ++j)
                checkVertex(mesh.positions(), triangles[i][j], mesh.numVertices());
    }
    const auto triangles = facets(mesh);
    if (triangles.empty())
        return 0;
    const auto reference = triangles.front().points.front();
    double sum = 0;
    for (const auto& triangle : triangles)
        sum += determinant(triangle, reference);
    return sum / 6;
}

} // namespace

detail::TopologyAnalysis detail::analyzeTopology(const PolygonMesh& mesh) { return topologyOf(mesh); }
detail::TopologyAnalysis detail::analyzeTopology(const TriangleMesh& mesh) { return topologyOf(mesh); }
detail::TopologyAnalysis detail::analyzeSolid(const PolygonMesh& mesh) { return analyze(mesh); }
detail::TopologyAnalysis detail::analyzeSolid(const TriangleMesh& mesh) { return analyze(mesh); }

SolidValidation PolygonMesh::validateSolid() const { return analyze(*this).validation; }
SolidValidation TriangleMesh::validateSolid() const { return analyze(*this).validation; }
double PolygonMesh::signedVolume() const { return volume(*this); }
double TriangleMesh::signedVolume() const { return volume(*this); }

} // namespace hotfish::geom
