// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "geometry_edit_internal.hpp"

#include <manifold/common.h>

#include <map>
#include <numeric>
#include <unordered_set>

namespace hotfish::geom {
namespace {
using Point = manifold::vec3;
namespace la = manifold::la;

Point toPoint(const Vec3f& point) { return {point.x, point.y, point.z}; }

Vec3f toPosition(const Point& point) {
    constexpr double limit = std::numeric_limits<float>::max();
    if (std::max({std::abs(point.x), std::abs(point.y), std::abs(point.z)}) > limit ||
        !std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
        throw std::invalid_argument("mesh position exceeds the finite float32 range");
    return {static_cast<float>(point.x), static_cast<float>(point.y), static_cast<float>(point.z)};
}

Vec3f unit(Point point) {
    const auto length = la::length(point);
    return length > 0 && std::isfinite(length) ? toPosition(point / length) : Vec3f{};
}

std::vector<int> sequence(int size) {
    std::vector<int> result(size);
    std::iota(result.begin(), result.end(), 0);
    return result;
}

int topologyVertex(const TriangleMesh& mesh, int vertex) {
    const auto* labels = mesh.vertices.data<int>("topology_vertex");
    return labels ? labels[vertex] : vertex;
}

template <typename T>
void assignAttribute(DynamicAttributeSet& attributes, std::string_view name, std::span<const T> values) {
    if (attributes.hasProperty(name) && !attributes.attributeIsType<T>(name))
        attributes.deleteProperty(name);
    auto target = attributes.hasProperty(name) ? attributes.property<T>(name) : attributes.addProperty<T>(name);
    std::ranges::copy(values, target.begin());
}

void flipDirections(DynamicAttributeSet& attributes, int first, int end) {
    if (auto* normals = attributes.data<Vec3f>("normal"))
        for (int i = first; i < end; ++i)
            normals[i] = -normals[i];
    if (auto* tangents = attributes.data<Vec4f>("tangent"))
        for (int i = first; i < end; ++i)
            tangents[i].w = -tangents[i].w;
}

void flipDirections(DynamicAttributeSet& attributes) { flipDirections(attributes, 0, attributes.size()); }

void applyDirections(DynamicAttributeSet& attributes, const la::mat<double, 3, 3>& linear,
                     const la::mat<double, 3, 3>& normalMatrix, bool mirrored) {
    if (auto* normals = attributes.data<Vec3f>("normal"))
        for (int i = 0; i < attributes.size(); ++i)
            normals[i] = unit(normalMatrix * toPoint(normals[i]));
    auto tangent = [&](Vec3f previous, int i) {
        auto t = linear * toPoint(previous);
        if (const auto* normals = attributes.data<Vec3f>("normal")) {
            const auto n = toPoint(normals[i]);
            t -= la::dot(t, n) * n;
        }
        return unit(t);
    };
    if (auto* tangents = attributes.data<Vec3f>("tangent"))
        for (int i = 0; i < attributes.size(); ++i)
            tangents[i] = tangent(tangents[i], i);
    if (auto* tangents = attributes.data<Vec4f>("tangent"))
        for (int i = 0; i < attributes.size(); ++i) {
            const auto& t = tangents[i];
            const auto xyz = tangent({t.x, t.y, t.z}, i);
            tangents[i] = {xyz.x, xyz.y, xyz.z, mirrored ? -t.w : t.w};
        }
    if (auto* bitangents = attributes.data<Vec3f>("bitangent"))
        for (int i = 0; i < attributes.size(); ++i)
            bitangents[i] = unit(linear * toPoint(bitangents[i]));
}

enum class CornerTransfer { none, directions, all };

// Select faces and transfer all their attributes by the original index mapping.
PolygonMesh selectPolygons(const PolygonMesh& source, std::span<const int> faces, bool includeLooseVertices,
                           const std::vector<bool>& flip = {}, std::span<const int> welded = {},
                           CornerTransfer transfer = CornerTransfer::none) {
    PolygonMeshData data;
    std::vector<int> vertexMap(source.numVertices(), -1);
    std::vector<int> vertices, loops, corners, edgeOfCorner, indices;
    const auto* cornerVertex = source.c2v();
    const auto newVertex = [&](int v) {
        const int root = welded.empty() ? v : welded[v];
        if (vertexMap[root] < 0) {
            vertexMap[root] = static_cast<int>(vertices.size());
            vertices.push_back(root);
        }
        return vertexMap[root];
    };
    if (includeLooseVertices)
        for (int i = 0; i < source.numVertices(); ++i)
            newVertex(i);
    for (int face : faces) {
        const bool reversed = !flip.empty() && flip[face];
        for (int loop = source.p2l_ofs[face]; loop < source.p2l_ofs[face + 1]; ++loop) {
            loops.push_back(loop);
            const int first = source.l2c_ofs[loop], end = source.l2c_ofs[loop + 1];
            std::unordered_set<int> used;
            for (int i = first; i < end; ++i) {
                const int corner = reversed ? end - 1 - (i - first) : i;
                corners.push_back(corner);
                edgeOfCorner.push_back(source.c2e[reversed ? source.c_prev[corner] : corner]);
                const int v = newVertex(cornerVertex[corner]);
                if (!welded.empty() && !used.insert(v).second)
                    throw std::invalid_argument("weld would collapse a polygon loop");
                indices.push_back(v);
            }
            data.l2c_ofs.push_back(static_cast<int>(corners.size()));
        }
        data.p2l_ofs.push_back(static_cast<int>(loops.size()));
    }
    data.vertices = source.vertices.select(vertices);
    data.loops = source.loops.select(loops);
    data.polygons = source.polygons.select(faces);
    data.corners = source.corners.select(corners);
    if (transfer != CornerTransfer::none) {
        std::vector<int> sourceRows;
        sourceRows.reserve(corners.size());
        for (int corner : corners)
            sourceRows.push_back(cornerVertex[corner]);
        for (const auto& name : source.vertices.attributes()) {
            const bool direction = name == "normal" || name == "tangent" || name == "bitangent";
            if (!data.corners.hasProperty(name) && name != "position" &&
                (transfer == CornerTransfer::all || direction))
                data.corners.copyAttribute(name, source.vertices, sourceRows);
        }
    }
    std::ranges::copy(indices, data.corners.data<int>("vertex"));
    PolygonMesh result(std::move(data));
    std::vector<int> edges;
    edges.reserve(result.numEdges());
    for (auto corner : result.e2c_first)
        edges.push_back(edgeOfCorner[corner]);
    result.edges = source.edges.select(edges);
    return result;
}

TriangleMesh selectTriangles(const TriangleMesh& source, std::span<const int> triangles) {
    std::vector<int> vertices, vertexMap(source.numVertices(), -1);
    std::vector<Vec3i> faces;
    faces.reserve(triangles.size());
    for (int triangle : triangles) {
        Vec3i face;
        for (int i = 0; i < 3; ++i) {
            const int vertex = source.indices()[triangle][i];
            if (vertexMap[vertex] < 0) {
                vertexMap[vertex] = static_cast<int>(vertices.size());
                vertices.push_back(vertex);
            }
            face[i] = vertexMap[vertex];
        }
        faces.push_back(face);
    }
    TriangleMesh result;
    result.vertices = source.vertices.select(vertices);
    result.triangles = source.triangles.select(triangles);
    std::ranges::copy(faces, result.indices());
    return result;
}

PolygonMesh reverseWinding(const PolygonMesh& mesh) {
    return selectPolygons(mesh, sequence(mesh.numPolygons()), true, std::vector<bool>(mesh.numPolygons(), true));
}

void reverseTriangle(TriangleMesh& mesh, int face) {
    auto& indices = mesh.indices()[face];
    std::swap(indices[1], indices[2]);
    if (auto* corners = mesh.triangles.data<Vec3i>("cornerIndices"))
        std::swap(corners[face][1], corners[face][2]);
}

TriangleMesh reverseWinding(const TriangleMesh& mesh) {
    TriangleMesh result(mesh);
    for (int i = 0; i < result.numTriangles(); ++i)
        reverseTriangle(result, i);
    return result;
}

template <typename Mesh, typename Function>
void eachDomain(Mesh& mesh, Function visit) {
    visit(mesh.vertices);
    if constexpr (std::is_same_v<Mesh, TriangleMesh>) {
        visit(mesh.triangles);
    } else {
        visit(mesh.corners);
        visit(mesh.edges);
        visit(mesh.loops);
        visit(mesh.polygons);
    }
}

template <typename Mesh>
Mesh transform(const Mesh& mesh, const Mat4f& matrix) {
    for (int column = 0; column < 4; ++column)
        for (int row = 0; row < 4; ++row)
            if (!std::isfinite(matrix[column][row]))
                throw std::invalid_argument("mesh transform must be finite");
    if (matrix[0][3] != 0 || matrix[1][3] != 0 || matrix[2][3] != 0 || matrix[3][3] != 1)
        throw std::invalid_argument("mesh transform must be affine");
    auto column = [&matrix](int i) { return Point{matrix[i].x, matrix[i].y, matrix[i].z}; };
    const la::mat<double, 3, 3> linear{column(0), column(1), column(2)};
    const auto determinant = la::determinant(linear);
    if (determinant == 0)
        throw std::invalid_argument("mesh transform must be invertible");

    const auto normalMatrix = la::transpose(la::inverse(linear));
    const bool mirrored = determinant < 0;
    auto result = mirrored ? reverseWinding(mesh) : Mesh(mesh);
    for (int i = 0; i < result.numVertices(); ++i)
        result.positions()[i] = toPosition(linear * toPoint(result.positions()[i]) + column(3));
    eachDomain(result, [&](auto& domain) { applyDirections(domain, linear, normalMatrix, mirrored); });
    return result;
}

template <typename Mesh>
Mesh flipped(const Mesh& mesh) {
    auto result = reverseWinding(mesh);
    eachDomain(result, [](auto& domain) { flipDirections(domain); });
    return result;
}

std::vector<int> weldRepresentatives(std::span<const Vec3f> points, double tolerance) {
    if (tolerance < 0 || !std::isfinite(tolerance))
        throw std::invalid_argument("weld tolerance must be finite and nonnegative");
    // No distinct float32 values can be this close.
    if (tolerance < std::numeric_limits<float>::denorm_min())
        tolerance = 0;
    std::vector<int> representatives;
    representatives.reserve(points.size());
    using Cell = std::array<double, 3>;
    std::map<Cell, std::vector<int>> grid;
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        const auto p = toPoint(points[i]);
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("mesh positions must be finite");
        Cell cell{p.x, p.y, p.z};
        int representative = i;
        if (tolerance == 0) {
            auto& bucket = grid[cell];
            if (bucket.empty())
                bucket.push_back(i);
            representative = bucket.front();
        } else {
            for (auto& coordinate : cell)
                coordinate = std::floor(coordinate / tolerance);
            for (int z = -1; z <= 1; ++z)
                for (int y = -1; y <= 1; ++y)
                    for (int x = -1; x <= 1; ++x) {
                        auto found = grid.find({cell[0] + x, cell[1] + y, cell[2] + z});
                        if (found == grid.end())
                            continue;
                        for (int candidate : found->second)
                            if (candidate < representative && la::length(p - toPoint(points[candidate])) <= tolerance)
                                representative = candidate;
                    }
            if (representative == i)
                grid[cell].push_back(i);
        }
        representatives.push_back(representative);
    }
    return representatives;
}

template <typename Mesh>
void validateWeld(const Mesh& mesh) {
    const auto topology = detail::analyzeTopology(mesh);
    for (const auto& issue : topology.validation.issues)
        if (issue.code != SolidIssueCode::boundary_edge && issue.code != SolidIssueCode::inconsistent_winding)
            throw std::invalid_argument("weld would produce invalid topology: " + issue.message);
}

template <typename Mesh>
void requireOrientable(const Mesh& mesh, detail::TopologyAnalysis& analysis) {
    analysis = detail::analyzeSolid(mesh);
    for (const auto& issue : analysis.validation.issues) {
        if (issue.code != SolidIssueCode::inconsistent_winding && issue.code != SolidIssueCode::inverted_shell)
            throw std::invalid_argument("cannot orient solid: " + issue.message);
    }
}

template <typename Mesh>
BoundingBox bounds(const Mesh& mesh) noexcept {
    BoundingBox box;
    for (int i = 0; i < mesh.numVertices(); ++i)
        box.extend(mesh.positions()[i]);
    return box;
}

} // namespace

Mat4f detail::meshRotation(const Vec3f& axis, float radians) {
    const auto length = la::length(toPoint(axis));
    if (!(length > 0) || !std::isfinite(length) || !std::isfinite(radians))
        throw std::invalid_argument("rotation requires a nonzero finite axis and a finite angle");
    const auto u = toPoint(axis) / length;
    return linalg::rotationFromAxisAngle(static_cast<float>(u.x), static_cast<float>(u.y),
                                         static_cast<float>(u.z), radians);
}

PolygonMesh detail::transformMesh(const PolygonMesh& mesh, const Mat4f& matrix) { return transform(mesh, matrix); }
TriangleMesh detail::transformMesh(const TriangleMesh& mesh, const Mat4f& matrix) { return transform(mesh, matrix); }
PolygonMesh detail::flipMesh(const PolygonMesh& mesh) { return flipped(mesh); }
TriangleMesh detail::flipMesh(const TriangleMesh& mesh) { return flipped(mesh); }

PolygonMesh detail::orientMesh(const PolygonMesh& mesh) {
    TopologyAnalysis analysis;
    requireOrientable(mesh, analysis);
    if (std::ranges::none_of(analysis.flip, std::identity{}))
        return mesh;
    if (std::ranges::all_of(analysis.flip, std::identity{}))
        return flipped(mesh);

    auto result = selectPolygons(mesh, sequence(mesh.numPolygons()), true, analysis.flip, {}, CornerTransfer::directions);
    for (const auto name : {"normal", "tangent", "bitangent"}) {
        result.vertices.deleteProperty(name);
        result.edges.deleteProperty(name);
    }
    for (int face = 0; face < result.numPolygons(); ++face) {
        if (!analysis.flip[face])
            continue;
        const int firstLoop = result.p2l_ofs[face], endLoop = result.p2l_ofs[face + 1];
        flipDirections(result.polygons, face, face + 1);
        flipDirections(result.loops, firstLoop, endLoop);
        flipDirections(result.corners, result.l2c_ofs[firstLoop], result.l2c_ofs[endLoop]);
    }
    return result;
}

TriangleMesh detail::orientMesh(const TriangleMesh& mesh) {
    TopologyAnalysis analysis;
    requireOrientable(mesh, analysis);
    if (std::ranges::none_of(analysis.flip, std::identity{}))
        return mesh;
    if (std::ranges::all_of(analysis.flip, std::identity{}))
        return flipped(mesh);

    // A render vertex shared by flipped and unchanged triangles needs two
    // attribute rows, but both rows keep the same topological label.
    TriangleMesh result(mesh);
    std::vector<int> rows = sequence(mesh.numVertices());
    std::vector<int> direction(rows.size(), -1), alternate(rows.size(), -1);
    for (int face = 0; face < mesh.numTriangles(); ++face) {
        auto& triangle = result.indices()[face];
        const int desired = analysis.flip[face];
        for (int i = 0; i < 3; ++i) {
            const int v = triangle[i];
            if (direction[v] == -1)
                direction[v] = desired;
            if (direction[v] != desired) {
                if (alternate[v] == -1) {
                    alternate[v] = static_cast<int>(rows.size());
                    rows.push_back(v);
                    direction.push_back(desired);
                }
                triangle[i] = alternate[v];
            }
        }
        if (desired) {
            reverseTriangle(result, face);
            flipDirections(result.triangles, face, face + 1);
        }
    }
    result.vertices = mesh.vertices.select(rows);
    if (rows.size() != static_cast<std::size_t>(mesh.numVertices())) {
        std::vector<int> labels;
        labels.reserve(rows.size());
        for (int v : rows)
            labels.push_back(topologyVertex(mesh, v));
        assignAttribute<int>(result.vertices, "topology_vertex", labels);
    }
    for (int i = 0; i < result.numVertices(); ++i)
        if (direction[i] == 1)
            flipDirections(result.vertices, i, i + 1);
    return result;
}

PolygonMesh detail::weldMesh(const PolygonMesh& mesh, double tolerance) {
    const auto vertices = weldRepresentatives({mesh.positions(), static_cast<std::size_t>(mesh.numVertices())}, tolerance);
    if (vertices == sequence(mesh.numVertices()))
        return mesh;
    auto result = selectPolygons(mesh, sequence(mesh.numPolygons()), true, {}, vertices, CornerTransfer::all);
    validateWeld(result);
    const auto* v = result.c2v();
    const auto* p = result.positions();
    for (const auto& triangle : triangulateSolidSurface(result).triangles) {
        const auto a = toPoint(p[v[triangle[0]]]), b = toPoint(p[v[triangle[1]]]), c = toPoint(p[v[triangle[2]]]);
        if (la::cross(b - a, c - a) == Point{})
            throw std::invalid_argument("weld would produce a zero-area face");
    }
    return result;
}

TriangleMesh detail::weldMesh(const TriangleMesh& mesh, double tolerance) {
    const auto vertices = weldRepresentatives({mesh.positions(), static_cast<std::size_t>(mesh.numVertices())}, tolerance);
    TriangleMesh result(mesh);
    for (int i = 0; i < result.numVertices(); ++i)
        result.positions()[i] = mesh.positions()[vertices[i]];
    assignAttribute<int>(result.vertices, "topology_vertex", vertices);
    validateWeld(result);
    for (int i = 0; i < result.numTriangles(); ++i) {
        const auto triangle = result.triangle(i);
        const auto a = toPoint(triangle.v0()), b = toPoint(triangle.v1()), c = toPoint(triangle.v2());
        if (la::cross(b - a, c - a) == Point{})
            throw std::invalid_argument("weld would produce a zero-area triangle");
    }
    return result;
}

PolygonMesh detail::recomputeMeshNormals(const PolygonMesh& mesh) {
    PolygonMesh result(mesh);
    result.vertices.deleteProperty("normal");
    result.corners.deleteProperty("normal");
    result.polygons.deleteProperty("normal");
    const auto faces = result.calculatePolygonNormals();
    const auto vertices = result.calculateVertexNormals();
    const auto corners = result.calculateCornerNormals();
    assignAttribute<Vec3f>(result.vertices, "normal", vertices);
    assignAttribute<Vec3f>(result.corners, "normal", corners);
    assignAttribute<Vec3f>(result.polygons, "normal", faces);
    return result;
}

TriangleMesh detail::recomputeMeshNormals(const TriangleMesh& mesh) {
    TriangleMesh result(mesh);
    std::vector<Point> sums(mesh.numVertices());
    std::vector<Vec3f> faces, vertices;
    faces.reserve(mesh.numTriangles());
    vertices.reserve(mesh.numVertices());
    for (int i = 0; i < mesh.numTriangles(); ++i) {
        const auto face = mesh.triangle(i);
        const auto n = la::cross(toPoint(face.v1()) - toPoint(face.v0()), toPoint(face.v2()) - toPoint(face.v0()));
        faces.push_back(unit(n));
        for (int j = 0; j < 3; ++j)
            sums[mesh.indices()[i][j]] += n;
    }
    for (const auto& sum : sums)
        vertices.push_back(unit(sum));
    assignAttribute<Vec3f>(result.vertices, "normal", vertices);
    assignAttribute<Vec3f>(result.triangles, "normal", faces);
    return result;
}

BoundingBox PolygonMesh::bounds() const noexcept { return geom::bounds(*this); }
BoundingBox TriangleMesh::bounds() const noexcept { return geom::bounds(*this); }

std::vector<PolygonMesh> PolygonMesh::connectedComponents() const {
    std::vector<PolygonMesh> result;
    const auto topology = detail::analyzeTopology(*this);
    for (const auto& issue : topology.validation.issues)
        if (issue.code == SolidIssueCode::invalid_geometry)
            throw std::invalid_argument(issue.message);
    for (const auto& faces : topology.components)
        result.push_back(selectPolygons(*this, faces, false));
    return result;
}

std::vector<TriangleMesh> TriangleMesh::connectedComponents() const {
    std::vector<TriangleMesh> result;
    const auto topology = detail::analyzeTopology(*this);
    for (const auto& issue : topology.validation.issues)
        if (issue.code == SolidIssueCode::invalid_geometry)
            throw std::invalid_argument(issue.message);
    for (const auto& faces : topology.components)
        result.push_back(selectTriangles(*this, faces));
    return result;
}

} // namespace hotfish::geom
