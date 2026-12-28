// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/geometry.hpp>
#include "geometry_edit_internal.hpp"
#include <manifold/manifold.h>
#include <manifold/polygon.h>

#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <unordered_set>

namespace hotfish::geom {
namespace {

using MeshGL = manifold::MeshGL64;
using Index = std::uint64_t;
using Face = std::array<int, 3>;
using Point = manifold::vec3;
namespace la = manifold::la;

constexpr int normalProperty = 0;  // Manifold's property indices exclude the three position channels.
constexpr int normalOffset = 3 + normalProperty;
constexpr int uvOffset = normalOffset + 3;
constexpr int propertyCount = uvOffset + 2;

int checkedCount(std::size_t size) {
    if (size > std::numeric_limits<int>::max())
        throw std::length_error("mesh exceeds the supported index range");
    return static_cast<int>(size);
}

bool finite(const Vec3f& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

bool samePosition(const Vec3f& a, const Vec3f& b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

Point point(const Vec3f& p) { return {p.x, p.y, p.z}; }

Vec3f position(const Point& p) {
    return {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
}

Vec3f normal(const Point& p) {
    const auto length = la::length(p);
    return length > 0 && std::isfinite(length) ? position(p / length) : Vec3f{};
}

void checkPositions(std::span<const Vec3f> positions) {
    if (std::ranges::any_of(positions, [](const auto& p) { return !finite(p); }))
        throw std::invalid_argument("mesh positions must be finite");
}

void checkIndex(int v, int count) {
    if (v < 0 || v >= count)
        throw std::invalid_argument("mesh vertex index is out of range");
}

bool validOffsets(const std::vector<int>& offsets, int count, int elements, int minimum) {
    if (offsets.size() != static_cast<std::size_t>(count) + 1 || offsets.front() != 0 || offsets.back() != elements)
        return false;
    for (int i = 0; i < count; ++i)
        if (offsets[i + 1] < offsets[i] || offsets[i + 1] - offsets[i] < minimum)
            return false;
    return true;
}

void checkPolygonStorage(const PolygonMesh& mesh) {
    if (!validOffsets(mesh.p2l_ofs, mesh.numPolygons(), mesh.numLoops(), 1) ||
        !validOffsets(mesh.l2c_ofs, mesh.numLoops(), mesh.numCorners(), 3))
        throw std::invalid_argument("invalid polygon or loop offsets");
    checkPositions({mesh.positions(), static_cast<std::size_t>(mesh.numVertices())});
    for (int loop = 0; loop < mesh.numLoops(); ++loop) {
        std::unordered_set<int> vertices;
        for (int corner = mesh.l2c_ofs[loop]; corner < mesh.l2c_ofs[loop + 1]; ++corner) {
            const int v = mesh.c2v()[corner];
            checkIndex(v, mesh.numVertices());
            if (!vertices.insert(v).second)
                throw std::invalid_argument("a polygon loop repeats a vertex");
        }
    }
}

class Components {
    std::vector<int> parents;

public:
    explicit Components(int size) : parents(size) { std::iota(parents.begin(), parents.end(), 0); }

    int root(int i) {
        while (i != parents[i])
            i = parents[i] = parents[parents[i]];
        return i;
    }

    void link(int a, int b) { parents[root(a)] = root(b); }
};

void checkPolygonFans(const PolygonMesh& mesh) {
    Components fans(mesh.numCorners());
    for (int corner = 0; corner < mesh.numCorners(); ++corner) {
        const int opposite = mesh.c_opp[corner];
        if (opposite != PolygonMeshData::INVALID)
            fans.link(corner, mesh.c_next[opposite]);
    }
    std::vector<int> roots(mesh.numVertices(), PolygonMeshData::INVALID);
    for (int corner = 0; corner < mesh.numCorners(); ++corner) {
        auto& root = roots[mesh.c2v()[corner]];
        const int component = fans.root(corner);
        if (root != PolygonMeshData::INVALID && root != component)
            throw std::invalid_argument("a mesh vertex has multiple disconnected face fans");
        root = component;
    }
}

// Validate oriented edge incidence and the single fan at each vertex.
void checkTopology(std::span<const Face> triangles, bool closed) {
    struct EdgeUse { int first; int second; };
    std::map<std::pair<int, int>, EdgeUse> edges;
    Components fans(checkedCount(triangles.size() * 3));
    for (int i = 0; i < static_cast<int>(triangles.size()); ++i) {
        const auto& triangle = triangles[i];
        for (int j = 0; j < 3; ++j) {
            const int next = (j + 1) % 3;
            const int a = triangle[j], b = triangle[next];
            if (a == b)
                throw std::invalid_argument("a triangle repeats a topological vertex");
            const int first = 3 * i + j, second = 3 * i + next;
            auto [it, inserted] = edges.try_emplace(std::minmax(a, b), EdgeUse{first, second});
            if (inserted)
                continue;
            auto& use = it->second;
            if (use.first < 0 || triangles[use.first / 3][use.first % 3] == a)
                throw std::invalid_argument("mesh has a non-manifold or inconsistently oriented edge");
            fans.link(first, use.second);
            fans.link(second, use.first);
            use.first = -1;
        }
    }

    if (closed && std::ranges::any_of(edges, [](const auto& entry) { return entry.second.first >= 0; }))
        throw std::invalid_argument("solid Boolean requires a closed mesh");

    std::map<int, int> vertices;
    for (int i = 0; i < static_cast<int>(triangles.size()); ++i) {
        for (int j = 0; j < 3; ++j) {
            const int root = fans.root(3 * i + j);
            auto [it, inserted] = vertices.try_emplace(triangles[i][j], root);
            if (!inserted && it->second != root)
                throw std::invalid_argument("a mesh vertex has multiple disconnected face fans");
        }
    }
}

struct SourceTriangle {
    int face;
    std::array<Vec3f, 3> positions;
    std::array<Vec3f, 3> normals;
    std::array<Vec2f, 3> texcoords;
};

struct Source {
    const DynamicAttributeSet* faces;
    bool hasUV;
    std::vector<SourceTriangle> triangles;
};

struct Packed {
    MeshGL mesh;
    Source source;
};

class MeshPacker {
    using Properties = std::array<double, propertyCount>;
    MeshGL mesh;
    std::map<std::pair<int, Properties>, Index> vertices;
    std::map<int, Index> topology;
    std::vector<Face> faces;
    std::vector<SourceTriangle> source;
    bool hasUV;

public:
    explicit MeshPacker(bool hasUV) : hasUV(hasUV) { mesh.numProp = propertyCount; }

    void add(const Face& topologyVertices, const std::array<Vec3f, 3>& positions,
             std::array<Vec3f, 3> normals, const std::array<Vec2f, 3>& uv, int face) {
        const Point a = point(positions[0]), b = point(positions[1]), c = point(positions[2]);
        const auto faceNormal = normal(la::cross(b - a, c - a));
        if (faceNormal.x == 0 && faceNormal.y == 0 && faceNormal.z == 0)
            throw std::invalid_argument("mesh has a zero-area triangle");
        for (int j = 0; j < 3; ++j) {
            const auto& p = positions[j];
            Vec3f& n = normals[j];
            if (n.x == 0 && n.y == 0 && n.z == 0)
                n = faceNormal;
            const Properties properties{p.x, p.y, p.z, n.x, n.y, n.z, uv[j].x, uv[j].y};
            if (std::ranges::any_of(properties, [](double value) { return !std::isfinite(value); }))
                throw std::invalid_argument("mesh attributes must be finite");
            const int label = topologyVertices[j];
            const Index next = mesh.NumVert();
            auto [vertex, inserted] = vertices.try_emplace({label, properties}, next);
            if (inserted) {
                mesh.vertProperties.insert(mesh.vertProperties.end(), properties.begin(), properties.end());
                auto [root, newTopology] = topology.try_emplace(label, next);
                if (!newTopology) {
                    auto q = mesh.GetVertPos(root->second);
                    if (p.x != q.x || p.y != q.y || p.z != q.z)
                        throw std::invalid_argument("vertices sharing a topology label must have identical positions");
                    mesh.mergeFromVert.push_back(next);
                    mesh.mergeToVert.push_back(root->second);
                }
            }
            mesh.triVerts.push_back(vertex->second);
        }
        mesh.faceID.push_back(source.size());
        source.push_back({face, positions, normals, uv});
        faces.push_back(topologyVertices);
    }

    Packed finish(const DynamicAttributeSet& attributes, bool solid) {
        if (solid) {
            checkTopology(faces, true);
            if (!source.empty()) {
                const auto reference = point(source.front().positions.front());
                double signedVolume = 0;
                for (const auto& triangle : source) {
                    const auto a = point(triangle.positions[0]) - reference;
                    const auto b = point(triangle.positions[1]) - reference;
                    const auto c = point(triangle.positions[2]) - reference;
                    signedVolume += la::dot(a, la::cross(b, c));
                }
                if (!(signedVolume > 0))
                    throw std::invalid_argument("solid mesh must enclose positive signed volume");
            }
        }
        return {std::move(mesh), {&attributes, hasUV, std::move(source)}};
    }
};

template <typename T>
const T* cornerAttribute(const PolygonMesh& mesh, std::string_view name, int corner) {
    if (const auto* value = mesh.corners.data<T>(name))
        return value + corner;
    if (const auto* value = mesh.vertices.data<T>(name))
        return value + mesh.c2v()[corner];
    return nullptr;
}

TriangulationMap triangulateSurface(const PolygonMesh& mesh) {
    TriangulationMap result;
    const auto* positions = mesh.positions();
    const auto* vertex = mesh.c2v();
    for (int face = 0; face < mesh.numPolygons(); ++face) {
        const int firstLoop = mesh.p2l_ofs[face], lastLoop = mesh.p2l_ofs[face + 1];
        const int first = mesh.l2c_ofs[firstLoop], outerEnd = mesh.l2c_ofs[firstLoop + 1];
        if (lastLoop == firstLoop + 1 && outerEnd == first + 3) {
            result.triangles.emplace_back(first, first + 1, first + 2);
            result.polyIndices.push_back(face);
            continue;
        }
        if (lastLoop == firstLoop + 1 && outerEnd == first + 4) {
            if (!detail::triangulateQuad(mesh, face, result))
                throw detail::FaceGeometryError(SolidIssueCode::degenerate_face, face,
                                                "quad has no consistently oriented triangulation");
            continue;
        }

        // The triangulation must retain every boundary corner, including
        // collinear ones shared with another face of the solid.
        const auto origin = point(positions[vertex[first]]);
        Point axis{};
        double extent = 0;
        for (int corner = first + 1; corner + 1 < outerEnd; ++corner) {
            const auto a = point(positions[vertex[corner]]) - origin;
            const auto b = point(positions[vertex[corner + 1]]) - origin;
            axis += la::cross(a, b);
            extent = std::max({extent, la::length(a), la::length(b)});
        }
        const double length = la::length(axis);
        if (!(length > 0))
            throw detail::FaceGeometryError(SolidIssueCode::degenerate_face, face, "polygon has a degenerate outer loop");
        axis /= length;
        const Point basis = std::abs(axis.x) < 0.9 ? Point{1, 0, 0} : Point{0, 1, 0};
        const auto u = la::normalize(la::cross(basis, axis));
        const auto v = la::cross(axis, u);
        manifold::PolygonsIdx contours;
        for (int loop = firstLoop; loop < lastLoop; ++loop) {
            auto& contour = contours.emplace_back();
            const int end = mesh.l2c_ofs[loop + 1];
            for (int corner = mesh.l2c_ofs[loop]; corner < end; ++corner) {
                const auto relative = point(positions[vertex[corner]]) - origin;
                if (std::abs(la::dot(relative, axis)) > 1e-6 * extent)
                    throw detail::FaceGeometryError(SolidIssueCode::invalid_geometry, face, "polygon is not planar");
                contour.push_back({{la::dot(relative, u) / extent, la::dot(relative, v) / extent}, corner});
            }
        }
        const auto triangles = manifold::TriangulateIdx(contours);
        const auto expected = mesh.l2c_ofs[lastLoop] - first + 2ll * (lastLoop - firstLoop - 1) - 2;
        if (triangles.size() != static_cast<std::size_t>(expected))
            throw detail::FaceGeometryError(SolidIssueCode::invalid_geometry, face, "polygon loops could not be triangulated");
        for (const auto& triangle : triangles) {
            result.triangles.emplace_back(triangle.x, triangle.y, triangle.z);
            result.polyIndices.push_back(face);
        }
    }
    return result;
}

Packed pack(const PolygonMesh& mesh, bool solid) {
    checkPolygonStorage(mesh);
    const bool hasUV =
        mesh.corners.attributeIsType<Vec2f>("texcoord") || mesh.vertices.attributeIsType<Vec2f>("texcoord");
    MeshPacker packer(hasUV);
    const auto triangulation = triangulateSurface(mesh);
    const auto* positions = mesh.positions();
    const auto* vertex = mesh.c2v();
    for (std::size_t i = 0; i < triangulation.triangles.size(); ++i) {
        const auto corners = triangulation.triangles[i];
        Face indices;
        std::array<Vec3f, 3> points;
        std::array<Vec3f, 3> normals{};
        std::array<Vec2f, 3> uv{};
        for (int j = 0; j < 3; ++j) {
            indices[j] = vertex[corners[j]];
            points[j] = positions[indices[j]];
            if (const auto* source = cornerAttribute<Vec3f>(mesh, "normal", corners[j]))
                normals[j] = *source;
            if (const auto* source = cornerAttribute<Vec2f>(mesh, "texcoord", corners[j]))
                uv[j] = *source;
        }
        packer.add(indices, points, normals, uv, triangulation.polyIndices[i]);
    }
    return packer.finish(mesh.polygons, solid);
}

Packed pack(const TriangleMesh& mesh, bool solid) {
    const auto* positions = mesh.positions();
    const auto* indices = mesh.indices();
    const auto* uv = mesh.vertices.data<Vec2f>("texcoord");
    const auto* normals = mesh.vertices.data<Vec3f>("normal");
    const auto* topology = mesh.vertices.data<int>("topology_vertex");
    checkPositions({positions, static_cast<std::size_t>(mesh.numVertices())});
    MeshPacker packer(uv != nullptr);
    for (int i = 0; i < mesh.numTriangles(); ++i) {
        Face labels;
        std::array<Vec3f, 3> points;
        std::array<Vec3f, 3> directions{};
        std::array<Vec2f, 3> texcoords{};
        for (int j = 0; j < 3; ++j) {
            const int v = indices[i][j];
            checkIndex(v, mesh.numVertices());
            labels[j] = topology ? topology[v] : v;
            if (labels[j] < 0)
                throw std::invalid_argument("topology labels must be nonnegative");
            points[j] = positions[v];
            if (uv)
                texcoords[j] = uv[v];
            if (normals)
                directions[j] = normals[v];
        }
        packer.add(labels, points, directions, texcoords, i);
    }
    return packer.finish(mesh.triangles, solid);
}

template <typename Mesh>
Packed packOperand(const Mesh& mesh, const char* name) {
    try {
        return pack(mesh, true);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::string(name) + " operand: " + error.what());
    }
}

manifold::Manifold solid(const MeshGL& mesh, const char* name) {
    manifold::Manifold result(mesh);
    if (const auto error = result.Status(); error != manifold::Manifold::Error::NoError)
        throw std::invalid_argument(std::string(name) + " operand is not a valid solid (Manifold status " +
                                    std::to_string(static_cast<int>(error)) + ")");
    return result;
}

manifold::Manifold combine(const manifold::Manifold& a, const manifold::Manifold& b, BooleanOp op) {
    switch (op) {
    case BooleanOp::unite: return a + b;
    case BooleanOp::intersection: return a ^ b;
    case BooleanOp::difference: return a - b;
    }
    throw std::invalid_argument("unknown mesh Boolean operation");
}

std::vector<int> topologyMapping(const MeshGL& mesh) {
    const int size = checkedCount(mesh.NumVert());
    Components components(size);
    for (std::size_t i = 0; i < mesh.mergeFromVert.size(); ++i)
        components.link(checkedCount(mesh.mergeFromVert[i]), checkedCount(mesh.mergeToVert[i]));
    std::vector<int> result(size);
    for (int i = 0; i < size; ++i)
        result[i] = components.root(i);
    return result;
}

Vec2f texcoord(const MeshGL& mesh, int entry) {
    const auto i = entry * mesh.numProp + uvOffset;
    return {static_cast<float>(mesh.vertProperties[i]), static_cast<float>(mesh.vertProperties[i + 1])};
}

Vec3f direction(const MeshGL& mesh, int entry) {
    const auto i = entry * mesh.numProp + normalOffset;
    return normal({mesh.vertProperties[i], mesh.vertProperties[i + 1], mesh.vertProperties[i + 2]});
}

void recoverProperties(MeshGL& mesh, Index vertex, const SourceTriangle& source, bool reverse) {
    const auto first = mesh.vertProperties.begin() + vertex * mesh.numProp + normalOffset;
    if (std::ranges::all_of(std::ranges::subrange(first, first + 5), [](double x) { return std::isfinite(x); }))
        return;

    // Coplanar operations can produce undefined interpolation weights in the
    // backend. Recover the affected attributes from the original triangle.
    const auto a = point(source.positions[0]);
    const auto ab = point(source.positions[1]) - a, ac = point(source.positions[2]) - a;
    const auto relative = mesh.GetVertPos(vertex) - a;
    const auto n = la::cross(ab, ac);
    const double denominator = la::dot(n, n);
    const double b = la::dot(la::cross(relative, ac), n) / denominator;
    const double c = la::dot(la::cross(ab, relative), n) / denominator;
    const auto weights = std::array{1 - b - c, b, c};
    std::array<double, 5> restored{};
    for (int i = 0; i < 3; ++i) {
        const auto& normal = source.normals[i];
        const auto& uv = source.texcoords[i];
        const double sign = reverse ? -1 : 1;
        const auto attributes = std::array{sign * normal.x, sign * normal.y, sign * normal.z,
                                           static_cast<double>(uv.x), static_cast<double>(uv.y)};
        for (int j = 0; j < 5; ++j)
            restored[j] += weights[i] * attributes[j];
    }
    for (int j = 0; j < 5; ++j)
        if (!std::isfinite(first[j]))
            first[j] = restored[j];
}

std::vector<FaceOrigin> provenance(MeshGL& mesh, const Source& a, const Source& b, Index firstID, BooleanOp op) {
    std::vector<FaceOrigin> result;
    result.reserve(mesh.NumTri());
    for (std::size_t i = 0; i < mesh.runOriginalID.size(); ++i) {
        const bool left = mesh.runOriginalID[i] == firstID;
        const auto& source = left ? a : b;
        const bool reverse = !left && op == BooleanOp::difference;
        for (auto triangle = mesh.runIndex[i] / 3; triangle < mesh.runIndex[i + 1] / 3; ++triangle) {
            const auto& face = source.triangles.at(mesh.faceID.at(triangle));
            for (int corner = 0; corner < 3; ++corner)
                recoverProperties(mesh, mesh.triVerts[3 * triangle + corner], face, reverse);
            result.push_back({left ? MeshOperand::left : MeshOperand::right, face.face, reverse});
        }
    }
    if (result.size() != mesh.NumTri())
        throw std::runtime_error("mesh Boolean returned incomplete face provenance");
    return result;
}

template <typename T>
void copyFaceAttribute(std::string_view name, const Source& a, const Source& b,
                       std::span<const FaceOrigin> origins, DynamicAttributeSet& target) {
    const auto* left = a.faces->data<T>(name);
    const auto* right = b.faces->data<T>(name);
    if (!left && !right)
        return;
    auto attribute = target.addProperty<T>(name);
    for (int i = 0; i < static_cast<int>(origins.size()); ++i) {
        const auto& origin = origins[i];
        const auto* values = origin.operand == MeshOperand::left ? left : right;
        if (values && origin.face >= 0)
            attribute[i] = values[origin.face];
    }
}

void copyFaceAttributes(const Source& a, const Source& b, std::span<const FaceOrigin> origins,
                        DynamicAttributeSet& target) {
    copyFaceAttribute<int>("material", a, b, origins, target);
    copyFaceAttribute<int>("material_id", a, b, origins, target);
    copyFaceAttribute<Boolean>("sharp", a, b, origins, target);
    copyFaceAttribute<Boolean>("cap", a, b, origins, target);
}

void checkOutput(const MeshGL& mesh, const std::vector<int>& topology) {
    std::vector<Face> faces(checkedCount(mesh.NumTri()));
    for (int i = 0; i < static_cast<int>(faces.size()); ++i) {
        const auto vertices = mesh.GetTriVerts(i);
        const auto a = point(position(mesh.GetVertPos(vertices[0])));
        const auto b = point(position(mesh.GetVertPos(vertices[1])));
        const auto c = point(position(mesh.GetVertPos(vertices[2])));
        if (la::length(la::cross(b - a, c - a)) == 0 ||
            !finite(position(a)) || !finite(position(b)) || !finite(position(c)))
            throw std::runtime_error("mesh Boolean result cannot be represented by Hotfish float32 positions");
        faces[i] = {topology[vertices[0]], topology[vertices[1]], topology[vertices[2]]};
    }
    try {
        checkTopology(faces, true);
    } catch (const std::invalid_argument& error) {
        throw std::runtime_error(std::string("mesh Boolean result: ") + error.what());
    }
}

TriangleMesh unpackTriangles(const MeshGL& mesh, const std::vector<int>& topology, bool hasUV) {
    TriangleMesh result;
    result.vertices.resize(checkedCount(mesh.NumVert()));
    result.triangles.resize(checkedCount(mesh.NumTri()));
    auto normals = result.vertices.addProperty<Vec3f>("normal");
    auto uv = hasUV ? result.vertices.addProperty<Vec2f>("texcoord") : DynamicAttributeSet::PropArrayRef<Vec2f>{};
    auto labels = mesh.mergeFromVert.empty() ? DynamicAttributeSet::PropArrayRef<int>{}
                                            : result.vertices.addProperty<int>("topology_vertex");
    auto* positions = result.positions();
    for (int i = 0; i < result.numVertices(); ++i) {
        positions[i] = position(mesh.GetVertPos(i));
        normals[i] = direction(mesh, i);
        if (hasUV)
            uv[i] = texcoord(mesh, i);
        if (!mesh.mergeFromVert.empty())
            labels[i] = topology[i];
    }
    auto* indices = result.indices();
    for (int i = 0; i < result.numTriangles(); ++i) {
        auto v = mesh.GetTriVerts(i);
        indices[i] = {checkedCount(v[0]), checkedCount(v[1]), checkedCount(v[2])};
    }
    return result;
}

PolygonMesh unpackPolygons(const MeshGL& mesh, const std::vector<int>& topology, bool hasUV) {
    PolygonMeshData data;
    std::vector<int> index(topology.size(), -1);
    int vertexCount = 0;
    for (int i = 0; i < static_cast<int>(topology.size()); ++i) {
        if (i == topology[i])
            index[i] = vertexCount++;
    }
    data.vertices.resize(vertexCount);
    for (int i = 0; i < static_cast<int>(topology.size()); ++i) {
        if (i == topology[i])
            data.positions()[index[i]] = position(mesh.GetVertPos(i));
    }

    const int triangles = checkedCount(mesh.NumTri());
    data.polygons.resize(triangles);
    data.loops.resize(triangles);
    data.corners.resize(checkedCount(mesh.NumTri() * 3));
    auto normals = data.corners.addProperty<Vec3f>("normal");
    auto uv = hasUV ? data.corners.addProperty<Vec2f>("texcoord") : DynamicAttributeSet::PropArrayRef<Vec2f>{};
    auto* vertices = data.corners.data<int>("vertex");
    for (int i = 0; i < triangles; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int corner = 3 * i + j;
            const int v = checkedCount(mesh.triVerts[corner]);
            vertices[corner] = index[topology[v]];
            normals[corner] = direction(mesh, v);
            if (hasUV)
                uv[corner] = texcoord(mesh, v);
        }
        data.l2c_ofs.push_back(3 * (i + 1));
        data.p2l_ofs.push_back(i + 1);
    }
    return PolygonMesh(std::move(data));
}

template <typename Result, typename Left, typename Right>
BooleanResult<Result> runBoolean(const Left& left, const Right& right, BooleanOp op) {
    auto a = packOperand(left, "left");
    auto b = packOperand(right, "right");
    const auto firstID = manifold::Manifold::ReserveIDs(2);
    a.mesh.runOriginalID = {firstID};
    b.mesh.runOriginalID = {firstID + 1};
    a.mesh.runIndex = {0, a.mesh.triVerts.size()};
    b.mesh.runIndex = {0, b.mesh.triVerts.size()};
    const auto result = combine(solid(a.mesh, "left"), solid(b.mesh, "right"), op);
    if (const auto error = result.Status(); error != manifold::Manifold::Error::NoError)
        throw std::runtime_error("mesh Boolean failed (Manifold status " + std::to_string(static_cast<int>(error)) + ")");
    auto output = result.GetMeshGL64(normalProperty);
    const auto topology = topologyMapping(output);
    checkOutput(output, topology);
    auto origins = provenance(output, a.source, b.source, firstID, op);
    const bool hasUV = a.source.hasUV || b.source.hasUV;
    if constexpr (std::is_same_v<Result, TriangleMesh>) {
        auto mesh = unpackTriangles(output, topology, hasUV);
        copyFaceAttributes(a.source, b.source, origins, mesh.triangles);
        return {std::move(mesh), std::move(origins)};
    } else {
        auto mesh = unpackPolygons(output, topology, hasUV);
        copyFaceAttributes(a.source, b.source, origins, mesh.polygons);
        return {std::move(mesh), std::move(origins)};
    }
}

struct CutPlane {
    Point direction;
    double distance;
    Point u, v;
};

CutPlane cutPlane(Plane plane) {
    const auto n = point(plane.normal);
    const auto length = la::length(n);
    if (!(length > 0) || !std::isfinite(length) || !std::isfinite(plane.offset))
        throw std::invalid_argument("plane requires a finite offset and a nonzero finite normal");
    const double distance = plane.offset / length;
    if (!std::isfinite(distance))
        throw std::invalid_argument("plane offset exceeds the supported range");
    const auto axis = n / length;
    const auto u = la::normalize(la::cross(std::abs(axis.x) < 0.9 ? Point{1, 0, 0} : Point{0, 1, 0}, axis));
    return {axis, distance, u, la::cross(axis, u)};
}

template <typename Mesh>
Mesh unpackCut(const manifold::Manifold& solid, const Packed& input, std::uint32_t id,
               const CutPlane& plane, bool positive) {
    if (const auto error = solid.Status(); error != manifold::Manifold::Error::NoError)
        throw std::runtime_error("plane cut failed (Manifold status " + std::to_string(static_cast<int>(error)) + ")");
    auto output = solid.GetMeshGL64(normalProperty);
    if (output.NumTri() == 0)
        return {};

    std::vector<FaceOrigin> origins(output.NumTri(), {MeshOperand::left, -1, false});
    std::vector<bool> usedBySide(output.NumVert(), false);
    for (std::size_t run = 0; run < output.runOriginalID.size(); ++run) {
        if (output.runOriginalID[run] != id)
            continue;
        for (Index i = output.runIndex[run]; i < output.runIndex[run + 1]; ++i)
            usedBySide[output.triVerts[i]] = true;
    }

    const auto capNormal = positive ? -plane.direction : plane.direction;
    std::unordered_map<Index, Index> capVertices;
    for (std::size_t run = 0; run < output.runOriginalID.size(); ++run) {
        const bool side = output.runOriginalID[run] == id;
        for (Index face = output.runIndex[run] / 3; face < output.runIndex[run + 1] / 3; ++face) {
            if (side) {
                const auto& original = input.source.triangles.at(output.faceID.at(face));
                origins[face].face = original.face;
                for (int corner = 0; corner < 3; ++corner)
                    recoverProperties(output, output.triVerts[3 * face + corner], original, false);
                continue;
            }
            for (int corner = 0; corner < 3; ++corner) {
                auto& index = output.triVerts[3 * face + corner];
                auto [entry, inserted] = capVertices.try_emplace(index, index);
                if (inserted) {
                    const auto p = output.GetVertPos(index);
                    const std::array<double, propertyCount> properties{
                        p.x, p.y, p.z, capNormal.x, capNormal.y, capNormal.z, la::dot(p, plane.u), la::dot(p, plane.v)};
                    if (usedBySide[index]) {
                        entry->second = output.NumVert();
                        output.vertProperties.insert(output.vertProperties.end(), properties.begin(), properties.end());
                        output.mergeFromVert.push_back(entry->second);
                        output.mergeToVert.push_back(index);
                    } else {
                        std::ranges::copy(properties, output.vertProperties.begin() + index * output.numProp);
                    }
                }
                index = entry->second;
            }
        }
    }
    const auto topology = topologyMapping(output);
    checkOutput(output, topology);
    const bool hasUV = input.source.hasUV || !capVertices.empty();
    auto result = [&] {
        if constexpr (std::is_same_v<Mesh, TriangleMesh>)
            return unpackTriangles(output, topology, hasUV);
        else
            return unpackPolygons(output, topology, hasUV);
    }();
    DynamicAttributeSet& attributes = [&]() -> DynamicAttributeSet& {
        if constexpr (std::is_same_v<Mesh, TriangleMesh>)
            return result.triangles;
        else
            return result.polygons;
    }();
    copyFaceAttributes(input.source, input.source, origins, attributes);
    if (!capVertices.empty()) {
        auto cap = attributes.hasProperty("cap") ? attributes.property<Boolean>("cap")
                                                 : attributes.addProperty<Boolean>("cap");
        for (int i = 0; i < attributes.size(); ++i)
            if (origins[i].face < 0)
                cap[i] = true;
    }
    return result;
}

template <typename Mesh>
std::pair<Mesh, Mesh> runCut(const Mesh& mesh, Plane plane, bool split) {
    const auto cut = cutPlane(plane);
    auto input = packOperand(mesh, "input");
    if (input.mesh.NumTri() == 0)
        return {};
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (Index vertex = 0; vertex < input.mesh.NumVert(); ++vertex) {
        const double distance = la::dot(input.mesh.GetVertPos(vertex), cut.direction);
        low = std::min(low, distance);
        high = std::max(high, distance);
    }
    if (cut.distance <= low)
        return {mesh, Mesh{}};
    if (cut.distance >= high)
        return {Mesh{}, split ? Mesh(mesh) : Mesh{}};
    const auto id = manifold::Manifold::ReserveIDs(1);
    input.mesh.runOriginalID = {id};
    input.mesh.runIndex = {0, input.mesh.triVerts.size()};
    const auto operand = solid(input.mesh, "input");
    if (!split)
        return {unpackCut<Mesh>(operand.TrimByPlane(cut.direction, cut.distance), input, id, cut, true), Mesh{}};
    auto [positive, negative] = operand.SplitByPlane(cut.direction, cut.distance);
    return {unpackCut<Mesh>(positive, input, id, cut, true), unpackCut<Mesh>(negative, input, id, cut, false)};
}

} // namespace

TriangulationMap detail::triangulateSolidSurface(const PolygonMesh& mesh) {
    checkPolygonStorage(mesh);
    return triangulateSurface(mesh);
}

PolygonMesh detail::clipMesh(const PolygonMesh& mesh, Plane plane) { return runCut(mesh, plane, false).first; }
TriangleMesh detail::clipMesh(const TriangleMesh& mesh, Plane plane) { return runCut(mesh, plane, false).first; }

std::pair<PolygonMesh, PolygonMesh> detail::splitMesh(const PolygonMesh& mesh, Plane plane) {
    return runCut(mesh, plane, true);
}

std::pair<TriangleMesh, TriangleMesh> detail::splitMesh(const TriangleMesh& mesh, Plane plane) {
    return runCut(mesh, plane, true);
}

TriangleMesh TriangleMesh::fromTriangles(std::span<const Vec3f> positions, std::span<const Vec3i> triangles) {
    TriangleMesh result;
    result.vertices.resize(checkedCount(positions.size()));
    result.triangles.resize(checkedCount(triangles.size()));
    checkPositions(positions);
    for (const auto& triangle : triangles) {
        for (int j = 0; j < 3; ++j)
            checkIndex(triangle[j], result.numVertices());
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[2] == triangle[0])
            throw std::invalid_argument("a triangle repeats a vertex");
    }
    std::ranges::copy(positions, result.positions());
    std::ranges::copy(triangles, result.indices());
    return result;
}

PolygonMesh PolygonMesh::fromLoops(std::span<const Vec3f> positions,
                                  std::span<const std::vector<std::vector<int>>> faces) {
    PolygonMeshData data;
    const int count = checkedCount(positions.size());
    data.vertices.resize(count);
    data.polygons.resize(checkedCount(faces.size()));
    checkPositions(positions);
    std::ranges::copy(positions, data.positions());
    std::map<std::pair<int, int>, std::pair<bool, bool>> edges;
    auto vertices = data.corners.property<int>("vertex");
    for (const auto& face : faces) {
        if (face.empty())
            throw std::invalid_argument("each polygon needs an outer loop");
        for (const auto& loop : face) {
            if (loop.size() < 3)
                throw std::invalid_argument("each polygon loop needs at least three vertices");
            std::unordered_set<int> unique;
            for (int a : loop) {
                checkIndex(a, count);
                if (!unique.insert(a).second)
                    throw std::invalid_argument("a polygon loop repeats a vertex");
            }
            for (std::size_t j = 0; j < loop.size(); ++j) {
                const int a = loop[j], b = loop[(j + 1) % loop.size()];
                auto& use = edges[std::minmax(a, b)];
                bool& used = a < b ? use.first : use.second;
                if (used)
                    throw std::invalid_argument("mesh has a non-manifold or inconsistently oriented edge");
                used = true;
            }
            const int end = checkedCount(static_cast<std::size_t>(data.corners.size()) + loop.size());
            vertices.insert(vertices.end(), loop.begin(), loop.end());
            data.l2c_ofs.push_back(end);
        }
        data.p2l_ofs.push_back(checkedCount(data.l2c_ofs.size() - 1));
    }
    data.loops.resize(checkedCount(data.l2c_ofs.size() - 1));
    PolygonMesh mesh(std::move(data));
    checkPolygonFans(mesh);
    return mesh;
}

TriangleMesh PolygonMesh::toTriangleMesh() const {
    const auto packed = pack(*this, false);
    auto result = unpackTriangles(packed.mesh, topologyMapping(packed.mesh), packed.source.hasUV);
    std::vector<FaceOrigin> origins;
    origins.reserve(packed.source.triangles.size());
    for (const auto& triangle : packed.source.triangles)
        origins.push_back({MeshOperand::left, triangle.face, false});
    copyFaceAttributes(packed.source, packed.source, origins, result.triangles);
    return result;
}

BooleanResult<PolygonMesh> meshBoolean(const PolygonMesh& left, const PolygonMesh& right, BooleanOp op) {
    return runBoolean<PolygonMesh>(left, right, op);
}

BooleanResult<PolygonMesh> meshBoolean(const PolygonMesh& left, const TriangleMesh& right, BooleanOp op) {
    return runBoolean<PolygonMesh>(left, right, op);
}

BooleanResult<PolygonMesh> meshBoolean(const TriangleMesh& left, const PolygonMesh& right, BooleanOp op) {
    return runBoolean<PolygonMesh>(left, right, op);
}

BooleanResult<TriangleMesh> meshBoolean(const TriangleMesh& left, const TriangleMesh& right, BooleanOp op) {
    return runBoolean<TriangleMesh>(left, right, op);
}

TriangleMesh detail::editBoolean(const TriangleMesh& left, const PolygonMesh& right, BooleanOp op) {
    return runBoolean<TriangleMesh>(left, right, op).mesh;
}

} // namespace hotfish::geom
