// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/geometry.hpp>

#include <glm/geometric.hpp>
#include <glm/vec3.hpp>
#include <manifold/manifold.h>

#include <atomic>
#include <climits>
#include <future>
#include <unordered_map>

namespace hotfish::geom {
namespace {

constexpr size_t maxSamples = 32 * 1024 * 1024;
using Point = glm::dvec3;

Point toPoint(const Vec3f& v) { return {v.x, v.y, v.z}; }
Vec3f toVec(const Point& v) { return {float(v.x), float(v.y), float(v.z)}; }
bool finite(const Vec3f& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

size_t gridCount(const Vec3f& origin, SignedDistanceField::Size size, float spacing) {
    if (!finite(origin) || !std::isfinite(spacing) || spacing <= 0 || !std::isfinite(1.0f / spacing))
        throw std::invalid_argument("SDF origin and voxel size must be finite with positive spacing");
    size_t count = 1;
    for (int axis = 0; axis != 3; ++axis) {
        if (size[axis] < 2 || size[axis] > maxSamples / count)
            throw std::invalid_argument("SDF extents must be at least two with at most 32 million samples");
        count *= size[axis];
        const auto at = [&](uint32_t index) { return float(double(origin[axis]) + double(spacing) * index); };
        if (!std::isfinite(at(size[axis] - 1)) || at(0) >= at(1) || at(size[axis] - 2) >= at(size[axis] - 1))
            throw std::invalid_argument("SDF grid coordinates exceed float32 precision at this voxel size");
    }
    return count;
}

double squared(const Point& v) { return glm::dot(v, v); }

double segmentDistance(const Point& p, const Point& a, const Point& b) {
    const auto edge = b - a;
    const auto t = std::clamp(glm::dot(p - a, edge) / squared(edge), 0.0, 1.0);
    return squared(p - a - t * edge);
}

double triangleDistance(const Triangle& triangle, const Vec3f& position) {
    const auto p = toPoint(position), a = toPoint(triangle.v0());
    const auto b = toPoint(triangle.v1()), c = toPoint(triangle.v2());
    const auto normal = glm::cross(b - a, c - a);
    if (glm::dot(glm::cross(b - a, p - a), normal) >= 0 &&
        glm::dot(glm::cross(c - b, p - b), normal) >= 0 &&
        glm::dot(glm::cross(a - c, p - c), normal) >= 0) {
        const auto height = glm::dot(p - a, normal);
        return height * height / squared(normal);
    }
    return std::min({segmentDistance(p, a, b), segmentDistance(p, b, c), segmentDistance(p, c, a)});
}

double projectedArea(const Point& a, const Point& b, const Point& p) {
    // Use the same arithmetic, with opposite signs, on a shared projected edge.
    if (b.y < a.y || (b.y == a.y && b.z < a.z))
        return -projectedArea(b, a, p);
    return (b.y - a.y) * (p.z - a.z) - (b.z - a.z) * (p.y - a.y);
}

std::optional<double> columnCrossing(const Triangle& triangle, const Point& column) {
    const auto a = toPoint(triangle.v0());
    auto b = toPoint(triangle.v1()), c = toPoint(triangle.v2());
    auto area = projectedArea(a, b, c);
    if (area == 0) return std::nullopt;
    if (area < 0) {
        std::swap(b, c);
        area = -area;
    }
    const auto onLeft = [](double weight, const Point& u, const Point& v) {
        return weight > 0 || (weight == 0 && (u.z < v.z || (u.z == v.z && u.y > v.y)));
    };
    const double u = projectedArea(b, c, column);
    const double v = projectedArea(c, a, column);
    const double w = projectedArea(a, b, column);
    if (onLeft(u, b, c) && onLeft(v, c, a) && onLeft(w, a, b))
        return (u * a.x + v * b.x + w * c.x) / area;
    return std::nullopt;
}

Point gridPoint(const Vec3f& origin, float spacing, uint32_t x, uint32_t y, uint32_t z) {
    return toPoint(origin) + double(spacing) * Point{x, y, z};
}

template <typename Work>
void gridLayers(uint32_t layers, size_t samples, const Work& work) {
    const auto threads = samples < 32'768 ? 1u : std::min({layers, std::thread::hardware_concurrency(), 8u});
    std::atomic<uint32_t> next{0};
    const auto run = [&] {
        for (auto layer = next.fetch_add(1); layer < layers; layer = next.fetch_add(1))
            work(layer);
    };
    std::vector<std::future<void>> tasks;
    for (uint32_t i = 1; i < threads; ++i)
        tasks.push_back(std::async(std::launch::async, run));
    run();
    for (auto& task : tasks)
        task.get();
}

} // namespace

TriangleMesh TriangleMesh::convexHull(std::span<const Vec3f> positions) {
    if (positions.size() < 4 || !std::ranges::all_of(positions, finite))
        throw std::invalid_argument("a convex hull needs at least four finite, noncoplanar points");
    std::vector<manifold::vec3> points;
    points.reserve(positions.size());
    for (const auto& p : positions)
        points.emplace_back(p.x, p.y, p.z);
    const auto hull = manifold::Manifold::Hull(points);
    if (hull.IsEmpty() || hull.Status() != manifold::Manifold::Error::NoError)
        throw std::invalid_argument("points do not bound a convex volume");
    const auto mesh = hull.GetMeshGL64();
    if (mesh.NumVert() > size_t(INT_MAX) || mesh.NumTri() > size_t(INT_MAX))
        throw std::overflow_error("convex hull exceeds mesh index range");
    std::vector<Vec3f> vertices;
    std::vector<Vec3i> triangles;
    vertices.reserve(mesh.NumVert());
    triangles.reserve(mesh.NumTri());
    for (size_t i = 0; i < mesh.NumVert(); ++i)
        vertices.emplace_back(mesh.vertProperties[i * mesh.numProp], mesh.vertProperties[i * mesh.numProp + 1],
                              mesh.vertProperties[i * mesh.numProp + 2]);
    for (size_t i = 0; i < mesh.NumTri(); ++i)
        triangles.emplace_back(int(mesh.triVerts[3 * i]), int(mesh.triVerts[3 * i + 1]), int(mesh.triVerts[3 * i + 2]));
    return fromTriangles(vertices, triangles);
}

SignedDistanceField::SignedDistanceField(Vec3f origin, Size size, float voxelSize, std::vector<float> values)
    : first(origin), dimensions(size), spacing(voxelSize), samples(std::move(values)) {
    if (gridCount(first, size, spacing) != samples.size() ||
        !std::ranges::all_of(samples, [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("SDF samples must be finite and match the grid size");
}

SignedDistanceField SignedDistanceField::fromMesh(const PolygonMesh& mesh, float voxelSize, float padding) {
    return fromMesh(mesh.toTriangleMesh(), voxelSize, padding);
}

SignedDistanceField SignedDistanceField::fromMesh(const TriangleMesh& mesh, float voxelSize, float padding) {
    if (!std::isfinite(voxelSize) || voxelSize <= 0 || !std::isfinite(padding) || padding < 0)
        throw std::invalid_argument("SDF needs positive finite voxel size and nonnegative finite padding");
    if (!mesh.numTriangles())
        throw std::invalid_argument("cannot bake an empty mesh");
    const auto validation = mesh.validateSolid();
    if (!validation.valid())
        throw std::invalid_argument("SDF mesh must bound an oriented solid: " + validation.issues.front().message);
    const auto bounds = mesh.bounds();
    const double border = double(padding) + voxelSize;
    auto origin = toVec(toPoint(bounds.min) - Point(border));
    Size size;
    for (int axis = 0; axis < 3; ++axis) {
        const double extent = std::ceil((double(bounds.max[axis]) + border - origin[axis]) / voxelSize) + 1;
        if (extent > maxSamples || !std::isfinite(extent))
            throw std::invalid_argument("SDF grid exceeds the sample limit; increase voxel size");
        size[axis] = uint32_t(extent);
    }
    const size_t count = gridCount(origin, size, voxelSize);
    std::vector<float> values(count);
    const auto tree = mesh.boundingVolumeHierarchy();
    gridLayers(size[2], count, [&](uint32_t z) {
        std::vector<double> crossings;
        for (uint32_t y = 0; y < size[1]; ++y) {
            auto position = toVec(gridPoint(origin, voxelSize, 0, y, z));
            BoundingBox query;
            query.min = {bounds.min.x, position.y, position.z};
            query.max = {bounds.max.x, position.y, position.z};
            crossings.clear();
            tree.visitOverlaps(query, [&](const Triangle& face) {
                if (auto x = columnCrossing(face, toPoint(position))) crossings.push_back(*x);
            });
            std::ranges::sort(crossings);
            auto crossing = crossings.begin();
            for (uint32_t x = 0; x < size[0]; ++x) {
                position.x = gridPoint(origin, voxelSize, x, y, z).x;
                while (crossing != crossings.end() && *crossing <= position.x) ++crossing;
                const auto distance = std::sqrt(tree.nearestDistanceSquared(position, triangleDistance));
                const auto index = (size_t(z) * size[1] + y) * size[0] + x;
                values[index] = float((crossing - crossings.begin()) % 2 ? -distance : distance);
            }
        }
    });
    return {origin, size, voxelSize, std::move(values)};
}

SignedDistanceField::Sample SignedDistanceField::sample(const Vec3f& point) const {
    if (!finite(point))
        throw std::invalid_argument("SDF sample point must be finite");
    const auto p = (toPoint(point) - toPoint(first)) / double(spacing);
    Size cell;
    Point fraction, multiplier;
    for (int axis = 0; axis < 3; ++axis) {
        const double end = dimensions[axis] - 1;
        const double coordinate = std::clamp(p[axis], 0.0, end);
        cell[axis] = std::min(uint32_t(coordinate), dimensions[axis] - 2);
        fraction[axis] = coordinate - cell[axis];
        multiplier[axis] = p[axis] >= 0 && p[axis] <= end ? 1.0 / spacing : 0;
    }
    const size_t row = dimensions[0], layer = row * dimensions[1];
    const auto* v = samples.data() + cell[0] + row * cell[1] + layer * cell[2];
    const auto x = fraction.x, y = fraction.y, z = fraction.z;
    const auto lerp = [](double a, double b, double t) { return std::lerp(a, b, t); };
    const double lower = lerp(lerp(v[0], v[1], x), lerp(v[row], v[row + 1], x), y);
    const double upper = lerp(lerp(v[layer], v[layer + 1], x), lerp(v[layer + row], v[layer + row + 1], x), y);
    const double dx = lerp(lerp(double(v[1]) - v[0], double(v[row + 1]) - v[row], y),
                           lerp(double(v[layer + 1]) - v[layer], double(v[layer + row + 1]) - v[layer + row], y), z);
    const double dy = lerp(lerp(double(v[row]) - v[0], double(v[row + 1]) - v[1], x),
                           lerp(double(v[layer + row]) - v[layer], double(v[layer + row + 1]) - v[layer + 1], x), z);
    return {float(lerp(lower, upper, z)), toVec(multiplier * Point(dx, dy, upper - lower))};
}

TriangleMesh SignedDistanceField::toMesh(float offset, bool allowOpen) const {
    if (!std::isfinite(offset))
        throw std::invalid_argument("SDF offset must be finite");
    const auto [nx, ny, nz] = dimensions;
    const uint32_t layer = nx * ny;
    if (!allowOpen) {
        for (uint32_t z = 0; z < nz; ++z)
            for (uint32_t y = 0; y < ny; ++y)
                for (uint32_t x = 0; x < nx; ++x)
                    if ((x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz) &&
                        samples[x + nx * y + layer * z] <= offset)
                        throw std::invalid_argument("SDF surface reaches the grid boundary; bake with more padding");
    }
    std::unordered_map<uint64_t, int> crossings;
    std::vector<Vec3f> vertices;
    std::vector<Vec3i> faces;
    const auto position = [&](uint32_t i) { return gridPoint(first, spacing, i % nx, i / nx % ny, i / layer); };
    const auto vertex = [&](uint32_t a, uint32_t b) {
        if (samples[a] == offset) b = a;
        if (samples[b] == offset) a = b;
        if (a > b) std::swap(a, b);
        const auto key = (uint64_t(a) << 32) | b;
        if (auto it = crossings.find(key); it != crossings.end()) return it->second;
        if (vertices.size() == size_t(INT_MAX))
            throw std::overflow_error("SDF surface exceeds mesh index range");
        auto point = position(a);
        if (a != b)
            point += (position(b) - point) * ((double(offset) - samples[a]) / (double(samples[b]) - samples[a]));
        const int index = int(vertices.size());
        vertices.push_back(toVec(point));
        crossings.emplace(key, index);
        return index;
    };
    const auto emit = [&](int a, int b, int c, const Point& towardOutside) {
        // Exact lattice crossings can share a vertex. A fused cross product
        // can round to a nonzero residual even when two indices are identical.
        if (a == b || b == c || c == a) return;
        const auto u = toPoint(vertices[b]) - toPoint(vertices[a]);
        const auto v = toPoint(vertices[c]) - toPoint(vertices[a]);
        const auto normal = glm::cross(u, v);
        if (squared(normal) == 0) return;
        if (glm::dot(normal, towardOutside) < 0) std::swap(b, c);
        if (faces.size() == size_t(INT_MAX / 3))
            throw std::overflow_error("SDF surface exceeds mesh index range");
        faces.emplace_back(a, b, c);
    };

    // The same face diagonals are used by adjoining cells.
    constexpr int tetrahedra[][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
                                     {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
    const uint32_t corners[] = {0, 1, nx, nx + 1, layer, layer + 1, layer + nx, layer + nx + 1};
    for (uint32_t z = 0; z + 1 < nz; ++z) {
        for (uint32_t y = 0; y + 1 < ny; ++y) {
            for (uint32_t x = 0; x + 1 < nx; ++x) {
                const auto base = x + nx * y + layer * z;
                const auto isInside = [&](uint32_t i) { return samples[i] < offset; };
                const auto firstInside = isInside(base);
                if (std::ranges::all_of(corners, [&](uint32_t i) { return isInside(base + i) == firstInside; }))
                    continue;
                for (const auto& tetrahedron : tetrahedra) {
                    uint32_t inside[4], outside[4];
                    int ni = 0, no = 0;
                    for (auto corner : tetrahedron) {
                        const auto i = base + corners[corner];
                        if (isInside(i)) inside[ni++] = i;
                        else outside[no++] = i;
                    }
                    if (ni == 0 || no == 0) continue;
                    const auto out = position(outside[0]) - position(inside[0]);
                    if (ni == 1 || no == 1) {
                        const auto* multiple = ni == 1 ? outside : inside;
                        const auto single = ni == 1 ? inside[0] : outside[0];
                        emit(vertex(single, multiple[0]), vertex(single, multiple[1]), vertex(single, multiple[2]), out);
                    } else {
                        const int a = vertex(inside[0], outside[0]), b = vertex(inside[0], outside[1]);
                        const int c = vertex(inside[1], outside[1]), d = vertex(inside[1], outside[0]);
                        emit(a, b, c, out);
                        emit(a, c, d, out);
                    }
                }
            }
        }
    }
    // Exact lattice crossings can collapse an entire triangle. Compact unused vertices.
    std::vector<int> index(vertices.size(), -1);
    size_t used = 0;
    for (auto& face : faces) {
        for (int corner = 0; corner < 3; ++corner) {
            auto& remap = index[face[corner]];
            if (remap == -1) remap = int(used++);
        }
    }
    std::vector<Vec3f> compact(used);
    for (size_t i = 0; i < index.size(); ++i)
        if (index[i] >= 0) compact[index[i]] = vertices[i];
    for (auto& face : faces)
        for (int corner = 0; corner < 3; ++corner) face[corner] = index[face[corner]];
    return TriangleMesh::fromTriangles(compact, faces).edit().recomputeNormals().finish();
}

} // namespace hotfish::geom
