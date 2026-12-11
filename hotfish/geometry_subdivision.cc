// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// Catmull-Clark and bilinear subdivision of polygon meshes.
//
// Each step turns a polygon of n corners into n quads made from one child of a corner's value, one child
// of each of the corner's two edges, and one child of the polygon. Values live in channels: vertex
// positions are one channel, and each smoothed corner attribute is another, whose seams act as its
// boundaries. A channel's values are tracked as weights of the source rows, so attributes are computed
// once at the end: types that can be blended as weighted sums are, and others come from the heaviest
// source row.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

#define HOTFISH_SAUCE
#include <hotfish/hotfish.hpp>
#include <hotfish/geometry.hpp>

namespace hotfish::geom {
namespace {

// Call `visit(std::type_identity<T>{})` if the attribute has a type that blends as a weighted sum.
template <typename Visit>
bool visitBlendable(const DynamicAttributeSet& set, std::string_view name, Visit&& visit) {
    auto attempt = [&]<typename T>(std::type_identity<T> type) {
        if (!set.attributeIsType<T>(name)) return false;
        visit(type);
        return true;
    };
    return attempt(std::type_identity<float>{}) || attempt(std::type_identity<double>{}) ||
           attempt(std::type_identity<Vec2f>{}) || attempt(std::type_identity<Vec3f>{}) ||
           attempt(std::type_identity<Vec4f>{});
}

bool isBlendable(const DynamicAttributeSet& set, std::string_view name) {
    return visitBlendable(set, name, [](auto) {});
}

// Copies rows of a set, where -1 asks for a row of default values.
DynamicAttributeSet selectOrDefault(const DynamicAttributeSet& source, std::vector<int> rows) {
    if (std::ranges::find(rows, -1) == rows.end()) return source.select(rows);
    auto padded = source;
    padded.resize(source.size() + 1);
    std::ranges::replace(rows, -1, source.size());
    return padded.select(rows);
}

// Add an attribute to `target` with one row per row of `rows`: a weighted sum of source rows for
// blendable types, and otherwise the value of the heaviest source row.
void interpolateAttribute(DynamicAttributeSet& target, const DynamicAttributeSet& source, std::string_view name,
                          const RowWeights& rows) {
    const bool blended = visitBlendable(source, name, [&]<typename T>(std::type_identity<T>) {
        const T* values = source.data<T>(name);
        auto result = target.addProperty<T>(name);
        for (int row = 0; row < rows.size(); ++row) {
            T value{};
            for (int k = rows.offsets[row]; k < rows.offsets[row + 1]; ++k) {
                T term = values[rows.sources[k]];
                term *= rows.weights[k];
                value += term;
            }
            result[row] = value;
        }
    });
    if (blended) return;
    std::vector<int> heaviest(rows.size());
    for (int row = 0; row < rows.size(); ++row) {
        int best = -1;
        for (int k = rows.offsets[row]; k < rows.offsets[row + 1]; ++k)
            if (best < 0 || rows.weights[k] > rows.weights[best]) best = k;
        heaviest[row] = best < 0 ? -1 : rows.sources[best];
    }
    if (std::ranges::find(heaviest, -1) == heaviest.end()) {
        target.copyAttribute(name, source, heaviest);
        return;
    }
    auto padded = source; // a row of default values for rows without sources
    padded.resize(source.size() + 1);
    std::ranges::replace(heaviest, -1, source.size());
    target.copyAttribute(name, padded, heaviest);
}

DynamicAttributeSet interpolateAttributes(const DynamicAttributeSet& source, const RowWeights& rows) {
    DynamicAttributeSet result;
    result.resize(rows.size());
    for (const auto& name : source.attributes()) interpolateAttribute(result, source, name, rows);
    return result;
}

// The polygons of one step, each a single loop of corners.
struct Faces {
    std::vector<int> offsets{0}; // corners of face f are [offsets[f], offsets[f + 1])
    std::vector<int> faceOfCorner;

    int count() const { return static_cast<int>(offsets.size()) - 1; }
    int cornerCount() const { return offsets.back(); }
    int size(int face) const { return offsets[face + 1] - offsets[face]; }
    int next(int corner) const {
        const int face = faceOfCorner[corner];
        return corner + 1 < offsets[face + 1] ? corner + 1 : offsets[face];
    }
    int prev(int corner) const {
        const int face = faceOfCorner[corner];
        return corner > offsets[face] ? corner - 1 : offsets[face + 1] - 1;
    }

    // The faces of the next step: one quad per corner.
    Faces refined() const {
        Faces result;
        const int corners = cornerCount();
        result.offsets.resize(corners + 1);
        result.faceOfCorner.resize(4 * static_cast<size_t>(corners));
        for (int c = 0; c <= corners; ++c) result.offsets[c] = 4 * c;
        for (int c = 0; c < 4 * corners; ++c) result.faceOfCorner[c] = c / 4;
        return result;
    }
};

// How a channel moves its values.
struct Rules {
    bool smooth = true;          // Catmull-Clark rather than bilinear
    bool smoothBoundary = true;  // boundary values follow their boundary curve rather than staying put
    bool keepCorners = false;    // boundary values of a single face stay put
};

// Values attached to corners, each a weighted sum of source rows.
struct Channel {
    Rules rules;
    int valueCount = 0;
    std::vector<int> cornerValue;
    RowWeights weights; // one row per value
};

enum class ValueKind { fixed, crease, interior };

// The edges of a channel join the values at consecutive corners. Two faces share an edge only where they
// agree on the values at both ends, so seams in a corner attribute become boundaries.
struct Topology {
    std::vector<int> cornerEdge; // edge from each corner to the next
    std::vector<std::array<int, 2>> edgeEnds;
    std::vector<int> edgeFaces;
    std::vector<int> valueOffsets, valueCorners; // corners holding each value
    std::vector<ValueKind> kinds;
    std::vector<int> valueEdgeOffsets, valueEdges; // distinct edges at each value
    std::vector<std::array<int, 2>> creaseNeighbors;

    int other(int edge, int value) const {
        return edgeEnds[edge][0] == value ? edgeEnds[edge][1] : edgeEnds[edge][0];
    }
};

Topology analyze(const Faces& faces, const Channel& channel) {
    Topology t;
    const int corners = faces.cornerCount();
    t.cornerEdge.resize(corners);
    std::unordered_map<uint64_t, int> edgeIndex;
    edgeIndex.reserve(corners);
    for (int c = 0; c < corners; ++c) {
        int a = channel.cornerValue[c], b = channel.cornerValue[faces.next(c)];
        if (b < a) std::swap(a, b);
        const auto key = (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b);
        const auto [found, inserted] = edgeIndex.try_emplace(key, static_cast<int>(t.edgeEnds.size()));
        if (inserted) {
            t.edgeEnds.push_back({a, b});
            t.edgeFaces.push_back(0);
        }
        t.cornerEdge[c] = found->second;
        ++t.edgeFaces[found->second];
    }

    const int values = channel.valueCount;
    t.valueOffsets.assign(values + 1, 0);
    for (int c = 0; c < corners; ++c) ++t.valueOffsets[channel.cornerValue[c] + 1];
    for (int v = 0; v < values; ++v) t.valueOffsets[v + 1] += t.valueOffsets[v];
    t.valueCorners.resize(corners);
    {
        auto cursor = t.valueOffsets;
        for (int c = 0; c < corners; ++c) t.valueCorners[cursor[channel.cornerValue[c]]++] = c;
    }

    t.kinds.assign(values, ValueKind::fixed);
    t.creaseNeighbors.assign(values, {-1, -1});
    t.valueEdgeOffsets.assign(1, 0);
    std::vector<int> boundary;
    for (int v = 0; v < values; ++v) {
        const int begin = static_cast<int>(t.valueEdges.size());
        for (int k = t.valueOffsets[v]; k < t.valueOffsets[v + 1]; ++k) {
            const int c = t.valueCorners[k];
            for (const int edge : {t.cornerEdge[c], t.cornerEdge[faces.prev(c)]})
                if (std::find(t.valueEdges.begin() + begin, t.valueEdges.end(), edge) == t.valueEdges.end())
                    t.valueEdges.push_back(edge);
        }
        t.valueEdgeOffsets.push_back(static_cast<int>(t.valueEdges.size()));
        const int edges = static_cast<int>(t.valueEdges.size()) - begin;
        const int faceCount = t.valueOffsets[v + 1] - t.valueOffsets[v];
        boundary.clear();
        for (int k = begin; k < static_cast<int>(t.valueEdges.size()); ++k)
            if (t.edgeFaces[t.valueEdges[k]] != 2) boundary.push_back(t.valueEdges[k]);
        if (!channel.rules.smooth || faceCount == 0) continue;
        if (boundary.empty() && edges == faceCount) {
            t.kinds[v] = ValueKind::interior;
        } else if (channel.rules.smoothBoundary && boundary.size() == 2 &&
                   !(channel.rules.keepCorners && faceCount == 1)) {
            t.kinds[v] = ValueKind::crease;
            t.creaseNeighbors[v] = {t.other(boundary[0], v), t.other(boundary[1], v)};
        }
    }
    return t;
}

// Add the centroid of a face's values, scaled by `weight`.
void addFace(RowWeights& row, const Faces& faces, const Channel& channel, int face, float weight) {
    const float share = weight / faces.size(face);
    for (int c = faces.offsets[face]; c < faces.offsets[face + 1]; ++c) row.add(channel.cornerValue[c], share);
}

// One subdivision step of a channel, as weights of its current values. Children are ordered as the
// children of values, then of edges, then of faces.
RowWeights refineStep(const Faces& faces, const Channel& channel, const Topology& t, std::vector<int>& childValues) {
    RowWeights step;
    const int values = channel.valueCount;
    const int edges = static_cast<int>(t.edgeEnds.size());
    for (int v = 0; v < values; ++v) {
        switch (t.kinds[v]) {
        case ValueKind::interior: {
            const int begin = t.valueEdgeOffsets[v], end = t.valueEdgeOffsets[v + 1];
            const float n = static_cast<float>(end - begin);
            step.add(v, (n - 2) / n);
            for (int k = begin; k < end; ++k) step.add(t.other(t.valueEdges[k], v), 1 / (n * n));
            for (int k = t.valueOffsets[v]; k < t.valueOffsets[v + 1]; ++k)
                addFace(step, faces, channel, faces.faceOfCorner[t.valueCorners[k]], 1 / (n * n));
            break;
        }
        case ValueKind::crease:
            step.add(v, 0.75f);
            step.add(t.creaseNeighbors[v][0], 0.125f);
            step.add(t.creaseNeighbors[v][1], 0.125f);
            break;
        case ValueKind::fixed:
            step.add(v, 1);
            break;
        }
        step.endRow();
    }
    std::vector<std::array<int, 2>> edgeCorners(edges, {-1, -1});
    for (int c = 0; c < faces.cornerCount(); ++c) {
        auto& slots = edgeCorners[t.cornerEdge[c]];
        (slots[0] < 0 ? slots[0] : slots[1]) = c;
    }
    for (int e = 0; e < edges; ++e) {
        if (channel.rules.smooth && t.edgeFaces[e] == 2) {
            step.add(t.edgeEnds[e][0], 0.25f);
            step.add(t.edgeEnds[e][1], 0.25f);
            for (const int c : edgeCorners[e]) addFace(step, faces, channel, faces.faceOfCorner[c], 0.25f);
        } else {
            step.add(t.edgeEnds[e][0], 0.5f);
            step.add(t.edgeEnds[e][1], 0.5f);
        }
        step.endRow();
    }
    for (int f = 0; f < faces.count(); ++f) {
        addFace(step, faces, channel, f, 1);
        step.endRow();
    }
    childValues.resize(4 * static_cast<size_t>(faces.cornerCount()));
    for (int c = 0; c < faces.cornerCount(); ++c) {
        childValues[4 * c + 0] = channel.cornerValue[c];
        childValues[4 * c + 1] = values + t.cornerEdge[c];
        childValues[4 * c + 2] = values + edges + faces.faceOfCorner[c];
        childValues[4 * c + 3] = values + t.cornerEdge[faces.prev(c)];
    }
    return step;
}

// Weights that move each value of an all-quad channel onto the limit surface. Corners, boundary values
// of a single face, instead follow the boundary rules for `cornerSteps` more steps when that is positive.
RowWeights limitStep(const Faces& faces, const Channel& channel, const Topology& t, int cornerSteps) {
    RowWeights step;
    for (int v = 0; v < channel.valueCount; ++v) {
        switch (t.kinds[v]) {
        case ValueKind::interior: {
            const int begin = t.valueEdgeOffsets[v], end = t.valueEdgeOffsets[v + 1];
            const float n = static_cast<float>(end - begin);
            const float scale = 1 / (n * (n + 5));
            step.add(v, n * n * scale);
            for (int k = begin; k < end; ++k) step.add(t.other(t.valueEdges[k], v), 4 * scale);
            for (int k = t.valueOffsets[v]; k < t.valueOffsets[v + 1]; ++k) {
                const int c = t.valueCorners[k];
                step.add(channel.cornerValue[faces.next(faces.next(c))], scale);
            }
            break;
        }
        case ValueKind::crease:
            if (cornerSteps > 0 && t.valueOffsets[v + 1] - t.valueOffsets[v] == 1) {
                // The corner and its two boundary neighbors, each as weights of (corner, first, second).
                std::array<double, 3> corner{1, 0, 0}, first{0, 1, 0}, second{0, 0, 1};
                for (int i = 0; i < cornerSteps; ++i) {
                    std::array<double, 3> next, nextFirst, nextSecond;
                    for (int k = 0; k < 3; ++k) {
                        next[k] = (first[k] + 6 * corner[k] + second[k]) / 8;
                        nextFirst[k] = (first[k] + corner[k]) / 2;
                        nextSecond[k] = (second[k] + corner[k]) / 2;
                    }
                    corner = next, first = nextFirst, second = nextSecond;
                }
                step.add(v, static_cast<float>(corner[0]));
                step.add(t.creaseNeighbors[v][0], static_cast<float>(corner[1]));
                step.add(t.creaseNeighbors[v][1], static_cast<float>(corner[2]));
                break;
            }
            step.add(v, 4.0f / 6);
            step.add(t.creaseNeighbors[v][0], 1.0f / 6);
            step.add(t.creaseNeighbors[v][1], 1.0f / 6);
            break;
        case ValueKind::fixed:
            step.add(v, 1);
            break;
        }
        step.endRow();
    }
    return step;
}

// Rows of `outer` (over the rows of `inner`) as weights of the sources of `inner`.
RowWeights compose(const RowWeights& outer, const RowWeights& inner, int sourceCount) {
    RowWeights result;
    std::vector<double> sums(sourceCount, 0.0);
    std::vector<int> touched;
    for (int row = 0; row < outer.size(); ++row) {
        for (int k = outer.offsets[row]; k < outer.offsets[row + 1]; ++k) {
            const int middle = outer.sources[k];
            for (int j = inner.offsets[middle]; j < inner.offsets[middle + 1]; ++j) {
                const int source = inner.sources[j];
                if (sums[source] == 0) touched.push_back(source);
                sums[source] += static_cast<double>(outer.weights[k]) * inner.weights[j];
            }
        }
        std::ranges::sort(touched);
        for (const int source : touched) {
            if (sums[source] != 0) result.add(source, static_cast<float>(sums[source]));
            sums[source] = 0;
        }
        touched.clear();
        result.endRow();
    }
    return result;
}

void advance(Channel& channel, const Faces& faces, int sourceCount) {
    const auto topology = analyze(faces, channel);
    std::vector<int> childValues;
    const auto step = refineStep(faces, channel, topology, childValues);
    channel.weights = compose(step, channel.weights, sourceCount);
    channel.valueCount = step.size();
    channel.cornerValue = std::move(childValues);
}

void projectToLimit(Channel& channel, const Faces& faces, int sourceCount, int cornerSteps) {
    const auto topology = analyze(faces, channel);
    channel.weights = compose(limitStep(faces, channel, topology, cornerSteps), channel.weights, sourceCount);
}

// Corner values of a blendable attribute: corners at one vertex whose values agree within a small
// tolerance share a value, as Blender joins UVs. Like Blender, two-component attributes such as UVs
// also keep apart the corners of faces that wind in opposite directions in attribute space.
template <typename T>
void matchCornerValues(const PolygonMesh& mesh, const Faces& faces, std::string_view name, Channel& channel,
                       std::vector<int>& firstCorner) {
    const T* data = mesh.corners.data<T>(name);
    std::vector<bool> winding(faces.count(), false);
    if constexpr (std::is_same_v<T, Vec2f>) {
        for (int f = 0; f < faces.count(); ++f) {
            double area = 0;
            for (int c = faces.offsets[f]; c < faces.offsets[f + 1]; ++c) {
                const auto& a = data[faces.prev(c)];
                const auto& b = data[c];
                area -= (double(b.x) - a.x) * (double(b.y) + a.y);
            }
            winding[f] = area > 0;
        }
    }
    auto same = [](const T& a, const T& b) {
        if constexpr (std::is_floating_point_v<T>) {
            return std::abs(a - b) < T(1e-4);
        } else {
            constexpr int components = sizeof(T) / sizeof(float);
            const auto* x = reinterpret_cast<const float*>(&a);
            const auto* y = reinterpret_cast<const float*>(&b);
            for (int i = 0; i < components; ++i)
                if (std::abs(x[i] - y[i]) >= 1e-4f) return false;
            return true;
        }
    };
    channel.cornerValue.assign(mesh.numCorners(), -1);
    for (int v = 0; v < mesh.numVertices(); ++v) {
        const int first = channel.valueCount;
        for (int k = mesh.v2c_ofs[v]; k < mesh.v2c_ofs[v + 1]; ++k) {
            const int c = mesh.v2c_idx[k];
            int value = first;
            while (value < channel.valueCount &&
                   !(same(data[firstCorner[value]], data[c]) &&
                     winding[faces.faceOfCorner[firstCorner[value]]] == winding[faces.faceOfCorner[c]]))
                ++value;
            if (value == channel.valueCount) {
                firstCorner.push_back(c);
                ++channel.valueCount;
            }
            channel.cornerValue[c] = value;
        }
    }
}

Channel cornerAttributeChannel(const PolygonMesh& mesh, const Faces& faces, std::string_view name,
                               const Rules& rules) {
    Channel channel;
    channel.rules = rules;
    std::vector<int> firstCorner;
    const bool matched = visitBlendable(mesh.corners, name, [&]<typename T>(std::type_identity<T>) {
        matchCornerValues<T>(mesh, faces, name, channel, firstCorner);
    });
    if (!matched) throw std::logic_error("corner attribute is not blendable");
    for (const int corner : firstCorner) {
        channel.weights.add(corner, 1);
        channel.weights.endRow();
    }
    return channel;
}

// Each corner of a channel as weights of the channel's sources.
RowWeights cornerRows(const Channel& channel) {
    RowWeights rows;
    for (const int value : channel.cornerValue) {
        for (int k = channel.weights.offsets[value]; k < channel.weights.offsets[value + 1]; ++k)
            rows.add(channel.weights.sources[k], channel.weights.weights[k]);
        rows.endRow();
    }
    return rows;
}

RowWeights identity(int count) {
    RowWeights rows;
    for (int i = 0; i < count; ++i) {
        rows.add(i, 1);
        rows.endRow();
    }
    return rows;
}

} // namespace

Subdivision subdivideMesh(const PolygonMesh& mesh, const SubdivisionOptions& options) {
    if (options.levels <= 0) return {mesh, identity(mesh.numVertices())};
    const int vertexCount = mesh.numVertices();
    const int cornerCount = mesh.numCorners();
    if (mesh.numLoops() != mesh.numPolygons())
        throw std::invalid_argument("subdivision does not support polygons with holes");
    double finalCorners = cornerCount;
    for (int level = 0; level < options.levels; ++level) finalCorners *= 4;
    if (finalCorners > std::numeric_limits<int>::max() / 2)
        throw std::length_error("subdivision would produce too many corners");

    Faces faces;
    faces.faceOfCorner.resize(cornerCount);
    const auto c2v = mesh.c2v();
    for (int f = 0; f < mesh.numPolygons(); ++f) {
        const int loop = mesh.p2l_ofs[f];
        if (mesh.p2l_ofs[f + 1] != loop + 1)
            throw std::invalid_argument("subdivision does not support polygons with holes");
        const int begin = mesh.l2c_ofs[loop], end = mesh.l2c_ofs[loop + 1];
        if (begin != faces.offsets.back() || end - begin < 3)
            throw std::invalid_argument("subdivision needs polygons of at least three ordered corners");
        for (int c = begin; c < end; ++c) {
            if (c2v[c] < 0 || c2v[c] >= vertexCount)
                throw std::invalid_argument("subdivision found a corner with an invalid vertex");
            faces.faceOfCorner[c] = f;
        }
        faces.offsets.push_back(end);
    }
    if (faces.cornerCount() != cornerCount)
        throw std::invalid_argument("subdivision found corners outside any polygon");

    const bool smooth = options.scheme == SubdivisionScheme::catmullClark;
    Channel vertices;
    vertices.rules = {smooth, true, options.keepCorners};
    vertices.valueCount = vertexCount;
    vertices.cornerValue.assign(c2v, c2v + cornerCount);
    vertices.weights = identity(vertexCount);

    // Corner attributes that are only interpolated share one channel in which every corner is distinct.
    Channel linear;
    linear.rules = {false, false, false};
    linear.valueCount = cornerCount;
    linear.cornerValue.resize(cornerCount);
    for (int c = 0; c < cornerCount; ++c) linear.cornerValue[c] = c;
    linear.weights = identity(cornerCount);

    std::vector<std::string> names;
    for (const auto& name : mesh.corners.attributes())
        if (name != "vertex") names.emplace_back(name);
    std::ranges::sort(names);
    std::vector<std::pair<std::string, Channel>> smoothed;
    for (const auto& name : names)
        if (smooth && options.smoothCornerAttributes && isBlendable(mesh.corners, name))
            smoothed.emplace_back(name, cornerAttributeChannel(mesh, faces, name, {true, false, false}));

    // Where each corner's outgoing edge lies on a source edge, and the source polygon of each face.
    std::vector<int> cornerEdge(mesh.c2e.begin(), mesh.c2e.end());
    std::vector<int> faceOrigin(mesh.numPolygons());
    for (int f = 0; f < mesh.numPolygons(); ++f) faceOrigin[f] = f;

    for (int level = 0; level < options.levels; ++level) {
        advance(vertices, faces, vertexCount);
        advance(linear, faces, cornerCount);
        for (auto& [name, channel] : smoothed) advance(channel, faces, cornerCount);
        std::vector<int> childEdge(4 * static_cast<size_t>(faces.cornerCount()), -1);
        std::vector<int> childOrigin(faces.cornerCount());
        for (int c = 0; c < faces.cornerCount(); ++c) {
            childEdge[4 * c + 0] = cornerEdge[c];
            childEdge[4 * c + 3] = cornerEdge[faces.prev(c)];
            childOrigin[c] = faceOrigin[faces.faceOfCorner[c]];
        }
        cornerEdge = std::move(childEdge);
        faceOrigin = std::move(childOrigin);
        faces = faces.refined();
    }
    if (smooth && options.limitSurface) {
        const int cornerSteps = options.cornerPatchLevel - options.levels;
        projectToLimit(vertices, faces, vertexCount, cornerSteps);
        for (auto& [name, channel] : smoothed) projectToLimit(channel, faces, cornerCount, 0);
    }

    PolygonMeshData data;
    data.vertices = interpolateAttributes(mesh.vertices, vertices.weights);
    DynamicAttributeSet corners;
    corners.resize(faces.cornerCount());
    auto cornerVertex = corners.addProperty<int>("vertex");
    std::ranges::copy(vertices.cornerValue, cornerVertex.begin());
    const auto linearRows = cornerRows(linear);
    for (const auto& name : names) {
        const auto found = std::ranges::find(smoothed, name, &std::pair<std::string, Channel>::first);
        interpolateAttribute(corners, mesh.corners, name,
                             found == smoothed.end() ? linearRows : cornerRows(found->second));
    }
    data.corners = std::move(corners);
    std::vector<int> loopOrigin(faceOrigin.size());
    for (size_t f = 0; f < faceOrigin.size(); ++f) loopOrigin[f] = mesh.p2l_ofs[faceOrigin[f]];
    data.polygons = mesh.polygons.select(faceOrigin);
    data.loops = mesh.loops.select(loopOrigin);
    data.p2l_ofs.resize(faces.count() + 1);
    data.l2c_ofs = faces.offsets;
    for (int f = 0; f <= faces.count(); ++f) data.p2l_ofs[f] = f;

    Subdivision result{PolygonMesh(std::move(data)), std::move(vertices.weights)};
    std::vector<int> edgeOrigin;
    for (const int corner : result.mesh.e2c_first) edgeOrigin.push_back(cornerEdge[corner]);
    result.mesh.edges = selectOrDefault(mesh.edges, std::move(edgeOrigin));
    return result;
}

} // namespace hotfish::geom
