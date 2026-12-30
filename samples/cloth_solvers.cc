// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "cloth_solvers.hpp"

#include <hotfish/physics.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <bit>
#include <map>
#include <numeric>

namespace cloth_demo {
using namespace hotfish;

namespace {

BufferRegion allocate(ResourceGroup& resources, size_t bytes) {
    return {resources.allocateBuffer(bytes, BufferUsageFlag::Storage | BufferUsageFlag::Writable), 0, bytes};
}

template <class Range>
BufferRegion upload(ResourceGroup& resources, const Range& data) {
    const auto buffer = allocate(resources, std::span(data).size_bytes());
    buffer.buffer->setData(data.begin(), data.end());
    return buffer;
}

template <class T>
auto bytes(const T& data) {
    return std::as_bytes(std::span(&data, 1));
}

uint32_t groups(uint32_t size) { return (size + 63) / 64; }
constexpr uint32_t missing = ~0u;
constexpr float noFloor = -std::numeric_limits<float>::infinity();

// Parallel transport of the material frame along a chain, local Z along the tangent.
std::vector<glm::vec4> frames(std::span<const glm::vec3> points) {
    glm::dquat q(1, 0, 0, 0);
    glm::dvec3 previous(0, 0, 1);
    std::vector<glm::vec4> result;
    for (size_t i = 1; i < points.size(); ++i) {
        const auto tangent = glm::normalize(glm::dvec3(points[i]) - glm::dvec3(points[i - 1]));
        const glm::dquat turn(1 + glm::dot(previous, tangent), glm::cross(previous, tangent));
        q = glm::length(turn) < 1e-10 ? q * glm::dquat(0, 1, 0, 0) : glm::normalize(turn * q);
        result.emplace_back(q.x, q.y, q.z, q.w);
        previous = tangent;
    }
    return result;
}

}  // namespace

tensor::TensorView storage(ResourceGroup& resources, tensor::Shape shape) {
    const size_t size = std::accumulate(shape.begin(), shape.end(), sizeof(float), std::multiplies<>());
    return {{resources.allocateBuffer(size, {}), 0, size}, std::move(shape)};
}

SurfaceIndex::SurfaceIndex(ResourceGroup& resources, std::span<const glm::vec3> points, std::vector<Face> faces,
                           std::span<const Edge> segments, ContactLaw law)
    : state(storage(resources, {uint32_t(points.size()), 3})),
      reference(storage(resources, state.shape())),
      blocks(storage(resources, {uint32_t(points.size()), 3, 3})),
      proximity(physics::proximityPipeline(resources, false)),
      dat(physics::datPipeline(resources)),
      law(law) {
    const uint32_t n = points.size();
    auto lo = points.front(), hi = lo;
    for (auto p : points) {
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }
    const auto extent = hi - lo;
    const float scale = 512 / std::max({extent.x, extent.y, extent.z, 1e-12f});
    // Nearby leaves share ancestors in the implicit binary trees.
    auto morton = [&](auto primitive) {
        glm::vec3 center(0);
        for (auto v : primitive)
            center += points[v] - lo;
        glm::uvec3 cell(center * (scale / primitive.size()));
        uint32_t code = 0;
        for (int bit = 0; bit < 10; ++bit)
            for (int axis = 0; axis < 3; ++axis)
                code |= ((cell[axis] >> bit) & 1u) << (3 * bit + axis);
        return code;
    };
    std::ranges::stable_sort(faces, {}, morton);
    struct Incident {
        uint32_t id = missing, owner = missing, first = missing, second = missing;
    };
    std::map<Edge, Incident> edges;
    std::vector<uint32_t> owner(n, missing);
    auto side = [](Face f, int i) {
        Edge e{f[i], f[(i + 1) % 3]};
        std::ranges::sort(e);
        return e;
    };
    for (uint32_t j = 0; j < faces.size(); ++j) {
        auto f = faces[j];
        for (int i = 0; i < 3; ++i) {
            owner[f[i]] = std::min(owner[f[i]], j);
            auto& edge = edges[side(f, i)];
            edge.owner = std::min(edge.owner, j);
            (edge.first == missing ? edge.first : edge.second) = f[(i + 2) % 3];
        }
    }
    // Free segments have neither opposite corners nor an owner face.
    for (auto e : segments) {
        std::ranges::sort(e);
        if (e[0] == e[1] || e[1] >= n || !edges.try_emplace(e).second)
            throw std::invalid_argument("invalid or duplicate strand edge");
    }
    std::vector<Edge> order;
    for (const auto& [e, info] : edges)
        order.push_back(e);
    std::ranges::stable_sort(order, {}, morton);
    for (uint32_t i = 0; i < order.size(); ++i)
        edges.at(order[i]).id = i;

    std::vector<uint32_t> data;
    for (auto f : faces) {
        data.insert(data.end(), f.begin(), f.end());
        for (int i = 0; i < 3; ++i)
            data.push_back(edges.at(side(f, i)).id);
    }
    params.edgeData = data.size();
    std::vector<std::vector<uint32_t>> links(n);
    for (auto e : order) {
        auto [id, face, first, second] = edges.at(e);
        data.insert(data.end(), {e[0], e[1], first, second, face});
        for (auto v : e)
            links[v].push_back(id);
    }
    params.vertexData = data.size();
    data.resize(data.size() + n + 1);
    for (uint32_t i = 0; i < n; ++i) {
        data[params.vertexData + i] = data.size();
        data.push_back(owner[i]);
        data.insert(data.end(), links[i].begin(), links[i].end());
    }
    data[params.vertexData + n] = data.size();
    topology = upload(resources, data);
    params.vertices = n;
    params.faces = faces.size();
    params.edges = edges.size();
    params.faceLeaves = std::bit_ceil(params.faces);
    params.edgeLeaves = std::bit_ceil(params.edges);
    params.radius = law.radius;
    params.queryRadius = law.queryRadius;
    params.floor = noFloor;
    params.capacity = 64;
    params.relaxation = .9f;
    hierarchy = allocate(resources, 64 * (params.faceLeaves + params.edgeLeaves));
    distances = allocate(resources, 4 * n);
    fractions = allocate(resources, 4 * n);
    cache = allocate(resources, 4 * (2 + 3 * n + (n + params.edges) * (1 + params.capacity)));
    constexpr std::array header{0u, 0u};
    cache.buffer->setData(header.begin(), header.end());
}

tensor::Sequence SurfaceIndex::query(ComputePipeline& pipeline, Parameters p, BufferRegion output,
                                     BufferRegion input) const {
    static_assert(sizeof(Parameters) == 84);
    enum Pass : uint32_t { Seed, Refit, Query, Commit, Check };
    const bool limiting = p.mode == 5;
    using enum ComputeAccess;
    tensor::Sequence seq;
    auto dispatch = [&](Pass pass, uint32_t first, uint32_t second = 0) {
        p.pass = pass;
        p.first = first;
        p.second = second;
        uint32_t count = groups(first) + groups(second);
        if (pass == Seed)
            count += groups(p.vertices);
        std::array bindings{ComputeBinding{state.region(), pass == Commit ? write : read},
                            ComputeBinding{topology, read},
                            ComputeBinding{hierarchy, pass == Refit  ? readWrite
                                                      : pass == Seed ? write
                                                                     : read},
                            ComputeBinding{output, pass == Query  ? readWrite
                                                   : pass == Seed ? write
                                                                  : read},
                            ComputeBinding{distances, pass == Query  ? readWrite
                                                      : pass == Seed ? write
                                                                     : read},
                            ComputeBinding{reference.region(), pass == Seed ? write : read},
                            ComputeBinding{limiting ? input : topology, read},
                            ComputeBinding{limiting ? topology : input, read},
                            ComputeBinding{cache, pass == Refit || pass == Commit ? read : readWrite}};
        seq.appendDispatch(pipeline, bindings, {count, 1, 1}, bytes(p).first(limiting ? 84 : 80));
    };
    dispatch(Check, 1);
    dispatch(Seed, p.faceLeaves, p.edgeLeaves);
    auto a = p.faceLeaves, b = p.edgeLeaves;
    while (std::max(a, b) > 64) {
        a = a > 64 ? a / 64 : 0;
        b = b > 64 ? b / 64 : 0;
        dispatch(Refit, a, b);
    }
    dispatch(Query, p.vertices, p.edges);
    if (limiting)
        dispatch(Commit, p.vertices);
    return seq;
}

tensor::Sequence SurfaceIndex::contacts(const tensor::TensorView& previous, float dt) const {
    auto p = params;
    p.dtSquared = dt * dt;
    p.friction = law.friction;
    p.slip = law.slipSpeed * dt;
    p.stiffness = law.stiffness;
    return query(*proximity, p, blocks.region(), previous.region());
}

tensor::Sequence SurfaceIndex::bounds() const {
    auto p = params;
    p.mode = 1;  // All motion bounds, without contact forces.
    return query(*proximity, p, blocks.region(), topology);
}

tensor::Sequence SurfaceIndex::truncate(const tensor::TensorView& trial) const {
    auto p = params;
    p.mode = 5;  // Planar Divide and Truncate
    return query(*dat, p, fractions, trial.region());
}

uint32_t SurfaceIndex::mixedContacts(Device& device, uint32_t split) const {
    auto scratch = device.addResourceGroup();
    auto p = params;
    p.mode = 4;  // OGC-filtered pairs
    p.pairCapacity = 4096;
    const size_t size = 256 + p.pairCapacity * 48;
    auto* pairs = scratch->allocateBuffer(size, BufferUsageFlag::Storage | BufferUsageFlag::Shared);
    query(*physics::proximityPipeline(*scratch, true), p, {pairs, 0, size}, topology).run(device);
    uint32_t count;
    pairs->getData(0, reinterpret_cast<char*>(&count), sizeof(count));
    if (count > p.pairCapacity)
        throw std::runtime_error("contact diagnostic overflow");
    std::vector<std::array<uint32_t, 4>> rows(count);
    if (count)
        pairs->getData(256, reinterpret_cast<char*>(rows.data()), count * sizeof(rows.front()));
    return std::ranges::count_if(rows, [split](auto row) {
        auto [lo, hi] = std::ranges::minmax(row);
        return lo < split && split <= hi;
    });
}

tensor::Sequence SpringMesh::sweep(ResourceGroup& resources, float dt, const tensor::TensorView& positions,
                                   const tensor::TensorView& previous, const tensor::TensorView& goal,
                                   const tensor::TensorView& blocks) const {
    const uint32_t degree = std::ranges::max_element(links, {}, [](const auto& row) { return row.size(); })->size();
    std::vector<uint32_t> neighbors, order;
    std::vector<glm::vec3> properties;
    for (uint32_t i = 0; i < links.size(); ++i) {
        for (auto s : links[i]) {
            neighbors.push_back(s.neighbor);
            properties.emplace_back(s.rest, s.stiffness, s.damping);
        }
        neighbors.resize((i + 1) * degree, i);
        properties.resize((i + 1) * degree, glm::vec3(0));
    }
    for (const auto& color : colors)
        order.insert(order.end(), color.begin(), color.end());
    using enum ComputeAccess;
    // The last two motion-bound inputs are unused. DAT limits the joined trial instead.
    const std::array bindings{ComputeBinding{positions.region(), readWrite},
                              ComputeBinding{previous.region(), read},
                              ComputeBinding{goal.region(), read},
                              ComputeBinding{upload(resources, neighbors), read},
                              ComputeBinding{upload(resources, properties), read},
                              ComputeBinding{blocks.region(), read},
                              ComputeBinding{previous.region(), read},
                              ComputeBinding{previous.region(), read},
                              ComputeBinding{upload(resources, order), read}};
    auto* pipeline = physics::vertexPipeline(resources);
    tensor::Sequence seq;
    uint32_t offset = 0;
    for (const auto& color : colors) {
        struct Step {
            uint32_t count, degree, offset;
            float dt, friction, floor;
            uint32_t limit;
        } step{uint32_t(color.size()), degree, offset, dt, 0, noFloor, 0};
        seq.appendDispatch(*pipeline, bindings, {groups(step.count), 1, 1}, bytes(step));
        offset += step.count;
    }
    return seq;
}

Strand::Strand(ResourceGroup& resources, std::span<const glm::vec3> rest, std::span<const glm::vec3> pose,
               float density, float stretch, float bend, float dt)
    : positions(storage(resources, {uint32_t(rest.size()), 3})),
      orientations(storage(resources, {uint32_t(rest.size() - 1), 4})),
      goal(storage(resources, positions.shape())),
      blocks(storage(resources, {uint32_t(rest.size()), 3, 3})) {
    const uint32_t n = rest.size(), m = n - 1;
    const auto initial = frames(pose);
    orientations.region().buffer->setData(initial.begin(), initial.end());
    std::vector<Edge> edges;
    std::vector<float> measures(n + m);
    for (uint32_t i = 0; i < m; ++i) {
        edges.push_back({i, i + 1});
        const float length = glm::distance(rest[i], rest[i + 1]);
        measures[n + i] = length;
        measures[i] += .5f * density * length;
        measures[i + 1] += .5f * density * length;
    }
    // Vertex rows list incident segments. Segment rows list neighboring frames.
    std::vector<uint32_t> links(n + m + 1);
    for (uint32_t i = 0; i < n; ++i) {
        links[i] = links.size();
        if (i)
            links.push_back(i - 1);
        if (i < m)
            links.push_back(i);
    }
    for (uint32_t i = 0; i < m; ++i) {
        links[n + i] = links.size();
        if (i)
            links.push_back(i - 1);
        if (i + 1 < m)
            links.push_back(i + 1);
    }
    const uint32_t start = links[n + m] = links.size();
    for (uint32_t count : {n, m})
        for (uint32_t color : {0u, 1u})
            for (uint32_t i = color; i < count; i += 2)
                links.push_back(i);

    using enum ComputeAccess;
    std::array bindings{ComputeBinding{positions.region(), readWrite},
                        ComputeBinding{orientations.region(), read},
                        ComputeBinding{upload(resources, edges), read},
                        ComputeBinding{upload(resources, frames(rest)), read},
                        ComputeBinding{upload(resources, measures), read},
                        ComputeBinding{upload(resources, links), read},
                        ComputeBinding{goal.region(), read},
                        ComputeBinding{blocks.region(), read},
                        ComputeBinding{upload(resources, std::array{stretch, bend}), read}};
    auto* pipeline = physics::rodPipeline(resources);
    uint32_t offset = start;
    for (uint32_t rotate : {0u, 1u}) {
        auto& seq = rotate ? orientationSweep : positionSweep;
        bindings[0].access = rotate ? read : readWrite;
        bindings[1].access = rotate ? readWrite : read;
        const auto count = rotate ? m : n;
        for (uint32_t size : {(count + 1) / 2, count / 2}) {
            struct Step {
                uint32_t count, offset, vertices, orientation;
                float dtSquared;
                uint32_t useBlocks, refinements;
            } step{size, offset, n, rotate, dt * dt, 1 - rotate, 0};
            seq.appendDispatch(*pipeline, bindings, {groups(size), 1, 1}, bytes(step));
            offset += size;
        }
    }
}

}  // namespace cloth_demo
