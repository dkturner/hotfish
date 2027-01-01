// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/physics.hpp>
#include "common.hpp"
#include "physics_fabric.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <set>
#include <type_traits>
#include <unordered_map>

extern "C" {
extern uint8_t physics_rods_backward_comp_spv_data[];
extern unsigned physics_rods_backward_comp_spv_size;
extern uint8_t physics_rods_comp_spv_data[];
extern unsigned physics_rods_comp_spv_size;
extern uint8_t physics_dat_comp_spv_data[];
extern unsigned physics_dat_comp_spv_size;
extern uint8_t physics_surface_sdf_comp_spv_data[];
extern unsigned physics_surface_sdf_comp_spv_size;
extern uint8_t physics_pairs_backward_comp_spv_data[];
extern unsigned physics_pairs_backward_comp_spv_size;
extern uint8_t physics_pairs_comp_spv_data[];
extern unsigned physics_pairs_comp_spv_size;
extern uint8_t physics_candidates_comp_spv_data[];
extern unsigned physics_candidates_comp_spv_size;
extern uint8_t physics_particles_comp_spv_data[];
extern unsigned physics_particles_comp_spv_size;
extern uint8_t physics_proximity_comp_spv_data[];
extern unsigned physics_proximity_comp_spv_size;
extern uint8_t physics_vertex_comp_spv_data[];
extern unsigned physics_vertex_comp_spv_size;
extern uint8_t physics_comp_spv_data[];
extern unsigned physics_comp_spv_size;
extern uint8_t physics_rigid_comp_spv_data[];
extern unsigned physics_rigid_comp_spv_size;
extern uint8_t physics_busy_comp_spv_data[];
extern unsigned physics_busy_comp_spv_size;
extern uint8_t physics_kinematic_comp_spv_data[];
extern unsigned physics_kinematic_comp_spv_size;
}

namespace hotfish::physics {

ComputePipeline* surfaceSdfPipeline(ResourceGroup& resources) {
    return resources.addComputePipeline(Shader(physics_surface_sdf_comp_spv_data, physics_surface_sdf_comp_spv_size), 9, 76);
}

ComputePipeline* candidatePipeline(ResourceGroup& resources) {
    return resources.addComputePipeline(Shader(physics_candidates_comp_spv_data, physics_candidates_comp_spv_size), 7, 24);
}

ComputePipeline* particlePipeline(ResourceGroup& resources) {
    return resources.addComputePipeline(Shader(physics_particles_comp_spv_data, physics_particles_comp_spv_size), 7, 20);
}

ComputePipeline* proximityPipeline(ResourceGroup& resources, bool emitPairs) {
    if (emitPairs)
        return resources.addComputePipeline(Shader(physics_pairs_comp_spv_data, physics_pairs_comp_spv_size), 10, 84);
    return resources.addComputePipeline(Shader(physics_proximity_comp_spv_data, physics_proximity_comp_spv_size), 10, 84);
}

ComputePipeline* pairAdjointPipeline(ResourceGroup& resources) {
    return resources.addComputePipeline(Shader(physics_pairs_backward_comp_spv_data,
                                               physics_pairs_backward_comp_spv_size), 4, 12);
}

ComputePipeline* datPipeline(ResourceGroup& resources) {
    return resources.addComputePipeline(Shader(physics_dat_comp_spv_data, physics_dat_comp_spv_size), 9, 84);
}

ComputePipeline* rodPipeline(ResourceGroup& resources, bool backward) {
    if (backward)
        return resources.addComputePipeline(Shader(physics_rods_backward_comp_spv_data,
                                                   physics_rods_backward_comp_spv_size), 15, 28);
    return resources.addComputePipeline(Shader(physics_rods_comp_spv_data, physics_rods_comp_spv_size), 9, 28);
}

ComputePipeline* vertexPipeline(ResourceGroup& resources) {
    return resources.addComputePipeline(Shader(physics_vertex_comp_spv_data, physics_vertex_comp_spv_size), 9, 28);
}
namespace {

using Flag = BufferUsageFlag;
using Word = std::array<uint32_t, 4>;
using Index = uint32_t;
constexpr Index absent = std::numeric_limits<Index>::max();
constexpr Index samplesPerPair = 8;
// Matches the flags and history layout in physics.comp.
constexpr Index probeTree = 4, continuous = 8, warmStart = 16, externalLoads = 32;
constexpr Index softPairsFlag = 64, selfContactFlag = 128, solidFlag = 256, witnessFlag = 512;
constexpr Index historyWords = 1 + 4 * samplesPerPair;

using detail::JointDefinition;
using detail::JointFrame;
using detail::Motion;
using detail::RigidDefinition;

struct Element {
    std::array<Index, 4> vertices;
    std::array<glm::vec3, 4> gradients{};
    float measure; // Rest area times thickness, volume, or hinge weight.
    float restAngle = 0;
    Index kind = 0; // Membrane, tetrahedron, hinge.
};

struct SoftDefinition {
    std::vector<glm::vec3> vertices;
    std::vector<std::array<Index, 3>> faces;
    std::vector<float> masses;
    std::vector<Element> elements;
    ContactMaterial contact;
    float thickness;
    glm::vec4 coefficients;
    ElasticLaw law = ElasticLaw::StVK;
};

struct SoftRange {
    Index first, count;
    Index firstStrainElement, strainElementCount;
    float thickness;
    ElasticLaw law;
    float damping;
};

// Two packed (handle, x, y, z) endpoints, matching the shader's word layout.
struct ReportEndpoint {
    Index handle;
    Vec3 point;
};
struct ReportRow {
    ReportEndpoint a, b;
    float impactFraction;
};
static_assert(sizeof(ReportRow) == 9 * sizeof(Index));

size_t reportRowsOffset(Index batch, Index capacity, Index instance) {
    return size_t(batch) * sizeof(Index) + size_t(instance) * capacity * sizeof(ReportRow);
}

glm::vec3 asGlm(Vec3 v) { return {v[0], v[1], v[2]}; }
Vec3 asArray(glm::vec3 v) { return {v.x, v.y, v.z}; }
glm::quat asGlm(Quaternion q) { return {q[3], q[0], q[1], q[2]}; }

template <typename Range>
bool finite(const Range& values) {
    return std::ranges::all_of(values, [](float x) { return std::isfinite(x); });
}

glm::mat3 inverseInertia(const MassProperties& mass) {
    const auto [x, y, z] = mass.inertia;
    const auto [xy, xz, yz] = mass.inertiaProducts;
    const glm::dmat3 inertia(x, xy, xz, xy, y, yz, xz, yz, z);
    if (!finite(mass.inertia) || !finite(mass.inertiaProducts) || !(x > 0) ||
        !(double(x) * y > double(xy) * xy) || !(glm::determinant(inertia) > 0))
        throw std::invalid_argument("rigid inertia must be finite and positive definite");
    const glm::mat3 inverse(glm::inverse(inertia));
    for (int col = 0; col < 3; ++col)
        for (int row = 0; row < 3; ++row)
            if (!std::isfinite(inverse[col][row]))
                throw std::invalid_argument("rigid inverse inertia exceeds float32 range");
    return inverse;
}

Pose checkedPose(Pose pose) {
    if (!finite(pose.position) || !finite(pose.orientation))
        throw std::invalid_argument("physics pose must be finite");
    const auto q = asGlm(pose.orientation);
    const float norm = glm::length(q);
    if (!(norm > 0) || !std::isfinite(norm))
        throw std::invalid_argument("physics orientation must be a nonzero quaternion");
    pose.orientation = {q.x / norm, q.y / norm, q.z / norm, q.w / norm};
    return pose;
}

void checkPositive(float value, const char* name) {
    if (!(value > 0) || !std::isfinite(value))
        throw std::invalid_argument(std::string(name) + " must be positive and finite");
}

void checkContact(ContactMaterial contact) {
    if (!(contact.friction >= 0) || !std::isfinite(contact.friction))
        throw std::invalid_argument("friction must be nonnegative and finite");
}

glm::vec4 elasticity(float young, float poisson, float thickness) {
    checkPositive(young, "Young's modulus");
    if (!(poisson > -1 && poisson < 0.5f))
        throw std::invalid_argument("Poisson's ratio must be between -1 and 0.5");
    const float mu = young / (2 * (1 + poisson));
    const float lambda = thickness > 0 ? young * poisson / (1 - poisson * poisson)
                                       : 2 * mu * poisson / (1 - 2 * poisson);
    const float bending = young * thickness * thickness * thickness / (12 * (1 - poisson * poisson));
    if (!std::isfinite(mu) || !std::isfinite(lambda) || !std::isfinite(bending))
        throw std::invalid_argument("elastic coefficients exceed float32 range");
    return {lambda, mu, bending, 0};
}

void checkCollider(const Collider& collider) {
    if (const auto* box = std::get_if<Box>(&collider)) {
        for (const float side : box->size)
            checkPositive(side, "box size");
    } else if (const auto* sphere = std::get_if<Sphere>(&collider)) {
        checkPositive(sphere->radius, "sphere radius");
    }
}

Index indexOf(uint64_t size) {
    if (size >= absent)
        throw std::length_error("physics model exceeds 32-bit GPU indexing");
    return static_cast<Index>(size);
}

// Reserve without changing logical contents, so multi-table model edits can commit together.
template<class T>
void reserveAppend(std::vector<T>& output, size_t extra) {
    const auto total = indexOf(output.size() + extra);
    if (total > output.capacity())
        output.reserve(std::max<size_t>(total, std::min<size_t>(absent - 1, 2 * output.size())));
}

Word pack(float x, float y, float z, float w) {
    return {std::bit_cast<Index>(x), std::bit_cast<Index>(y), std::bit_cast<Index>(z), std::bit_cast<Index>(w)};
}

Word pack(glm::vec3 v, float w = 0) { return pack(v.x, v.y, v.z, w); }

struct Parameters {
    Word counts, offsets, extra, batch, steps;
    std::array<float, 4> timing;
    Word joints, search;
};
static_assert(sizeof(Parameters) == 128);
static_assert(sizeof(glm::vec4) == 16);

class RepeatedStep {
public:
    std::array<ComputeBinding, 13> bindings;
    ComputePipeline* pipeline;
    std::array<ComputeBinding, 6> targetBindings{};
    std::array<Index, 6> targetParameters{};
    ComputePipeline* targetPipeline = nullptr;
    std::vector<Index> colorEnds;
    std::shared_ptr<detail::FabricPass> fabric;

    std::array<ComputeBinding, 11> fabricBindings() const {
        return {bindings[0],
                bindings[1],
                bindings[2],
                bindings[3],
                ComputeBinding{fabric->data, ComputeAccess::read},
                ComputeBinding{fabric->targets, ComputeAccess::readWrite},
                ComputeBinding{fabric->weights, ComputeAccess::readWrite},
                ComputeBinding{fabric->multipliers, ComputeAccess::readWrite},
                ComputeBinding{bindings[9].region, ComputeAccess::read},
                bindings[3],
                ComputeBinding{fabric->coefficients, ComputeAccess::read}};
    }

    static std::array<uint32_t, 3> workgroups(uint32_t invocations) {
        const auto groups = (invocations - 1) / 32 + 1;
        const auto x = std::min(groups, 65535u);
        return {x, (groups - 1) / x + 1, 1};
    }

    ComputeDispatch command(const Parameters& parameters) const {
        return {pipeline, bindings, std::as_bytes(std::span(&parameters, 1)), workgroups(parameters.batch[3])};
    }

    decltype(auto) advance(const Parameters& parameters, auto&& run) const {
        auto checkpoint = parameters, restore = parameters;
        checkpoint.search[3] = 1;
        restore.search[3] = 2;
        const bool needsBackup = parameters.search[2] != 0;
        const auto prepare = [&](auto append) {
            if (needsBackup) append(command(checkpoint));
            if (targetBindings[0].region.buffer)
                append(ComputeDispatch{targetPipeline, targetBindings, std::as_bytes(std::span(targetParameters)),
                                       workgroups(targetParameters[0])});
        };
        if (!fabric && colorEnds.empty()) {
            std::array<ComputeDispatch, 4> passes;
            size_t count = 0;
            prepare([&](ComputeDispatch pass) { passes[count++] = pass; });
            passes[count++] = command(parameters);
            if (needsBackup) passes[count++] = command(restore);
            return run(std::span<const ComputeDispatch>(passes.data(), count));
        }
        std::vector<ComputeDispatch> passes;
        std::deque<Parameters> constants; // Stable addresses until the batch is recorded.
        prepare([&](ComputeDispatch pass) { passes.push_back(pass); });
        // Ordered dispatches supply the device-wide barrier between colors.
        const auto emit = [&](Index mode, Index start, Index count = 1) {
            auto& pc = constants.emplace_back(parameters);
            pc.search[3] = mode;
            pc.batch[2] = start;
            pc.batch[3] = count;
            passes.push_back(command(pc));
        };
        // The same interpolation and projection passes bracket either AVBD schedule.
        std::array<ComputeBinding, 11> storage{};
        std::vector<std::array<Index, 8>> uniforms;
        if (fabric) {
            storage = fabricBindings();
            for (Index mode = 0; mode < 9; ++mode)
                uniforms.push_back({parameters.counts[0], parameters.counts[1], parameters.batch[1],
                                    parameters.steps[0], mode, std::bit_cast<Index>(parameters.timing[3]),
                                    parameters.offsets[2], parameters.search[2]});
        }
        auto fabricPass = [&](Index mode, Index groups = 1) {
            const auto y = std::min(groups, 65535u);
            passes.push_back({mode >= 5 ? fabric->elastic : fabric->pipeline,
                              storage,
                              std::as_bytes(std::span(uniforms[mode])),
                              {parameters.batch[0], y, (groups - 1) / y + 1}});
        };
        for (Index step = 0; step < parameters.steps[1]; ++step) {
            if (fabric && fabric->realCount < parameters.counts[0]) fabricPass(0);
            if (colorEnds.empty()) {
                // Modes 7 and 8 run one substep, clearing counters only for the first.
                emit(step ? 8 : 7, 0, parameters.batch[0]);
            } else {
                emit(3, step);  // Prediction, contact generation and indexing.
                for (Index iteration = 0; iteration < parameters.steps[0]; ++iteration) {
                    Index first = 0;
                    for (const auto end : colorEnds) {
                        emit(4, first, end - first);
                        first = end;
                    }
                    emit(iteration + 1 == parameters.steps[0] ? 6 : 5, step);
                }
            }
            if (fabric) {
                fabricPass(1);
                if (fabric->elastic) {
                    for (Index sweep = 0; sweep < parameters.steps[0]; ++sweep) {
                        fabricPass(5, fabric->realCount);  // Linearise once per Newton step.
                        for (Index i = 0; i < fabric->linearIterations; ++i) {
                            fabricPass(6, fabric->realCount);  // Apply the full tangent.
                            fabricPass(i + 1 == fabric->linearIterations ? 8 : 7);
                        }
                    }
                }
                fabricPass(4);
            }
        }
        if (needsBackup) passes.push_back(command(restore));
        return run(std::span<const ComputeDispatch>(passes));
    }
};

struct SearchLeaf {
    Index id;
    glm::dvec3 center;
};

// Greedy coloring for the multi-dispatch solver. Unlike ordered waves,
// colors can reorder adjacent vertices to keep the dispatch count small.
std::vector<Index> packVertexColors(std::vector<Word>& vertices, const std::vector<Word>& elements,
                                    const std::vector<std::vector<Index>>& incidence) {
    std::vector<Index> colors(incidence.size(), absent), used(incidence.size(), absent), ends;
    std::vector<std::vector<Index>> groups;
    for (Index v = 0; v < incidence.size(); ++v) {
        for (auto e : incidence[v])
            for (auto other : elements[6*e])
                if (other < v) used[colors[other]] = v;
        Index color = 0;
        while (used[color] == v) ++color;
        colors[v] = color;
        if (color == groups.size()) groups.emplace_back();
        groups[color].push_back(v);
    }
    Index end = 0;
    for (const auto& group : groups) {
        for (auto v : group) vertices[2*end++ + 1][2] = v;
        ends.push_back(end);
    }
    return ends;
}

// Membranes, tetrahedra and bending hinges supply every vertex dependency.
// A soft collision reads a face of one of these elements, and an attachment
// reads a single vertex. Both see rigid poses held fixed for the vertex sweep.
void packVertexWaves(std::vector<Word>& vertices, const std::vector<std::vector<Index>>& incidence,
                     size_t elementCount) {
    std::vector<Index> nextWave(elementCount);
    std::vector<std::vector<Index>> waves;
    for (Index vertex = 0; vertex < incidence.size(); ++vertex) {
        Index wave = 0;
        if (std::bit_cast<float>(vertices[2 * vertex][3]) > 0) {
            for (const auto e : incidence[vertex]) wave = std::max(wave, nextWave[e]);
            for (const auto e : incidence[vertex]) nextWave[e] = wave + 1;
        }
        if (wave == waves.size()) waves.emplace_back();
        waves[wave].push_back(vertex);
    }
    Index end = 0;
    // The unused lanes of the incidence headers store the packed vertex IDs
    // in z and the exclusive end of each wave in w.
    for (size_t wave = 0; wave < waves.size(); ++wave) {
        for (const auto vertex : waves[wave]) {
            vertices[2 * end + 1][2] = vertex;
            ++end;
        }
        vertices[2 * wave + 1][3] = end;
    }
}

// Each trilinear partial is a convex combination of parallel edge slopes.
float gradientBound(const geom::SignedDistanceField& field) {
    const auto [nx, ny, nz] = field.size();
    const auto v = field.values();
    glm::dvec3 slope(0);
    for (Index z = 0; z < nz; ++z)
        for (Index y = 0; y < ny; ++y)
            for (Index x = 0; x < nx; ++x) {
                const Index i = x + nx * (y + ny * z);
                const auto difference = [&](Index stride) { return std::abs(double(v[i]) - v[i-stride]); };
                if (x) slope.x = std::max(slope.x, difference(1));
                if (y) slope.y = std::max(slope.y, difference(nx));
                if (z) slope.z = std::max(slope.z, difference(nx*ny));
            }
    return std::max(1.f, float(glm::length(slope) / field.voxelSize()));
}

// Stackless, body-local tree. Each header stores a bounding box, the
// subtree's word count and a leaf count. Leaves hold contiguous probes.
void appendProbeTree(std::vector<Word>& words, std::span<Vec3> points) {
    const auto start = indexOf(words.size());
    auto lo = asGlm(points.front()), hi = lo;
    for (const auto& p : points) {
        lo = glm::min(lo, asGlm(p));
        hi = glm::max(hi, asGlm(p));
    }
    words.push_back(pack(lo));
    words.push_back(pack(hi));
    if (points.size() <= 16) {
        words[start+1][3] = indexOf(points.size());
        for (const auto& p : points) words.push_back(pack(asGlm(p)));
    } else {
        const auto d = hi - lo;
        const int axis = d.x >= d.y && d.x >= d.z ? 0 : (d.y >= d.z ? 1 : 2);
        const auto middle = points.size() / 2;
        std::nth_element(points.begin(), points.begin() + middle, points.end(), [axis](const auto& a, const auto& b) {
            return a[axis] == b[axis] ? a < b : a[axis] < b[axis];
        });
        appendProbeTree(words, points.first(middle));
        appendProbeTree(words, points.subspan(middle));
    }
    words[start][3] = indexOf(words.size() - start);
}

void appendSearchTree(std::vector<Word>& nodes, std::span<SearchLeaf> leaves) {
    if (leaves.empty()) return;
    const auto id = indexOf(nodes.size());
    nodes.push_back({absent, 0, 0, 0});
    if (leaves.size() == 1) {
        nodes[id] = {leaves.front().id, 0, indexOf(nodes.size()), leaves.front().id};
        return;
    }

    auto lo = leaves.front().center, hi = lo;
    for (const auto& leaf : leaves) {
        lo = glm::min(lo, leaf.center);
        hi = glm::max(hi, leaf.center);
    }
    const auto extent = hi - lo;
    const int axis = extent.x >= extent.y ? (extent.x >= extent.z ? 0 : 2) : (extent.y >= extent.z ? 1 : 2);
    const auto middle = leaves.size() / 2;
    std::nth_element(leaves.begin(), leaves.begin() + middle, leaves.end(), [axis](const auto& a, const auto& b) {
        if (a.center[axis] == b.center[axis]) return a.id < b.id;
        return a.center[axis] < b.center[axis];
    });
    appendSearchTree(nodes, leaves.first(middle));
    const auto right = indexOf(nodes.size());
    appendSearchTree(nodes, leaves.subspan(middle));
    nodes[id] = {absent, right, indexOf(nodes.size()), std::max(nodes[id + 1][3], nodes[right][3])};
}

BufferRegion upload(ResourceGroup& resources, std::span<const std::byte> data) {
    auto* buffer = resources.allocateBuffer(std::max<std::size_t>(16, data.size()), Flag::Storage | Flag::Writable);
    if (!data.empty())
        buffer->setData(0, reinterpret_cast<const char*>(data.data()), data.size());
    return {buffer, 0, buffer->size()};
}

template <class T>
BufferRegion upload(ResourceGroup& resources, const std::vector<T>& data) {
    return upload(resources, std::as_bytes(std::span(data)));
}

void checkFace(const std::array<Index, 3>& face, std::span<const glm::vec3> vertices) {
    if (std::ranges::any_of(face, [&](Index i) { return i >= vertices.size(); }))
        throw std::invalid_argument("physics triangle index is out of range");
    const auto [a, b, c] = face;
    const float area2 = glm::length(glm::cross(vertices[b] - vertices[a], vertices[c] - vertices[a]));
    if (!(area2 > 1e-12f) || !std::isfinite(area2))
        throw std::invalid_argument("physics surface contains a degenerate triangle");
}

glm::vec3 transform(Pose pose, glm::vec3 p) { return asGlm(pose.orientation) * p + asGlm(pose.position); }

Element membrane(const std::array<Index, 3>& face, std::span<const glm::vec3> points, float thickness) {
    const auto [a, b, c] = face;
    const auto u = points[b] - points[a], v = points[c] - points[a];
    const float length = glm::length(u), area2 = glm::length(glm::cross(u, v));
    const float height = area2 / length;
    const float x = glm::dot(u, v) / length;
    Element element{{a, b, c, absent}};
    element.gradients[1] = {1 / length, -x / (length * height), 0};
    element.gradients[2] = {0, 1 / height, 0};
    element.gradients[0] = -element.gradients[1] - element.gradients[2];
    element.measure = 0.5f * area2 * thickness;
    return element;
}

void addHinges(SoftDefinition& shell) {
    struct Edge { Index a, b, opposite; unsigned uses; };
    std::map<std::pair<Index, Index>, Edge> edges;
    for (const auto& face : shell.faces) {
        for (unsigned i = 0; i < 3; ++i) {
            const auto a = face[i], b = face[(i + 1) % 3], c = face[(i + 2) % 3];
            const auto [it, added] = edges.try_emplace({std::min(a, b), std::max(a, b)}, Edge{a, b, c, 1});
            if (added)
                continue;
            auto& edge = it->second;
            if (++edge.uses > 2 || edge.a != b || edge.b != a)
                throw std::invalid_argument("shell rest mesh must be consistently oriented and edge-manifold");
            const auto p0 = shell.vertices[edge.a], p1 = shell.vertices[edge.b];
            const auto e = p1 - p0;
            const auto raw0 = glm::cross(e, shell.vertices[edge.opposite] - p0);
            const auto raw1 = glm::cross(-e, shell.vertices[c] - p1);
            const auto n0 = glm::normalize(raw0), n1 = glm::normalize(raw1);
            Element hinge{{edge.a, edge.b, edge.opposite, c}};
            hinge.kind = 2;
            hinge.measure = 2 * glm::dot(e, e) / (glm::length(raw0) + glm::length(raw1));
            hinge.restAngle = std::atan2(glm::dot(glm::normalize(e), glm::cross(n0, n1)), glm::dot(n0, n1));
            shell.elements.push_back(hinge);
        }
    }
}

} // namespace

struct Model::Impl {
    Vec3 gravity;
    std::vector<RigidDefinition> rigid;
    std::vector<SoftRange> soft;
    detail::SoftTopology topology;
    detail::FabricModel fabric;
    std::vector<JointDefinition> joints;
    std::vector<detail::BodyPair> exclusions;
    Index motors = 0;

    DeformableBody appendSoft(const SoftDefinition& body);
    void validateDeformables() const;
};

// Build the global rest topology when the body is declared. Both numerical methods
// consume these same vertex numbers, coefficients, pins and attachment endpoints.
DeformableBody Model::Impl::appendSoft(const SoftDefinition& body) {
    const Index material = indexOf(soft.size());
    const Index first = indexOf(topology.vertices.size());
    const Index count = indexOf(body.vertices.size());
    const auto k = body.coefficients;
    std::array<size_t, 3> counts{};
    for (const auto& element : body.elements)
        ++counts[element.kind];
    const Index strainKind = body.thickness > 0 ? 0 : 1;
    const SoftRange range{first, count, indexOf(topology.elements[strainKind].size()),
                          indexOf(counts[strainKind]), body.thickness, body.law, k.w};

    // Reserve every destination before publishing any part of this body.
    reserveAppend(soft, 1);
    reserveAppend(topology.materials, 1);
    reserveAppend(topology.vertices, count);
    reserveAppend(topology.faces, body.faces.size());
    for (size_t kind = 0; kind < counts.size(); ++kind)
        reserveAppend(topology.elements[kind], counts[kind]);

    soft.push_back(range);
    topology.materials.push_back({k.x, k.y, k.z, k.w, body.law});
    for (size_t i = 0; i < count; ++i)
        topology.vertices.push_back({asArray(body.vertices[i]), 1 / body.masses[i]});
    for (const auto& face : body.faces)
        topology.faces.push_back({{first + face[0], first + face[1], first + face[2]},
                                  material, body.contact.friction, .5f * body.thickness});
    for (const auto& element : body.elements) {
        detail::SoftElement global{element.vertices, {}, element.measure, element.restAngle, material};
        for (auto& vertex : global.vertices)
            if (vertex != absent)
                vertex += first;
        std::ranges::transform(element.gradients, global.gradients.begin(), asArray);
        topology.elements[element.kind].push_back(global);
    }
    return DeformableBody(material);
}

void Model::Impl::validateDeformables() const {
    // Pinning can replace an unrepresentable inverse mass before a model is compiled.
    for (const auto& vertex : topology.vertices)
        if (!std::isfinite(vertex.inverseMass))
            throw std::invalid_argument("deformable mass exceeds float32 range");
    for (const auto& link : topology.attachments)
        if (topology.vertices[link.vertex].inverseMass == 0 && rigid[link.rigid].motion != Motion::dynamic)
            throw std::invalid_argument("an attachment needs at least one dynamic endpoint");
}

float detail::inverseInertiaBound(const RigidDefinition& body) {
    if (body.motion != Motion::dynamic)
        return 0.f;
    const auto i = inverseInertia(body.mass);
    return std::max({glm::dot(glm::abs(i[0]), glm::vec3(1)), glm::dot(glm::abs(i[1]), glm::vec3(1)),
                     glm::dot(glm::abs(i[2]), glm::vec3(1))});
}

MassProperties MassProperties::fromMesh(const geom::TriangleMesh& mesh, float mass) {
    checkPositive(mass, "mesh mass");
    const auto validation = mesh.validateSolid();
    if (mesh.numTriangles() == 0 || !validation.valid())
        throw std::invalid_argument("mass properties require a closed, oriented solid");
    const auto vector = [](const auto& p) { return glm::dvec3(p.x, p.y, p.z); };
    const auto bounds = mesh.bounds();
    const auto reference = (vector(bounds.min) + vector(bounds.max)) * 0.5;
    double volume = 0;
    glm::dvec3 first(0);
    glm::dmat3 second(0);
    for (int i = 0; i < mesh.numTriangles(); ++i) {
        const auto triangle = mesh.triangle(i);
        const auto a = vector(triangle.v0()) - reference;
        const auto b = vector(triangle.v1()) - reference;
        const auto c = vector(triangle.v2()) - reference;
        const auto sum = a + b + c;
        const auto dv = glm::dot(a, glm::cross(b, c)) / 6;
        volume += dv;
        first += (dv / 4) * sum;
        second += (dv / 20) * (glm::outerProduct(sum, sum) + glm::outerProduct(a, a) +
                                glm::outerProduct(b, b) + glm::outerProduct(c, c));
    }
    if (!(volume > 0) || !std::isfinite(volume))
        throw std::invalid_argument("mass properties require a positive solid volume");
    const auto localCenter = first / volume;
    const auto center = reference + localCenter;
    const auto cov = second / volume - glm::outerProduct(localCenter, localCenter);
    const auto inertia = double(mass) * (glm::dmat3(cov[0][0] + cov[1][1] + cov[2][2]) - cov);
    MassProperties result{mass, {float(inertia[0][0]), float(inertia[1][1]), float(inertia[2][2])},
                           {float(center.x), float(center.y), float(center.z)},
                           {float(inertia[0][1]), float(inertia[0][2]), float(inertia[1][2])}};
    inverseInertia(result);
    return result;
}

MassProperties MassProperties::fromMesh(const geom::PolygonMesh& mesh, float mass) {
    return fromMesh(mesh.toTriangleMesh(), mass);
}

Model::Model(Vec3 gravity) : impl(std::make_unique<Impl>()) {
    if (!finite(gravity))
        throw std::invalid_argument("gravity must be finite");
    impl->gravity = gravity;
}
Model::~Model() = default;

static tensor::Expr strainEnergy(const tensor::Expr& trace, const tensor::Expr& squareNorm,
                                const tensor::Expr& young, const tensor::Expr& poisson, bool planeStress) {
    const auto mu = young / (2.f * (1.f + poisson));
    const auto lambda = planeStress ? young * poisson / (1.f - poisson * poisson)
                                    : 2.f * mu * poisson / (1.f - 2.f * poisson);
    return 0.5f * lambda * trace * trace + mu * squareNorm;
}

tensor::Expr elasticEnergyDensity(const tensor::Expr& strain, const tensor::Expr& young,
                                  const tensor::Expr& poisson, bool planeStress) {
    const uint32_t diagonalCount = planeStress ? 2 : 3;
    const uint32_t components = planeStress ? 3 : 6;
    if (strain.shape().empty() || strain.shape().back() != components)
        throw std::invalid_argument("elastic strain must have three plane-stress or six solid components");
    const auto axis = uint32_t(strain.shape().size() - 1);
    tensor::Expr trace(0), squareNorm(0);
    for (uint32_t i = 0; i < components; ++i) {
        auto value = tensor::select(strain, axis, i);
        if (i < diagonalCount) {
            trace = trace + value;
            squareNorm = squareNorm + value * value;
        } else {
            squareNorm = squareNorm + 2.f * value * value;
        }
    }
    return strainEnergy(trace, squareNorm, young, poisson, planeStress);
}

std::array<uint32_t, 3> Model::appendRigidAssembly(const Model& assembly) {
    const auto& source = *assembly.impl;
    if (&assembly == this || !source.soft.empty())
        throw std::invalid_argument("expected a separate rigid-only assembly");
    const auto rigidBase = indexOf(impl->rigid.size());
    const auto jointBase = indexOf(impl->joints.size());
    const auto motorBase = impl->motors;
    const auto motors = indexOf(size_t(motorBase) + source.motors);

    reserveAppend(impl->rigid, source.rigid.size());
    reserveAppend(impl->joints, source.joints.size());
    reserveAppend(impl->exclusions, source.exclusions.size());
    // Roll back a failed collider copy before installing joints that refer to it.
    try {
        for (const auto& rigid : source.rigid)
            impl->rigid.push_back(rigid);
    } catch (...) {
        impl->rigid.resize(rigidBase);
        throw;
    }
    static_assert(std::is_nothrow_copy_constructible_v<JointDefinition>);
    for (auto joint : source.joints) {
        if (joint.parent != absent) joint.parent += rigidBase;
        joint.child += rigidBase;
        if (joint.motor != absent) joint.motor += motorBase;
        impl->joints.push_back(joint);
    }
    for (auto [a, b] : source.exclusions)
        impl->exclusions.push_back({a + rigidBase, b + rigidBase});
    impl->motors = motors;
    return {rigidBase, jointBase, motorBase};
}

RigidBody Model::addRigid(Collider collider, float mass, Pose pose, ContactMaterial contact) {
    checkPositive(mass, "rigid mass");
    Vec3 inertia;
    if (const auto* box = std::get_if<Box>(&collider)) {
        const auto [x, y, z] = box->size;
        inertia = {mass * (y * y + z * z) / 12, mass * (z * z + x * x) / 12, mass * (x * x + y * y) / 12};
    } else if (const auto* sphere = std::get_if<Sphere>(&collider)) {
        inertia.fill(0.4f * mass * sphere->radius * sphere->radius);
    } else {
        throw std::invalid_argument("rigid SDF colliders require explicit mass properties");
    }
    return addRigid(std::move(collider), MassProperties{mass, inertia}, pose, contact);
}

RigidBody Model::addRigid(Collider collider, MassProperties mass, Pose pose, ContactMaterial contact) {
    checkCollider(collider);
    checkContact(contact);
    if (std::holds_alternative<Plane>(collider))
        throw std::invalid_argument("a plane must be static or kinematic");
    checkPositive(mass.mass, "rigid mass");
    inverseInertia(mass);
    if (!finite(mass.center) || !std::isfinite(1 / mass.mass))
        throw std::invalid_argument("rigid mass properties exceed float32 range");
    const auto id = RigidBody(indexOf(impl->rigid.size()));
    impl->rigid.push_back({std::move(collider), checkedPose(pose), mass, contact, Motion::dynamic});
    return id;
}

RigidBody Model::addStatic(Collider collider, Pose pose, ContactMaterial contact) {
    checkCollider(collider);
    checkContact(contact);
    const auto id = RigidBody(indexOf(impl->rigid.size()));
    impl->rigid.push_back({std::move(collider), checkedPose(pose), {}, contact, Motion::stationary});
    return id;
}

RigidBody Model::addKinematic(Collider collider, Pose pose, ContactMaterial contact) {
    const auto id = addStatic(std::move(collider), pose, contact);
    impl->rigid.back().motion = Motion::kinematic;
    return id;
}

Joint Model::addJoint(JointType type, std::optional<RigidBody> parent, RigidBody child, Vec3 anchor, Vec3 axis,
                      std::optional<std::array<float, 2>> limits, JointSettings settings) {
    const auto& b = impl->rigid.at(Index(child));
    const auto* a = parent ? &impl->rigid.at(Index(*parent)) : nullptr;
    if ((parent && *parent == child) || (b.motion != Motion::dynamic && (!a || a->motion != Motion::dynamic)))
        throw std::invalid_argument("a joint needs distinct endpoints and at least one dynamic body");
    if (type != JointType::fixed && type != JointType::hinge && type != JointType::slider)
        throw std::invalid_argument("invalid rigid joint type");
    if (!finite(anchor) || !finite(axis))
        throw std::invalid_argument("joint anchor and axis must be finite");
    const float length = glm::length(asGlm(axis));
    checkPositive(length, "joint axis length");
    const auto direction = asGlm(axis) / length;
    const glm::vec3 basis = std::abs(direction.z) < .8f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
    const auto reference = glm::normalize(glm::cross(direction, basis));
    if (limits && (!finite(*limits) || (*limits)[0] > (*limits)[1] || type == JointType::fixed ||
                   (type == JointType::hinge && ((*limits)[0] <= -std::numbers::pi_v<float> ||
                                                  (*limits)[1] >= std::numbers::pi_v<float>))))
        throw std::invalid_argument("joint limits must be ordered and hinge limits must lie within (-pi, pi)");
    const std::array coefficients{settings.stiffness, settings.damping, settings.angularStiffness, settings.angularDamping};
    if (!finite(coefficients) || std::ranges::any_of(coefficients, [](float k) { return k < 0; }))
        throw std::invalid_argument("joint coefficients must be finite and nonnegative");
    const auto frame = [&](Pose pose) {
        const auto inverse = glm::conjugate(asGlm(pose.orientation));
        return JointFrame{asArray(inverse * (asGlm(anchor) - asGlm(pose.position))),
                          asArray(inverse * direction), asArray(inverse * reference)};
    };
    const auto id = Joint(indexOf(impl->joints.size()));
    JointDefinition joint{type, parent ? Index(*parent) : absent, Index(child), frame(a ? a->pose : Pose{}),
                          frame(b.pose), settings, limits};
    reserveAppend(impl->joints, 1);
    if (parent && !settings.collideConnected) {
        const detail::BodyPair pair{std::min(joint.parent, joint.child), std::max(joint.parent, joint.child)};
        const auto pos = std::ranges::lower_bound(impl->exclusions, pair);
        if (pos == impl->exclusions.end() || *pos != pair)
            impl->exclusions.insert(pos, pair);
    }
    impl->joints.push_back(joint);
    return id;
}

uint32_t Model::addMotor(Joint id, float maxEffort) {
    checkPositive(maxEffort, "motor effort");
    auto& joint = impl->joints.at(Index(id));
    if (joint.type == JointType::fixed || joint.motor != absent)
        throw std::invalid_argument("one motor can be attached to a hinge or slider");
    joint.motor = indexOf(impl->motors);
    joint.maxEffort = maxEffort;
    return impl->motors++;
}

uint32_t Model::actionCount() const { return impl->motors; }

std::vector<Pose> Model::rigidRestPoses() const {
    std::vector<Pose> result;
    result.reserve(impl->rigid.size());
    for (const auto& body : impl->rigid)
        result.push_back(body.pose);
    return result;
}

std::vector<Vec3> Model::deformableRestPositions() const {
    std::vector<Vec3> result;
    result.reserve(impl->topology.vertices.size());
    for (const auto& vertex : impl->topology.vertices)
        result.push_back(vertex.rest);
    return result;
}

ParticleResponse Model::resolveParticles(const StateExpressions& state, const tensor::Expr& positions,
    const tensor::Expr& velocities, float dt, float mass, float radius, float friction,
    float restitution, uint32_t sweepSteps) const {
    if (!state.rigid) throw std::invalid_argument("particle contacts require rigid bodies");
    return detail::resolveParticles(impl->rigid, *state.rigid, positions, velocities, dt, mass,
                                    radius, friction, restitution, sweepSteps);
}

ParticleContacts Model::particleContacts(const StateExpressions& state, const tensor::Expr& positions,
    float threshold, float radius) const {
    if (!state.rigid) throw std::invalid_argument("particle contacts require rigid bodies");
    return detail::particleContacts(impl->rigid, *state.rigid, positions, threshold, radius);
}

std::vector<std::array<float, 4>> Model::particleBounds() const {
    std::vector<std::array<float, 4>> result;
    for (const auto& body : impl->rigid) {
        const auto center = asGlm(body.mass.center);
        float radius = -1;
        if (auto sphere = std::get_if<Sphere>(&body.collider))
            radius = sphere->radius + glm::length(center);
        if (auto box = std::get_if<Box>(&body.collider))
            radius = glm::length(.5f * asGlm(box->size) + glm::abs(center));
        if (auto sdf = std::get_if<SDFCollider>(&body.collider)) {
            const auto& field = sdf->field();
            const auto p = field.origin();
            const auto [nx, ny, nz] = field.size();
            const auto lo = glm::vec3(p.x,p.y,p.z) - center;
            const auto hi = lo + field.voxelSize()*glm::vec3(nx-1,ny-1,nz-1);
            radius = glm::length(glm::max(glm::abs(lo),glm::abs(hi))) + sdf->margin();
        }
        result.push_back({center.x,center.y,center.z,radius});
    }
    return result;
}

ParticleContacts Model::indexedParticleContacts(const StateExpressions& state, const tensor::Expr& positions,
    const tensor::Expr& indices, float threshold, float radius) const {
    if (!state.rigid || positions.shape().size() != 2 || indices.shape().size() != 2 ||
        indices.shape()[0] != impl->rigid.size() || indices.dtype() != DType::uint32)
        throw std::invalid_argument("expected packed positions and uint32 (bodies, capacity) indices");
    auto contacts = detail::particleContacts(impl->rigid, *state.rigid, positions, threshold, radius, &indices);
    contacts.particleIndices = indices;
    contacts.particleCount = positions.shape().front();
    return contacts;
}

std::array<tensor::Expr, 4> Model::rigidStep(const tensor::Expr& positions, const tensor::Expr& orientations,
    const tensor::Expr& linearVelocity, const tensor::Expr& angularVelocity, const std::optional<tensor::Expr>& actions,
    float dt, RigidContactSettings contact, const std::optional<tensor::Expr>& frictionScale,
    const std::optional<tensor::Expr>& forces, const std::optional<tensor::Expr>& torques) const {
    if (!impl->soft.empty())
        throw std::invalid_argument("rigid_step accepts rigid-only models");
    return detail::step(impl->rigid, impl->joints, impl->exclusions, impl->motors, impl->gravity, positions, orientations,
                        linearVelocity, angularVelocity, actions, dt, contact, frictionScale, forces, torques).rigid;
}

std::array<tensor::Expr, 6> Model::coupledStep(const std::array<tensor::Expr, 6>& state,
    const std::optional<tensor::Expr>& actions, float dt, RigidContactSettings contact,
    const std::optional<tensor::Expr>& frictionScale, const std::optional<tensor::Expr>& elasticityScale,
    const std::optional<tensor::Expr>& forces, const std::optional<tensor::Expr>& torques) const {
    if (!impl->fabric.panels.empty() || !impl->fabric.constraints.empty())
        throw std::invalid_argument("spline shells and weighted constraints require World stepping");
    if (impl->rigid.empty() || impl->soft.empty())
        throw std::invalid_argument("coupled_step requires rigid and deformable bodies");
    impl->validateDeformables();
    detail::SoftStep soft{impl->topology, state[4], state[5], elasticityScale.value_or(tensor::Expr(1.f))};
    const auto step = detail::step(impl->rigid, impl->joints, impl->exclusions, impl->motors, impl->gravity, state[0], state[1],
                                  state[2], state[3], actions, dt, contact, frictionScale, forces, torques, &soft);
    return {step.rigid[0], step.rigid[1], step.rigid[2], step.rigid[3], step.deformable[0], step.deformable[1]};
}

tensor::Expr Model::jointCoordinates(const tensor::Expr& positions, const tensor::Expr& orientations) const {
    return detail::jointCoordinates(impl->rigid.size(), impl->joints, positions, orientations);
}

DeformableBody Model::addShell(const geom::TriangleMesh& mesh, ElasticMaterial material, float thickness, Pose pose,
                              ContactMaterial contact) {
    checkPositive(material.density, "shell density");
    checkPositive(thickness, "shell thickness");
    if (material.law != ElasticLaw::StVK || material.damping != 0)
        throw std::invalid_argument("Neo-Hookean elasticity and material damping require a solid");
    const auto coefficients = elasticity(material.youngModulus, material.poissonRatio, thickness);
    checkContact(contact);
    pose = checkedPose(pose);
    if (mesh.numTriangles() == 0 || mesh.numVertices() == 0)
        throw std::invalid_argument("shell requires an indexed triangle mesh");
    SoftDefinition shell{{}, {}, {}, {}, contact, thickness, coefficients};
    shell.masses.resize(mesh.numVertices());
    shell.vertices.reserve(mesh.numVertices());
    for (int i = 0; i < mesh.numVertices(); ++i) {
        const auto p = mesh.positions()[i];
        if (!finite(Vec3{p.x, p.y, p.z}))
            throw std::invalid_argument("shell rest positions must be finite");
        shell.vertices.push_back(transform(pose, {p.x, p.y, p.z}));
    }
    for (int i = 0; i < mesh.numTriangles(); ++i) {
        const auto t = mesh.indices()[i];
        const std::array face{Index(t[0]), Index(t[1]), Index(t[2])};
        checkFace(face, shell.vertices);
        const auto element = membrane(face, shell.vertices, thickness);
        for (auto vertex : face)
            shell.masses[vertex] += material.density * element.measure / 3;
        shell.elements.push_back(element);
        shell.faces.push_back(face);
    }
    for (const float mass : shell.masses)
        checkPositive(mass, "shell vertex mass");
    addHinges(shell);
    return impl->appendSoft(shell);
}

DeformableBody Model::addShell(const geom::BSplineSurface& surface, FabricMaterial material, float thickness, Pose pose,
                               ContactMaterial contact, std::array<uint32_t, 2> resolution) {
    checkPositive(thickness, "shell thickness");
    checkContact(contact);
    pose = checkedPose(pose);
    SoftDefinition shell{{}, {}, {}, {}, contact, thickness, glm::vec4(0)};
    auto points = surface.controlPoints();
    for (auto& p : points) {
        shell.vertices.push_back(transform(pose, asGlm(p)));
        p = asArray(shell.vertices.back());
    }
    detail::Panel panel({std::move(points), surface.knotsU(), surface.knotsV(), surface.degree()}, material,
                        indexOf(impl->topology.vertices.size()), contact, thickness, resolution);
    for (auto area : panel.areas) {
        checkPositive(area * material.areaDensity, "control mass");
        shell.masses.push_back(area * material.areaDensity);
    }
    auto body = impl->appendSoft(shell);
    impl->fabric.panels.emplace(Index(body), std::move(panel));
    return body;
}

DeformableBody Model::addShell(const geom::BSplineSurface& surface, ElasticMaterial m, float thickness, Pose pose,
                               ContactMaterial contact, std::array<uint32_t, 2> resolution) {
    if (m.law != ElasticLaw::StVK) throw std::invalid_argument("spline shells require StVK elasticity");
    const auto k = elasticity(m.youngModulus, m.poissonRatio, thickness);
    const float modulus = m.youngModulus * thickness / (1 - m.poissonRatio * m.poissonRatio);
    FabricMaterial material{
        m.density * thickness,   modulus, modulus, k.y * thickness, modulus * thickness * thickness / 12, m.damping, 0,
        modulus * m.poissonRatio};
    return addShell(surface, material, thickness, pose, contact, resolution);
}

const geom::BSplineSurface& Model::panel(DeformableBody body) const {
    return impl->fabric.panels.at(Index(body)).surface;
}

Constraint Model::pinVertices(DeformableBody body, std::span<const uint32_t> indices, std::span<const float> weights,
                              PinSettings settings) {
    auto range = impl->soft.at(Index(body));
    if (!weights.empty() && weights.size() != indices.size())
        throw std::invalid_argument("expected one weight per pinned vertex");
    std::vector<detail::Anchor> rows(indices.size());
    for (size_t j = 0; j < rows.size(); ++j) {
        if (indices[j] >= range.count) throw std::out_of_range("pin vertex is out of range");
        auto i = range.first + indices[j];
        rows[j].controls[i][0] = 1;
        rows[j].target = impl->topology.vertices[i].rest;
        rows[j].pin = settings;
        if (!weights.empty()) rows[j].pin.weight = weights[j];
    }
    return impl->fabric.add(std::move(rows));
}

Constraint Model::pinSurface(DeformableBody body, std::span<const float> weights, PinSettings settings) {
    return attachSurface(body, panel(body).controlPoints(), weights, settings);
}

Constraint Model::attachSurface(DeformableBody body, std::span<const Vec3> targets, std::span<const float> weights,
                                PinSettings settings) {
    const auto& p = impl->fabric.panels.at(Index(body));
    if (targets.size() != p.areas.size() || (!weights.empty() && weights.size() != p.areas.size()))
        throw std::invalid_argument("expected one target and weight per control");
    std::vector<detail::Anchor> rows(targets.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& row = rows[i];
        row.controls[p.first + i][0] = 1;
        row.target = targets[i];
        row.pin = settings;
        row.pin.stiffness *= p.areas[i];
        if (!weights.empty()) row.pin.weight = weights[i];
    }
    return impl->fabric.add(std::move(rows));
}

namespace {
detail::Anchor pointRow(const detail::Panel& p, detail::UV uv, PinSettings settings) {
    detail::Anchor row;
    row.pin = settings;
    for (auto w : p.surface.basis(uv[0], uv[1]))
        if (w.value != 0) row.controls[p.first + w.index][0] = w.value;
    return row;
}

bool alongV(PanelEdge e) { return e == PanelEdge::uMin || e == PanelEdge::uMax; }
bool high(PanelEdge e) { return e == PanelEdge::uMax || e == PanelEdge::vMax; }
detail::UV edgeUV(PanelEdge e, float t) {
    return alongV(e) ? detail::UV{float(high(e)), t} : detail::UV{t, float(high(e))};
}
}  // namespace

Constraint Model::pinPoint(DeformableBody body, detail::UV uv, PinSettings settings) {
    auto row = pointRow(impl->fabric.panels.at(Index(body)), uv, settings);
    row.target = panel(body).evaluate(uv[0], uv[1]);
    return impl->fabric.add({row});
}

Constraint Model::attachPoint(DeformableBody body, detail::UV uv, RigidBody rigid, Vec3 localPoint,
                              PinSettings settings) {
    if (Index(rigid) >= impl->rigid.size()) throw std::out_of_range("unknown attachment body");
    auto row = pointRow(impl->fabric.panels.at(Index(body)), uv, settings);
    row.target = localPoint;
    row.rigid = Index(rigid);
    return impl->fabric.add({row});
}

Constraint Model::pinEdge(DeformableBody body, PanelEdge edge, PinSettings settings) {
    auto [u, v] = panel(body).shape();
    std::vector<Index> indices;
    for (Index i = 0; i < (alongV(edge) ? v : u); ++i)
        indices.push_back(alongV(edge) ? i * u + (high(edge) ? u - 1 : 0) : i + (high(edge) ? (v - 1) * u : 0));
    return pinVertices(body, indices, {}, settings);
}

Constraint Model::addSeam(DeformableBody a, PanelEdge edgeA, DeformableBody b, PanelEdge edgeB, SeamSettings s) {
    for (auto range : {s.rangeA, s.rangeB})
        if (!(range[0] >= 0 && range[0] < range[1] && range[1] <= 1))
            throw std::invalid_argument("seam ranges must increase within [0,1]");
    const auto& A = impl->fabric.panels.at(Index(a));
    const auto& B = impl->fabric.panels.at(Index(b));
    const Index n =
        s.samples ? s.samples : 2 * std::max(A.surface.shape()[alongV(edgeA)], B.surface.shape()[alongV(edgeB)]) + 1;
    if (n < 2 || !std::isfinite(s.angle)) throw std::invalid_argument("invalid seam sampling or angle");
    std::vector<detail::Anchor> rows;
    for (Index i = 0; i < n; ++i) {
        float t = float(i) / (n - 1);
        detail::Anchor stitch, fold;
        const auto addSide = [&](const detail::Panel& p, PanelEdge e, detail::UV range, int side, float f) {
            auto [u, v] = edgeUV(e, std::lerp(range[0], range[1], f));
            auto d = p.surface.derivatives(u, v);
            auto inward = asGlm(alongV(e) ? d.du : d.dv);
            auto tangent = asGlm(alongV(e) ? d.dv : d.du);
            float length = glm::length(tangent);
            auto T = tangent / length;
            auto normal = inward - glm::dot(inward, T) * T;
            float scale = (high(e) ? -1.f : 1.f) / glm::length(normal);
            if (!std::isfinite(scale)) throw std::invalid_argument("degenerate seam tangent");
            for (auto w : p.surface.basis(u, v)) {
                auto id = p.first + w.index;
                stitch.controls[id][0] += side ? -w.value : w.value;
                float along = (alongV(e) ? w.dv : w.du) / length;
                fold.controls[id][side] += scale * ((alongV(e) ? w.du : w.dv) - along * glm::dot(inward, T));
                if (!side) fold.controls[id][2] += along;
            }
            return length * (range[1] - range[0]);
        };
        float length = addSide(A, edgeA, s.rangeA, 0, t);
        length += addSide(B, edgeB, s.rangeB, 1, s.reverse ? 1 - t : t);
        float measure = length * (i && i + 1 < n ? .5f : .25f) / (n - 1);
        stitch.pin = {s.type == SeamType::elastic ? .5f : 1.f, s.stiffness * measure, 0};
        rows.push_back(std::move(stitch));
        if (s.type == SeamType::smooth || s.type == SeamType::creased) {
            fold.fold = true;
            fold.angle = s.type == SeamType::creased ? s.angle : 0;
            fold.pin = {.5f, s.bendingStiffness * measure, 0};
            rows.push_back(std::move(fold));
        }
    }
    return impl->fabric.add(std::move(rows));
}

DeformableBody Model::addSolid(std::span<const Vec3> vertices, std::span<const Tetrahedron> tetrahedra,
                               ElasticMaterial material, Pose pose, ContactMaterial contact) {
    checkPositive(material.density, "solid density");
    const auto coefficients = elasticity(material.youngModulus, material.poissonRatio, 0);
    checkContact(contact);
    pose = checkedPose(pose);
    if (vertices.empty() || tetrahedra.empty())
        throw std::invalid_argument("solid requires a tetrahedral mesh");
    SoftDefinition solid{{}, {}, {}, {}, contact, 0, coefficients};
    if (!std::isfinite(material.damping) || material.damping < 0)
        throw std::invalid_argument("solid damping must be finite and nonnegative");
    solid.law = material.law;
    solid.coefficients.w = material.damping;
    solid.masses.resize(vertices.size());
    solid.vertices.reserve(vertices.size());
    for (const auto& vertex : vertices) {
        if (!finite(vertex))
            throw std::invalid_argument("solid rest positions must be finite");
        solid.vertices.push_back(transform(pose, asGlm(vertex)));
    }
    struct BoundaryFace { std::array<Index, 3> face; int winding; unsigned uses; };
    std::map<std::array<Index, 3>, BoundaryFace> boundary;
    for (auto indices : tetrahedra) {
        if (std::ranges::any_of(indices, [&](Index index) { return index >= vertices.size(); }))
            throw std::invalid_argument("tetrahedron index is out of range");
        const auto a = solid.vertices[indices[0]];
        glm::mat3 rest(solid.vertices[indices[1]] - a, solid.vertices[indices[2]] - a, solid.vertices[indices[3]] - a);
        float det = glm::determinant(rest);
        if (std::abs(det) <= 1e-15f || !std::isfinite(det))
            throw std::invalid_argument("solid contains a degenerate tetrahedron");
        if (det < 0) {
            std::swap(indices[1], indices[2]);
            std::swap(rest[0], rest[1]);
            det = -det;
        }
        const auto inverseTranspose = glm::transpose(glm::inverse(rest));
        Element element{indices};
        element.kind = 1;
        element.measure = det / 6;
        for (unsigned i = 0; i < 3; ++i) {
            element.gradients[i + 1] = inverseTranspose[i];
            element.gradients[0] -= inverseTranspose[i];
        }
        solid.elements.push_back(element);
        for (auto index : indices)
            solid.masses[index] += material.density * element.measure / 4;
        const auto [i, j, k, l] = indices;
        for (const auto face : {std::array{j, k, l}, {i, l, k}, {i, j, l}, {i, k, j}}) {
            auto key = face;
            std::ranges::sort(key);
            const int winding = ((face[0] > face[1]) + (face[0] > face[2]) + (face[1] > face[2])) % 2;
            auto [it, added] = boundary.try_emplace(key, BoundaryFace{face, winding, 1});
            if (!added && (++it->second.uses > 2 || it->second.winding == winding))
                throw std::invalid_argument("tetrahedral mesh has overlapping or non-manifold faces");
        }
    }
    for (auto& [key, face] : boundary)
        if (face.uses == 1)
            solid.faces.push_back(face.face);
    for (const float mass : solid.masses)
        checkPositive(mass, "solid vertex mass");
    return impl->appendSoft(solid);
}

void Model::pinVertices(DeformableBody body, std::span<const uint32_t> vertices) {
    const auto& range = impl->soft.at(Index(body));
    if (std::ranges::any_of(vertices, [&](Index v) { return v >= range.count; }))
        throw std::out_of_range("pin vertex is out of range");
    for (auto v : vertices)
        impl->topology.vertices[range.first + v].inverseMass = 0;
}

void Model::attachVertex(DeformableBody body, uint32_t vertex, RigidBody rigid, Vec3 localPoint) {
    attachVertexWithSettings(body, vertex, rigid, localPoint, AttachmentSettings{});
}

void Model::attachVertexWithSettings(DeformableBody body, uint32_t vertex, RigidBody rigid,
                                     Vec3 localPoint, AttachmentSettings settings) {
    const auto& range = impl->soft.at(Index(body));
    if (vertex >= range.count || Index(rigid) >= impl->rigid.size())
        throw std::out_of_range("attachment endpoint is out of range");
    if (!finite(localPoint))
        throw std::invalid_argument("attachment point must be finite");
    if (!std::isfinite(settings.stiffness) || settings.stiffness < 0 ||
        !std::isfinite(settings.damping) || settings.damping < 0)
        throw std::invalid_argument("attachment stiffness and damping must be finite and nonnegative");
    impl->topology.attachments.push_back({range.first + vertex, Index(rigid), localPoint, settings});
}

FabricStrain Model::fabricStrain(DeformableBody body, const tensor::Expr& positions) const {
    using namespace tensor;
    const auto& p = impl->fabric.panels.at(Index(body));
    const auto n = indexOf(p.quadrature.size()), width = indexOf(p.quadrature.front().basis.size());
    if (positions.shape() != Shape{indexOf(p.areas.size()), 3} || positions.dtype() != DType::float32)
        throw std::invalid_argument("expected float32 (control_count,3) positions");
    std::vector<Index> indices;
    std::vector<float> area, rest, derivatives;
    for (const auto& row : p.quadrature) {
        area.push_back(row.area);
        rest.insert(rest.end(), row.curvature.begin(), row.curvature.end());
        for (auto w : row.basis) {
            indices.push_back(w.index);
            derivatives.insert(derivatives.end(), {w.du, w.dv, w.duu, w.duv, w.dvv});
        }
    }
    const auto X = gather(positions, constant({n, width}, indices));
    const auto D = constant({n, width, 5}, derivatives);
    auto column = [&](Index k) { return materialize(sum(X * unsqueeze(select(D, 2, k), 2), 1)); };
    auto U = column(0), V = column(1);
    auto dot = [](const Expr& a, const Expr& b) { return sum(a * b, 1); };
    std::vector<Expr> components;
    for (Index i = 0; i < 3; ++i) {
        Index j = (i + 1) % 3, k = (i + 2) % 3;
        components.push_back(unsqueeze(select(U, 1, j) * select(V, 1, k) - select(U, 1, k) * select(V, 1, j), 1));
    }
    auto N = materialize(concat(components, 1));
    N = materialize(N / unsqueeze(sqrt(maximum(dot(N, N), Expr(1e-20f))), 1));
    auto K = constant({n, 3}, rest);
    auto bending = [&](Index k) { return dot(N, column(k + 2)) - select(K, 1, k); };
    return {constant({n}, area), .5f * (dot(U, U) - 1.f), .5f * (dot(V, V) - 1.f), dot(U, V), bending(0), bending(1),
            bending(2)};
}

tensor::Expr FabricStrain::energy(const FabricCoefficients& m) const {
    using namespace tensor;
    auto u = where(less(warp, 0), m.warpCompression, m.warp);
    auto v = where(less(weft, 0), m.weftCompression, m.weft);
    auto membrane = u * warp * warp + v * weft * weft + m.shear * shear * shear + 2.f * m.coupling * warp * weft;
    auto bending = m.warpBending * kuu * kuu + 2.f * m.twist * kuv * kuv + m.weftBending * kvv * kvv;
    auto result = .5f * area * (membrane + bending);
    return result.shape().empty() ? result : sum(result, 0);
}

tensor::Expr FabricStrain::energy(const tensor::Expr& warpStiffness, const tensor::Expr& weftStiffness,
                                  const tensor::Expr& shearStiffness, const tensor::Expr& bendingStiffness,
                                  const tensor::Expr& coupling) const {
    return energy({warpStiffness, weftStiffness, shearStiffness, bendingStiffness, 0, coupling, 0,
                   bendingStiffness, bendingStiffness, bendingStiffness, warpStiffness, weftStiffness});
}

void Model::setFabricEnergy(DeformableBody body, const FabricLaw& law, FabricTangent tangent) {
    auto& p = impl->fabric.panels.at(Index(body));
    p.energy = detail::Energy(law, tangent);
}

StateExpressions::Deformable Model::fabricStep(const StateExpressions::Deformable& state, float dt, uint32_t iterations,
                                               FabricInputs inputs) const {
    checkPositive(dt, "fabric timestep");
    if (!iterations || impl->fabric.panels.empty() || impl->fabric.panels.size() != impl->soft.size() ||
        !impl->rigid.empty())
        throw std::invalid_argument("fabric_step requires spline-only models and positive iterations");
    return detail::fabricStep(impl->fabric, impl->topology, impl->gravity, state, dt, iterations, inputs);
}

std::vector<float> Model::fabricMasses(DeformableBody body) const {
    const auto& p = impl->fabric.panels.at(Index(body));
    auto masses = p.areas;
    for (auto& m : masses) m *= p.fabric.areaDensity;
    return masses;
}

VertexBlock Model::fabricBlocks(DeformableBody body, tensor::Expr positions, tensor::Expr previous, float dt) const {
    checkPositive(dt, "fabric timestep");
    const auto& p = impl->fabric.panels.at(Index(body));
    const tensor::Shape shape{indexOf(p.areas.size()), 3};
    for (auto& x : {positions, previous})
        if (x.shape() != shape || x.dtype() != DType::float32)
            throw std::invalid_argument("expected float32 (controls, 3) panel positions");
    return detail::fabricBlocks(p, positions, previous, dt);
}

tensor::Expr Model::fabricTangentProduct(DeformableBody body, tensor::Expr positions, tensor::Expr previous,
                                         tensor::Expr direction, float dt) const {
    checkPositive(dt, "fabric timestep");
    const auto& p = impl->fabric.panels.at(Index(body));
    for (const auto& x : {positions, previous, direction})
        if (x.shape() != tensor::Shape{indexOf(p.areas.size()), 3} || x.dtype() != DType::float32)
            throw std::invalid_argument("expected float32 (controls, 3) panel fields");
    return detail::fabricTangentProduct(p, positions, previous, direction, dt);
}

tensor::Expr Model::fabricSolve(tensor::Expr positions, tensor::Expr previous, float dt, const VertexBlock& external,
                                std::span<const uint32_t> mapping, uint32_t linearIterations,
                                float relativeTolerance, std::optional<tensor::Expr> initial) const {
    checkPositive(dt, "fabric timestep");
    if (impl->fabric.panels.empty() || impl->fabric.panels.size() != impl->soft.size())
        throw std::invalid_argument("fabric_solve requires spline panels only");
    return detail::fabricSolve(impl->fabric, positions, previous, dt, external, mapping, linearIterations,
                               relativeTolerance, initial);
}

uint32_t Model::fabricPointCount(DeformableBody body) const {
    return indexOf(impl->fabric.panels.at(Index(body)).quadrature.size());
}

tensor::Expr Model::fabricEnergy(DeformableBody body, const tensor::Expr& positions) const {
    const auto& p = impl->fabric.panels.at(Index(body));
    return p.energy.evaluate(fabricStrain(body, positions), p.fabric);
}

tensor::Expr Model::elasticEnergy(DeformableBody body, const tensor::Expr& positions,
                                  const tensor::Expr& young, const tensor::Expr& poisson) const {
    using namespace tensor;
    const auto& rest = impl->soft.at(Index(body));
    if (positions.shape() != Shape{rest.count, 3} || positions.dtype() != DType::float32)
        throw std::invalid_argument("elastic energy expects float32 (vertex_count, 3) positions");
    if (!young.shape().empty() || !poisson.shape().empty())
        throw std::invalid_argument("elastic energy requires scalar material parameters");

    if (impl->fabric.panels.contains(Index(body))) {
        auto k = young*rest.thickness/(1.f-poisson*poisson);
        return fabricStrain(body,positions).energy(k,k,.5f*k*(1.f-poisson),k*(rest.thickness*rest.thickness/12),k*poisson);
    }
    const bool planeStress = rest.thickness > 0;
    const Index dimensions = planeStress ? 2 : 3;
    const Index corners = dimensions + 1;
    std::vector<Index> indices;
    std::vector<float> gradients, measures;
    const auto elements = std::span(impl->topology.elements[planeStress ? 0 : 1])
                              .subspan(rest.firstStrainElement, rest.strainElementCount);
    for (const auto& element : elements) {
        for (Index corner = 0; corner < corners; ++corner)
            indices.push_back(element.vertices[corner] - rest.first);
        for (Index corner = 0; corner < corners; ++corner)
            for (Index axis = 0; axis < dimensions; ++axis)
                gradients.push_back(element.gradients[corner][axis]);
        measures.push_back(element.measure);
    }

    const Index count = indexOf(measures.size());
    const auto points = gather(positions, constant({count, corners}, indices));
    const auto edges = points - unsqueeze(select(points, 1, 0), 1);
    const auto basis = constant({count, corners, dimensions}, gradients);
    std::vector<Expr> columns;
    Expr trace(0), squareNorm(0);
    for (Index axis = 0; axis < dimensions; ++axis) {
        const auto column = sum(edges * unsqueeze(select(basis, 2, axis), 2), 1);
        const auto diagonal = 0.5f * (sum(column * column, 1) - 1.f);
        trace = trace + diagonal;
        squareNorm = squareNorm + diagonal * diagonal;
        for (const auto& previous : columns) {
            const auto shear = 0.5f * sum(column * previous, 1);
            squareNorm = squareNorm + 2.f * shear * shear;
        }
        columns.push_back(column);
    }
    if (rest.law == ElasticLaw::StableNeoHookean) {
        const auto component = [&](Index col, Index row) { return select(columns[col], 1, row); };
        Expr J(0.f);
        for (Index i = 0; i < 3; ++i) {
            const Index j = (i+1)%3, k = (i+2)%3;
            J = J + component(0,i)*(component(1,j)*component(2,k)-component(1,k)*component(2,j));
        }
        const auto mu = young / (2.f * (1.f + poisson));
        const auto bulk = mu / (1.f - 2.f * poisson); // lambda + mu
        const auto delta = J - 1.f;
        return sum(constant({count}, measures) * (mu*(trace-delta) + .5f*bulk*delta*delta), 0);
    }
    return sum(constant({count}, measures) * strainEnergy(trace, squareNorm, young, poisson, planeStress), 0);
}

struct World::Impl {
    std::unique_ptr<ResourceGroup> resources;
    Device* device;
    Parameters parameters{};
    RepeatedStep solver{};
    Index realCount;
    std::map<Index,geom::BSplineSurface> panels;
    enum class Schedule { batched, smallRigid, busy };
    Schedule schedule = Schedule::batched;
    const bool reportContacts;
    size_t reportOffset = 0;
    std::unique_ptr<ResourceGroup> collisionStorage;
    std::unique_ptr<tensor::Tensor> positions, poses, jointReadings, contactForces, collisionStats, solverStats;
    std::vector<SoftRange> soft;
    std::vector<bool> pinned;
    std::vector<Motion> motions;
    std::vector<RigidBody> kinematics;
    Index searchNodes = 0;
    Index worstContacts = 0;
    Buffer* state;
    std::mutex submissionMutex;

    Impl(const Model::Impl& model, ResourceGroup& owner, AVBD settings, Index batch, bool cudaShared, bool contactReport)
        : resources(owner.addResourceGroup()), device(owner.ownerDevice()), reportContacts(contactReport) {
        if (!device || batch == 0 || settings.iterations == 0)
            throw std::invalid_argument("physics requires a device, a positive batch size and solver iterations");
        if (settings.softContactDistance < 0 || !std::isfinite(settings.softContactDistance) ||
            (settings.selfContact && settings.softContactDistance == 0))
            throw std::invalid_argument("soft contact requires a finite distance, positive for self-contact");
        if (model.soft.empty() && model.rigid.empty())
            throw std::invalid_argument("physics model is empty");

        std::vector<Word> vertices, elements, faces, rigids, samples, attachments, coefficients, joints;
        std::vector<SearchLeaf> faceLeaves, rigidLeaves;
        std::vector<Word> planes;
        std::vector<std::vector<Index>> incidence;
        std::vector<float> grid;
        struct PackedGrid {
            Index offset, probes, words;
            float gradient;
        };
        std::unordered_map<const geom::SignedDistanceField*, PackedGrid> grids;
        model.validateDeformables();
        realCount = indexOf(model.topology.vertices.size());
        detail::SoftTopology extended;
        if (!model.fabric.panels.empty() || !model.fabric.constraints.empty()) {
            if (batch > 65535)
                throw std::invalid_argument("fabric supports at most 65535 worlds per batch");
            extended = model.topology;
            solver.fabric = std::make_shared<detail::FabricPass>(*resources, model.fabric, extended, batch,
                                      !model.rigid.empty() || settings.softContactDistance > 0);
            if (!settings.fabricLinearIterations) throw std::invalid_argument("expected positive fabric linear iterations");
            solver.fabric->linearIterations = settings.fabricLinearIterations;
            for (const auto& [id,p] : model.fabric.panels) panels.emplace(id,p.surface);
        }
        const auto& topology = solver.fabric ? extended : model.topology;
        soft = model.soft;
        for (const auto& coeff : topology.materials) {
            // Solids have no bending term. A negative entry selects Neo-Hookean stress.
            const float bend = coeff.law == ElasticLaw::StableNeoHookean ? -1.f : coeff.bending;
            coefficients.push_back(pack(coeff.lambda, coeff.mu, bend, coeff.damping));
        }
        incidence.resize(topology.vertices.size());
        for (const auto& vertex : topology.vertices) {
            pinned.push_back(vertex.inverseMass == 0);
            vertices.push_back(pack(asGlm(vertex.rest), vertex.inverseMass));
            vertices.push_back({});
        }
        for (Index kind = 0; kind < topology.elements.size(); ++kind) {
            for (const auto& element : topology.elements[kind]) {
                const Index id = indexOf(elements.size() / 6);
                for (const auto vertex : element.vertices)
                    if (vertex != absent)
                        incidence[vertex].push_back(id);
                elements.push_back(element.vertices);
                for (const auto& g : element.gradients)
                    elements.push_back(pack(asGlm(g)));
                if (kind == 1) {
                    // Prediction recovery only needs to rewind the affected solid.
                    const auto& body = soft[element.material];
                    elements[6*id+1][3] = body.first;
                    elements[6*id+2][3] = body.first+body.count;
                }
                auto packed = pack(element.measure, element.restAngle, 0, 0);
                packed[2] = element.material;
                packed[3] = kind;
                elements.push_back(packed);
            }
        }
        std::vector<bool> seenVertex(topology.vertices.size());
        std::set<std::pair<Index, Index>> seenEdge;
        for (const auto& face : topology.faces) {
            const auto [a, b, c] = face.vertices;
            if (settings.broadPhase) {
                const auto rest = [&](Index v) { return glm::dvec3(asGlm(topology.vertices[v].rest)); };
                faceLeaves.push_back({indexOf(faces.size() / 2), (rest(a) + rest(b) + rest(c)) / 3.0});
            }
            faces.push_back({a, b, c, face.material});
            // A unique face owns each vertex and edge for swept and pair queries.
            auto surface = pack(face.friction, face.margin, settings.softContactDistance, 0);
            for (Index j = 0; j < 3; ++j) {
                const auto v = face.vertices[j], w = face.vertices[(j+1)%3];
                if (!seenVertex[v]) surface[3] |= 1u << j;
                seenVertex[v] = true;
                if (settings.softContactDistance > 0 && seenEdge.insert(std::minmax(v, w)).second) surface[3] |= 8u << j;
            }
            faces.push_back(surface);
        }
        std::vector<Word> adjacency;
        bool hasMovableElasticVertex = false;
        for (Index v = 0; v < incidence.size(); ++v) {
            vertices[2 * v + 1] = {indexOf(adjacency.size()), indexOf(incidence[v].size()), 0, 0};
            if (!incidence[v].empty() && topology.vertices[v].inverseMass > 0)
                hasMovableElasticVertex = true;
            for (Index id : incidence[v])
                adjacency.push_back({id, 0, 0, 0});
        }
        for (const auto& link : topology.attachments) {
            attachments.push_back({link.vertex, link.rigid, 0, 0});
            attachments.push_back(pack(asGlm(link.localPoint)));
        }
        for (const auto& body : model.rigid) {
            const bool moving = body.motion == Motion::dynamic;
            const auto id = indexOf(motions.size());
            motions.push_back(body.motion);
            rigids.push_back(pack(asGlm(body.pose.position), moving ? 1 / body.mass.mass : 0));
            const auto q = body.pose.orientation;
            rigids.push_back(pack(q[0], q[1], q[2], q[3]));
            const auto inertia = moving ? inverseInertia(body.mass) : glm::mat3(0);
            rigids.push_back(pack(inertia[0][0], inertia[1][1], inertia[2][2], detail::inverseInertiaBound(body)));
            rigids.push_back(pack(asGlm(body.mass.center), body.contact.friction));
            const Index firstSample = indexOf(samples.size());
            glm::vec3 lo(0), hi(0);
            float margin = 0, spacing = 0, bound = 1;
            Word dims{};
            Index type = 0, sampleOffset = firstSample, sampleCount = 0;
            if (const auto* box = std::get_if<Box>(&body.collider)) {
                hi = 0.5f * asGlm(box->size);
                lo = -hi;
                for (int x = -1; x <= 1; ++x)
                    for (int y = -1; y <= 1; ++y)
                        for (int z = -1; z <= 1; ++z)
                            if (x || y || z)
                                samples.push_back(pack(hi * glm::vec3(x, y, z)));
            } else if (const auto* sphere = std::get_if<Sphere>(&body.collider)) {
                type = 1;
                hi = glm::vec3(sphere->radius);
                lo = -hi;
                for (int x = -1; x <= 1; ++x)
                    for (int y = -1; y <= 1; ++y)
                        for (int z = -1; z <= 1; ++z)
                            if (x || y || z)
                                samples.push_back(pack(sphere->radius * glm::normalize(glm::vec3(x, y, z))));
            } else if (std::holds_alternative<Plane>(body.collider)) {
                type = 2;
            } else {
                type = 3;
                const auto& sdf = std::get<SDFCollider>(body.collider);
                const auto& field = *sdf.grid;
                margin = sdf.clearance;
                spacing = field.voxelSize();
                const auto [nx, ny, nz] = field.size();
                const auto origin = field.origin();
                lo = {origin.x, origin.y, origin.z};
                hi = lo + spacing * glm::vec3(nx - 1, ny - 1, nz - 1);
                auto [it, fresh] = grids.try_emplace(&field, PackedGrid{indexOf(grid.size()), firstSample, 0u, 1.f});
                if (fresh) {
                    const auto values = field.values();
                    grid.insert(grid.end(), values.begin(), values.end());
                    std::vector<Vec3> probes;
                    probes.reserve(sdf.surfaceSamples().size());
                    for (const auto& sample : sdf.surfaceSamples()) probes.push_back(sample.point);
                    if (!probes.empty()) appendProbeTree(samples, probes);
                    it->second.words = indexOf(samples.size() - firstSample);
                    if (settings.continuous || settings.broadPhase)
                        it->second.gradient = gradientBound(field);
                }
                dims = {nx, ny, nz, it->second.offset};
                sampleOffset = it->second.probes;
                sampleCount = it->second.words;
                bound = it->second.gradient;
            }
            if (type != 3)
                sampleCount = indexOf(samples.size() - firstSample);
            rigids.push_back(pack(lo, margin));
            rigids.push_back(pack(hi, spacing));
            rigids.push_back(dims);
            rigids.push_back({type, Index(body.motion), sampleOffset, sampleCount});
            rigids.push_back(pack(inertia[0][1], inertia[0][2], inertia[1][2], bound));
            if (body.motion == Motion::kinematic)
                kinematics.push_back(RigidBody(id));
            if (type == 2)
                planes.push_back({id, 0, 0, 0});
            else if (settings.broadPhase)
                rigidLeaves.push_back({id, glm::dvec3(asGlm(body.pose.position))});
        }
        const auto bodyCount = indexOf(model.rigid.size());
        const auto vertexCount = indexOf(vertices.size() / 2);
        const auto faceCount = indexOf(faces.size() / 2);
        const auto attachmentCount = indexOf(attachments.size() / 2);
        const auto jointCount = indexOf(model.joints.size());
        for (const auto& joint : model.joints) {
            const auto& k = joint.settings;
            const float infinity = std::numeric_limits<float>::infinity();
            const auto limits = joint.limits.value_or(std::array{-infinity, infinity});
            joints.push_back({joint.parent, joint.child, Index(joint.type), joint.motor});
            for (const auto& frame : {joint.a, joint.b}) {
                joints.push_back(pack(asGlm(frame.anchor)));
                joints.push_back(pack(asGlm(frame.axis)));
                joints.push_back(pack(asGlm(frame.reference)));
            }
            joints.push_back(pack(k.stiffness, k.damping, k.angularStiffness, k.angularDamping));
            joints.push_back(pack(limits[0], limits[1], joint.maxEffort, 0));
        }
        // Canonically ordered body pairs immediately follow the fixed-size joint records.
        joints.push_back({indexOf(model.exclusions.size()), 0, 0, 0});
        for (const auto& [a, b] : model.exclusions)
            joints.push_back({a, b, 0, 0});
        constexpr uint64_t limit = absent - 1;
        const uint64_t rigidPairs = uint64_t(bodyCount) * (bodyCount ? bodyCount - 1 : 0) / 2;
        const uint64_t softPairs = uint64_t(faceCount) * bodyCount * (settings.continuous ? 4 : 1);
        const uint64_t surfacePairs = settings.softContactDistance > 0 ?
            15ull * std::min(limit, uint64_t(faceCount) * (faceCount ? faceCount-1 : 0) / 2) : 0;
        worstContacts = Index(std::clamp(samplesPerPair * std::min(limit, rigidPairs) + std::min(limit, softPairs) + surfacePairs +
                                         attachmentCount, uint64_t(1), limit));
        // Worlds with a small worst case can use one dispatch without a rollback checkpoint.
        const auto estimate = std::max<uint64_t>(512, 16ull * bodyCount + 4ull * faceCount + attachmentCount);
        const auto requested = settings.contactCapacity ? uint64_t(settings.contactCapacity) : estimate;
        const auto capacity = Index(std::min(requested, uint64_t(worstContacts)));
        // Per-body hash heads followed by a bounded pool of eight four-word
        // contacts per body. State checkpointing includes the entire cache.
        const uint64_t history = settings.warmStart ? uint64_t(historyWords) * bodyCount : 0;
        const auto stride = indexOf(std::max<std::size_t>(1, 3ull * vertexCount + 6ull * bodyCount +
                                                         soft.size() + jointCount + model.motors + history + vertexCount - realCount));
        indexOf(std::size_t(stride) * batch);
        indexOf(std::size_t(vertexCount) * batch * 3);
        indexOf(std::size_t(bodyCount) * batch * 7);
        indexOf(std::size_t(jointCount) * batch * 2);
        indexOf(std::size_t(model.motors) * batch);
        indexOf(grid.size());
        if (settings.multiWorkgroup) {
            if (batch != 1 || vertexCount == 0)
                throw std::invalid_argument("multi-workgroup AVBD requires one world with deformable vertices");
            solver.colorEnds = packVertexColors(vertices, elements, incidence);
        } else if (batch == 1 && !solver.fabric) {
            if (vertexCount == 0 && bodyCount >= 2 && bodyCount <= 32 && jointCount <= 64)
                schedule = Schedule::smallRigid;
            else if ((vertexCount >= 32 || bodyCount >= 32) && settings.softContactDistance == 0) {
                // Metal rejects the large cooperative kernel on MoltenVK.
                // The general batch kernel also handles a single environment.
                VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
                if (auto* vk = dynamic_cast<IVulkanDevice*>(device)) {
                    VkPhysicalDeviceProperties2 properties{
                        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                        .pNext = &driver,
                    };
                    vkGetPhysicalDeviceProperties2(vk->vkPhysicalDevice(), &properties);
                }
                if (driver.driverID != VK_DRIVER_ID_MOLTENVK)
                    schedule = Schedule::busy;
            }
        }
        if (schedule == Schedule::busy) packVertexWaves(vertices, incidence, elements.size() / 6);
        std::vector<Word> table = std::move(vertices);
        const auto append = [&](const auto& data) {
            const Index offset = indexOf(table.size());
            table.insert(table.end(), data.begin(), data.end());
            return offset;
        };
        const auto eo = append(elements), fo = append(faces), ro = append(rigids);
        const auto ao = append(adjacency), jo = append(attachments), mo = append(coefficients);
        const auto so = append(samples), rjo = append(joints);
        std::vector<Word> trees;
        // Direct scans cost less for tiny scenes. Plane pairs are handled outside the finite rigid tree.
        if (rigidLeaves.size() >= 16) appendSearchTree(trees, rigidLeaves);
        const auto rigidNodes = indexOf(trees.size());
        if (faceLeaves.size() >= 64 && (bodyCount || settings.softContactDistance > 0)) appendSearchTree(trees, faceLeaves);
        searchNodes = indexOf(trees.size());
        const auto planeTable = append(planes);
        if (schedule == Schedule::busy) {
            // Keep narrow-phase traversal order. Divide large plane sweeps into
            // up to 32 contiguous runs; finite sources use their usual BVH query.
            const auto start = indexOf(table.size());
            for (Index body = 0; body < bodyCount; ++body) {
                const Index remaining = bodyCount - body - 1;
                if (std::holds_alternative<Plane>(model.rigid[body].collider) && remaining > 8) {
                    const Index width = std::max(8u, 1u + (remaining - 1) / 32u);
                    for (Index first = body + 1; first < bodyCount;) {
                        const auto end = first + std::min(width, bodyCount - first);
                        table.push_back({body, first, end, 0});
                        first = end;
                    }
                } else {
                    table.push_back({body, 0, 0, 0});
                }
            }
            table.push_back({start, indexOf(table.size() - start), 0, 0});
        }
        if (vertexCount != realCount) table.push_back({realCount});
        const auto searchTable = indexOf(table.size());
        table.push_back({rigidNodes, searchNodes, planeTable, indexOf(planes.size())});
        append(trees);
        const Index worldFlags = (vertexCount != realCount ? witnessFlag : 0u) | Index(hasMovableElasticVertex) | (Index(reportContacts) << 1) |
                                 (settings.broadPhase ? probeTree : 0) | (settings.continuous ? continuous : 0) |
                                 (settings.warmStart ? warmStart : 0) | (settings.softContactDistance > 0 ? softPairsFlag : 0) |
                                 (settings.selfContact ? selfContactFlag : 0) | (!topology.elements[1].empty() ? solidFlag : 0);
        parameters = {{vertexCount, bodyCount, faceCount, 0}, {eo, fo, ro, so},
                      {ao, jo, attachmentCount, mo}, {batch, stride, 0, batch},
                      {settings.iterations, 0, indexOf(soft.size()), worldFlags},
                      {model.gravity[0], model.gravity[1], model.gravity[2], 0},
                      {rjo, jointCount, model.motors, 0}, {searchTable, 0, 0, 0}};
        const auto flags = Flag::Storage | (cudaShared ? Flag::CudaShared : Flag::Shared);
        positions = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, std::max(1u, realCount), 3},
                                                     flags | Flag::Vertices);
        poses = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, std::max(1u, bodyCount), 7}, flags);
        jointReadings = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, std::max(1u, jointCount), 2}, flags);
        contactForces = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, std::max(1u, bodyCount), 3}, flags);
        collisionStats = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, 4},
                                                         Flag::Storage | Flag::Shared, DType::uint32);
        solverStats = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, 2},
                                                      Flag::Storage | Flag::Shared, DType::uint32);
        const size_t stateBytes = std::size_t(stride) * batch * sizeof(glm::vec4);
        state = resources->allocateBuffer(stateBytes, Flag::Storage | Flag::Shared);
        solver.bindings = {ComputeBinding{positions->view().region(), ComputeAccess::readWrite},
                           ComputeBinding{poses->view().region(), ComputeAccess::readWrite},
                           ComputeBinding{{state, 0, stateBytes}, ComputeAccess::readWrite},
                           ComputeBinding{upload(*resources, table), ComputeAccess::read},
                           ComputeBinding{upload(*resources, grid), ComputeAccess::read},
                           {},
                           ComputeBinding{jointReadings->view().region(), ComputeAccess::write},
                           ComputeBinding{contactForces->view().region(), ComputeAccess::readWrite},
                           {}, {}, ComputeBinding{collisionStats->view().region(), ComputeAccess::readWrite},
                           ComputeBinding{solverStats->view().region(), ComputeAccess::readWrite}};
        // Unused optional inputs still need valid Vulkan descriptor bindings.
        solver.bindings[8] = {BufferRegion{solver.bindings[3].region.buffer, 0, sizeof(Word)}, ComputeAccess::read};
        solver.bindings[12] = solver.bindings[8];
        if (!kinematics.empty()) {
            const auto k = indexOf(kinematics.size());
            solver.targetParameters = {indexOf(uint64_t(batch) * k), k, bodyCount, stride, 3 * vertexCount + 4, 6};
            solver.targetBindings[2] = {upload(*resources, kinematics), ComputeAccess::read};
            solver.targetBindings[3] = {poses->view().region(), ComputeAccess::write};
            solver.targetBindings[4] = {{state, 0, stateBytes}, ComputeAccess::write};
            solver.targetPipeline = resources->addComputePipeline(
                Shader(physics_kinematic_comp_spv_data, physics_kinematic_comp_spv_size),
                solver.targetBindings.size(), sizeof(solver.targetParameters));
        }
        reserveContacts(capacity);
        const auto shader = schedule == Schedule::smallRigid ? Shader(physics_rigid_comp_spv_data, physics_rigid_comp_spv_size)
                          : schedule == Schedule::busy ? Shader(physics_busy_comp_spv_data, physics_busy_comp_spv_size)
                          : Shader(physics_comp_spv_data, physics_comp_spv_size);
        solver.pipeline = resources->addComputePipeline(shader, solver.bindings.size(), sizeof(Parameters));
        device->dispatch(solver.command(parameters));
    }

    void reserveContacts(Index requested) {
        if (!requested) throw std::invalid_argument("contact capacity must be positive");
        const auto capacity = std::min(requested, worstContacts);
        if (capacity <= parameters.counts[3]) return;
        const auto batch = parameters.batch[0], vertices = parameters.counts[0], bodies = parameters.counts[1];
        const uint64_t waveWords = schedule == Schedule::busy ? 3ull * bodies + 1 : (solver.colorEnds.empty() ? 0 : 5);
        const uint64_t searchWords = 6ull * searchNodes + vertices + bodies + 1 + 4ull * capacity + waveWords;
        const uint64_t backup = capacity < worstContacts ?
                                4ull * parameters.batch[1] + 3ull * vertices + 7ull * bodies + 3ull * std::max(1u, bodies) : 0;
        // Check shader indices before calculating byte sizes or replacing any allocation.
        const auto stride = indexOf(searchWords + backup);
        const auto reportStart = indexOf(2ull + uint64_t(stride) * batch);
        // Each rigid lane emits up to eight witnesses per following body into
        // its own slice, then compacts them in the serial solver's pair order.
        const auto staging = schedule == Schedule::smallRigid ? uint64_t(samplesPerPair) * bodies * (bodies-1) / 2 : 0;
        const auto contactSlots = indexOf(uint64_t(capacity) * batch + staging);
        const auto reportWords = reportContacts ? uint64_t(batch) * (1 + 9ull * capacity) : 0;
        const auto scratchBytes = uint64_t(indexOf(reportStart + reportWords)) * sizeof(Index);
        const auto contactBytes = uint64_t(contactSlots) * 7 * sizeof(Word);
        auto* vulkan = dynamic_cast<IVulkanDevice*>(device);
        if (vulkan && std::max(scratchBytes, contactBytes) > vulkan->vkDeviceProperties()->limits.maxStorageBufferRange)
            throw std::length_error("physics contact storage exceeds the Vulkan storage buffer range");

        auto storage = resources->addResourceGroup();
        auto* contacts = storage->allocateBuffer(contactBytes, Flag::Storage);
        auto* scratch = storage->allocateBuffer(scratchBytes, Flag::Storage | (reportContacts ? Flag::Shared : Flag::Writable));
        const std::array<Index, 2> status{};
        scratch->setData(0, status.begin(), status.end());
        const auto newReportOffset = size_t(reportStart) * sizeof(Index);
        if (reportContacts && collisionStorage) {
            device->waitIdle();
            for (Index env = 0; env < batch; ++env) {
                const auto rows = readReportRows(env);
                const Index count = indexOf(rows.size());
                scratch->setData(newReportOffset + env * sizeof(Index), &count, &count + 1);
                if (count)
                    scratch->setData(newReportOffset + reportRowsOffset(batch, capacity, env), rows.begin(), rows.end());
            }
        }
        reportOffset = newReportOffset;
        solver.bindings[5] = {{contacts, 0, size_t(contactBytes)}, ComputeAccess::readWrite};
        solver.bindings[9] = {{scratch, 0, size_t(scratchBytes)}, ComputeAccess::readWrite};
        solver.targetBindings[5] = {{scratch, 0, sizeof(Index)}, ComputeAccess::read};
        parameters.counts[3] = capacity;
        parameters.search[1] = stride;
        parameters.search[2] = backup ? indexOf(searchWords) : 0;
        collisionStorage = std::move(storage);
    }

    std::vector<ReportRow> readReportRows(Index instance) const {
        checkInstance(instance);
        if (!reportContacts)
            throw std::logic_error("compile the physics model with contact reporting enabled");
        const auto capacity = parameters.counts[3];
        auto* buffer = solver.bindings[9].region.buffer;
        Index count;
        buffer->getData(reportOffset + instance * sizeof(Index), reinterpret_cast<char*>(&count), sizeof(count));
        if (count > capacity) throw std::runtime_error("invalid physics contact report count");
        std::vector<ReportRow> rows(count);
        if (count)
            buffer->getData(reportOffset + reportRowsOffset(parameters.batch[0], capacity, instance),
                            reinterpret_cast<char*>(rows.data()), rows.size() * sizeof(ReportRow));
        return rows;
    }

    detail::FabricPass::Range constraintRange(Constraint id) const {
        if (!solver.fabric) throw std::out_of_range("world has no fabric constraints");
        return solver.fabric->ranges.at(Index(id));
    }

    void copyConstraint(Constraint id, const tensor::TensorView& view, bool targets) {
        auto [first, n] = constraintRange(id);
        view.requireFrame(nullptr);
        auto shape = targets ? tensor::Shape{n, 3} : tensor::Shape{n};
        if (view.dtype() != DType::float32 || !view.isPacked() || view.shape() != shape)
            throw std::invalid_argument("expected packed float32 constraint rows");
        const Index width = targets ? 3 : 1;
        std::array<Index, 8> pc{first * width, n * width, 0, 0, targets ? 3u : 2u};
        std::lock_guard lock(submissionMutex);
        auto storage = solver.fabricBindings();
        storage[9] = {view.region(), ComputeAccess::read};
        device->dispatch({solver.fabric->pipeline, storage, std::as_bytes(std::span(pc)), {(pc[1] + 63) / 64, 1, 1}});
    }

    Parameters forStep(float dt, uint32_t substeps) const {
        checkPositive(dt, "physics timestep");
        if (!substeps)
            throw std::invalid_argument("physics substep count must be positive");
        const float h = dt / float(substeps);
        if (!(h * h > 0) || !std::isfinite(h * h) || !std::isfinite(1 / (h * h)))
            throw std::invalid_argument("physics substep is outside float32 range");
        auto pc = parameters;
        pc.steps[1] = substeps;
        pc.timing[3] = h;
        return pc;
    }

    RepeatedStep withInputs(Parameters& pc, const StepInputs& inputs, const DrawContext* frame) const {
        auto result = solver;
        const auto bind = [&](ComputeBinding& input, const tensor::TensorView& view, const tensor::Shape& shape,
                              const char* name) {
            view.requireFrame(frame);
            if (view.shape() != shape || view.dtype() != DType::float32 || !view.isPacked())
                throw std::invalid_argument(std::string(name) + " requires a packed float32 tensor matching the world shape");
            const auto region = view.region();
            for (const auto& binding : solver.bindings)
                if (binding.access != ComputeAccess::read && binding.region.buffer == region.buffer)
                    throw std::invalid_argument(std::string(name) + " must not alias writable world storage");
            input = {region, ComputeAccess::read};
        };
        if (inputs.commands) {
            if (pc.joints[2] == 0) throw std::invalid_argument("motor commands require a world with motors");
            bind(result.bindings[8], *inputs.commands, {pc.batch[0], pc.joints[2]}, "motor commands");
            pc.joints[3] = 1;
        }
        if (inputs.loads) {
            if (!pc.counts[1]) throw std::invalid_argument("external loads require rigid bodies");
            bind(result.bindings[12], *inputs.loads, {pc.batch[0], pc.counts[1], 6}, "rigid loads");
            pc.steps[3] |= externalLoads;
        }
        if (inputs.kinematicTargets) {
            if (kinematics.empty()) throw std::invalid_argument("kinematic targets require a world with kinematic bodies");
            const auto count = indexOf(kinematics.size());
            bind(result.targetBindings[0], inputs.kinematicTargets->poses, {pc.batch[0], count, 7}, "kinematic poses");
            bind(result.targetBindings[1], inputs.kinematicTargets->velocities, {pc.batch[0], count, 2, 3}, "kinematic velocities");
        }
        return result;
    }

    bool rolledBack() const {
        Index flag = 0;
        collisionStats->view().region().buffer->getData(3 * sizeof(Index), reinterpret_cast<char*>(&flag), sizeof(flag));
        return flag != 0;
    }

    bool step(float dt, uint32_t substeps, const StepInputs& inputs, bool retryOnly = false) {
        std::lock_guard lock(submissionMutex);
        if (retryOnly && !rolledBack()) return false;
        for (;;) {
            auto pc = forStep(dt, substeps);
            const auto dispatch = withInputs(pc, inputs, nullptr);
            dispatch.advance(pc, [&](auto passes) { device->dispatchBatch(passes); });
            if (pc.search[2] == 0 || !rolledBack()) return true;
            reserveContacts(Index(std::min<uint64_t>(worstContacts, 2ull * pc.counts[3])));
        }
    }

    void checkInstance(Index instance) const {
        if (instance >= parameters.batch[0])
            throw std::out_of_range("physics instance is out of range");
    }

    Index rigidBodyIndex(RigidBody body) const {
        const auto index = Index(body);
        if (index >= motions.size())
            throw std::out_of_range("physics rigid body is out of range");
        return index;
    }

    size_t velocityOffset(RigidBody body, Index instance) const {
        checkInstance(instance);
        return (std::size_t(instance) * parameters.batch[1] + 3ull * parameters.counts[0] +
                6ull * rigidBodyIndex(body) + 4) * sizeof(Word);
    }

    size_t jointOffset(Index instance) const {
        checkInstance(instance);
        return (std::size_t(instance) * parameters.batch[1] + 3ull * parameters.counts[0] +
                6ull * parameters.counts[1] + parameters.steps[2]) * sizeof(Word);
    }

    tensor::TensorView view(const tensor::Tensor& data, Index instance, Index first, Index count, Index width) const {
        checkInstance(instance);
        const auto all = data.view().region();
        const auto offset = (std::size_t(instance) * data.view().shape()[1] + first) * width * sizeof(float);
        const auto span = std::size_t(count) * width * sizeof(float);
        tensor::Shape shape = width == 7 ? tensor::Shape{7} : tensor::Shape{count, width};
        return tensor::TensorView({all.buffer, offset, span}, std::move(shape));
    }
};

std::vector<tensor::Expr> StateExpressions::fields() const {
    std::vector<tensor::Expr> result;
    if (rigid)
        result = {rigid->origin, rigid->orientation, rigid->linearVelocity, rigid->angularVelocity};
    if (deformable) {
        result.push_back(deformable->position);
        result.push_back(deformable->velocity);
    }
    return result;
}

StateExpressions Model::stateInputs(uint32_t batch, std::string_view prefix) const {
    if (!batch) throw std::invalid_argument("state batch size must be positive");
    const auto field = [prefix](const char* name, tensor::Shape shape) {
        return tensor::input(std::string(prefix) + name, std::move(shape));
    };
    StateExpressions result;
    if (!impl->rigid.empty()) {
        const auto bodies = indexOf(impl->rigid.size());
        const tensor::Shape xyz{bodies, batch, 3};
        result.rigid = {field("origin", xyz), field("orientation", {bodies, batch, 4}),
                        field("linear_velocity", xyz), field("angular_velocity", xyz)};
    }
    if (!impl->soft.empty()) {
        const tensor::Shape xyz{indexOf(impl->topology.vertices.size()), batch, 3};
        result.deformable = {field("deformable_position", xyz), field("deformable_velocity", xyz)};
    }
    return result;
}

StateExpressions Model::initialState(uint32_t batch) const {
    using namespace tensor;
    if (!batch) throw std::invalid_argument("state batch size must be positive");
    // Broadcast a single copy of the rest geometry over the environments.
    const auto rest = [batch](const auto& rows, auto read) {
        const auto width = uint32_t(read(rows.front()).size());
        std::vector<float> values;
        values.reserve(rows.size() * width);
        for (const auto& row : rows) {
            const auto point = read(row);
            values.insert(values.end(), point.begin(), point.end());
        }
        auto field = constant({indexOf(rows.size()), 1, width}, values);
        return batch == 1 ? field : field + full({1, batch, 1}, 0);
    };
    StateExpressions result;
    const auto poses = rigidRestPoses();
    if (!poses.empty()) {
        auto zero = full({indexOf(poses.size()), batch, 3}, 0);
        result.rigid = {rest(poses, [](const Pose& p) { return p.position; }),
                        rest(poses, [](const Pose& p) { return p.orientation; }), zero, zero};
    }
    const auto vertices = deformableRestPositions();
    if (!vertices.empty())
        result.deformable = {rest(vertices, [](const Vec3& p) { return p; }),
                             full({indexOf(vertices.size()), batch, 3}, 0)};
    return result;
}

StateExpressions Model::stepState(const StateExpressions& state, const std::optional<tensor::Expr>& actions,
    float dt, RigidContactSettings contact, const std::optional<tensor::Expr>& frictionScale,
    const std::optional<tensor::Expr>& elasticityScale,
    const std::optional<tensor::Expr>& forces, const std::optional<tensor::Expr>& torques) const {
    if (!state.rigid && state.deformable && !impl->fabric.panels.empty()) {
        if (actions || frictionScale || elasticityScale || forces || torques)
            throw std::invalid_argument("use fabric_step to specify spline material fields and accelerations");
        return {{}, fabricStep(*state.deformable, dt)};
    }
    if (!state.rigid) throw std::invalid_argument("functional stepping requires rigid bodies");
    StateExpressions result;
    const auto& r = *state.rigid;
    if (state.deformable) {
        const auto& d = *state.deformable;
        auto s = coupledStep({r.origin, r.orientation, r.linearVelocity, r.angularVelocity, d.position, d.velocity},
                             actions, dt, contact, frictionScale, elasticityScale, forces, torques);
        result.rigid = {s[0], s[1], s[2], s[3]};
        result.deformable = {s[4], s[5]};
    } else {
        if (elasticityScale) throw std::invalid_argument("elasticity scale requires deformable bodies");
        auto s = rigidStep(r.origin, r.orientation, r.linearVelocity, r.angularVelocity, actions, dt, contact, frictionScale, forces, torques);
        result.rigid = {s[0], s[1], s[2], s[3]};
    }
    return result;
}

StateBinding World::bindState(std::string_view prefix) const {
    return bindStateImpl(prefix, nullptr);
}

StateExpressions World::graphState(tensor::StreamGraph& graph) const {
    return bindStateImpl({}, &graph).state;
}

StateBinding World::bindStateImpl(std::string_view prefix, tensor::StreamGraph* graph) const {
    using namespace tensor;
    StateBinding binding;
    const auto bind = [&](const char* name, TensorView view) {
        if (graph) return transpose(graph->input(view), 0, 1);
        auto expression = input(std::string(prefix) + name, view.shape());
        binding.inputs.push_back(expression);
        binding.views.push_back(std::move(view));
        return transpose(expression, 0, 1);
    };
    // All descriptors start at aligned buffer bases. Slice and transpose in the expression
    // so even the orientation at byte offset 12 can feed a Vulkan tensor program.
    const auto components = [](const Expr& value, uint32_t first, uint32_t count) {
        std::vector<Expr> selected;
        for (uint32_t i = 0; i < count; ++i) selected.push_back(select(value, 2, first + i));
        return stack(selected);
    };
    const auto& pc = impl->parameters;
    const auto vertices = pc.counts[0], bodies = pc.counts[1];
    const Shape motionShape{pc.batch[0], 3 * vertices + 6 * bodies, 4};
    const Shape motionStrides{indexOf(4ull * pc.batch[1]), 4, 1};
    auto scratch = bind("world_motion", TensorView({impl->state, 0, impl->state->size()}, motionShape, motionStrides));
    const auto velocities = [&](uint32_t rows, uint32_t start, uint32_t stride) {
        std::vector<uint32_t> indices(rows);
        for (uint32_t i = 0; i < rows; ++i) indices[i] = start + i * stride;
        return components(gather(scratch, constant({rows}, indices)), 0, 3);
    };
    if (bodies) {
        auto poses = bind("world_pose", impl->poses->view());
        binding.state.rigid = {components(poses, 0, 3), components(poses, 3, 4),
                               velocities(bodies, 3 * vertices + 4, 6), velocities(bodies, 3 * vertices + 5, 6)};
    }
    if (vertices)
        binding.state.deformable = {bind("world_positions", impl->positions->view()), velocities(impl->realCount, 2, 3)};
    return binding;
}

World::World(const Model::Impl& model, ResourceGroup& resources, AVBD settings, uint32_t batchSize, bool cudaShared,
             bool contactReport)
    : impl(std::make_unique<Impl>(model, resources, settings, batchSize, cudaShared, contactReport)) {}
World::~World() = default;

std::unique_ptr<World> Model::compile(ResourceGroup& resources, AVBD settings, uint32_t batchSize, bool cudaShared) const {
    return std::unique_ptr<World>(new World(*impl, resources, settings, batchSize, cudaShared, false));
}

std::unique_ptr<World> Model::compileWithContactReport(ResourceGroup& resources, AVBD settings, uint32_t batchSize,
                                                       bool cudaShared) const {
    return std::unique_ptr<World>(new World(*impl, resources, settings, batchSize, cudaShared, true));
}

void World::appendStep(tensor::Sequence& sequence, float dt, uint32_t substeps, const StepInputs& inputs) {
    std::lock_guard lock(impl->submissionMutex);
    auto pc = impl->forStep(dt, substeps);
    // Sequences capture raw buffer bindings. They cannot participate in the
    // synchronous overflow retry or keep stale pointers after a resize.
    if (pc.search[2]) {
        impl->reserveContacts(impl->worstContacts);
        pc = impl->forStep(dt, substeps);
    }
    const auto solver = impl->withInputs(pc, inputs, nullptr);
    solver.advance(pc, [&](auto passes) {
        for (const auto& pass : passes)
            sequence.appendDispatch(*pass.pipeline, pass.bindings, pass.groups, pass.pushConstants);
    });
}

void World::step(float dt, uint32_t substeps) {
    impl->step(dt, substeps, {});
}

void World::step(float dt, uint32_t substeps, const tensor::TensorView& commands) {
    impl->step(dt, substeps, {commands, std::nullopt});
}

void World::stepWithInputs(float dt, uint32_t substeps, const StepInputs& inputs) {
    impl->step(dt, substeps, inputs);
}

std::shared_ptr<ComputeSubmission> World::submit(float dt, uint32_t substeps, const std::optional<tensor::TensorView>& commands) {
    return submitWithInputs(dt, substeps, StepInputs{commands, std::nullopt});
}

std::shared_ptr<ComputeSubmission> World::submitWithInputs(float dt, uint32_t substeps, const StepInputs& inputs) {
    std::lock_guard lock(impl->submissionMutex);
    auto pc = impl->forStep(dt, substeps);
    const auto solver = impl->withInputs(pc, inputs, nullptr);
    return solver.advance(pc, [&](auto passes) { return impl->device->submitCompute(passes); });
}

void World::record(DrawContext& frame, float dt, uint32_t substeps) {
    recordWithInputs(frame, dt, substeps, StepInputs{});
}

void World::record(DrawContext& frame, float dt, uint32_t substeps, const tensor::TensorView& commands) {
    recordWithInputs(frame, dt, substeps, StepInputs{commands, std::nullopt});
}

void World::recordWithInputs(DrawContext& frame, float dt, uint32_t substeps, const StepInputs& inputs) {
    if (frame.ownerDevice() != impl->device)
        throw std::invalid_argument("physics frame belongs to another device");
    auto* context = dynamic_cast<IDrawContext*>(&frame);
    if (!context || !context->isRecording())
        throw std::logic_error("physics recording requires an active frame");
    std::lock_guard lock(impl->submissionMutex);
    auto pc = impl->forStep(dt, substeps);
    const auto solver = impl->withInputs(pc, inputs, &frame);
    solver.advance(pc, [&](auto passes) { context->dispatchBatch(passes); });
}

std::span<const RigidBody> World::kinematicBodies() const { return impl->kinematics; }

void World::reset() {
    std::lock_guard lock(impl->submissionMutex);
    impl->device->dispatch(impl->solver.command(impl->parameters));
}

void World::reset(std::span<const uint32_t> instances) {
    if (instances.empty())
        return;
    auto indices = std::vector(instances.begin(), instances.end());
    for (auto index : indices)
        impl->checkInstance(index);
    std::ranges::sort(indices);
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    std::lock_guard lock(impl->submissionMutex);
    std::vector<Parameters> updates;
    for (std::size_t first = 0; first < indices.size();) {
        std::size_t end = first + 1;
        while (end < indices.size() && indices[end] == indices[end - 1] + 1)
            ++end;
        auto pc = impl->parameters;
        pc.batch[2] = indices[first];
        pc.batch[3] = indexOf(end - first);
        updates.push_back(pc);
        first = end;
    }
    std::vector<ComputeDispatch> commands;
    commands.reserve(updates.size());
    for (const auto& pc : updates)
        commands.push_back(impl->solver.command(pc));
    impl->device->dispatchBatch(commands);
}

void World::setRigidState(RigidBody body, Pose pose, Vec3 linear, Vec3 angular, uint32_t instance) {
    if (impl->motions.at(Index(body)) == Motion::stationary)
        throw std::invalid_argument("static body state is part of the compiled model");
    if (!finite(linear) || !finite(angular))
        throw std::invalid_argument("rigid velocities must be finite");
    pose = checkedPose(pose);
    const auto region = this->pose(body, instance).region();
    const auto& p = pose.position;
    const auto& q = pose.orientation;
    const std::array values{p[0], p[1], p[2], q[0], q[1], q[2], q[3]};
    const auto offset = impl->velocityOffset(body, instance);
    const std::array velocities{pack(asGlm(linear)), pack(asGlm(angular))};
    std::lock_guard lock(impl->submissionMutex);
    impl->device->waitIdle();
    region.buffer->setData(region.byteOffset, values.begin(), values.end());
    impl->state->setData(offset, velocities.begin(), velocities.end());
    if (impl->parameters.steps[3] & warmStart) {
        const auto bodies = impl->parameters.counts[1];
        const auto first = (size_t(instance) + 1) * impl->parameters.batch[1] - size_t(historyWords) * bodies
                         - (impl->parameters.counts[0] - impl->realCount);
        const std::vector<Word> empty(bodies);
        impl->state->setData(first * sizeof(Word), empty.begin(), empty.end());
    }
}

void World::setKinematicPose(RigidBody body, Pose pose, Vec3 linear, Vec3 angular, uint32_t instance) {
    if (impl->motions.at(Index(body)) != Motion::kinematic)
        throw std::invalid_argument("prescribed motion requires a kinematic body");
    setRigidState(body, pose, linear, angular, instance);
}

void World::setVertexVelocities(DeformableBody body, std::span<const Vec3> velocities, uint32_t instance) {
    impl->checkInstance(instance);
    const auto& range = impl->soft.at(Index(body));
    if (velocities.size() != range.count)
        throw std::invalid_argument("one velocity is required per deformable vertex");
    // Prediction overwrites the two scratch rows preceding each velocity.
    std::vector<Word> rows(3ull * range.count);
    for (size_t i = 0; i < range.count; ++i) {
        if (!finite(velocities[i]))
            throw std::invalid_argument("vertex velocities must be finite");
        if (!impl->pinned[range.first + i])
            rows[3 * i + 2] = pack(asGlm(velocities[i]));
    }
    const auto offset = std::size_t(instance) * impl->parameters.batch[1] + 3ull * range.first;
    std::lock_guard lock(impl->submissionMutex);
    impl->device->waitIdle();
    impl->state->setData(offset * sizeof(Word), rows.begin(), rows.end());
}

void World::setElasticity(DeformableBody body, float young, float poisson, uint32_t instance) {
    impl->checkInstance(instance);
    const auto& range = impl->soft.at(Index(body));
    if (impl->panels.contains(Index(body))) throw std::invalid_argument("fabric coefficients are compiled into the world");
    auto k = elasticity(young, poisson, range.thickness);
    if (range.law == ElasticLaw::StableNeoHookean) k.z = -1;
    k.w = range.damping;
    const auto stride = impl->parameters.batch[1];
    const auto offset = std::size_t(instance) * stride + 3ull * impl->parameters.counts[0] +
                        6ull * impl->parameters.counts[1] + Index(body);
    std::lock_guard lock(impl->submissionMutex);
    impl->device->waitIdle();
    impl->state->setData(offset * sizeof(glm::vec4), reinterpret_cast<const char*>(&k), sizeof(k));
}

void World::setMotorCommands(std::span<const float> commands, uint32_t instance) {
    const auto offset = impl->jointOffset(instance) + std::size_t(impl->parameters.joints[1]) * sizeof(Word);
    if (commands.size() != impl->parameters.joints[2] || !finite(commands))
        throw std::invalid_argument("one finite command is required per rigid motor");
    if (commands.empty())
        return;
    std::vector<Word> padded;
    padded.reserve(commands.size());
    for (float command : commands)
        padded.push_back(pack(std::clamp(command, -1.f, 1.f), 0, 0, 0));
    std::lock_guard lock(impl->submissionMutex);
    impl->device->waitIdle();
    impl->state->setData(offset, padded.begin(), padded.end());
}

tensor::TensorView World::jointState(Joint joint, uint32_t instance) const {
    if (Index(joint) >= impl->parameters.joints[1])
        throw std::out_of_range("physics joint is out of range");
    const auto offset = impl->jointOffset(instance) + std::size_t(Index(joint)) * sizeof(Word);
    return tensor::TensorView({impl->state, offset, 2 * sizeof(float)}, {2});
}

tensor::TensorView World::positions(DeformableBody body, uint32_t instance) const {
    const auto& range = impl->soft.at(Index(body));
    return impl->view(*impl->positions, instance, range.first, range.count, 3);
}
tensor::TensorView World::pose(RigidBody body, uint32_t instance) const {
    return impl->view(*impl->poses, instance, impl->rigidBodyIndex(body), 1, 7);
}
tensor::TensorView World::rigidVelocity(RigidBody body, uint32_t instance) const {
    const auto offset = impl->velocityOffset(body, instance);
    return tensor::TensorView({impl->state, offset, 7 * sizeof(float)}, {2, 3}, {4, 1});
}
std::unique_ptr<SampledSurface> World::sampleSurface(DeformableBody body, std::array<Index, 2> resolution,
                                                     Index instance) const {
    impl->checkInstance(instance);
    auto offset = instance * impl->realCount + impl->soft.at(Index(body)).first;
    return detail::sample(*impl->resources, impl->panels.at(Index(body)), *impl->positions, offset, resolution);
}

void World::setFabricMaterial(DeformableBody body, std::span<const FabricMaterial> field) {
    if (!impl->solver.fabric) throw std::invalid_argument("expected a spline shell");
    std::lock_guard lock(impl->submissionMutex);
    impl->device->waitIdle();
    impl->solver.fabric->update(Index(body), field);
}

void World::setConstraintWeights(Constraint id, std::span<const float> weights) {
    auto range = impl->constraintRange(id);
    if (weights.size() != range.count || !std::ranges::all_of(weights, [](float w) { return w >= 0 && w <= 1; }))
        throw std::invalid_argument("expected one weight in [0,1] per constraint row");
    std::lock_guard lock(impl->submissionMutex);
    impl->device->waitIdle();
    impl->solver.fabric->weights.buffer->setData(range.first * sizeof(float), weights.begin(), weights.end());
}
void World::setConstraintTargets(Constraint id, std::span<const Vec3> targets) {
    auto range = impl->constraintRange(id);
    if (targets.size() != range.count || !std::ranges::all_of(targets, [](Vec3 p) { return finite(p); }))
        throw std::invalid_argument("expected one finite target per constraint row");
    std::lock_guard lock(impl->submissionMutex);
    impl->device->waitIdle();
    impl->solver.fabric->targets.buffer->setData(range.first * sizeof(Vec3), targets.begin(), targets.end());
}
void World::setConstraintWeights(Constraint id, const tensor::TensorView& weights) {
    impl->copyConstraint(id, weights, false);
}
void World::setConstraintTargets(Constraint id, const tensor::TensorView& targets) {
    impl->copyConstraint(id, targets, true);
}

const tensor::Tensor& World::positionTensor() const { return *impl->positions; }
const tensor::Tensor& World::poseTensor() const { return *impl->poses; }
const tensor::Tensor& World::jointTensor() const { return *impl->jointReadings; }
const tensor::Tensor& World::contactForceTensor() const { return *impl->contactForces; }
std::vector<ContactPoint> World::contactReport(uint32_t instance) const {
    std::lock_guard lock(impl->submissionMutex);
    const auto rows = impl->readReportRows(instance);
    const auto rigidCount = impl->parameters.counts[1];
    const auto body = [rigidCount](Index id) -> std::variant<RigidBody, DeformableBody> {
        if (id < rigidCount) return RigidBody(id);
        return DeformableBody(id - rigidCount);
    };
    std::vector<ContactPoint> result;
    result.reserve(rows.size());
    for (const auto& [a, b, fraction] : rows)
        result.push_back({body(a.handle), body(b.handle), a.point, b.point,
                          fraction < 0 ? std::nullopt : std::optional(fraction)});
    return result;
}
CollisionStatus World::collisionStatus() const {
    std::lock_guard lock(impl->submissionMutex);
    std::vector<Word> rows(batchSize());
    const auto region = impl->collisionStats->view().region();
    region.buffer->getData(region.byteOffset, reinterpret_cast<char*>(rows.data()), rows.size() * sizeof(Word));
    CollisionStatus status;
    for (Index i = 0; i < rows.size(); ++i) {
        if (rows[i][2]) status.overflowingInstances.push_back(i);
        if (rows[i][3]) status.rolledBack = true;
    }
    return status;
}

bool World::retryOverflow(float dt, uint32_t substeps, const StepInputs& inputs) {
    return impl->step(dt, substeps, inputs, true);
}

const tensor::Tensor& World::collisionStatsTensor() const { return *impl->collisionStats; }
const tensor::Tensor& World::solverStatsTensor() const { return *impl->solverStats; }
uint32_t World::contactCapacity() const {
    std::lock_guard lock(impl->submissionMutex);
    return impl->parameters.counts[3];
}
void World::reserveContacts(uint32_t capacity) {
    std::lock_guard lock(impl->submissionMutex);
    impl->reserveContacts(capacity);
}
void World::reserveMaxContacts() {
    reserveContacts(impl->worstContacts);
}
uint32_t World::batchSize() const { return impl->parameters.batch[0]; }

} // namespace hotfish::physics
