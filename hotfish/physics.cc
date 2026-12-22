// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/physics.hpp>
#include "common.hpp"
#include "physics_joints.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <type_traits>
#include <unordered_map>

extern "C" {
extern uint8_t physics_comp_spv_data[];
extern unsigned physics_comp_spv_size;
}

namespace hotfish::physics {
namespace {

using Flag = BufferUsageFlag;
using Word = std::array<uint32_t, 4>;
using Index = uint32_t;
constexpr Index absent = std::numeric_limits<Index>::max();
constexpr Index samplesPerPair = 8;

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
    float young;
    float poisson;
};

struct Attachment {
    DeformableBody body;
    Index vertex;
    RigidBody rigid;
    Vec3 localPoint;
};

struct SoftRange {
    Index first, count;
    float thickness;
    float young, poisson;
};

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

Index indexOf(std::size_t size) {
    if (size >= absent)
        throw std::length_error("physics model exceeds 32-bit GPU indexing");
    return static_cast<Index>(size);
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
    std::array<ComputeBinding, 11> bindings;
    ComputePipeline* pipeline;

    ComputeDispatch command(const Parameters& parameters) const {
        const auto groups = (parameters.batch[3] - 1) / 32 + 1;
        const auto x = std::min(groups, 65535u);
        return {pipeline, bindings, std::as_bytes(std::span(&parameters, 1)),
                {x, (groups - 1) / x + 1, 1}};
    }

    decltype(auto) advance(const Parameters& parameters, auto&& run) const {
        if (parameters.search[2] == 0) {
            const auto single = command(parameters);
            return run(std::span<const ComputeDispatch>(&single, 1));
        }
        auto clear = parameters, restore = parameters;
        clear.batch[3] = 1;
        clear.search[3] = 1;
        restore.search[3] = 2;
        const std::array passes{command(clear), command(parameters), command(restore)};
        return run(std::span<const ComputeDispatch>(passes));
    }
};

struct SearchLeaf {
    Index id;
    glm::dvec3 center;
};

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
    std::vector<SoftDefinition> soft;
    std::vector<Attachment> attachments;
    std::vector<JointDefinition> joints;
    Index motors = 0;
};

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

SDFCollider::SDFCollider(const geom::SignedDistanceField& field, float margin)
    : grid(std::make_shared<geom::SignedDistanceField>(field)), clearance(margin) {
    if (!(margin >= 0) || !std::isfinite(margin))
        throw std::invalid_argument("SDF margin must be nonnegative and finite");
    const auto [nx, ny, nz] = field.size();
    const auto values = field.values();
    for (Index z = 0; z < nz; ++z)
        for (Index y = 0; y < ny; ++y)
            for (Index x = 0; x < nx; ++x)
                if ((x == 0 || y == 0 || z == 0 || x == nx - 1 || y == ny - 1 || z == nz - 1) &&
                    values[(std::size_t(z) * ny + y) * nx + x] <= margin)
                    throw std::invalid_argument("SDF contact margin must fit inside the positive grid boundary");
    if (std::ranges::none_of(values, [](float d) { return d < 0; }))
        throw std::invalid_argument("SDF collider must contain an interior");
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
    impl->joints.push_back({type, parent ? Index(*parent) : absent, Index(child), frame(a ? a->pose : Pose{}),
                           frame(b.pose), settings, limits});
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
    for (const auto& body : impl->soft)
        for (const auto& vertex : body.vertices)
            result.push_back(asArray(vertex));
    return result;
}

std::array<tensor::Expr, 4> Model::rigidStep(const tensor::Expr& positions, const tensor::Expr& orientations,
    const tensor::Expr& linearVelocity, const tensor::Expr& angularVelocity, const std::optional<tensor::Expr>& actions,
    float dt, RigidContactSettings contact, const std::optional<tensor::Expr>& frictionScale) const {
    if (!impl->soft.empty())
        throw std::invalid_argument("rigid_step accepts rigid-only models");
    return detail::step(impl->rigid, impl->joints, impl->motors, impl->gravity, positions, orientations,
                        linearVelocity, angularVelocity, actions, dt, contact, frictionScale).rigid;
}

std::array<tensor::Expr, 6> Model::coupledStep(const std::array<tensor::Expr, 6>& state,
    const std::optional<tensor::Expr>& actions, float dt, RigidContactSettings contact,
    const std::optional<tensor::Expr>& frictionScale, const std::optional<tensor::Expr>& elasticityScale) const {
    if (impl->rigid.empty() || impl->soft.empty())
        throw std::invalid_argument("coupled_step requires rigid and deformable bodies");
    detail::SoftStep soft{state[4], state[5], elasticityScale.value_or(tensor::Expr(1.f)), {}, {}, {}, {}};
    std::vector<Index> offsets;
    for (const auto& body : impl->soft) {
        const auto first = indexOf(soft.vertices.size());
        indexOf(soft.vertices.size() + body.vertices.size());
        offsets.push_back(first);
        const auto coeff = elasticity(body.young, body.poisson, body.thickness);
        for (size_t i = 0; i < body.vertices.size(); ++i) {
            const float inverseMass = body.masses[i] > 0 ? 1 / body.masses[i] : 0;
            if (!std::isfinite(inverseMass))
                throw std::invalid_argument("deformable mass exceeds float32 range");
            soft.vertices.push_back({asArray(body.vertices[i]), inverseMass});
        }
        for (const auto& face : body.faces)
            soft.faces.push_back({{first + face[0], first + face[1], first + face[2]}, body.contact.friction, .5f * body.thickness});
        for (const auto& element : body.elements) {
            auto ids = element.vertices;
            for (auto& id : ids)
                if (id != absent) id += first;
            detail::SoftElement copy{ids, {}, element.measure, element.restAngle, coeff.x, coeff.y, coeff.z};
            std::ranges::transform(element.gradients, copy.gradients.begin(), asArray);
            soft.elements[element.kind].push_back(copy);
        }
    }
    for (const auto& attachment : impl->attachments) {
        const auto vertex = offsets[Index(attachment.body)] + attachment.vertex;
        const auto rigid = Index(attachment.rigid);
        if (soft.vertices[vertex].inverseMass == 0 && impl->rigid[rigid].motion != Motion::dynamic)
            throw std::invalid_argument("an attachment needs at least one dynamic endpoint");
        soft.attachments.push_back({vertex, rigid, attachment.localPoint});
    }
    const auto step = detail::step(impl->rigid, impl->joints, impl->motors, impl->gravity, state[0], state[1],
                                  state[2], state[3], actions, dt, contact, frictionScale, &soft);
    return {step.rigid[0], step.rigid[1], step.rigid[2], step.rigid[3], step.deformable[0], step.deformable[1]};
}

tensor::Expr Model::jointCoordinates(const tensor::Expr& positions, const tensor::Expr& orientations) const {
    return detail::jointCoordinates(impl->rigid.size(), impl->joints, positions, orientations);
}

DeformableBody Model::addShell(const geom::TriangleMesh& mesh, ElasticMaterial material, float thickness, Pose pose,
                              ContactMaterial contact) {
    checkPositive(material.density, "shell density");
    checkPositive(thickness, "shell thickness");
    elasticity(material.youngModulus, material.poissonRatio, thickness);
    checkContact(contact);
    pose = checkedPose(pose);
    if (mesh.numTriangles() == 0 || mesh.numVertices() == 0)
        throw std::invalid_argument("shell requires an indexed triangle mesh");
    SoftDefinition shell{{}, {}, {}, {}, contact, thickness, material.youngModulus, material.poissonRatio};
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
    const auto id = DeformableBody(indexOf(impl->soft.size()));
    impl->soft.push_back(std::move(shell));
    return id;
}

DeformableBody Model::addSolid(std::span<const Vec3> vertices, std::span<const Tetrahedron> tetrahedra,
                               ElasticMaterial material, Pose pose, ContactMaterial contact) {
    checkPositive(material.density, "solid density");
    elasticity(material.youngModulus, material.poissonRatio, 0);
    checkContact(contact);
    pose = checkedPose(pose);
    if (vertices.empty() || tetrahedra.empty())
        throw std::invalid_argument("solid requires a tetrahedral mesh");
    SoftDefinition solid{{}, {}, {}, {}, contact, 0, material.youngModulus, material.poissonRatio};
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
    const auto id = DeformableBody(indexOf(impl->soft.size()));
    impl->soft.push_back(std::move(solid));
    return id;
}

void Model::pinVertices(DeformableBody body, std::span<const uint32_t> vertices) {
    auto& soft = impl->soft.at(Index(body));
    if (std::ranges::any_of(vertices, [&](Index v) { return v >= soft.masses.size(); }))
        throw std::out_of_range("pin vertex is out of range");
    for (auto v : vertices)
        soft.masses[v] = 0;
}

void Model::attachVertex(DeformableBody body, uint32_t vertex, RigidBody rigid, Vec3 localPoint) {
    if (vertex >= impl->soft.at(Index(body)).vertices.size() || Index(rigid) >= impl->rigid.size())
        throw std::out_of_range("attachment endpoint is out of range");
    if (!finite(localPoint))
        throw std::invalid_argument("attachment point must be finite");
    impl->attachments.push_back({body, vertex, rigid, localPoint});
}

tensor::Expr Model::elasticEnergy(DeformableBody body, const tensor::Expr& positions,
                                  const tensor::Expr& young, const tensor::Expr& poisson) const {
    using namespace tensor;
    const auto& rest = impl->soft.at(Index(body));
    if (positions.shape() != Shape{indexOf(rest.vertices.size()), 3} || positions.dtype() != DType::float32)
        throw std::invalid_argument("elastic energy expects float32 (vertex_count, 3) positions");
    if (!young.shape().empty() || !poisson.shape().empty())
        throw std::invalid_argument("elastic energy requires scalar material parameters");

    const bool planeStress = rest.thickness > 0;
    const Index dimensions = planeStress ? 2 : 3;
    const Index corners = dimensions + 1;
    std::vector<Index> indices;
    std::vector<float> gradients, measures;
    for (const auto& element : rest.elements) {
        if (element.kind == 2)
            continue;
        indices.insert(indices.end(), element.vertices.begin(), element.vertices.begin() + corners);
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
    return sum(constant({count}, measures) * strainEnergy(trace, squareNorm, young, poisson, planeStress), 0);
}

struct World::Impl {
    std::unique_ptr<ResourceGroup> resources;
    Device* device;
    Parameters parameters{};
    RepeatedStep solver{};
    std::unique_ptr<ResourceGroup> collisionStorage;
    std::unique_ptr<tensor::Tensor> positions, poses, jointReadings, contactForces, collisionStats;
    std::vector<SoftRange> soft;
    std::vector<Motion> motions;
    Index searchNodes = 0;
    Index worstContacts = 0;
    Buffer* state;
    std::mutex submissionMutex;

    Impl(const Model::Impl& model, ResourceGroup& owner, AVBD settings, Index batch, bool cudaShared)
        : resources(owner.addResourceGroup()), device(owner.ownerDevice()) {
        if (!device || batch == 0 || settings.iterations == 0)
            throw std::invalid_argument("physics requires a device, a positive batch size and solver iterations");
        if (model.soft.empty() && model.rigid.empty())
            throw std::invalid_argument("physics model is empty");

        std::vector<Word> vertices, elements, faces, rigids, samples, attachments, coefficients, joints;
        std::vector<SearchLeaf> faceLeaves, rigidLeaves;
        std::vector<Word> planes;
        std::vector<std::vector<Index>> incidence;
        std::vector<float> grid;
        std::unordered_map<const geom::SignedDistanceField*, std::array<Index, 3>> grids;
        for (const auto& body : model.soft) {
            const Index first = indexOf(vertices.size() / 2), material = indexOf(soft.size());
            soft.push_back({first, indexOf(body.vertices.size()), body.thickness, body.young, body.poisson});
            const auto k = elasticity(body.young, body.poisson, body.thickness);
            coefficients.push_back(pack(k.x, k.y, k.z, 0));
            incidence.resize(first + body.vertices.size());
            for (const auto& element : body.elements) {
                auto ids = element.vertices;
                const Index id = indexOf(elements.size() / 6);
                for (auto& v : ids) {
                    if (v == absent)
                        continue;
                    v += first;
                    incidence[v].push_back(id);
                }
                elements.push_back(ids);
                for (const auto& g : element.gradients)
                    elements.push_back(pack(g));
                auto packed = pack(element.measure, element.restAngle, 0, 0);
                packed[2] = material;
                packed[3] = element.kind;
                elements.push_back(packed);
            }
            for (const auto& face : body.faces) {
                if (settings.broadPhase) {
                    const auto center = (glm::dvec3(body.vertices[face[0]]) + glm::dvec3(body.vertices[face[1]]) +
                                         glm::dvec3(body.vertices[face[2]])) / 3.0;
                    faceLeaves.push_back({indexOf(faces.size() / 2), center});
                }
                faces.push_back({first + face[0], first + face[1], first + face[2], material});
                faces.push_back(pack(body.contact.friction, 0.5f * body.thickness, 0, 0));
            }
            for (Index v = 0; v < body.vertices.size(); ++v) {
                const float mass = body.masses[v];
                const float inverseMass = mass > 0 ? 1 / mass : 0;
                if (!std::isfinite(inverseMass))
                    throw std::invalid_argument("deformable mass exceeds float32 range");
                vertices.push_back(pack(body.vertices[v], inverseMass));
                vertices.push_back({});
            }
        }
        std::vector<Word> adjacency;
        for (Index v = 0; v < incidence.size(); ++v) {
            vertices[2 * v + 1] = {indexOf(adjacency.size()), indexOf(incidence[v].size()), 0, 0};
            for (Index id : incidence[v])
                adjacency.push_back({id, 0, 0, 0});
        }
        for (const auto& attachment : model.attachments) {
            const auto a = soft.at(Index(attachment.body)).first + attachment.vertex;
            if (vertices[2 * a][3] == 0 && model.rigid.at(Index(attachment.rigid)).motion != Motion::dynamic)
                throw std::invalid_argument("an attachment needs at least one dynamic endpoint");
            attachments.push_back({a, Index(attachment.rigid), 0, 0});
            attachments.push_back(pack(asGlm(attachment.localPoint)));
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
            float margin = 0, spacing = 0;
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
                auto [it, fresh] = grids.try_emplace(&field, std::array{indexOf(grid.size()), firstSample, 0u});
                if (fresh) {
                    const auto values = field.values();
                    grid.insert(grid.end(), values.begin(), values.end());
                    for (const auto& point : detail::surfaceSamples(field))
                        samples.push_back(pack(asGlm(point)));
                    it->second[2] = indexOf(samples.size() - firstSample);
                }
                dims = {nx, ny, nz, it->second[0]};
                sampleOffset = it->second[1];
                sampleCount = it->second[2];
            }
            if (type != 3)
                sampleCount = indexOf(samples.size() - firstSample);
            rigids.push_back(pack(lo, margin));
            rigids.push_back(pack(hi, spacing));
            rigids.push_back(dims);
            rigids.push_back({type, Index(body.motion), sampleOffset, sampleCount});
            rigids.push_back(pack(inertia[0][1], inertia[0][2], inertia[1][2], 0));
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
            joints.push_back(pack(limits[0], limits[1], joint.maxEffort, float(k.collideConnected)));
        }
        constexpr uint64_t limit = absent - 1;
        const uint64_t rigidPairs = uint64_t(bodyCount) * (bodyCount ? bodyCount - 1 : 0) / 2;
        const uint64_t softPairs = uint64_t(faceCount) * bodyCount;
        worstContacts = Index(std::clamp(samplesPerPair * std::min(limit, rigidPairs) + std::min(limit, softPairs) +
                                         attachmentCount, uint64_t(1), limit));
        // Worlds with a small worst case can use one dispatch without a rollback checkpoint.
        const auto estimate = std::max<uint64_t>(512, 16ull * bodyCount + 4ull * faceCount + attachmentCount);
        const auto requested = settings.contactCapacity ? uint64_t(settings.contactCapacity) : estimate;
        const auto capacity = Index(std::min(requested, uint64_t(worstContacts)));
        const auto stride = indexOf(std::max<std::size_t>(1, 3ull * vertexCount + 6ull * bodyCount +
                                                         soft.size() + jointCount + model.motors));
        indexOf(std::size_t(stride) * batch);
        indexOf(std::size_t(vertexCount) * batch * 3);
        indexOf(std::size_t(bodyCount) * batch * 7);
        indexOf(std::size_t(jointCount) * batch * 2);
        indexOf(std::size_t(model.motors) * batch);
        indexOf(grid.size());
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
        if (faceLeaves.size() >= 64 && bodyCount != 0) appendSearchTree(trees, faceLeaves);
        searchNodes = indexOf(trees.size());
        const auto planeTable = append(planes);
        const auto searchTable = indexOf(table.size());
        table.push_back({rigidNodes, searchNodes, planeTable, indexOf(planes.size())});
        append(trees);
        parameters = {{vertexCount, bodyCount, faceCount, 0}, {eo, fo, ro, so},
                      {ao, jo, attachmentCount, mo}, {batch, stride, 0, batch},
                      {settings.iterations, 0, indexOf(soft.size()), 0}, {model.gravity[0], model.gravity[1], model.gravity[2], 0},
                      {rjo, jointCount, model.motors, 0}, {searchTable, 0, 0, 0}};
        const auto flags = Flag::Storage | (cudaShared ? Flag::CudaShared : Flag::Shared);
        positions = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, std::max(1u, vertexCount), 3},
                                                     flags | Flag::Vertices);
        poses = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, std::max(1u, bodyCount), 7}, flags);
        jointReadings = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, std::max(1u, jointCount), 2}, flags);
        contactForces = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, std::max(1u, bodyCount), 3}, flags);
        collisionStats = std::make_unique<tensor::Tensor>(*resources, tensor::Shape{batch, 4},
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
                           {}, {}, ComputeBinding{collisionStats->view().region(), ComputeAccess::readWrite}};
        // The unbound-command path reads the per-environment commands from state.
        solver.bindings[8] = {BufferRegion{solver.bindings[3].region.buffer, 0, sizeof(Word)}, ComputeAccess::read};
        reserveContacts(capacity);
        solver.pipeline = resources->addComputePipeline(Shader(physics_comp_spv_data, physics_comp_spv_size),
                                                        solver.bindings.size(), sizeof(Parameters));
        device->dispatch(solver.command(parameters));
    }

    void reserveContacts(Index requested) {
        if (!requested) throw std::invalid_argument("contact capacity must be positive");
        const auto capacity = std::min(requested, worstContacts);
        if (capacity <= parameters.counts[3]) return;
        const auto batch = parameters.batch[0], vertices = parameters.counts[0], bodies = parameters.counts[1];
        const uint64_t searchWords = 6ull * searchNodes + vertices + bodies + 1 + 4ull * capacity;
        const uint64_t backup = capacity < worstContacts ?
                                4ull * parameters.batch[1] + 3ull * vertices + 7ull * bodies + 3ull * std::max(1u, bodies) : 0;
        // Check shader indices before calculating byte sizes or replacing any allocation.
        const auto stride = indexOf(searchWords + backup);
        const auto scratchWords = indexOf(2ull + uint64_t(stride) * batch);
        const auto contactSlots = indexOf(uint64_t(capacity) * batch);
        const auto scratchBytes = uint64_t(scratchWords) * sizeof(Index);
        const auto contactBytes = uint64_t(contactSlots) * 7 * sizeof(Word);
        auto* vulkan = dynamic_cast<IVulkanDevice*>(device);
        if (vulkan && std::max(scratchBytes, contactBytes) > vulkan->vkDeviceProperties()->limits.maxStorageBufferRange)
            throw std::length_error("physics contact storage exceeds the Vulkan storage buffer range");

        auto storage = resources->addResourceGroup();
        auto* contacts = storage->allocateBuffer(contactBytes, Flag::Storage);
        auto* scratch = storage->allocateBuffer(scratchBytes, Flag::Storage | Flag::Writable);
        const std::array<Index, 2> status{};
        scratch->setData(0, status.begin(), status.end());
        solver.bindings[5] = {{contacts, 0, size_t(contactBytes)}, ComputeAccess::readWrite};
        solver.bindings[9] = {{scratch, 0, size_t(scratchBytes)}, ComputeAccess::readWrite};
        parameters.counts[3] = capacity;
        parameters.search[1] = stride;
        parameters.search[2] = backup ? indexOf(searchWords) : 0;
        collisionStorage = std::move(storage);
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

    RepeatedStep withCommands(const tensor::TensorView& commands, const DrawContext* frame) const {
        commands.requireFrame(frame);
        const auto motors = parameters.joints[2];
        if (!motors || commands.shape() != tensor::Shape{parameters.batch[0], motors} ||
            commands.dtype() != DType::float32 || !commands.isPacked())
            throw std::invalid_argument("motor commands require a packed float32 (batch, motors) tensor");
        const auto region = commands.region();
        for (const auto& binding : solver.bindings)
            if (binding.access != ComputeAccess::read && binding.region.buffer == region.buffer)
                throw std::invalid_argument("motor commands must not alias writable world storage");
        auto result = solver;
        result.bindings[8] = {region, ComputeAccess::read};
        return result;
    }

    void step(float dt, uint32_t substeps, const std::optional<tensor::TensorView>& commands = std::nullopt) {
        std::lock_guard lock(submissionMutex);
        for (;;) {
            auto pc = forStep(dt, substeps);
            pc.joints[3] = bool(commands);
            const auto dispatch = commands ? withCommands(*commands, nullptr) : solver;
            dispatch.advance(pc, [&](auto passes) { device->dispatchBatch(passes); });
            if (pc.search[2] == 0) return;
            Index rolledBack = 0;
            collisionStats->view().region().buffer->getData(3 * sizeof(Index), reinterpret_cast<char*>(&rolledBack), sizeof(Index));
            if (!rolledBack) return;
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

World::World(const Model::Impl& model, ResourceGroup& resources, AVBD settings, uint32_t batchSize, bool cudaShared)
    : impl(std::make_unique<Impl>(model, resources, settings, batchSize, cudaShared)) {}
World::~World() = default;

std::unique_ptr<World> Model::compile(ResourceGroup& resources, AVBD settings, uint32_t batchSize, bool cudaShared) const {
    return std::unique_ptr<World>(new World(*impl, resources, settings, batchSize, cudaShared));
}

void World::step(float dt, uint32_t substeps) {
    impl->step(dt, substeps);
}

void World::step(float dt, uint32_t substeps, const tensor::TensorView& commands) {
    impl->step(dt, substeps, commands);
}

std::shared_ptr<ComputeSubmission> World::submit(float dt, uint32_t substeps, const std::optional<tensor::TensorView>& commands) {
    std::lock_guard lock(impl->submissionMutex);
    auto pc = impl->forStep(dt, substeps);
    pc.joints[3] = bool(commands);
    const auto solver = commands ? impl->withCommands(*commands, nullptr) : impl->solver;
    return solver.advance(pc, [&](auto passes) { return impl->device->submitCompute(passes); });
}

void World::record(DrawContext& frame, float dt, uint32_t substeps) {
    if (frame.ownerDevice() != impl->device)
        throw std::invalid_argument("physics frame belongs to another device");
    if (!frame.isActive())
        throw std::logic_error("physics recording requires an active frame");
    std::lock_guard lock(impl->submissionMutex);
    const auto pc = impl->forStep(dt, substeps);
    impl->solver.advance(pc, [&](auto passes) {
        for (const auto& pass : passes) frame.dispatch(pass);
    });
}

void World::record(DrawContext& frame, float dt, uint32_t substeps, const tensor::TensorView& commands) {
    if (frame.ownerDevice() != impl->device)
        throw std::invalid_argument("physics frame belongs to another device");
    if (!frame.isActive())
        throw std::logic_error("physics recording requires an active frame");
    std::lock_guard lock(impl->submissionMutex);
    auto pc = impl->forStep(dt, substeps);
    pc.joints[3] = 1;
    const auto solver = impl->withCommands(commands, &frame);
    solver.advance(pc, [&](auto passes) {
        for (const auto& pass : passes) frame.dispatch(pass);
    });
}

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
}

void World::setKinematicPose(RigidBody body, Pose pose, Vec3 linear, Vec3 angular, uint32_t instance) {
    if (impl->motions.at(Index(body)) != Motion::kinematic)
        throw std::invalid_argument("prescribed motion requires a kinematic body");
    setRigidState(body, pose, linear, angular, instance);
}

void World::setElasticity(DeformableBody body, float young, float poisson, uint32_t instance) {
    impl->checkInstance(instance);
    const auto& range = impl->soft.at(Index(body));
    const auto k = elasticity(young, poisson, range.thickness);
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
const tensor::Tensor& World::positionTensor() const { return *impl->positions; }
const tensor::Tensor& World::poseTensor() const { return *impl->poses; }
const tensor::Tensor& World::jointTensor() const { return *impl->jointReadings; }
const tensor::Tensor& World::contactForceTensor() const { return *impl->contactForces; }
const tensor::Tensor& World::collisionStatsTensor() const { return *impl->collisionStats; }
uint32_t World::contactCapacity() const {
    std::lock_guard lock(impl->submissionMutex);
    return impl->parameters.counts[3];
}
void World::reserveContacts(uint32_t capacity) {
    std::lock_guard lock(impl->submissionMutex);
    impl->reserveContacts(capacity);
}
uint32_t World::batchSize() const { return impl->parameters.batch[0]; }

} // namespace hotfish::physics
