// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/physics.hpp>

#include <cmath>
#include <limits>

namespace hotfish::physics {
namespace {

using namespace tensor;
using Point = PlanarModel::Point;
constexpr uint32_t noMotor = std::numeric_limits<uint32_t>::max();

struct Particle { Point position; float inverseMass, radius; };
struct Link { uint32_t a, b; float restLength, stiffness, damping; };
struct Hinge {
    uint32_t a, pivot, b;
    float cosRest, sinRest, stiffness, damping;
    uint32_t motor = noMotor;
    float maxTorque = 0;
};

uint32_t countOf(size_t count) {
    if (count >= noMotor)
        throw std::length_error("planar model exceeds 32-bit indexing");
    return static_cast<uint32_t>(count);
}

void requirePoint(Point p) {
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]))
        throw std::invalid_argument("planar coordinates must be finite");
}

void requireCoefficient(float value, const char* name, bool positive = false) {
    if (!std::isfinite(value) || (positive ? value <= 0 : value < 0))
        throw std::invalid_argument(std::string(name) + (positive ? " must be positive and finite" : " must be nonnegative and finite"));
}

Point separation(const Particle& a, const Particle& b) {
    return {b.position[0] - a.position[0], b.position[1] - a.position[1]};
}

float linkLength(Point d) {
    const float length = std::hypot(d[0], d[1]);
    requireCoefficient(length, "planar rest length", true);
    return length;
}

Expr dot(const Expr& a, const Expr& b) { return sum(a * b, 2); }

Expr cross(const Expr& a, const Expr& b) {
    return select(a, 2, 0) * select(b, 2, 1) - select(a, 2, 1) * select(b, 2, 0);
}

} // namespace

struct PlanarModel::Impl {
    Point gravity;
    float drag;
    std::optional<PlanarGround> ground;
    std::vector<Particle> particles;
    std::vector<Link> links;
    std::vector<Hinge> hinges;
    uint32_t motorCount = 0;
};

PlanarModel::PlanarModel(Point gravity, float drag, std::optional<PlanarGround> ground)
    : impl(std::make_unique<Impl>(Impl{gravity, drag, ground})) {
    requirePoint(gravity);
    requireCoefficient(drag, "planar drag");
    if (ground) {
        requireCoefficient(ground->stiffness, "ground stiffness", true);
        requireCoefficient(ground->damping, "ground damping");
        requireCoefficient(ground->friction, "ground friction");
        requireCoefficient(ground->slipSpeed, "ground slip speed", true);
    }
}

PlanarModel::~PlanarModel() = default;

uint32_t PlanarModel::addParticle(Point position, float mass, float radius) {
    requirePoint(position);
    requireCoefficient(mass, "particle mass", true);
    requireCoefficient(radius, "particle radius");
    const float inverseMass = 1.0f / mass;
    requireCoefficient(inverseMass, "inverse particle mass", true);
    const auto id = countOf(impl->particles.size());
    impl->particles.push_back({position, inverseMass, radius});
    return id;
}

void PlanarModel::addLink(uint32_t a, uint32_t b, float stiffness, float damping) {
    requireCoefficient(stiffness, "link stiffness");
    requireCoefficient(damping, "link damping");
    const auto d = separation(impl->particles.at(a), impl->particles.at(b));
    impl->links.push_back({a, b, linkLength(d), stiffness, damping});
}

uint32_t PlanarModel::addHinge(uint32_t a, uint32_t pivot, uint32_t b, float stiffness, float damping) {
    requireCoefficient(stiffness, "hinge stiffness");
    requireCoefficient(damping, "hinge damping");
    if (a == b)
        throw std::invalid_argument("hinge ends must be distinct");
    const auto& center = impl->particles.at(pivot);
    auto u = separation(center, impl->particles.at(a));
    auto v = separation(center, impl->particles.at(b));
    const float lu = linkLength(u), lv = linkLength(v);
    for (uint32_t axis = 0; axis < 2; ++axis) {
        u[axis] /= lu;
        v[axis] /= lv;
    }
    const auto id = countOf(impl->hinges.size());
    impl->hinges.push_back({a, pivot, b, u[0] * v[0] + u[1] * v[1], u[0] * v[1] - u[1] * v[0], stiffness, damping});
    return id;
}

uint32_t PlanarModel::addMotor(uint32_t hinge, float maxTorque) {
    requireCoefficient(maxTorque, "motor torque", true);
    auto& joint = impl->hinges.at(hinge);
    if (joint.motor != noMotor)
        throw std::invalid_argument("a planar hinge can have one motor");
    const auto actuator = countOf(impl->motorCount);
    joint.motor = actuator;
    joint.maxTorque = maxTorque;
    ++impl->motorCount;
    return actuator;
}

std::vector<Point> PlanarModel::restPositions() const {
    std::vector<Point> positions;
    positions.reserve(impl->particles.size());
    for (const auto& particle : impl->particles)
        positions.push_back(particle.position);
    return positions;
}

uint32_t PlanarModel::actionCount() const { return impl->motorCount; }

std::array<Expr, 2> PlanarModel::step(const Expr& positions, const Expr& velocities,
                                     const std::optional<Expr>& actions, float dt) const {
    requireCoefficient(dt, "planar timestep", true);
    const auto& shape = positions.shape();
    const uint32_t particles = countOf(impl->particles.size());
    if (shape.size() != 3 || shape[0] != particles || shape[2] != 2 || velocities.shape() != shape ||
        positions.dtype() != DType::float32 || velocities.dtype() != DType::float32)
        throw std::invalid_argument("planar positions and velocities must have float32 shape (particles, batch, 2)");
    if (bool(actions) != (impl->motorCount != 0) ||
        (actions && (actions->shape() != Shape{impl->motorCount, shape[1]} || actions->dtype() != DType::float32)))
        throw std::invalid_argument("planar actions must have float32 shape (motors, batch) and are omitted for passive models");

    const auto horizontal = constant({2}, Point{1, 0});
    const auto vertical = constant({2}, Point{0, 1});
    auto force = Expr(0.f);
    if (!impl->links.empty()) {
        std::vector<uint32_t> starts, ends;
        std::vector<float> stiffness, damping, restLength;
        for (const auto& link : impl->links) {
            starts.push_back(link.a);
            ends.push_back(link.b);
            stiffness.push_back(link.stiffness);
            damping.push_back(link.damping);
            restLength.push_back(link.restLength);
        }
        const auto count = countOf(starts.size());
        const auto a = constant({count}, starts), b = constant({count}, ends);
        const auto d = gather(positions, b) - gather(positions, a);
        const auto dv = gather(velocities, b) - gather(velocities, a);
        const auto length = norm(d, 2);
        const auto direction = d / unsqueeze(maximum(1e-6f, length), 2);
        const auto axial = constant({count, 1}, stiffness) * (length - constant({count, 1}, restLength)) +
                           constant({count, 1}, damping) * dot(dv, direction);
        const auto endpointForce = direction * unsqueeze(axial, 2);
        force = scatter_sum(a, endpointForce, particles) - scatter_sum(b, endpointForce, particles);
    }

    if (!impl->hinges.empty()) {
        std::vector<uint32_t> starts, pivots, ends, motors;
        std::vector<float> cosRest, sinRest, stiffness, damping, maxTorque;
        for (const auto& hinge : impl->hinges) {
            starts.push_back(hinge.a);
            pivots.push_back(hinge.pivot);
            ends.push_back(hinge.b);
            cosRest.push_back(hinge.cosRest);
            sinRest.push_back(hinge.sinRest);
            stiffness.push_back(hinge.stiffness);
            damping.push_back(hinge.damping);
            motors.push_back(hinge.motor);
            maxTorque.push_back(hinge.maxTorque);
        }
        const auto count = countOf(starts.size());
        const auto a = constant({count}, starts), pivot = constant({count}, pivots), b = constant({count}, ends);
        const auto center = gather(positions, pivot);
        const auto u = gather(positions, a) - center, v = gather(positions, b) - center;
        const auto centerVelocity = gather(velocities, pivot);
        const auto du = gather(velocities, a) - centerVelocity, dv = gather(velocities, b) - centerVelocity;
        const auto u2 = maximum(1e-8f, dot(u, u)), v2 = maximum(1e-8f, dot(v, v));
        const auto scale = maximum(1e-8f, norm(u, 2) * norm(v, 2));
        const auto sinError = (cross(u, v) * constant({count, 1}, cosRest) -
                               dot(u, v) * constant({count, 1}, sinRest)) / scale;
        const auto relativeSpeed = cross(v, dv) / v2 - cross(u, du) / u2;
        auto torque = 0.f - constant({count, 1}, stiffness) * sinError - constant({count, 1}, damping) * relativeSpeed;
        if (actions) {
            const auto command = gather(*actions, constant({count}, motors));
            const auto clamped = 0.f - maximum(-1.f, 0.f - maximum(-1.f, command));
            torque = torque + constant({count, 1}, maxTorque) * clamped;
        }

        // A perpendicular endpoint force generates the prescribed torque. The pivot balances the net force.
        const auto perpendicular = [&](const Expr& arm) {
            return unsqueeze(select(arm, 2, 0), 2) * vertical - unsqueeze(select(arm, 2, 1), 2) * horizontal;
        };
        const auto endA = perpendicular(u) * unsqueeze((0.f - torque) / u2, 2);
        const auto endB = perpendicular(v) * unsqueeze(torque / v2, 2);
        force = force + scatter_sum(a, endA, particles) + scatter_sum(b, endB, particles) -
                scatter_sum(pivot, endA + endB, particles);
    }

    std::vector<float> inverseMass, radius;
    for (const auto& particle : impl->particles) {
        inverseMass.push_back(particle.inverseMass);
        radius.push_back(particle.radius);
    }
    if (const auto& ground = impl->ground) {
        const auto depth = maximum(0.f, constant({particles, 1}, radius) - select(positions, 2, 1));
        const auto downwardSpeed = maximum(0.f, 0.f - select(velocities, 2, 1));
        const auto normal = ground->stiffness * depth + ground->damping * downwardSpeed * depth / (depth + 0.001f);
        const auto vx = select(velocities, 2, 0);
        const auto friction = -ground->friction * normal * vx / (maximum(vx, 0.f - vx) + ground->slipSpeed);
        force = force + unsqueeze(normal, 2) * vertical + unsqueeze(friction, 2) * horizontal;
    }

    const auto acceleration = constant({2}, impl->gravity) + constant({particles, 1, 1}, inverseMass) * force;
    const auto nextVelocity = (velocities + dt * acceleration) / (1.f + dt * impl->drag);
    return {positions + dt * nextVelocity, nextVelocity};
}

} // namespace hotfish::physics
