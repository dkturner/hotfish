// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hotfish/physics.hpp>
#include <limits>

namespace hotfish::physics::detail {

inline constexpr uint32_t noBody = std::numeric_limits<uint32_t>::max();

enum class Motion : uint32_t { dynamic, stationary, kinematic };

struct RigidDefinition {
    Collider collider;
    Pose pose;
    MassProperties mass;
    ContactMaterial contact;
    Motion motion;
};

struct JointFrame { Vec3 anchor, axis, reference; };

struct JointDefinition {
    JointType type;
    uint32_t parent, child;
    JointFrame a, b;
    JointSettings settings;
    std::optional<std::array<float, 2>> limits;
    uint32_t motor = noBody;
    float maxEffort = 0;
};

struct SoftVertex { Vec3 rest; float inverseMass; };
struct SoftFace { std::array<uint32_t, 3> vertices; uint32_t material; float friction, margin; };
struct SoftElement {
    std::array<uint32_t, 4> vertices;
    std::array<Vec3, 4> gradients;
    float measure, restAngle;
    uint32_t material;
};
struct SoftAttachment { uint32_t vertex, rigid; Vec3 localPoint; AttachmentSettings response; };
struct ElasticCoefficients { float lambda, mu, bending, damping; ElasticLaw law; };
using BodyPair = std::array<uint32_t, 2>;

struct SoftTopology {
    std::vector<ElasticCoefficients> materials;
    std::vector<SoftVertex> vertices;
    std::vector<SoftFace> faces;
    std::array<std::vector<SoftElement>, 3> elements;
    std::vector<SoftAttachment> attachments;
};

struct SoftStep {
    const SoftTopology& topology;
    tensor::Expr positions, velocities, elasticityScale;
};

struct StepResult {
    std::array<tensor::Expr, 4> rigid;
    std::array<tensor::Expr, 2> deformable;
};

ParticleResponse resolveParticles(std::span<const RigidDefinition> bodies, const StateExpressions::Rigid& state,
    const tensor::Expr& positions, const tensor::Expr& velocities, float dt, float mass, float radius,
    float friction, float restitution, uint32_t sweepSteps);
ParticleContacts particleContacts(std::span<const RigidDefinition> bodies, const StateExpressions::Rigid& state,
    const tensor::Expr& positions, float threshold, float radius, const tensor::Expr* indices = nullptr);

StepResult step(std::span<const RigidDefinition> bodies, std::span<const JointDefinition> joints,
    std::span<const BodyPair> exclusions, uint32_t motors, Vec3 gravity, const tensor::Expr& positions, const tensor::Expr& orientations,
    const tensor::Expr& linearVelocity, const tensor::Expr& angularVelocity, const std::optional<tensor::Expr>& actions,
    float dt, RigidContactSettings contact, const std::optional<tensor::Expr>& frictionScale, const std::optional<tensor::Expr>& forces,
    const std::optional<tensor::Expr>& torques, const SoftStep* soft = nullptr);

tensor::Expr jointCoordinates(size_t bodyCount, std::span<const JointDefinition> joints,
                              const tensor::Expr& positions, const tensor::Expr& orientations);

float inverseInertiaBound(const RigidDefinition& body);

} // namespace hotfish::physics::detail
