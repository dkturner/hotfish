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

std::array<tensor::Expr, 4> rigidStep(std::span<const RigidDefinition> bodies, std::span<const JointDefinition> joints,
    uint32_t motors, Vec3 gravity, const tensor::Expr& positions, const tensor::Expr& orientations,
    const tensor::Expr& linearVelocity, const tensor::Expr& angularVelocity, const std::optional<tensor::Expr>& actions,
    float dt, RigidContactSettings contact, const std::optional<tensor::Expr>& frictionScale);

tensor::Expr jointCoordinates(size_t bodyCount, std::span<const JointDefinition> joints,
                              const tensor::Expr& positions, const tensor::Expr& orientations);

std::vector<Vec3> surfaceSamples(const geom::SignedDistanceField& field);
float inverseInertiaBound(const RigidDefinition& body);

} // namespace hotfish::physics::detail
