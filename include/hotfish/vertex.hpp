// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <hotfish/physics.hpp>
#include <tuple>

namespace hotfish::physics {
HOTFISH_PUBLIC VertexBlock inertiaBlock(tensor::Expr position, tensor::Expr target, float mass = 1);
HOTFISH_PUBLIC VertexBlock springBlock(tensor::Expr separation, tensor::Expr previous, tensor::Expr material, float dt);
/// Differentiate independent energies before gathering or scattering shared vertices.
HOTFISH_PUBLIC VertexBlock localBlock(tensor::Expr energy, tensor::Expr position);
struct NormalBarrier {
    float stiffness;
    explicit HOTFISH_PUBLIC NormalBarrier(float stiffness);
    HOTFISH_PUBLIC std::tuple<VertexBlock, tensor::Expr, tensor::Expr> response(tensor::Expr delta, float radius) const;
    HOTFISH_PUBLIC std::tuple<VertexBlock, tensor::Expr, tensor::Expr> response(tensor::Expr delta, tensor::Expr radius) const;
};

struct Coulomb {
    float coefficient, speed;
    HOTFISH_PUBLIC Coulomb(float coefficient, float speed);
    HOTFISH_PUBLIC VertexBlock response(tensor::Expr relative, tensor::Expr normal, tensor::Expr load, float dt) const;
};

HOTFISH_PUBLIC tensor::Expr floorContact(VertexBlock block, tensor::Expr position, tensor::Expr previous, float height,
                                         float friction);
HOTFISH_PUBLIC tensor::Expr boundDisplacement(tensor::Expr reference, tensor::Expr candidate,
                                              tensor::Expr squaredDistances, float fraction = .45f,
                                              float margin = 2e-6f);
/// Controls with the same group index (in [0, N)) advance by the same
/// safe fraction, preserving linear constraints within each group.
HOTFISH_PUBLIC tensor::Expr boundDisplacement(tensor::Expr reference, tensor::Expr candidate,
                                              tensor::Expr squaredDistances, tensor::Expr groups,
                                              float fraction = .45f, float margin = 2e-6f);
}  // namespace hotfish::physics
