// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <hotfish/physics.hpp>
#include <tuple>

namespace hotfish::physics {
struct ParticlePairs {
    tensor::Expr i, j, delta, squaredDistance, active;
    tensor::Expr distance() const { return tensor::sqrt(squaredDistance); }
    tensor::Expr relative(tensor::Expr field) const { return field[i] - field[j]; }
};

class ParticleIndex;
class ParticleQuery;
/// Packed equal-mass particles. Keep their storage alive throughout the simulation.
class Particles {
    std::vector<Vec3> rest, initialVelocity;

public:
    ResourceGroup& resources;
    const float mass, radius;
    const uint32_t count;
    tensor::Tensor positions, velocities;
    using Project = std::function<std::pair<tensor::Expr, tensor::Expr>(tensor::Expr, tensor::Expr)>;
    HOTFISH_PUBLIC Particles(ResourceGroup&, std::vector<Vec3> positions, float mass,
                             std::optional<std::vector<Vec3>> velocities = {}, float radius = 0,
                             bool hostVisible = false);
    HOTFISH_PUBLIC void reset();
    HOTFISH_PUBLIC void integrate(tensor::StreamGraph&, tensor::Expr force, float dt, const Project& project = {});
    HOTFISH_PUBLIC ParticleIndex index(float radius, std::optional<float> queryRadius = {}, uint32_t capacity = 64);
};

class ParticleIndex {
    friend class ParticleQuery;
    std::unique_ptr<tensor::Tensor> lengths, flags, rows, heads, links;
    tensor::Sequence refresh;

public:
    tensor::Tensor& positions;
    const float radius, queryRadius;
    const uint32_t count, capacity;
    std::unique_ptr<tensor::Tensor> reference, candidates;
    HOTFISH_PUBLIC ParticleIndex(ResourceGroup&, tensor::Tensor&, float radius, std::optional<float> queryRadius = {},
                                 uint32_t capacity = 64);
    HOTFISH_PUBLIC ParticleQuery query(tensor::StreamGraph&);
};

class ParticleQuery {
    tensor::StreamGraph graph;
    ParticleIndex& index;

public:
    using Law = std::function<tensor::Expr(ParticlePairs, std::vector<tensor::Expr>)>;
    ParticleQuery(tensor::StreamGraph graph, ParticleIndex& index) : graph(graph), index(index) {}
    HOTFISH_PUBLIC std::pair<ParticlePairs, tensor::Expr> read();
    /// Exact reduction including a tiled GPU fallback on candidate overflow.
    HOTFISH_PUBLIC std::unique_ptr<tensor::Tensor> sum(Law law, tensor::Views inputs = {});
};

struct ParticleOptions {
    float friction = 0, restitution = 0;
    uint32_t sweepSteps = 1, substeps = 1;
    std::optional<ParticleLoads> loads;
    std::optional<tensor::Expr> actions, frictionScale, elasticityScale;
    RigidContactSettings contact;
    StepInputs step;
};

struct ParticleStep {
    tensor::Expr positions, velocities;
    StateExpressions state;
};

HOTFISH_PUBLIC ParticleStep particleStep(const Model&, const StateExpressions&, tensor::Expr x, tensor::Expr v,
                                         tensor::Expr force, float dt, float mass, float radius = 0,
                                         ParticleOptions options = {});
class ParticleCoupling {
    std::vector<float> rest;

public:
    Particles& particles;
    Model& model;
    std::unique_ptr<tensor::Tensor> rigid;
    std::unique_ptr<World> world;
    HOTFISH_PUBLIC ParticleCoupling(Particles&, Model&, std::optional<AVBD> solver = {}, bool hostVisible = false);
    HOTFISH_PUBLIC void reset();
    HOTFISH_PUBLIC StateExpressions state(tensor::StreamGraph&) const;
    HOTFISH_PUBLIC ParticleContacts contacts(tensor::StreamGraph&, float threshold = 0) const;
    HOTFISH_PUBLIC void step(tensor::StreamGraph&, tensor::Expr force, float dt, ParticleOptions options = {});
};

/// Swept, body-major candidates with exact dense fallback.
class ParticleRigidQuery {
public:
    using Law = std::function<tensor::Expr(ParticleContacts, std::vector<tensor::Expr>)>;
    tensor::StreamGraph graph;
    Particles& particles;
    const Model& model;
    const float threshold;
    const uint32_t capacity;
    std::unique_ptr<tensor::Tensor> state, bounds, indices, counts, overflow;
    HOTFISH_PUBLIC ParticleRigidQuery(tensor::StreamGraph, Particles&, const Model&, const StateExpressions&,
                                      float threshold, uint32_t capacity, float dt = 0);
    HOTFISH_PUBLIC std::tuple<tensor::Expr, ParticleContacts, tensor::Expr> read();
    HOTFISH_PUBLIC ParticleLoads couple(Law law, tensor::Views fields = {}, tensor::Views out = {});
    HOTFISH_PUBLIC tensor::Expr sum(Law law, tensor::Views fields = {});

private:
    std::vector<tensor::Expr> reduce(Law, tensor::Views, bool, tensor::Views);
};
}  // namespace hotfish::physics
