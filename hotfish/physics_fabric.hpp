// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>

#include "physics_joints.hpp"

namespace hotfish::physics::detail {

using UV = std::array<float, 2>;
using Word = std::array<uint32_t, 4>;
using Surface = geom::BSplineSurface;

struct QuadraturePoint {
    float area;
    Vec3 curvature;
    std::vector<Surface::Weight> basis;
};

struct Energy {
    std::vector<tensor::Expr> inputs;
    tensor::Expr density{0};
    FabricTangent tangent;
    explicit Energy(const FabricLaw& law = {}, FabricTangent tangent = FabricTangent::GaussNewton);
    tensor::Expr evaluate(const FabricStrain&, const FabricMaterial&) const;
};

struct Panel {
    Energy energy;
    Surface surface;
    FabricMaterial fabric;
    uint32_t first;
    ContactMaterial contact;
    float thickness;
    Surface::Size resolution;
    std::vector<QuadraturePoint> quadrature;
    std::vector<float> areas;
    Panel(Surface patch, FabricMaterial material, uint32_t start, ContactMaterial contact, float thickness,
          Surface::Size resolution);
};

struct Anchor {
    // XYZ coefficients for a point difference or two inward tangents and a seam tangent.
    std::map<uint32_t, Vec3> controls;
    Vec3 target{};
    PinSettings pin;
    uint32_t rigid = UINT32_MAX;
    bool fold = false;
    float angle = 0;
};

struct FabricModel {
    std::map<uint32_t, Panel> panels;
    std::vector<std::vector<Anchor>> constraints;
    Constraint add(std::vector<Anchor> rows);
};

VertexBlock fabricBlocks(const Panel&, tensor::Expr, tensor::Expr, float);
tensor::Expr fabricTangentProduct(const Panel&, tensor::Expr, tensor::Expr, tensor::Expr, float);
tensor::Expr fabricSolve(const FabricModel&, tensor::Expr, tensor::Expr, float, const VertexBlock&,
                         std::span<const uint32_t>, uint32_t, float, std::optional<tensor::Expr>);
StateExpressions::Deformable fabricStep(const FabricModel&, const SoftTopology&, Vec3 gravity,
                                        const StateExpressions::Deformable&, float dt, uint32_t iterations,
                                        const FabricInputs&);
std::string elementShader(const FabricModel&, bool elastic);

struct FabricPass {
    struct Range {
        uint32_t first, count;
    };
    std::vector<Range> ranges;
    struct Field {
        Range points;
        FabricMaterial rest;
    };
    std::map<uint32_t, Field> fields;
    BufferRegion coefficients;
    void update(uint32_t body, std::span<const FabricMaterial> field);

    uint32_t linearIterations;
    ComputePipeline* pipeline;
    ComputePipeline* elastic = nullptr;
    BufferRegion data, targets, weights, multipliers;
    uint32_t realCount, rowCount;
    FabricPass(ResourceGroup& resources, const FabricModel& model, SoftTopology& topology, uint32_t batch,
               bool collision);
};

std::unique_ptr<SampledSurface> sample(ResourceGroup& resources, const Surface& panel, const tensor::Tensor& positions,
                                       uint32_t offset, Surface::Size resolution);

}  // namespace hotfish::physics::detail
