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

struct Panel {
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

struct FabricPass {
    struct Range {
        uint32_t first, count;
    };
    std::vector<Range> ranges;
    std::vector<uint32_t> colorSizes;
    ComputePipeline* pipeline;
    BufferRegion data, targets, weights, multipliers;
    uint32_t realCount, rowCount;
    FabricPass(ResourceGroup& resources, const FabricModel& model, SoftTopology& topology, uint32_t batch,
               bool collision);
};

std::unique_ptr<SampledSurface> sample(ResourceGroup& resources, const Surface& panel, const tensor::Tensor& positions,
                                       uint32_t offset, Surface::Size resolution);

}  // namespace hotfish::physics::detail
