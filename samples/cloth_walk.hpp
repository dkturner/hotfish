// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hotfish/scenegraph.hpp>
#include <hotfish/tensor.hpp>
#include <glm/glm.hpp>

namespace cloth_demo {

// The renderer and the collision fields interpolate the same four poses.
class Walk {
public:
    Walk(hotfish::ResourceGroup& resources, hotfish::scene::Rig& rig);
    void sampleSubsteps(const hotfish::scene::Rig& rig, double start, double dt, uint32_t substeps,
                        std::vector<glm::mat4>& transforms) const;
    void record(hotfish::DrawContext& frame, double seconds, std::span<hotfish::scene::Rig* const> rigs);

private:
    hotfish::tensor::Shape shape;
    hotfish::tensor::Program program;
    std::vector<hotfish::tensor::Tensor> keys;
    std::vector<std::vector<hotfish::scene::JointPose>> hostKeys;

    static std::pair<unsigned, float> phase(double seconds);
    static hotfish::tensor::Program makeProgram(hotfish::ResourceGroup& resources, const hotfish::tensor::Shape& shape);
};

}  // namespace cloth_demo
