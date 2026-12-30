// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hotfish/tensor.hpp>
#include <glm/glm.hpp>

namespace cloth_demo {

using Edge = std::array<uint32_t, 2>;
using Face = std::array<uint32_t, 3>;

// Storage for these bound graph stages lives in the supplied resource group.
hotfish::tensor::TensorView storage(hotfish::ResourceGroup& resources, hotfish::tensor::Shape shape);

struct ContactLaw {
    float radius, queryRadius, stiffness, friction, slipSpeed;
};

// One tree for faces and one for all edges, including the free segments.
class SurfaceIndex {
public:
    SurfaceIndex(hotfish::ResourceGroup& resources, std::span<const glm::vec3> points, std::vector<Face> faces,
                 std::span<const Edge> segments, ContactLaw law);
    hotfish::tensor::Sequence contacts(const hotfish::tensor::TensorView& previous, float dt) const;
    hotfish::tensor::Sequence bounds() const;
    hotfish::tensor::TensorView squaredDistances() const { return {distances, {params.vertices}}; }
    hotfish::tensor::Sequence truncate(const hotfish::tensor::TensorView& trial) const;
    uint32_t mixedContacts(hotfish::Device& device, uint32_t split) const;

    hotfish::tensor::TensorView state, reference, blocks;

private:
    struct Parameters {
        uint32_t vertices, faces, edges, faceLeaves, edgeLeaves, edgeData, vertexData;
        float radius, queryRadius, dtSquared, friction, slip, stiffness, floor;
        uint32_t pass, first, second, capacity, mode, pairCapacity;
        float relaxation;
    } params{};
    hotfish::tensor::Sequence query(hotfish::ComputePipeline& pipeline, Parameters step, hotfish::BufferRegion output,
                                    hotfish::BufferRegion input) const;
    hotfish::BufferRegion topology, hierarchy, distances, fractions, cache;
    hotfish::ComputePipeline *proximity, *dat;
    ContactLaw law;
};

struct Spring {
    uint32_t neighbor;
    float rest, stiffness, damping;
};

struct SpringMesh {
    std::vector<std::vector<Spring>> links;
    std::vector<std::vector<uint32_t>> colors;

    hotfish::tensor::Sequence sweep(hotfish::ResourceGroup& resources, float dt,
                                    const hotfish::tensor::TensorView& positions,
                                    const hotfish::tensor::TensorView& previous,
                                    const hotfish::tensor::TensorView& goal,
                                    const hotfish::tensor::TensorView& blocks) const;
};

// Open Cosserat strand with free ends. The pose may differ from the rest shape.
struct Strand {
    Strand(hotfish::ResourceGroup& resources, std::span<const glm::vec3> rest, std::span<const glm::vec3> pose,
           float density, float stretch, float bend, float dt);
    hotfish::tensor::TensorView positions, orientations, goal, blocks;
    hotfish::tensor::Sequence positionSweep, orientationSweep;
};

}  // namespace cloth_demo
