// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hotfish/geometry.hpp>
#include <hotfish/hotfish.hpp>

#include <glm/glm.hpp>

namespace hotfish::scene { class Rig; }

namespace cloth_demo {

struct CollisionFields {
    struct Grid {
        glm::vec4 originAndInverseSpacing;
        glm::uvec4 sizeAndOffset;
    };
    std::vector<Grid> grids;
    std::vector<uint32_t> joints;
    std::vector<float> distances;

    static CollisionFields load(const char* filename, const hotfish::scene::Rig& rig);
};

struct ContactSettings {
    float clearance = .009f, floor = .009f, friction = .4f;
};

class ClothCollision {
public:
    ClothCollision(hotfish::Device& resources, const CollisionFields& fields,
                   uint32_t vertexCount, uint32_t maxSubsteps,
                   std::span<const std::array<uint32_t, 3>> faces = {},
                   std::span<const std::array<uint32_t, 2>> segments = {}, ContactSettings settings = {});
    ClothCollision(const ClothCollision&) = delete;
    ClothCollision& operator=(const ClothCollision&) = delete;

    // Poses are laid out as (substeps + 1, jointCount), starting at the previous step.
    void prepare(size_t frameSlot, std::span<const glm::mat4> poses, uint32_t jointCount,
                 const hotfish::geom::BoundingBox& clothBounds);
    void record(hotfish::DrawContext& frame, uint32_t substep, float dt, hotfish::BufferRegion predicted,
                hotfish::BufferRegion positions, hotfish::BufferRegion velocities) const;

private:
    struct Frame {
        hotfish::BufferRegion poses, candidates;
        hotfish::geom::BoundingBox clothBounds;
        uint32_t candidateCount = 0;
        uint32_t substeps = 0;
    };

    std::vector<CollisionFields::Grid> grids;
    std::vector<uint32_t> joints;
    std::vector<hotfish::geom::BoundingBox> sweptBounds;
    hotfish::geom::BoundingVolumeHierarchy<uint32_t> tree;
    hotfish::BufferRegion gridBuffer, distanceBuffer, surfaceLinks, surfacePositions;
    hotfish::ComputePipeline* pipeline;
    std::vector<Frame> frames;
    std::vector<glm::mat4> colliderPoses;
    std::vector<uint32_t> candidateIds;
    uint32_t vertexCount;
    bool hasLinks;
    ContactSettings settings;
};

void testMovingCollision(hotfish::Window& window);

} // namespace cloth_demo
