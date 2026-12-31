// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hotfish/surface.hpp>

#include <glm/glm.hpp>

namespace hotfish::scene { class Rig; }

namespace cloth_demo {

std::vector<hotfish::physics::DistanceField> loadFields(const char* filename, const hotfish::scene::Rig& rig);

// Poses are laid out as (substeps + 1, jointCount), starting at the previous step.
hotfish::physics::Poses jointPoses(std::span<const glm::mat4> poses, uint32_t jointCount);

void testMovingCollision(hotfish::Window& window);

} // namespace cloth_demo
