// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// Offset Geometric Contact (Chen et al. 2025), sections 3.2–3.7 and algorithms 1–2.
layout(local_size_x = 64) in;

const float distanceMargin = 2e-6;
const float boundFraction = 0.45;

vec3 boundedPosition(vec3 anchor, vec3 candidate, float squaredDistance, float floorClearance) {
    // The segment between the anchor and candidate stays above the floor.
    candidate.z = max(candidate.z, floorClearance);
    vec3 step = candidate - anchor;
    // Equation 21: b_v is strictly below half the minimum primitive distance.
    float bound = boundFraction * max(0.0, sqrt(squaredDistance) - distanceMargin);
    return anchor + step * min(1.0, bound / max(length(step), 1e-20));
}
