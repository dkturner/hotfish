// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// Chen et al., Divide and Truncate (SIGGRAPH 2026), §§3.3 and 4.
// Binding 3 holds one nonnegative trajectory fraction per vertex in this variant.
const uint PLANAR = 5u;

void resetOutput(uint vertex) {
    blocks.values[vertex] = floatBitsToUint(1.0);
}

vec3 proposedStep(uint vertex, vec3 anchor) {
    vec3 goal = candidatePosition(vertex);
    goal.z = max(goal.z, params.floorClearance);
    return goal - anchor;
}

// The closest-point difference points from side B to side A. A is either the
// query vertex or the first edge. Both sides must use the same division plane.
void limitPlane(uvec4 ids, uint countA, vec3 delta, float squared, vec3 axis) {
    if (params.boundsMode != PLANAR || squared >= params.queryRadius * params.queryRadius)
        return;
    if (squared == 0.0) {
        for (uint i = 0u; i < 4u; ++i)
            atomicMin(blocks.values[ids[i]], 0u);
        return;
    }

    // For interior features the cross product avoids normalizing a tiny
    // difference between two interpolated points on much larger primitives.
    vec3 n = normalize(dot(axis, delta) < 0.0 ? -axis : axis);
    vec3 origin = position(ids.x);
    vec4 height, approach;
    float minA = 0.0, maxB = -1e30;
    float speedA = 0.0, speedB = 0.0;
    for (uint i = 0u; i < 4u; ++i) {
        vec3 p = position(ids[i]);
        height[i] = dot(p - origin, n);
        float motion = dot(proposedStep(ids[i], p), n);
        if (i < countA) {
            minA = min(minA, height[i]);
            approach[i] = -motion;
            speedA = max(speedA, -motion);
        } else {
            maxB = max(maxB, height[i]);
            approach[i] = motion;
            speedB = max(speedB, motion);
        }
    }

    // Use the actual support interval, including vertices off the closest
    // feature. If round-off destroys separation, keep this pair stationary.
    if (minA <= maxB) {
        for (uint i = 0u; i < 4u; ++i)
            atomicMin(blocks.values[ids[i]], 0u);
        return;
    }
    if (speedA + speedB == 0.0)
        return;
    // Split the usable gap before adding each vertex's distance from its
    // support plane. Subtracting a fixed margin from each share afterwards
    // would pin a nearly tangential vertex when the other side moves fast.
    float gap = max(0.0, minA - maxB - distanceMargin);
    vec2 shares = gap * (vec2(speedA, speedB) / (speedA + speedB));
    for (uint i = 0u; i < 4u; ++i) {
        if (approach[i] <= 0.0)
            continue;
        float room = i < countA ? (height[i] - minA) + shares.x : (maxB - height[i]) + shares.y;
        float safe = params.relaxation * room;
        if (approach[i] > safe)
            atomicMin(blocks.values[ids[i]], floatBitsToUint(safe / approach[i]));
    }
}

vec3 truncateStep(uint vertex, vec3 anchor) {
    vec3 step = proposedStep(vertex, anchor);
    // Unqueried primitives may approach from both sides. Isotropic DAT
    // additionally uses the closest measured distance in every direction.
    float distance = params.boundsMode == PLANAR ? params.queryRadius
                                                : sqrt(uintBitsToFloat(distances.squared[vertex]));
    float cap = 0.5 * params.relaxation * max(0.0, distance - distanceMargin);
    float fraction = min(uintBitsToFloat(blocks.values[vertex]), cap / max(length(step), 1e-20));
    return anchor + fraction * step;
}
