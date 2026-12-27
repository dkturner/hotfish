// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

float lengthSquared(vec3 v) {
    return dot(v, v);
}

float segmentParameter(vec3 p, vec3 a, vec3 b) {
    vec3 axis = b - a;
    float squared = lengthSquared(axis);
    return squared > 0.0 ? clamp(dot(p - a, axis) / squared, 0.0, 1.0) : 0.0;
}

vec3 triangleWeights(vec3 p, vec3 a, vec3 b, vec3 c, out uint support) {
    vec3 ab = b - a, ac = c - a, ap = p - a;
    vec3 normal = cross(ab, ac);
    float squared = lengthSquared(normal);
    if (squared > 0.0) {
        float v = dot(cross(ap, ac), normal) / squared;
        float w = dot(cross(ab, ap), normal) / squared;
        if (min(min(v, w), 1.0 - v - w) > 0.0) {
            support = 3u; // The facet interior.
            return vec3(1.0 - v - w, v, w);
        }
    }

    vec3 corners[3] = vec3[3](a, b, c);
    float best = 1e30;
    vec3 weights = vec3(1, 0, 0);
    support = 0u;
    for (uint side = 0u; side < 3u; ++side) {
        uint next = (side + 1u) % 3u;
        float t = segmentParameter(p, corners[side], corners[next]);
        float distance = lengthSquared(p - mix(corners[side], corners[next], t));
        if (distance < best) {
            best = distance;
            weights = vec3(0);
            weights[side] = 1.0 - t;
            weights[next] = t;
            // 0–2 select a vertex, 4–6 an edge.
            support = t <= 0.0 ? side : (t >= 1.0 ? next : 4u + side);
        }
    }
    return weights;
}

vec2 edgeParameters(vec3 a, vec3 b, vec3 c, vec3 d, out float measure) {
    vec3 u = b - a, v = d - c, normal = cross(u, v);
    float squared = lengthSquared(normal);
    measure = squared / max(lengthSquared(u) * lengthSquared(v), 1e-30);
    if (squared > 0.0) {
        vec2 st = vec2(dot(cross(c - a, v), normal), dot(cross(c - a, u), normal)) / squared;
        if (all(greaterThanEqual(st, vec2(0))) && all(lessThanEqual(st, vec2(1))))
            return st;
    }

    vec2 candidates[4] = vec2[4](vec2(0, segmentParameter(a, c, d)),
                                vec2(1, segmentParameter(b, c, d)),
                                vec2(segmentParameter(c, a, b), 0),
                                vec2(segmentParameter(d, a, b), 1));
    float best = 1e30;
    vec2 weights = vec2(0);
    for (uint i = 0u; i < 4u; ++i) {
        vec2 st = candidates[i];
        float distance = lengthSquared(mix(a, b, st.x) - mix(c, d, st.y));
        if (distance < best) {
            best = distance;
            weights = st;
        }
    }
    return weights;
}
