#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// Rigid draws supply current world positions and a matrix that undoes the
// current model. Deformed draws supply the previous local positions.
layout(location=0) in vec3 point;
layout(set=0, binding=0) uniform Camera {
    layout(offset=272) vec2 inverseExtent; // Uniforms::inverseExtent
} camera;
layout(push_constant) uniform Motion {
    mat4 model;
    mat4 previousFromPoint;
} pc;
layout(location=0) out vec4 result;

void main() {
    vec4 old = pc.previousFromPoint * vec4(point, 1);
    // The temporal pass checks visibility against the actual scene depth.
    // A cleared texel has alpha zero. Negative previous depth rejects history.
    vec3 previous = old.w > 0 ? old.xyz / old.w : vec3(0, 0, 2);
    // Store the displacement and reversed depths to preserve subpixel
    // precision in half floats. The resolve removes current projection jitter.
    vec2 delta = .5 * (previous.xy + 1) - gl_FragCoord.xy * camera.inverseExtent;
    result = vec4(delta, 1.0 - previous.z, 1.0 - gl_FragCoord.z);
}
