#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// Generated scene vertices export world position at location zero. Reuse
// the second matrix slot of the scene push block for this pass only.
layout(location=0) in vec3 worldPosition;
layout(set=0, binding=0) uniform Camera {
    layout(offset=272) vec2 inverseExtent; // Uniforms::inverseExtent
} camera;
layout(push_constant) uniform Motion {
    mat4 model;
    mat4 previousFromWorld;
} pc;
layout(location=0) out vec4 result;

void main() {
    vec4 old = pc.previousFromWorld * vec4(worldPosition, 1);
    // The temporal pass checks visibility against the actual scene depth.
    // A cleared texel has alpha zero. Negative previous depth rejects history.
    vec3 previous = old.w > 0 ? old.xyz / old.w : vec3(0, 0, 2);
    // Store the displacement and reversed depths to preserve subpixel
    // precision in half floats. The resolve removes current projection jitter.
    vec2 delta = .5 * (previous.xy + 1) - gl_FragCoord.xy * camera.inverseExtent;
    result = vec4(delta, 1.0 - previous.z, 1.0 - gl_FragCoord.z);
}
