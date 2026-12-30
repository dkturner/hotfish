#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(set=0, binding=0) uniform sampler2D currentFrame;
layout(set=0, binding=1) uniform sampler2D history;
layout(set=0, binding=2) uniform sampler2D depthImage;
layout(set=0, binding=3) uniform sampler2D motionImage;
layout(push_constant) uniform Temporal {
    mat4 previousFromCurrent;
    vec2 jitter;
    float weight;
    int packedDepth;
    int motionMode;
} temporal;
layout(location=0) out vec4 result;

// Store 1-depth in history alpha to retain precision at large distances.
vec4 sampleCurrent(ivec2 pixel) {
    vec4 c = texelFetch(currentFrame, pixel, 0);
    if (temporal.packedDepth == 0) c.a = 1.0 - texelFetch(depthImage, pixel, 0).r;
    return c;
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(currentFrame, 0);
    vec4 now = sampleCurrent(p);
    result = now;
    if (temporal.weight == 0) return;

    // The current depth was rasterized at a displaced sample. Undo the
    // projection shift before reconstruction, then apply the resulting
    // displacement to the stable pixel centre where history is stored.
    vec2 center = gl_FragCoord.xy / size;
    vec2 offset = temporal.jitter / size;
    vec2 ndc = 2.0 * (center - offset) - 1.0;
    vec4 prev = temporal.previousFromCurrent * vec4(ndc, 1.0-now.a, 1);
    if (temporal.motionMode == 2) {
        // Moved scene meshes supply UV displacement and both reversed depths.
        // Ignore geometry occluded by a static mesh or removed by alpha testing.
        vec4 moved = texelFetch(motionImage, p, 0);
        if (moved.w > 0.0 && abs(moved.w - now.a) <= max(0.000002, 0.002 * now.a))
            prev = vec4(2.0 * (center + moved.xy) - 1.0, 1.0 - moved.z, 1);
    }
    if (prev.w <= 0.0 || prev.z < 0.0 || prev.z > prev.w) return;
    vec2 uv = 0.5 * (prev.xy/prev.w + 1.0) + offset;
    if (temporal.motionMode == 1)
        uv = center + texelFetch(motionImage, p, 0).rg;
    if (any(isnan(uv)) || any(greaterThan(abs(uv-.5), .5-.5/vec2(size)))) return;
    vec4 old = textureLod(history, uv, 0);
    float expected = 1.0-prev.z/prev.w;
    float nearest = now.a, farthest = now.a;

    // Clip stale colours to the local signal, including animated objects
    // whose movement cannot be explained by the two camera transforms.
    vec3 lo = now.rgb, hi = now.rgb;
    for (int y=-1; y<=1; ++y)
        for (int x=-1; x<=1; ++x) {
            vec4 c = sampleCurrent(clamp(p+ivec2(x,y), ivec2(0), size-1));
            lo = min(lo,c.rgb);
            hi = max(hi,c.rgb);
            nearest = max(nearest,c.a);
            farthest = min(farthest,c.a);
        }
    // At a silhouette, different jitter positions legitimately alternate
    // between foreground and background. Reject depths outside both layers.
    float delta = old.a - expected;
    float tolerance = max(.00002, .03*abs(expected));
    if (delta < farthest-now.a-tolerance || delta > nearest-now.a+tolerance) return;
    result.rgb = mix(now.rgb, clamp(old.rgb,lo,hi), temporal.weight);
}
