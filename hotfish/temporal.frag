#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(set=0, binding=0) uniform sampler2D currentFrame;
layout(set=0, binding=1) uniform sampler2D history;
layout(push_constant) uniform Temporal {
    mat4 previousFromCurrent;
    float weight;
} temporal;
layout(location=0) out vec4 result;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(currentFrame, 0);
    vec4 now = texelFetch(currentFrame, p, 0);
    result = now;
    if (temporal.weight == 0) return;

    // History is on a stable pixel grid. Reproject camera motion only. Keep 1-depth
    // in the half-float alpha channel for precision at large distances.
    vec2 ndc = 2.0*gl_FragCoord.xy / size - 1.0;
    vec4 prev = temporal.previousFromCurrent * vec4(ndc, 1.0-now.a, 1);
    if (prev.w <= 0.0) return;
    vec2 uv = 0.5 * (prev.xy/prev.w + 1.0);
    if (any(greaterThan(abs(uv-.5), .5-.5/vec2(size)))) return;
    vec4 old = textureLod(history, uv, 0);
    float expected = 1.0-prev.z/prev.w;
    float nearest = now.a, farthest = now.a;

    // Clip stale colours to the local signal, including animated objects
    // whose movement cannot be explained by the two camera transforms.
    vec3 lo = now.rgb, hi = now.rgb;
    for (int y=-1; y<=1; ++y)
        for (int x=-1; x<=1; ++x) {
            vec4 c = texelFetch(currentFrame, clamp(p+ivec2(x,y), ivec2(0), size-1), 0);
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
