// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(std430, set = 2, binding = 0) readonly buffer ShadowMatrices {
    mat4 clipFromWorld[];
} shadowMaps;

float shadowDepth(int index, ivec2 pixel) {
#ifdef HOTFISH_STATIC_SHADOW_ACCESS
    HOTFISH_STATIC_SHADOW_ACCESS
#else
    return texelFetch(samplers[index], pixel, 0).r;
#endif
}

float shadowVisibility(Light source, vec3 position, float normalLight) {
    if (source.shadowIndex == ~0u) return 1.0;
    vec4 clip = shadowMaps.clipFromWorld[source.shadowIndex - uint(HOTFISH_SHADOW_BASE)] * vec4(position, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (ndc.z < 0.0 || ndc.z > 1.0 || any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1))))
        return 1.0;
    // Neighboring PCF taps can be closer than the receiver on a surface tilted toward the light.
    float slope = sqrt(max(0.0, 1.0 - normalLight * normalLight)) / max(normalLight, 0.15);
    float bias = 0.00025 + 1.5 * slope / HOTFISH_SHADOW_SIZE;
    ivec2 texel = ivec2(uv * HOTFISH_SHADOW_SIZE);
    float visibility = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            ivec2 pixel = clamp(texel + ivec2(x, y), ivec2(0), ivec2(int(HOTFISH_SHADOW_SIZE) - 1));
            float depth = shadowDepth(int(source.shadowIndex), pixel);
            visibility += ndc.z - bias <= depth ? 1.0 : 0.0;
        }
    return visibility / 9.0;
}
