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

float sampleShadow(Light source, uint layer, vec3 position, float normalLight) {
    uint index = source.shadowIndex + layer;
    mat4 projection = shadowMaps.clipFromWorld[index - uint(HOTFISH_SHADOW_BASE)];
    vec4 clip = projection * vec4(position, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (ndc.z < 0.0 || ndc.z > 1.0 || any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1))))
        return 1.0;
    // Neighboring PCF taps can be closer than the receiver on a surface tilted toward the light.
    float slope = sqrt(max(0.0, 1.0 - normalLight * normalLight)) / max(normalLight, 0.15);
    if (source.cascadeCount > 1u) {
        // The XY footprint shrinks while depth still spans the casters.
        // Convert one texel (2/size in NDC) into normalized depth units.
        mat3 rows = transpose(mat3(projection));
        slope *= 2.0 * length(rows[2]) / length(rows[0]);
    }
    float bias = ubo.depthBias + ubo.slopeBias * slope / ubo.shadowSize;
    ivec2 texel = ivec2(uv * ubo.shadowSize);
    float visibility = 0.0;
    int r = ubo.filterRadius;
    for (int y = -r; y <= r; ++y)
        for (int x = -r; x <= r; ++x) {
            ivec2 pixel = clamp(texel + ivec2(x, y), ivec2(0), ivec2(int(ubo.shadowSize) - 1));
            float depth = shadowDepth(int(index), pixel);
            visibility += ndc.z - bias <= depth ? 1.0 : 0.0;
        }
    return visibility / float((2*r+1)*(2*r+1));
}

float shadowVisibility(Light source, vec3 position, float normalLight) {
    if (source.shadowIndex == ~0u) return 1.0;
    if (source.cascadeCount <= 1u) return sampleShadow(source, 0u, position, normalLight);

    float depth = -(ubo.view * vec4(position, 1)).z;
    for (uint i = 0; i < source.cascadeCount; ++i) {
        if (depth >= ubo.cascadeEnds[i]) continue;
        float visibility = sampleShadow(source, i, position, normalLight);
        if (depth <= ubo.cascadeBlendStarts[i]) return visibility;
        // Overlap the last tenth of each slice, fading the final map to full light.
        float next = i+1u < source.cascadeCount ? sampleShadow(source, i+1u, position, normalLight) : 1.0;
        return mix(visibility, next, smoothstep(ubo.cascadeBlendStarts[i], ubo.cascadeEnds[i], depth));
    }
    return 1.0;
}

#ifdef HOTFISH_CAMERA_DEPTH
// Estimate the blocked part of the normal-facing hemisphere from visible
// neighbours. Reconstruct at texel centres so a flat plane doesn't occlude itself.
float screenVisibility(vec3 position, vec3 normal) {
    if (ubo.ssaoStrength == 0.0) return 1.0;
    vec3 origin = (ubo.view * vec4(position, 1)).xyz;
    vec3 N = mat3(ubo.view) * normal;
    vec4 clip = ubo.proj * vec4(origin, 1);
    vec2 uv = .5 + .5 * clip.xy / clip.w;
    vec2 radius = .5 * ubo.ssaoRadius * abs(vec2(ubo.proj[0][0], ubo.proj[1][1])) / clip.w;
    ivec2 size = textureSize(samplers[HOTFISH_CAMERA_DEPTH], 0);
    const int taps = 32;
    vec2 direction = vec2(1, 0);
    const mat2 rotate = mat2(-.737369, .675490, -.675490, -.737369); // golden angle
    float blocked = 0.0;
    for (int i = 0; i < taps; ++i) {
        vec2 sampleUV = uv + direction * radius * ((float(i)+.5)/float(taps));
        direction = rotate * direction;
        if (any(lessThan(sampleUV, vec2(0))) || any(greaterThanEqual(sampleUV, vec2(1)))) continue;
        ivec2 pixel = ivec2(sampleUV * size);
        float depth = texelFetch(samplers[HOTFISH_CAMERA_DEPTH], pixel, 0).r;
        if (depth >= 1.0) continue;
        vec2 ndc = 2.0 * (vec2(pixel)+.5) / vec2(size) - 1.0;
        vec4 sampleView = ubo.projInv * vec4(ndc, depth, 1);
        vec3 delta = sampleView.xyz / sampleView.w - origin;
        float d = length(delta);
        if (d < .005 * ubo.ssaoRadius) continue;
        float cosine = max(0.0, dot(N, delta)/d - .05);
        blocked += cosine * (1.0 - smoothstep(0.0, ubo.ssaoRadius, d));
    }
    return max(0.0, 1.0 - (2.0 / float(taps)) * ubo.ssaoStrength * blocked);
}
#endif
