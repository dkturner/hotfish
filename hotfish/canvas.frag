#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(set = 0, binding = 0) uniform sampler2D atlas;

layout(push_constant) uniform CanvasTransform {
    vec2 scale;
    vec2 offset;
    vec2 unitRange;
} canvas;

layout(location = 0) in vec2 position;
layout(location = 1) in vec2 uv;
layout(location = 2) flat in vec4 color;
layout(location = 3) flat in vec4 border;
layout(location = 4) flat in vec4 parameters;
layout(location = 5) flat in vec4 clipBounds;
layout(location = 6) flat in int shape;
layout(location = 7) flat in vec4 endColor;
layout(location = 8) flat in vec4 effect;
layout(location = 0) out vec4 outputColor;

vec4 premultiply(vec4 color) {
    return vec4(color.rgb * color.a, color.a);
}

float boxDistance(vec2 position, vec2 halfSize, float radius) {
    if (parameters.z < 0.0) {
        vec2 delta = abs(position) - halfSize;
        float major = max(delta.x, delta.y), minor = min(delta.x, delta.y);
        // Nearest feature is the diagonal, its endpoint, or an axis-aligned side.
        if (major - minor <= radius)
            return (major + minor + radius) * inversesqrt(2.0);
        if (minor > -radius)
            return length(vec2(major, minor + radius));
        return major;
    }
    vec2 q = abs(position) - halfSize + vec2(radius);
    return length(max(q, vec2(0))) + min(max(q.x, q.y), 0.0) - radius;
}

float median(vec3 value) {
    return max(min(value.r, value.g), min(max(value.r, value.g), value.b));
}

float edgeCoverage(float distance) {
    return clamp(0.5 - distance / max(fwidth(distance), 0.0001), 0.0, 1.0);
}

// Keep the beveled diagonal parallel when expanding or contracting a box.
float offsetRadius(float radius, float offset) {
    return max(radius + offset * (parameters.z < 0.0 ? 2.0 - sqrt(2.0) : 1.0), 0.0);
}

float shadowCoverage(vec2 halfSize, float radius, float spread) {
    vec2 shadowSize = halfSize + spread;
    if (any(lessThanEqual(shadowSize, vec2(0))))
        return 0.0;
    float shadowRadius = radius > 0.0 ? offsetRadius(radius, spread) : 0.0;
    float distance = boxDistance(uv - effect.xy, shadowSize, shadowRadius);
    if (effect.z <= 0.0)
        return edgeCoverage(distance);
    float softness = max(1.25 * effect.z, 0.5 * fwidth(distance));
    return 1.0 - smoothstep(-softness, softness, distance);
}

void main() {
    vec4 paint = premultiply(color);
    if (shape == 0 || shape == 1) {
        float t = effect.w == 1.0 ? distance(position, effect.xy) * effect.z
                                  : dot(position, effect.xy) + effect.z;
        float gradient = clamp(t, 0.0, 1.0);
        paint = mix(paint, premultiply(endColor), gradient);
    }
    if (shape == 1) {
        float distance = boxDistance(uv, parameters.xy, abs(parameters.z));
        float outer = edgeCoverage(distance);
        float inner = edgeCoverage(distance + parameters.w);
        paint = paint * inner + premultiply(border) * (outer - inner);
    } else if (shape == 2) {
        float signedDistance = median(texture(atlas, uv).rgb) - 0.5 + parameters.x;
        vec2 screenTexSize = 1.0 / max(fwidth(uv), vec2(0.00001));
        float screenRange = max(0.5 * dot(canvas.unitRange, screenTexSize), 1.0);
        paint *= clamp(signedDistance * screenRange + 0.5, 0.0, 1.0);
    } else if (shape == 3) {
        float box = edgeCoverage(boxDistance(uv, parameters.xy, abs(parameters.z)));
        paint *= (1.0 - box) * shadowCoverage(parameters.xy, abs(parameters.z), effect.w);
    } else if (shape == 4) {
        vec2 halfSize = parameters.xy - parameters.w;
        float radius = offsetRadius(abs(parameters.z), -parameters.w);
        float distance = boxDistance(uv, parameters.xy, abs(parameters.z));
        float box = edgeCoverage(distance + parameters.w);
        paint *= box * (1.0 - shadowCoverage(halfSize, radius, -effect.w));
    } else if (shape == 5) {
        // Clamp to the selected texel centers so filtering cannot pick up adjacent icons.
        vec2 texel = clamp(uv, parameters.xy + 0.5, parameters.zw - 0.5);
        vec4 pixel = textureLod(atlas, texel / vec2(textureSize(atlas, 0)), 0.0);
        paint = premultiply(pixel) * color.a;
    }
    if (any(lessThan(position, clipBounds.xy)) || any(greaterThanEqual(position, clipBounds.zw)))
        discard;
    outputColor = paint;
}
