// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#version 450

layout(push_constant) uniform View {
    vec2 canvasToClip;
    float centerX;
    float coordinate;
    int axis;
    int channel;
    int resolution;
    int wireframe;
} view;

// Channel 0 is the prediction. Channel 1 is prediction minus target.
layout(std430, set = 0, binding = 0) readonly buffer Field {
    float values[];
} field;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

float readSample(ivec2 point) {
    int side = view.resolution;
    return field.values[(view.channel * side + point.y) * side + point.x];
}

void main() {
    if (view.wireframe != 0) {
        color = vec4(0.11, 0.19, 0.26, 1);
        return;
    }
    int last = view.resolution - 1;
    vec2 grid = clamp(uv, 0, 1) * last;
    ivec2 lo = ivec2(grid);
    ivec2 hi = min(lo + 1, ivec2(last));
    vec2 fraction = fract(grid);
    float value = mix(mix(readSample(lo), readSample(ivec2(hi.x, lo.y)), fraction.x),
                      mix(readSample(ivec2(lo.x, hi.y)), readSample(hi), fraction.x), fraction.y);
    float intensity = clamp(value / (view.channel == 0 ? 1.0 : 0.25), -1.0, 1.0);
    vec3 negative = vec3(0.065, 0.366, 0.914);
    vec3 zero = vec3(0.009, 0.019, 0.040);
    vec3 positive = vec3(1.0, 0.429, 0.127);
    color = vec4(mix(zero, intensity < 0 ? negative : positive, abs(intensity)), 1);
}
