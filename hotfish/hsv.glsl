// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

vec3 rgbToHsv(vec3 c) {
    const vec4 k = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, k.wz), vec4(c.gb, k.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    float hue = d > 0.0 ? abs(q.z + (q.w - q.y) / (6.0 * d)) : 0.0;
    float saturation = q.x != 0.0 ? d / q.x : 0.0;
    return vec3(hue, saturation, q.x);
}

vec3 hsvToRgb(vec3 c) {
    const vec4 k = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 p = abs(fract(c.xxx + k.xyz) * 6.0 - k.www);
    return c.z * mix(k.xxx, clamp(p - k.xxx, 0.0, 1.0), c.y);
}

vec3 adjustHueSaturationValue(vec3 color, float hue, float saturation, float value, float factor) {
    vec3 hsv = rgbToHsv(color);
    hsv.x = fract(hsv.x + hue - 0.5);
    hsv.y = clamp(hsv.y * saturation, 0.0, 1.0);
    hsv.z *= value;
    return max(mix(color, hsvToRgb(hsv), factor), vec3(0.0));
}
