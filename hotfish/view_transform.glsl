// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// View transforms turn the scene's linear Rec.709 light, which may be far brighter than 1, into
// linear display colors between 0 and 1. The render target's format then encodes them, as sRGB
// for a window.

layout(push_constant) uniform View {
    int transform;       // one of the transform constants below
    float exposure;      // scale for scene light: 2 to the power of the exposure in stops
    float inverseGamma;  // power for sRGB-encoded display values
    int samples;         // per pixel, for a multisampled pass
} view;

const int standardTransform = 1;
const int agxTransform = 2;
const int pbrNeutralTransform = 3;

vec3 srgbEncode(vec3 c) {
    return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

vec3 srgbDecode(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}

vec3 rgbToHsv(vec3 c) {
    const vec4 k = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, k.wz), vec4(c.gb, k.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 1e-10)), d / (q.x + 1e-10), q.x);
}

vec3 hsvToRgb(vec3 c) {
    const vec4 k = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 p = abs(fract(c.xxx + k.xyz) * 6.0 - k.www);
    return c.z * mix(k.xxx, clamp(p - k.xxx, 0.0, 1.0), c.y);
}

// AgX's tone curve over log-encoded light: mid grey sits at 0.4, and a power-2.4 display value
// comes out. The toe and shoulder are hyperbolic curves that meet at mid grey with a common slope.
float agxCurve(float x) {
    const float pivotX = 0.4, pivotY = 0.48928161, slope = 3.40039062;
    const float toePower = 1.696875, toeScale = 0.55183482;
    const float shoulderPower = 1.89998465, shoulderScale = 0.64195429;
    if (x >= pivotX) {
        float t = (x - pivotX) * slope / shoulderScale;
        return pivotY + shoulderScale * t / pow(1.0 + pow(t, shoulderPower), 1.0 / shoulderPower);
    }
    float t = (pivotX - x) * slope / toeScale;
    return pivotY - toeScale * t / pow(1.0 + pow(t, toePower), 1.0 / toePower);
}

// AgX as Blender 4 and 5 show it on an sRGB display: Troy Sobotka's image formation, as developed
// by Eary Chow for Blender. Blender samples a lookup table; this rebuilds its steps in closed
// form, with the curve and the outset matrix fitted to Blender's output. It differs from Blender
// by about one 8-bit level on average, and by at most 1.3 on greys.
vec3 agx(vec3 c) {
    // From linear Rec.709 to Rec.2020, then pulled toward white and rotated (Blender's AgX Log inset).
    const mat3 inset = mat3(0.544814760, 0.140416924, 0.088810434,
                            0.373787413, 0.754137524, 0.178871790,
                            0.081397844, 0.105445425, 0.732317816);
    // Back out to linear Rec.709, keeping greys grey.
    const mat3 outset = mat3(1.951297401, -0.291286405, -0.155586748,
                             -0.846102698, 1.310036705, -0.232586147,
                             -0.105194868, -0.018750089, 1.388172809);
    vec3 light = max(inset * c, 1e-10);
    // 25 stops of log encoding, from 10 below mid grey to 15 above it.
    vec3 x = clamp((log2(light) + 12.47393) / 25.0, 0.0, 1.0);
    vec3 formed = pow(clamp(vec3(agxCurve(x.r), agxCurve(x.g), agxCurve(x.b)), 0.0, 1.0), vec3(2.4));
    // The per-channel curve shifts hues; restore 60% of each color's hue from before it.
    vec3 hsv = rgbToHsv(formed);
    float before = rgbToHsv(light).x;
    hsv.x = fract(hsv.x + 0.6 * (fract(before - hsv.x + 0.5) - 0.5));
    return outset * hsvToRgb(hsv);
}

// Khronos PBR Neutral, as specified by Khronos: it keeps base colors under 0.76 exact.
vec3 pbrNeutral(vec3 c) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(c.r, min(c.g, c.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    c -= offset;
    float peak = max(c.r, max(c.g, c.b));
    if (peak < startCompression)
        return c;
    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    c *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(c, vec3(newPeak), g);
}

vec4 viewTransform(vec4 color) {
    vec3 c = max(color.rgb, 0.0) * view.exposure;
    if (view.transform == agxTransform)
        c = agx(c);
    else if (view.transform == pbrNeutralTransform)
        c = pbrNeutral(c);
    c = clamp(c, 0.0, 1.0);
    if (view.inverseGamma != 1.0)
        c = srgbDecode(pow(srgbEncode(c), vec3(view.inverseGamma)));
    return vec4(c, clamp(color.a, 0.0, 1.0));
}
