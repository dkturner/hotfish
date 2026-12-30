#version 450
#extension GL_GOOGLE_include_directive : require
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_OPTICS
#include "view_transform.glsl"
layout(set=0, binding=0) uniform sampler2D scene;
layout(set=0, binding=1) uniform sampler2D highlights;
layout(location=0) out vec4 result;

vec3 sampleHighlights(vec2 uv) {
    vec2 edge = .5 / vec2(textureSize(highlights,0));
    return textureLod(highlights,clamp(uv,edge,1.0-edge),0).rgb;
}

vec3 flareGlow(vec2 uv) {
    // Fade reflections over the outer 5% of the source image, before clamping.
    vec2 fade = smoothstep(vec2(0), vec2(.05), min(uv, 1.0-uv));
    float weight = fade.x * fade.y;
    if (weight == 0) return vec3(0);
    return weight * sampleHighlights(uv);
}

void main() {
    vec4 color = texelFetch(scene,ivec2(gl_FragCoord.xy),0);
    if (view.temporal != 0) color.a = 1;
    vec2 size = textureSize(scene,0);
    vec2 uv = gl_FragCoord.xy/size;
    if (view.bloom > 0) color.rgb += view.bloom*sampleHighlights(uv);
    if (view.flare > 0) {
        // Internal reflections across the optical centre and a radial halo.
        vec2 ray = .5-uv;
        float radius = length(ray*size) / size.y;
        vec3 ghosts = flareGlow(.5+ray*1.3)*vec3(.75,.92,1);
        ghosts += flareGlow(.5+ray*.72)*vec3(.6,.33,.20);
        ghosts += flareGlow(.5+ray*2.4)*vec3(.18,.42,.28);
        vec2 offset = .32*ray/max(radius,.00001);
        vec3 halo = flareGlow(uv+offset)*vec3(.4,.36,.30);
        color.rgb += view.flare * (ghosts + halo) * smoothstep(0.0,.08,radius);
    }
    result = view.transform == 0 ? color : viewTransform(color);
}
