#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(set=0, binding=0) uniform sampler2D source;
layout(push_constant) uniform Filter {
    vec2 inverseSize;
    vec2 stepUV;
    float threshold;
} filterParams;
layout(location=0) out vec4 result;

vec3 sampleClamped(vec2 uv) {
    vec2 edge = .5 / vec2(textureSize(source,0));
    return textureLod(source,clamp(uv,edge,1.0-edge),0).rgb;
}

void main() {
    vec2 uv = gl_FragCoord.xy * filterParams.inverseSize;
    vec2 d = filterParams.stepUV;
    vec3 sum = vec3(0);
    if (filterParams.threshold >= 0) {
        // Extract before downsampling so small bright sources survive.
        for (int j=0; j<4; ++j)
            for (int i=0; i<4; ++i) {
                vec3 c = sampleClamped(uv + (vec2(i,j)-1.5)*.25*filterParams.inverseSize);
                float lum = dot(c,vec3(.2126,.7152,.0722));
                sum += c * max(0.0,lum-filterParams.threshold)/max(lum,1e-5);
            }
        sum *= 1.0/16.0;
    } else {
        // Separable nine-tap Gaussian using paired linear fetches.
        sum = .227027 * sampleClamped(uv);
        for (int i=-1; i<=1; i+=2) {
            sum += .316216 * sampleClamped(uv + i*1.384615*d);
            sum += .070270 * sampleClamped(uv + i*3.230769*d);
        }
    }
    result = vec4(sum,1);
}
