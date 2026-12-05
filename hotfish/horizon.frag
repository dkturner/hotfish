#version 450 core
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define M_PI 3.1415926535897932384626433832795

layout(location = 0) in vec3 fragRay;
layout(location = 1) in vec3 eyePosition;
layout(location = 2) in vec3 sunPosition;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
    float time;
} ubo;

layout(set = 0, binding = 1) uniform HorizonUbo {
    float floorAltitude;
    float fog;
    float humidity;
    float timeOfDay;
    float scale;
    int floorPattern;
} horz;

float avoidDivideByZero (float value) {
  float signValue = sign(value);
  return (1. * abs(sign(value))) / (value + (abs(sign(value)) - 1.));
}

vec3 pbr(vec3 V, vec3 N, vec3 L, vec3 baseColor, vec3 diffuseColor, vec3 specularColor, float roughness, float metalness) {
    vec3 H = normalize(L + V);
    float NoV = dot(N, V);
    float NoL = dot(N, L);
    float NoH = dot(N, H);
    float HoV = dot(V, H);
    float HoL = dot(H, L);
    float chi = step(0, NoH) * step(0, HoV) * step(0, HoL);

    float r2 = roughness * roughness;
    float Gv = NoV + sqrt((NoV - NoV*r2) * NoV + r2);
    float Gl = NoL + sqrt((NoL - NoL*r2) * NoL + r2);
    float dd = NoH*NoH * (r2 - 1) + 1;
    float D = r2 * NoH * avoidDivideByZero(M_PI * dd * dd);
    float GGX = chi * D * avoidDivideByZero(Gv * Gl);

    const vec3 black = vec3(0);
    const vec3 dial = vec3(0.04);
    vec3 c_diff = mix(baseColor.rgb, black, metalness);
    vec3 f0 = mix(dial, baseColor.rgb, metalness);
    vec3 F = f0 + (1 - f0) * pow(1 - abs(HoV), 5);
    vec3 f_diffuse = diffuseColor * (1 - F) / M_PI * c_diff;
    vec3 f_specular = specularColor * F * GGX;
    return f_diffuse + f_specular;
}

void splitMix(uint state1, uint state2, out uint r1, out uint r2) {
    uint c;
    uint z1 = uaddCarry(state1, 0x7f4a7c15, c);
    uint z2 = state2 + 0x9e3779b9 + c;
    uint x1 = (z1 >> 30) | (z2 << 2);
    uint x2 = (z2 >> 30);
    z1 ^= x1;
    z2 ^= x2;
    uint m1, m2;
    umulExtended(z1, 0x1ce4e5b9, m2, m1);
    z2 = z1*0xbf58476d + 0x1ce4e5b9*z2 + m2;
    z1 = m1;
    x1 = (z1 >> 27) | (z2 << 5);
    x2 = (z2 >> 27);
    z1 ^= x1;
    z2 ^= x2;
    umulExtended(z1, 0x133111eb, m2, m1);
    z2 = z1*0x94d049bb + 0x133111eb*z2 + m2;
    z1 = m1;
    r1 = z1;
    r2 = z2;
}

void main() {
    vec3 light_dir = vec3(-0.13,0.55,0.825); // TODO
    float cos_zen = fragRay.z;
    float atmo_km = sqrt(40589641*cos_zen*cos_zen + 1284200) - 6371*cos_zen;
    float scatter_mix = 2 / (1 + exp(-atmo_km / 1200)) - 1;
    vec3 bluesky_clr = mix(vec3(0.2235, 0.5333, 0.9412), vec3(0.6627, 0.7843, 0.8431), scatter_mix);
    float ground_dist = (horz.floorAltitude - eyePosition.z) * avoidDivideByZero(fragRay.z);
    vec3 ground = (eyePosition + ground_dist * fragRay) / horz.scale;
    vec3 ground_clr;
    if (horz.floorPattern == 1) { // checkerboard floor
        int checker = (int(ground.x) ^ int(ground.y)) & 1;
        if (ground.x < 0)
            checker = 1 - checker;
        if (ground.y < 0)
            checker = 1 - checker;
        vec3 baseColor = checker > 0 ? vec3(1) : vec3(0);
        ground_clr = pbr(-fragRay, vec3(0,0,1), light_dir, baseColor, vec3(1), vec3(1), 0.1, 0.05);
        float haze_mix = (1 / (1 + exp(10 - ground_dist / horz.scale / 5)) ) * step(0, -sign(fragRay.z)) + step(0, sign(fragRay.z));
        ground_clr = mix(ground_clr, vec3(0.5), haze_mix);
    } else { // sandy floor (default)
        float haze_mix = (2 / (1 + exp(-ground_dist / 200 * horz.fog / horz.scale)) - 1) * step(0, -sign(fragRay.z)) + step(0, sign(fragRay.z));
        vec3 baseColor = vec3(0.9176, 0.8314, 0.5529);
        uint g1 = uint(int(ground.x * 373));// + 2147483648);
        uint g2 = uint(int(ground.y * 373));// + 2147483648);
        uint s1 = g1, s2 = g2;
        splitMix(g1, g2, s1, s2);
        float d_falloff = (1 / (1 + exp(-1 + ground_dist/horz.scale / 100)) );
        float d = pow(clamp(float(s1 >> 4) / 268435456, 0, 1), 2) * d_falloff;
        float a = float(s2 & 0xffff) * 2 * M_PI / 65536;
        vec3 N = vec3(d*cos(a), d*sin(a), sqrt(1-d*d));
        float s = 5;
        float w = sin(ground.x*s/7.38+s/10*sin(ground.y*s/17.4)-5*s/10*sin(ground.y*s/81.3)+7*s/10*sin(ground.y*s/123.7));
        N = normalize(0.5*d_falloff*vec3(w*w,0,0.8) + N);
        ground_clr = pbr(-fragRay, N, light_dir, baseColor, vec3(1), vec3(1), 0.5, 0.6);
        ground_clr = mix(ground_clr, vec3(0.3451, 0.3647, 0.3804), haze_mix);
        //ground_clr = vec3(d_falloff, 0,0);
    }
    float gs_mix = 1 / (1 + exp((-fragRay.z+0.02)*60));
    vec3 final_clr = mix(ground_clr, bluesky_clr, gs_mix);

    outColor = vec4(final_clr, 1);
    //outColor = vec4(-fragRay.z,0,fragRay.z,1);

    if (fragRay.z < -0.01) {
        vec4 groundProj = ubo.proj * ubo.view * vec4(ground, 1);
        float depth = groundProj.z / groundProj.w;
        gl_FragDepth = clamp(depth, 0, 0.9999);
    } else {
        gl_FragDepth = 0.9999;
    }
}