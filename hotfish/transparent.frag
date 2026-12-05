#version 450 core
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#extension GL_EXT_nonuniform_qualifier : enable

#define M_PI 3.1415926535897932384626433832795

layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec2 fragTexCoord;
layout(location = 2) in vec3 eyePosition;
layout(location = 3) in vec3 vertexPosition;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
    float time;
} ubo;

layout(set = 0, binding = 1) uniform sampler2D samplers[];

struct Material {                          // align    // aligned offset
    vec4 baseColor;                        // 16       // 0
    vec4 diffuse;                          // 16       // 16
    vec3 specular;                         // 16       // 32
    float roughness;                       // 4        // 44
    vec3 emissive;                         // 16       // 48
    float glossiness;                      // 4        // 60
    float metallic;                        // 4        // 64
    float normalTextureScale;              // 4        // 68
    int baseColorTexture;                  // 4        // 72
    int metallicRoughnessTexture;          // 4        // 76
    int normalTexture;                     // 4        // 80
    int pad1;                              // 4        // 84
    int pad2;                              // 4        // 88
    int pad3;                              // 4        // 92
};                                         // 16       // 96

layout(set = 0, binding = 2) uniform MaterialUbo {
    Material mat[100];
} ma;

layout (input_attachment_index = 0, set = 0, binding = 3) uniform subpassInput inputColor;

layout(push_constant) uniform PER_OBJECT {
    mat4 model;
    int textureIndex;
    int materialIndex;
} pc;

layout(location = 0) out vec4 outColor;

float fresnelReflectance(vec3 eyeDir, vec3 lightDir, float specular) {
    eyeDir = normalize(eyeDir);
    lightDir = normalize(lightDir);
    vec3 halfway = normalize(eyeDir + lightDir);
    return specular + (1.0 - specular) * pow(1.0 - dot(halfway, eyeDir), 5.0);
}

float smithGGX(float roughness, float NoL, float NoV) {
    float r2 = roughness * roughness;
    float viewTerm = NoV + sqrt((NoV - NoV*r2) * NoV + r2);
    float lightTerm = NoL + sqrt((NoL - NoL*r2) * NoL + r2);
    return 1 / (viewTerm * lightTerm);
}

float avoidDivideByZero (float value) {
  float signValue = sign(value);
  return (1. * abs(sign(value))) / (value + (abs(sign(value)) - 1.));
}

// Based on glTF reference implementation

vec4 pbr(vec3 V, vec3 N, vec3 L, vec3 diffuseColor, vec3 specularColor, vec2 uv, int materialIndex) {
    vec3 H = normalize(L + V);
    float NoV = dot(N, V);
    float NoL = dot(N, L);
    float NoH = dot(N, H);
    float HoV = dot(V, H);
    float HoL = dot(H, L);
    float chi = step(0, NoH) * step(0, HoV) * step(0, HoL);

    float roughness = ma.mat[materialIndex].roughness;
    float metalness = ma.mat[materialIndex].metallic;
    if (ma.mat[materialIndex].metallicRoughnessTexture >= 0) {
        vec4 mrn = texture(samplers[ma.mat[materialIndex].metallicRoughnessTexture], uv);
        roughness *= mrn.g;
        metalness *= mrn.b;
    }
    vec4 baseColor = ma.mat[materialIndex].baseColor;
    if (ma.mat[materialIndex].baseColorTexture >= 0)
        baseColor *= texture(samplers[ma.mat[materialIndex].baseColorTexture], uv);
    else if(pc.textureIndex >= 0)
        baseColor *= texture(samplers[pc.textureIndex], uv);

    float r2 = roughness * roughness;
    float Gv = NoV + sqrt((NoV - NoV*r2) * NoV + r2);
    float Gl = NoL + sqrt((NoL - NoL*r2) * NoL + r2);
    float dd = NoH*NoH * (r2 - 1) + 1;
    float D = r2 * NoH * avoidDivideByZero(M_PI * dd * dd);
    float GGX = chi * D * avoidDivideByZero(Gv * Gl);

    // float schlick = pow(1 - VoH, 5);
    // vec4 metal_brdf = GGX * vec4(baseColor.rgb + (1 - baseColor.rgb) * schlick, baseColor.a);
    // vec4 diffuse_brdf = vec4(baseColor.rgb / M_PI, baseColor.a);
    // vec3 f0 = materials[materialIndex].specular;
    // vec4 specular_brdf = vec4(f0 + (1 - f0) * schlick, baseColor.a /* ?? */);
    // vec4 dialectric_brdf = mix(diffuse_brdf, specular_brdf, 0.04 + (1 - 0.04)*schlick);
    // return mix(dialectric_brdf, metal_brdf, metalness);
    const vec3 black = vec3(0);
    const vec3 dial = vec3(0.04);
    vec3 ft = mix(dial, diffuseColor.rgb, metalness);
    vec3 Ft = ft + (1 - ft) * pow(1 - abs(HoV), 5);
    // TODO: change the material struct
    vec3 transmissionBase = mix(diffuseColor.rgb / M_PI, specularColor * Ft * GGX, 0.8);
    vec3 c_diff = mix(transmissionBase, black, metalness);
    vec3 f0 = mix(dial, transmissionBase, metalness);
    vec3 F = f0 + (1 - f0) * pow(1 - abs(HoV), 5);
    vec3 f_diffuse = diffuseColor * (1 - F) * c_diff;
    vec3 f_specular = specularColor * F * GGX;
    //return vec4(f_diffuse + f_specular, baseColor.a);
    return vec4(mix(f_diffuse, diffuseColor, 0.8) + f_specular, 1);
}

void main() {
    vec4 transmissionColor = subpassLoad(inputColor);
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(eyePosition - vertexPosition);
    vec3 L = vec3(0, -0.2, 1);
    // TODO: get these from lights
    vec3 specularColor = vec3(1.0,1.0,1.0);
    outColor = pbr(V, N, L, transmissionColor.rgb, specularColor, fragTexCoord, pc.materialIndex);
}