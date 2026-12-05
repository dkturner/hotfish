#version 450 core
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(location = 0) out vec3 fragRay;
layout(location = 1) out vec3 eyePosition;
layout(location = 2) out vec3 sunPosition;

vec2 positions[4] = vec2[](
    vec2(-1.0, -1.0),
    vec2(-1.0, 1.0),
    vec2(1.0, 1.0),
    vec2(1.0, -1.0)
);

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
} horz;

void main() {
    gl_Position = vec4(positions[gl_VertexIndex], 0.999, 1.0);

    vec4 eye = vec4(ubo.viewInv[3].xyz, 1);
    vec4 vertexPosition = ubo.viewInv * ubo.projInv * gl_Position;
    vertexPosition /= vertexPosition.w;
    fragRay = normalize(vertexPosition - eye).xyz;

    eyePosition = eye.xyz;
    sunPosition = vec3(0,0,1);

    //gl_Position = ubo.proj * ubo.view * pc.model * vec4(position, 1);
    //vec4 normalWorldRay = pc.model * vec4(normal, 0);
    //fragNormal = vec3(normalWorldRay.x, normalWorldRay.y, normalWorldRay.z);
    //vec4 vxWorldPos = pc.model * vec4(position, 1);
    //vertexPosition = vxWorldPos.xyz;
    //fragTexCoord = vec2(texCoord.x, texCoord.y);

}