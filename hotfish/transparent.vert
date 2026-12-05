#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 texCoord;

layout(binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
} ubo;

layout(push_constant) uniform PER_OBJECT {
    mat4 model;
} pc;

layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec2 fragTexCoord;
layout(location = 2) out vec3 eyePosition;
layout(location = 3) out vec3 vertexPosition;

void main() {
    gl_Position = ubo.proj * ubo.view * pc.model * vec4(position, 1);
    eyePosition = ubo.viewInv[3].xyz;
    vec4 normalWorldRay = pc.model * vec4(normal, 0);
    fragNormal = vec3(normalWorldRay.x, normalWorldRay.y, normalWorldRay.z);
    vec4 vxWorldPos = pc.model * vec4(position, 1);
    vertexPosition = vxWorldPos.xyz;
    fragTexCoord = vec2(texCoord.x, texCoord.y);
}
