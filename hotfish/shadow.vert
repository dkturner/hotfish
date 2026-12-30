#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(location = 0) in vec3 position;
layout(std430, set=0, binding=0) readonly buffer ShadowMatrices { mat4 clipFromWorld[]; };
layout(push_constant) uniform Caster { mat4 model; uint light; int materialIndex; } pc;

void main() {
    gl_Position = clipFromWorld[pc.light] * (pc.model * vec4(position, 1.0));
}
