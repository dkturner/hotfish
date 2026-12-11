#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(location = 0) in vec3 position;
layout(push_constant) uniform Transform {
    mat4 clipFromObject;
} pc;

void main() {
    gl_Position = pc.clipFromObject * vec4(position, 1.0);
}
