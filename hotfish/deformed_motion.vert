#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(location=0) in vec3 position;
layout(location=1) in vec3 priorPosition;
layout(set=0, binding=0) uniform Camera { mat4 view; mat4 proj; } camera;
layout(push_constant) uniform Motion { mat4 model; mat4 previousFromLocal; } pc;
// motion.frag interpolates the previous point across the current triangle.
// For deformed meshes the second matrix includes the previous model transform.
layout(location=0) out vec3 previousLocal;

void main() {
    vec4 world = pc.model * vec4(position, 1);
    gl_Position = camera.proj * camera.view * world;
    previousLocal = priorPosition;
}
