#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

void main() {
    const vec2 vertices[] = vec2[](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
    gl_Position = vec4(vertices[gl_VertexIndex], 0, 1);
}
