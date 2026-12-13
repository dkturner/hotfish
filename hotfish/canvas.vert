#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(push_constant) uniform CanvasTransform {
    vec2 scale;
    vec2 offset;
    vec2 unitRange;
} canvas;

layout(location = 0) in vec2 vertexPosition;
layout(location = 1) in vec2 vertexUV;
layout(location = 2) in vec4 vertexColor;
layout(location = 3) in vec4 vertexBorder;
layout(location = 4) in vec4 vertexParameters;
layout(location = 5) in vec4 vertexClip;
layout(location = 6) in float vertexShape;
layout(location = 7) in vec4 vertexEndColor;
layout(location = 8) in vec4 vertexEffect;

layout(location = 0) out vec2 position;
layout(location = 1) out vec2 uv;
layout(location = 2) flat out vec4 color;
layout(location = 3) flat out vec4 border;
layout(location = 4) flat out vec4 parameters;
layout(location = 5) flat out vec4 clipBounds;
layout(location = 6) flat out int shape;
layout(location = 7) flat out vec4 endColor;
layout(location = 8) flat out vec4 effect;

void main() {
    position = vertexPosition;
    if (vertexShape == 2.0)
        position.x += (vertexParameters.z - position.y) * vertexParameters.y;
    uv = vertexUV;
    color = vertexColor;
    border = vertexBorder;
    parameters = vertexParameters;
    clipBounds = vertexClip;
    shape = int(vertexShape);
    endColor = vertexEndColor;
    effect = vertexEffect;
    gl_Position = vec4(position * canvas.scale + canvas.offset, 0.0, 1.0);
}
