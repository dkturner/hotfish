#version 450
#extension GL_GOOGLE_include_directive : require
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "view_transform.glsl"

layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput scene;
layout(location = 0) out vec4 outputColor;

void main() {
    outputColor = viewTransform(subpassLoad(scene));
}
