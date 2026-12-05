#version 450 core
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout (input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput inputColor;
layout(location = 0) out vec4 outColor;

void main() {
    outColor = subpassLoad(inputColor);
}
