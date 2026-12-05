#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput scene;
layout(input_attachment_index = 1, set = 0, binding = 1) uniform subpassInput canvas;
layout(push_constant) uniform Composite {
    float opacity;
    int samples;
} composite;
layout(location = 0) out vec4 outputColor;

void main() {
    vec4 overlay = subpassLoad(canvas) * composite.opacity;
    outputColor = overlay + subpassLoad(scene) * (1.0 - overlay.a);
}
