#version 450
#extension GL_GOOGLE_include_directive : require
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "view_transform.glsl"

layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInputMS scene;
layout(location = 0) out vec4 outputColor;

// Transform each sample before averaging, so that a bright sample cannot outweigh its pixel.
void main() {
    vec4 sum = vec4(0);
    for (int i = 0; i < view.samples; ++i)
        sum += viewTransform(subpassLoad(scene, i));
    outputColor = sum / float(view.samples);
}
