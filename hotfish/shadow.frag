#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(location = 0) out vec4 depthColor;

void main() {
    depthColor = vec4(gl_FragCoord.z);
}
