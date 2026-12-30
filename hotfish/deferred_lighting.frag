// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

layout(input_attachment_index = 0, set = 1, binding = 0) uniform subpassInput materialColor;
layout(input_attachment_index = 1, set = 1, binding = 1) uniform subpassInput materialNormal;
layout(input_attachment_index = 2, set = 1, binding = 2) uniform subpassInput materialPosition;
layout(input_attachment_index = 3, set = 1, binding = 3) uniform subpassInput materialEmission;

void main() {
    vec4 position = subpassLoad(materialPosition);
    if (position.w == 0.0) discard;
    vec4 color = subpassLoad(materialColor);
    vec4 normal = subpassLoad(materialNormal);
    vec4 emission = subpassLoad(materialEmission);
    vec3 V = normalize(ubo.viewInv[3].xyz - position.xyz);
    vec2 surface = unpackHalf2x16(floatBitsToUint(position.w));
    outColor = pbr(position.xyz, normal.xyz, V, color.rgb, surface.y - 1.0, normal.w,
                   emission.w, color.a, emission.rgb, surface.x);
}
