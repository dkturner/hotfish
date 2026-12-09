#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#ifdef HOTFISH_VERTEX_TEXTURES
#extension GL_EXT_nonuniform_qualifier : enable
#ifndef HOTFISH_TEXTURE_COUNT
#define HOTFISH_TEXTURE_COUNT
#endif
layout(set = 0, binding = 2) uniform sampler2D samplers[HOTFISH_TEXTURE_COUNT];

vec4 sampleSceneTexture(int index, vec2 uv) {
#ifdef HOTFISH_STATIC_TEXTURE_ACCESS
    HOTFISH_STATIC_TEXTURE_ACCESS
#else
    return textureLod(samplers[index], uv, 0.0);
#endif
}
#endif

layout(binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
} _cam;
