#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
} _cam;

layout(push_constant) uniform PushConstants {
    mat4 model;
    int materialIndex;
} pc;
