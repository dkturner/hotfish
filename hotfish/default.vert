#version 450
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 texCoord;
/*
layout(location = 3) in u8vec4 jointIdx;
layout(location = 4) in vec4 weights;
*/

layout(binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
} ubo;

layout(push_constant) uniform PushConstants {
    mat4 model;
    mat4 modelInv;
    int materialIndex;
    int textureIndex;
    int jointTableIndex;
} pc;

/*
layout(binding = 3) buffer Joints {
    mat4 M[1000];
} joint;

layout(binding = 4) buffer JointLuts {
    int idx[1000];
} jlut;

layout(binding = 5) buffer InverseBind {
    mat4 M[1000];
} ib;
*/

layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec2 fragTexCoord;
layout(location = 2) out vec3 eyePosition;
layout(location = 3) out vec3 vertexPosition;
//layout(location = 4) out vec4 plotWeight;

/*
mat4 jointMat(int jointIdx) {
    int luti = pc.jointTableIndex + jointIdx;
    int ji = int(jlut.idx[luti]);
    return joint.M[ji] * ib.M[luti];
}
*/

void main() {
    vec4 adjustedPosition = vec4(position, 1);
    vec4 adjustedNormal = vec4(normal, 0);
/*    if (pc.jointTableIndex >= 0) {
        mat4 model = weights.x * jointMat(jointIdx.x) + 
                     weights.y * jointMat(jointIdx.y) + 
                     weights.z * jointMat(jointIdx.z) +
                     weights.w * jointMat(jointIdx.w);
        adjustedPosition = model * adjustedPosition;
        adjustedNormal = model * adjustedNormal;
    } else {*/
        adjustedPosition = pc.model * adjustedPosition;
        adjustedNormal = pc.model * adjustedNormal;
//    }
    gl_Position = ubo.proj * ubo.view * adjustedPosition;
    eyePosition = ubo.viewInv[3].xyz;
    vec4 normalWorldRay = adjustedNormal;
    fragNormal = vec3(normalWorldRay.x, normalWorldRay.y, normalWorldRay.z);
    vec4 vxWorldPos = adjustedPosition;
    vertexPosition = vxWorldPos.xyz;
    fragTexCoord = vec2(texCoord.x, texCoord.y);
//    plotWeight = (jointIdx + 1) * 1.0 / 4; //weights;
}
