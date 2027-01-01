// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0


// For expression-based responses, expose the same geometry as the fused accumulator.
// Each region starts on a 256-byte boundary. Count includes any overflow.
uint pairData() { return 64u + 64u * ((params.pairCapacity + 15u) / 16u); }

void emitPair(uvec4 ids, vec4 weights, vec3 delta, float mollifier) {
    uint slot = atomicAdd(blocks.values[0], 1u);
    if (slot >= params.pairCapacity)
        return;
    uint base = pairData() + 8u * slot;
    for (uint i = 0u; i < 4u; ++i) {
        blocks.values[64u + 4u * slot + i] = ids[i];
        blocks.values[base + i] = floatBitsToUint(weights[i]);
        blocks.values[base + 4u + i] = floatBitsToUint(vec4(delta, mollifier)[i]);
    }
}

bool considerContact(uvec4 ids, vec4 weights, vec3 delta, float squared) {
    if (params.boundsMode == 3u && squared < params.queryRadius * params.queryRadius)
        emitPair(ids, weights, delta, 1.0);
    return params.boundsMode == 4u && squared < params.radius * params.radius;
}

void addContact(uvec4 ids, vec4 weights, vec3 delta, float squared, float mollifier) {
    float radius = contactDistance(ids, weights);
    if (squared < radius * radius) emitPair(ids, weights, delta, mollifier);
}

void resetOutput(uint vertex) {
    if (vertex == 0u) blocks.values[0] = 0u;
    for (uint slot = vertex; slot < params.pairCapacity; slot += params.vertexCount) {
        for (uint i = 0u; i < 4u; ++i)
            blocks.values[64u + 4u * slot + i] = 0u;
        for (uint i = 0u; i < 8u; ++i)
            blocks.values[pairData() + 8u * slot + i] = 0u;
    }
}
