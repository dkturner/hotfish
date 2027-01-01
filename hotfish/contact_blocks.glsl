// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0


const uint ORDERED_CONTACTS = 8u;

// Fused response. Keep the displacement bounds independent of the force cutoff.
bool considerContact(uvec4 ids, vec4 weights, vec3 delta, float squared) {
    return (params.boundsMode == 0u || params.boundsMode == ORDERED_CONTACTS) && squared < params.radius * params.radius;
}

void resetOutput(uint vertex) {
    if (params.boundsMode == ORDERED_CONTACTS) {
        for (uint i = 0u; i < 99u; ++i)
            blocks.values[i * params.vertexCount + vertex] = 0u;
    } else if (params.boundsMode == 0u) {
        for (uint i = 0u; i < 9u; ++i)
            blocks.values[9u * vertex + i] = 0u;
    }
}

// Accumulate float32 contributions as integers in units of 2^-149. Each
// signed base-2^32 limb has a unique final value regardless of thread order.
// Even a maximal finite float needs only 277 bits, leaving 42 carry bits.
void addLimb(uint index, uint limb, uint bits) {
    while (bits != 0u && limb < 10u) {
        uint old = atomicAdd(blocks.values[limb * 9u * params.vertexCount + index], bits);
        uint sum = old + bits;
        // Carry only on signed overflow: equal input signs, different result sign.
        if (((~(old ^ bits) & (old ^ sum)) >> 31u) == 0u) break;
        bits = (old >> 31u) == 0u ? 1u : 0xffffffffu;
        ++limb;
    }
}

void addOrdered(uint index, float value) {
    uint bits = floatBitsToUint(value);
    uint exponent = (bits >> 23u) & 255u;
    bool negative = (bits >> 31u) != 0u;
    if (exponent == 255u) {
        atomicOr(blocks.values[90u * params.vertexCount + index], isnan(value) ? 3u : negative ? 2u : 1u);
        return;
    }
    uint mantissa = (bits & 0x7fffffu) | (exponent == 0u ? 0u : 0x800000u);
    uint offset = max(1u, exponent) - 1u;
    uint shift = offset % 32u;
    uint low = mantissa << shift;
    uint high = shift == 0u ? 0u : mantissa >> (32u - shift);
    if (negative) {
        high = 0u - high - uint(low != 0u);
        low = 0u - low;
    }
    // The low limb is interpreted as signed, so compensate its sign bit.
    addLimb(index, offset / 32u, low);
    addLimb(index, offset / 32u + 1u, high + (low >> 31u));
}

float contactSum(uint index) {
    uint special = blocks.values[90u * params.vertexCount + index];
    if (special != 0u)
        return uintBitsToFloat(special == 3u ? 0x7fc00000u : special == 2u ? 0xff800000u : 0x7f800000u);
    float result = 0.0;
    int exponent = -149;
    for (int i = 0; i < 10; ++i) {
        int digit = int(blocks.values[uint(i) * 9u * params.vertexCount + index]);
        if (digit != 0) {
            int next = 32 * i - 149;
            result = float(digit) + ldexp(result, max(-64, exponent - next));
            exponent = next;
        }
    }
    // Keep ldexp in the normal exponent range even for subnormal inputs.
    if (result == 0.0) return 0.0;
    if (exponent > 127) return uintBitsToFloat(result < 0.0 ? 0xff800000u : 0x7f800000u);
    if (exponent == -149) return ldexp(result * exp2(-23.0), -126);
    return ldexp(result, exponent);
}

void atomicAddFloat(uint index, float value) {
    if (value == 0.0)
        return;
    if (params.boundsMode == ORDERED_CONTACTS) {
        addOrdered(index, value);
        return;
    }
    uint previous = atomicAdd(blocks.values[index], 0u);
    for (;;) {
        uint expected = previous;
        uint sum = floatBitsToUint(uintBitsToFloat(expected) + value);
        previous = atomicCompSwap(blocks.values[index], expected, sum);
        if (previous == expected)
            return;
    }
}

void addContact(uvec4 ids, vec4 weights, vec3 delta, float squared, float mollifier) {
    float radius = contactDistance(ids, weights);
    if (squared >= radius * radius) return;
    // Matching the first and second derivatives at tau = radius/2 gives
    // k' = k * tau * (radius - tau) for the logarithmic branch.
    float stiffness = params.stiffness;
    float distance = sqrt(squared);
    if (distance == 0.0)
        return; // The displacement bound is zero for this pair.
    float tau = 0.5 * radius;
    float d = max(distance, distanceMargin);
    float logStiffness = stiffness * tau * (radius - tau);
    float force = d < tau ? logStiffness / d : stiffness * (radius - d);
    float hessian = d < tau ? logStiffness / (d * d) : stiffness;
    float scale = mollifier * params.dtSquared;
    vec3 n = delta / distance;
    mat3 normalProjector = outerProduct(n, n);
    vec3 contactForce = force * n;
    mat3 contactHessian = hessian * normalProjector;
    if (params.friction > 0.0) {
        // Freeze the closest-point weights, normal and normal load for this sweep.
        // Smooth Coulomb friction opposes relative tangential motion since the last time step.
        vec3 relative = vec3(0.0);
        for (uint i = 0u; i < 4u; ++i)
            if (weights[i] != 0.0)
                relative += weights[i] * displacement(ids[i]);
        vec3 slip = relative - dot(relative, n) * n;
        float inverseLength = inversesqrt(dot(slip, slip) + params.slipRegularization * params.slipRegularization);
        vec3 direction = slip * inverseLength;
        float limit = params.friction * force;
        contactForce -= limit * direction;
        contactHessian += limit * inverseLength * (mat3(1.0) - normalProjector - outerProduct(direction, direction));
    }
    for (uint i = 0u; i < 4u; ++i) {
        float w = weights[i];
        if (w == 0.0)
            continue;
        uint first = 9u * ids[i];
        for (uint axis = 0u; axis < 3u; ++axis)
            atomicAddFloat(first + axis, scale * w * contactForce[axis]);
        uint entry = first + 3u;
        for (uint row = 0u; row < 3u; ++row) {
            for (uint col = row; col < 3u; ++col)
                atomicAddFloat(entry++, scale * w * w * contactHessian[col][row]);
        }
    }
}
