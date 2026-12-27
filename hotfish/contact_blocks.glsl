// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0


// Fused response. Keep the displacement bounds independent of the force cutoff.
bool considerContact(uvec4 ids, vec4 weights, vec3 delta, float squared) {
    return params.boundsMode == 0u && squared < params.radius * params.radius;
}

void resetOutput(uint vertex) {
    if (params.boundsMode == 0u) {
        for (uint i = 0u; i < 9u; ++i)
            blocks.values[9u * vertex + i] = 0u;
    }
}

void atomicAddFloat(uint index, float value) {
    if (value == 0.0)
        return;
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
    // Matching the first and second derivatives at tau = radius/2 gives
    // k' = k * tau * (radius - tau) for the logarithmic branch.
    float stiffness = params.stiffness;
    float distance = sqrt(squared);
    if (distance == 0.0)
        return; // The displacement bound is zero for this pair.
    float tau = 0.5 * params.radius;
    float d = max(distance, distanceMargin);
    float logStiffness = stiffness * tau * (params.radius - tau);
    float force = d < tau ? logStiffness / d : stiffness * (params.radius - d);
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
