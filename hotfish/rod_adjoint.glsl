// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// Reverse a sweep in place on private copies of its result and cotangent.
// Restoring each row after use reconstructs exactly the neighbor values seen
// by the next color in reverse order. Fixed rows pass their seed through.
layout(std430, binding = 6) readonly buffer Before { float values[]; } before;
layout(std430, binding = 9) buffer RestGradient { uint data[]; } dRest;
layout(std430, binding = 10) buffer PositionGradient { uint data[]; } dPosition;
layout(std430, binding = 11) buffer FrameGradient { uint data[]; } dFrame;
layout(std430, binding = 12) buffer TargetGradient { float data[]; } dTarget;
layout(std430, binding = 13) buffer BlockGradient { float data[]; } dBlock;
layout(std430, binding = 14) buffer MaterialGradient { uint data[]; } dMaterial;

// Several rows in a color can contribute to the same neighbor.
#define ADD_FLOAT(dst, amount) { \
    float term = (amount); \
    if (term != 0.0) { \
        uint bits = atomicAdd(dst, 0u); \
        for (;;) { \
            uint prior = bits; \
            bits = atomicCompSwap(dst, prior, floatBitsToUint(uintBitsToFloat(prior) + term)); \
            if (bits == prior) break; \
        } \
    } \
}

void addPosition(uint v, vec3 g) {
    for (uint i = 0u; i < 3u; ++i) ADD_FLOAT(dPosition.data[3u*v + i], g[i])
}

void addFrame(uint s, vec4 g) {
    for (uint i = 0u; i < 4u; ++i) ADD_FLOAT(dFrame.data[4u*s + i], g[i])
}

void addRest(uint s, vec4 g) {
    for (uint i = 0u; i < 4u; ++i) ADD_FLOAT(dRest.data[4u*s + i], g[i])
}

// Transpose derivative of rotate(q, e3).
vec4 directorVjp(vec4 q, vec3 g) {
    return 2.0 * vec4(q.z*g.x - q.w*g.y - 2.0*q.x*g.z,
                      q.w*g.x + q.z*g.y - 2.0*q.y*g.z,
                      q.x*g.x + q.y*g.y, q.y*g.x - q.x*g.y);
}

void updatePosition(uint v) {
    uint i = 3u*v;
    vec3 p = position(v);
    vec3 old = vec3(before.values[i], before.values[i+1u], before.values[i+2u]);
    vec3 seed;
    for (uint a = 0u; a < 3u; ++a)
        seed[a] = uintBitsToFloat(dPosition.data[i+a]);
    float mass = measures.values[v];
    float diagonal = mass;
    for (uint j = links.words[v]; j < links.words[v+1u]; ++j)
        diagonal += params.dtSquared * material.stretch / measures.values[params.vertices + links.words[j]];

    // Differentiate H delta = rhs. H is symmetric positive definite.
    vec3 g = seed / diagonal;
    if (params.useBlocks != 0u) {
        uint first = 9u*v;
        g = solve(contactMatrix(first, diagonal), g);
        vec3 delta = p - old;
        uint slot = first + 3u;
        for (uint a = 0u; a < 3u; ++a) {
            dBlock.data[first+a] = g[a];
            for (uint b = a; b < 3u; ++b)
                dBlock.data[slot++] = -g[a]*delta[b] - (a == b ? 0.0 : g[b]*delta[a]);
        }
    }
    for (uint a = 0u; a < 3u; ++a) {
        dTarget.data[i+a] = mass * g[a];
        dPosition.data[i+a] = floatBitsToUint(params.useBlocks != 0u ? seed[a] - diagonal*g[a] : 0.0);
        positions.values[i+a] = old[a];
    }
    float stretch = 0.0;
    for (uint j = links.words[v]; j < links.words[v+1u]; ++j) {
        uint s = links.words[j];
        uvec2 ends = segments.ends[s];
        uint other = ends.x == v ? ends.y : ends.x;
        float len = measures.values[params.vertices+s];
        float signLen = ends.x == v ? -len : len;
        vec4 q = frames.values[s];
        vec3 desired = position(other) + rotate(q, vec3(0, 0, signLen));
        vec3 dk = (params.dtSquared / len) * g;
        stretch += dot(dk, desired - p);
        addPosition(other, material.stretch * dk);
        addFrame(s, directorVjp(q, material.stretch * signLen * dk));
    }
    ADD_FLOAT(dMaterial.data[0], stretch)
}

vec4 unitVjp(vec4 x, vec4 g) {
    vec4 q = normalize(x);
    return (g - q*dot(q,g)) / length(x);
}

vec4 unitOrZero(vec4 x) {
    return dot(x,x) > 0.0 ? normalize(x) : vec4(0);
}

void transportVjp(vec4 q, vec3 edge, vec4 seed, out vec4 dq, out vec3 de) {
    de = vec3(0);
    dq = seed;
    if (dot(edge, edge) == 0.0) return;
    vec3 a = rotate(q, vec3(0,0,1)), b = normalize(edge);
    float ab = dot(a,b);
    vec4 turn = vec4(cross(a,b), 1.0 + clamp(ab, -1.0, 1.0));
    if (dot(turn, turn) < 1e-12) {
        dq = product(seed, vec4(-1,0,0,0));
        return;
    }
    vec4 g = unitVjp(product(turn,q), seed);
    vec4 dt = product(g, conjugate(q));
    if (abs(ab) > 1.0) dt.w = 0.0;
    dq = product(conjugate(turn), g) + directorVjp(q, cross(b,dt.xyz) + dt.w*b);
    vec3 db = cross(dt.xyz,a) + dt.w*a;
    de = (db - b*dot(b,db)) / length(edge);
}

void updateFrame(uint s) {
    uint i = 4u*s, row = params.vertices+s;
    vec4 q = vec4(before.values[i], before.values[i+1u], before.values[i+2u], before.values[i+3u]);
    vec4 seed;
    for (uint a = 0u; a < 4u; ++a)
        seed[a] = uintBitsToFloat(dFrame.data[i+a]);
    frames.values[s] = q;
    uvec2 ends = segments.ends[s];
    vec3 edge = position(ends.y) - position(ends.x);
    vec4 b = vec4(0);
    for (uint j = links.words[row]; j < links.words[row+1u]; ++j) {
        uint other = links.words[j];
        vec4 relative = product(conjugate(rest.values[other]), rest.values[s]);
        vec4 desired = product(frames.values[other], relative);
        float dual = .5 * (measures.values[row] + measures.values[params.vertices+other]);
        b += (dot(desired,q) < 0.0 ? -1.0 : 1.0) * (4.0 * material.bend / dual) * desired;
    }
    vec4 v = vec4(-2.0 * material.stretch * edge, 0);
    vec4 e = vec4(0,0,1,0);
    vec4 c = product(product(v,b), e);
    // Propagate the three partials of the scalar multiplier through exactly
    // the requested refinements, avoiding a per-iteration stack.
    float lambda = length(v) + length(b);
    vec4 lv = unitOrZero(v), lb = unitOrZero(b), lc = vec4(0);
    for (uint k = 0u; k < params.refinements; ++k) {
        vec4 x = c + lambda*b;
        float next = sqrt(length(x) + dot(v,v));
        if (next == 0.0) { lambda = 0.0; break; }
        vec4 g = (.5 / next) * unitOrZero(x);
        float factor = dot(g,b);
        lv = v / next + factor*lv;
        lb = lambda*g + factor*lb;
        lc = g + factor*lc;
        lambda = next;
    }
    vec4 answer = c + lambda*b, dq = vec4(0);
    vec3 de;
    if (dot(answer,answer) > 1e-30) {
        vec4 g = unitVjp(answer,seed);
        float dl = dot(g,b);
        vec4 dvb = product(g + dl*lc, conjugate(e));
        vec4 dv = product(dvb, conjugate(b)) + dl*lv;
        vec4 db = product(conjugate(v), dvb) + lambda*g + dl*lb;
        de = -2.0 * material.stretch * dv.xyz;
        ADD_FLOAT(dMaterial.data[0], -2.0 * dot(dv.xyz,edge))
        float bend = 0.0;
        for (uint j = links.words[row]; j < links.words[row+1u]; ++j) {
            uint other = links.words[j];
            vec4 r = rest.values[other], f = frames.values[other];
            vec4 relative = product(conjugate(r), rest.values[s]);
            vec4 desired = product(f, relative);
            float dual = .5 * (measures.values[row] + measures.values[params.vertices+other]);
            float scale = (dot(desired,q) < 0.0 ? -4.0 : 4.0) / dual;
            bend += scale * dot(db,desired);
            vec4 dd = material.bend * scale * db;
            addFrame(other,product(dd, conjugate(relative)));
            vec4 dr = product(conjugate(f),dd);
            addRest(s,product(r,dr));
            addRest(other,conjugate(product(dr,conjugate(rest.values[s]))));
        }
        ADD_FLOAT(dMaterial.data[1], bend)
    } else {
        transportVjp(q,edge,seed,dq,de);
    }
    for (uint a = 0u; a < 4u; ++a) dFrame.data[i+a] = floatBitsToUint(dq[a]);
    addPosition(ends.x, -de);
    addPosition(ends.y, de);
}
