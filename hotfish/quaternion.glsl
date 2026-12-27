// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

vec4 conjugate(vec4 q) { return vec4(-q.xyz, q.w); }
vec4 product(vec4 a, vec4 b) {
    return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w*b.w - dot(a.xyz,b.xyz));
}
vec3 rotate(vec4 q, vec3 p) {
    vec3 t = 2 * cross(q.xyz, p);
    return p + q.w*t + cross(q.xyz, t);
}
