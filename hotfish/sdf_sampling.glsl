// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// The caller exposes its float sample array as grid.values.
vec4 sampleGrid(vec3 point, vec3 origin, float spacing, uvec3 size, uint baseIndex) {
    vec3 p = (point - origin) / spacing;
    vec3 end = vec3(size - 1u);
    vec3 coordinates = clamp(p, vec3(0), end);
    uvec3 cell = min(uvec3(coordinates), size - 2u);
    vec3 f = coordinates - vec3(cell);
    uint row = size.x, layer = row * size.y;
    uint i = cell.x + row * cell.y + layer * cell.z;
    i += baseIndex;
    float a = grid.values[i], b = grid.values[i + 1];
    float c = grid.values[i + row], d = grid.values[i + row + 1];
    float e = grid.values[i + layer], h = grid.values[i + layer + 1];
    float j = grid.values[i + layer + row], k = grid.values[i + layer + row + 1];
    float lower = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    float upper = mix(mix(e, h, f.x), mix(j, k, f.x), f.y);
    vec3 gradient = vec3(mix(mix(b - a, d - c, f.y), mix(h - e, k - j, f.y), f.z),
                         mix(mix(c - a, d - b, f.x), mix(j - e, k - h, f.x), f.z),
                         upper - lower) / spacing;
    for (uint axis = 0; axis < 3; ++axis)
        if (p[axis] < 0 || p[axis] > end[axis]) gradient[axis] = 0;
    return vec4(mix(lower, upper, f.z), gradient);
}
