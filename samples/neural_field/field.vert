// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#version 450

layout(push_constant) uniform View {
    vec2 canvasToClip;
    float centerX;
    float coordinate;
    int axis;
    int channel;
    int resolution;
    int wireframe;
} view;

layout(location = 0) out vec2 uv;

const vec2 corners[6] = vec2[](vec2(0, 0), vec2(1, 0), vec2(1, 1),
                               vec2(0, 0), vec2(1, 1), vec2(0, 1));

vec3 slicePoint(vec2 point) {
    if (view.axis == 0) return vec3(view.coordinate, point.x, point.y);
    if (view.axis == 1) return vec3(point.x, view.coordinate, point.y);
    return vec3(point, view.coordinate);
}

vec3 boxPoint(int vertex) {
    int direction = vertex / 8;
    int edge = (vertex / 2) % 4;
    vec3 point;
    point[direction] = float(vertex % 2) * 2 - 1;
    point[(direction + 1) % 3] = float(edge % 2) * 2 - 1;
    point[(direction + 2) % 3] = float(edge / 2) * 2 - 1;
    return point;
}

void main() {
    bool wireframe = view.wireframe != 0;
    uv = corners[gl_VertexIndex % 6];
    vec3 point = wireframe ? boxPoint(gl_VertexIndex) : slicePoint(2 * uv - 1);
    float away = dot(point.xy, vec2(0.6, 0.8));
    vec2 projected = vec2(dot(point.xy, vec2(0.8, -0.6)), 0.46 * away - 0.888 * point.z);
    vec2 canvas = vec2(view.centerX, 305) + 77 * projected;
    float depth = 0.5 + 0.2 * (0.888 * away + 0.46 * point.z);
    gl_Position = vec4((canvas - vec2(640, 400)) * view.canvasToClip, depth, 1);
}
