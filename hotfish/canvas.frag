#version 450

layout(set = 0, binding = 0) uniform sampler2D atlas;

layout(push_constant) uniform CanvasTransform {
    vec2 scale;
    vec2 offset;
    vec2 unitRange;
} canvas;

layout(location = 0) in vec2 position;
layout(location = 1) in vec2 uv;
layout(location = 2) flat in vec4 color;
layout(location = 3) flat in vec4 border;
layout(location = 4) flat in vec4 parameters;
layout(location = 5) flat in vec4 clipBounds;
layout(location = 6) flat in int shape;
layout(location = 0) out vec4 outputColor;

vec4 premultiply(vec4 color) {
    return vec4(color.rgb * color.a, color.a);
}

float roundedBox(vec2 position, vec2 halfSize, float radius) {
    vec2 q = abs(position) - halfSize + vec2(radius);
    return length(max(q, vec2(0))) + min(max(q.x, q.y), 0.0) - radius;
}

float median(vec3 value) {
    return max(min(value.r, value.g), min(max(value.r, value.g), value.b));
}

void main() {
    vec4 paint = premultiply(color);
    if (shape == 1) {
        float distance = roundedBox(uv, parameters.xy, parameters.z);
        float aa = max(fwidth(distance), 0.0001);
        float outer = clamp(0.5 - distance / aa, 0.0, 1.0);
        float inner = clamp(0.5 - (distance + parameters.w) / aa, 0.0, 1.0);
        paint = paint * inner + premultiply(border) * (outer - inner);
    } else if (shape == 2) {
        float signedDistance = median(texture(atlas, uv).rgb) - 0.5;
        vec2 screenTexSize = 1.0 / max(fwidth(uv), vec2(0.00001));
        float screenRange = max(0.5 * dot(canvas.unitRange, screenTexSize), 1.0);
        paint *= clamp(signedDistance * screenRange + 0.5, 0.0, 1.0);
    }
    if (any(lessThan(position, clipBounds.xy)) || any(greaterThanEqual(position, clipBounds.zw)))
        discard;
    outputColor = paint;
}
