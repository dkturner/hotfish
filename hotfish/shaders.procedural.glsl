// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// Procedural textures that reproduce Blender's Noise Texture, Wave Texture and Map Range nodes, so
// that imported materials show the same patterns. Shader graphs include these functions in any
// stage that uses one of those nodes.

const float PROCEDURAL_PI = 3.14159265358979323846;

// Bob Jenkins' lookup3 hash, which Blender uses to place its noise gradients.
uint hashRotate(uint x, int k) { return (x << k) | (x >> (32 - k)); }

void hashFinal(inout uint a, inout uint b, inout uint c) {
    c ^= b; c -= hashRotate(b, 14);
    a ^= c; a -= hashRotate(c, 11);
    b ^= a; b -= hashRotate(a, 25);
    c ^= b; c -= hashRotate(b, 16);
    a ^= c; a -= hashRotate(c, 4);
    b ^= a; b -= hashRotate(a, 14);
    c ^= b; c -= hashRotate(b, 24);
}

uint hashUint2(uint kx, uint ky) {
    uint a = 0xdeadbeefu + (2u << 2u) + 13u;
    uint b = a, c = a;
    b += ky;
    a += kx;
    hashFinal(a, b, c);
    return c;
}

uint hashUint3(uint kx, uint ky, uint kz) {
    uint a = 0xdeadbeefu + (3u << 2u) + 13u;
    uint b = a, c = a;
    c += kz;
    b += ky;
    a += kx;
    hashFinal(a, b, c);
    return c;
}

float hashVec2ToFloat(vec2 k) {
    return float(hashUint2(floatBitsToUint(k.x), floatBitsToUint(k.y))) / float(0xFFFFFFFFu);
}

float perlinFade(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

float perlinGradient(ivec3 cell, vec3 f) {
    uint h = hashUint3(uint(cell.x), uint(cell.y), uint(cell.z)) & 15u;
    float u = h < 8u ? f.x : f.y;
    float vt = (h == 12u || h == 14u) ? f.x : f.z;
    float v = h < 4u ? f.y : vt;
    return ((h & 1u) != 0u ? -u : u) + ((h & 2u) != 0u ? -v : v);
}

// Signed Perlin noise, roughly in [-1, 1].
float perlinNoise(vec3 p) {
    // Blender repeats the noise every 100000 units to keep float precision at large coordinates.
    float correction = abs(p.x) >= 1000000.0 ? 0.5 : 0.0;
    p = p - 100000.0 * trunc(p / 100000.0) + correction;
    vec3 cell = floor(p);
    ivec3 i = ivec3(cell);
    vec3 f = p - cell;
    vec3 w = vec3(perlinFade(f.x), perlinFade(f.y), perlinFade(f.z));
    float x1 = 1.0 - w.x, y1 = 1.0 - w.y, z1 = 1.0 - w.z;
    float v0 = perlinGradient(i, f);
    float v1 = perlinGradient(i + ivec3(1, 0, 0), f - vec3(1, 0, 0));
    float v2 = perlinGradient(i + ivec3(0, 1, 0), f - vec3(0, 1, 0));
    float v3 = perlinGradient(i + ivec3(1, 1, 0), f - vec3(1, 1, 0));
    float v4 = perlinGradient(i + ivec3(0, 0, 1), f - vec3(0, 0, 1));
    float v5 = perlinGradient(i + ivec3(1, 0, 1), f - vec3(1, 0, 1));
    float v6 = perlinGradient(i + ivec3(0, 1, 1), f - vec3(0, 1, 1));
    float v7 = perlinGradient(i + ivec3(1, 1, 1), f - vec3(1, 1, 1));
    float r = z1 * (y1 * (v0 * x1 + v1 * w.x) + w.y * (v2 * x1 + v3 * w.x)) +
              w.z * (y1 * (v4 * x1 + v5 * w.x) + w.y * (v6 * x1 + v7 * w.x));
    return 0.982 * r;
}

// Fractal Brownian motion: octaves of Perlin noise, with a fractional detail blending in a last octave.
float fbmNoise(vec3 p, float detail, float roughness, float lacunarity, bool normalized) {
    detail = clamp(detail, 0.0, 15.0);
    float scale = 1.0, amplitude = 1.0, maxAmplitude = 0.0, sum = 0.0;
    for (int i = 0; i <= int(detail); ++i) {
        sum += perlinNoise(scale * p) * amplitude;
        maxAmplitude += amplitude;
        amplitude *= roughness;
        scale *= lacunarity;
    }
    float remainder = detail - floor(detail);
    if (remainder != 0.0) {
        float sum2 = sum + perlinNoise(scale * p) * amplitude;
        return normalized ? mix(0.5 * sum / maxAmplitude + 0.5, 0.5 * sum2 / (maxAmplitude + amplitude) + 0.5, remainder)
                          : mix(sum, sum2, remainder);
    }
    return normalized ? 0.5 * sum / maxAmplitude + 0.5 : sum;
}

// Blender's per-seed offset that decorrelates noise channels.
vec3 noiseOffset(float seed) {
    return vec3(100.0 + hashVec2ToFloat(vec2(seed, 0.0)) * 100.0,
                100.0 + hashVec2ToFloat(vec2(seed, 1.0)) * 100.0,
                100.0 + hashVec2ToFloat(vec2(seed, 2.0)) * 100.0);
}

// Blender's 3D fBM Noise Texture: x is the factor, and xyz is the color when withColor is set.
vec3 noiseTexture(vec3 co, float scale, float detail, float roughness, float lacunarity, float distortion,
                  bool normalized, bool withColor) {
    roughness = max(roughness, 0.0);
    vec3 p = co * scale;
    if (distortion != 0.0)
        p += vec3(perlinNoise(p + noiseOffset(0.0)) * distortion,
                  perlinNoise(p + noiseOffset(1.0)) * distortion,
                  perlinNoise(p + noiseOffset(2.0)) * distortion);
    float value = fbmNoise(p, detail, roughness, lacunarity, normalized);
    if (!withColor) return vec3(value);
    return vec3(value, fbmNoise(p + noiseOffset(3.0), detail, roughness, lacunarity, normalized),
                fbmNoise(p + noiseOffset(4.0), detail, roughness, lacunarity, normalized));
}

// Blender's Wave Texture. type: 0 bands, 1 rings. direction: x, y, z, then diagonal bands or
// spherical rings. profile: 0 sine, 1 saw, 2 triangle.
float waveTexture(vec3 co, float scale, float distortion, float detail, float detailScale, float detailRoughness,
                  float phase, int type, int direction, int profile) {
    // Blender nudges the coordinates to avoid precision issues on unit coordinates.
    vec3 p = (co * scale + 0.000001) * 0.999999;
    float n;
    if (type == 0) {
        n = direction == 0 ? p.x * 20.0 : direction == 1 ? p.y * 20.0 : direction == 2 ? p.z * 20.0
                                                                                        : (p.x + p.y + p.z) * 10.0;
    } else {
        vec3 rp = direction == 0 ? p * vec3(0, 1, 1) : direction == 1 ? p * vec3(1, 0, 1)
                                                     : direction == 2 ? p * vec3(1, 1, 0) : p;
        n = length(rp) * 20.0;
    }
    n += phase;
    if (distortion != 0.0)
        n += distortion * (fbmNoise(p * detailScale, detail, detailRoughness, 2.0, true) * 2.0 - 1.0);
    if (profile == 0) return 0.5 + 0.5 * sin(n - 0.5 * PROCEDURAL_PI);
    n /= 2.0 * PROCEDURAL_PI;
    if (profile == 1) return n - floor(n);
    return abs(n - floor(n + 0.5)) * 2.0;
}

float smootherstep(float edge0, float edge1, float x) {
    x = edge1 != edge0 ? clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0) : 0.0;
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0);
}

// Blender's Map Range for floats. mode: 0 linear, 1 stepped, 2 smoothstep, 3 smootherstep.
float mapRange(float value, float fromMin, float fromMax, float toMin, float toMax, float steps, int mode,
               bool clampResult) {
    if (fromMax == fromMin) return 0.0;
    float factor;
    if (mode == 0) {
        factor = (value - fromMin) / (fromMax - fromMin);
    } else if (mode == 1) {
        factor = (value - fromMin) / (fromMax - fromMin);
        factor = steps > 0.0 ? floor(factor * (steps + 1.0)) / steps : 0.0;
    } else if (mode == 2) {
        factor = fromMin > fromMax ? 1.0 - smoothstep(fromMax, fromMin, value) : smoothstep(fromMin, fromMax, value);
    } else {
        factor = fromMin > fromMax ? 1.0 - smootherstep(fromMax, fromMin, value) : smootherstep(fromMin, fromMax, value);
    }
    float result = toMin + factor * (toMax - toMin);
    if (clampResult && mode <= 1) result = clamp(result, min(toMin, toMax), max(toMin, toMax));
    return result;
}
