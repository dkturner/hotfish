#version 450 core
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#extension GL_EXT_nonuniform_qualifier : enable

#define M_PI 3.1415926535897932384626433832795

// Light types / flags
const uint LT_DIRECTIONAL = 0u;
const uint LT_POINT       = 1u;
const uint LT_SPOT        = 2u;
const uint LT_AREA        = 3u;

const uint LF_SHADOWS     = 1u << 0;
const uint LF_COOKIE      = 1u << 1;
// add more bits as needed

struct Light
{
    // 0: color & intensity
    vec3  color;          // linear RGB
    float intensity;      // luminous intensity scalar (unitless or photometric if you prefer)

    // 1: world-space position or direction
    vec3  pv;             // POINT/SPOT/AREA position or normalized DIRECTIONAL direction
    float range;          // POINT/SPOT: max radius; DIRECTIONAL: unused (can be 0)

    // 2: spot parameters
    vec3  dv;             // SPOT/AREA: normalized world-space direction
    float cosOuter;       // SPOT: cos(outer angle); others: 1

    // 3: precomputed falloff helpers
    float cosInner;       // SPOT
    float invAngleScale;  // SPOT: 1 / (cosInner - cosOuter), or 0 for a hard edge
    float invRange2;      // POINT/SPOT/AREA: inverse squared range, or 0 for unbounded
    uint  type_flags;     // lower bits: type; higher bits: feature flags

    // 4: shadowing / indexing
    uint  shadowIndex;    // index into shadow maps array, or ~0u if none
    uint  cookieIndex;    // index into cookie textures, or ~0u if none
    float radius2;        // POINT/SPOT/AREA: squared radius of the emitting surface
    uint  cascadeCount;
};

#ifdef HOTFISH_SENSOR_COLOR
layout(location = HOTFISH_SENSOR_COLOR) out vec4 outColor;
#elif defined(HOTFISH_CASTER) || defined(HOTFISH_SENSOR)
vec4 outColor;
#else
layout(location = 0) out vec4 outColor;
#endif
#ifdef HOTFISH_SENSOR_DEPTH
layout(location = HOTFISH_SENSOR_DEPTH) out float sensorDepth;
#endif
#ifdef HOTFISH_SENSOR_NORMALS
layout(location = HOTFISH_SENSOR_NORMALS) out vec4 sensorNormal;
#endif
#ifdef HOTFISH_SENSOR_ID
layout(location = HOTFISH_SENSOR_ID) out int sensorId;
#endif
#ifdef HOTFISH_GBUFFER
layout(location = 1) out vec4 gbufferNormal;
layout(location = 2) out vec4 gbufferPosition;
layout(location = 3) out vec4 gbufferEmission;
#endif

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
    float time;
    float intensity;
    float rotation;
    float maxLod;
    vec2 inverseExtent;
    float depthBias;
    float slopeBias;
    int filterRadius;
    float shadowSize;
    float ssaoStrength;
    float ssaoRadius;
    vec4 cascadeEnds;
    vec4 cascadeBlendStarts;
} ubo;

#ifdef HOTFISH_ENVIRONMENT
layout(set = 0, binding = 3) uniform samplerCube irradiance;
layout(set = 0, binding = 4) uniform samplerCube prefiltered;
layout(set = 0, binding = 5) uniform sampler2D brdfLookup;

vec3 environmentDirection(vec3 d) {
    float s = sin(ubo.rotation), c = cos(ubo.rotation);
    return vec3(c*d.x+s*d.y, c*d.y-s*d.x, d.z);
}

#endif

layout(std430, set = 0, binding = 1) readonly buffer LightBuffer {
    Light lights[];
};

#ifndef HOTFISH_TEXTURE_COUNT
#define HOTFISH_TEXTURE_COUNT
#endif
layout(set = 0, binding = 2) uniform sampler2D samplers[HOTFISH_TEXTURE_COUNT];

vec4 sampleSceneTexture(int index, vec2 uv) {
#ifdef HOTFISH_STATIC_TEXTURE_ACCESS
    HOTFISH_STATIC_TEXTURE_ACCESS
#else
    return texture(samplers[index], uv);
#endif
}

float alphaDitherThreshold(vec2 pixel) {
    return fract(52.9829189 * fract(dot(floor(pixel), vec2(0.06711056, 0.00583715))));
}

float phongShading(vec4 material, vec3 eyeDir, vec3 lightDir, vec3 normal) {
    vec3 refl = 2 * dot(normal, lightDir) * normal - lightDir;
    return material.x + material.y * dot(lightDir, normal) + material.z * pow(dot(refl, eyeDir), material.w);
}

float avoidDivideByZero (float value) {
  float signValue = sign(value);
  return (1. * abs(sign(value))) / (value + (abs(sign(value)) - 1.));
}

float saturate(float x) { return clamp(x, 0.0, 1.0); }
vec3  saturate(vec3  v) { return clamp(v, 0.0, 1.0); }
vec3 lerp(vec3 a, vec3 b, float t){ return mix(a, b, t); }

float rayPlaneHit(vec3 ro, vec3 rd, vec4 plane) {
    vec3 n = plane.xyz;
    float d = plane.w;
    float denom = dot(n, rd);
    return -(dot(n, ro) + d) / denom;
}

// Build an ONB from a normal (Frisvad)
void buildONB(in vec3 n, out vec3 t, out vec3 b){
    float sign_ = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (sign_ + n.z);
    float bb = n.x * n.y * a;
    t = vec3(1.0 + sign_ * n.x * n.x * a, sign_ * bb, -sign_ * n.x);
    b = vec3(bb, sign_ + n.y * n.y * a, -n.y);
}

// GGX VNDF importance sampling (Heitz 2018, visible normals)
vec3 sampleGGXVNDF(vec3 V, float a, vec2 U){
    // stretch view
    vec3 Vh = normalize(vec3(a * V.x, a * V.y, V.z));

    // Orthonormal basis
    float lensq = Vh.x*Vh.x + Vh.y*Vh.y;
    vec3 T1 = lensq > 0.0 ? vec3(-Vh.y, Vh.x, 0.0) / sqrt(lensq) : vec3(1.0, 0.0, 0.0);
    vec3 T2 = cross(Vh, T1);

    // sample polar coords
    float r = sqrt(U.x);
    float phi = 2.0 * 3.14159265 * U.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(1.0 - t1*t1) + s * t2;

    // reproject
    vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1*t1 - t2*t2)) * Vh;
    // unstretch
    vec3 H = normalize(vec3(a * Nh.x, a * Nh.y, max(0.0, Nh.z)));
    return H;
}

// Low-discrepancy sequence (Hammersley)
vec2 hammersley(uint i, uint n){
    uint bits = i;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    float rdi = float(bits) * 2.3283064365386963e-10; // 1/2^32
    return vec2(float(i)/float(n), rdi);
}

// Trowbridge-Reitz GGX NDF
float D_GGX(float NoH, float a)
{
    float a2  = a * a;
    float d   = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / (M_PI * d * d);
}

// Smith GGX (correlated)
float V_SmithGGXCorrelated(float NoV, float NoL, float a)
{
    float a2   = a * a;
    float gv   = NoL * sqrt(NoV * (NoV - NoV * a2) + a2);
    float gl   = NoV * sqrt(NoL * (NoL - NoL * a2) + a2);
    return 0.5 / (gv + gl + 1e-5);
}

// Schlick Fresnel (RGB)
vec3 F_Schlick(vec3 F0, float VoH)
{
    float f = pow(1.0 - VoH, 5.0);
    return F0 + (1.0 - F0) * f;
}

// Optional: energy-compensated Fresnel (keeps albedo stable at high roughness)
// Return factor to multiply specular by and reduce diffuse accordingly.
// Comment out if you prefer the plain model.
vec3 F_energyComp(vec3 F0, float roughness)
{
    // Approx from "Practical Multiple-Scattering Microfacet Model" (Heitz)
    // Simple fit: increase compensation as roughness rises.
    vec3 F90 = vec3(1.0);
    float s  = clamp(50.0 * F0.g, 0.0, 1.0); // cheap channel proxy
    float c  = mix(1.0, 1.0 / (1.0 + 20.0 * roughness), s);
    return mix(F0, F90, (1.0 - c));
}

// Lambert
vec3 diffuseLambert(vec3 albedo) { return albedo / M_PI; }

// Inverse-square attenuation with a smooth cutoff when a range is set. The squared radius of the
// emitting surface softens it near the light, as a disk facing the shaded point would.
float attenPoint(float dist2, float invRange2, float radius2)
{
    float x = saturate(1.0 - dist2 * invRange2);
    return x * x / (dist2 + radius2);
}

// Attenuation of a one-sided Lambertian disk light, per unit intensity along its axis and divided by
// N.L for the direction to its center. h is the shaded point's height in front of the disk. The disk's
// irradiance on a surface facing it has a closed form; other surfaces scale it by the ratio of their
// cosine to the disk's, using the direction to the center. That is exact on the axis and in the far
// field. Irradiance cannot exceed that of a disk filling the hemisphere, 1 / radius2.
float attenArea(float dist2, float h, float NoL, float invRange2, float radius2)
{
    if (h <= 0.0) return 0.0;
    float x = saturate(1.0 - dist2 * invRange2);
    float d = sqrt(dist2);
    float sum = dist2 + radius2;
    float s = sqrt(max(sum * sum - 4.0 * radius2 * max(dist2 - h * h, 0.0), 1e-30));
    // Two forms of the same expression, each free of cancellation on its side of dist2 = radius2.
    float att = dist2 >= radius2 ? 2.0 * h * d / (s * (s + dist2 - radius2))
                                 : (s + radius2 - dist2) * d / (2.0 * radius2 * s * h);
    if (radius2 > 0.0) att = min(att, 1.0 / (radius2 * NoL));
    return x * x * att;
}

// Smooth spot factor (outer→inner)
float spotTerm(vec3 L, vec3 d, float cosOuter, float invAngleScale)
{
    float cd = dot(-L, d);  // cos(theta)
    if (invAngleScale == 0.0) return step(cosOuter, cd);
    float t  = saturate((cd - cosOuter) * invAngleScale);
    return t * t;
}


float hash11(float p){
    p = fract(p*0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

float hash21(vec2 p){
    vec3 p3 = fract(vec3(p.x,p.y,p.x)*vec3(0.1031,0.11369,0.13787));
    p3 += dot(p3, p3.yzx + 19.19);
    return fract((p3.x + p3.y)*p3.z);
}

vec2 hash22(vec2 p){
    float n = hash21(p);
    float m = hash21(p + 17.7);
    return vec2(n, m);
}

// 2D Worley (F1, F2) with jitter; returns nearest cell id in 'cid'
const float uWorleySeed = 37.0;     // random seed
vec3 worleyF1F2(vec2 p, float jitter, out vec2 cid)
{
    vec2 ip = floor(p);
    vec2 fp = fract(p);
    float F1 = 1e9, F2 = 1e9; vec2 bestId = vec2(0.0);
    for(int j=-1;j<=1;++j){
        for(int i=-1;i<=1;++i){
            vec2 g = vec2(i,j);
            vec2 id = ip + g;
            vec2 rn = hash22(id + uWorleySeed);
            vec2 off = g + (rn - 0.5) * jitter + 0.5;
            float d = length(fp - off);
            if(d < F1){ F2 = F1; F1 = d; bestId = id; }
            else if(d < F2){ F2 = d; }
        }
    }
    cid = bestId;
    return vec3(F1, F2, 0.0);
}

struct GravelMaterial {
    float gravelScale;      // pebbles per world unit (bigger -> smaller stones)
    float gravelJitter;     // 0..1: feature point jitter
    vec3  pebbleHueA;       // light stone
    vec3  pebbleHueB;       // dark stone
    vec3  dirtColor;        // filler in joints
    float jointWidth;       // thickness of dark joints (0..~0.3)
    float jointContrast;    // how dark joints get (0..1)
    float pebbleSatVar;     // per-pebble saturation/brightness variation
    float speckleStrength;  // sub-grain noise on stones
    float AOAmount;         // soft micro-occlusion near joints
};

GravelMaterial defaultGravel() {
    GravelMaterial m;
    m.gravelScale     = 2.0;
    m.gravelJitter    = 0.8;
    m.pebbleHueA      = vec3(0.65, 0.62, 0.58);
    m.pebbleHueB      = vec3(0.40, 0.39, 0.37);
    m.dirtColor       = vec3(0.18, 0.16, 0.15);
    m.jointWidth      = 0.15;
    m.jointContrast   = 0.9;
    m.pebbleSatVar    = 0.15;
    m.speckleStrength = 0.06;
    m.AOAmount        = 0.25;
    return m;
}

vec3 pebbleColor(GravelMaterial m, vec2 cellId) {
    float r  = hash21(cellId + 13.1);
    float t  = hash21(cellId + 7.7);
    vec3  c  = lerp(m.pebbleHueA, m.pebbleHueB, r);
    // Jitter saturation & brightness slightly
    float satJ = 1.0 - m.pebbleSatVar*0.5 + m.pebbleSatVar*hash21(cellId + 2.3);
    float briJ = 1.0 - m.pebbleSatVar*0.5 + m.pebbleSatVar*hash21(cellId + 5.9);
    // Convert to simple “HSV-ish” tweak (approx):
    float l = dot(c, vec3(0.299,0.587,0.114));
    vec3  u = c - l;             // chroma-ish
    c = l*briJ + u*satJ;
    return saturate(c);
}

vec3 gravel(GravelMaterial m, vec3 P, vec3 N) {
    vec3 n = normalize(N);
    vec3 s = normalize(abs(n.y) > 0.9 ? vec3(1,0,0) : cross(n, vec3(0,1,0)));
    vec3 t = cross(n, s);

    float u = dot(P, s) * m.gravelScale;
    float v = dot(P, t) * m.gravelScale;
    vec2 uv = vec2(u, v);

    vec2 cellId;
    vec3 ff = worleyF1F2(uv, m.gravelJitter, cellId);
    float F1 = ff.x, F2 = ff.y;

    // Per-pebble albedo
    vec3 base = pebbleColor(m, cellId);

    // Dark joints between pebbles: use gap = F2 - F1 (bigger near edges)
    float gap = F2 - F1;
    float joints = 1.0 - smoothstep(0.0, m.jointWidth, gap); // 1 at joints, 0 in centers
    vec3 jointCol = mix(base, m.dirtColor, m.jointContrast);
    vec3 col = mix(base, jointCol, joints);

    // Add tiny speckles (mineral flecks), masked so joints don’t shimmer
    float sp = hash21(floor(uv*3.0) + 19.3);           // coarse pattern cell
    float sp2= hash21(uv*17.0 + 11.1);                 // finer jitter
    float speck = smoothstep(0.95, 1.0, sp2) * (1.0 - joints);
    col += (speck - 0.02) * m.speckleStrength * (0.5 + 0.5*sp);

    // Soft micro-occlusion toward joints to give depth
    float ao = 1.0 - m.AOAmount * smoothstep(0.0, m.jointWidth*0.75, gap);
    col *= ao;

    // Subtle curvature darkening toward pebble edges
    float edge = smoothstep(0.0, 0.35, F1);
    col *= (0.9 + 0.1*edge);

    // Gentle overall contrast
    col = mix(col*0.95, col, 0.5 + 0.5*saturate(1.0 - m.jointContrast));

    return saturate(col);
}

vec3 simpleSkyMix(vec3 rd, vec3 zenith, vec3 horizon, float sharpness) {
    const vec3  uEnvSkyZenith   = vec3(0.50, 0.65, 1.00); // top of sky
    const vec3  uEnvSkyHorizon  = vec3(0.85, 0.90, 1.00); // horizon tint
    const float uEnvSkyExp      = 1.5;  // curvature of the sky gradient (1 = linear)

    float k = pow(1.0 - rd.z, sharpness);
    return mix(zenith, horizon, k);
}

vec3 diffuseFallback(float z) {
    z = clamp(z, -1.0, 1.0);

    // Split into “above horizon” (sky) and “below horizon” (ground)
    float sky   = max(z,  0.0);   // 0 at horizon, 1 at zenith
    float ground= max(-z, 0.0);   // 0 at horizon, 1 at nadir

    // Shape so horizon is dark and zenith/nadir are emphasized
    sky    = sky    * sky;        // quadratic falloff toward horizon
    ground = ground * ground;

    // Gentle blue sky, subtle hue
    const vec3 skyColor    = vec3(0.60, 0.70, 0.90);
    // Dim, slightly reddish-brown ground glow
    const vec3 groundColor = vec3(0.25, 0.12, 0.08);

    // Scale intensities (tweak to taste)
    vec3 skyRadiance    = skyColor    * 0.3 * sky;
    vec3 groundRadiance = groundColor * 0.1 * ground;

    return skyRadiance + groundRadiance;
}

vec3 skybox(vec3 ro, vec3 rd, float Z) {
    float s = rayPlaneHit(ro, rd, vec4(0,0,1,-Z));
    if (s > 0.0 && rd.z < 0.0) {
        vec4 x = ubo.proj * ubo.view * vec4(ro + s*rd, 1);
        gl_FragDepth = min(0.9999, x.z / x.w);
        return gravel(defaultGravel(), ro + s*rd, vec3(0,0,1));
    } else {
        gl_FragDepth = 0.9999;
        return simpleSkyMix(rd, vec3(0.50, 0.65, 1.00), vec3(0.85, 0.90, 1.00), 10);
    }
}

Light makeDefaultLight()
{
    Light L;

    // Warm white sunlight, pointing diagonally down-forward
    L.color        = vec3(1.0, 0.95, 0.85);
    L.intensity    = 3.14;            // ~1 kLux equivalent; tweak to taste
    L.pv           = normalize(vec3(0.2, 0.1, -0.99)); // direction (world space)
    L.range        = 0.0;
    L.dv           = vec3(0.0);
    L.cosOuter     = 1.0;
    L.cosInner     = 1.0;
    L.invAngleScale= 0.0;
    L.invRange2    = 0.0;
    L.type_flags   = LT_DIRECTIONAL;
    L.shadowIndex  = ~0u;
    L.cookieIndex  = 0u;
    L.radius2      = 0.0;
    L.cascadeCount = 0u;

    return L;
}

// HOTFISH_SHADOW_VISIBILITY

int hfLightCount() {
#if defined(HOTFISH_CASTER) || defined(HOTFISH_GBUFFER)
    return 0;
#elif defined(HOTFISH_ENVIRONMENT)
    return lights.length();
#else
    return max(1, lights.length());
#endif
}

bool hfSampleLight(int index, vec3 P, vec3 N, out vec3 L, out vec3 radiance,
                   out float visibility, out float NoL) {
    Light Lgt;
    if (lights.length() == 0) Lgt = makeDefaultLight();
    else Lgt = lights[index];
    if (Lgt.intensity <= 0.0) return false;
    // Light vector + attenuation

    float Li = 1.0; // intensity & attenuation combined


    uint type = (Lgt.type_flags & 3u);
    if (type == LT_DIRECTIONAL) {
        L   = -Lgt.pv;
        NoL = max(dot(N, L), 0.0);
        Li  = Lgt.intensity;
        if (NoL <= 0.0) return false;
    } else {
        vec3 toLight = (Lgt.pv - P); // pv is position for point/spot/area
        float d2     = dot(toLight, toLight);
        if (d2 <= 1e-8) return false;
        L            = toLight * inversesqrt(d2);
        NoL          = max(dot(N, L), 0.0);
        if (NoL <= 0.0) return false;
        float att    = (type == LT_AREA) ? attenArea(d2, dot(-toLight, Lgt.dv), NoL, Lgt.invRange2, Lgt.radius2)
                                         : attenPoint(d2, Lgt.invRange2, Lgt.radius2);
        if (att <= 0.0) return false;
        float cone   = (type == LT_SPOT) ? spotTerm(L, Lgt.dv, Lgt.cosOuter, Lgt.invAngleScale) : 1.0;
        Li           = Lgt.intensity * att * cone;
    }

    radiance = Lgt.color * Li;
#ifdef HOTFISH_SHADOW_BASE
    visibility = shadowVisibility(Lgt, P, NoL);
#else
    visibility = 1.0;
#endif
    return true;
}

float hfAmbientVisibility(vec3 P, vec3 N) {
#ifdef HOTFISH_CAMERA_DEPTH
#ifndef HOTFISH_ENVIRONMENT
    if (lights.length() != 0) return 1.0;
#endif
    return screenVisibility(P, N);
#else
    return 1.0;
#endif
}

vec3 hfFallback(vec3 N) {
#if !defined(HOTFISH_ENVIRONMENT) && !defined(HOTFISH_CASTER) && !defined(HOTFISH_GBUFFER)
    if (lights.length() == 0) return diffuseFallback(N.z);
#endif
    return vec3(0);
}

vec3 hfIrradiance(vec3 N) {
#ifdef HOTFISH_ENVIRONMENT
    return ubo.intensity * textureLod(irradiance, environmentDirection(N), 0.0).rgb;
#else
    return vec3(0);
#endif
}

vec3 hfRadiance(vec3 d, float roughness) {
#ifdef HOTFISH_ENVIRONMENT
    if (dot(d,d) < 1e-20) return vec3(0);
    return ubo.intensity * textureLod(prefiltered, environmentDirection(d), roughness*ubo.maxLod).rgb;
#else
    return vec3(0);
#endif
}

vec2 hfBrdf(float nv, float roughness) {
#ifdef HOTFISH_ENVIRONMENT
    vec2 edge = 0.5 / vec2(textureSize(brdfLookup, 0));
    return textureLod(brdfLookup, clamp(vec2(nv, roughness), edge, 1.0-edge), 0.0).rg;
#else
    return vec2(0);
#endif
}

#ifdef HOTFISH_GBUFFER
vec4 hfGBuffer(vec3 N, vec3 P, vec3 baseColor, float metalness, float roughness, float ior,
               float alpha, vec3 emission, float occlusion) {
    gbufferNormal = vec4(normalize(N), roughness);
    // Pack the second half in [1,2] to reserve a cleared position.w for the background.
    uint surface = packHalf2x16(vec2(occlusion, 1.0 + metalness));
    gbufferPosition = vec4(P, uintBitsToFloat(surface));
    gbufferEmission = vec4(emission, ior);
    return vec4(baseColor, alpha);
}
#endif

vec2 hfScreenUV(vec3 position) {
    vec4 clip = ubo.proj * ubo.view * vec4(position, 1.0);
    return 0.5 + 0.5*clip.xy/clip.w;
}

vec3 hfFacingNormal(vec3 N, float determinantModel) {
    return gl_FrontFacing == (determinantModel < 0.0) ? -N : N;
}

vec3 hfHalfVector(vec3 V, vec3 L) {
    vec3 h = V + L;
    return dot(h,h) < 1e-20 ? L : normalize(h);
}

vec3 hfTangent(vec3 n, vec3 axis, float angle) {
    vec3 t = axis - n * dot(n, axis), b;
    if (dot(t,t) < 1e-12) buildONB(n, t, b);
    else t = normalize(t);
    return cos(angle)*t + sin(angle)*cross(n,t);
}

vec3 hfUvTangent(vec3 P, vec3 N, vec2 uv) {
    vec3 x = dFdx(P), y = dFdy(P);
    vec2 u = dFdx(uv), v = dFdy(uv);
    float det = u.x*v.y - u.y*v.x;
    return hfTangent(N, abs(det) < 1e-20 ? vec3(0) : (x*v.y-y*u.y)/det, 0.0);
}

float hfF0(float ior) {
    float f = (ior - 1.0) / (ior + 1.0);
    return f*f;
}
float hfInverseIor(float ior) { return 1.0 / max(ior, 1e-5); }

float hfDielectric(float cosine, float from, float to) {
    float c = saturate(cosine);
    float eta = from / max(to, 1e-6);
    float s2 = eta*eta*(1.0-c*c);
    if (s2 >= 1.0) return 1.0;
    float t = sqrt(1.0-s2);
    float rs = (eta*c-t) / max(eta*c+t, 1e-7);
    float rp = (c-eta*t) / max(c+eta*t, 1e-7);
    return 0.5*(rs*rs + rp*rp);
}

vec3 hfConductor(float cosine, vec3 eta, vec3 k) {
    float c = saturate(cosine), s2 = 1.0-c*c;
    vec3 t = eta*eta - k*k - s2;
    vec3 ab = sqrt(t*t + 4.0*eta*eta*k*k);
    vec3 ac = 2.0*c*sqrt(max(0.5*(ab+t),vec3(0)));
    vec3 rs = (ab+c*c-ac) / max(ab+c*c+ac, vec3(1e-7));
    vec3 q = ab*c*c + s2*s2;
    vec3 rp = rs*(q-ac*s2) / max(q+ac*s2, vec3(1e-7));
    return 0.5*(rs+rp);
}

vec3 hfBurley(vec3 base, float r, float nv, float nl, float vh) {
    float f = 2.0*r*vh*vh - 0.5;
    return diffuseLambert(base)*(1.0+f*pow(1.0-saturate(nv),5.0))*(1.0+f*pow(1.0-saturate(nl),5.0));
}

vec3 hfOrenNayar(vec3 base, float sigma, float nv, float nl, float lv) {
    float s = sigma*sigma;
    float a = 1.0-0.5*s/(s+0.33), b = 0.45*s/(s+0.09);
    return diffuseLambert(base)*(a+b*max(lv-nv*nl,0.0)/max(max(nv,nl),1e-5));
}

float hfAnisotropicGGX(vec3 n, vec3 t, vec3 h, float ax, float ay) {
    vec3 v = vec3(dot(t,h)/ax, dot(cross(n,t),h)/ay, dot(n,h));
    float d = dot(v,v);
    return 1.0/(M_PI*ax*ay*d*d);
}
float hfAnisotropicSmith(vec3 n, vec3 t, vec3 v, vec3 l, float ax, float ay) {
    vec3 b = cross(n,t);
    float nv = saturate(dot(n,v)), nl = saturate(dot(n,l));
    float gv = nl*length(vec3(ax*dot(t,v), ay*dot(b,v), nv));
    float gl = nv*length(vec3(ax*dot(t,l), ay*dot(b,l), nl));
    return 0.5/(gv+gl+1e-5);
}

// Approximate anisotropic IBL by bending the reflection towards the wide axis.
vec3 hfBentNormal(vec3 n, vec3 t, vec3 v, float strength, float roughness) {
    vec3 b = cross(n,t);
    vec3 projected = v - b*dot(v,b);
    if (dot(projected,projected) < 1e-10) return n;
    float bend = strength*(1.0-saturate(roughness));
    return normalize(mix(n, normalize(projected), bend*bend));
}

float hfGtr1(float nh, float a) {
    float a2 = max(a*a, 1e-6);
    if (abs(a2-1.0) < 1e-5) return 1.0/M_PI;
    return (a2-1.0)/(M_PI*log(a2)*(1.0+(a2-1.0)*nh*nh));
}
float hfCharlie(float nh, float r) {
    float inverse = 1.0/max(r*r, 0.0016);
    return (2.0+inverse)*pow(max(1.0-nh*nh,0.0),0.5*inverse)/(2.0*M_PI);
}
float hfAshikhmin(float nv, float nl) {
    return 0.25/max(nl+nv-nl*nv, 1e-5);
}
// Approximate directional albedo for the Charlie/Ashikhmin pair.
float hfSheenAlbedo(float nv, float r) {
    float a = saturate(r);
    return mix(0.08*a*a, 0.5, pow(1.0-saturate(nv), 1.5/max(a,0.04)));
}
vec3 hfBeerLambert(vec3 color, float distance, float pathLength) {
    if (pathLength <= 0.0) return vec3(1);
    return pow(clamp(color,vec3(0),vec3(1)), vec3(pathLength/max(distance,1e-6)));
}

vec3 geometricNormal(vec3 P, mat3 model) {
    vec3 n = normalize(cross(dFdy(P), dFdx(P)));
    return (gl_FrontFacing == (determinant(model) < 0.0)) ? -n : n;
}

// An authored tangent carries the UV orientation in w. Otherwise use
// derivatives of the UV set selected by this particular normal texture.
vec3 tangentSpaceNormal(vec3 P, vec3 normal, vec4 tangent, mat3 model, vec2 uv, vec3 rgb,
                        float scale, bool blender, bool invertGreen) {
    vec3 N = normalize(normal);
    vec3 T;
    float signB;
    if (tangent.w != 0.0) {
        T = model * tangent.xyz;
        signB = sign(tangent.w) * sign(determinant(model));
    } else {
        vec3 px = dFdx(P), py = dFdy(P);
        vec2 ux = dFdx(uv), uy = dFdy(uv);
        float det = ux.x * uy.y - uy.x * ux.y;
        if (abs(det) < 1e-20) return N;
        T = (px * uy.y - py * ux.y) / det;
        vec3 B = (py * ux.x - px * uy.x) / det;
        signB = sign(dot(cross(N, T), B));
    }
    T -= dot(N, T) * N;
    if (dot(T, T) < 1e-20 || signB == 0.0) return N;
    T = normalize(T);
    vec3 direction = rgb * 2.0 - 1.0;
    direction.xy *= scale;
    if (blender) direction.z = mix(1.0, direction.z, saturate(scale));
    if (invertGreen) direction.y = -direction.y;
    if (dot(direction, direction) < 1e-20) return N;
    return normalize(mat3(T, signB * cross(N, T), N) * direction);
}

vec3 normalMap(vec3 rgb, vec3 N, vec3 T, float strength) {
    vec3 nn = normalize(rgb * 2.0 - 1.0);
    vec3 B = cross(N, T);
    mat3 TBN = mat3(T, B, N);
    vec3 nt = TBN * nn;
    return normalize(mix(N, nt, strength));
}

// Perturb N by the screen-space gradient of a height field, as Blender's Bump node does. The sign
// of the determinant keeps the result independent of the screen's handedness.
vec3 bumpMap(float height, vec3 P, vec3 N, vec3 T, float strength, float distance) {
    N = normalize(N);
    vec3 dPdx = dFdx(P);
    vec3 dPdy = dFdy(P);
    vec3 Rx = cross(dPdy, N);
    vec3 Ry = cross(N, dPdx);
    float det = dot(dPdx, Rx);
    vec3 surfaceGradient = dFdx(height) * Rx + dFdy(height) * Ry;
    vec3 bumped = abs(det) * N - distance * sign(det) * surfaceGradient;
    if (dot(bumped, bumped) <= 0.0) return N;
    return normalize(mix(N, normalize(bumped), max(strength, 0.0)));
}

// Blend two shaded colors by coverage, as Blender's Mix Shader blends closures.
vec4 mixShader(vec4 a, vec4 b, float factor) {
    factor = clamp(factor, 0.0, 1.0);
    float alpha = mix(a.a, b.a, factor);
    vec3 color = mix(a.rgb * a.a, b.rgb * b.a, factor);
    return vec4(alpha > 0.0 ? color / alpha : vec3(0.0), alpha);
}
