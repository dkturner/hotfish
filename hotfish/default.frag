#version 450 core
// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#extension GL_EXT_nonuniform_qualifier : enable

#define M_PI 3.1415926535897932384626433832795

// Specular blur quality (small, because it's analytic and per-fragment)
#ifndef SPEC_IBL_SAMPLES
#define SPEC_IBL_SAMPLES 8
#endif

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
    uint  _pad1;          // pad to 16B
};

// Matches defaultTechniqueParameters() in rendergraph.hpp.
struct Material {
    vec4 baseColor;
    float roughness;
    float metallic;
    int baseColorTexture;
    int metallicRoughnessTexture;
};


layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec2 fragTexCoord;
layout(location = 2) in vec3 eyePosition;
layout(location = 3) in vec3 vertexPosition;
//layout(location = 4) in vec4 plotWeight;


layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
    float time;
} ubo;

layout(set = 0, binding = 1, std430) readonly buffer LightBuffer {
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

layout(set = 1, binding = 0, std430) readonly buffer Materials {
    Material mat[];
} ma;

layout(push_constant) uniform PER_OBJECT {
    mat4 model;
    mat4 modelInv;
    int materialIndex;
    int textureIndex;
    int jointTableIndex;
} pc;

layout(location = 0) out vec4 outColor;
#ifdef HOTFISH_GBUFFER
layout(location = 1) out vec4 gbufferNormal;
layout(location = 2) out vec4 gbufferPosition;
layout(location = 3) out vec4 gbufferEmission;
#endif

const vec3  uEnvSkyZenith   = vec3(0.50, 0.65, 1.00); // top of sky
const vec3  uEnvSkyHorizon  = vec3(0.85, 0.90, 1.00); // horizon tint
const float uEnvSkyExp      = 1.5;  // curvature of the sky gradient (1 = linear)

const vec3  uGroundA        = vec3(0.90); // white tile
const vec3  uGroundB        = vec3(0.05); // black tile
const float uCheckerScale   = 0.5;  // tiles per view-space unit (x/z)

const vec3  uAmbientBoost   = vec3(0.0); // optional constant lift

const vec3  uUpWS           = vec3(0.0, 0.0, 1.0);
const float uGroundZ        = -10.0;

const float uGravelScale     = 2.0;      // pebbles per world unit (bigger -> smaller stones)
const float uGravelJitter    = 0.8;      // 0..1: feature point jitter
const vec3  uPebbleHueA      = vec3(0.65, 0.62, 0.58); // light stone
const vec3  uPebbleHueB      = vec3(0.40, 0.39, 0.37); // dark stone
const vec3  uDirtColor       = vec3(0.18, 0.16, 0.15); // filler in joints
const float uJointWidth      = 0.15;     // thickness of dark joints (0..~0.3)
const float uJointContrast   = 0.9;      // how dark joints get (0..1)
const float uPebbleSatVar    = 0.15;     // per-pebble saturation/brightness variation
const float uSpeckleStrength = 0.06;     // sub-grain noise on stones
const float uAOAmount        = 0.25;     // soft micro-occlusion near joints
const float uSeed            = 37.0;     // random seed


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

// Procedural sky radiance for a direction (world space, Z=up)
vec3 envSky(vec3 dir){
    float t = pow(saturate(dot(dir, uUpWS) * 0.5 + 0.5), uEnvSkyExp); // map [-1,1]→[0,1] with curve
    return lerp(uEnvSkyHorizon, uEnvSkyZenith, t);
}

// Ray/plane hit with ground plane Z = uGroundZ (world space). Returns t, or -1 if no hit.
float rayPlaneHit(vec3 ro, vec3 rd){
    // Require ray going *down* toward the ground: dot(up, rd) must be negative
    float denom = dot(uUpWS, rd);
    if (denom >= -1e-6) return -1.0;

    float num = uGroundZ - dot(uUpWS, ro);
    float t = num / denom;
    return (t > 0.0) ? t : -1.0;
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
vec3 worleyF1F2(vec2 p, float jitter, out vec2 cid)
{
    vec2 ip = floor(p);
    vec2 fp = fract(p);
    float F1 = 1e9, F2 = 1e9; vec2 bestId = vec2(0.0);
    for(int j=-1;j<=1;++j){
        for(int i=-1;i<=1;++i){
            vec2 g = vec2(i,j);
            vec2 id = ip + g;
            vec2 rn = hash22(id + uSeed);
            vec2 off = g + (rn - 0.5) * jitter + 0.5;
            float d = length(fp - off);
            if(d < F1){ F2 = F1; F1 = d; bestId = id; }
            else if(d < F2){ F2 = d; }
        }
    }
    cid = bestId;
    return vec3(F1, F2, 0.0);
}

vec3 pebbleColor(vec2 cellId)
{
    float r  = hash21(cellId + 13.1);
    float t  = hash21(cellId + 7.7);
    vec3  c  = lerp(uPebbleHueA, uPebbleHueB, r);
    // Jitter saturation & brightness slightly
    float satJ = 1.0 - uPebbleSatVar*0.5 + uPebbleSatVar*hash21(cellId + 2.3);
    float briJ = 1.0 - uPebbleSatVar*0.5 + uPebbleSatVar*hash21(cellId + 5.9);
    // Convert to simple “HSV-ish” tweak (approx):
    float l = dot(c, vec3(0.299,0.587,0.114));
    vec3  u = c - l;             // chroma-ish
    c = l*briJ + u*satJ;
    return saturate(c);
}

// Checkerboard color at ground hit point
vec3 groundChecker(vec3 hit){
    // Build a stable basis on the ground plane
    vec3 n = normalize(uUpWS);
    vec3 s = normalize(abs(n.y) > 0.9 ? vec3(1,0,0) : cross(n, vec3(0,1,0)));
    vec3 t = cross(n, s);

    float u = dot(hit, s) * uCheckerScale;
    float v = dot(hit, t) * uCheckerScale;
    float c = mod(floor(u) + floor(v), 2.0);
    return mix(uGroundA, uGroundB, c);
}

vec3 groundGravel(vec3 hit) {
    vec3 n = normalize(uUpWS);
    vec3 s = normalize(abs(n.y) > 0.9 ? vec3(1,0,0) : cross(n, vec3(0,1,0)));
    vec3 t = cross(n, s);

    float u = dot(hit, s) * uCheckerScale;
    float v = dot(hit, t) * uCheckerScale;
    vec2 uv = vec2(u, v);

    vec2 cellId;
    vec3 ff = worleyF1F2(uv, uGravelJitter, cellId);
    float F1 = ff.x, F2 = ff.y;

    // Per-pebble albedo
    vec3 base = pebbleColor(cellId);

    // Dark joints between pebbles: use gap = F2 - F1 (bigger near edges)
    float gap = F2 - F1;
    float joints = 1.0 - smoothstep(0.0, uJointWidth, gap); // 1 at joints, 0 in centers
    vec3 jointCol = mix(base, uDirtColor, uJointContrast);
    vec3 col = mix(base, jointCol, joints);

    // Add tiny speckles (mineral flecks), masked so joints don’t shimmer
    float sp = hash21(floor(uv*3.0) + 19.3);           // coarse pattern cell
    float sp2= hash21(uv*17.0 + 11.1);                 // finer jitter
    float speck = smoothstep(0.95, 1.0, sp2) * (1.0 - joints);
    col += (speck - 0.02) * uSpeckleStrength * (0.5 + 0.5*sp);

    // Soft micro-occlusion toward joints to give depth
    float ao = 1.0 - uAOAmount * smoothstep(0.0, uJointWidth*0.75, gap);
    col *= ao;

    // Subtle curvature darkening toward pebble edges
    float edge = smoothstep(0.0, 0.35, F1);
    col *= (0.9 + 0.1*edge);

    // Gentle overall contrast
    col = mix(col*0.95, col, 0.5 + 0.5*saturate(1.0 - uJointContrast));

    return saturate(col);
}

// Sample analytic environment radiance along direction 'rd' from origin 'ro'
vec3 envRadiance(vec3 ro, vec3 rd){
    float t = rayPlaneHit(ro, rd);
    if (t > 0.0){
        return groundGravel(ro + t * rd);
        vec3 hit = ro + rd * t;

        // Build an orthonormal frame on the plane to get (u,v) for the checker
        vec3 n  = normalize(uUpWS);
        vec3 s  = normalize(abs(n.y) > 0.9 ? vec3(1,0,0) : cross(n, vec3(0,1,0)));
        vec3 t2 = cross(n, s);

        float u = dot(hit, s) * uCheckerScale;
        float v = dot(hit, t2) * uCheckerScale;
        float c = mod(floor(u) + floor(v), 2.0);
        return mix(uGroundA, uGroundB, c);
    }
    // Sky stays: use dir’s cosine to up vector, not fixed .z
    float upDot = dot(normalize(uUpWS), rd);
    float k = pow(clamp(upDot * 0.5 + 0.5, 0.0, 1.0), uEnvSkyExp);
    return mix(uEnvSkyHorizon, uEnvSkyZenith, k);
}

// Cheap diffuse IBL from two lobes (sky vs ground), fully analytic
vec3 diffuseAnalytic(vec3 N, vec3 baseColor, float metalness){
    // Lambert irradiance ≈ weighted by normal's up/down
    float up  = saturate(dot(N, uUpWS));
    float dn  = saturate(-dot(N, uUpWS));

    // Average colors for sky/ground lobes (sky uses horizon/zenith mix near normal)
    vec3 skyAvg    = 0.5 * (uEnvSkyZenith + uEnvSkyHorizon);
    vec3 groundAvg = 0.5 * (uGroundA + uGroundB);

    vec3 kd = (1.0 - metalness) * baseColor; // metals carry almost no diffuse
    // Lambert: divide by PI at the BRDF; approximate irradiance weighting with up/dn
    vec3 diffuse = kd * ( (skyAvg * up) + (groundAvg * dn) ) / M_PI;

    return diffuse;
}

// Glossy reflection via tiny GGX VNDF sampling around the reflection direction.
// Fully analytic env queries; no cubemap needed.
vec3 specularAnalytic(vec3 P, vec3 N, vec3 V, vec3 F0, float roughness) {
    float r = clamp(roughness, 0.0, 1.0);
    float a = max(0.001, r*r);

    // Mirror reflection center
    vec3 R = reflect(-V, N);

    // If very smooth, just sample the single mirror ray
    if (true || r < 0.02){
        vec3 c = envRadiance(P, R);
        // Use Schlick at grazing; cheap split-sum-ish
        float NoV = saturate(dot(N, V));
        vec3  Fv  = F_Schlick(F0, NoV);
        return c * Fv;
    }

    // Otherwise blur by sampling the GGX lobe (VNDF sampling)
    vec3 sum = vec3(0.0);
    float NoV = saturate(dot(N, V));

    for (uint i=0u; i<uint(SPEC_IBL_SAMPLES); ++i){
        vec2 Xi = hammersley(i, uint(SPEC_IBL_SAMPLES));
        // Sample microfacet normal in the *visible* distribution
        vec3 H = sampleGGXVNDF(V, a, Xi);
        vec3 L = reflect(-V, H);
        float NoL = dot(N, L);
        if (NoL > 0.0){
            // Simple Fresnel weight towards grazing; we skip G/D and pdf since we're doing a small blur approximation
            float VoH = saturate(dot(V, H));
            vec3  F   = F_Schlick(F0, VoH);
            sum += envRadiance(P, L) * F * NoL; // bias towards stronger contributors
        }
    }
    sum /= float(SPEC_IBL_SAMPLES);

    // Energy tame as roughness rises (keeps brightness reasonable without a LUT)
    float energy = 1.0 - 0.28 * r; // small heuristic
    return sum * energy;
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
    L._pad1        = 0u;

    return L;
}

// Based on glTF reference implementation
// HOTFISH_SHADOW_VISIBILITY
vec3 pbrLightBRDF(
    in Light Lgt,
    vec3 P, vec3 N, vec3 V,
    vec3 baseColor, float metalness, float roughness, float ior
) {
    if (Lgt.intensity <= 0.0) return vec3(0.0);
    // Dielectric F0 from IOR; mix with baseColor for metals
    float  f0_dielectric = pow((ior - 1.0) / (ior + 1.0), 2.0);
    vec3   F0            = mix(vec3(f0_dielectric), baseColor, metalness);

    // Clamp roughness and use alpha for GGX
    float  r   = clamp(roughness, 0.04, 1.0);
    float  a   = r * r;

    // Light vector + attenuation
    vec3  L;
    float Li = 1.0; // intensity & attenuation combined
    float NoL;

    uint type = (Lgt.type_flags & 3u);
    if (type == LT_DIRECTIONAL) {
        L   = -Lgt.pv;
        NoL = max(dot(N, L), 0.0);
        Li  = Lgt.intensity;
        if (NoL <= 0.0) return vec3(0.0);
    } else {
        vec3 toLight = (Lgt.pv - P); // pv is position for point/spot/area
        float d2     = dot(toLight, toLight);
        if (d2 <= 1e-8) return vec3(0.0);
        L            = toLight * inversesqrt(d2);
        NoL          = max(dot(N, L), 0.0);
        if (NoL <= 0.0) return vec3(0.0);
        float att    = (type == LT_AREA) ? attenArea(d2, dot(-toLight, Lgt.dv), NoL, Lgt.invRange2, Lgt.radius2)
                                         : attenPoint(d2, Lgt.invRange2, Lgt.radius2);
        if (att <= 0.0) return vec3(0.0);
        float cone   = (type == LT_SPOT) ? spotTerm(L, Lgt.dv, Lgt.cosOuter, Lgt.invAngleScale) : 1.0;
        Li           = Lgt.intensity * att * cone;
    }

    vec3  H   = normalize(V + L);
    float NoV = max(dot(N, V), 0.0);
    float NoH = max(dot(N, H), 0.0);
    float VoH = max(dot(V, H), 0.0);

    // Specular GGX
    float  D  = D_GGX(NoH, a);
    float  Vis= V_SmithGGXCorrelated(NoV, NoL, a);
    vec3   F  = F_Schlick(F0, VoH);

    // Optional energy compensation (uncomment to use)
//  vec3   Fcomp = F_energyComp(F0, r);
//  vec3   Fr    = F * Fcomp;

    vec3   Fr  = F; // plain Schlick

    vec3   specular = (D * Vis) * Fr;

    // Diffuse (metalness dims it; also dim by (1 - average Fresnel) to conserve energy)
    float  oneMinusMetal = 1.0 - metalness;
    vec3   kd            = (vec3(1.0) - Fr) * oneMinusMetal;
    vec3   diffuse       = diffuseLambert(baseColor) * kd;

    // Light contribution
    #ifdef HOTFISH_SHADOW_BASE
    Li *= shadowVisibility(Lgt, P, NoL);
#endif
    return (diffuse + specular) * (Lgt.color * (Li * NoL));
}

// ---------- Final PBR entry point ----------
// P: vertex position, in world space
// N: shading normal, normalized
// V: view direction (from surface to camera), normalized
// baseColor: linear RGB base color (gltf baseColor)
// metalness: [0,1], roughness: [0,1]
// ior: index of refraction (use ~1.5 for plastics; ~2+ for some dielectrics); metals ignore via metalness
// alpha: final opacity
vec4 pbr(vec3 P, vec3 N, vec3 V, vec3 baseColor, float metalness, float roughness, float ior, float alpha)
{
#ifdef HOTFISH_GBUFFER
    gbufferNormal = vec4(normalize(N), roughness);
    gbufferPosition = vec4(P, 1.0 + metalness);
    gbufferEmission = vec4(vec3(0.0), ior);
    return vec4(baseColor, alpha);
#else
    // Safety normalize
    N = normalize(N);

    vec3 C = vec3(0.0);
    if (lights.length() == 0) {
        // A scene without lights gets a built-in sun and sky. A scene with lights gets only its own.
        Light Lgt = makeDefaultLight();
        C += pbrLightBRDF(Lgt, P, N, V, baseColor, metalness, roughness, ior);
        float f0d = pow((ior - 1.0) / (ior + 1.0), 2.0);
        vec3  F0  = mix(vec3(f0d), baseColor, metalness);
        C += diffuseAnalytic(N, baseColor, metalness);
        C += specularAnalytic(P, N, V, F0, roughness);
    } else {
        for (int i = 0; i < lights.length(); ++i) {
            C += pbrLightBRDF(lights[i], P, N, V, baseColor, metalness, roughness, ior);
        }
    }
    // You can add IBL here (diffuse irradiance + specular prefilter + BRDF LUT)
    // C += iblDiffuse(N)  * (baseColor * (1.0 - metalness));
    // C += iblSpecular(...) based on roughness & F0

    // Light brighter than 1 survives in a float target, for a view transform to map.
    return vec4(max(C, 0.0), alpha);
#endif
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(eyePosition - vertexPosition);
    int mi = pc.materialIndex;
    float roughness = ma.mat[mi].roughness;
    float metalness = ma.mat[mi].metallic;
    float ior = 1.5;
    float alpha = 1;
    if (ma.mat[mi].metallicRoughnessTexture >= 0) {
        vec4 mrn = sampleSceneTexture(ma.mat[mi].metallicRoughnessTexture, fragTexCoord);
        roughness *= mrn.g;
        metalness *= mrn.b;
    }
    vec3 baseColor = ma.mat[mi].baseColor.xyz;
    if (ma.mat[mi].baseColorTexture >= 0) {
        baseColor = sampleSceneTexture(ma.mat[mi].baseColorTexture, fragTexCoord).xyz;
    }
    else if(pc.textureIndex >= 0) {
        vec4 tex = sampleSceneTexture(pc.textureIndex, fragTexCoord);
        baseColor *= tex.xyz;
        alpha = tex.a;
    }
    outColor = pbr(vertexPosition, N, V, baseColor, metalness, roughness, ior, alpha);
}
