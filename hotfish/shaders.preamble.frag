#version 450 core
#extension GL_EXT_nonuniform_qualifier : enable

#define M_PI 3.1415926535897932384626433832795

// Light types / flags
const uint LT_DIRECTIONAL = 0u;
const uint LT_POINT       = 1u;
const uint LT_SPOT        = 2u;

const uint LF_SHADOWS     = 1u << 0;
const uint LF_COOKIE      = 1u << 1;
// add more bits as needed

struct Light
{
    // 0: color & intensity
    vec3  color;          // linear RGB
    float intensity;      // luminous intensity scalar (unitless or photometric if you prefer)

    // 1: position or direction (in VIEW space)
    vec3  pv;             // for POINT/SPOT: position (view space), for DIRECTIONAL: direction (view space, normalized)
    float range;          // POINT/SPOT: max radius; DIRECTIONAL: unused (can be 0)

    // 2: spot parameters
    vec3  dv;             // SPOT: direction (view space, normalized); others: unused
    float cosOuter;       // SPOT: cos(outer angle); others: 1

    // 3: precomputed falloff helpers
    float cosInner;       // SPOT
    float invAngleScale;  // SPOT: 1/max(1e-4, cosInner - cosOuter)
    float invRange2;      // POINT/SPOT: 1 / max(1e-6, range*range)
    uint  type_flags;     // lower bits: type; higher bits: feature flags

    // 4: shadowing / indexing
    uint  shadowIndex;    // index into shadow maps array, or ~0u if none
    uint  cookieIndex;    // index into cookie textures, or ~0u if none
    uint  _pad0;          // pad to 16B
    uint  _pad1;
};

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
    float time;
} ubo;

layout(std430, set = 0, binding = 1) buffer LightBuffer {
    Light lights[];
};

layout(set = 0, binding = 2) uniform sampler2D samplers[];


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

// Lambert
vec3 diffuseLambert(vec3 albedo) { return albedo / M_PI; }

// Point/spot attenuation (soft polynomial falloff to 0 at range)
float attenPoint(float dist2, float invRange2)
{
    float x = saturate(1.0 - dist2 * invRange2);
    return x * x;
}

// Smooth spot factor (outer→inner)
float spotTerm(vec3 L, vec3 d, float cosInner, float cosOuter, float invAngleScale)
{
    float cd = dot(normalize(-L), normalize(d));  // cos(theta)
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
    L.shadowIndex  = 0u;
    L.cookieIndex  = 0u;
    L._pad0        = 0u;
    L._pad1        = 0u;

    return L;
}

// Based on glTF reference implementation
vec3 pbrLightBRDF(
    in Light Lgt,
    vec3 P, vec3 N, vec3 V,
    vec3 baseColor, float metalness, float roughness, float ior
) {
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
        L   = normalize(-Lgt.pv); // pv holds dir (to light) for directional
        NoL = max(dot(N, L), 0.0);
        Li  = Lgt.intensity;
        if (NoL <= 0.0) return vec3(0.0);
    } else {
        vec3 toLight = (Lgt.pv - P); // pv is position for point/spot
        float d2     = dot(toLight, toLight);
        if (d2 <= 1e-8) return vec3(0.0);
        L            = toLight * inversesqrt(d2);
        NoL          = max(dot(N, L), 0.0);
        if (NoL <= 0.0) return vec3(0.0);
        float att    = attenPoint(d2, Lgt.invRange2);
        if (att <= 0.0) return vec3(0.0);
        float cone   = (type == LT_SPOT) ? spotTerm(toLight, Lgt.dv, Lgt.cosInner, Lgt.cosOuter, Lgt.invAngleScale) : 1.0;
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
    return (diffuse + specular) * (Lgt.color * (Li * NoL));
}

// ---------- Final PBR entry point ----------
// P: vertex position, in view space
// N: shading normal, normalized
// V: view direction (from surface to camera), normalized
// baseColor: linear RGB base color (gltf baseColor)
// metalness: [0,1], roughness: [0,1]
// ior: index of refraction (use ~1.5 for plastics; ~2+ for some dielectrics); metals ignore via metalness
// alpha: final opacity
vec4 pbr(vec3 P, vec3 N, vec3 V, vec3 baseColor, float metalness, float roughness, float ior, float alpha)
{
    // Safety normalize
    N = normalize(N);

    vec3 C = vec3(0.0);
    if (lights.length() == 0) {
        Light Lgt = makeDefaultLight();
        C += pbrLightBRDF(Lgt, P, N, V, baseColor, metalness, roughness, ior);
    } else {
        for (int i = 0; i < lights.length(); ++i) {
            C += pbrLightBRDF(lights[i], P, N, V, baseColor, metalness, roughness, ior);
        }
    }

    // float f0d = pow((ior - 1.0) / (ior + 1.0), 2.0);
    // vec3  F0  = mix(vec3(f0d), baseColor, metalness);
    // C += diffuseAnalytic(N, baseColor, metalness);
    // C += specularAnalytic(P, N, V, F0, roughness);

    // You can add IBL here (diffuse irradiance + specular prefilter + BRDF LUT)
    // C += iblDiffuse(N)  * (baseColor * (1.0 - metalness));
    // C += iblSpecular(...) based on roughness & F0

    return vec4(saturate(C), alpha);
}
