#version 450 core

#define M_PI 3.1415926535897932384626433832795

layout(location = 0) in vec3 fragRay;
layout(location = 1) in vec3 eyePosition;
layout(location = 2) in vec3 sunPosition;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
    float time;
} ubo;

layout(set = 0, binding = 1) uniform HorizonUbo {
    float floorAltitude;
    float fog;
    float humidity;
    float timeOfDay;
    int floorPattern;
} horz;

float avoidDivideByZero (float value) {
  float signValue = sign(value);
  return (1. * abs(sign(value))) / (value + (abs(sign(value)) - 1.));
}

vec3 pbr(vec3 V, vec3 N, vec3 L, vec3 baseColor, vec3 diffuseColor, vec3 specularColor, float roughness, float metalness) {
    vec3 H = normalize(L + V);
    float NoV = dot(N, V);
    float NoL = dot(N, L);
    float NoH = dot(N, H);
    float HoV = dot(V, H);
    float HoL = dot(H, L);
    float chi = step(0, NoH) * step(0, HoV) * step(0, HoL);

    float r2 = roughness * roughness;
    float Gv = NoV + sqrt((NoV - NoV*r2) * NoV + r2);
    float Gl = NoL + sqrt((NoL - NoL*r2) * NoL + r2);
    float dd = NoH*NoH * (r2 - 1) + 1;
    float D = r2 * NoH * avoidDivideByZero(M_PI * dd * dd);
    float GGX = chi * D * avoidDivideByZero(Gv * Gl);

    const vec3 black = vec3(0);
    const vec3 dial = vec3(0.04);
    vec3 c_diff = mix(baseColor.rgb, black, metalness);
    vec3 f0 = mix(dial, baseColor.rgb, metalness);
    vec3 F = f0 + (1 - f0) * pow(1 - abs(HoV), 5);
    vec3 f_diffuse = diffuseColor * (1 - F) / M_PI * c_diff;
    vec3 f_specular = specularColor * F * GGX;
    return f_diffuse + f_specular;
}

void main() {
    vec3 light_dir = vec3(-0.13,0.55,0.825); // TODO
    float cos_zen = fragRay.z;
    float atmo_km = sqrt(40589641*cos_zen*cos_zen + 1284200) - 6371*cos_zen;
    float scatter_mix = 2 / (1 + exp(-atmo_km / 1200)) - 1;
    vec3 bluesky_clr = mix(vec3(0.2235, 0.5333, 0.9412), vec3(0.6627, 0.7843, 0.8431), scatter_mix);
    float ground_dist = (horz.floorAltitude - eyePosition.z) * avoidDivideByZero(fragRay.z);
    float fog_mix = 2 / (1 + exp(-ground_dist / 200 * horz.fog)) - 1;
    vec3 ground = eyePosition + ground_dist * fragRay;
    vec3 ground_clr;
    if (horz.floorPattern == 1) {
        int checker = (int(ground.x) ^ int(ground.y)) & 1;
        if (ground.x < 0)
            checker = 1 - checker;
        if (ground.y < 0)
            checker = 1 - checker;
        vec3 baseColor = checker > 0 ? vec3(1) : vec3(0);
        ground_clr = pbr(-fragRay, vec3(0,0,1), light_dir, baseColor, vec3(1), vec3(1), 0.1, 0.05);
        float haze_mix = (1 / (1 + exp(10 - ground_dist / 5)) ) * step(0, -sign(fragRay.z)) + step(0, sign(fragRay.z));
        ground_clr = mix(ground_clr, vec3(0.5), haze_mix);
    } else {
        ground_clr = mix(vec3(0.9176, 0.8314, 0.5529), vec3(0.3451, 0.3647, 0.3804), fog_mix);
    }
    float gs_mix = 1 / (1 + exp((-fragRay.z+0.02)*60));
    vec3 final_clr = mix(ground_clr, bluesky_clr, gs_mix);

    outColor = vec4(final_clr, 1);
    //outColor = vec4(-fragRay.z,0,fragRay.z,1);

    if (fragRay.z < -0.01) {
        vec4 groundProj = ubo.proj * ubo.view * vec4(ground, 1);
        float depth = groundProj.z / groundProj.w;
        gl_FragDepth = depth;
    } else {
        gl_FragDepth = 0.9999;
    }
}