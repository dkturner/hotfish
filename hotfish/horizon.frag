#version 450 core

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
} horz;

float avoidDivideByZero (float value) {
  float signValue = sign(value);
  return (1. * abs(sign(value))) / (value + (abs(sign(value)) - 1.));
}

void main() {
    float cos_zen = fragRay.z;
    float atmo_km = sqrt(40589641*cos_zen*cos_zen + 1284200) - 6371*cos_zen;
    float scatter_mix = 2 / (1 + exp(-atmo_km / 1200)) - 1;
    vec3 bluesky_clr = mix(vec3(0.2235, 0.5333, 0.9412), vec3(0.6627, 0.7843, 0.8431), scatter_mix);
    float ground_dist = (horz.floorAltitude - eyePosition.z) * avoidDivideByZero(fragRay.z);
    float fog_mix = 2 / (1 + exp(-ground_dist / 200 * horz.fog)) - 1;
    vec3 ground_clr = mix(vec3(0.9176, 0.8314, 0.5529), vec3(0.3451, 0.3647, 0.3804), fog_mix);
    float gs_mix = 1 / (1 + exp((-fragRay.z+0.02)*60));
    vec3 final_clr = mix(ground_clr, bluesky_clr, gs_mix);

    outColor = vec4(final_clr, 1);
    //outColor = vec4(-fragRay.z,0,fragRay.z,1);
}