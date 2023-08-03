import numpy as np
from hotfish.direct import *
from glm import *

TEAPOT_VERTEX_SHADER = """
#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 texCoord;
layout(location = 2) in vec3 normal;
layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
} ubo;
layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec2 fragTexCoord;
layout(location = 2) out vec3 eyePosition;
layout(location = 3) out vec3 vertexPosition;

void main() {
    gl_Position = ubo.proj * ubo.view * ubo.model * vec4(position, 1);
    eyePosition = ubo.viewInv[3].xyz;
    vec4 normalWorldRay = ubo.model * vec4(normal, 0);
    fragNormal = vec3(normalWorldRay.x, normalWorldRay.y, normalWorldRay.z);
    vec4 vxWorldPos = ubo.model * vec4(position, 1);
    vertexPosition = vxWorldPos.xyz;
    fragTexCoord = vec2(texCoord.x, texCoord.y);
}
"""

TEAPOT_FRAG_SHADER = """
#version 450

layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec2 fragTexCoord;
layout(location = 2) in vec3 eyePosition;
layout(location = 3) in vec3 vertexPosition;
layout(binding = 1) uniform sampler2D texSampler;
layout(location = 0) out vec4 outColor;

const vec4 matWhiteTile = vec4(0.3, 0.4, 0.7, 7.0);
const vec4 matBlackTile = vec4(0.0, 0.1, 0.5, 5.0);

float phongShading(vec4 material, vec3 eyeDir, vec3 lightDir, vec3 normal) {
    vec3 refl = 2 * dot(normal, lightDir) * normal - lightDir;
    return material.x + material.y * dot(lightDir, normal) + material.z * pow(dot(refl, eyeDir), material.w);
}

// borrowed the PBR method from https://alextardif.com/PhysicallyBasedRendering.html

float fresnelReflectance(vec3 eyeDir, vec3 lightDir, float specular) {
    eyeDir = normalize(eyeDir);
    lightDir = normalize(lightDir);
    vec3 halfway = normalize(eyeDir + lightDir);
    return specular + (1.0 - specular) * pow(1.0 - dot(halfway, eyeDir), 5.0);
}

float SmithGGXGeometry(float roughness, float nDotL, float nDotV) {
    float r2 = roughness * roughness;
    float viewTerm = nDotV + sqrt((nDotV - nDotV*r2) * nDotV + r2);
    float lightTerm = nDotL + sqrt((nDotL - nDotL*r2) * nDotL + r2);
    return 1 / (viewTerm * lightTerm);
}

void main() {
    vec3 n = normalize(fragNormal);
    vec3 eyeDir = normalize(eyePosition - vertexPosition);
    float nDotV = dot(eyeDir, n);
    vec3 reflDir = 2 * nDotV * n - eyeDir;
    float s = -vertexPosition.z / reflDir.z;
    vec3 lightDir = vec3(0, 0, 1);
    float fresnel = fresnelReflectance(eyeDir, lightDir, 0.6);
    float geometry = SmithGGXGeometry(0.3, dot(n, lightDir), nDotV);
    float toplight = fresnel * geometry * 0.9;
    float reflectedComponent = 0;
    float directComponent = 0;
    if (reflDir.z < 0) {
        vec3 ground = vertexPosition + s * reflDir;
        int checker = (int(ground.x/5) ^ int(ground.y/5)) & 1;
        if (ground.x < 0)
            checker = 1 - checker;
        if (ground.y < 0)
            checker = 1 - checker;
        vec4 groundMaterial = checker > 0 ? matWhiteTile : matBlackTile;
        float lightIntensity = phongShading(groundMaterial, -reflDir, lightDir, vec3(0, 0, 1));
        float fresnel = fresnelReflectance(eyeDir, reflDir, 0.6);
        float geometry = SmithGGXGeometry(0.3, dot(n, reflDir), nDotV);
        reflectedComponent = fresnel * geometry * lightIntensity;
    } else {
        directComponent = toplight;
    }
    reflectedComponent += toplight * exp(-10*reflDir.z*reflDir.z);
    //float intensity = phongShading(vec4(0.5, directComponent, reflectedComponent, 5), eyeDir, lightDir, n);
    float intensity = 0.4 + directComponent + reflectedComponent;
    vec4 specular = 0.2 * vec4(vec3(pow(clamp(reflectedComponent, 0, 1), 3.2)), 1);
    outColor = vec4(vec3(intensity), 1) * (texture(texSampler, fragTexCoord) + specular);
    //outColor = vec4(n, 1.0);
    //outColor = vec4(fragTexCoord, 0.0, 1.0);
    //outColor = texture(texSampler, fragTexCoord);
}
"""

FLOOR_VERTEX_SHADER = """
#version 450

vec2 positions[6] = vec2[](
    vec2(-1, -1), vec2(-1,  1), vec2( 1,  1),
    vec2( 1,  1), vec2( 1, -1), vec2(-1, -1)
);
layout(location = 0) out vec2 position;

void main() {
    position = positions[gl_VertexIndex];
    gl_Position = vec4(position, 0.0, 1.0);
}
"""

FLOOR_FRAG_SHADER = """
#version 450

layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    mat4 viewInv;
    mat4 projInv;
} ubo;
layout(location = 0) in vec2 position;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 eyePosition = ubo.viewInv[3].xyz;
    vec4 unproject = ubo.viewInv * ubo.projInv * vec4(position, 1, 1);
    vec3 pixelPosition = unproject.xyz / unproject.w;
    vec3 eyeRay = normalize(pixelPosition - eyePosition);
    float s = -eyePosition.z / eyeRay.z;
    vec3 ground = eyePosition + s * eyeRay;
    int checker = (int(ground.x/5) ^ int(ground.y/5)) & 1;
    if (ground.x < 0)
        checker = 1 - checker;
    if (ground.y < 0)
        checker = 1 - checker;
    vec4 groundProj = ubo.proj * ubo.view * vec4(ground, 1);
    float depth = groundProj.z / groundProj.w;
    gl_FragDepth = depth;
    vec3 eyeDir = normalize(eyePosition - ground);
    float intensity = 1.8 * eyeDir.z * eyeDir.z;
    float c = intensity * checker;
    outColor = vec4(c, c, c, 1);
}
"""

if __name__ == "__main__":
    #w = Window(title="Hello, triangle!")
    m = lookAt(vec3(5,-40,15), vec3(0,5,5), vec3(0,0,1))
    m = np.array(m)
    print(m)
