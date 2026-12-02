import argparse
from pathlib import Path

from hotfish import canvas
from hotfish.direct import *
from hotfish.pyscene import *
import glm
from glm import vec3, mat4
from time import perf_counter

# Using PyGLM https://pypi.org/project/PyGLM/ for matrix transforms.
# You can use numpy instead (or anything that supports the buffer
# protocol), but be aware that hotfish expects matrices in column-
# major format.

TEAPOT_VERTEX_SHADER = """
#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 texCoord;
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
    fragTexCoord = texCoord;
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

class Uniforms:
    model = mat4(1)
    view = mat4(1)
    proj = mat4(1)
    viewInv = mat4(1)
    projInv = mat4(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw the rotating Hotfish teapot.")
    parser.add_argument("--canvas", action="store_true", help="Overlay the Canvas UI")
    args = parser.parse_args()
    assets = Path(__file__).resolve().parent
    scene = Scene()
    model = scene.loadWavefrontObj(assets / "teapot.obj")
    mesh = model["Teapot01"]
    if args.canvas:
        window = Window(title="Hotfish Python Canvas", width=960, height=540)
    else:
        window = Window(title="Hotfish Python teapot")
    texture = window.loadImageFromFile(assets / "dragon.png")
    dsb = window.addDescriptorSet()
    ubo = dsb.addUniform(Uniforms)
    dsb.addTexture(texture)
    ds = dsb.create()
    rp = window.addRenderPass(MultisampleLevel.X8)
    scene_pass = rp.addSubpass()
    plb = window.addPipeline()
    plb.vertexShader(TEAPOT_VERTEX_SHADER)
    plb.fragmentShader(TEAPOT_FRAG_SHADER)
    attributes = {attribute.name: attribute.type for attribute in mesh.vertexAttributes()}
    vertex_streams = []
    for location, name in enumerate(("position", "normal", "texcoord")):
        attribute = attributes[name]
        plb.addVertexBinding(location, attribute.type, [attribute.nelems])
        vertex_streams.append(mesh.getVertexStream(name))
    plb.addDescriptorSet(ds)
    teapotPipeline = plb.attach(scene_pass)
    plb = window.addPipeline()
    plb.vertexShader(FLOOR_VERTEX_SHADER)
    plb.fragmentShader(FLOOR_FRAG_SHADER)
    plb.addDescriptorSet(ds)
    floorPipeline = plb.attach(scene_pass)
    indices = mesh.getIndexStream()
    vertex_size = sum(stream.bytesRemaining() for stream in vertex_streams)
    buf = window.allocateBuffer(vertex_size + indices.bytesRemaining())
    offsets = []
    offset = 0
    for stream in vertex_streams:
        offsets.append(offset)
        offset += buf.setData(offset, stream)
    buf.setData(vertex_size, indices)

    ui = None
    if args.canvas:
        document = canvas.Canvas.load(assets / "canvas-ui.xml")
        ui = canvas.CanvasRenderer(document, window, scene_pass, rp.addSubpass(), rp.addSubpass())
        teapot = {
            "name": "Rotating Teapot",
            "price": [{"x": x, "y": y} for x, y in (
                (0, 287), (76, 266), (152, 294), (228, 218), (304, 239),
                (380, 151), (456, 180), (532, 93), (608, 42)
            )],
        }

        def rename():
            teapot["name"] = "Utah Teapot" if teapot["name"] == "Rotating Teapot" else "Rotating Teapot"

        bindings = canvas.PropertyBag(teapot=teapot).setEventHandler("renamePlanet", rename)
    
    viewA = glm.lookAt(vec3(5.0, -40.0, 25.0), vec3(0.0, 10.0, 0.0), vec3(0.0, 0.0, 1.0))
    viewB = glm.lookAt(vec3(-5.0, 10.0, 50.0), vec3(2.0, -5.0, 0.0), vec3(0.0, 0.0, 1.0))
    quatA = glm.quat_cast(viewA)
    quatB = glm.quat_cast(viewB)
    tranA = viewA[3]
    tranB = viewB[3]
    startTime = perf_counter()
    lastSize = Size2D()
    while not window.shouldClose():
        window.pollEvents()
        if window.size != lastSize:
            Uniforms.proj = glm.perspective(
                glm.radians(45.0),
                window.size.width / window.size.height,
                0.1, 1000.)
            Uniforms.proj[1,1] *= -1
            if ui:
                Uniforms.proj[2, 0] -= 0.41
            Uniforms.projInv = glm.inverse(Uniforms.proj)
            lastSize = window.size
        with DrawScope(window) as dc:
            if ui:
                ui.update(dc, bindings)
            time = perf_counter() - startTime
            u = glm.cos(2*glm.pi() * time / 60)
            u = 1 - u*u
            q = glm.slerp(quatA, quatB, u)
            t = glm.mix(tranA, tranB, u)
            Uniforms.view = glm.mat4_cast(q)
            Uniforms.view[3] = t
            Uniforms.viewInv = glm.inverse(Uniforms.view)
            Uniforms.model = glm.translate(
                glm.rotate(mat4(1), time*glm.radians(45.0), vec3(0, 0, 1)),
                vec3(0, 0, 7.875)
            )
            dc.setUniform(ds, ubo, Uniforms)
            dc.pipeline(floorPipeline)
            dc.descriptorSet(0, ds)
            dc.drawVertices(6)
            dc.pipeline(teapotPipeline)
            dc.descriptorSet(0, ds)
            for binding, offset in enumerate(offsets):
                dc.vertexBuffer(binding, buf, offset)
            dc.indexBuffer(buf, vertex_size, mesh.indexType())
            dc.drawIndices(mesh.indexCount)
            if ui:
                ui.draw(dc)
