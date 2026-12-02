#include <chrono>
#include <ctime>
#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#ifdef HOTFISH_CANVAS_SAMPLE
#include <hotfish/canvas.hpp>
#endif
#include <iostream>
#include <sstream>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

using namespace hotfish;
using namespace hotfish::scene;

const char* vertexShaderCode = R"SHADER(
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
    fragTexCoord = vec2(texCoord.x, texCoord.y);
}
)SHADER";

const char* fragmentShaderCode = R"SHADER(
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
)SHADER";

const char* floorVtxShader = R"SHADER(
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
)SHADER";

const char* floorFragShader = R"SHADER(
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
)SHADER";

struct Uniforms {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewInv;
    glm::mat4 projInv;
};

// Helpful coordinate transforms. Note column-major format per GLSL.
// The Python matrix library implementation does things the Vulkan way.
static const glm::mat4 BlenderToOpenGL(
    1.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f,-1.0f, 0.0f,
    0.0f, 1.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1.0f
);
static const glm::mat4 OpenGLToVulkan(
    1.0f, 0.0f, 0.0f, 0.0f,
    0.0f,-1.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 1.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1.0f
);

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifdef HOTFISH_CANVAS_SAMPLE
    using namespace hotfish::canvas;
    auto canvas = Canvas::load("canvas-ui.xml");
    if (argc == 2 && std::string_view(argv[1]) == "--bindings") {
        constexpr const char* types[] = {"text", "number", "list", "event"};
        for (const auto& binding : canvas->bindingRequirements())
            std::cout << types[static_cast<unsigned>(binding.type)] << " " << binding.path
                      << " (" << binding.source.file.string() << ":" << binding.source.line << ")\n";
        return EXIT_SUCCESS;
    }
    auto app = Window::create(validationEnabled, "Hotfish Canvas UI", 960, 540);
#else
    auto app = Window::create(validationEnabled);
#endif
    auto scene = std::make_unique<Scene>();
    auto model = scene->loadWavefrontObj("teapot.obj");

    // The preferred approach is to create a RenderGraph from a Scene, but
    // here we show roughly the underlying steps the RenderGraph would perform
    // using the imperative API.
    auto teximg = app->loadImageFromFile("dragon.png");
    auto db = app->addDescriptorSet();
    auto ubo = db->addUniform<Uniforms>();
    auto tex = db->addTexture(teximg);
    auto ds = db->create();

    auto renderPass = app->addRenderPass(hotfish::MSAA_8X);
    auto pb = app->addPipeline();
    try {
        pb->vertexShader(vertexShaderCode);
        pb->fragmentShader(fragmentShaderCode);
    } catch (hotfish::ShaderCompileError error) {
        std::cerr << error.what() << std::endl;
        return EXIT_FAILURE;
    }
    // Three separate bindings. We could alternatively have packed the
    // vertex attributes together, but by default the .obj loader will 
    // keep them separate to better support generic shaders, and we don't
    // want to repack them.
    pb->addVertexBinding(0, DType::float32, {3}); // vertex
    pb->addVertexBinding(1, DType::float32, {3}); // normal
    pb->addVertexBinding(2, DType::float32, {2}); // texture
    pb->addDescriptorSet(ds);
    auto teapotPipeline = pb->attach(renderPass);

    pb = app->addPipeline();
    try {
        pb->vertexShader(floorVtxShader);
        pb->fragmentShader(floorFragShader);
    } catch (hotfish::ShaderCompileError error) {
        std::cerr << error.what() << std::endl;
        return EXIT_FAILURE;
    }
    pb->addDescriptorSet(ds);
    auto floorPipeline = pb->attach(renderPass);

#ifdef HOTFISH_CANVAS_SAMPLE
    auto layer = renderPass->addSubpass();
    auto composite = renderPass->addSubpass();
    CanvasRenderer ui(*canvas, *app, *renderPass->getSubpass(0), *layer, *composite,
                      "fonts/OpenSans-Regular.png", "fonts/OpenSans-Regular.json");

    std::vector<PropertyBag> prices;
    for (auto point : {std::pair{0, 287}, {76, 266}, {152, 294}, {228, 218}, {304, 239},
                       {380, 151}, {456, 180}, {532, 93}, {608, 42}})
        prices.push_back(PropertyBag{}.set("x", point.first).set("y", point.second));
    PropertyBag bindings;
    auto setName = [&](std::string_view name) {
        bindings.set("teapot", PropertyBag{}.set("name", name).set("price", prices));
    };
    setName("Rotating Teapot");
    bool renamed = false;
    bindings.setEventHandler("renamePlanet", [&] {
        renamed = !renamed;
        setName(renamed ? "Utah Teapot" : "Rotating Teapot");
    });
#endif

    auto mesh = model->find<Mesh>("Teapot01");
    std::size_t bufSize = 0;
    std::vector<std::unique_ptr<DataStream>> streams;
    std::vector<BufferRegion> vertexRegions;
    for (auto& v : mesh->vertexAttributes()) {
        auto size = streams.emplace_back(mesh->getVertexStream(v.name))->bytesRemaining();
        auto& vr = vertexRegions.emplace_back();
        vr.byteOffset = bufSize;
        vr.byteSize = size;
        bufSize += size;
    }
    std::size_t indexDataOffset = bufSize;
    bufSize += streams.emplace_back(mesh->getIndexStream())->bytesRemaining();
    auto buf = app->allocateBuffer(bufSize);
    buf->setData(streams.begin(), streams.end());
    for (auto& r : vertexRegions) r.buffer = buf;

    Uniforms mvp;
    glm::mat4 viewA =
        glm::lookAt(glm::vec3(5.0f, -40.0f, 25.0f),
                    glm::vec3(0.0f, 10.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    glm::mat4 viewB =
        glm::lookAt(glm::vec3(-5.0f, 10.0f, 50.0f),
                    glm::vec3(2.0f, -5.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    glm::quat quatA = glm::quat_cast(viewA);
    glm::quat quatB = glm::quat_cast(viewB);
    glm::vec4 tranA = viewA[3];
    glm::vec4 tranB = viewB[3];

    auto startTime = std::chrono::high_resolution_clock::now();
    Size2D lastWindowSize { 0, 0 };
    while (!app->shouldClose()) {
        app->pollEvents();
        auto windowSize = app->windowSize();
        if (windowSize != lastWindowSize) {
            mvp.proj = OpenGLToVulkan *
                glm::perspective(
                    glm::radians(45.0f),
                    windowSize.width / (float)windowSize.height,
                    0.1f, 1000.0f);
#ifdef HOTFISH_CANVAS_SAMPLE
            // Frame the rotating model in the space beside the chart.
            mvp.proj[2][0] -= 0.41f;
#endif
            mvp.projInv = glm::inverse(mvp.proj);
            lastWindowSize = windowSize;
        }
        DrawScope d(app.get());
#ifdef HOTFISH_CANVAS_SAMPLE
        auto& frame = *static_cast<DrawContext*>(d);
        ui.update(frame, bindings);
#endif
        auto currentTime = std::chrono::high_resolution_clock::now();
        float time = std::chrono::duration<float, std::chrono::seconds::period>(
                         currentTime - startTime)
                         .count();
        float u = glm::cos(2*glm::pi<float>() * time / 60);
        u = 1 - u*u;
        auto q = glm::slerp(quatA, quatB, u);
        auto t = glm::mix(tranA, tranB, u);
        mvp.view = glm::mat4_cast(q);
        mvp.view[3] = t;
        mvp.viewInv = glm::inverse(mvp.view);
        mvp.model = glm::translate(
            glm::rotate(glm::mat4(1.0f), time * glm::radians(45.0f),
                        glm::vec3(0.0f, 0.0f, 1.0f)),
            glm::vec3(0.0f, 0.0f, 7.875f));
        d->setUniform(ds, ubo, mvp);
        d->pipeline(floorPipeline);
        d->descriptorSet(0, ds);
        d->drawVertices(6);
        d->pipeline(teapotPipeline);
        d->descriptorSet(0, ds);
        d->vertexBuffers(0, vertexRegions.data(), vertexRegions.size());
        d->indexBuffer(buf, indexDataOffset);
        d->drawIndices(mesh->indexCount());
#ifdef HOTFISH_CANVAS_SAMPLE
        ui.draw(frame);
#endif
    }
    return EXIT_SUCCESS;
}
