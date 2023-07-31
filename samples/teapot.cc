#include <chrono>
#include <ctime>
#include <hotfish/hotfish.hpp>
#include <iostream>
#include <sstream>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

using namespace hotfish;

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 texCoord;
layout(location = 2) in vec3 normal;
layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
} ubo;
layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec2 fragTexCoord;

void main() {
    gl_Position = ubo.proj * ubo.view * ubo.model * vec4(position, 1);
    fragColor = normal;
    fragTexCoord = vec2(texCoord.x, texCoord.y);
}
)SHADER";

const char* fragmentShader = R"SHADER(
#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec2 fragTexCoord;
layout(binding = 1) uniform sampler2D texSampler;
layout(location = 0) out vec4 outColor;

void main() {
    //outColor = vec4(fragColor, 1.0);
    //outColor = vec4(fragTexCoord, 0.0, 1.0);
    outColor = texture(texSampler, fragTexCoord);
}
)SHADER";

struct SceneNodeDescriber {
    std::string visit(SceneNode* node) { return "(A SceneNode we don't care about)"; }

    std::string visit(Mesh* mesh) {
        std::ostringstream ss;
        ss << "A mesh with " << mesh->vertexCount() << " vertices";
        return ss.str();
    }
};

std::string describe(SceneNode* node) {
    SceneNodeDescriber visitor;
    return node->accept<std::string>(visitor);
}

struct Uniforms {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 proj;
};

// Helpful coordinate transforms. Note column-major format per GLSL.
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

int main() {
    auto scene = Scene::loadObj("teapot.obj");
    std::cout << "Loaded teapot.obj, which contains:" << std::endl;
    for (auto x : scene->nodes) {
        std::cout << " - " << x.first << ": " << describe(x.second) << std::endl;
    }

    auto app = Window::create(HOTFISH_WINDOW_ENABLE_VALIDATION);
    // The preferred approach is to create a SceneRenderer, but
    // here we show the underlying steps the SceneRenderer would
    // perform using the imperative API.
    auto teximg = app->loadImage("dragon.jpg");
    auto db = app->addDescriptorSet();
    auto ubo = db->addUniform<Uniforms>();
    auto tex = db->addTexture(teximg);
    auto ds = db->create();
    auto pb = app->addPipeline();
    try {
        pb->vertexShader(vertexShader);
        pb->fragmentShader(fragmentShader);
    }
    catch (hotfish::ShaderCompileError error) {
        std::cerr << error << std::endl;
        return EXIT_FAILURE; 
    }
    pb->addVertexBinding(DType::float32, {3, 3, 3});
    pb->addDescriptorSet(ds);
    auto pipeline = pb->attach(app.get());
    auto mesh = scene->nodes["Teapot01"].as<Mesh>();
    auto vertices = mesh->getVertexResource();
    auto indices = mesh->getIndexResource();
    int bufSize = vertices.size + indices.size;
    int indexDataOffset = vertices.size;
    auto buf = app->allocateBuffer(bufSize);
    buf->setData(vertices.data, vertices.data + vertices.size);
    buf->setData(indexDataOffset, indices.data, indices.data + indices.size);
    Uniforms mvp;
    mvp.view =
        glm::lookAt(glm::vec3(5.0f, -50.0f, 15.0f), glm::vec3(0.0f, 0.0f, 0.0f),
                    glm::vec3(0.0f, 0.0f, 1.0f));
    mvp.proj = OpenGLToVulkan * glm::perspective(
        glm::radians(45.0f),
        800 / (float)600, 0.1f, 1000.0f);
    auto startTime = std::chrono::high_resolution_clock::now();
    while (!app->shouldClose()) {
        app->pollEvents();
        DrawScope d(app.get());
        auto currentTime = std::chrono::high_resolution_clock::now();
        float time = std::chrono::duration<float, std::chrono::seconds::period>(
                         currentTime - startTime)
                         .count();
        mvp.model = glm::rotate(glm::mat4(1.0f), time * glm::radians(9.0f),
                                glm::vec3(0.0f, 0.0f, 1.0f));
        d->setUniform(ds, ubo, mvp);
        d->pipeline(pipeline);
        d->descriptorSet(0, ds);
        d->vertexBuffer(buf);
        d->indexBuffer(buf, indexDataOffset);
        d->drawIndices(mesh->indexCount());
    }
    return EXIT_SUCCESS;
}
