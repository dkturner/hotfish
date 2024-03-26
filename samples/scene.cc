#include <chrono>
#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#include <typeinfo>
#include <iostream>
#include <iomanip>
#include <list>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

using namespace hotfish;

const char* vertexShaderCode = R"SHADER(
#version 450

layout(location = 0) in vec3 position;
layout(binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 projView;
} ubo;
layout(push_constant) uniform PushConstants {
    mat4 model;
} pc;

layout(location = 0) out vec3 fragColor;

void main() {
    gl_Position = ubo.projView * pc.model * vec4(position, 1);
    fragColor = position;
}
)SHADER";

const char* fragmentShaderCode = R"SHADER(
#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 0) out vec4 outColor;

void main() {
    outColor = vec4(fragColor, .25);
}
)SHADER";

struct Uniforms {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 projView;
};

struct PushConstants {
    glm::mat4 model;
};

float test[4][4] = { {3,0,0,0}, {0,2,0,0}, {0,0,2,0}, {0,0,0,1}};

struct DrawListBuilder {
    Window* window;
    std::list<std::function<void (DrawScope&)>> drawList;

    DrawListBuilder(Window* window) {
        this->window = window;
    }

    void visit(SceneNode* node) {
    }

    void visit(Mesh* mesh) {
        auto vertices = mesh->getVertexResource(0);
        auto indices = mesh->getIndexResource();
        int bufSize = vertices.size + indices.size;
        int indexDataOffset = vertices.size;
        int indexCount = mesh->indexCount();
        auto buf = window->allocateBuffer(bufSize);
        buf->setData(vertices.data, vertices.data + vertices.size);
        buf->setData(indices.data, indices.data + indices.size,
                     indexDataOffset);
        drawList.push_back([buf, indexDataOffset, indexCount](DrawScope& dc) {
            dc->vertexBuffer(buf);
            dc->indexBuffer(buf, indexDataOffset);
            dc->drawIndices(indexCount);
        });
    }

    void visit(Transform* transform) {
        drawList.push_back([transform](DrawScope& dc) {
            dc->pushConstants(transform->matrix);
        });
    }

    void visit(ContainerBase* container) {
        for (auto child : container->children) child->accept(*this);
    }
};

static const glm::mat4 OpenGLToVulkan(
    1.0f, 0.0f, 0.0f, 0.0f,
    0.0f,-1.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 1.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1.0f
);


int main(void) {
    auto scene = std::make_unique<Scene>();
    auto node = scene->loadBlender("room.blend");

    auto app = Window::create(validationEnabled);
    auto db = app->addDescriptorSet();
    auto ubo = db->addUniform<Uniforms>();
    auto ds = db->create();
    auto pb = app->addPipeline();
    try {
        pb->vertexShader(vertexShaderCode);
        pb->fragmentShader(fragmentShaderCode);
    } catch (hotfish::ShaderCompileError error) {
        std::cerr << error << std::endl;
        return EXIT_FAILURE;
    }
    pb->addVertexBinding(DType::float32, {3});
    pb->addDescriptorSet(ds);
    pb->addPushConstants<PushConstants>();
    pb->backfaceCull(false);
    pb->colorBlend();
    auto pipeline = pb->attach(app.get());

    DrawListBuilder dlb(app.get());
    node->accept(dlb);

    PushConstants pc;
    pc.model = glm::mat4(1.0f);
    Uniforms vp;
    vp.view = glm::lookAt(glm::vec3(8,-40,15), glm::vec3(0,0,0), glm::vec3(0,0,1));
    Size2D lastWindowSize{0, 0};
    auto startTime = std::chrono::high_resolution_clock::now();
    while (!app->shouldClose()) {
        app->pollEvents();
        auto windowSize = app->windowSize();
        if (windowSize != lastWindowSize) {
            vp.proj =
                OpenGLToVulkan *
                glm::perspective(glm::radians(45.0f),
                                 windowSize.width / (float)windowSize.height,
                                 0.1f, 100.0f);
            lastWindowSize = windowSize;
        }
        auto currentTime = std::chrono::high_resolution_clock::now();
        float time = std::chrono::duration<float, std::chrono::seconds::period>(
                         currentTime - startTime)
                         .count();
        vp.view = glm::lookAt(glm::vec3(20*glm::sin(glm::radians(15*time)), -20*glm::cos(glm::radians(15*time)), 10), glm::vec3(0, 0, 0),
                              glm::vec3(0, 0, 1));
        vp.projView = vp.proj * vp.view;
        DrawScope d(app.get());
        d->setUniform(ds, ubo, vp);
        d->pipeline(pipeline);
        d->pushConstants(pc);
        d->descriptorSet(0, ds);
        for (auto x : dlb.drawList)
            x(d);
    }

    return EXIT_SUCCESS;
}