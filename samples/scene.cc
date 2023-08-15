#include <hotfish/hotfish.hpp>
#include <typeinfo>
#include <iostream>
#include <iomanip>
#include <list>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

using namespace hotfish;

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) in vec3 position;
layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
} ubo;

layout(location = 0) out vec3 fragColor;

void main() {
    gl_Position = ubo.proj * ubo.view * ubo.model * vec4(position, 1);
    fragColor = position;
}
)SHADER";

const char* fragmentShader = R"SHADER(
#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 0) out vec4 outColor;

void main() {
    outColor = vec4(fragColor, 1.0);
}
)SHADER";

struct Uniforms {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 proj;
};

struct DrawListBuilder {
    Window* window;
    std::list<std::function<void (DrawScope&)>> drawList;

    DrawListBuilder(Window* window) {
        this->window = window;
    }

    void visit(SceneNode* node) {
    }

    void visit(Mesh* mesh) {
        auto vertices = mesh->getVertexResource();
        auto indices = mesh->getIndexResource();
        int bufSize = vertices.size + indices.size;
        int indexDataOffset = vertices.size;
        int indexCount = mesh->indexCount();
        auto buf = window->allocateBuffer(bufSize);
        buf->setData(vertices.data, vertices.data + vertices.size);
        buf->setData(indexDataOffset, indices.data,
                     indices.data + indices.size);
        drawList.push_back([buf, indexDataOffset, indexCount](DrawScope& dc) {
            dc->vertexBuffer(buf);
            dc->indexBuffer(buf, indexDataOffset);
            dc->drawIndices(indexCount);
        });
    }

    void visit(Container* container) {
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

    auto app = Window::create(HOTFISH_WINDOW_ENABLE_VALIDATION);
    auto db = app->addDescriptorSet();
    auto ubo = db->addUniform<Uniforms>();
    auto ds = db->create();
    auto pb = app->addPipeline();
    try {
        pb->vertexShader(vertexShader);
        pb->fragmentShader(fragmentShader);
    } catch (hotfish::ShaderCompileError error) {
        std::cerr << error << std::endl;
        return EXIT_FAILURE;
    }
    pb->addVertexBinding(DType::float32, {3});
    pb->addDescriptorSet(ds);

    DrawListBuilder dlb(app.get());
    node->accept(dlb);

    auto pipeline = pb->attach(app.get());
    Uniforms mvp;
    mvp.model = glm::mat4(1.0f);
    mvp.view = glm::lookAt(glm::vec3(3,-10,4), glm::vec3(0,0,0), glm::vec3(0,0,1));
    Size2D lastWindowSize{0, 0};
    while (!app->shouldClose()) {
        app->pollEvents();
        auto windowSize = app->windowSize();
        if (windowSize != lastWindowSize) {
            mvp.proj =
                OpenGLToVulkan *
                glm::perspective(glm::radians(45.0f),
                                 windowSize.width / (float)windowSize.height,
                                 0.1f, 100.0f);
            lastWindowSize = windowSize;
        }
        DrawScope d(app.get());
        d->setUniform(ds, ubo, mvp);
        d->pipeline(pipeline);
        d->descriptorSet(0, ds);
        for (auto x : dlb.drawList)
            x(d);
    }

    return EXIT_SUCCESS;
}