#include <ctime>
#include <hotfish/hotfish.hpp>
#include <iostream>
#include <sstream>
#include <glm/glm.hpp>

using namespace hotfish;

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 texCoord;
layout(location = 2) in vec3 normal;
layout(location = 0) out vec3 fragColor;

void main() {
    gl_Position = vec4(position, position.z + 20);
    fragColor = vec3(abs(texCoord.x), abs(texCoord.y), abs(normal.z));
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
    auto db = app->addDescriptorSet();
    auto ubo = db->addUniform<Uniforms>();
    DescriptorSet& ds = db->create();
    auto pb = app->addPipeline();
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    pb->addVertexBinding(DType::float32, {3, 3, 3});
    pb->addDescriptorSet(ds);
    Pipeline& pipeline = pb->attach(*app);
    auto mesh = scene->nodes["Teapot01"].as<Mesh>();
    auto vertices = mesh->getVertexResource();
    auto indices = mesh->getIndexResource();
    int bufSize = vertices.size + indices.size;
    int indexDataOffset = vertices.size;
    Buffer& buf = app->allocateBuffer(bufSize);
    buf.setData(vertices.data, vertices.data + vertices.size);
    buf.setData(indexDataOffset, indices.data, indices.data + indices.size);
    Uniforms mvp;
    while (!app->shouldClose()) {
        app->pollEvents();
        DrawScope d(*app);
        d->setUniform(ds, ubo, &mvp);
        d->pipeline(pipeline);
        d->vertexBuffer(buf);
        d->indexBuffer(buf, indexDataOffset);
        d->drawIndices(mesh->indexCount());
    }
    return EXIT_SUCCESS;
}
