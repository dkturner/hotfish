#include <ctime>
#include <hotfish/hotfish.hpp>
#include <iostream>
#include <sstream>

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) in vec3 position;
layout(location = 0) out vec3 fragColor;

vec3 colors[3] = vec3[](
    vec3(1.0, 0.0, 0.0),
    vec3(0.0, 1.0, 0.0),
    vec3(0.0, 0.0, 1.0)
);

void main() {
    gl_Position = vec4(position, 1.0);
    fragColor = colors[gl_VertexIndex];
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

const char* spinner = "-\\|/-\\|/";
int framecount = 0;
time_t lasttime = 0;

void printFramecount() {
    ++framecount;
    time_t nowtime = std::time(nullptr);
    if (nowtime != lasttime) {
        lasttime = nowtime;
        std::cout << "\r" << (spinner[nowtime & 7]) << " " << framecount
                  << std::flush;
        framecount = 0;
    }
}

struct SceneNodeDescriber {
    std::string visit(hotfish::SceneNode& node) { return "(A SceneNode we don't care about)"; }

    std::string visit(hotfish::Mesh& mesh) {
        std::ostringstream ss;
        int numVertices = mesh.getVertexResource().size / (3 * 4) /
                          std::size(mesh.vertexAttributes);
        ss << "A mesh with " << numVertices << " vertices";
        return ss.str();
    }
};

std::string describe(hotfish::SceneNode* node) {
    SceneNodeDescriber visitor;
    return node->accept<std::string>(visitor);
}

int main() {
    auto scene = hotfish::Scene::loadObj("teapot.obj");
    std::cout << "Loaded teapot.obj, which contains:" << std::endl;
    for (auto x : scene->nodes) {
        std::cout << " - " << x.first << ": " << describe(x.second) << std::endl;
    }

    auto app = hotfish::Window::create();
    // instead of the below, create a SceneRenderer
    // should have nodes to create the pipeline
    auto pb = app->addPipeline();
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    pb->addVertexBinding(hotfish::DType::float32, { 3 });
    hotfish::Pipeline& pipeline = pb->attach(*app);
    hotfish::Buffer& buf = app->allocateBuffer(4096, false);
    float vertexData[] = {0.0f, -0.5f, 0.0f, 0.5f, 0.5f,
                          0.0f, -0.8f, 0.5f, 0.0f};
    buf.setData(std::begin(vertexData), std::end(vertexData));
    int indexData[] = {0, 1, 2};
    buf.setData(9*4, std::begin(indexData), std::end(indexData));
    while (!app->shouldClose()) {
        app->pollEvents();
        hotfish::DrawScope d(*app);
        d->pipeline(pipeline);
        d->vertexBuffer(buf);
        d->indexBuffer(buf, 4*9);
        d->draw();
        printFramecount();
    }
    std::cout << "\rExiting" << std::endl;
    return EXIT_SUCCESS;
}
