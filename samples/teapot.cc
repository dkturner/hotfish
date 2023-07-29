#include <ctime>
#include <hotfish/hotfish.hpp>
#include <iostream>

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

int main() {
    hotfish::Scene::loadObj("teapot.obj");
    auto app = hotfish::Window::create();
    auto pb = app->addPipeline();
    pb->vertexShader(vertexShader);
    pb->fragmentShader(fragmentShader);
    pb->addVertexBinding(hotfish::DType::float32, { 3 });
    hotfish::Pipeline& pipeline = pb->attach(*app);
    hotfish::Buffer& buf = app->allocateBuffer(1024 * 1024, false);
    float vertexData[] = {0.0f, -0.5f, 0.0f, 0.5f, 0.5f,
                          0.0f, -0.8f, 0.5f, 0.0f};
    buf.setData(std::begin(vertexData), std::end(vertexData));
    while (!app->shouldClose()) {
        app->pollEvents();
        hotfish::DrawScope d(*app);
        d->pipeline(pipeline);
        d->buffer(buf);
        d->draw();
        printFramecount();
    }
    std::cout << "\rExiting" << std::endl;
    return EXIT_SUCCESS;
}
