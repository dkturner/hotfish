#include <algorithm>
#include <iostream>
#include <vector>
#include <set>
#include <optional>
#include <math.h>
#include <hotfish/hotfish.hpp>

const char* vertexShader = R"SHADER(
#version 450

layout(location = 0) out vec3 fragColor;

vec2 positions[3] = vec2[](
    vec2(0.0, -0.5),
    vec2(0.5, 0.5),
    vec2(-0.5, 0.5)
);

vec3 colors[3] = vec3[](
    vec3(1.0, 0.0, 0.0),
    vec3(0.0, 1.0, 0.0),
    vec3(0.0, 0.0, 1.0)
);

void main() {
    gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0);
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

int main() {
    auto vs = hotfish::Shader::compile(vertexShader, hotfish::ShaderType::vertex);
    auto vs2 = hotfish::Shader::fromFile("/home/david/src/bpmsim/build/Debug/default.vert.bin");
    std::shared_ptr<hotfish::Window> app(hotfish::Window::create());
    auto pb = app->newPipeline();
    pb->vertexShader(hotfish::Shader::compile(vertexShader, hotfish::ShaderType::vertex));
    pb->fragmentShader(hotfish::Shader::compile(fragmentShader, hotfish::ShaderType::fragment));
    auto pipeline = pb->build();
    app->outputPipeline(pipeline);
    try {
        app->mainLoop();
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
