#include <algorithm>
#include <iostream>
#include <vector>
#include <set>
#include <optional>
#include <math.h>
#include <hotfish/hotfish.hpp>

int main() {
    std::shared_ptr<hotfish::Window> app(hotfish::Window::create());
    auto pb = app->newPipeline();
    pb->vertexShader(hotfish::Shader::fromFile("/home/david/src/bpmsim/build/Debug/vulkan/default.vert.bin"));
    pb->fragmentShader(hotfish::Shader::fromFile("/home/david/src/bpmsim/build/Debug/vulkan/default.frag.bin"));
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
