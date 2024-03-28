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

int main(void) {
    auto app = Window::create(validationEnabled);
    auto scene = std::make_unique<Scene>();
    auto model = scene->loadWavefrontObj("teapot.obj");
    auto texture = scene->add<Texture>("dragon.jpg");
    auto teapotGraph = scene->add<Apply>(texture, model);
    auto renderer = scene->createRenderer(app.get());
    auto teapot = renderer->drawable(teapotGraph);

    while (!app->shouldClose()) {
        app->pollEvents();
        DrawScope d(app.get());
        teapot->draw(d);
    }

    app->waitIdle();
    return EXIT_SUCCESS;
}