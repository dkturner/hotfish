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

struct Describe {
    int indent = 0;

    Describe(SceneNode* node) {
        node->accept(*this);
    }

    inline bool operator !() { return true; }

    void visit(SceneNode* node) {
        std::cout << std::setfill(' ') << std::setw(2 * indent) << ""
                  << typeid(*node).name() << "(" << node->name << ")"
                  << std::endl;
    }

    void visit(ContainerBase* node) {
        std::cout << std::setfill(' ') << std::setw(2 * indent) << ""
                  << typeid(*node).name() << "(" << node->name << ")"
                  << std::endl;
        indent++;
        for (auto child : node->children)
            child->accept(*this);
        -- indent;
    }
};

int main(void) {
    auto app = Window::create(validationEnabled);
    auto scene = std::make_unique<Scene>();
    auto model = scene->loadWavefrontObj("teapot.obj");
    auto texture = scene->add<Texture>("dragon.jpg");
    auto teapotGraph = scene->add<Apply>(texture, model);
    auto renderer = scene->createRenderer(app.get());
    auto teapot = renderer->drawable(teapotGraph);
    auto handGraph = scene->loadglTF("hand.gltf");
    auto hand = renderer->drawable(handGraph);
    !Describe(handGraph);

    while (!app->shouldClose()) {
        app->pollEvents();
        DrawScope d(app.get());
        //teapot->draw(d);
        hand->draw(d);
    }

    app->waitIdle();
    return EXIT_SUCCESS;
}