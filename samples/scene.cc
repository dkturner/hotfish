#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <iostream>

using namespace hotfish;

int main(void) {
    auto app = Window::create(validationEnabled);
    auto scene = std::make_unique<Scene>();
    auto teapotMesh = scene->loadWavefrontObj("teapot.obj");
    auto texture = scene->add<Texture>("dragon.jpg");
    auto translation = glm::translate(glm::mat4(1), glm::vec3(1.1745, 0, 2));
    auto transform = scene->add<Transform>();
    transform->multiply(translation);
    auto teapotGraph = scene->add<Apply>();
    teapotGraph->set(texture)->set(transform)->then(teapotMesh);

    auto handGraph = scene->loadglTF("hand.gltf");

    auto renderer = scene->createRenderer(app.get());
    auto teapot = renderer->drawable(teapotGraph);
    auto hand = renderer->drawable(handGraph);

    Arcball arcball(renderer.get(), 0, 0, 0, 12);
    app->cursorMode(hiddenCursor);
    glm::mat4 teapotRotation = glm::mat4(1);
    glm::mat4 dragRotation = glm::mat4(1);

    while (!app->shouldClose()) {
        app->pollEvents();
        DrawScope d(app.get());
        teapot->draw(d, dragRotation * teapotRotation);

        if (arcball.dragInProgress())
            dragRotation = arcball.dragMatrix<glm::mat4>();
        if (arcball.dragCompleted()) {
            teapotRotation = dragRotation * teapotRotation;
            dragRotation = glm::mat4(1);
        }
        
        glm::vec3 handPosition;
        auto handRotation = arcball.viewOrientation<glm::mat4>(handPosition);
        auto xf = glm::translate(glm::mat4(1), handPosition) * handRotation;
        hand->draw(d, xf);
    }

    app->waitIdle();
    return EXIT_SUCCESS;
}