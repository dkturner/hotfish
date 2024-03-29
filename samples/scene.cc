#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <iostream>

using namespace hotfish;

const PhysicallyBasedMaterial teapotMaterial{
    .baseColor = RGBA{1, 1, 1, 1},
    .diffuse = RGB{1, 0.9, 0.9},
    .specular = RGB{0.9, 0.9, 1},
    .roughness = 0.01,
    .metallic = 0.4,
};

int main(void) {
    auto app = Window::create(validationEnabled);
    auto scene = std::make_unique<Scene>();
    auto teapotMesh = scene->loadWavefrontObj("teapot.obj");
    auto translation = glm::translate(glm::mat4(1), glm::vec3(1.1745, 0, 2));
    SceneNode* teapotGraph = scene->add<Apply>()
        ->set<Texture>("dragon.jpg")
        ->set<Transform>(translation)
        //->set<Material>(teapotMaterial)
        ->then(teapotMesh);
    auto m = scene->add<Material>(teapotMaterial);
    auto c = scene->add<Container>();
    c->add(m);
    c->add(teapotGraph);
    teapotGraph = c;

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