// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <iostream>

using namespace hotfish;
using namespace hotfish::scene;

const DynamicGLSLStruct teapotMaterial = DynamicGLSLStruct::make(
    def<RGBA>("baseColorFactor") <= RGBA(1,1,1,1),
    def<float>("roughnessFactor") <= 0.4f,
    def<float>("metallicFactor") <= 0.2f,
    def<float>("IOR") <= 1.4f
);

int main(void) {
    auto app = Window::create(validationEnabled);
    auto scene = std::make_unique<Scene>();
    auto teapotMesh = scene->loadWavefrontObj("teapot.obj");
    auto translation = glm::translate(glm::mat4(1), glm::vec3(1.1745, 0, 4.5));
    
    auto mat = scene->add<Material>("pbr", teapotMaterial)
        ->bindTexture("baseColorTexture", "dragon.png");
    SceneNode* teapotGraph = scene->add<Apply>("teapot")
        ->set<Transform>(translation)
        ->set(mat)
        ->then(teapotMesh);

    auto handGraph = scene->loadglTF("hand.gltf");

    auto [renderer, teapot, hand] = scene->createDrawables(app.get(), teapotGraph, handGraph);
    // auto renderer = scene->createRenderer(app.get());
    // auto teapot = renderer->drawable(teapotGraph);
    // auto hand = renderer->drawable(handGraph);

    Arcball<Sphereperbola> arcball(renderer.get(), 0, 0, 0, 12);
    app->cursorMode(hiddenCursor);
    glm::mat4 teapotRotation = glm::mat4(1);

    int count = 0;
    while (!app->shouldClose()) {
        app->pollEvents();
        DrawScope d(app.get());

        glm::mat4 dragRotation = glm::mat4(1);
        if (arcball.dragInProgress())
            dragRotation = arcball.dragMatrix<glm::mat4>();
        if (arcball.dragCompleted()) {
            teapotRotation = dragRotation * teapotRotation;
            dragRotation = glm::mat4(1);
        }

        teapot->draw(d, dragRotation * teapotRotation);

        auto cursorOrientation = arcball.cursorOrientation<glm::mat4>();
        hand->draw(d, cursorOrientation);
    }

    app->waitIdle();
    return EXIT_SUCCESS;
}