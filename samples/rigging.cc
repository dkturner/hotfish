// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>


#include <iostream>
#include <iomanip>

using namespace glm;
using namespace hotfish;
using namespace hotfish::scene;

struct Describe {
    int indent;

    Describe(SceneNode* node) {
        indent = 0;
        node->accept(*this);
    }

    void visit(SceneNode* node) {
        std::cout << std::setw(2*indent) << " " << typeid(*node).name() << ": " << node->name << std::endl;
    }

    void visit(ContainerBase* node) {
        std::cout << std::setw(2*indent) << " " << typeid(*node).name() << ": " << node->name << std::endl;
        indent += 1;
        for (auto child : node->children)
            child->accept(*this);
        indent -= 1;
    }

    // void visit(Skin* node) {
    //     std::cout << std::setw(2 * indent) << " " << "Apply Skin: " << node->name << std::endl;
    // }

    Describe& operator !() {
        return *this;
    }
};

class Graphics {
   public:
    std::unique_ptr<RenderGraph> scene;
    Drawable* riggedFigure;
    // Joint* rightUpperArm;
    // Joint* rightLowerArm;

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        auto riggedModel = scene->loadglTF("low_poly_rigged_human.glb");
        !Describe(riggedModel);
        auto rgb = scene->addRenderer();
        auto riggedFigurelId = rgb->addDrawable(riggedModel);
        // auto rightUpperArm = rgb->findJoint(riggedModel, "UpperLeg_L");
        // auto rightLowerArm = rgb->findJoint(riggedModel, "LowerArm_R");
        this->scene = rgb->create(rg);
        this->riggedFigure = this->scene->drawable(riggedFigurelId);
        // this->rightUpperArm = riggedFigure->joint(rightUpperArm);
        // this->rightLowerArm = riggedFigure->joint(rightLowerArm);
    }
};

int main() {
    auto window = Window::create(validationEnabled, "Rigging demo", 800, 600);
    Graphics gfx(window.get());
    gfx.scene->camera(vec3(0,-5,2), vec3(0,0,1), vec3(0,0,1));
    Arcball arcball(gfx.scene.get(), 0, 0, 1, 1);
    mat4 modelRotation(1);
    while (!window->shouldClose()) {
        window->pollEvents();
        mat4 dragRotation(1);
        if (arcball.dragInProgress())
            dragRotation = arcball.dragMatrix<glm::mat4>();
        if (arcball.dragCompleted()) {
            modelRotation = dragRotation * modelRotation;
            dragRotation = mat4(1);
        }
        DrawScope dc(window.get());
        // gfx.rightUpperArm->setRotation(glm::mat3(glm::rotate(
        //     glm::mat4(1), -0.2f+0.8f*sin(gfx.scene->elapsedSeconds(dc) * 1.3f), glm::vec3(0, 1, 0))));
        // gfx.rightLowerArm->setRotation(glm::mat3(glm::rotate(
        //     glm::mat4(1), 0.5f*sin(gfx.scene->elapsedSeconds(dc) * 2.7f), glm::vec3(0, 0, 1))));
        gfx.riggedFigure->draw(dc, dragRotation * modelRotation);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}