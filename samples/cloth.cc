#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iomanip>
#include <iostream>

using namespace glm;
using namespace hotfish;

class Graphics {
   public:
    std::unique_ptr<RenderGraph> scene;
    Drawable* riggedFigure;
    Joint* rightUpperArm;
    Joint* rightLowerArm;

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        auto riggedModel = scene->loadBlender("basic-male-cc.blend");
        auto rgb = scene->addRenderer();
        auto riggedFigurelId = rgb->addDrawable(riggedModel);
        // auto rightUpperArm = rgb->findJoint(riggedModel, "thigh.L");
        // auto rightLowerArm = rgb->findJoint(riggedModel, "forearm.R");
        this->scene = rgb->create(rg);
        this->riggedFigure = this->scene->drawable(riggedFigurelId);
        // this->rightUpperArm = riggedFigure->joint(rightUpperArm);
        // this->rightLowerArm = riggedFigure->joint(rightLowerArm);
    }
};

int main() {
    auto window = Window::create(validationEnabled, "Cloth demo", 1600, 900);
    Graphics gfx(window.get());
    gfx.scene->camera(vec3(0, -5, 2), vec3(0, 0, 1), vec3(0, 0, 1));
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
        //     glm::mat4(1), -0.2f + 0.8f * sin(float(clock()) / 10000),
        //     glm::vec3(0, 1, 0))));
        // gfx.rightLowerArm->setRotation(glm::mat3(
        //     glm::rotate(glm::mat4(1), 0.5f * sin(float(clock()) / 17183),
        //                 glm::vec3(0, 0, 1))));
        gfx.riggedFigure->draw(dc, dragRotation * modelRotation);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}