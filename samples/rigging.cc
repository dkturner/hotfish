#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>


#include <iostream>
#include <iomanip>

using namespace glm;
using namespace hotfish;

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

    void visit(Skin* node) {
        std::cout << std::setw(2 * indent) << " " << "Apply Skin: " << node->name << std::endl;
    }

    Describe& operator !() {
        return *this;
    }
};

int main() {
    auto scene = std::make_unique<Scene>();
    auto riggedModel = scene->loadglTF("low_poly_rigged_human.glb");
    !Describe(riggedModel);
    return 0;
    auto window = Window::create(defaultWindowStyle, "Rigging demo", 800, 600);
    auto renderer = scene->createRenderer(window.get());
    auto model = renderer->drawable(riggedModel);
    renderer->camera(vec3(0,-5,2), vec3(0,0,1), vec3(0,0,1));
    Arcball arcball(renderer.get(), 0, 0, 1, 1);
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
        model->draw(dc, dragRotation * modelRotation);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}