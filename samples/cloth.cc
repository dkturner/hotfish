#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iomanip>
#include <iostream>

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
        std::cout << std::setw(2 * indent) << " " << typeid(*node).name()
                  << ": " << node->name << std::endl;
    }

    void visit(ContainerBase* node) {
        std::cout << std::setw(2 * indent) << " " << typeid(*node).name()
                  << ": " << node->name << std::endl;
        indent += 1;
        for (auto child : node->children) child->accept(*this);
        indent -= 1;
    }

    void visit(Skin* node) {
        std::cout << std::setw(2 * indent) << " "
                  << "Apply Skin: " << node->name << std::endl;
    }

    Describe& operator!() { return *this; }
};

class Graphics {
   public:
    std::unique_ptr<RenderGraph> scene;
    Drawable* model;

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        auto riggedModel = scene->loadglTF("/home/david/3dart/FemaleBase(Blender)/FemaleBase.glb");
        !Describe(riggedModel);
        auto rgb = scene->addRenderer();
        auto riggedFigurelId = rgb->addDrawable(riggedModel);
        this->scene = rgb->create(rg);
        this->model = this->scene->drawable(riggedFigurelId);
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
        gfx.model->draw(dc, dragRotation * modelRotation);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}