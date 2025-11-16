#include <hotfish/physics.hpp>
#include <hotfish/hotfish.hpp>
#include <hotfish/shadergraph.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/geometry.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iomanip>
#include <iostream>

using namespace glm;
using namespace hotfish;
using namespace hotfish::shader;
using namespace hotfish::scene;
using namespace hotfish::geom;

class Graphics {
   public:
    std::unique_ptr<RenderGraph> scene;
    std::unique_ptr<PolygonMesh> clothMesh;
    Drawable* bg;
    Drawable* model;
    Drawable* cloth;

    std::unique_ptr<PolygonMesh> createCloth() {
        auto mesh = std::make_unique<PolygonMesh>();
        auto edit = mesh->beginEdit();
        const int width = 40;
        const int height = 40;
        const int fstride = height + 1;
        for (int x = 0; x <= width; ++x)
            for (int y = 0; y <= height; ++y)
                edit.addVertex(Vec3{float(2 * x - width) / 2,
                                    float(2 * y - height) / 2, 0});
        for (int x = 0; x < width; ++x)
            for (int y = 0; y < height; ++y)
                edit.addPoly(
                    x * fstride + y, 
                    (x + 1) * fstride + y,
                    (x + 1) * fstride + (y + 1),
                    x * fstride + (y + 1));
        return mesh;
    }

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        auto riggedModel = scene->loadBlender("basic-male-cc.blend");
        auto skybox = scene->add<Horizon>(scene->builtinTechnique("skybox"));
        auto clothNode = scene->add<Apply>("Cloth")
            ->set<Material>(scene->builtinTechnique("pbr"))
            ->then<Mesh>(createCloth());
        auto [ren, bg, model/*, cloth*/] = scene->createDrawables(rg, skybox, riggedModel/*, clothNode*/);
        this->scene = std::move(ren);
        this->bg = bg;
        this->model = model;
        //this->cloth = cloth;
    }
};

int main() {
    Diagnostics::enable(std::cerr);
    auto engine = physics::PhysicsEngine::create();
    auto window = Window::create(validationEnabled, "Cloth demo", 1600, 900);
    Graphics gfx(window.get());
    gfx.scene->camera(vec3(0, -5, 2), vec3(0, 0, 1), vec3(0, 0, 1));  

    Arcball arcball(gfx.scene.get(), 0, 0, 1, 1);
    OrbitControl vc(gfx.scene.get(), std::sqrt(26.0));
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
        vc.update();
        DrawScope dc(window.get());
        gfx.bg->draw(dc);
        gfx.model->draw(dc, dragRotation * modelRotation);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}