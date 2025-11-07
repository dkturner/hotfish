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
    Drawable* model;

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        auto riggedModel = scene->loadBlender("basic-male-cc.blend");
        auto rgb = scene->addRenderer();
        auto riggedFigurelId = rgb->addDrawable(riggedModel);
        this->scene = rgb->create(rg);
        this->model = this->scene->drawable(riggedFigurelId);
    }
};

std::unique_ptr<PolygonMesh> createCloth() {
    auto mesh = std::make_unique<PolygonMesh>();
    auto edit = mesh->beginEdit();
    const int width = 40;
    const int height = 40;
    const int fstride = height + 1;
    for (int x = 0; x <= width; ++ x)
        for (int y = 0; y <= height; ++ y)
            edit.addVertex(Vec3 { float(2*x - width)/2, float(2*y - height)/2, 0 });
    for (int x = 0; x < width; ++ x)
        for (int y = 0; y < height; ++ y)
            edit.addPoly(x * fstride + y, (x + 1) * fstride + y, (x + 1) * fstride + (y + 1), x * fstride + (y + 1));
    return mesh;
}

int main() {
    ShaderGraph sg;
    sg.frag(sg.pbr(sg.tex("baseColorTexture")));
    VertexAttributes va;
    va.add<Vec3>("position");
    va.add<Vec3>("normal");
    va.add<Vec2>("uv");
    // note bug --> normal not multiplied by pc.model
    // 
    auto def = sg.compile(va);
    auto pc = PipelineConfiguration();
    pc.parameters.add(glType<ImageUri>(), "baseColorTexture");
    pc.pushConstants.add(def.pushConstants.begin(), def.pushConstants.end());
    pc.textureSlots.push_back("baseColorTexture");
    auto arr = pc.pushConstants.createArray(5);
    arr[0].as<int>("materialIndex") = 3;
    pc.parameters.optimize();
    pc.pushConstants.optimize();
    for (auto& stg : def.stages) {
        std::cout << "---------------------------------------------------------------------------" << std::endl;
        auto exe = stg.bind(pc);
        auto sdr = Shader(exe);
    }
    return 0;
    auto engine = physics::PhysicsEngine::create();
    auto window = Window::create(validationEnabled, "Cloth demo", 1600, 900);
    Graphics gfx(window.get());
    gfx.scene->camera(vec3(0, -5, 2), vec3(0, 0, 1), vec3(0, 0, 1));
    auto cloth = createCloth();
    auto tris = cloth->triangulate();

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
        gfx.model->draw(dc, dragRotation * modelRotation);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}