#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/geometry.hpp>
#include <hotfish/shaders.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iomanip>
#include <iostream>

using namespace glm;
using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::shader;
using namespace hotfish::geom;

class VShader : public VertexShader {
    Input<Vec3> position {"position"};
    Input<Vec3> normal {"normal"};
    Output<Vec3> fragNormal {"fragNormal"};

    virtual void main() override {
        gl_Position = position;
        fragNormal = normal;
    }
};

class FShader : public FragmentShader {
    Input<Vec3> fragNormal {"fragNormal"};
    Output<Vec4> fragColor {"fragColor"};

    virtual void main() override {
        Vec3 light1dir( 0,  0,  1);
        Vec3 light2dir(0.6f, 0, 0.8f);
        Vec3 light1clr(0.9f, 0.9f, 1.0f);
        Vec3 light2clr(1.0f, 0.7f, 0.8f);
        Vec3 color = dot(light1dir, fragNormal) * light1clr + dot(light2dir, fragNormal) * light2clr;
        fragColor = Vec4(color, 1);
    }
};

class Graphics {
   public:
    std::unique_ptr<RenderGraph> scene;
    Drawable* model;

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        auto riggedModel = scene->loadglTF("/home/david/3dart/FemaleBase(Blender)/FemaleBase.glb");
        auto rgb = scene->addRenderer();
        auto riggedFigurelId = rgb->addDrawable(riggedModel);
        this->scene = rgb->create(rg);
        this->model = this->scene->drawable(riggedFigurelId);
    }
};

std::unique_ptr<SurfaceMesh> createCloth() {
    auto mesh = std::make_unique<SurfaceMesh>();
    auto edit = mesh->beginEdit();
    const int width = 40;
    const int height = 40;
    const int fstride = height + 1;
    for (int x = 0; x <= width; ++ x)
        for (int y = 0; y <= height; ++ y)
            edit.addVertex(Point { float(2*x - width)/2, float(2*y - height)/2, 0 });
    for (int x = 0; x < width; ++ x)
        for (int y = 0; y < height; ++ y)
            edit.addFace(x * fstride + y, (x + 1) * fstride + y, (x + 1) * fstride + (y + 1), x * fstride + (y + 1));
    return mesh;
}

int main() {
    FShader f;
    auto s = f.compile();
    return 0;
    auto window = Window::create(validationEnabled, "Cloth demo", 1600, 900);
    Graphics gfx(window.get());
    gfx.scene->camera(vec3(0, -5, 2), vec3(0, 0, 1), vec3(0, 0, 1));
    auto cloth = createCloth();
    auto tris = cloth->triangulate();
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