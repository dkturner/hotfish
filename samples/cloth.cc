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
    Drawable* bg;
    Drawable* model;
    Drawable* cloth;
    Animation* clothVertices;
    std::vector<Vec3> vertices;
    std::chrono::high_resolution_clock::time_point t0;

    std::unique_ptr<PolygonMesh> createCloth() {
        const int width = 40;
        const int height = 40;
        const int fstride = height + 1;
        const float dx = 0.05;
        auto mesh = std::make_unique<PolygonMesh>();
        {
            auto edit = mesh->beginEdit();
            for (int x = 0; x <= width; ++x)
                for (int y = 0; y <= height; ++y)
                    edit.addVertex(vertices.emplace_back(
                        float(2 * x - width) * dx / 2,
                        float(2 * y - height) * dx / 2,
                        2
                    ));
            for (int x = 0; x < width; ++x)
                for (int y = 0; y < height; ++y)
                    edit.addPoly(
                        x * fstride + y, 
                        (x + 1) * fstride + y,
                        (x + 1) * fstride + (y + 1),
                        x * fstride + (y + 1));
        }
        auto uv = mesh->corners.addProperty<Vec2f>("texcoord");
        for (int x = 0; x <= width; ++ x)
            for (int y = 0; y <= height; ++ y)
                uv[x*fstride + y] = { float(x) / width, float(y) / height };
        auto normals = mesh->calculateCornerNormals();
        mesh->corners.addProperty("normal", normals);
        return std::move(mesh);
    }

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        auto riggedModel = scene->loadBlender("basic-male-cc.blend");
        auto skybox = scene->add<Horizon>(scene->builtinTechnique("skybox"));
        auto clothMesh = scene->add<Mesh>(createCloth());
        auto clothNode = scene->add<Apply>("Cloth")
            ->set<Material>(scene->builtinTechnique("pbr"),
                def<RGBA>("baseColorFactor") <= RGBA(0.1f, 0.3f, 0.9f, 1.0f))
            ->then(clothMesh);
        auto rgb = scene->addRenderer();
        auto [bg_id, model_id, cloth_id] = rgb->addDrawables(skybox, riggedModel, clothNode);
        auto pos_anim_id = rgb->animateVertexAttribute(clothMesh, "position");
        this->scene = rgb->create(rg);
        this->bg = this->scene->drawable(bg_id);
        this->model = this->scene->drawable(model_id);
        this->cloth = this->scene->drawable(cloth_id);
        this->clothVertices = this->scene->animation(pos_anim_id);
        auto vtxstr = clothMesh->getVertexStream("position");
        vertices.resize(vtxstr->bytesRemaining() / sizeof(Vec3f));
        vtxstr->fetchChunk((char*)vertices.data(), vtxstr->bytesRemaining());
        t0 = std::chrono::high_resolution_clock::now();
    }

    void updateAnimation(DrawContext* dc) {
        std::chrono::duration<float> dt = dc->timestamp() - t0;
        updateVertices(dt.count(), clothVertices->beginWrite(dc));
    }

    void updateVertices(float dt, Animation::Buffer buf) {
        for (int i = 0; i < vertices.size(); ++ i)
            vertices[i].z = 2.0f + 0.3f * std::sin(dt + vertices[i].x - 0.7f*vertices[i].y);
        buf.write(vertices.begin(), vertices.end());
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
        gfx.updateAnimation(dc);
        gfx.bg->draw(dc);
        gfx.model->draw(dc, dragRotation * modelRotation);
        gfx.cloth->draw(dc);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}