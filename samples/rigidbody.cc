#include <hotfish/hotfish.hpp>
#include <hotfish/geometry.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/physics.hpp>

using namespace hotfish;
using namespace hotfish::linalg;
using namespace hotfish::geom;
using namespace hotfish::scene;
using namespace hotfish::physics;

int main(int argc, char* argv[]) {
    Diagnostics::enable(std::cerr);
    auto phys = PhysicsEngine::create(true);
    auto window = Window::create(defaultWindowStyle, "Rigid Body Simulation");
    auto scene = std::make_unique<Scene>();
    auto cube = PolygonMesh::cuboid();
    auto norms = cube.calculateCornerNormals();
    auto nop = cube.corners.addProperty("normal", norms);
#if false
    auto trimap = cube.triangulate();
    auto [tris, pis] = trimap;
    auto uvs = cube.corners.property<Vec2>("texcoord");
    auto split = cube.vertexSplit(nop, uvs);
    auto pos = cube.positions();
    auto c2v = cube.c2v();
    FuzzyList<std::tuple<Vec3, Vec3, Vec2>> vmap;
    std::vector<Vec3i> mappedTris;
    mappedTris.reserve(tris.size());
    std::transform(tris.begin(), tris.end(), std::back_inserter(mappedTris), [&](const Vec3i& tri) {
        int v1 = vmap.getIndex({pos[c2v[tri.i0]], norms[tri.i0], uvs[tri.i0]});
        int v2 = vmap.getIndex({pos[c2v[tri.i1]], norms[tri.i1], uvs[tri.i1]});
        int v3 = vmap.getIndex({pos[c2v[tri.i2]], norms[tri.i2], uvs[tri.i2]});
        return Vec3i { v1, v2, v3 };
    });
    std::vector<Vec3f> v;
    std::vector<Vec3f> n;
    std::vector<Vec2f> u;
    v.reserve(vmap.size());
    n.reserve(vmap.size());
    u.reserve(vmap.size());
    std::transform(vmap.begin(), vmap.end(), std::back_inserter(v), [](const auto& x) { return std::get<0>(x); });
    std::transform(vmap.begin(), vmap.end(), std::back_inserter(n), [](const auto& x) { return std::get<1>(x); });
    std::transform(vmap.begin(), vmap.end(), std::back_inserter(u), [](const auto& x) { return std::get<2>(x); });
    for (int i = 0; i < u.size(); ++ i)
        u[i].y = 1 - u[i].y;
    auto vb = scene->resources.add(v.begin(), v.end());
    auto nb = scene->resources.add(n.begin(), n.end());
    auto ub = scene->resources.add(u.begin(), u.end());
    auto ib = scene->resources.add(mappedTris.begin(), mappedTris.end());
    auto mesh = scene->add<Mesh>(PrimitiveTopology::TRIANGLE_LIST, std::vector<VertexData>({
        VertexData(DTypes::vec3, "position", vb, 0, sizeof(Vec3), v.size()),
        VertexData(DTypes::vec3, "normal", nb, 0, sizeof(Vec3), v.size()),
        VertexData(DTypes::vec2, "texcoord", ub, 0, sizeof(Vec2), v.size())}),
        IndexData {DType::int32, ib, 0, 4, 3*mappedTris.size()});
#endif
    auto mesh = scene->add<Mesh>(std::make_unique<PolygonMesh>(cube));
    auto d1 = scene->add<Apply>()
                   ->set(
                        scene->builtinTechnique("pbr")
                             ->createMaterial()
                             ->bindTexture("baseColorTexture", "cuboid.png"))
                   ->set(scene->add<Transform>()->translate(0, 0, 0.5f))
                   ->then(mesh);
    auto horz = scene->add<Horizon>(
                    scene->add<Material>(
                        scene->builtinTechnique("skybox")));
    auto rb = scene->addRenderer();
    auto bg = rb->addDrawable(horz);
    auto c1 = rb->addDrawable(d1);
    auto vaid = rb->animateVertexAttribute(mesh, "position");
    auto rend = rb->create(window.get());
    auto va = rend->animation(vaid);
    auto hd = rend->drawable(bg);
    auto cd = rend->drawable(c1);
    rend->camera(Vec3(0,-5,2), Vec3(0,0,0), Vec3(0,0,1));
    OrbitControl vc(rend.get(), std::sqrt(29.0));
    std::vector<Vec3f> vdata(24);
    auto strm = mesh->getVertexStream("position");
    strm->fetchChunk((char*)vdata.data(), sizeof(Vec3f)*24);
    std::vector<Vec3f> vdatanim(vdata);
    auto t0 = std::chrono::high_resolution_clock::now();
    while (!window->shouldClose()) {
        window->pollEvents();
        DrawScope dc(window.get());
        vc.update();
        {
            auto buf = va->beginWrite(dc);
            std::chrono::duration<float> dt = dc->timestamp() - t0;
            for (int i = 0; i < 24; ++ i)
                vdatanim[i] = vdata[i] * (1 + 0.1*std::sin(dt.count()));
            buf.write(vdatanim.begin(), vdatanim.end());
        }
        hd->draw(dc);
        cd->draw(dc);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}