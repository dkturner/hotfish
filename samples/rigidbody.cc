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
    auto phys = PhysicsEngine::create(true);
    auto window = Window::create(defaultWindowStyle, "Rigid Body Simulation");
    auto scene = std::make_unique<Scene>();
    auto cube = PolygonMesh::cuboid();
    auto [tris, pis] = cube.triangulate();
    auto norms = cube.calculateCornerNormals();
    auto pos = cube.positions();
    auto c2v = cube.c2v();
    FuzzyList<std::tuple<Vec3, Vec3>> vmap;
    std::vector<Vec3i> mappedTris;
    mappedTris.reserve(tris.size());
    std::transform(tris.begin(), tris.end(), std::back_inserter(mappedTris), [&](const Vec3i& tri) {
        int v1 = vmap.getIndex({pos[c2v[tri.i0]], norms[tri.i0]});
        int v2 = vmap.getIndex({pos[c2v[tri.i1]], norms[tri.i1]});
        int v3 = vmap.getIndex({pos[c2v[tri.i2]], norms[tri.i2]});
        return Vec3i { v1, v2, v3 };
    });
    return 0;
    //scene->add<Mesh>(cube);
    while (!window->shouldClose()) {
        window->pollEvents();
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}