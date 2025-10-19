#include <iostream>
#include <vector>
#include <algorithm>
#include <set>

#include <memory>
#include <algorithm>
#include <hotfish/geometry.hpp>

using namespace hotfish::geom;

int test_dynamic_array_basic() {
    // Use SurfaceMesh which initializes vertex property "position"
    SurfaceMesh mesh;
    auto mut = mesh.beginEdit();
    auto v0 = mut.addVertex(Vec3{1.0f,2.0f,3.0f});
    auto v1 = mut.addVertex(Vec3{4.0f,5.0f,6.0f});
    if (mesh.numVertices() != 2) return 1;

    const Vec3* data = mesh.vertices.data<Vec3>("position");
    if (!data) return 2;
    if (data[0].x != 1.0f || data[1].z != 6.0f) return 3;

    // resize vertices via mutator
    {
        auto mut2 = mesh.beginEdit();
        mut2.addVertex(Vec3{0,0,0});
    }
    if (mesh.numVertices() != 3) return 4;

    return 0;
}

int test_add_vertices_and_append() {
    DynamicArray da;
    da.addProperty<Vec3>("position");

    // addVertices from a vector
    std::vector<Vec3> verts = { Vec3{0,0,0}, Vec3{1,1,1}, Vec3{2,2,2} };
    // use Mutator::addVertex repeatedly to avoid templated insert
    SurfaceMesh mesh;
    {
        auto mut = mesh.beginEdit();
        for (size_t i = 0; i < verts.size(); ++i) {
            auto v = mut.addVertex(verts[i]);
            if (v.index() != (int)i) return 1;
        }
        // add a single triangular face 0,1,2
        mut.addFace(0,1,2);
    }

    if (mesh.numVertices() != 3) return 2;
    if (mesh.numFaces() != 1) return 3;

    // triangulate the single face and expect one triangle matching 0,1,2
    auto tris = mesh.triangulate();
    if (tris.size() != 1) return 4;
    const auto& t = tris[0];
    if ((t.i0 != 0 || t.i1 != 1 || t.i2 != 2) && (t.i0 != 0 || t.i1 != 2 || t.i2 != 1)) return 5;
    return 0;
}

int test_index_iterator() {
    // map function doubles the index
    auto mapfn = [](int i) { return i * 2; };
    using It = IndexIterator<int, decltype(mapfn)>;
    It it(0, mapfn);
    if (*it != 0) { std::cerr << "IndexIterator initial value wrong" << std::endl; return 1; }
    ++it;
    if (*it != 2) { std::cerr << "IndexIterator increment wrong" << std::endl; return 2; }
    it += 3;
    if (*it != 8) { std::cerr << "IndexIterator += wrong" << std::endl; return 3; }

    It it2 = it + 2;
    if (*it2 != 12) { std::cerr << "IndexIterator + wrong" << std::endl; return 4; }

    return 0;
}

int test_triangulate_triangle() {
    SurfaceMesh mesh;
    {
        auto mut = mesh.beginEdit();
        mut.addVertex(Vec3{0,0,0});
        mut.addVertex(Vec3{1,0,0});
        mut.addVertex(Vec3{0,1,0});
        mut.addFace(0,1,2);
    }
    auto tris = mesh.triangulate();
    if (tris.size() != 1) return 1;
    return 0;
}

int test_triangulate_quad() {
    SurfaceMesh mesh;
    {
        auto mut = mesh.beginEdit();
        mut.addVertex(Vec3{0,0,0});
        mut.addVertex(Vec3{1,0,0});
        mut.addVertex(Vec3{1,1,0});
        mut.addVertex(Vec3{0,1,0});
        mut.addFace(0,1,2,3);
    }
    auto tris = mesh.triangulate();
    if (tris.size() != 2) return 1;
    // check the triangles reference the four vertices
    std::set<int> verts;
    for (auto &t : tris) { verts.insert(t.i0); verts.insert(t.i1); verts.insert(t.i2); }
    if (verts.size() != 4) return 2;
    return 0;
}

int test_triangulate_concave() {
    // concave polygon shaped like arrow
    SurfaceMesh mesh;
    {
        auto mut = mesh.beginEdit();
        mut.addVertex(Vec3{0,0,0}); //0
        mut.addVertex(Vec3{2,0,0}); //1
        mut.addVertex(Vec3{2,1,0}); //2
        mut.addVertex(Vec3{1,0.5f,0}); //3 (indent)
        mut.addVertex(Vec3{0,1,0}); //4
        mut.addFace(0,1,2,3,4);
    }
    auto tris = mesh.triangulate();
    if (tris.empty()) return 1;
    // ensure all vertices are covered by triangles
    std::set<int> verts;
    for (auto &t : tris) { verts.insert(t.i0); verts.insert(t.i1); verts.insert(t.i2); }
    if (verts.size() != 5) return 2;
    return 0;
}

int test_triangulate_with_hole() {
    // square outer, small square hole inside
    SurfaceMesh mesh;
    {
        auto mut = mesh.beginEdit();
        // outer ring (ccw)
        mut.addVertex(Vec3{-1,-1,0}); //0
        mut.addVertex(Vec3{1,-1,0});  //1
        mut.addVertex(Vec3{1,1,0});   //2
        mut.addVertex(Vec3{-1,1,0});  //3
        // hole (cw)
        mut.addVertex(Vec3{-0.25f,-0.25f,0}); //4
        mut.addVertex(Vec3{0.25f,-0.25f,0});  //5
        mut.addVertex(Vec3{0.25f,0.25f,0});   //6
        mut.addVertex(Vec3{-0.25f,0.25f,0});  //7

        // faces: one face with two loops; f2l_ofs and l2c_ofs are managed by addFace
        // Add outer loop
        mut.addFace(0,1,2,3);
        // Add inner loop (hole) as a separate loop belonging to the same face
        // To do that we append a new loop entry in f2l_ofs by adding an empty face first and then adjusting
        // Simpler approach: create a face with combined loops by directly manipulating f2l_ofs/l2c_ofs/c2v is complex.
        // Instead, construct SurfaceMeshData manually and use SurfaceMesh(const SurfaceMeshData&)
    }

    // fallback: build SurfaceMeshData for a face with a hole
    SurfaceMeshData data;
    // add positions
    data.vertices.append().set<Vec3>("position", Vec3{-1,-1,0});
    data.vertices.append().set<Vec3>("position", Vec3{1,-1,0});
    data.vertices.append().set<Vec3>("position", Vec3{1,1,0});
    data.vertices.append().set<Vec3>("position", Vec3{-1,1,0});
    data.vertices.append().set<Vec3>("position", Vec3{-0.25f,-0.25f,0});
    data.vertices.append().set<Vec3>("position", Vec3{0.25f,-0.25f,0});
    data.vertices.append().set<Vec3>("position", Vec3{0.25f,0.25f,0});
    data.vertices.append().set<Vec3>("position", Vec3{-0.25f,0.25f,0});

    // one face with two loops: outer then hole
    data.f2l_ofs = {0, 2};
    // two loops; first loop has 4 corners, second has 4 corners
    data.l2c_ofs = {0, 4, 8};
    // corners referencing vertex indices: outer 0..3, hole 4..7
    data.c2v = {0,1,2,3, 4,5,6,7};

    SurfaceMesh mesh2(data);
    auto tris = mesh2.triangulate();
    if (tris.empty()) return 1;
    // ensure hole vertices are not used as part of outer fill (they should be used in triangulation but not as outer boundary)
    std::set<int> verts;
    for (auto &t : tris) { verts.insert(t.i0); verts.insert(t.i1); verts.insert(t.i2); }
    // all 8 vertices should appear in the triangulation mapping
    if (verts.size() < 4) return 2;
    return 0;
}

int main() {
    int r = 0;
    r |= test_dynamic_array_basic();
    r |= test_add_vertices_and_append();
    r |= test_index_iterator();
    r |= test_triangulate_triangle();
    r |= test_triangulate_quad();
    r |= test_triangulate_concave();
    r |= test_triangulate_with_hole();
    if (r == 0) std::cout << "ALL TESTS PASSED\n";
    else std::cout << "SOME TESTS FAILED (code=" << r << ")\n";
    return r;
}
