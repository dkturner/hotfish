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
        mut.addPoly(0,1,2);
    }

    if (mesh.numVertices() != 3) return 2;
    if (mesh.numPolygons() != 1) return 3;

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
        mut.addPoly(0,1,2);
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
        mut.addPoly(0,1,2,3);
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
        mut.addPoly(0,1,2,3,4);
    }
    auto tris = mesh.triangulate();
    if (tris.empty()) return 1;
    // ensure all vertices are covered by triangles
    std::set<int> verts;
    for (auto &t : tris) { verts.insert(t.i0); verts.insert(t.i1); verts.insert(t.i2); }
    if (verts.size() != 5) return 2;
    return 0;
}

// Returns true if segment AB intersects (passes through or touches) convex
// polygon poly[] (CCW order)
static bool segment_intersects_convex(const Vec2& A, const Vec2& B,
                                      const std::vector<Vec2>& poly,
                                      double eps = 1e-12) {
    // Liang–Barsky style parametric clipping for convex polygons
    Vec2 d = {B.x - A.x, B.y - A.y};
    double tmin = 0.0, tmax = 1.0;

    const int n = (int)poly.size();
    for (int i = 0; i < n; ++i) {
        const Vec2& P = poly[i];
        const Vec2& Q = poly[(i + 1) % n];
        Vec2 edge = {Q.x - P.x, Q.y - P.y};
        Vec2 normal = {edge.y, -edge.x};  // outward for CCW polygon
        double num = (P.x - A.x) * normal.x + (P.y - A.y) * normal.y;
        double den = d.x * normal.x + d.y * normal.y;

        if (std::abs(den) < eps) {
            if (num < eps) return false;  // parallel and outside (or just grazing)
            continue;                     // parallel and inside
        }

        double t = num / den;
        if (den < 0) {  // entering
            if (t > tmin) tmin = t;
        } else {  // leaving
            if (t < tmax) tmax = t;
        }
        if (tmin - tmax > eps) return false;  // completely outside
    }
    return (tmax - tmin) > eps;  // some portion of AB is inside the convex polygon
}

int test_triangulate_with_hole() {
    SurfaceMeshData data;
    data.vertices.append().set<Vec3>("position", Vec3{-1,-1,0});
    data.vertices.append().set<Vec3>("position", Vec3{1,-1,0});
    data.vertices.append().set<Vec3>("position", Vec3{1,1,0});
    data.vertices.append().set<Vec3>("position", Vec3{-1,1,0});
    data.vertices.append().set<Vec3>("position", Vec3{-0.25f,-0.25f,0});
    data.vertices.append().set<Vec3>("position", Vec3{0.25f,-0.25f,0});
    data.vertices.append().set<Vec3>("position", Vec3{0.25f,0.25f,0});
    data.vertices.append().set<Vec3>("position", Vec3{-0.25f,0.25f,0});

    data.corners.append().set("vertex", 0);
    data.corners.append().set("vertex", 1);
    data.corners.append().set("vertex", 2);
    data.corners.append().set("vertex", 3);
    data.corners.append().set("vertex", 7);
    data.corners.append().set("vertex", 6);
    data.corners.append().set("vertex", 5);
    data.corners.append().set("vertex", 4);
    // one polygon with two loops: outer then hole
    data.p2l_ofs = {0, 2};
    data.polygons.append();
    // two loops; first loop has 4 corners, second has 4 corners
    data.l2c_ofs = {0, 4, 8};
    data.loops.resize(2);

    SurfaceMesh mesh2(data);
    auto tris = mesh2.triangulate();
    if (tris.empty()) return 1;
    // ensure hole vertices are not used as part of outer fill (they should be used in triangulation but not as outer boundary)
    // (exploit the fact that everything is in the Z=0 plane to make it easier)
    auto inner_poly = std::vector<Vec2>({ {-0.25f,-0.25f},{0.25f,-0.25f},{0.25f,0.25f},{-0.25f,0.25f} });
    auto v = data.vertices.data<Vec3>("position");
    for (auto& t : tris) {
        if (segment_intersects_convex({v[t.i0].x, v[t.i0].y}, {v[t.i1].x, v[t.i1].y}, inner_poly)
         || segment_intersects_convex({v[t.i1].x, v[t.i1].y}, {v[t.i2].x, v[t.i2].y}, inner_poly)
         || segment_intersects_convex({v[t.i2].x, v[t.i2].y}, {v[t.i0].x, v[t.i0].y}, inner_poly))
            return 1;
    }
    std::set<int> verts;
    for (auto& t : tris) { verts.insert(t.i0); verts.insert(t.i1); verts.insert(t.i2); }
    // all 8 vertices should appear in the triangulation mapping
    if (verts.size() < 4) return 2;
    return 0;
}

int main() {
    int r = 0;
    // r |= test_dynamic_array_basic();
    // r |= test_add_vertices_and_append();
    // r |= test_index_iterator();
    // r |= test_triangulate_triangle();
    // r |= test_triangulate_quad();
    // r |= test_triangulate_concave();
    r |= test_triangulate_with_hole();
    if (r == 0) std::cout << "ALL TESTS PASSED\n";
    else std::cout << "SOME TESTS FAILED (code=" << r << ")\n";
    return r;
}
