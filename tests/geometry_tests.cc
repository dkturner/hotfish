#include <iostream>
#include <vector>
#include <algorithm>
#include <set>

#include <memory>
#include <algorithm>
#include <hotfish/geometry.hpp>

#include "ut.hpp"

using namespace hotfish::geom;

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
            if (num < eps)
                return false;  // parallel and outside (or just grazing)
            continue;          // parallel and inside
        }

        double t = num / den;
        if (den < 0) {  // entering
            if (t > tmin) tmin = t;
        } else {  // leaving
            if (t < tmax) tmax = t;
        }
        if (tmin - tmax > eps) return false;  // completely outside
    }
    return (tmax - tmin) >
           eps;  // some portion of AB is inside the convex polygon
}

int main() {
    using namespace boost::ut;

    "dynamic_array_basic"_test = [] {
        // Use SurfaceMesh which initializes vertex property "position"
        SurfaceMesh mesh;
        auto mut = mesh.beginEdit();
        auto v0 = mut.addVertex(Vec3{1.0f, 2.0f, 3.0f});
        auto v1 = mut.addVertex(Vec3{4.0f, 5.0f, 6.0f});
        expect(mesh.numVertices() == 2_i) << "wrong number of vertices";

        const Vec3* data = mesh.vertices.data<Vec3>("position");
        expect(data != nullptr) << "mesh vertices have no position attribute";
        expect(data[0].x == 1.0_f) << "mesh vertices set incorrectly";
        expect(data[1].z == 6.0_f) << "mesh vertices set incorrectly";

        // resize vertices via mutator
        {
            auto mut2 = mesh.beginEdit();
            mut2.addVertex(Vec3{0, 0, 0});
        }
        expect(mesh.numVertices() == 3_i) << "resized mesh has wrong number of vertices";
    };

    "add_vertices_and_append"_test = [] {
        DynamicArray da;
        da.addProperty<Vec3>("position");

        // addVertices from a vector
        std::vector<Vec3> verts = {Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{2, 2, 1}};
        // use Mutator::addVertex repeatedly to avoid templated insert
        SurfaceMesh mesh;
        {
            auto mut = mesh.beginEdit();
            for (size_t i = 0; i < verts.size(); ++i) {
                auto v = mut.addVertex(verts[i]);
                expect(v.index() - i == 0_i) << "bad index";
            }
            // add a single triangular face 0,1,2
            mut.addPoly(0, 1, 2);
        }

        expect(mesh.numVertices() == 3_i) << "wrong number of vertices after edit";
        expect(mesh.numPolygons() == 1_i) << "wrong number of polys after edit";

        // triangulate the single face and expect one triangle matching 0,1,2
        auto [tris, pis] = mesh.triangulate();
        expect(tris.size() == 1_i) << "wrong number of triangles after triangulate";
        const auto& t = tris[0];
        expect(t.i0 + t.i1 + t.i2 == 3_i and t.i1 - t.i2 != 0_i) << "bad triangulation";
    };

    "index_iterator"_test = [] {
        // map function doubles the index
        auto mapfn = [](int i) { return i * 2; };
        using It = IndexIterator<int, decltype(mapfn)>;
        It it(0, mapfn);
        expect(*it == 0_i) << "IndexIterator initial value wrong";
        ++it;
        expect(*it == 2_i) << "IndexIterator increment wrong";
        it += 3;
        expect(*it == 8_i) << "IndexIterator += wrong";

        It it2 = it + 2;
        expect(*it2 == 12_i) << "IndexIterator + wrong";
    };

    "triangulate_triangle"_test = [] {
        SurfaceMesh mesh;
        {
            auto mut = mesh.beginEdit();
            mut.addVertex(Vec3{0, 0, 0});
            mut.addVertex(Vec3{1, 0, 0});
            mut.addVertex(Vec3{0, 1, 0});
            mut.addPoly(0, 1, 2);
        }
        auto [tris, pis] = mesh.triangulate();
        expect(tris.size() == 1_i) << "bad triangulation";
    };

    "triangulate_quad"_test = [] {
        SurfaceMesh mesh;
        {
            auto mut = mesh.beginEdit();
            mut.addVertex(Vec3{0, 0, 0});
            mut.addVertex(Vec3{1, 0, 0});
            mut.addVertex(Vec3{1, 1, 0});
            mut.addVertex(Vec3{0, 1, 0});
            mut.addPoly(0, 1, 2, 3);
        }
        auto [tris, pis] = mesh.triangulate();
        expect(tris.size() == 2_i) << "wrong number of triangles";
        // check the triangles reference the four corners
        std::set<int> verts;
        for (auto& t : tris) {
            verts.insert(t.i0);
            verts.insert(t.i1);
            verts.insert(t.i2);
        }
        expect(verts.size() == 4_i) << "not all corners used in triangulation";
    };

    "triangulate_concave"_test = [] {
        // concave polygon shaped like arrow
        SurfaceMesh mesh;
        {
            auto mut = mesh.beginEdit();
            mut.addVertex(Vec3{0, 0, 0});     // 0
            mut.addVertex(Vec3{2, 0, 0});     // 1
            mut.addVertex(Vec3{2, 1, 0});     // 2
            mut.addVertex(Vec3{1, 0.5f, 0});  // 3 (indent)
            mut.addVertex(Vec3{0, 1, 0});     // 4
            mut.addPoly(0, 1, 2, 3, 4);
        }
        auto [tris, pis] = mesh.triangulate();
        expect(!tris.empty()) << "no triangles in triangulation";
        // ensure all vertices are covered by triangles
        std::set<int> verts;
        for (auto& t : tris) {
            verts.insert(t.i0);
            verts.insert(t.i1);
            verts.insert(t.i2);
        }
        expect(verts.size() == 5_i) << "not all vertices used in triangulation";
    };

    "triangulate_with_hole"_test = [] {
        SurfaceMeshData data;
        data.vertices.append().set<Vec3>("position", Vec3{-1, -1, 0});
        data.vertices.append().set<Vec3>("position", Vec3{1, -1, 0});
        data.vertices.append().set<Vec3>("position", Vec3{1, 1, 0});
        data.vertices.append().set<Vec3>("position", Vec3{-1, 1, 0});
        data.vertices.append().set<Vec3>("position", Vec3{-0.25f, -0.25f, 0});
        data.vertices.append().set<Vec3>("position", Vec3{0.25f, -0.25f, 0});
        data.vertices.append().set<Vec3>("position", Vec3{0.25f, 0.25f, 0});
        data.vertices.append().set<Vec3>("position", Vec3{-0.25f, 0.25f, 0});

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
        auto [tris, pis] = mesh2.triangulate();
        expect(!tris.empty()) << "no triangles in triangulation";
        // ensure hole vertices are not used as part of outer fill (they should
        // be used in triangulation but not as outer boundary) (exploit the fact
        // that everything is in the Z=0 plane to make it easier)
        auto inner_poly = std::vector<Vec2>({{-0.25f, -0.25f},
                                             {0.25f, -0.25f},
                                             {0.25f, 0.25f},
                                             {-0.25f, 0.25f}});
        auto v = data.positions();
        auto c2v = data.c2v();
        for (auto& t : tris) {
            expect(
                !segment_intersects_convex({v[c2v[t.i0]].x, v[c2v[t.i0]].y},
                                           {v[c2v[t.i1]].x, v[c2v[t.i1]].y}, inner_poly) and
                !segment_intersects_convex({v[c2v[t.i1]].x, v[c2v[t.i1]].y},
                                           {v[c2v[t.i2]].x, v[c2v[t.i2]].y}, inner_poly) and
                !segment_intersects_convex({v[c2v[t.i2]].x, v[c2v[t.i2]].y},
                                           {v[c2v[t.i0]].x, v[c2v[t.i0]].y}, inner_poly))
                << "triangulation edge penetrates hole in polygon";
        }
        std::set<int> verts;
        for (auto& t : tris) {
            verts.insert(t.i0);
            verts.insert(t.i1);
            verts.insert(t.i2);
        }
        // all 8 vertices should appear in the triangulation mapping
        expect(verts.size() == 8_i) << "not all corners used in triangulation";
        expect(mesh2.loop(0).isInterior() == false) << "outer loop marked as interior";
        expect(mesh2.loop(1).isInterior() == true) << "inner loop not marked as interior";
    };

    "complex_triangulation"_test = [] {
        auto m1 = SurfaceMesh({ {0, 0, 0}, {10, 0, 0}, {10, 0.000001, 0}, {0, 0.000001, 0} }, { { 0,1,2,3 } });
        auto [t1, p1] = m1.triangulate();
        expect(t1.size() == 2_i);
        auto m2 = SurfaceMesh({
            {0, 3, 0}, {0.7, 0.7, 0}, {3, 0, 0}, {0.7, -0.7, 0}, {0, -3, 0}, {-0.7, -0.7, 0}, {-3, 0, 0}, {-0.7, 0.7, 0},  // star pts
            {0.0, 0.8, 0}, {0.4, 0.0, 0}, {0.0, -0.8, 0}, {-0.4, 0.0, 0}
        },
        { {0,1,2,3,4,5,6,7 } });
        {
            auto e = m2.beginEdit();
            e.addLoop(m2.poly(0), { 10,9,8,11 });
        }
        auto [t2, p2] = m2.triangulate();
        auto inner_poly = std::vector<Vec2>({{0.0f, 0.8f},
                                             {0.4f, 0.0f},
                                             {0.0f, -0.8f},
                                             {-0.4f, 0.0f}});
        auto v2 = m2.positions();
        auto c2v2 = m2.c2v();
        for (auto& t : t2) {
            expect(!segment_intersects_convex({v2[c2v2[t.i0]].x, v2[c2v2[t.i0]].y},
                                              {v2[c2v2[t.i1]].x, v2[c2v2[t.i1]].y},
                                              inner_poly) and
                   !segment_intersects_convex({v2[c2v2[t.i1]].x, v2[c2v2[t.i1]].y},
                                              {v2[c2v2[t.i2]].x, v2[c2v2[t.i2]].y},
                                              inner_poly) and
                   !segment_intersects_convex({v2[c2v2[t.i2]].x, v2[c2v2[t.i2]].y},
                                              {v2[c2v2[t.i0]].x, v2[c2v2[t.i0]].y},
                                              inner_poly))
                << "triangulation edge penetrates hole in polygon";
        }
    };

    "edges"_test = [] {
        auto m = SurfaceMesh({{0,0,0},{1,0,0},{1,1,0},{0,1,0}}, {{0,1,2},{2,3,0}});
        expect(m.numEdges() == 5_i) << "wrong edge count";
        {
            auto ed = m.beginEdit();
            auto v3 = ed.addVertex({0.5,1.5,0}).index();
            ed.addPoly(2, v3, 3);
        }
        expect(m.numVertices() == 5_i) << "addVertex resulted in wrong number of vertices";
        expect(m.numPolygons() == 3_i) << "addPoly resulted in wrong number of polys";
        expect(m.numEdges() == 7_i) << "addPoly resulted in incorrect edges";
        expect(m.corner(3).opp().index() == 8_i) << "addPoly mismatched half-edges";
    };
}
