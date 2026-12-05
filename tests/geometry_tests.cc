// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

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

    "vertex_split_predicate_counts_matching_corners"_test = [] {
        const auto mesh = PolygonMesh({{0,0,0},{1,0,0},{1,1,0},{0,1,0}}, {{0,1,2},{2,3,0}});
        // Share vertex 2 across both faces, but split vertex 0 at the seam.
        const auto split = mesh.vertexSplit([](int corner, int representative) {
            return corner == 3 && representative == 2;
        });
        expect(split.c2r == std::vector<int>({0, 1, 2, 2, 3, 4}));
        expect(split.r2t == std::vector<int>({0, 1, 2, 3, 0}));
        expect(split.n_c == std::vector<int>({1, 1, 2, 1, 1}));
    };

    "bounding_volume_hierarchy_refit_and_overlap"_test = [] {
        const std::array ids{0, 1, 2, 3, 4, 5, 6, 7};
        std::array<BoundingBox, ids.size()> boxes;
        auto bounds = [](float min, float max) {
            BoundingBox result;
            result |= Vec3(min, 0, 0);
            result |= Vec3(max, 1, 1);
            return result;
        };
        for (auto i : ids)
            boxes[i] = bounds(2.0f * i, 2.0f * i + 1);
        BoundingVolumeHierarchy<int> tree(ids.begin(), ids.end(), [&](int i) { return boxes[i]; });
        auto overlapping = [&](const auto& bvh) {
            std::vector<int> result;
            bvh.visitOverlaps(bounds(3, 7), [&](int i) { result.push_back(i); });
            std::sort(result.begin(), result.end());
            return result;
        };
        expect(overlapping(tree) == std::vector<int>({1, 2, 3}));
        auto copy = tree;
        auto moved = std::move(copy);
        boxes[0] = bounds(4, 5);
        boxes[2] = bounds(16, 17);
        moved.refit();
        expect(overlapping(moved) == std::vector<int>({0, 1, 3}));
        const auto rayHit = moved.intersect(Vec3(-1, 0.5f, 0.5f), Vec3(1, 0, 0));
        expect(rayHit && rayHit->first == 1);
    };

    "dynamic_array_basic"_test = [] {
        // Use PolygonMesh which initializes vertex property "position"
        PolygonMesh mesh;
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
        hotfish::DynamicAttributeSet da;
        da.addProperty<Vec3>("position");

        // addVertices from a vector
        std::vector<Vec3> verts = {Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{2, 2, 1}};
        // use Mutator::addVertex repeatedly to avoid templated insert
        PolygonMesh mesh;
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
        PolygonMesh mesh;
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
        PolygonMesh mesh;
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
        PolygonMesh mesh;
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
        PolygonMeshData data;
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

        PolygonMesh mesh2(data);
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
        auto m1 = PolygonMesh({ {0, 0, 0}, {10, 0, 0}, {10, 0.000001, 0}, {0, 0.000001, 0} }, { { 0,1,2,3 } });
        auto [t1, p1] = m1.triangulate();
        expect(t1.size() == 2_i);
        auto m2 = PolygonMesh({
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
        auto m = PolygonMesh({{0,0,0},{1,0,0},{1,1,0},{0,1,0}}, {{0,1,2},{2,3,0}});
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

    "polygon_intersect"_test = [] {
        // 1) simple convex polygon: unit quad in z=0
        PolygonMesh m({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
                      {{0, 1, 2, 3}});

        // polygon 0 is the quad
        auto poly = m.poly(0);

        // ray straight down from z=1 through (0.5,0.5)
        {
            Vec3 origin{0.5f, 0.5f, 1.0f};
            Vec3 dir{0.0f, 0.0f, -1.0f};

            auto t = poly.intersect(origin, dir, 100.0f);
            expect((bool)t) << "expected hit on simple quad";
            expect(std::abs(t.value() - 1.0f) < 1e-5f)
                << "expected t=1, got " << t.value();
        }

        // 2) miss: above (1.5, 0.5) -> outside quad
        {
            Vec3 origin{1.5f, 0.5f, 1.0f};
            Vec3 dir{0.0f, 0.0f, -1.0f};
            auto t = poly.intersect(origin, dir, 100.0f);
            expect(!t) << "ray should have missed polygon";
        }

        // 3) polygon with a hole: outer square 2x2, inner square 0.5x0.5
        // outer verts (ccw): ( -1,-1 ), ( 1,-1 ), ( 1,1 ), ( -1,1 )
        // inner loop (hole): ( -0.25,-0.25 ), ( -0.25,0.25 ), ( 0.25,0.25 ), (
        // 0.25,-0.25 )
        PolygonMesh mh(
            {
                {-1, -1, 0},
                {1, -1, 0},
                {1, 1, 0},
                {-1, 1, 0},  // 0..3 outer
                {-0.25f, -0.25f, 0},
                {-0.25f, 0.25f, 0},
                {0.25f, 0.25f, 0},
                {0.25f, -0.25f, 0}  // 4..7 inner
            },
            {{0, 1, 2, 3}});
        {
            auto ed = mh.beginEdit();
            // add inner loop to polygon 0
            ed.addLoop(mh.poly(0), {4, 5, 6, 7});
        }
        auto holePoly = mh.poly(0);

        // 3a) ray through outer region (e.g. 0.8,0) should hit
        {
            Vec3 origin{0.8f, 0.0f, 2.0f};
            Vec3 dir{0.0f, 0.0f, -1.0f};
            auto t = holePoly.intersect(origin, dir, 100.0f);
            expect(t.has_value()) << "expected hit on polygon outside the hole";
            expect(std::abs(t.value() - 2.0f) < 1e-5f);
        }

        // 3b) ray through the hole center (0,0) should NOT hit
        {
            Vec3 origin{0.0f, 0.0f, 2.0f};
            Vec3 dir{0.0f, 0.0f, -1.0f};
            auto t = holePoly.intersect(origin, dir, 100.0f);
            expect(!t) << "ray through hole should have been rejected";
        }

        // 4) backface / wrong side: same quad as (1), but shoot up
        // {
        //     Vec3 origin{0.5f, 0.5f, -1.0f};
        //     Vec3 dir{0.0f, 0.0f, 1.0f};
        //     auto t = poly.intersect(origin, dir, 100.0f);
        //     expect(!t) << "ray from back side should not hit with current "
        //                   "implementation";
        // }
        // Removed test case: polygon intersection assumes two-sided

        // 5) skewed ray: start off to the side, aim at the quad
        {
            Vec3 origin{-1.0f, 0.5f, 1.0f};
            // aim at point (0.5,0.5,0)
            Vec3 target{0.5f, 0.5f, 0.0f};
            Vec3 dir = normalize(target - origin);

            auto t = poly.intersect(origin, dir, 100.0f);
            expect(t.has_value()) << "skewed ray should hit";
            // check that hit is near z=0
            Vec3 hit = origin + dir * t.value();
            expect(std::abs(hit.z) < 1e-4f)
                << "skewed ray hit should lie on polygon plane, got z="
                << hit.z;
            // and that x,y are inside
            expect(hit.x > -1e-4f && hit.x < 1.0f + 1e-4f);
            expect(hit.y > -1e-4f && hit.y < 1.0f + 1e-4f);
        }
    };
}
