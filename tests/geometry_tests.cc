// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <iostream>
#include <array>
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
static bool segment_intersects_convex(const Vec2f& A, const Vec2f& B,
                                      const std::vector<Vec2f>& poly,
                                      double eps = 1e-12) {
    // Liang–Barsky style parametric clipping for convex polygons
    Vec2f d = {B.x - A.x, B.y - A.y};
    double tmin = 0.0, tmax = 1.0;

    const int n = (int)poly.size();
    for (int i = 0; i < n; ++i) {
        const Vec2f& P = poly[i];
        const Vec2f& Q = poly[(i + 1) % n];
        Vec2f edge = {Q.x - P.x, Q.y - P.y};
        Vec2f normal = {edge.y, -edge.x};  // outward for CCW polygon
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

static PolygonMesh shiftedCube(Vec3f offset) {
    auto mesh = PolygonMesh::cuboid();
    for (int i = 0; i < mesh.numVertices(); ++i)
        mesh.positions()[i] += offset;
    return mesh;
}

static double signedVolume(const TriangleMesh& mesh) {
    double volume = 0;
    for (int i = 0; i < mesh.numTriangles(); ++i) {
        const auto t = mesh.triangle(i);
        volume += dot(t.v0(), cross(t.v1(), t.v2())) / 6.0;
    }
    return volume;
}

int main() {
    using namespace boost::ut;

    "spline_basis_at_knots_and_endpoints"_test = [] {
        auto s = BSplineSurface::rectangle(2, 3, {2, 2}, {3, 2});
        s.insertKnotU(.5f);
        for (float u : {0.f, .25f, .5f, 1.f}) {
            for (float v : {0.f, .5f, 1.f}) {
                std::array<double, 6> sums{};
                for (auto w : s.basis(u, v)) {
                    expect(w.index < s.controlPoints().size());
                    size_t i = 0;
                    for (auto x : {w.value, w.du, w.dv, w.duu, w.duv, w.dvv}) sums[i++] += x;
                }
                expect(std::abs(sums[0] - 1) < 1e-6);
                for (size_t i = 1; i < sums.size(); ++i) expect(std::abs(sums[i]) < 1e-5);
                auto p = s.derivatives(u, v);
                expect(std::abs(p.position[0] - 2*u) < 1e-6);
                expect(std::abs(p.position[1] - 3*v) < 1e-6);
                expect(std::abs(p.du[0] - 2) < 1e-6);
                expect(std::abs(p.dv[1] - 3) < 1e-6);
            }
        }
        auto knots = s.knotsU();
        knots[s.shape()[0] - 1] = 1.f;
        expect(throws<std::invalid_argument>([&] {
            (void)BSplineSurface(s.controlPoints(), knots, s.knotsV(), s.degree());
        }));
    };

    "solid_mesh_edits"_test = [] {
        const auto a = PolygonMesh::cuboid();
        const auto b = shiftedCube({0.5f, 0, 0});
        auto edit = MeshEdit{a};
        edit = edit | b;
        expect(std::abs(signedVolume(edit.finish().toTriangleMesh()) - 1.5) < 1e-6);
        expect(throws<std::logic_error>([&] { (void)edit.finish(); }));
        const auto triangles = a.toTriangleMesh();
        expect(std::abs(signedVolume((triangles.edit() & b).finish()) - 0.5) < 1e-6);
        const auto chained = ((triangles.edit() | b) - b.toTriangleMesh()).finish();
        expect(std::abs(signedVolume(chained) - 0.5) < 1e-6);
        expect(chained.vertices.attributeIsType<Vec2f>("texcoord"));
        expect(chained.vertices.attributeIsType<int>("topology_vertex"));
        expect(std::abs(signedVolume(a.toTriangleMesh()) - 1.0) < 1e-6);
    };

    "solid_mesh_contact_and_provenance"_test = [] {
        const auto cube = PolygonMesh::cuboid();
        const auto adjacent = shiftedCube({1, 0, 0});
        const auto touching = (cube.edit() | adjacent).finish().toTriangleMesh();
        expect(std::abs(signedVolume(touching) - 2.0) < 1e-6);
        expect(std::abs(signedVolume((touching.edit() - adjacent).finish()) - 1.0) < 1e-6);
        expect((cube.edit() & adjacent).finish().numPolygons() == 0_i);
        expect((cube.edit() - cube).finish().numPolygons() == 0_i);
        for (const Vec3f offset : {Vec3f{1, 1, 0}, Vec3f{1, 1, 1}, Vec3f{2, 0, 0}}) {
            const auto disjoint = (cube.edit() | shiftedCube(offset)).finish();
            expect(std::abs(signedVolume(disjoint.toTriangleMesh()) - 2.0) < 1e-6);
        }

        auto inner = cube.toTriangleMesh();
        inner.vertices.deleteProperty("normal");
        auto uv = inner.vertices.property<Vec2f>("texcoord");
        const Vec2f expectedUV{0.25f, 0.75f};
        std::fill(uv.begin(), uv.end(), expectedUV);
        auto ids = inner.triangles.addProperty<int>("material_id");
        std::fill(ids.begin(), ids.end(), 17);
        auto cavity = meshBoolean(PolygonMesh::cuboid(2, 2, 2), inner, BooleanOp::difference);
        expect(std::abs(signedVolume(cavity.mesh.toTriangleMesh()) - 7.0) < 1e-6);
        expect(cavity.faceOrigins.size() == static_cast<std::size_t>(cavity.mesh.numPolygons()));
        const auto* materials = cavity.mesh.polygons.data<int>("material_id");
        const auto* normals = cavity.mesh.corners.data<Vec3f>("normal");
        const auto* texcoords = cavity.mesh.corners.data<Vec2f>("texcoord");
        expect((materials && normals && texcoords) >> fatal);
        bool foundCavityFace = false;
        for (std::size_t i = 0; i < cavity.faceOrigins.size(); ++i) {
            const auto& origin = cavity.faceOrigins[i];
            if (origin.operand == MeshOperand::right) {
                foundCavityFace = true;
                expect((origin.reversed && origin.face >= 0 && origin.face < inner.numTriangles()) >> fatal);
                expect(materials[i] == 17_i);
                const auto source = inner.triangle(origin.face);
                const auto inward = normalize(cross(source.v2() - source.v0(), source.v1() - source.v0()));
                const auto loop = cavity.mesh.p2l_ofs[i];
                for (int corner = cavity.mesh.l2c_ofs[loop]; corner < cavity.mesh.l2c_ofs[loop + 1]; ++corner) {
                    expect(dot(normals[corner], inward) > 0.999f);
                    expect(texcoords[corner].x == expectedUV.x && texcoords[corner].y == expectedUV.y);
                }
            }
        }
        expect(foundCavityFace);
    };

    "mesh_edit_rejects_open_and_reversed_solids"_test = [] {
        const auto solid = PolygonMesh::cuboid();
        auto edit = solid.edit();
        const auto open = PolygonMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {{0, 1, 2}});
        expect(throws<std::invalid_argument>([&] { (void)(edit | open); }));
        expect(edit.finish().numPolygons() == 6_i);
        auto reversed = solid.toTriangleMesh();
        for (int i = 0; i < reversed.numTriangles(); ++i)
            std::swap(reversed.indices()[i][0], reversed.indices()[i][1]);
        expect(throws<std::invalid_argument>([&] { (void)(solid.edit() | reversed); }));
    };

    "mesh_bvh_includes_only_or_last_primitive"_test = [] {
        const PolygonMesh mesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {{0, 1, 2}});
        const auto triangle = mesh.toTriangleMesh();
        auto polygonTree = mesh.boundingVolumeHierarchy();
        auto triangleTree = triangle.boundingVolumeHierarchy();
        auto polygonHit = polygonTree.intersect({0.25f, 0.25f, 1}, {0, 0, -1});
        auto triangleHit = triangleTree.intersect({0.25f, 0.25f, 1}, {0, 0, -1});
        expect(polygonHit && polygonHit->first.index() == 0);
        expect(triangleHit && triangleHit->first.index() == 0);
        expect(!PolygonMesh{}.boundingVolumeHierarchy().intersect({0, 0, 1}, {0, 0, -1}));
        expect(!TriangleMesh{}.boundingVolumeHierarchy().intersect({0, 0, 1}, {0, 0, -1}));
    };

    "affine_mesh_edit_preserves_orientation"_test = [] {
        const auto cube = PolygonMesh::cuboid();
        auto source = cube.edit();
        const auto mirrored = source.scale({-2, 3, 4}).translate({10, 0, 0}).finish();
        expect(std::abs(mirrored.signedVolume() - 24.0) < 1e-6);
        expect(mirrored.validateSolid().valid());
        expect(mirrored.bounds().min.x == 9.0_f);
        expect(mirrored.bounds().max.x == 11.0_f);
        expect(throws<std::invalid_argument>([&] { (void)source.scale({1, 0, 1}); }));
        expect(source.finish().signedVolume() == 1.0);
        const auto inverted = cube.toTriangleMesh().edit().flipOrientation().finish();
        expect(inverted.signedVolume() == -1.0);
        expect(!inverted.validateSolid().valid());
        expect(inverted.edit().orientSolid().finish().signedVolume() == 1.0);
    };

    "catmull_clark_cube"_test = [] {
        const auto cube = PolygonMesh::cuboid();
        SubdivisionOptions options;
        options.limitSurface = false;
        const auto result = subdivideMesh(cube, options);
        const auto& mesh = result.mesh;
        expect(mesh.numVertices() == 26_i);
        expect(mesh.numPolygons() == 24_i);
        expect(mesh.numCorners() == 96_i);
        // Closed and manifold: V - E + F = 2 with every edge shared by two quads.
        expect(mesh.numEdges() == 48_i);
        const auto* positions = mesh.positions();
        // Source vertices keep their indices and move to the classic Catmull-Clark position.
        for (int v = 0; v < 8; ++v)
            for (int i = 0; i < 3; ++i)
                expect(std::abs(std::abs(positions[v][i]) - 5.0f / 18) < 1e-6f) << v;
        int edgePoints = 0, facePoints = 0;
        for (int v = 8; v < mesh.numVertices(); ++v) {
            std::array<float, 3> sorted{std::abs(positions[v].x), std::abs(positions[v].y), std::abs(positions[v].z)};
            std::ranges::sort(sorted);
            edgePoints += sorted[0] < 1e-6f && std::abs(sorted[1] - 0.375f) < 1e-6f && std::abs(sorted[2] - 0.375f) < 1e-6f;
            facePoints += sorted[1] < 1e-6f && std::abs(sorted[2] - 0.5f) < 1e-6f;
        }
        expect(edgePoints == 12_i && facePoints == 6_i);
        // The vertex weights rebuild every position from the source vertices.
        const auto& rows = result.vertexWeights;
        expect(rows.size() == mesh.numVertices());
        for (int v = 0; v < rows.size(); ++v) {
            float total = 0;
            Vec3f rebuilt;
            for (int k = rows.offsets[v]; k < rows.offsets[v + 1]; ++k) {
                total += rows.weights[k];
                auto term = cube.positions()[rows.sources[k]];
                term *= rows.weights[k];
                rebuilt += term;
            }
            expect(std::abs(total - 1) < 1e-6f) << v;
            expect((rebuilt - positions[v]).norm() < 1e-6f) << v;
        }
        // Child polygons keep their source polygon's attributes.
        const auto* sharp = mesh.polygons.data<Boolean>("sharp");
        expect(sharp && std::all_of(sharp, sharp + mesh.numPolygons(), [](Boolean b) { return bool(b); }));
        expect(mesh.corners.hasProperty("texcoord"));
        expect(cube.edit().subdivide(options).finish().numVertices() == 26_i);
    };

    "subdivision_limit_surface_is_stable"_test = [] {
        // Points on the limit surface stay put under further subdivision, so the first vertices of two
        // steps match one step, on a closed surface and along open boundaries.
        auto grid = PolygonMesh({{0, 0, 0}, {1, 0, 0.3f}, {2, 0, 0}, {0, 1, 0.2f}, {1, 1, 0.9f}, {2, 1, 0.1f},
                                 {0, 2, 0}, {1, 2, 0.4f}, {2, 2, 0}},
                                {{0, 1, 4, 3}, {1, 2, 5, 4}, {3, 4, 7, 6}, {4, 5, 8, 7}});
        for (const auto& source : {grid, PolygonMesh::cuboid(1, 2, 3)}) {
            for (const bool keepCorners : {false, true}) {
                SubdivisionOptions one, two;
                one.keepCorners = two.keepCorners = keepCorners;
                two.levels = 2;
                const auto a = subdivideMesh(source, one).mesh;
                const auto b = subdivideMesh(source, two).mesh;
                for (int v = 0; v < a.numVertices(); ++v)
                    expect((a.positions()[v] - b.positions()[v]).norm() < 1e-5f) << v << keepCorners;
            }
        }
        // Blender's sharp corner patches place a smooth corner where three steps would.
        SubdivisionOptions patched;
        patched.cornerPatchLevel = 3;
        SubdivisionOptions three;
        three.levels = 3;
        three.limitSurface = false;
        expect((subdivideMesh(grid, patched).mesh.positions()[0] - subdivideMesh(grid, three).mesh.positions()[0])
                   .norm() < 1e-6f);
    };

    "subdivision_boundaries_and_bilinear"_test = [] {
        const auto quad = PolygonMesh({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, {{0, 1, 2, 3}});
        SubdivisionOptions options;
        options.limitSurface = false;
        // A corner follows the boundary curve: (1, 6, 1) / 8 of its neighbors and itself.
        auto p = subdivideMesh(quad, options).mesh.positions()[0];
        expect(std::abs(p.x - 0.125f) < 1e-6f && std::abs(p.y - 0.125f) < 1e-6f);
        options.keepCorners = true;
        p = subdivideMesh(quad, options).mesh.positions()[0];
        expect(p.x == 0.0_f && p.y == 0.0_f);
        options.scheme = SubdivisionScheme::bilinear;
        options.limitSurface = true;
        const auto bilinear = subdivideMesh(quad, options).mesh;
        expect(bilinear.numVertices() == 9_i);
        for (int v = 0; v < 4; ++v) expect((bilinear.positions()[v] - quad.positions()[v]).norm() == 0.0_f);
        const auto* last = bilinear.positions() + 8; // the face point
        expect(last->x == 0.5_f && last->y == 0.5_f);
        expect(throws<std::invalid_argument>([] {
            const std::vector<Vec3f> points{{0, 0, 0}, {3, 0, 0}, {3, 3, 0}, {0, 3, 0},
                                           {1, 1, 0}, {1, 2, 0}, {2, 2, 0}, {2, 1, 0}};
            const std::vector<std::vector<std::vector<int>>> faces{{{0, 1, 2, 3}, {4, 5, 6, 7}}};
            (void)subdivideMesh(PolygonMesh::fromLoops(points, faces));
        }));
        options.levels = 0;
        const auto unchanged = subdivideMesh(quad, options);
        expect(unchanged.mesh.numVertices() == 4_i && unchanged.vertexWeights.size() == 4);
    };

    "subdivision_attributes"_test = [] {
        // A 2x2 grid whose UVs follow the positions, except at the center vertex.
        auto grid = PolygonMesh({{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0}, {1, 1, 0}, {2, 1, 0},
                                 {0, 2, 0}, {1, 2, 0}, {2, 2, 0}},
                                {{0, 1, 4, 3}, {1, 2, 5, 4}, {3, 4, 7, 6}, {4, 5, 8, 7}});
        auto uv = grid.corners.addProperty<Vec2f>("texcoord");
        auto tag = grid.corners.addProperty<int>("tag");
        auto id = grid.vertices.addProperty<int>("id");
        auto material = grid.polygons.addProperty<int>("material");
        auto sharp = grid.edges.addProperty<Boolean>("sharp");
        for (int c = 0; c < grid.numCorners(); ++c) {
            const auto p = grid.positions()[grid.c2v()[c]];
            uv[c] = grid.c2v()[c] == 4 ? Vec2f(0.6f, 0.5f) : Vec2f(p.x / 2, p.y / 2);
            tag[c] = 100 + c;
        }
        for (int v = 0; v < grid.numVertices(); ++v) id[v] = v;
        for (int f = 0; f < grid.numPolygons(); ++f) material[f] = 10 + f;
        sharp[grid.c2e[0]] = true; // the boundary edge from vertex 0 to vertex 1

        auto centerUvs = [](const PolygonMesh& mesh) {
            std::vector<Vec2f> result;
            const auto* values = mesh.corners.data<Vec2f>("texcoord");
            for (int c = 0; c < mesh.numCorners(); ++c)
                if (mesh.c2v()[c] == 4) result.push_back(values[c]);
            return result;
        };
        SubdivisionOptions options;
        options.limitSurface = false;
        const auto smooth = subdivideMesh(grid, options).mesh;
        // The interior UV follows the vertex rule: (n - 2) / n of itself, 1 / n^2 of each neighbor and centroid.
        for (const auto& value : centerUvs(smooth))
            expect(std::abs(value.x - 0.55625f) < 1e-6f && std::abs(value.y - 0.5f) < 1e-6f);
        options.smoothCornerAttributes = false;
        for (const auto& value : centerUvs(subdivideMesh(grid, options).mesh))
            expect(value.x == 0.6_f && value.y == 0.5_f);
        // A seam down the middle makes the center a boundary value on each side, so it stays put.
        for (int f : {1, 3})
            for (int c = grid.l2c_ofs[f]; c < grid.l2c_ofs[f + 1]; ++c) uv[c].x += 5;
        options.smoothCornerAttributes = true;
        const auto seamed = subdivideMesh(grid, options).mesh;
        for (const auto& value : centerUvs(seamed))
            expect((std::abs(value.x - 0.6f) < 1e-6f || std::abs(value.x - 5.6f) < 1e-6f) && value.y == 0.5_f);

        // Discrete attributes come from the heaviest source; polygons and edges pass to their children.
        const auto* ids = smooth.vertices.data<int>("id");
        for (int v = 0; v < grid.numVertices(); ++v) expect(ids[v] == v);
        const auto* tags = smooth.corners.data<int>("tag");
        for (int c = 0; c < grid.numCorners(); ++c) expect(tags[4 * c] == 100 + c);
        const auto* materials = smooth.polygons.data<int>("material");
        for (int f = 0; f < smooth.numPolygons(); ++f) expect(materials[f] == 10 + f / 4);
        const auto* sharpEdges = smooth.edges.data<Boolean>("sharp");
        int sharpCount = 0;
        for (int e = 0; e < smooth.numEdges(); ++e) {
            if (!sharpEdges[e]) continue;
            ++sharpCount;
            // The children of the sharp edge run from vertices 0 and 1 to the edge's midpoint.
            const int c = smooth.e2c_first[e];
            auto onSource = [&](int v) {
                return v == 0 || v == 1 || (smooth.positions()[v] - Vec3f(0.5f, 0, 0)).norm() < 1e-6f;
            };
            expect(onSource(smooth.c2v()[c]) && onSource(smooth.c2v()[smooth.c_next[c]]));
        }
        expect(sharpCount == 2_i);
    };

    "warped_quad_keeps_its_surface"_test = [] {
        // A saddle with equal-length diagonals. Changing the diagonal here
        // changes the height at the centre by the full height of the face.
        for (float scale : {1.f, 1e-5f}) {
            PolygonMesh mesh({{0, 0, 0}, {1, 0, .25f}, {1, 1, 0}, {0, 1, .25f}}, {{0, 1, 2, 3}});
            for (int i = 0; i < mesh.numVertices(); ++i) mesh.positions()[i] *= scale;
            for (const auto& surface : {mesh, mesh.edit().flipOrientation().finish()}) {
                const auto triangles = surface.toTriangleMesh();
                expect(triangles.numTriangles() == 2_i);
                const Vec3f origin{.75f * scale, .25f * scale, scale}, down{0, 0, -1};
                const auto poly = surface.poly(0).intersect(origin, down);
                const auto tree = triangles.boundingVolumeHierarchy();
                const auto tri = tree.intersect(origin, down);
                expect((poly.has_value() && tri.has_value()) >> fatal);
                expect(std::abs(*poly / scale - .875f) < 1e-6f);
                expect(std::abs(tri->second - *poly) < scale * 1e-6f);
            }
        }
    };

    "quad_diagonal_must_be_interior"_test = [] {
        // The shorter diagonal lies outside this concave face.
        const PolygonMesh concave({{0, 0, .1f}, {4, 0, 0}, {1, .25f, 0}, {4, 1, 0}}, {{0, 1, 2, 3}});
        const auto map = concave.triangulate();
        expect(map.triangles == std::vector<Vec3i>{{0, 1, 2}, {0, 2, 3}});
        expect(!concave.poly(0).intersect({3, .5f, 1}, {0, 0, -1}));
        const PolygonMesh crossed({{0, 0, 0}, {1, 1, 0}, {1, 0, 0}, {0, 1, 0}}, {{0, 1, 2, 3}});
        expect(throws<std::invalid_argument>([&] { (void)crossed.toTriangleMesh(); }));
    };

    "small_faces_triangulate_fully"_test = [] {
        // A quad and a concave L, at scales down to a tenth of a millimeter in meters.
        for (const float scale : {1.0f, 1e-2f, 1e-4f}) {
            std::vector<Vec3f> points{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                                     {2, 0, 0}, {4, 0, 0}, {4, 1, 0}, {3, 1, 0}, {3, 2, 0}, {2, 2, 0}};
            for (auto& p : points) p *= scale;
            const std::vector<std::vector<std::vector<int>>> faces{{{0, 1, 2, 3}}, {{4, 5, 6, 7, 8, 9}}};
            const auto mesh = PolygonMesh::fromLoops(points, faces);
            const auto [triangles, polygons] = mesh.triangulate();
            expect(triangles.size() == 6_u) << scale;
            expect(std::ranges::count(polygons, 0) == 2_l && std::ranges::count(polygons, 1) == 4_l) << scale;
        }
    };

    "plane_split_caps_remain_boolean_operands"_test = [] {
        const auto source = PolygonMesh::cuboid().toTriangleMesh();
        auto [positiveEdit, negativeEdit] = source.edit().splitByPlane({{2, 0, 0}, 0.5});
        const auto positive = positiveEdit.finish();
        const auto negative = negativeEdit.finish();
        expect(std::abs(positive.signedVolume() - 0.25) < 1e-6);
        expect(std::abs(negative.signedVolume() - 0.75) < 1e-6);
        expect(positive.validateSolid().valid() && negative.validateSolid().valid());
        const auto* cap = positive.triangles.data<Boolean>("cap");
        expect(cap && std::any_of(cap, cap + positive.numTriangles(), [](Boolean b) { return b; }));
        expect(std::abs((positive.edit() | negative).finish().signedVolume() - 1.0) < 1e-6);
    };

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
            result |= Vec3f(min, 0, 0);
            result |= Vec3f(max, 1, 1);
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
        const auto rayHit = moved.intersect(Vec3f(-1, 0.5f, 0.5f), Vec3f(1, 0, 0));
        expect(rayHit && rayHit->first == 1);
    };

    "dynamic_array_basic"_test = [] {
        // Use PolygonMesh which initializes vertex property "position"
        PolygonMesh mesh;
        auto mut = mesh.beginEdit();
        auto v0 = mut.addVertex(Vec3f{1.0f, 2.0f, 3.0f});
        auto v1 = mut.addVertex(Vec3f{4.0f, 5.0f, 6.0f});
        expect(mesh.numVertices() == 2_i) << "wrong number of vertices";

        const Vec3f* data = mesh.vertices.data<Vec3f>("position");
        expect(data != nullptr) << "mesh vertices have no position attribute";
        expect(data[0].x == 1.0_f) << "mesh vertices set incorrectly";
        expect(data[1].z == 6.0_f) << "mesh vertices set incorrectly";

        // resize vertices via mutator
        {
            auto mut2 = mesh.beginEdit();
            mut2.addVertex(Vec3f{0, 0, 0});
        }
        expect(mesh.numVertices() == 3_i) << "resized mesh has wrong number of vertices";
    };

    "add_vertices_and_append"_test = [] {
        hotfish::DynamicAttributeSet da;
        da.addProperty<Vec3f>("position");

        // addVertices from a vector
        std::vector<Vec3f> verts = {Vec3f{0, 0, 0}, Vec3f{1, 0, 0}, Vec3f{2, 2, 1}};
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
            mut.addVertex(Vec3f{0, 0, 0});
            mut.addVertex(Vec3f{1, 0, 0});
            mut.addVertex(Vec3f{0, 1, 0});
            mut.addPoly(0, 1, 2);
        }
        auto [tris, pis] = mesh.triangulate();
        expect(tris.size() == 1_i) << "bad triangulation";
    };

    "triangulate_quad"_test = [] {
        PolygonMesh mesh;
        {
            auto mut = mesh.beginEdit();
            mut.addVertex(Vec3f{0, 0, 0});
            mut.addVertex(Vec3f{1, 0, 0});
            mut.addVertex(Vec3f{1, 1, 0});
            mut.addVertex(Vec3f{0, 1, 0});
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
            mut.addVertex(Vec3f{0, 0, 0});     // 0
            mut.addVertex(Vec3f{2, 0, 0});     // 1
            mut.addVertex(Vec3f{2, 1, 0});     // 2
            mut.addVertex(Vec3f{1, 0.5f, 0});  // 3 (indent)
            mut.addVertex(Vec3f{0, 1, 0});     // 4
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
        data.vertices.append().set<Vec3f>("position", Vec3f{-1, -1, 0});
        data.vertices.append().set<Vec3f>("position", Vec3f{1, -1, 0});
        data.vertices.append().set<Vec3f>("position", Vec3f{1, 1, 0});
        data.vertices.append().set<Vec3f>("position", Vec3f{-1, 1, 0});
        data.vertices.append().set<Vec3f>("position", Vec3f{-0.25f, -0.25f, 0});
        data.vertices.append().set<Vec3f>("position", Vec3f{0.25f, -0.25f, 0});
        data.vertices.append().set<Vec3f>("position", Vec3f{0.25f, 0.25f, 0});
        data.vertices.append().set<Vec3f>("position", Vec3f{-0.25f, 0.25f, 0});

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
        auto inner_poly = std::vector<Vec2f>({{-0.25f, -0.25f},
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
        auto inner_poly = std::vector<Vec2f>({{0.0f, 0.8f},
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
            Vec3f origin{0.5f, 0.5f, 1.0f};
            Vec3f dir{0.0f, 0.0f, -1.0f};

            auto t = poly.intersect(origin, dir, 100.0f);
            expect((bool)t) << "expected hit on simple quad";
            expect(std::abs(t.value() - 1.0f) < 1e-5f)
                << "expected t=1, got " << t.value();
        }

        // 2) miss: above (1.5, 0.5) -> outside quad
        {
            Vec3f origin{1.5f, 0.5f, 1.0f};
            Vec3f dir{0.0f, 0.0f, -1.0f};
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
            Vec3f origin{0.8f, 0.0f, 2.0f};
            Vec3f dir{0.0f, 0.0f, -1.0f};
            auto t = holePoly.intersect(origin, dir, 100.0f);
            expect(t.has_value()) << "expected hit on polygon outside the hole";
            expect(std::abs(t.value() - 2.0f) < 1e-5f);
        }

        // 3b) ray through the hole center (0,0) should NOT hit
        {
            Vec3f origin{0.0f, 0.0f, 2.0f};
            Vec3f dir{0.0f, 0.0f, -1.0f};
            auto t = holePoly.intersect(origin, dir, 100.0f);
            expect(!t) << "ray through hole should have been rejected";
        }

        // 4) backface / wrong side: same quad as (1), but shoot up
        // {
        //     Vec3f origin{0.5f, 0.5f, -1.0f};
        //     Vec3f dir{0.0f, 0.0f, 1.0f};
        //     auto t = poly.intersect(origin, dir, 100.0f);
        //     expect(!t) << "ray from back side should not hit with current "
        //                   "implementation";
        // }
        // Removed test case: polygon intersection assumes two-sided

        // 5) skewed ray: start off to the side, aim at the quad
        {
            Vec3f origin{-1.0f, 0.5f, 1.0f};
            // aim at point (0.5,0.5,0)
            Vec3f target{0.5f, 0.5f, 0.0f};
            Vec3f dir = normalize(target - origin);

            auto t = poly.intersect(origin, dir, 100.0f);
            expect(t.has_value()) << "skewed ray should hit";
            // check that hit is near z=0
            Vec3f hit = origin + dir * t.value();
            expect(std::abs(hit.z) < 1e-4f)
                << "skewed ray hit should lie on polygon plane, got z="
                << hit.z;
            // and that x,y are inside
            expect(hit.x > -1e-4f && hit.x < 1.0f + 1e-4f);
            expect(hit.y > -1e-4f && hit.y < 1.0f + 1e-4f);
        }
    };
}
