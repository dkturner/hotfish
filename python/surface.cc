// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <pybind11/stl.h>

#include <hotfish/surface.hpp>

#include "bindings.hpp"

namespace hotfish::python {
void bindSurface(py::module_& m) {
    using namespace physics;
    using namespace tensor;
    using namespace pybind11::literals;
    using Policy = py::return_value_policy;
    constexpr auto ref = Policy::reference_internal;
    py::class_<Sweep, Sequence>(m, "_Sweep").def("_append_to", &Sweep::appendTo, py::keep_alive<2, 1>());
    py::class_<DAT>(m, "DAT", "Divide and Truncate for initially disjoint surfaces.")
        .def(py::init([](std::string mode, float r) {
                 if (mode != "planar" && mode != "isotropic")
                     throw py::value_error("DAT mode must be planar or isotropic");
                 return DAT(mode == "planar" ? DAT::planar : DAT::isotropic, r);
             }),
             "mode"_a = "planar", "relaxation"_a = .9f)
        .def_readonly("relaxation", &DAT::relaxation)
        .def_property_readonly("mode", [](const DAT& d) { return d.mode == DAT::planar ? "planar" : "isotropic"; });
    py::class_<Features>(m, "Features")
        .def(py::init<Expr, Expr, Expr, Expr>(), "vertices"_a, "weights"_a, "delta"_a, "mollifier"_a)
        .def_readonly("vertices", &Features::vertices)
        .def_readonly("weights", &Features::weights)
        .def_readonly("delta", &Features::delta)
        .def_readonly("mollifier", &Features::mollifier)
        .def("relative", &Features::relative, "displacement"_a)
        .def("accumulate", &Features::accumulate, "response"_a, "size"_a);
    py::class_<ContactPairs>(m, "ContactPairs", "Closest features. Count includes overflow.")
        .def(py::init<TensorView, TensorView, TensorView>(), "count"_a, "vertices"_a, "geometry"_a,
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>())
        .def_readonly("count", &ContactPairs::count)
        .def_readonly("vertices", &ContactPairs::vertices)
        .def_readonly("geometry", &ContactPairs::geometry)
        .def_property_readonly("capacity", &ContactPairs::capacity)
        .def("read", &ContactPairs::read, "graph"_a, py::keep_alive<2, 1>());
    py::class_<SurfaceTopology>(m, "_SurfaceTopology")
        .def_property_readonly(
            "resources", [](SurfaceTopology& s) { return &s.resources; }, ref)
        .def_property_readonly("counts", [](SurfaceTopology& s) { return py::tuple(py::cast(s.counts)); })
        .def_property_readonly("offsets", [](SurfaceTopology& s) { return py::tuple(py::cast(s.offsets)); })
        .def_property_readonly("topology", [](SurfaceTopology& s) { return s.topology.get(); }, ref);
    using I = SurfaceIndex;
    py::class_<I>(m, "SurfaceIndex", "Refittable face and edge trees with motion-validated candidate lists.")
        .def(py::init<SurfaceTopology&, Tensor&, float, uint32_t, float, std::optional<float>>(), "surface"_a,
             "state"_a, "radius"_a, "cache_capacity"_a, "floor"_a, "query_radius"_a = py::none(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def_property_readonly(
            "surface", [](I& i) { return &i.surface; }, ref)
        .def_property_readonly(
            "state", [](I& i) { return &i.state; }, ref)
        .def_readonly("floor", &I::floor)
        .def_readonly("radius", &I::radius)
        .def_readonly("capacity", &I::capacity)
        .def_readonly("leaves", &I::leaves)
        .def_readonly("query_radius", &I::queryRadius)
        .def_readonly("cache", &I::cache)
        .def_readonly("hierarchy", &I::hierarchy)
        .def_property_readonly(
            "blocks", [](I& i) { return i.blocks.get(); }, ref)
        .def_property_readonly(
            "reference", [](I& i) { return i.reference.get(); }, ref)
        .def_property_readonly(
            "squared_distances", [](I& i) { return i.squaredDistances.get(); }, ref)
        .def("contact_distance", &I::contactDistance, "Separation at which each closest pair begins contact.",
             "graph"_a, "features"_a, py::keep_alive<2, 1>())
        .def("contacts", &I::contacts, "previous"_a, "dt"_a, "barrier"_a, "friction"_a = py::none(),
             py::keep_alive<0, 1>(), py::keep_alive<0, 2>())
        .def("contact_blocks", &I::contactBlocks, "graph"_a, "previous"_a, "dt"_a, "barrier"_a,
             "friction"_a = py::none(), py::kw_only(), "capacity"_a, py::keep_alive<2, 1>(), py::keep_alive<2, 3>(),
             py::keep_alive<0, 1>())
        .def("pairs", &I::pairs, "graph"_a, "capacity"_a, py::kw_only(), "vertex_face"_a = true, "edge_edge"_a = true,
             "ogc"_a = false, "differentiable"_a = false, py::keep_alive<2, 1>(), py::keep_alive<0, 1>())
        .def("bounds", &I::bounds, "updates"_a = py::none(), py::keep_alive<0, 1>(), py::keep_alive<0, 2>())
        .def("commit", &I::commit, "candidate"_a, py::keep_alive<0, 1>(), py::keep_alive<0, 2>())
        .def("truncate", &I::truncate, "candidate"_a, "dat"_a = DAT{}, py::keep_alive<0, 1>(), py::keep_alive<0, 2>());
    py::class_<Surface, SurfaceTopology>(m, "Surface",
                                         "Triangle meshes and optional rod segments sharing one position array.")
        .def(py::init<ResourceGroup&, const std::vector<Vec3>&, Triangles, Segments>(), "resources"_a, "rest"_a,
             "faces"_a, py::kw_only(), "segments"_a = Segments{}, py::keep_alive<1, 2>())
        .def("index", py::overload_cast<Tensor&, float, uint32_t, float, std::optional<float>>(&Surface::index),
             "Use the same contact distance for all pairs.",
             "state"_a, "radius"_a, py::kw_only(), "cache_capacity"_a = 64,
             "floor"_a = -INFINITY, "query_radius"_a = py::none(), py::keep_alive<0, 1>(), py::keep_alive<0, 2>())
        .def("index", py::overload_cast<Tensor&, const std::vector<float>&, uint32_t, float, std::optional<float>>(&Surface::index),
             "Sum the two radii interpolated at the closest features. Supply one positive radius per vertex.",
             "state"_a, "radii"_a, py::kw_only(), "cache_capacity"_a = 64,
             "floor"_a = -INFINITY, "query_radius"_a = py::none(), py::keep_alive<0, 1>(), py::keep_alive<0, 2>());
    m.def("spring_sweep", &springSweep, "Fused colored spring solve with an optional displacement bound.",
          "resources"_a, "state"_a, "previous"_a, "inertia"_a, "neighbors"_a, "material"_a, "coloring"_a, py::kw_only(),
          "blocks"_a, "dt"_a, "reference"_a = py::none(), "squared_distances"_a = py::none(), "floor"_a = -INFINITY,
          "floor_friction"_a = 0.f, py::keep_alive<0, 1>(), py::keep_alive<0, 2>(), py::keep_alive<0, 3>(),
          py::keep_alive<0, 4>(), py::keep_alive<0, 5>(), py::keep_alive<0, 6>(), py::keep_alive<0, 8>(),
          py::keep_alive<0, 10>(), py::keep_alive<0, 11>());
    py::class_<Rods, SurfaceTopology>(m, "Rods", "Extensible Cosserat rods with one XYZW material frame per segment.")
        .def(py::init<ResourceGroup&, const std::vector<Vec3>&, std::optional<Segments>, float, float, float,
                      std::vector<uint32_t>, std::vector<uint32_t>>(),
             "resources"_a, "rest"_a, "edges"_a = py::none(), py::kw_only(), "stretch"_a = 100.f, "bend"_a = .001f,
             "density"_a = .1f, "pinned"_a = py::tuple(), "fixed_frames"_a = py::tuple(), py::keep_alive<1, 2>())
        .def_property_readonly(
            "positions", [](Rods& r) { return r.positions.get(); }, ref)
        .def_property_readonly(
            "orientations", [](Rods& r) { return r.orientations.get(); }, ref)
        .def_property_readonly(
            "rest_orientations", [](Rods& r) { return r.restOrientations.get(); }, ref)
        .def_property_readonly(
            "material", [](Rods& r) { return r.material.get(); }, ref)
        .def_property_readonly("edges",
                               [](Rods& r) {
                                   py::tuple out(r.edges.size());
                                   size_t i = 0;
                                   for (auto e : r.edges) out[i++] = py::make_tuple(e[0], e[1]);
                                   return out;
                               })
        .def_property("stretch", &Rods::stretch, &Rods::setStretch)
        .def_property("bend", &Rods::bend, &Rods::setBend)
        .def("set_pose", &Rods::setPose, "points"_a)
        .def("index", &Rods::index, "radius"_a, py::kw_only(), "cache_capacity"_a = 64, "floor"_a = -INFINITY,
             "query_radius"_a = py::none(), py::keep_alive<0, 1>())
        .def("position_sweep", &Rods::positionSweep, "target"_a, "dt"_a, py::kw_only(), "trial"_a = py::none(),
             "blocks"_a = py::none(), py::keep_alive<0, 1>(), py::keep_alive<0, 2>(), py::keep_alive<0, 4>(),
             py::keep_alive<0, 5>())
        .def("orientation_sweep", &Rods::orientationSweep, py::kw_only(), "refinements"_a = 0, py::keep_alive<0, 1>());
    py::class_<DistanceField>(m, "DistanceField")
        .def(py::init<uint32_t, geom::SignedDistanceField>(), "joint"_a, "grid"_a)
        .def_readonly("joint", &DistanceField::joint)
        .def_readonly("grid", &DistanceField::grid)
        .def("bounds", &DistanceField::bounds)
        .def_static(
            "from_mesh",
            [](uint32_t joint, py::object mesh, float voxel, float padding) {
                if (py::isinstance<geom::TriangleMesh>(mesh))
                    return DistanceField{joint, geom::SignedDistanceField::fromMesh(
                                                    mesh.cast<const geom::TriangleMesh&>(), voxel, padding)};
                return DistanceField{
                    joint, geom::SignedDistanceField::fromMesh(mesh.cast<const geom::PolygonMesh&>(), voxel, padding)};
            },
            "joint"_a, "mesh"_a, "voxel_size"_a, py::kw_only(), "padding"_a = .03f);
    py::class_<SDFCollection>(m, "SDFCollection", "Bone-local grids and per-frame rigid poses.")
        .def(py::init<Device&, std::vector<DistanceField>, uint32_t, std::optional<std::array<Vec3, 2>>>(), "window"_a,
             "fields"_a, "max_substeps"_a, py::kw_only(), "region"_a = py::none(), py::keep_alive<1, 2>())
        .def_property_readonly(
            "window", [](SDFCollection& s) { return &s.window; }, ref)
        .def_readonly("fields", &SDFCollection::fields)
        .def_readonly("max_substeps", &SDFCollection::maxSubsteps)
        .def_readonly("region", &SDFCollection::region)
        .def("prepare", &SDFCollection::prepare, "slot"_a, "world_poses"_a, py::kw_only(), "floor_only"_a = false);
    using P = SurfaceProjection;
    py::class_<P>(m, "SurfaceProjection",
                  "Project vertices and samples of their incident edges and triangles against moving SDFs.")
        .def(py::init<SDFCollection&, const Triangles&, TensorView, TensorView, TensorView, float, float, float,
                      const Segments&>(),
             "collection"_a, "faces"_a, "positions"_a, "velocities"_a, "predicted"_a, py::kw_only(), "clearance"_a,
             "floor"_a = -INFINITY, "friction"_a = .4f, "segments"_a = Segments{}, py::keep_alive<1, 2>(),
             py::keep_alive<1, 4>(), py::keep_alive<1, 5>(), py::keep_alive<1, 6>())
        .def_property_readonly(
            "collection", [](P& p) { return &p.collection; }, ref)
        .def_property_readonly("fields", [](P& p) { return p.collection.fields; })
        .def_readwrite("clearance", &P::clearance)
        .def_readwrite("floor", &P::floor)
        .def_readwrite("friction", &P::friction)
        .def_readwrite("floor_friction", &P::floorFriction,
                       "Coulomb coefficient on the horizontal floor. Defaults to zero for free sliding.")
        .def_readwrite("floor_velocity", &P::floorVelocity,
                       "Horizontal floor velocity (vx, vy) in simulation coordinates, in metres per second.")
        .def(
            "prepare",
            [](P& p, uint32_t slot, const Poses& poses, bool only) { p.collection.prepare(slot, poses, only); },
            "slot"_a, "world_poses"_a, py::kw_only(), "floor_only"_a = false)
        .def("stage", &P::stage, "slot"_a, "step"_a, "dt"_a, py::keep_alive<0, 1>())
        .def(
            "record", [](P& p, PythonDrawContext& frame, uint32_t step, float dt) { p.record(frame.get(), step, dt); },
            "frame"_a, "step"_a, "dt"_a);
}
}  // namespace hotfish::python
