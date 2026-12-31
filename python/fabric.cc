// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#define HOTFISH_SAUCE
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>

#include <hotfish/physics.hpp>

#include "bindings.hpp"

namespace hotfish::python {
namespace {
using namespace physics;
using UV = std::array<float, 2>;
using Grid = std::array<uint32_t, 2>;
using Values = std::vector<float>;

PanelEdge edge(const std::string& e) {
    if (e == "u_min") return PanelEdge::uMin;
    if (e == "u_max") return PanelEdge::uMax;
    if (e == "v_min") return PanelEdge::vMin;
    if (e == "v_max") return PanelEdge::vMax;
    throw py::value_error("expected u_min, u_max, v_min or v_max");
}

Values field(const Model& model, DeformableBody body, py::object weight, py::object weights, py::object map) {
    const auto& panel = model.panel(body);
    if (int(!weight.is_none()) + int(!weights.is_none()) + int(!map.is_none()) > 1)
        throw py::value_error("specify only one of weight, weights or weight_map");
    if (!map.is_none()) {
        py::bytes encoded = py::module_::import("pathlib").attr("Path")(map).attr("read_bytes")();
        return surfaceWeights(panel, encoded.cast<std::string>());
    }
    if (PyCallable_Check(weight.ptr()))
        return surfaceWeights(panel, weight.cast<std::function<float(double, double)>>());
    const auto [nu, nv] = panel.shape();
    if (weights.is_none()) return Values(nu * nv, weight.is_none() ? 1.f : weight.cast<float>());
    py::array_t<float, py::array::c_style | py::array::forcecast> a(weights);
    if (!(a.ndim() == 1 && a.size() == nu * nv) && !(a.ndim() == 2 && a.shape(0) == nv && a.shape(1) == nu))
        throw py::value_error("weights must have shape (nv,nu) or (nv*nu,)");
    return Values(a.data(), a.data() + a.size());
}

using Coefficient = std::variant<float, tensor::Expr>;
tensor::Expr expr(const Coefficient& c) {
    if (auto v = std::get_if<float>(&c)) return tensor::Expr(*v);
    return std::get<tensor::Expr>(c);
}
}  // namespace

void bindFabric(py::module_& module, py::class_<Model>& model, py::class_<World>& world) {
    using namespace py::literals;
    using F = FabricMaterial;
    py::class_<F>(module, "FabricMaterial",
                  "Warp and weft moduli in N/m, bending and twist rigidities in N m, density in kg/m² and "
                  "damping times in seconds. Omitted compression moduli inherit tension. Omitted directional "
                  "rigidities inherit bending_stiffness.")
        .def(py::init<float, float, float, float, float, float, float, float, float, std::optional<float>,
                      std::optional<float>, std::optional<float>, std::optional<float>, std::optional<float>>(),
             py::kw_only(), "area_density"_a = F{}.areaDensity, "warp_stiffness"_a = F{}.warpStiffness,
             "weft_stiffness"_a = F{}.weftStiffness, "shear_stiffness"_a = F{}.shearStiffness,
             "bending_stiffness"_a = F{}.bendingStiffness, "damping"_a = F{}.damping, "grain_angle"_a = 0.f,
             "coupling"_a = 0.f, "bending_damping"_a = 0.f, "warp_bending_stiffness"_a = py::none(),
             "weft_bending_stiffness"_a = py::none(), "twist_stiffness"_a = py::none(),
             "warp_compression_stiffness"_a = py::none(), "weft_compression_stiffness"_a = py::none())
        .def("coefficients", &F::coefficients, "Resolved twelve-column material field for fabric_step.")
        .def_readonly("bending_damping", &F::bendingDamping)
        .def_readonly("warp_bending_stiffness", &F::warpBendingStiffness)
        .def_readonly("weft_bending_stiffness", &F::weftBendingStiffness)
        .def_readonly("twist_stiffness", &F::twistStiffness)
        .def_readonly("warp_compression_stiffness", &F::warpCompressionStiffness)
        .def_readonly("weft_compression_stiffness", &F::weftCompressionStiffness)
        .def_readonly("area_density", &F::areaDensity)
        .def_readonly("warp_stiffness", &F::warpStiffness)
        .def_readonly("weft_stiffness", &F::weftStiffness)
        .def_readonly("shear_stiffness", &F::shearStiffness)
        .def_readonly("bending_stiffness", &F::bendingStiffness)
        .def_readonly("damping", &F::damping)
        .def_readonly("grain_angle", &F::grainAngle)
        .def_readonly("coupling", &F::coupling);
    using C = FabricCoefficients;
    py::class_<C>(module, "FabricCoefficients", "Symbolic material coefficients at a quadrature point.")
        .def_readonly("warp", &C::warp)
        .def_readonly("weft", &C::weft)
        .def_readonly("shear", &C::shear)
        .def_readonly("bending", &C::bending)
        .def_readonly("damping", &C::damping)
        .def_readonly("coupling", &C::coupling)
        .def_readonly("bending_damping", &C::bendingDamping)
        .def_readonly("warp_bending", &C::warpBending)
        .def_readonly("weft_bending", &C::weftBending)
        .def_readonly("twist", &C::twist)
        .def_readonly("warp_compression", &C::warpCompression)
        .def_readonly("weft_compression", &C::weftCompression);
    py::enum_<FabricTangent>(module, "FabricTangent")
        .value("GAUSS_NEWTON", FabricTangent::GaussNewton)
        .value("EXACT", FabricTangent::Exact);
    using S = FabricStrain;
    py::class_<S>(module, "FabricStrain", "Symbolic quadrature data for custom material energies.")
        .def_readonly("area", &S::area)
        .def_readonly("warp", &S::warp)
        .def_readonly("weft", &S::weft)
        .def_readonly("shear", &S::shear)
        .def_readonly("kuu", &S::kuu)
        .def_readonly("kuv", &S::kuv)
        .def_readonly("kvv", &S::kvv)
        .def("energy", py::overload_cast<const C&>(&S::energy, py::const_), "material"_a)
        .def(
            "energy",
            [](const S& s, Coefficient u, Coefficient v, Coefficient shear, Coefficient bend, Coefficient coupling) {
                return s.energy(expr(u), expr(v), expr(shear), expr(bend), expr(coupling));
            },
            "warp_stiffness"_a, "weft_stiffness"_a, "shear_stiffness"_a, "bending_stiffness"_a, "coupling"_a = 0.f);
    py::enum_<Constraint>(module, "Constraint", "Model-local constraint handle.");
    model
        .def(
            "add_shell",
            [](Model& m, const geom::BSplineSurface& surface, std::variant<F, ElasticMaterial> material,
               float thickness, Pose pose, ContactMaterial contact, Grid resolution) {
                return std::visit([&](auto k) { return m.addShell(surface, k, thickness, pose, contact, resolution); },
                                  material);
            },
            "surface"_a, "material"_a = F{}, "thickness"_a = .001f, "pose"_a = Pose{}, "contact"_a = ContactMaterial{},
            "collision_resolution"_a = Grid{},
            "Simulate spline controls. Collision resolution counts intervals per axis.")
        .def("panel", &Model::panel, "body"_a, py::return_value_policy::copy)
        .def("fabric_strain", &Model::fabricStrain, "body"_a, "positions"_a)
        .def("set_fabric_energy", &Model::setFabricEnergy,
             "Build a scalar energy density law(strain, coefficients) once for this panel.", "body"_a, "law"_a,
             "tangent"_a = FabricTangent::GaussNewton)
        .def("fabric_masses", &Model::fabricMasses, "body"_a, "Lumped panel control masses in kg before pinning.")
        .def("fabric_blocks", &Model::fabricBlocks, "body"_a, "positions"_a, "previous"_a, "dt"_a,
             "Force and diagonal tangent blocks scaled by dt squared. Use fabric_solve for inter-control coupling.")
        .def("fabric_tangent_product", &Model::fabricTangentProduct, "body"_a, "positions"_a, "previous"_a,
             "direction"_a, "dt"_a, "Apply the full panel stiffness and damping tangent scaled by dt squared.")
        .def(
            "fabric_solve",
            [](const Model& m, tensor::Expr x, tensor::Expr old, float dt, const VertexBlock& ext,
               const std::vector<uint32_t>& ids,
               uint32_t iterations, float tolerance, std::optional<tensor::Expr> initial) {
                return m.fabricSolve(x, old, dt, ext, ids, iterations, tolerance, initial);
            },
            "Return the coupled Newton displacement given inertia and contact blocks. "
            "initial is a displacement estimate of shape (controls, 3). A positive relative_tolerance "
            "stops PCG updates at that fraction of the initial preconditioned residual norm.",
            "positions"_a, "previous"_a, "dt"_a, "external"_a, py::kw_only(),
            "mapping"_a = std::vector<uint32_t>{}, "linear_iterations"_a = 4,
            "relative_tolerance"_a = 0.f, "initial"_a = py::none())
        .def("fabric_point_count", &Model::fabricPointCount, "body"_a)
        .def("fabric_energy", &Model::fabricEnergy, "body"_a, "positions"_a)
        .def(
            "pin_vertices",
            [](Model& m, DeformableBody b, std::vector<uint32_t> ids, Values weights, float k, float d) {
                if (weights.size() != ids.size()) throw py::value_error("expected one weight per pinned vertex");
                return m.pinVertices(b, ids, weights, {1, k, d});
            },
            "body"_a, "vertices"_a, "weights"_a, py::kw_only(), "stiffness"_a = 5000.f, "damping"_a = .02f)
        .def(
            "pin_vertices",
            [](Model& m, DeformableBody b, std::vector<uint32_t> ids, float w, float k, float d) {
                return m.pinVertices(b, ids, {}, {w, k, d});
            },
            "body"_a, "vertices"_a, py::kw_only(), "weight"_a, "stiffness"_a = 5000.f, "damping"_a = .02f)
        .def(
            "pin_surface",
            [](Model& m, DeformableBody b, py::object w, py::object ws, py::object map, float k, float d) {
                return m.pinSurface(b, field(m, b, w, ws, map), {1, k, d});
            },
            "body"_a, "weight"_a = py::none(), py::kw_only(), "weights"_a = py::none(), "weight_map"_a = py::none(),
            "stiffness"_a = 5000.f, "damping"_a = .02f,
            "Area-weighted attachment to rest. Supply a scalar, function of (u,v), control field or grayscale image.")
        .def(
            "attach_surface",
            [](Model& m, DeformableBody b, std::vector<Vec3> target, py::object w, py::object ws, py::object map,
               float k, float d) { return m.attachSurface(b, target, field(m, b, w, ws, map), {1, k, d}); },
            "body"_a, "target"_a, "weight"_a = py::none(), py::kw_only(), "weights"_a = py::none(),
            "weight_map"_a = py::none(), "stiffness"_a = 5000.f, "damping"_a = .02f,
            "Attach to a world-space array of control targets.")
        .def(
            "pin_point",
            [](Model& m, DeformableBody b, UV uv, float w, float k, float d) { return m.pinPoint(b, uv, {w, k, d}); },
            "body"_a, "uv"_a, py::kw_only(), "weight"_a = 1.f, "stiffness"_a = 5000.f, "damping"_a = .02f)
        .def(
            "pin_edge",
            [](Model& m, DeformableBody b, std::string e, float w, float k, float d) {
                return m.pinEdge(b, edge(e), {w, k, d});
            },
            "body"_a, "edge"_a, py::kw_only(), "weight"_a = 1.f, "stiffness"_a = 5000.f, "damping"_a = .02f)
        .def(
            "attach_point",
            [](Model& m, DeformableBody b, UV uv, RigidBody rigid, Vec3 local, float w, float k, float d) {
                return m.attachPoint(b, uv, rigid, local, {w, k, d});
            },
            "body"_a, "uv"_a, "rigid"_a, "local_point"_a, py::kw_only(), "weight"_a = 1.f, "stiffness"_a = 5000.f,
            "damping"_a = .02f)
        .def(
            "add_seam",
            [](Model& m, DeformableBody a, std::string e, DeformableBody b, std::string f, std::string kind,
               bool reverse, UV ra, UV rb, float k, float angle, float bend, uint32_t samples) {
                SeamType type;
                if (kind == "stitched")
                    type = SeamType::stitched;
                else if (kind == "elastic")
                    type = SeamType::elastic;
                else if (kind == "smooth")
                    type = SeamType::smooth;
                else if (kind == "creased")
                    type = SeamType::creased;
                else
                    throw py::value_error("unknown seam type");
                return m.addSeam(a, edge(e), b, edge(f), {type, reverse, ra, rb, k, angle, bend, samples});
            },
            "a"_a, "edge_a"_a, "b"_a, "edge_b"_a, py::kw_only(), "kind"_a = "stitched", "reverse"_a = false,
            "range_a"_a = UV{0, 1}, "range_b"_a = UV{0, 1}, "stiffness"_a = 5000.f, "angle"_a = 0.f,
            "bending_stiffness"_a = .01f, "samples"_a = 0,
            "Join two boundary intervals. Kinds are stitched, elastic, smooth and creased.");
    using R = SampledSurface;
    py::class_<R>(module, "SampledSurface")
        .def(
            "record", [](const R& s, PythonDrawContext& frame) { s.record(frame.get()); }, "frame"_a)
        .def("update", &R::update)
        .def_property_readonly("rest_positions", &R::restPositions)
        .def_property_readonly("rest_normals", &R::restNormals)
        .def_property_readonly("texcoords", &R::texcoords)
        .def_property_readonly("triangles", &R::triangles)
        .def_property_readonly("positions", &R::positions)
        .def_property_readonly("normals", &R::normals)
        .def_property_readonly("tangents", &R::tangents);
    world
        .def("sample_surface", &World::sampleSurface, "body"_a, "resolution"_a, "instance"_a = 0,
             py::keep_alive<0, 1>())
        .def(
            "set_fabric_material",
            [](World& w, DeformableBody b, const F& material) { w.setFabricMaterial(b, std::span(&material, 1)); },
            "Update stiffness and damping without recompiling the world.", "body"_a, "material"_a)
        .def(
            "set_fabric_material",
            [](World& w, DeformableBody b, const std::vector<F>& field) { w.setFabricMaterial(b, field); },
            "Supply one material per quadrature point in v-major order.", "body"_a, "field"_a)
        .def(
            "set_constraint_weights", [](World& w, Constraint c, Values values) { w.setConstraintWeights(c, values); },
            "constraint"_a, "weights"_a)
        .def(
            "set_constraint_targets",
            [](World& w, Constraint c, std::vector<Vec3> values) { w.setConstraintTargets(c, values); }, "constraint"_a,
            "targets"_a)
        .def("set_constraint_weights",
             py::overload_cast<Constraint, const tensor::TensorView&>(&World::setConstraintWeights), "constraint"_a,
             "weights"_a)
        .def("set_constraint_targets",
             py::overload_cast<Constraint, const tensor::TensorView&>(&World::setConstraintTargets), "constraint"_a,
             "targets"_a);
}
}  // namespace hotfish::python
