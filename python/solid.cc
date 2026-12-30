// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <pybind11/stl.h>

#include <hotfish/physics.hpp>

#include "bindings.hpp"

namespace hotfish::python {
namespace {
template <class Rows>
py::tuple tuples(const Rows& rows) {
    py::tuple result(rows.size());
    for (size_t i = 0; i < rows.size(); i++) result[i] = py::tuple(py::cast(rows[i]));
    return result;
}
}  // namespace

void bindSolid(py::module_& m) {
    using namespace pybind11::literals;
    using namespace physics;
    using M = TetrahedralMesh;
    using Points = std::vector<M::Point>;
    py::class_<M>(m, "TetrahedralMesh", "Oriented volume mesh with boundary faces and mean ratio quality.")
        .def(py::init<Points, std::vector<Tetrahedron>, double>(), "vertices"_a, "tetrahedra"_a, py::kw_only(),
             "min_quality"_a = 1e-4)
        .def_static("box", &M::box, "Subdivide each grid cell into six tetrahedra.", "size"_a,
                    "cells"_a = M::Face{2, 2, 2}, py::kw_only(), "origin"_a = M::Point{})
        .def_static("from_mesh", &M::fromMesh, "Cover a closed mesh with a tetrahedral grid.", "mesh"_a, "cell_size"_a)
        .def_property_readonly("vertices", [](const M& m) { return tuples(m.vertices()); })
        .def_property_readonly("tetrahedra", [](const M& m) { return tuples(m.tetrahedra()); })
        .def_property_readonly("boundary", [](const M& m) { return tuples(m.boundary()); })
        .def_property_readonly("volumes", [](const M& m) { return py::tuple(py::cast(m.volumes())); })
        .def_property_readonly("quality", &M::quality)
        .def("improve_quality", &M::improveQuality, "Smooth interior nodes when the worst incident quality improves.",
             "iterations"_a = 3)
        .def("add_to", &M::addTo, "model"_a, py::kw_only(), "material"_a = ElasticMaterial{}, "pose"_a = Pose{},
             "contact"_a = ContactMaterial{})
        .def(
            "volume_ratios", [](const M& m, const Points& p) { return py::iter(py::cast(m.volumeRatios(p))); },
            "Signed current/rest volume ratios.", "positions"_a)
        .def(
            "embed",
            [](const M& m, const Points& p) {
                auto e = m.embed(p);
                return py::make_tuple(py::list(tuples(e.indices)), py::list(tuples(e.weights)));
            },
            "Locate points and return vertex indices and barycentric weights.", "points"_a)
        .def(
            "bind_surface",
            [](const M& m, Device& d, py::object p, const geom::TriangleMesh& surface) {
                auto s = m.bindSurface(
                    d,
                    py::isinstance<tensor::Tensor>(p) ? p.cast<tensor::Tensor&>().view() : p.cast<tensor::TensorView>(),
                    surface);
                return py::make_tuple(std::move(s.positions), std::move(s.normals), std::move(s.update));
            },
            "Return position and normal tensors and an update sequence.", "device"_a, "positions"_a, "surface"_a);
}
}  // namespace hotfish::python
