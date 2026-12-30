// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#define HOTFISH_SAUCE
#include <pybind11/stl.h>

#include <hotfish/geometry.hpp>

#include "bindings.hpp"

namespace hotfish::python {
using namespace py::literals;
using Patch = geom::BSplineSurface;
using Degree = std::variant<uint32_t, Patch::Size>;

static Patch::Size degrees(Degree d) {
    if (auto p = std::get_if<uint32_t>(&d)) return {*p, *p};
    return std::get<Patch::Size>(d);
}

void bindSplines(py::module_& module) {
    using P = Patch::Point;
    using UV = std::array<float, 2>;
    py::class_<Patch::Derivatives>(module, "SurfaceDerivatives")
        .def_readonly("position", &Patch::Derivatives::position)
        .def_readonly("du", &Patch::Derivatives::du)
        .def_readonly("dv", &Patch::Derivatives::dv)
        .def_readonly("duu", &Patch::Derivatives::duu)
        .def_readonly("duv", &Patch::Derivatives::duv)
        .def_readonly("dvv", &Patch::Derivatives::dvv);
    py::class_<Patch>(module, "BSplineSurface", "Clamped quadratic or cubic surface. Flat controls run along u first.")
        .def(py::init([](const std::variant<std::vector<P>, std::vector<std::vector<P>>>& points, std::vector<float> u,
                         std::vector<float> v, Degree degree) {
                 auto p = degrees(degree);
                 std::vector<P> flat;
                 if (auto rows = std::get_if<std::vector<std::vector<P>>>(&points)) {
                     for (auto& row : *rows) {
                         if (row.size() + p[0] + 1 != u.size())
                             throw py::value_error("control grid must have shape (nv,nu,3)");
                         flat.insert(flat.end(), row.begin(), row.end());
                     }
                 } else
                     flat = std::get<std::vector<P>>(points);
                 return Patch(std::move(flat), std::move(u), std::move(v), p);
             }),
             "control_points"_a, "knots_u"_a, "knots_v"_a, "degree"_a = 3)
        .def_static(
            "rectangle",
            [](float width, float height, Patch::Size spans, Degree degree) {
                return Patch::rectangle(width, height, spans, degrees(degree));
            },
            "width"_a, "height"_a, "spans"_a = py::make_tuple(1, 1), "degree"_a = 3)
        .def_property_readonly("shape", &Patch::shape, "Control counts (nu,nv).")
        .def_property_readonly("degree", &Patch::degree)
        .def_property_readonly("control_points", &Patch::controlPoints)
        .def_property_readonly("knots_u", &Patch::knotsU)
        .def_property_readonly("knots_v", &Patch::knotsV)
        .def("evaluate", &Patch::evaluate, "u"_a, "v"_a)
        .def("normal", &Patch::normal, "u"_a, "v"_a)
        .def("derivatives", &Patch::derivatives, "u"_a, "v"_a)
        .def("insert_knot_u", &Patch::insertKnotU, "u"_a)
        .def("insert_knot_v", &Patch::insertKnotV, "v"_a)
        .def("refine", &Patch::refine, "u"_a, "v"_a)
        .def("tessellate", &Patch::tessellate, "nu"_a, "nv"_a)
        .def(
            "basis",
            [](const Patch& p, const std::vector<UV>& uv) {
                std::vector<uint32_t> indices;
                std::array<std::vector<float>, 6> weights;
                for (auto [u, v] : uv)
                    for (auto w : p.basis(u, v)) {
                        indices.push_back(w.index);
                        size_t i = 0;
                        for (auto x : {w.value, w.du, w.dv, w.duu, w.duv, w.dvv}) weights[i++].push_back(x);
                    }
                return py::module_::import("hotfish.geom._spline")
                    .attr("SplineBasis")(p.controlPoints().size(), uv.size(), indices, weights);
            },
            "samples"_a, "Return sparse value and derivative operators for (u,v) samples.");
}
}  // namespace hotfish::python
