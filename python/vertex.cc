// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <pybind11/stl.h>

#include <hotfish/vertex.hpp>

#include "bindings.hpp"

namespace hotfish::python {
void bindVertex(py::module_& m) {
    using namespace physics;
    using namespace pybind11::literals;
    py::class_<VertexBlock>(m, "VertexBlock", "Negative energy gradient and packed symmetric Hessian.")
        .def(py::init<tensor::Expr, tensor::Expr>(), "force"_a, "hessian"_a)
        .def_readonly("force", &VertexBlock::force)
        .def_readonly("hessian", &VertexBlock::hessian)
        .def("__add__", &VertexBlock::operator+)
        .def("solve", &VertexBlock::solve)
        .def("scatter", &VertexBlock::scatter, "vertices"_a, "size"_a)
        .def("packed", &VertexBlock::packed)
        .def_static("unpack", &VertexBlock::unpack, "rows"_a);
    py::class_<NormalBarrier>(m, "NormalBarrier",
                              "Quadratic repulsion with a logarithmic barrier below half the radius.")
        .def(py::init<float>(), "stiffness"_a)
        .def_readonly("stiffness", &NormalBarrier::stiffness)
        .def("response", py::overload_cast<tensor::Expr, float>(&NormalBarrier::response, py::const_), "delta"_a, "radius"_a)
        .def("response", py::overload_cast<tensor::Expr, tensor::Expr>(&NormalBarrier::response, py::const_), "delta"_a, "radius"_a);
    py::class_<Coulomb>(m, "Coulomb", "Regularized friction with frozen normal and load.")
        .def(py::init<float, float>(), "coefficient"_a, "speed"_a)
        .def_readonly("coefficient", &Coulomb::coefficient)
        .def_readonly("speed", &Coulomb::speed)
        .def("response", &Coulomb::response, "relative"_a, "normal"_a, "load"_a, "dt"_a);
    m.def("inertia_block", &inertiaBlock, "position"_a, "target"_a, "mass"_a = 1.f);
    m.def("local_block", &localBlock, "Differentiate independent per-row energies.", "energy"_a, "position"_a);
    m.def("spring_block", &springBlock, "separation"_a, "old_separation"_a, "material"_a, "dt"_a);
    m.def("floor_contact", &floorContact, "block"_a, "position"_a, "previous"_a, "height"_a, "friction"_a);
    using tensor::Expr;
    m.def("bound_displacement", py::overload_cast<Expr, Expr, Expr, float, float>(&boundDisplacement),
          "reference"_a, "candidate"_a, "squared_distances"_a, py::kw_only(), "fraction"_a = .45f, "margin"_a = 2e-6f);
    m.def("bound_displacement", py::overload_cast<Expr, Expr, Expr, Expr, float, float>(&boundDisplacement),
          "Advance controls in each group by the same safe fraction.", "reference"_a, "candidate"_a,
          "squared_distances"_a, py::kw_only(), "groups"_a, "fraction"_a = .45f, "margin"_a = 2e-6f);
}
}  // namespace hotfish::python
