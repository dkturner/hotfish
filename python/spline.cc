// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#define HOTFISH_SAUCE
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <hotfish/tensor.hpp>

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

template <class T>
py::object applyArray(const geom::SparseBasis& b, py::array source, bool transpose) {
    py::array_t<T, py::array::forcecast | py::array::c_style> array(source);
    std::vector<py::ssize_t> dims(array.shape(), array.shape() + array.ndim());
    if (dims.empty() || dims.front() != (transpose ? b.sampleCount() : b.controlCount()))
        throw py::value_error("wrong number of basis rows");
    dims.front() = transpose ? b.controlCount() : b.sampleCount();
    auto out = b.apply<T>({array.data(), size_t(array.size())}, transpose);
    return py::array_t<T>(dims, out.data());
}

void bindSplines(py::module_& module) {
    using B = geom::SparseBasis;
    using S = geom::SplineBasis;
    auto op = py::class_<B>(module, "SparseBasis")
                  .def_property_readonly("size", &B::controlCount)
                  .def_property_readonly("count", &B::sampleCount)
                  .def_property_readonly("width", &B::rowWidth)
                  .def_property_readonly("indices", &B::controlIndices)
                  .def_property_readonly("weights", &B::coefficients);
    for (bool transpose : {false, true}) {
        op.def(
            transpose ? "transpose_apply" : "apply",
            [transpose](const B& b, py::object x, py::object device) -> py::object {
                if (py::isinstance<tensor::Expr>(x)) return py::cast(b.apply(x.cast<tensor::Expr>(), transpose));
                if (py::isinstance<tensor::Tensor>(x)) x = x.attr("view");
                if (py::isinstance<tensor::TensorView>(x)) {
                    if (device.is_none()) throw py::value_error("pass device= for a concrete GPU tensor");
                    return py::cast(b.apply(device.cast<Device&>(), x.cast<tensor::TensorView>(), transpose));
                }
                auto a = py::array::ensure(x);
                if (!a) throw py::type_error("expected a numeric array");
                return a.dtype().is(py::dtype::of<float>()) ? applyArray<float>(b, a, transpose)
                                                            : applyArray<double>(b, a, transpose);
            },
            py::arg(transpose ? "forces" : "controls"), py::kw_only(), "device"_a = py::none());
    }
    py::class_<S, B>(module, "SplineBasis")
        .def_readonly("du", &S::du)
        .def_readonly("dv", &S::dv)
        .def_readonly("duu", &S::duu)
        .def_readonly("duv", &S::duv)
        .def_readonly("dvv", &S::dvv);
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
        .def("basis", [](const Patch& p, const std::vector<UV>& samples) { return p.basis(samples); }, "samples"_a);
}
}  // namespace hotfish::python
