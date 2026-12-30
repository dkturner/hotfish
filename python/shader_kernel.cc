// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include <hotfish/shader_kernel.hpp>

#include "bindings.hpp"

namespace hotfish::python {
void bindShaderKernel(py::module_& m) {
    using namespace pybind11::literals;
    using K = shader::ShaderKernel;
    using V = K::Value;
    using P = shader::KernelProgram;
    py::class_<V>(m, "_KernelValue").def_readonly("type", &V::type).def_readonly("name", &V::name);
    py::class_<P>(m, "_KernelProgram")
        .def_readonly("constant_bytes", &P::constantBytes)
        .def_readonly("groups", &P::groups)
        .def_readonly("bindings", &P::bindings)
        .def_readonly("descriptors", &P::descriptors)
        .def_property_readonly("pipeline",
                               [](P& p) {
                                   return p.compute ? py::cast(p.compute, py::return_value_policy::reference)
                                                    : py::cast(p.graphics, py::return_value_policy::reference);
                               })
        .def(
            "run",
            [](const P& p, Device& d, py::bytes data) {
                std::string bytes = data;
                p.run(d, std::as_bytes(std::span(bytes)));
            },
            "device"_a, "constants"_a = py::bytes())
        .def(
            "append",
            [](const P& p, tensor::Sequence& s, py::bytes data) {
                std::string bytes = data;
                p.append(s, std::as_bytes(std::span(bytes)));
            },
            "sequence"_a, "constants"_a = py::bytes(), py::keep_alive<2, 1>())
        .def(
            "draw",
            [](const P& p, PythonDrawContext& frame, py::bytes data) {
                std::string bytes = data;
                p.draw(frame.get(), std::as_bytes(std::span(bytes)));
            },
            "frame"_a, "constants"_a = py::bytes());
    py::class_<K>(m, "_ShaderKernel")
        .def(py::init([](std::string stage, K::Dimensions domain, K::Dimensions local) {
            if (stage != "compute" && stage != "fullscreen" && stage != "scene")
                throw py::value_error("unknown shader stage");
            return std::make_unique<K>(stage == "compute"      ? K::Compute
                                       : stage == "fullscreen" ? K::Fullscreen
                                                               : K::Scene,
                                       domain, local);
        }))
        .def("invocation", &K::invocation)
        .def("pixel", &K::pixel)
        .def("literal", &K::literal)
        .def("integer", &K::integer)
        .def("unsigned_integer", &K::unsignedInteger)
        .def("boolean", &K::boolean)
        .def("member", &K::member)
        .def("unary", &K::unary)
        .def("argument", &K::argument)
        .def("check", [](const K& k, const V& v) { k.check(v); })
        .def("builtin", &K::builtin)
        .def("binary", &K::binary)
        .def("select", &K::select)
        .def("uniform", &K::uniform)
        .def("field", &K::field, py::keep_alive<1, 2>())
        .def("sample", &K::sample)
        .def("storage", &K::storage, py::keep_alive<1, 2>())
        .def("load", &K::load)
        .def("store", &K::store)
        .def("trace", &K::trace)
        .def("visible", &K::visible)
        .def("fresnel", &K::fresnel)
        .def("refract", &K::refract)
        .def("begin_when", &K::beginWhen)
        .def("end", &K::end)
        .def("for_range", &K::forRange)
        .def("branch", &K::branch)
        .def("iterate", &K::iterate)
        .def("fragment", &K::fragment)
        .def("glsl", &K::glsl)
        .def(
            "compile",
            [](const K& k, ResourceGroup& d, py::object target) {
                if (target.is_none()) return k.compile(d);
                if (py::isinstance<Window>(target)) return k.compile(d, target.cast<Window*>());
                if (py::isinstance<RenderPass>(target)) return k.compile(d, target.cast<RenderPass*>());
                return k.compile(d, target.cast<Subpass*>());
            },
            "device"_a, "target"_a = py::none(), py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
            py::keep_alive<0, 3>());
}
}  // namespace hotfish::python
