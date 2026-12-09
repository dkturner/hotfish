// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "hotfish_python_docstrings.hpp"

#include <hotfish/hotfish.hpp>
#include <pybind11/pybind11.h>

#define HF_DOC(symbol, ...) ([] { \
    constexpr auto doc = ::hotfish::python::docstrings::find(#symbol __VA_OPT__(,) __VA_ARGS__); \
    static_assert(doc, "Missing Python docstring for " #symbol); \
    return doc; \
}())

namespace hotfish::scene { class Scene; }

namespace hotfish::python {

namespace py = pybind11;

template <typename T, typename... Bases>
using borrowed_class = py::class_<T, Bases..., std::unique_ptr<T, py::nodelete>>;

class PythonDrawContext {
public:
    explicit PythonDrawContext(py::object owner);
    ~PythonDrawContext();

    DrawContext& get(Device* expected = nullptr) const;
    bool active() const { return context && context->isActive(); }
    void present();
    std::shared_ptr<ComputeSubmission> submit();

private:
    py::object owner;
    Device* device;
    DrawContext* context;
};

void bindDirect(py::module_& root);
void bindLinalg(py::module_& root);
void bindScene(py::module_& root);
void bindShaderGraph(py::module_& module, py::class_<scene::Scene>& scene);
void bindCanvas(py::module_& root);
void bindTensor(py::module_& root);
void bindGeometry(py::module_& root);
void bindPhysics(py::module_& root);

} // namespace hotfish::python
