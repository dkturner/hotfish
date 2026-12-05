// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <pybind11/pybind11.h>

namespace hotfish::python {

/// Flatten a Python buffer in its contiguous memory order. A class or instance
/// can also supply an ordered set of buffer fields, as used for uniform blocks.
inline std::string objectBytes(const pybind11::handle& object) {
    namespace py = pybind11;
    auto bytes = [](const py::handle& buffer) -> std::string {
        auto view = py::memoryview(py::reinterpret_borrow<py::object>(buffer));
        return view.attr("tobytes")("A").cast<std::string>();
    };

    if (PyObject_CheckBuffer(object.ptr()))
        return bytes(object);
    if (!py::hasattr(object, "__dict__"))
        throw py::type_error("expected a buffer or an object with buffer fields");

    std::string result;
    bool found = false;
    for (const auto& item : object.attr("__dict__").attr("items")()) {
        auto field = py::cast<py::tuple>(item);
        auto name = field[0].cast<std::string>();
        if (!name.empty() && name.front() != '_' && PyObject_CheckBuffer(field[1].ptr())) {
            result.append(bytes(field[1]));
            found = true;
        }
    }
    if (!found)
        throw py::type_error("expected an object with buffer fields");
    return result;
}

} // namespace hotfish::python
