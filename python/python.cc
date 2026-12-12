// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"

using hotfish::DType;
namespace py = pybind11;

PYBIND11_MODULE(_hotfish, hf) {
    hf.doc() = "Hotfish rendering, canvas and tensor bindings.";

    py::enum_<DType>(hf, "DType", HF_DOC(hotfish::DType))
        .value("float8",  DType::float8,  HF_DOC(hotfish::DType::float8))
        .value("float16", DType::float16, HF_DOC(hotfish::DType::float16))
        .value("bfloat16", DType::bfloat16, HF_DOC(hotfish::DType::bfloat16))
        .value("float32", DType::float32, HF_DOC(hotfish::DType::float32))
        .value("float64", DType::float64, HF_DOC(hotfish::DType::float64))
        .value("int8",  DType::int8,  HF_DOC(hotfish::DType::int8))
        .value("int16", DType::int16, HF_DOC(hotfish::DType::int16))
        .value("int32", DType::int32, HF_DOC(hotfish::DType::int32))
        .value("int64", DType::int64, HF_DOC(hotfish::DType::int64))
        .value("uint8",  DType::uint8,  HF_DOC(hotfish::DType::uint8))
        .value("uint16", DType::uint16, HF_DOC(hotfish::DType::uint16))
        .value("uint32", DType::uint32, HF_DOC(hotfish::DType::uint32))
        .value("uint64", DType::uint64, HF_DOC(hotfish::DType::uint64))
        .export_values()
    ;

    hotfish::python::bindLinalg(hf);
    hotfish::python::bindGeometry(hf);
    hotfish::python::bindDirect(hf);
    hotfish::python::bindTensor(hf);
    hotfish::python::bindPhysics(hf);
    hotfish::python::bindScene(hf);
    hotfish::python::bindCanvas(hf);
}
