// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"

#include <hotfish/physics/tensor.hpp>
#include <dlpack/dlpack.h>
#include <pybind11/stl.h>

using namespace hotfish;
namespace py = pybind11;

struct PyTensor {
    HfTensor* handle = nullptr;
    PyTensor() = default;
    explicit PyTensor(HfTensor* t) noexcept : handle(t) {}
    PyTensor(const PyTensor& other) {
        handle = other.handle;
        if (handle) hf_tensor_inc_ref(handle);
    }
    PyTensor& operator =(const PyTensor& other) {
        if (this == &other) return *this;
        if (handle) hf_tensor_dec_ref(handle);
        handle = other.handle;
        if (handle) hf_tensor_inc_ref(handle);
        return *this;
    }
    ~PyTensor() {
        if (handle) hf_tensor_dec_ref(handle);
    }

    py::tuple shape() const {
        const HfTensorDescriptor* desc;
        if (hf_tensor_descriptor(handle, &desc) != HF_STATUS_OK)
            throw std::runtime_error("failed to get tensor descriptor");
        std::vector<int> dims;
        dims.reserve(desc->ndim);
        for (int i = 0; i < desc->ndim; ++ i)
            dims.push_back(desc->shape[i]);
        return py::cast(dims);
    }

    hotfish::DType dtype() const {
        const HfTensorDescriptor* desc;
        if (hf_tensor_descriptor(handle, &desc) != HF_STATUS_OK)
            throw std::runtime_error("failed to get tensor descriptor");
        return hotfish::DType(desc->dtype);
    }

    static PyTensor zeros(py::tuple shape, DType dtype, py::object device, PyTensor like) {
        std::vector<uint32_t> sdata;
        sdata.reserve(shape.size());
        for (auto obj : shape)
            sdata.emplace_back(obj.cast<int>());
        HfTensorDescriptor desc {};
        desc.device = HfDevice { HF_DEVICE_CPU, 0 };
        desc.dtype = uint32_t(dtype); // guaranteed compatible
        desc.layout = HF_DENSE;
        desc.ndim = sdata.size();
        desc.shape = sdata.data();
        desc.strides = nullptr;
        HfTensor* handle;
        if (hf_tensor_alloc(&handle, &desc) != HF_STATUS_OK)
            throw std::runtime_error("error allocating tensor");
        hf_tensor_zero(handle);
        return PyTensor(handle);
    }
};

static PyTensor py_from_dlpack(const py::capsule& cap) {
    HfTensor* t = nullptr;
    if (PyCapsule_IsValid(cap.ptr(), "dltensor_versioned")) {
        auto* managed = reinterpret_cast<DLManagedTensorVersioned*>(PyCapsule_GetPointer(cap.ptr(), "dltensor_versioned"));
        int st = hf_tensor_from_dlpack(managed, &t);
        if (st != HF_STATUS_OK) throw std::runtime_error("cannot interpret dlpack tensor");
        PyCapsule_SetName(cap.ptr(), "used_dltensor_versioned");
        return PyTensor(t);
    } else if (PyCapsule_IsValid(cap.ptr(), "dltensor")) {
        auto* legacy = reinterpret_cast<DLManagedTensor*>(PyCapsule_GetPointer(cap.ptr(), "dltensor"));
        int st = hf_tensor_from_dlpack_legacy(legacy, &t);
        if (st != HF_STATUS_OK) throw std::runtime_error("cannot interpret dlpack tensor");
        PyCapsule_SetName(cap.ptr(), "used_dltensor");
        return PyTensor(t);
    } else {
        auto* mt = reinterpret_cast<DLManagedTensor*>(
            PyCapsule_GetPointer(cap.ptr(), nullptr));
        if (!mt) throw std::runtime_error("cannot extract dlpack pointer");
        int st = hf_tensor_from_dlpack_legacy(mt, &t);
        if (st != HF_STATUS_OK) throw std::runtime_error("cannot interpret unnamed dlpack");
        PyCapsule_SetName(cap.ptr(), "used_dltensor");
        return PyTensor(t);
    }
    throw std::runtime_error("cannot find dltensor in capsule");
}

static py::capsule py_to_dlpack(const PyTensor& pt) {
    if (!pt.handle) throw std::runtime_error("null tensor");
    DLManagedTensorVersioned* managed = nullptr;
    if (hf_tensor_to_dlpack(pt.handle, &managed) != HF_STATUS_OK || !managed)
        throw std::runtime_error("cannot convert tensor to dlpack (is it sparse?)");
    return py::capsule(
        managed,
        "dltensor_versioned",
        [](PyObject* cap) {
            if (PyCapsule_IsValid(cap, "dltensor_versioned")) {
                auto* m = reinterpret_cast<DLManagedTensorVersioned*>(
                    PyCapsule_GetPointer(cap, "dltensor_versioned")
                );
                if (m && m->deleter) m->deleter(m);
            }
        }
    );
}

static py::capsule py_to_dlpack_legacy(const PyTensor& pt) {
    if (!pt.handle) throw std::runtime_error("null tensor");
    DLManagedTensor* managed = nullptr;
    if (hf_tensor_to_dlpack_legacy(pt.handle, &managed) != HF_STATUS_OK || !managed)
        throw std::runtime_error("cannot convert tensor to dlpack (is it sparse?)");
    return py::capsule(
        managed,
        "dltensor",
        [](PyObject* cap) {
            if (PyCapsule_IsValid(cap, "dltensor")) {
                auto* m = reinterpret_cast<DLManagedTensor*>(
                    PyCapsule_GetPointer(cap, "dltensor")
                );
                if (m && m->deleter) m->deleter(m);
            }
        }
    );
}

static PyTensor tensor_from_object(py::object obj) {
    const HfDevice* devs;
    int n;
    if (hf_available_devices(&devs, &n) != HF_STATUS_OK)
        throw std::runtime_error("can't check compatible devices");
    py::tuple d = obj.attr("__dlpack_device__")();
    bool found = false;
    for (int i = 0; i < n; ++i) {
        if (devs[i].device_type == d[0].cast<int>() &&
            devs[i].device_index == d[1].cast<int>()) {
            found = true;
            break;
        }
    }
    if (!found)
        throw std::runtime_error("no compatible hotfish compute device");
    py::capsule dlpack = obj.attr("__dlpack__")();  // TODO: streams
    return py_from_dlpack(dlpack);
}

PYBIND11_MODULE(_hotfish, hf) {
    hf.doc() = "Hotfish rendering, canvas and tensor bindings.";

    py::enum_<DType>(hf, "DType", HF_DOC(hotfish::DType))
        .value("float8",  DType::float8,  HF_DOC(hotfish::DType::float8))
        .value("float16", DType::float16, HF_DOC(hotfish::DType::float16))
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
    hotfish::python::bindDirect(hf);
    hotfish::python::bindTensor(hf);
    hotfish::python::bindScene(hf);
    hotfish::python::bindCanvas(hf);

    auto pp = hf.def_submodule("physics", R"DOC(Hotfish physics API.

        This module provides physics support with a tensor pipeline flavor that
        interoperates nicely with numpy, tensorflow, pytorch, and other libraries
        using the DLPack ABI.
        )DOC");

    py::enum_<HfDeviceType>(pp, "DeviceType", HF_DOC(HfDeviceType))
        .value("cpu", HF_DEVICE_CPU, "CPU device (always available)")
        .value("cuda", HF_DEVICE_CUDA, "CUDA device (NVIDIA-only)")
        .value("vulkan", HF_DEVICE_VULKAN, "Vulkan compute shader (generally available)")
    ;
    pp.def("get_compute_devices", []() {
        std::vector<std::tuple<HfDeviceType, int>> r;
        const HfDevice* devs;
        int n;
        if (hf_available_devices(&devs, &n) != HF_STATUS_OK) return r;
        for (int i = 0; i < n; ++ i)
            r.emplace_back(HfDeviceType(devs[i].device_type), int(devs[i].device_index));
        return r;
    }, "Get a list of available compute devices");

    py::class_<PyTensor>(pp, "Tensor", HF_DOC(hotfish::physics::Tensor))
        .def_static("from_dlpack", &tensor_from_object, "Create a tensor from an object supporting the __dlpack__ protocol")
        .def_static("zeros", &PyTensor::zeros, "Create a tensor filled with zeros",
            py::arg("shape"), py::arg("dtype") = DType::float32, py::arg("device") = py::none(), py::kw_only(), py::arg("like") = PyTensor())
        .def("__dlpack__", [](PyTensor& self, py::object stream, py::object max_version) {
            (void)stream;
            if (max_version.is_none())
                return py_to_dlpack_legacy(self);
            else
                return py_to_dlpack(self);
        }, "Export a DLPack capsule for use by another array library.",
           py::arg("stream") = py::none(), py::arg("max_version") = py::none())
        .def("__dlpack_device__", [](const PyTensor& self) {
            if (!self.handle) throw std::runtime_error("Tensor is null");
            HfDevice dev;
            if (hf_tensor_device(self.handle, &dev) != HF_STATUS_OK)
                throw std::runtime_error("Unexpected error");
            return py::make_tuple(dev.device_type, dev.device_index);
        }, "Return the DLPack device type and index as a tuple.")
        .def_property_readonly("shape", &PyTensor::shape, "Gets the tensor's shape tuple")
        .def_property_readonly("dtype", &PyTensor::dtype, "Gets the tensor's data type")
    ;

}
