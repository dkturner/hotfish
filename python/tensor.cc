// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "bindings.hpp"

#include <dlpack/dlpack.h>
#include <hotfish/geometry.hpp>
#include <hotfish/tensor.hpp>
#include <algorithm>
#include <limits>
#include <pybind11/operators.h>
#include <pybind11/stl.h>

namespace hotfish::python {
namespace {

template <typename Managed>
struct DLPackExport {
    py::object owner;
    std::vector<int64_t> shape, strides;
    Managed managed{};

    static void release(Managed* tensor) {
        py::gil_scoped_acquire lock;
        delete static_cast<DLPackExport*>(tensor->manager_ctx);
    }
};

class ExternalAccess {
public:
    ExternalAccess(py::object owner, std::optional<std::uintptr_t> cudaStream)
        : owner(std::move(owner)), cudaStream(cudaStream) {}

    ~ExternalAccess() {
        if (memory.data) {
            try {
                close();
            } catch (const std::exception& error) {
                PyErr_SetString(PyExc_RuntimeError, error.what());
                PyErr_WriteUnraisable(owner.ptr());
            }
        }
    }

    ExternalAccess& open() {
        if (handoff || memory.data)
            throw std::logic_error("external tensor access is already active");
        transfer([&](tensor::Tensor& storage) {
            memory = cudaStream ? storage.beginExternalAccess(*cudaStream) : storage.beginExternalAccess();
        });
        return *this;
    }

    void close() {
        if (handoff)
            throw std::logic_error("an external tensor handoff is already in progress");
        if (memory.data)
            transfer([&](tensor::Tensor& storage) { storage.endExternalAccess(); memory = {}; });
    }

    std::pair<int, int> device() const {
        if (handoff || !memory.data)
            throw std::logic_error("enter the external tensor access context before exporting DLPack");
        return memory.cudaDevice >= 0 ? std::pair<int, int>{kDLCUDA, memory.cudaDevice}
                                     : std::pair<int, int>{kDLCPU, 0};
    }

    py::capsule dlpack(const py::object& consumerStream, std::optional<std::pair<uint32_t, uint32_t>> version,
                       std::optional<std::pair<int, int>> requested, std::optional<bool> copy) const {
        const auto actual = device();
        if (copy.value_or(false) || (requested && *requested != actual))
            throw py::buffer_error("external tensor access can only export the existing storage and device");
        if (cudaStream) {
            // CUDA's default stream handle is 0. DLPack names the legacy stream with 1.
            const auto expected = *cudaStream == 0 ? 1 : *cudaStream;
            if (!py::isinstance<py::int_>(consumerStream) ||
                (!py::int_(expected).equal(consumerStream) && !(expected == 1 && py::int_(0).equal(consumerStream))))
                throw py::buffer_error("DLPack consumer must use the CUDA stream supplied to external_access");
        }
        if (version && version->first >= DLPACK_MAJOR_VERSION) {
            auto minor = version->first == DLPACK_MAJOR_VERSION
                ? std::min(version->second, uint32_t(DLPACK_MINOR_VERSION)) : uint32_t(DLPACK_MINOR_VERSION);
            return capsule<DLManagedTensorVersioned>({DLPACK_MAJOR_VERSION, minor});
        }
        return capsule<DLManagedTensor>({});
    }

    void copyCuda(const py::capsule& capsule, size_t width, size_t rows, bool toHotfish, bool matchShape = false) {
        const auto [type, index] = device();
        if (type != kDLCUDA || cudaStream)
            throw py::value_error("a CUDA copy requires blocking external access to CUDA storage");
        auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule.ptr(), "dltensor"));
        if (!managed)
            throw py::error_already_set();
        const auto& external = managed->dl_tensor;
        const auto& view = owner.cast<const tensor::Tensor&>().view();
        const auto bytes = view.region().byteSize;
        const auto code = view.dtype() == DType::float32 ? kDLFloat : kDLUInt;
        if (!width || !rows || width % 4 || bytes % rows || width > bytes / rows ||
            external.ndim < 0 || external.ndim > 8 || !external.data || (external.ndim && !external.shape) ||
            external.device.device_type != kDLCUDA || external.device.device_id != index ||
            external.dtype.code != code || external.dtype.bits != 32 || external.dtype.lanes != 1 || external.byte_offset % 4)
            throw py::value_error("the DLPack tensor must match the CUDA device, dtype and copy layout");
        if (matchShape && (size_t(external.ndim) != view.shape().size() ||
            !std::equal(view.shape().begin(), view.shape().end(), external.shape)))
            throw py::value_error("the DLPack tensor shape must match Hotfish storage");
        size_t elements = 1;
        const auto required = width / 4 * rows;
        for (int axis = external.ndim - 1; axis >= 0; --axis) {
            const auto n = external.shape[axis];
            if (n <= 0 || uint64_t(n) > required / elements ||
                (external.strides && n > 1 && external.strides[axis] != int64_t(elements)))
                throw py::value_error("the DLPack tensor must be packed and match the number of copied items");
            elements *= size_t(n);
        }
        if (elements != required || external.byte_offset > std::numeric_limits<std::uintptr_t>::max() -
                                                          reinterpret_cast<std::uintptr_t>(external.data))
            throw py::value_error("the DLPack tensor size or byte offset is invalid");
        auto* pointer = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(external.data) + external.byte_offset);
        transfer([&](tensor::Tensor&) {
            if (toHotfish)
                tensor::copyCudaRows(index, memory.data, bytes / rows, pointer, width, width, rows);
            else
                tensor::copyCudaRows(index, pointer, width, memory.data, bytes / rows, width, rows);
        });
    }

    void copyPackedCuda(const py::capsule& capsule, bool toHotfish) {
        const auto bytes = owner.cast<const tensor::Tensor&>().view().region().byteSize;
        copyCuda(capsule, bytes, 1, toHotfish, true);
    }

private:
    py::object owner;
    std::optional<std::uintptr_t> cudaStream;
    tensor::Tensor::ExternalMemory memory{};
    bool handoff = false;

    void transfer(auto operation) {
        auto& storage = owner.cast<tensor::Tensor&>();
        handoff = true;
        try {
            py::gil_scoped_release unlock;
            operation(storage);
        } catch (...) {
            handoff = false;
            throw;
        }
        handoff = false;
    }

    template <typename Managed>
    static const char* capsuleName() {
        if constexpr (std::is_same_v<Managed, DLManagedTensorVersioned>)
            return "dltensor_versioned";
        return "dltensor";
    }

    template <typename Managed>
    py::capsule capsule(DLPackVersion version) const {
        const auto& view = owner.cast<const tensor::Tensor&>().view();
        const auto [type, index] = device();
        auto exported = std::make_unique<DLPackExport<Managed>>();
        exported->owner = owner;
        exported->shape.assign(view.shape().begin(), view.shape().end());
        exported->strides.assign(view.strides().begin(), view.strides().end());
        auto& managed = exported->managed;
        managed.manager_ctx = exported.get();
        managed.deleter = DLPackExport<Managed>::release;
        managed.dl_tensor = {
            .data = memory.data, .device = {static_cast<DLDeviceType>(type), index},
            .ndim = static_cast<int32_t>(exported->shape.size()),
            .dtype = {static_cast<uint8_t>(view.dtype() == DType::float32 ? kDLFloat : kDLUInt), 32, 1},
            .shape = exported->shape.data(), .strides = exported->strides.data(), .byte_offset = 0,
        };
        if constexpr (std::is_same_v<Managed, DLManagedTensorVersioned>)
            managed.version = version;
        auto result = py::capsule(&managed, capsuleName<Managed>(), [](PyObject* capsule) {
            if (PyCapsule_IsValid(capsule, capsuleName<Managed>()))
                DLPackExport<Managed>::release(static_cast<Managed*>(PyCapsule_GetPointer(capsule, capsuleName<Managed>())));
        });
        exported.release();
        return result;
    }
};

tensor::Expr subscript(tensor::Expr expression, const py::object& key) {
    if (py::isinstance<tensor::Expr>(key))
        return expression[key.cast<tensor::Expr>()];
    auto items = py::isinstance<py::tuple>(key) ? key.cast<py::tuple>() : py::make_tuple(key);
    uint32_t axis = 0;
    for (auto item : items) {
        if (item.is_none()) {
            expression = tensor::unsqueeze(expression, axis++);
            continue;
        }
        if (axis >= expression.shape().size())
            throw py::index_error("too many tensor indices");
        if (py::isinstance<py::slice>(item)) {
            if (!item.attr("start").is_none() || !item.attr("stop").is_none() ||
                !item.attr("step").is_none())
                throw py::index_error("tensor subscripts support full slices, integer indices, and None");
            ++axis;
        } else if (py::isinstance<py::int_>(item)) {
            auto index = item.cast<int64_t>();
            const auto size = static_cast<int64_t>(expression.shape()[axis]);
            if (index < 0)
                index += size;
            if (index < 0 || index >= size)
                throw py::index_error("tensor selection index is out of range");
            expression = tensor::select(expression, axis, static_cast<uint32_t>(index));
        } else {
            throw py::index_error("unsupported tensor subscript");
        }
    }
    return expression;
}

} // namespace

void bindTensor(py::module_& root) {
    using namespace tensor;
    using Policy = py::return_value_policy;
    auto module = root.def_submodule("tensor", "Declarative numerical computation on Direct buffers.");

    py::class_<TensorView>(module, "TensorView", HF_DOC(hotfish::tensor::TensorView))
        .def(py::init([](Buffer& buffer, Shape shape, Shape strides, size_t offset, DType dtype) {
            if (offset > buffer.size())
                throw py::value_error("tensor view offset exceeds the buffer size");
            return TensorView({&buffer, offset, buffer.size() - offset}, std::move(shape), std::move(strides), dtype);
        }), py::arg("buffer"), py::arg("shape"), py::arg("strides") = Shape{}, py::arg("offset") = 0,
            py::kw_only(), py::arg("dtype") = DType::float32, py::keep_alive<1, 2>())
        .def_property_readonly("shape", &TensorView::shape)
        .def_property_readonly("strides", &TensorView::strides)
        .def_property_readonly("dtype", &TensorView::dtype, HF_DOC(hotfish::tensor::TensorView::dtype))
        .def_property_readonly("offset", [](const TensorView& view) { return view.region().byteOffset; })
        .def_property_readonly("byte_size", [](const TensorView& view) { return view.region().byteSize; })
        .def_property_readonly("buffer", [](const TensorView& view) { return view.region().buffer; },
                               Policy::reference_internal);
    py::class_<ExternalAccess>(module, "ExternalAccess", "Exclusive access to tensor storage from another framework.")
        .def("__enter__", &ExternalAccess::open, Policy::reference_internal)
        .def("__exit__", [](ExternalAccess& access, py::object, py::object, py::object) { access.close(); })
        .def("__dlpack_device__", &ExternalAccess::device)
        .def("_copy_cuda", &ExternalAccess::copyCuda, py::arg("capsule"), py::arg("width"),
             py::arg("rows"), py::arg("to_hotfish"), py::arg("match_shape") = false)
        .def("copy_from_dlpack", [](ExternalAccess& access, const py::capsule& source) {
            access.copyPackedCuda(source, true);
        }, "Copy a packed CUDA DLPack tensor into this allocation during blocking external access.", py::arg("source"))
        .def("copy_to_dlpack", [](ExternalAccess& access, const py::capsule& destination) {
            access.copyPackedCuda(destination, false);
        }, "Copy this allocation into a packed CUDA DLPack tensor during blocking external access.", py::arg("destination"))
        .def("__dlpack__", [](const ExternalAccess& access, const py::object& stream, std::optional<std::pair<uint32_t, uint32_t>> version,
                             std::optional<std::pair<int, int>> device, std::optional<bool> copy) {
            return access.dlpack(stream, version, device, copy);
        }, py::arg("stream") = py::none(), py::kw_only(), py::arg("max_version") = py::none(),
           py::arg("dl_device") = py::none(), py::arg("copy") = py::none());
    py::class_<Tensor>(module, "Tensor", HF_DOC(hotfish::tensor::Tensor))
        .def(py::init([](ResourceGroup& resources, Shape shape, bool hostVisible, DType dtype, bool cudaShared) {
            auto usage = BufferUsage{};
            if (hostVisible)
                usage = usage | BufferUsageFlag::Shared;
            if (cudaShared)
                usage = usage | BufferUsageFlag::CudaShared;
            return Tensor(resources, std::move(shape), usage, dtype);
        }), py::arg("resources"), py::arg("shape"), py::kw_only(), py::arg("host_visible") = false,
            py::arg("dtype") = DType::float32, py::arg("cuda_shared") = false, py::keep_alive<1, 2>())
        .def_property_readonly("view", &Tensor::view, Policy::reference_internal)
        .def("external_access", [](py::object self, std::optional<std::uintptr_t> stream) {
            return std::make_unique<ExternalAccess>(std::move(self), stream);
        }, "Hand this allocation to a DLPack consumer. Pass a CUDA stream handle to enqueue the handoffs on that stream.",
           py::kw_only(), py::arg("stream") = py::none());

    module.def("copy_from_image", [](PythonDrawContext& frame, Image& image, const TensorView& destination) {
        frame.get().copyToTensor(image, destination);
    }, HF_DOC(hotfish::DrawContext::copyToTensor), py::arg("frame"), py::arg("image"), py::arg("destination"));
    module.def("_storage_buffer_alignment", &storageBufferAlignment, py::arg("device"));

    py::class_<Expr>(module, "Expr", HF_DOC(hotfish::tensor::Expr))
        .def(py::init<float>(), py::arg("constant"))
        .def_property_readonly("shape", &Expr::shape)
        .def_property_readonly("dtype", &Expr::dtype)
        .def_property_readonly("name", &Expr::name)
        .def_property_readonly("is_parameter", &Expr::isParameter)
        .def("__getitem__", &subscript, py::arg("index"),
             "Gather by uint32 expression, select an integer index, or insert an axis with None.")
        .def(py::self + py::self).def(py::self + float()).def(float() + py::self)
        .def(py::self - py::self).def(py::self - float()).def(float() - py::self)
        .def(py::self * py::self).def(py::self * float()).def(float() * py::self)
        .def(py::self / py::self).def(py::self / float()).def(float() / py::self);
    py::implicitly_convertible<float, Expr>();
    module.def("input", &input, HF_DOC(hotfish::tensor::input), py::arg("name"), py::arg("shape"),
               py::arg("dtype") = DType::float32);
    module.def("parameter", &parameter, HF_DOC(hotfish::tensor::parameter), py::arg("name"));
    module.def("gather", &gather, HF_DOC(hotfish::tensor::gather), py::arg("values"), py::arg("indices"));
    module.def("select", &select, HF_DOC(hotfish::tensor::select), py::arg("values"), py::arg("axis"), py::arg("index"));
    module.def("unsqueeze", &unsqueeze, HF_DOC(hotfish::tensor::unsqueeze), py::arg("values"), py::arg("axis"));
    module.def("maximum", &maximum, HF_DOC(hotfish::tensor::maximum), py::arg("lhs"), py::arg("rhs"));
    module.def("sum", &sum, HF_DOC(hotfish::tensor::sum), py::arg("values"), py::arg("axis"));
    module.def("norm", &norm, HF_DOC(hotfish::tensor::norm), py::arg("values"), py::arg("axis"));
    module.def("scatter_sum", &scatter_sum, HF_DOC(hotfish::tensor::scatter_sum),
               py::arg("indices"), py::arg("values"), py::arg("size"));
    module.def("vjp", [](const std::vector<Expr>& outputs, const std::vector<Expr>& wrt,
                         const std::vector<Expr>& cotangents) { return vjp(outputs, wrt, cotangents); },
               HF_DOC(hotfish::tensor::vjp), py::arg("outputs"), py::arg("wrt"), py::arg("cotangents"));
    module.def("grad", &grad, HF_DOC(hotfish::tensor::grad), py::arg("loss"), py::arg("wrt"));
    module.def("compile", [](ResourceGroup& resources, const std::vector<Expr>& inputs,
                              const std::vector<Expr>& outputs) {
        return tensor::compile(resources, inputs, outputs);
    }, HF_DOC(hotfish::tensor::compile), py::arg("resources"), py::arg("inputs"), py::arg("outputs"),
       py::keep_alive<0, 1>());

    py::class_<SignedDistanceSampler>(module, "SignedDistanceSampler", "Sample an SDF using Vulkan tensors.")
        .def(py::init<ResourceGroup&, const geom::SignedDistanceField&>(), py::arg("resources"), py::arg("field"),
             py::keep_alive<1, 2>())
        .def("run", &SignedDistanceSampler::run, py::arg("device"), py::arg("points"), py::arg("samples"))
        .def("record", [](const SignedDistanceSampler& sampler, PythonDrawContext& frame, const TensorView& points,
                          const TensorView& samples) { sampler.record(frame.get(), points, samples); },
             py::arg("frame"), py::arg("points"), py::arg("samples"));

    py::class_<Program>(module, "Program", HF_DOC(hotfish::tensor::Program))
        .def_property_readonly("glsl", &Program::glsl, HF_DOC(hotfish::tensor::Program::glsl))
        .def_property_readonly("shaders", &Program::shaders, HF_DOC(hotfish::tensor::Program::shaders))
        .def_property_readonly("workgroups", &Program::workgroups, HF_DOC(hotfish::tensor::Program::workgroups))
        .def("run", [](const Program& program, Device& device, const std::vector<Argument>& inputs,
                       const std::vector<TensorView>& outputs) {
            program.run(device, inputs, outputs);
        }, HF_DOC(hotfish::tensor::Program::run), py::arg("device"), py::arg("inputs"), py::arg("outputs"))
        .def("submit", [](const Program& program, Device& device, const std::vector<Argument>& inputs,
                          const std::vector<TensorView>& outputs) {
            return program.submit(device, inputs, outputs);
        }, HF_DOC(hotfish::tensor::Program::submit), py::arg("device"), py::arg("inputs"), py::arg("outputs"),
           py::keep_alive<0, 2>())
        .def("record", [](const Program& program, PythonDrawContext& frame, const std::vector<Argument>& inputs,
                          const std::vector<TensorView>& outputs) {
            program.record(frame.get(), inputs, outputs);
        }, HF_DOC(hotfish::tensor::Program::record), py::arg("frame"), py::arg("inputs"), py::arg("outputs"));

    py::class_<Sequence>(module, "Sequence", HF_DOC(hotfish::tensor::Sequence))
        .def(py::init<>())
        .def("append", [](py::object self, const Program& program, const py::sequence& inputs,
                          const py::sequence& outputs) {
            const auto inputSnapshot = py::tuple(inputs), outputSnapshot = py::tuple(outputs);
            auto in = inputSnapshot.cast<std::vector<Argument>>();
            auto out = outputSnapshot.cast<std::vector<TensorView>>();
            self.cast<Sequence&>().append(program, in, out);
            py::detail::keep_alive_impl(self, inputSnapshot);
            py::detail::keep_alive_impl(self, outputSnapshot);
        }, HF_DOC(hotfish::tensor::Sequence::append), py::arg("program"), py::arg("inputs"), py::arg("outputs"),
           py::keep_alive<1, 2>())
        .def("run", &Sequence::run, HF_DOC(hotfish::tensor::Sequence::run), py::arg("device"), py::arg("repetitions") = 1)
        .def("submit", &Sequence::submit, HF_DOC(hotfish::tensor::Sequence::submit), py::arg("device"),
             py::arg("repetitions") = 1, py::keep_alive<0, 2>())
        .def("record", [](const Sequence& sequence, PythonDrawContext& frame, uint32_t repetitions) {
            sequence.record(frame.get(), repetitions);
        }, HF_DOC(hotfish::tensor::Sequence::record), py::arg("frame"), py::arg("repetitions") = 1);
}

} // namespace hotfish::python
