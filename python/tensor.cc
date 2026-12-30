// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "bindings.hpp"

#include <dlpack/dlpack.h>
#include <hotfish/geometry.hpp>
#include <hotfish/tensor.hpp>
#include <hotfish/rollout.hpp>
#include <algorithm>
#include <limits>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/stl.h>
#ifdef __linux__
#include <dlfcn.h>
#endif

namespace hotfish::python {
namespace {

DLDataType dlpackType(DType dtype) {
    switch (dtype) {
    case DType::float16: return {kDLFloat, 16, 1};
    case DType::bfloat16: return {kDLBfloat, 16, 1};
    case DType::float32: return {kDLFloat, 32, 1};
    case DType::uint8: return {kDLUInt, 8, 1};
    case DType::int32: return {kDLInt, 32, 1};
    case DType::uint32: return {kDLUInt, 32, 1};
    default: throw py::value_error("unsupported DLPack tensor dtype");
    }
}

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
        : owner(std::move(owner)), view(this->owner.cast<const tensor::TensorView&>()), cudaStream(cudaStream) {}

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
        transfer([&] { memory = tensor::beginExternalAccess(view, cudaStream); });
        return *this;
    }

    void close() {
        if (handoff)
            throw std::logic_error("an external tensor handoff is already in progress");
        if (memory.data) {
            transfer([&] { tensor::endExternalAccess(view); });
            memory = {};
        }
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
        if (!view.isPacked())
            throw py::value_error("a CUDA copy requires a packed Hotfish view");
        const auto bytes = view.region().byteSize;
        const auto element = dlpackType(view.dtype());
        const auto item = dtype_size(view.dtype());
        if (!width || !rows || width % item || bytes % rows || width > bytes / rows ||
            external.ndim < 0 || external.ndim > 8 || !external.data || (external.ndim && !external.shape) ||
            external.device.device_type != kDLCUDA || external.device.device_id != index ||
            external.dtype.code != element.code || external.dtype.bits != element.bits || external.dtype.lanes != 1 ||
            external.byte_offset % item)
            throw py::value_error("the DLPack tensor must match the CUDA device, dtype and copy layout");
        if (matchShape && (size_t(external.ndim) != view.shape().size() ||
            !std::equal(view.shape().begin(), view.shape().end(), external.shape)))
            throw py::value_error("the DLPack tensor shape must match Hotfish storage");
        size_t elements = 1;
        const auto required = width / item * rows;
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
        transfer([&] {
            if (toHotfish)
                tensor::copyCudaRows(index, memory.data, bytes / rows, pointer, width, width, rows);
            else
                tensor::copyCudaRows(index, pointer, width, memory.data, bytes / rows, width, rows);
        });
    }

    void copyPackedCuda(const py::capsule& capsule, bool toHotfish) {
        const auto bytes = view.region().byteSize;
        copyCuda(capsule, bytes, 1, toHotfish, true);
    }

private:
    py::object owner;
    const tensor::TensorView& view;
    std::optional<std::uintptr_t> cudaStream;
    tensor::Tensor::ExternalMemory memory{};
    bool handoff = false;

    void transfer(auto operation) {
        handoff = true;
        try {
            py::gil_scoped_release unlock;
            operation();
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
            .dtype = dlpackType(view.dtype()),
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

// Python shapes name dynamic extents with strings.
tensor::Shape toShape(const py::handle& value) {
    tensor::Shape shape;
    for (auto item : py::reinterpret_borrow<py::sequence>(value)) {
        if (py::isinstance<py::str>(item)) {
            shape.push_back(tensor::dim(item.cast<std::string>()));
            continue;
        }
        const auto extent = item.cast<int64_t>();
        if (extent <= 0 || extent >= int64_t(tensor::firstDynamicExtent))
            throw py::value_error("tensor extents must be positive integers or dimension names");
        shape.push_back(uint32_t(extent));
    }
    return shape;
}

py::list fromShape(const tensor::Shape& shape) {
    py::list result;
    for (auto extent : shape) {
        if (tensor::isDynamic(extent))
            result.append(py::str(tensor::dimName(extent)));
        else
            result.append(py::int_(extent));
    }
    return result;
}

uint32_t axisOf(const tensor::Expr& values, int64_t axis, size_t extra = 0) {
    const auto rank = int64_t(values.shape().size() + extra);
    if (axis < 0)
        axis += rank;
    if (axis < 0 || axis >= rank)
        throw std::invalid_argument("tensor axis is out of range");
    return uint32_t(axis);
}

tensor::Expr reshapeTo(const tensor::Expr& values, const py::sequence& target) {
    // Resolve one -1 from the static extents when every extent is known.
    std::vector<int64_t> requested;
    py::list named;
    std::optional<size_t> inferred;
    for (auto item : target) {
        if (!py::isinstance<py::str>(item) && item.cast<int64_t>() == -1) {
            if (inferred)
                throw py::value_error("reshape can infer only one extent");
            inferred = named.size();
            named.append(py::int_(1));
        } else {
            named.append(item);
        }
    }
    auto shape = toShape(named);
    if (inferred) {
        if (std::ranges::any_of(values.shape(), tensor::isDynamic) || std::ranges::any_of(shape, tensor::isDynamic))
            throw py::value_error("reshape can infer an extent only between static shapes");
        uint64_t total = 1, known = 1;
        for (auto extent : values.shape())
            total *= extent;
        for (auto extent : shape)
            known *= extent;
        if (total % known)
            throw py::value_error("reshape must preserve the number of elements");
        shape[*inferred] = uint32_t(total / known);
    }
    return tensor::reshape(values, std::move(shape));
}

std::vector<uint32_t> axesOf(const tensor::Expr& values, const std::vector<int64_t>& axes) {
    std::vector<uint32_t> result;
    for (auto axis : axes)
        result.push_back(axisOf(values, axis));
    return result;
}

tensor::Expr constantOf(const py::object& values, std::optional<DType> dtype) {
    auto numpy = py::module_::import("numpy");
    py::array array = numpy.attr("asarray")(values);
    tensor::Shape shape;
    for (py::ssize_t axis = 0; axis < array.ndim(); ++axis)
        shape.push_back(uint32_t(array.shape(axis)));
    DType type = DType::int32;
    if (dtype) {
        type = *dtype;
    } else {
        const auto arrayType = array.dtype();
        const auto name = arrayType.attr("name").cast<std::string>();
        if (name == "uint8")
            type = DType::uint8;
        else if (name == "bfloat16")
            type = DType::bfloat16;
        else if (arrayType.kind() == 'f')
            type = DType::float32;
        else if (arrayType.kind() == 'u')
            type = DType::uint32;
    }
    if (type == DType::float32 || type == DType::float16 || type == DType::bfloat16) {
        auto data = py::array_t<float, py::array::c_style | py::array::forcecast>(array);
        auto result = tensor::constant(shape, std::span<const float>(data.data(), size_t(data.size())));
        return type == DType::float32 ? result : tensor::cast(result, type);
    }
    if (type == DType::uint8) {
        auto data = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>(array);
        return tensor::constant(shape, std::span<const uint8_t>(data.data(), size_t(data.size())));
    }
    if (type == DType::uint32) {
        auto data = py::array_t<uint32_t, py::array::c_style | py::array::forcecast>(array);
        return tensor::constant(shape, std::span<const uint32_t>(data.data(), size_t(data.size())));
    }
    if (type != DType::int32)
        throw py::value_error("tensor constants support float16, bfloat16, float32, uint8, int32 and uint32");
    auto data = py::array_t<int32_t, py::array::c_style | py::array::forcecast>(array);
    return tensor::constant(shape, std::span<const int32_t>(data.data(), size_t(data.size())));
}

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

const tensor::TensorView& tensorViewOf(const py::object& value) {
    if (py::isinstance<tensor::Tensor>(value)) return value.cast<const tensor::Tensor&>().view();
    if (py::isinstance<tensor::TensorView>(value)) return value.cast<const tensor::TensorView&>();
    throw py::type_error("expected a Tensor or TensorView");
}

tensor::Expr streamGraphInput(py::object graph, const py::object& value) {
    auto input = graph.cast<tensor::StreamGraph&>().input(tensorViewOf(value));
    py::detail::keep_alive_impl(graph, value);
    return input;
}

struct PythonTensorStream {
    tensor::TensorStream stream;
    py::object graph;

    tensor::Expr expression(const py::object& value) const {
        if (py::isinstance<tensor::Expr>(value)) return value.cast<tensor::Expr>();
        return streamGraphInput(graph, value);
    }

    void write(const py::object& items, const py::object& count) {
        if (count.is_none() && py::isinstance<tensor::StreamChunk>(items)) {
            stream.write(items.cast<const tensor::StreamChunk&>());
            return;
        }
        std::optional<tensor::Expr> valid;
        if (PyIndex_Check(count.ptr())) {
            uint32_t size;
            try {
                size = count.cast<uint32_t>();
            } catch (const py::cast_error&) {
                throw py::value_error("a stream count must be a nonnegative uint32 value");
            }
            valid = tensor::full({}, size, DType::uint32);
        } else if (!count.is_none()) {
            valid = expression(count);
        }
        stream.write(expression(items), valid);
    }
};

} // namespace

void bindTensor(py::module_& root) {
    using namespace tensor;
    using Policy = py::return_value_policy;
    auto module = root.def_submodule("tensor", "Declarative numerical computation on Direct buffers.");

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
                               Policy::reference_internal)
        .def("external_access", [](py::object self, std::optional<std::uintptr_t> stream) {
            return std::make_unique<ExternalAccess>(std::move(self), stream);
        }, HF_DOC(hotfish::tensor::beginExternalAccess),
           py::kw_only(), py::arg("stream") = py::none());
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
            return std::make_unique<ExternalAccess>(self.attr("view"), stream);
        }, "Hand this allocation to a DLPack consumer. Pass a CUDA stream handle to enqueue the handoffs on that stream.",
           py::kw_only(), py::arg("stream") = py::none());

    module.def("copy_from_image", [](PythonDrawContext& frame, Image& image, const TensorView& destination) {
        frame.get().copyToTensor(image, destination);
    }, HF_DOC(hotfish::DrawContext::copyToTensor), py::arg("frame"), py::arg("image"), py::arg("destination"));
    module.def("_storage_buffer_alignment", &storageBufferAlignment, py::arg("device"));
    module.def("_find_cuda_allocation", [](std::uintptr_t pointer) -> std::optional<py::tuple> {
        const auto found = findCudaAllocation(reinterpret_cast<const void*>(pointer));
        if (!found)
            return std::nullopt;
        return py::make_tuple(reinterpret_cast<std::uintptr_t>(found->base), found->size, found->cudaDevice,
                              found->serial);
    }, py::arg("pointer"));
    module.def("_import_cuda", [](py::object resources, std::uintptr_t pointer, Shape shape, Shape strides,
                                  DType dtype, py::object owner) {
        // The view owns a child group holding the import, so it lives as long as the view and its users.
        auto group = std::shared_ptr<ResourceGroup>(resources.cast<ResourceGroup&>().addResourceGroup());
        const auto region = importCudaBuffer(*group, reinterpret_cast<const void*>(pointer));
        auto view = py::cast(TensorView(region, std::move(shape), std::move(strides), dtype));
        auto import = py::capsule(new std::shared_ptr<ResourceGroup>(std::move(group)), [](void* group) {
            delete static_cast<std::shared_ptr<ResourceGroup>*>(group);
        });
        py::detail::keep_alive_impl(view, import);
        py::detail::keep_alive_impl(view, resources);
        if (!owner.is_none())
            py::detail::keep_alive_impl(view, owner);
        return view;
    }, py::arg("resources"), py::arg("pointer"), py::arg("shape"), py::arg("strides"), py::arg("dtype"),
       py::arg("owner") = py::none());
    module.def("_cuda_allocator_library", []() -> std::optional<std::string> {
#ifdef __linux__
        Dl_info info{};
        if (dladdr(reinterpret_cast<void*>(&hotfish_cuda_malloc), &info) && info.dli_fname)
            return std::string(info.dli_fname);
#endif
        return std::nullopt;
    });

    py::class_<Expr>(module, "Expr", HF_DOC(hotfish::tensor::Expr))
        .def(py::init<float>(), py::arg("constant"))
        .def_property_readonly("shape", [](const Expr& expr) { return fromShape(expr.shape()); },
                               "Extents, with dynamic dimensions given by name.")
        .def_property_readonly("dtype", &Expr::dtype)
        .def_property_readonly("name", &Expr::name)
        .def_property_readonly("is_parameter", &Expr::isParameter)
        .def("__getitem__", &subscript, py::arg("index"),
             "Gather by integer expression, select an integer index, or insert an axis with None.")
        .def(py::self + py::self).def(py::self + float()).def(float() + py::self)
        .def(py::self - py::self).def(py::self - float()).def(float() - py::self)
        .def(py::self * py::self).def(py::self * float()).def(float() * py::self)
        .def(py::self / py::self).def(py::self / float()).def(float() / py::self)
        .def(-py::self)
        .def("__abs__", [](const Expr& values) { return tensor::abs(values); })
        .def("__pow__", [](const Expr& base, const Expr& exponent) { return tensor::pow(base, exponent); })
        .def("__rpow__", [](const Expr& exponent, float base) { return tensor::pow(Expr(base), exponent); })
        .def("__matmul__", [](const Expr& lhs, const Expr& rhs) { return tensor::matmul(lhs, rhs); })
        .def("__lt__", [](const Expr& lhs, const Expr& rhs) { return tensor::less(lhs, rhs); })
        .def("__gt__", [](const Expr& lhs, const Expr& rhs) { return tensor::greater(lhs, rhs); })
        .def("reshape", [](const Expr& values, py::args shape) {
            const bool packed = shape.size() == 1 && py::isinstance<py::sequence>(shape[0]) &&
                                !py::isinstance<py::str>(shape[0]);
            return reshapeTo(values, packed ? shape[0].cast<py::sequence>() : py::sequence(shape));
        }, "Reshape to the given extents. One extent may be -1 when both shapes are static.")
        .def("permute", [](const Expr& values, py::args axes) {
            return tensor::permute(values, axesOf(values, axes.size() == 1 && py::isinstance<py::sequence>(axes[0])
                ? axes[0].cast<std::vector<int64_t>>() : axes.cast<std::vector<int64_t>>()));
        }, "Reorder axes.")
        .def("transpose", [](const Expr& values, int64_t first, int64_t second) {
            return tensor::transpose(values, axisOf(values, first), axisOf(values, second));
        }, py::arg("dim0") = -2, py::arg("dim1") = -1, "Swap two axes, by default the last two.")
        .def("astype", &tensor::cast, py::arg("dtype"), "Convert to another dtype.");
    py::implicitly_convertible<float, Expr>();
    // Integer literals such as x > 0 or x ** 2 convert through the float constructor.
    py::implicitly_convertible<py::int_, Expr>();
    module.def("input", [](std::string name, const py::sequence& shape, DType dtype) {
        return input(std::move(name), toShape(shape), dtype);
    }, HF_DOC(hotfish::tensor::input), py::arg("name"), py::arg("shape"), py::arg("dtype") = DType::float32);
    module.def("parameter", &parameter, HF_DOC(hotfish::tensor::parameter), py::arg("name"));
    module.def("constant", &constantOf,
               "Embed array data in a program. Byte arrays and bfloat16 arrays keep their dtype by default.",
               py::arg("values"), py::arg("dtype") = py::none());
    module.def("full", [](const py::sequence& shape, double value, DType dtype) {
        return full(toShape(shape), value, dtype);
    }, HF_DOC(hotfish::tensor::full), py::arg("shape"), py::arg("value"), py::arg("dtype") = DType::float32);
    module.def("gather", &gather, HF_DOC(hotfish::tensor::gather), py::arg("values"), py::arg("indices"));
    module.def("select", [](const Expr& values, int64_t axis, uint32_t index) {
        return select(values, axisOf(values, axis), index);
    }, HF_DOC(hotfish::tensor::select), py::arg("values"), py::arg("axis"), py::arg("index"));
    module.def("unsqueeze", [](const Expr& values, int64_t axis) {
        return unsqueeze(values, axisOf(values, axis, 1));
    }, HF_DOC(hotfish::tensor::unsqueeze), py::arg("values"), py::arg("axis"));
    module.def("reshape", [](const Expr& values, const py::sequence& shape) { return reshapeTo(values, shape); },
               HF_DOC(hotfish::tensor::reshape), py::arg("values"), py::arg("shape"));
    module.def("permute", [](const Expr& values, const std::vector<int64_t>& axes) {
        return permute(values, axesOf(values, axes));
    }, HF_DOC(hotfish::tensor::permute), py::arg("values"), py::arg("axes"));
    module.def("transpose", [](const Expr& values, int64_t first, int64_t second) {
        return transpose(values, axisOf(values, first), axisOf(values, second));
    }, HF_DOC(hotfish::tensor::transpose), py::arg("values"), py::arg("dim0") = -2, py::arg("dim1") = -1);
    module.def("matmul", &matmul, HF_DOC(hotfish::tensor::matmul), py::arg("lhs"), py::arg("rhs"));
    module.def("einsum", [](std::string_view subscripts, py::args operands) {
        return einsum(subscripts, operands.cast<std::vector<Expr>>());
    }, HF_DOC(hotfish::tensor::einsum, "(std::string_view,std::span<const Expr>)"), py::arg("subscripts"));
    module.def("maximum", &maximum, HF_DOC(hotfish::tensor::maximum), py::arg("lhs"), py::arg("rhs"));
    module.def("minimum", &minimum, HF_DOC(hotfish::tensor::minimum), py::arg("lhs"), py::arg("rhs"));
    module.def("pow", &tensor::pow, HF_DOC(hotfish::tensor::pow), py::arg("base"), py::arg("exponent"));
    module.def("less", &less, HF_DOC(hotfish::tensor::less), py::arg("lhs"), py::arg("rhs"));
    module.def("greater", &greater, HF_DOC(hotfish::tensor::greater), py::arg("lhs"), py::arg("rhs"));
    module.def("equal", &equal, HF_DOC(hotfish::tensor::equal), py::arg("lhs"), py::arg("rhs"));
    module.def("where", &where, HF_DOC(hotfish::tensor::where), py::arg("condition"), py::arg("when_true"),
               py::arg("when_false"));
    module.def("cast", &cast, HF_DOC(hotfish::tensor::cast), py::arg("values"), py::arg("dtype"));
    module.def("sqrt", &tensor::sqrt, "Elementwise square root.", py::arg("values"));
    module.def("floor", &tensor::floor, "Elementwise floor, with zero derivative.", py::arg("values"));
    module.def("exp", &tensor::exp, "Elementwise natural exponential.", py::arg("values"));
    module.def("log", &tensor::log, HF_DOC(hotfish::tensor::log), py::arg("values"));
    module.def("sin", &tensor::sin, "Elementwise sine.", py::arg("values"));
    module.def("cos", &tensor::cos, "Elementwise cosine.", py::arg("values"));
    module.def("tanh", &tensor::tanh, "Elementwise hyperbolic tangent.", py::arg("values"));
    module.def("abs", &tensor::abs, HF_DOC(hotfish::tensor::abs), py::arg("values"));
    module.def("atan2", &tensor::atan2, "Elementwise four-quadrant arctangent of y / x.", py::arg("y"), py::arg("x"));
    module.def("grid_index", &grid_index, HF_DOC(hotfish::tensor::grid_index), py::arg("coordinates"),
               py::arg("width"), py::arg("height"));
    module.def("stack", [](const std::vector<Expr>& values) { return stack(values); },
               HF_DOC(hotfish::tensor::stack), py::arg("values"));
    module.def("concat", [](py::iterable parts, int32_t axis) -> py::object {
        // Own the inputs through the dispatch, including tensors yielded by generators.
        const py::tuple snapshot(parts);
        if (snapshot.size() == 0) throw py::value_error("concat needs at least one tensor");
        const bool symbolic = py::isinstance<Expr>(snapshot[0]);
        for (const auto& part : snapshot) {
            if (symbolic ? !py::isinstance<Expr>(part) : !py::isinstance<Tensor>(part))
                throw py::type_error("concat parts must be all tensors or all expressions");
        }
        if (symbolic)
            return py::cast(tensor::concat(snapshot.cast<std::vector<Expr>>(), axis));
        const auto tensors = snapshot.cast<std::vector<const Tensor*>>();
        std::unique_ptr<Tensor> joined;
        {
            py::gil_scoped_release release;
            joined = Tensor::concat(tensors, axis);
        }
        auto owner = py::cast(joined->ownerDevice(), Policy::reference);
        auto result = py::cast(std::move(joined));
        py::detail::keep_alive_impl(result, owner);
        return result;
    }, "Join tensors or expressions along an existing axis. Tensors produce a new packed allocation on the same device.",
       py::arg("parts"), py::arg("axis") = 0);
    module.attr("Tensor").attr("concat") = py::staticmethod(module.attr("concat"));
    module.def("materialize", &materialize, HF_DOC(hotfish::tensor::materialize), py::arg("values"));
    const auto reduction = [&](const char* name, Expr (*function)(const Expr&, uint32_t), const char* doc) {
        module.def(name, [function](const Expr& values, int64_t axis) { return function(values, axisOf(values, axis)); },
                   doc, py::arg("values"), py::arg("axis"));
    };
    reduction("sum", &sum, HF_DOC(hotfish::tensor::sum));
    module.def("sum", [](const Expr& values, int64_t axis, const Expr& lengths) {
        return sum_valid(values, axisOf(values, axis), lengths);
    }, HF_DOC(hotfish::tensor::sum_valid), py::arg("values"), py::arg("axis"), py::kw_only(), py::arg("lengths"));
    reduction("mean", &mean, HF_DOC(hotfish::tensor::mean));
    reduction("amax", &amax, HF_DOC(hotfish::tensor::amax));
    reduction("amin", &amin, HF_DOC(hotfish::tensor::amin));
    reduction("norm", &norm, HF_DOC(hotfish::tensor::norm));
    auto scatter = [&](const char* name, auto operation, const char* doc) {
        module.def(name, [operation](const Expr& indices, const Expr& values, const py::object& size) {
            return operation(indices, values, toShape(py::make_tuple(size)).front());
        }, doc, py::arg("indices"), py::arg("values"), py::arg("size"));
    };
    scatter("scatter_sum", &scatter_sum, HF_DOC(hotfish::tensor::scatter_sum));
    scatter("scatter_min", &scatter_min, HF_DOC(hotfish::tensor::scatter_min));
    scatter("scatter_max", &scatter_max, HF_DOC(hotfish::tensor::scatter_max));
    module.def("vjp", [](const std::vector<Expr>& outputs, const std::vector<Expr>& wrt,
                         const std::vector<Expr>& cotangents) { return vjp(outputs, wrt, cotangents); },
               HF_DOC(hotfish::tensor::vjp), py::arg("outputs"), py::arg("wrt"), py::arg("cotangents"));
    module.def(
        "map_elements",
        [](const std::vector<Expr>& inputs, const std::vector<Expr>& outputs, const std::vector<Expr>& args) {
            return mapElements(inputs, outputs, args);
        },
        py::arg("inputs"), py::arg("outputs"), py::arg("arguments"));
    module.def(
        "element_derivatives",
        [](const Expr& energy, const std::vector<Expr>& variables) {
            auto d = elementDerivatives(energy, variables);
            return std::make_pair(std::move(d.gradient), std::move(d.hessian));
        },
        "Gradient and packed upper Hessian of a scalar element energy.", py::arg("energy"), py::arg("variables"));
    module.def("grad", &grad, HF_DOC(hotfish::tensor::grad), py::arg("loss"), py::arg("wrt"));
    py::class_<Program> programClass(module, "Program", HF_DOC(hotfish::tensor::Program));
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

    programClass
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
        .def_property_readonly("writable_bytes", &Sequence::writableBytes)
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
        .def("append_sdf", [](Sequence& self, const SignedDistanceSampler& sampler, const TensorView& points,
                              const TensorView& samples) {
            sampler.append(self, points, samples);
        }, py::arg("sampler"), py::arg("points"), py::arg("samples"), py::keep_alive<1, 2>(),
           py::keep_alive<1, 3>(), py::keep_alive<1, 4>())
        .def("append_dispatch", [](py::object self, ComputePipeline& pipeline, py::sequence bindings,
                                   std::array<uint32_t, 3> groups, py::bytes pushConstants) {
            const auto snapshot = py::tuple(bindings);
            std::string bytes = pushConstants;
            self.cast<Sequence&>().appendDispatch(pipeline, snapshot.cast<std::vector<ComputeBinding>>(), groups,
                                                  std::as_bytes(std::span(bytes)));
            py::detail::keep_alive_impl(self, snapshot);
        }, HF_DOC(hotfish::tensor::Sequence::appendDispatch), py::arg("pipeline"), py::arg("bindings"),
           py::arg("groups"), py::arg("push_constants") = py::bytes(), py::keep_alive<1, 2>())
        .def("append_if", [](py::object self, const TensorView& condition, py::object body) {
            self.cast<Sequence&>().appendIf(condition, body.cast<const Sequence&>());
            py::detail::keep_alive_impl(self, body);
        }, HF_DOC(hotfish::tensor::Sequence::appendIf), py::arg("condition"), py::arg("body"), py::keep_alive<1, 2>())
        .def("append_while", [](py::object self, const TensorView& condition, py::object body, uint32_t iterations) {
            self.cast<Sequence&>().appendWhile(condition, body.cast<const Sequence&>(), iterations);
            py::detail::keep_alive_impl(self, body);
        }, HF_DOC(hotfish::tensor::Sequence::appendWhile), py::arg("condition"), py::arg("body"),
           py::arg("max_iterations"), py::keep_alive<1, 2>())
        .def("run", &Sequence::run, HF_DOC(hotfish::tensor::Sequence::run), py::arg("device"), py::arg("repetitions") = 1)
        .def("submit", &Sequence::submit, HF_DOC(hotfish::tensor::Sequence::submit), py::arg("device"),
             py::arg("repetitions") = 1, py::keep_alive<0, 1>(), py::keep_alive<0, 2>())
        .def("record", [](const Sequence& sequence, PythonDrawContext& frame, uint32_t repetitions) {
            sequence.record(frame.get(), repetitions);
        }, HF_DOC(hotfish::tensor::Sequence::record), py::arg("frame"), py::arg("repetitions") = 1,
           py::keep_alive<2, 1>());

    py::class_<StreamChunk, Expr>(module, "StreamChunk", HF_DOC(hotfish::tensor::StreamChunk))
        .def_property_readonly("items", [](py::object self) { return self; }, "The payload expression.")
        .def_readonly("count", &StreamChunk::count, "Scalar uint32 expression giving the valid row count.");

    py::class_<PythonTensorStream>(module, "TensorStream", HF_DOC(hotfish::tensor::TensorStream))
        .def("write", &PythonTensorStream::write,
             HF_DOC(hotfish::tensor::TensorStream::write, "(const Expr&,const std::optional<Expr>&)"),
             py::arg("items"), py::arg("count") = py::none())
        .def("read", [](PythonTensorStream& self) { return self.stream.read(); },
             HF_DOC(hotfish::tensor::TensorStream::read));

    module.def("solve_symmetric_3x3", &solveSymmetric3x3, py::arg("matrix"), py::arg("rhs"), py::kw_only(),
               py::arg("determinant_floor") = 1e-6f);
    py::class_<Coloring>(module, "Coloring", "Disjoint groups of row indices in execution order.")
        .def(py::init<std::vector<std::vector<uint32_t>>, uint32_t>(), py::arg("groups"), py::arg("size"))
        .def_readonly("size", &Coloring::size)
        .def_property_readonly("groups",
                               [](const Coloring& c) {
                                   py::tuple groups(c.groups.size());
                                   for (size_t i = 0; i < c.groups.size(); i++)
                                       groups[i] = py::tuple(py::cast(c.groups[i]));
                                   return groups;
                               })
        .def("packed_indices", &Coloring::packedIndices, py::arg("device"), py::keep_alive<0, 2>());

    py::class_<Rollout::Tape>(module, "_RolloutTape");
    py::class_<Rollout>(module, "_Rollout")
        .def(py::init<Device&, Rollout::Expressions, Expr, Rollout::Expressions, Rollout::Expressions,
                      Rollout::Expressions, std::optional<uint32_t>>(),
             py::keep_alive<1, 2>())
        .def("forward", &Rollout::forward, py::keep_alive<0, 1>(), py::keep_alive<0, 2>(), py::keep_alive<0, 3>(),
             py::keep_alive<0, 4>())
        .def("backward", &Rollout::backward);
    py::class_<StreamGraph>(module, "StreamGraph", HF_DOC(hotfish::tensor::StreamGraph))
        .def(py::init<Device&>(), py::arg("device"), py::keep_alive<1, 2>())
        .def("input", &streamGraphInput, HF_DOC(hotfish::tensor::StreamGraph::input), py::arg("source"))
        .def("snapshot", &StreamGraph::snapshot, HF_DOC(hotfish::tensor::StreamGraph::snapshot), py::arg("value"))
        .def("_repeat", &StreamGraph::repeat, py::keep_alive<1, 2>())
        .def("_colored", [](StreamGraph& g, const TensorView& storage, const Coloring& c,
                            const std::function<Expr(Expr, Expr)>& fn) { g.colored(g.state(storage), c, fn); })
        .def("_fixed_point", &StreamGraph::fixedPoint, py::keep_alive<1, 2>())
        .def(
            "_compile_vjp",
            [](const StreamGraph& g, Views y, Views x, Views seeds, Views grads, std::optional<uint32_t> interval,
               py::list retained) {
                auto result = py::cast(g.compileVJP(y, x, seeds, grads, interval));
                py::detail::keep_alive_impl(result, retained);
                return result;
            },
            py::keep_alive<0, 1>())
        .def(
            "sample_sdf",
            [](StreamGraph& g, const SignedDistanceSampler& sampler, py::object p) {
                if (py::isinstance<Expr>(p)) return g.sampleSDF(sampler, p.cast<Expr>());
                return g.sampleSDF(sampler, tensorViewOf(p));
            },
            py::arg("sampler"), py::arg("points"), py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def(
            "_stage",
            [](StreamGraph& graph, const Sequence& seq, uint32_t count, Views inputs, Views outputs, py::function rule,
               bool replay) {
                auto callback = [rule](StreamGraph& g, const Views& before, const Views& after, const Seeds& seeds) {
                    return rule(py::cast(g, py::return_value_policy::copy), before, after, seeds).cast<Gradients>();
                };
                graph.stageWithVJP(seq, StageRule{std::move(inputs), std::move(outputs), callback, replay, {}}, count);
            },
            py::keep_alive<1, 2>(), py::keep_alive<1, 4>(), py::keep_alive<1, 5>())
        .def("stage", py::overload_cast<const Sequence&, uint32_t>(&StreamGraph::stage),
             HF_DOC(hotfish::tensor::StreamGraph::stage), py::arg("body"), py::arg("repetitions") = 1,
             py::keep_alive<1, 2>())
        .def(
            "stream",
            [](py::object self, Shape shape, uint32_t slots, DType dtype) {
                auto stream = self.cast<StreamGraph&>().stream(std::move(shape), slots, dtype);
                return PythonTensorStream{std::move(stream), std::move(self)};
            },
            HF_DOC(hotfish::tensor::StreamGraph::stream), py::arg("shape"), py::arg("slots") = 2,
            py::arg("dtype") = DType::float32)
        .def(
            "output",
            [](py::object self, const Expr& value, const py::object& destination) {
                self.cast<StreamGraph&>().output(value, tensorViewOf(destination));
                py::detail::keep_alive_impl(self, destination);
            },
            HF_DOC(hotfish::tensor::StreamGraph::output), py::arg("value"), py::arg("destination"))
        .def("compile", &StreamGraph::compile, HF_DOC(hotfish::tensor::StreamGraph::compile), py::keep_alive<0, 1>());
}

} // namespace hotfish::python
