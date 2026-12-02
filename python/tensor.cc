#include "bindings.hpp"

#include <hotfish/tensor.hpp>
#include <pybind11/operators.h>
#include <pybind11/stl.h>

namespace hotfish::python {
namespace {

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
        .def_property_readonly("byteSize", [](const TensorView& view) { return view.region().byteSize; })
        .def_property_readonly("buffer", [](const TensorView& view) { return view.region().buffer; },
                               Policy::reference_internal);
    py::class_<Tensor>(module, "Tensor", HF_DOC(hotfish::tensor::Tensor))
        .def(py::init([](ResourceGroup& resources, Shape shape, bool hostVisible, DType dtype) {
            auto usage = BufferUsage{};
            if (hostVisible)
                usage = BufferUsage(uint32_t(usage) | uint32_t(BufferUsageFlag::Shared));
            return Tensor(resources, std::move(shape), usage, dtype);
        }), py::arg("resources"), py::arg("shape"), py::kw_only(), py::arg("hostVisible") = false,
            py::arg("dtype") = DType::float32, py::keep_alive<1, 2>())
        .def_property_readonly("view", &Tensor::view, Policy::reference_internal);

    py::class_<Expr>(module, "Expr", HF_DOC(hotfish::tensor::Expr))
        .def(py::init<float>(), py::arg("constant"))
        .def_property_readonly("shape", &Expr::shape)
        .def_property_readonly("dtype", &Expr::dtype)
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
    module.def("compile", [](ResourceGroup& resources, const std::vector<Expr>& inputs,
                              const std::vector<Expr>& outputs) {
        return tensor::compile(resources, inputs, outputs);
    }, HF_DOC(hotfish::tensor::compile), py::arg("resources"), py::arg("inputs"), py::arg("outputs"),
       py::keep_alive<0, 1>());

    py::class_<Program>(module, "Program", HF_DOC(hotfish::tensor::Program))
        .def_property_readonly("glsl", &Program::glsl, HF_DOC(hotfish::tensor::Program::glsl))
        .def_property_readonly("shaders", &Program::shaders, HF_DOC(hotfish::tensor::Program::shaders))
        .def_property_readonly("workgroups", &Program::workgroups, HF_DOC(hotfish::tensor::Program::workgroups))
        .def("run", [](const Program& program, Device& device, const std::vector<Argument>& inputs,
                       const std::vector<TensorView>& outputs) {
            program.run(device, inputs, outputs);
        }, HF_DOC(hotfish::tensor::Program::run), py::arg("device"), py::arg("inputs"), py::arg("outputs"))
        .def("record", [](const Program& program, PythonDrawContext& frame, const std::vector<Argument>& inputs,
                          const std::vector<TensorView>& outputs) {
            program.record(frame.get(), inputs, outputs);
        }, HF_DOC(hotfish::tensor::Program::record), py::arg("frame"), py::arg("inputs"), py::arg("outputs"));
}

} // namespace hotfish::python
