#include "bindings.hpp"

#include <hotfish/tensor.hpp>
#include <pybind11/operators.h>
#include <pybind11/stl.h>

namespace hotfish::python {

void bindTensor(py::module_& root) {
    using namespace tensor;
    using Policy = py::return_value_policy;
    auto module = root.def_submodule("tensor", "Declarative numerical computation on Direct buffers.");

    py::class_<TensorView>(module, "TensorView", HF_DOC(hotfish::tensor::TensorView))
        .def(py::init([](Buffer& buffer, Shape shape, Shape strides, size_t offset) {
            if (offset > buffer.size())
                throw py::value_error("tensor view offset exceeds the buffer size");
            return TensorView({&buffer, offset, buffer.size() - offset}, std::move(shape), std::move(strides));
        }), py::arg("buffer"), py::arg("shape"), py::arg("strides") = Shape{}, py::arg("offset") = 0,
            py::keep_alive<1, 2>())
        .def_property_readonly("shape", &TensorView::shape)
        .def_property_readonly("strides", &TensorView::strides)
        .def_property_readonly("offset", [](const TensorView& view) { return view.region().byteOffset; })
        .def_property_readonly("byteSize", [](const TensorView& view) { return view.region().byteSize; })
        .def_property_readonly("buffer", [](const TensorView& view) { return view.region().buffer; },
                               Policy::reference_internal);
    py::class_<Tensor>(module, "Tensor", HF_DOC(hotfish::tensor::Tensor))
        .def(py::init([](ResourceGroup& resources, Shape shape, bool hostVisible) {
            auto usage = BufferUsage{};
            if (hostVisible)
                usage = BufferUsage(uint32_t(usage) | uint32_t(BufferUsageFlag::Shared));
            return Tensor(resources, std::move(shape), usage);
        }), py::arg("resources"), py::arg("shape"), py::kw_only(), py::arg("hostVisible") = false,
            py::keep_alive<1, 2>())
        .def_property_readonly("view", &Tensor::view, Policy::reference_internal);

    py::class_<Expr>(module, "Expr", HF_DOC(hotfish::tensor::Expr))
        .def(py::init<float>(), py::arg("constant"))
        .def_property_readonly("shape", &Expr::shape)
        .def(py::self + py::self).def(py::self + float()).def(float() + py::self)
        .def(py::self - py::self).def(py::self - float()).def(float() - py::self)
        .def(py::self * py::self).def(py::self * float()).def(float() * py::self)
        .def(py::self / py::self).def(py::self / float()).def(float() / py::self);
    module.def("input", &input, HF_DOC(hotfish::tensor::input), py::arg("name"), py::arg("shape"));
    module.def("parameter", &parameter, HF_DOC(hotfish::tensor::parameter), py::arg("name"));
    module.def("compile", [](ResourceGroup& resources, const std::vector<Expr>& inputs,
                              const std::vector<Expr>& outputs) {
        return tensor::compile(resources, inputs, outputs);
    }, HF_DOC(hotfish::tensor::compile), py::arg("resources"), py::arg("inputs"), py::arg("outputs"),
       py::keep_alive<0, 1>());

    py::class_<Program>(module, "Program", HF_DOC(hotfish::tensor::Program))
        .def_property_readonly("glsl", &Program::glsl, HF_DOC(hotfish::tensor::Program::glsl))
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
