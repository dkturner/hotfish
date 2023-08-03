#define HOTFISH_SAUCE
#include "common.hpp"
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <pybind11/pybind11.h>
#include "pystreambuf.hpp"

using namespace hotfish;
namespace py = pybind11;

PYBIND11_MODULE(hotfish, hf) {
    hf.doc() = R"DOC(Python bindings for the hotfish library.
    
        The hotfish library is higher-level interface to the Vulkan library. It
        aims to provide a simple learning curve without sacrificing performance.
        Low-level access to Vulkan primitives is provided through the hotfish.direct
        module, and a higher-level API based on scene graphs and render graphis is
        available through the hotfish.pyscene module.
    )DOC";

    auto md = hf.def_submodule("direct", R"DOC(Python direct API for hotfish.

        Provides direct access to hotfish objects, which in turn are (relatively)
        thin wrappers around Vulkan primitives.
    )DOC");

    py::enum_<WindowCreateFlags>(md, "WindowCreateFlags",
                                 "Flags for hints to use when creating the window")
        .value("DEFAULT", HOTFISH_WINDOW_DEFAULT)
        .value("FULLSCREEN", HOTFISH_WINDOW_DEFAULT)
        .value("SIZE_UNSCALED_DPI", HOTFISH_WINDOW_DEFAULT)
        .value("ENABLE_VALIDATION", HOTFISH_WINDOW_DEFAULT)
    ;

    py::class_<ResourceGroup> resourceGroup(md, "ResourceGroup",
        R"DOC(Represents a group of graphics resources.
        
        Lifetime of resources is managed by a hierarchy of ResourceGroup objects,
        starting at the initial Window (which is also a ResourceGroup). Deleting
        a ResourceGroup will automatically delete all associated GPU resources, as
        well as deleting any child ResourceGroups that have been created.
        )DOC");
    resourceGroup
        .def("addResourceGroup", &ResourceGroup::addResourceGroup)
        .def("addPipeline", &ResourceGroup::addPipeline)
        .def("addDescriptorSet", &ResourceGroup::addDescriptorSet)
        .def("addRenderPass", &ResourceGroup::addRenderPass)
        .def("allocateBuffer", &ResourceGroup::allocateBuffer)
        .def("loadImage", py::overload_cast<std::string_view>(&ResourceGroup::loadImage))
        .def("loadImage", py::overload_cast<std::istream&>(&ResourceGroup::loadImage))
        .def_property_readonly("parent", &ResourceGroup::parent)
    ;

    py::class_<Size2D> size2d(md, "Size2D", "A two-dimensional width/height size");
    size2d
        .def(py::init<>())
        .def_readwrite("width", &Size2D::width)
        .def_readwrite("height", &Size2D::height)
    ;

    py::class_<Window> window(md, "Window", R"DOC(A window visible to the user.
    
        This is the first object that you should create, as all other Vulkan
        resources are linked to (and created from) a Window.
    )DOC");

    window
        .def(py::init(&Window::create),
             py::arg("flags") = HOTFISH_WINDOW_DEFAULT,
             py::arg("title") = "hotfish python demo",
             py::arg("width") = 800, py::arg("height") = 600)
        .def("close", &Window::close)
        .def("shouldClose", &Window::shouldClose)
        .def("pollEvents", &Window::pollEvents)
        .def("close", &Window::close)
        .def("addPipeline", &Window::addPipeline)
        .def("drawContext", &Window::drawContext)
        .def("maxMultisampleLevel", &Window::maxMultisampleLevel)
        .def("windowSize", &Window::windowSize)
    ;

    py::class_<PipelineBuilder> pipelineBuilder(md, "PipelineBuilder", R"DOC(Constructor for graphics pipelines.

        Use this class to define the graphics pipeline layout, the shaders,
        resource bindings, and other rendering properties.
    )DOC");

    pipelineBuilder
        .def("depthTest", &PipelineBuilder::depthTest)
        .def("vertexShader", py::overload_cast<std::string_view>(&PipelineBuilder::vertexShader))
        .def("fragmentShader", py::overload_cast<std::string_view>(&PipelineBuilder::fragmentShader))
        .def("attach", py::overload_cast<Window*>(&PipelineBuilder::attach), py::return_value_policy::reference)
    ;

    py::class_<Pipeline, std::unique_ptr<Pipeline, py::nodelete>> pipeline(
        md, "Pipeline", R"DOC(Represents a fully-constructed graphics pipeline.

        Pass this class to DrawContext.pipeline to use this pipeline for further
        rendering operations.
    )DOC");

    py::class_<DrawContext, std::unique_ptr<DrawContext, py::nodelete>> drawContext(
        md, "DrawContext", R"DOC(Records rendering commands for a frame.
    
    )DOC");

    drawContext
        .def("pipeline", &DrawContext::pipeline)
        .def("drawVertices", &DrawContext::drawVertices)
        .def("present", &DrawContext::present)
    ;

}