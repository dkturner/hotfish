#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "pystreambuf.hpp"
#include "pyobjectreader.hpp"

using namespace hotfish;
using namespace hotfish::scene;
namespace py = pybind11;

template<typename Class>
using handle_class = py::class_<Class, std::unique_ptr<Class, py::nodelete>>;

struct PythonDrawScope {
    DrawContext* context;

    PythonDrawScope(Window* window) {
        context = window->drawContext();
    }

    DrawContext* enter() { return context; }
    void exit(py::args args) { context->present(); }
};

PYBIND11_MODULE(hotfish, hf) {
    hf.doc() = R"DOC(Python bindings for the hotfish library.
    
        The hotfish library is higher-level interface to the Vulkan library. It
        aims to provide a simple learning curve without sacrificing performance.
        Low-level access to Vulkan primitives is provided through the hotfish.direct
        module, and a higher-level API based on scene graphs and render graphs is
        available through the hotfish.pyscene module.
    )DOC";

    auto md = hf.def_submodule("direct", R"DOC(Python direct API for hotfish.

        Provides direct access to hotfish objects, which in turn are (relatively)
        thin wrappers around Vulkan primitives.
    )DOC");

    py::class_<streambuf> p_streambuf(md, "streambuf",
        R"DOC(Wrapper for passing Python file-like objects to hotfish
        
        Code from Alex Ford:
        https://gist.github.com/asford/544323a5da7dddad2c9174490eb5ed06
        )DOC");
    p_streambuf
        .def(py::init<py::object&, std::size_t>(), py::arg("file_like"), py::arg("buffer_size") = 0)
    ;

    py::enum_<WindowCreateFlags>(md, "WindowCreateFlags",
                                 "Flags for hints to use when creating the window")
        .value("DEFAULT", defaultWindowStyle)
        .value("FULLSCREEN", fullscreenWindow)
        .value("SIZE_UNSCALED_DPI", unscaledDPI)
        .value("ENABLE_VALIDATION", validationEnabled)
    ;

    py::class_<ResourceGroup> resourceGroup(md, "ResourceGroup",
        R"DOC(Represents a group of graphics resources.
        
        Lifetime of resources is managed by a hierarchy of ResourceGroup objects,
        starting at the initial Window (which is also a ResourceGroup). Deleting
        a ResourceGroup will automatically delete all associated GPU resources, as
        well as deleting any child ResourceGroups that have been created.
        )DOC");
    resourceGroup
        .def("addResourceGroup", &ResourceGroup::addResourceGroup,
            "Create a new resource subgroup")
        .def("addPipeline", &ResourceGroup::addPipeline)
        .def("addDescriptorSet", &ResourceGroup::addDescriptorSet)
        .def("addRenderPass", &ResourceGroup::addRenderPass)
        .def("allocateBuffer", &ResourceGroup::allocateBuffer, py::arg("size"), py::arg("shared") = false)
        .def("loadImageFromFile", py::overload_cast<std::string_view>(&ResourceGroup::loadImageFromFile), py::arg("filename"))
        .def("loadImage", [](ResourceGroup* self, streambuf& buffer) {
            streambuf::istream is(buffer);
            return self->loadImage(is);
        }, py::arg("file_like"))
        .def_property_readonly("parent", &ResourceGroup::parent)
    ;

    py::class_<Size2D> size2d(md, "Size2D", "A two-dimensional width/height size");
    size2d
        .def(py::init<>())
        .def_readwrite("width", &Size2D::width)
        .def_readwrite("height", &Size2D::height)
    ;

    py::class_<Window> window(md, "Window", resourceGroup,
        R"DOC(A window visible to the user.
    
        This is the first object that you should create, as all other Vulkan
        resources are linked to (and created from) a Window.
        )DOC");

    window
        .def(py::init(&Window::create),
             py::arg("flags") = defaultWindowStyle,
             py::arg("title") = "hotfish python demo",
             py::arg("width") = 800, py::arg("height") = 600)
        .def("close", &Window::close)
        .def("shouldClose", &Window::shouldClose)
        .def("pollEvents", &Window::pollEvents)
        .def("close", &Window::close)
        .def("drawContext", &Window::drawContext)
        .def("maxMultisampleLevel", &Window::maxMultisampleLevel)
        .def("windowSize", &Window::windowSize)
        .def_property_readonly("size", &Window::windowSize)
    ;

    py::enum_<DType> dtype(md, "DType", R"DOC(Data types supported by pipelines)DOC");
    dtype
        .value("float32", DType::float32, "32-bit float")
        .value("float64", DType::float64, "64-bit float")
        .value("int32", DType::int32, "32-bit integer")
        .value("int64", DType::int64, "64-bit integer")
    ;

    py::enum_<MultisampleLevel> msLevel(md, "MultisampleLevel", "Multisampling levels");
    msLevel
        .value("NONE", MultisampleLevel::MSAA_NONE, "No multisampling")
        .value("X2", MultisampleLevel::MSAA_2X, "2x multisampling")
        .value("X4", MultisampleLevel::MSAA_4X, "4x multisampling")
        .value("X8", MultisampleLevel::MSAA_8X, "8x multisampling")
        .value("X16", MultisampleLevel::MSAA_16X, "16x multisampling")
        .value("X32", MultisampleLevel::MSAA_32X, "32x multisampling")
        .value("X64", MultisampleLevel::MSAA_64X, "64x multisampling")
    ;

    py::class_<VertexAttribute> vertexAttribute(md, "VertexAttribute",
        R"DOC(Vertex attribute for a shader (location, offset, size, type))DOC");
    vertexAttribute
        .def_readwrite("location", &VertexAttribute::location, "Location binding for shader")
        .def_readwrite("byteOffset", &VertexAttribute::byteOffset, "Offset in bytes within the buffer")
        .def_readwrite("elementCount", &VertexAttribute::elementCount, "Number of elements in the attribute, e.g. a vec4 has 4 elements")
        .def_readwrite("dtype", &VertexAttribute::dtype, "Data type of each element, e.g. float for vec4")
    ;

    py::class_<PipelineBuilder> pipelineBuilder(md, "PipelineBuilder", R"DOC(Constructor for graphics pipelines.

        Use this class to define the graphics pipeline layout, the shaders,
        resource bindings, and other rendering properties.
    )DOC");

    pipelineBuilder
        .def("depthTest", &PipelineBuilder::depthTest)
        .def("backfaceCull", &PipelineBuilder::backfaceCull)
        .def("colorBlend", &PipelineBuilder::colorBlend)
        .def("vertexShader", py::overload_cast<std::string_view>(&PipelineBuilder::vertexShader))
        .def("vertexShader", py::overload_cast<const Shader&>(&PipelineBuilder::vertexShader))
        .def("addVertexBinding", [](PipelineBuilder* self, int stride, const std::vector<VertexAttribute>& attributes) {
            return self->addVertexBinding(stride, attributes.size(), attributes.data());
        }, "Add a new binding to a list of vertex attributes", py::arg("stride"), py::arg("attributes"))
        .def("addVertexBinding", [](PipelineBuilder* self, int loc, DType dtype, std::vector<std::size_t> sizes) {
            return self->addVertexBinding(loc, dtype, sizes.size(), sizes.data());
        }, py::arg("location"), py::arg("dtype"), py::arg("sizes"))
        .def("addDescriptorSet", &PipelineBuilder::addDescriptorSet)
        .def("addPushConstants", static_cast<hotfish::offset_t (PipelineBuilder::*)(size_t)>(&PipelineBuilder::addPushConstants))
        .def("addPushConstants", [](PipelineBuilder* self, py::object pc) {
            PyObjectReader reader(pc);
            return self->addPushConstants(reader.byteCount);
        })
        .def("fragmentShader", py::overload_cast<std::string_view>(&PipelineBuilder::fragmentShader))
        .def("fragmentShader", py::overload_cast<const Shader&>(&PipelineBuilder::fragmentShader))
        .def("attach", py::overload_cast<Window*>(&PipelineBuilder::attach), py::return_value_policy::reference)
        .def("attach", py::overload_cast<RenderPass*>(&PipelineBuilder::attach), py::return_value_policy::reference)
    ;

    handle_class<Pipeline> pipeline(md, "Pipeline",
        R"DOC(Represents a fully-constructed graphics pipeline.

        Pass this class to DrawContext.pipeline to use this pipeline for further
        rendering operations.
        )DOC");

    handle_class<RenderPass> renderPass(md, "RenderPass",
        R"DOC(Represents a render pass.
        
        A render pass can perform multiple drawing operations with different
        pipelines, but is constrained to targeting a single output image.)DOC");
    // TODO: subpasses bindings

    py::class_<DescriptorSetBuilder> descriptorSetBuilder(md, "DescriptorSetBuilder",
        R"DOC(Builder class for a DescriptorSet.
        
        Use this class to define the layout of the resources in the descriptor set.
        )DOC");
    descriptorSetBuilder
        .def("addUniform", [](DescriptorSetBuilder* dsb, py::object object) {
            PyObjectReader reader(object);
            if (reader.byteCount == 0)
                throw std::invalid_argument("Cannot interpret object as a uniform");
            return dsb->addUniform(reader.byteCount);
        })
        .def("addUniform", static_cast<hotfish::binding_t (DescriptorSetBuilder::*)(size_t)>(&DescriptorSetBuilder::addUniform))
        .def("addData", static_cast<hotfish::binding_t (DescriptorSetBuilder::*)(Buffer*, size_t, size_t)>(&DescriptorSetBuilder::addData))
        .def("addTexture", &DescriptorSetBuilder::addTexture)
        .def("create", &DescriptorSetBuilder::create)
    ;

    handle_class<DescriptorSet> descriptorSet(md, "DescriptorSet",
        R"DOC(A set of descriptors that can be bound to a shader slot.
        
        Descriptors are pointers to resources (textures, vertex data, etc.) which
        can be used by shaders. Only a small number of descriptor sets can be
        bound to a shader at once; however descriptor sets can contain a large
        number of descriptors, and they can be rotated in and out of shader
        pipelines during render passes. Furthermore, multiple shaders can use a
        single descriptor set.
        )DOC");
    descriptorSet.def(
        "setUniform",
        [](DescriptorSet* ds, DrawContext* dc, int binding, std::string data) {
            ds->setUniform(
                dc, binding,
                reinterpret_cast<char*>(data.data()), data.size());
        },
        py::arg("drawingContext"), py::arg("binding"), py::arg("data"))
    ;

    handle_class<Image> image(md, "Image",
        R"DOC(An image or texture in device memory.)DOC");
    image
        .def_property_readonly("width", &Image::width)
        .def_property_readonly("height", &Image::height)
        .def_property_readonly("depth", &Image::depth)
    ;

    handle_class<Buffer> buffer(md, "Buffer",
        R"DOC(A device memory buffer for raw data.)DOC");
    buffer
        .def("setData", [](Buffer* buffer, const scene::Resource& resource, int offset) {
            buffer->setData(resource.data, resource.size, offset);
        })
        .def("setData", [](Buffer* buffer, int offset, py::object object) {
            PyObjectReader reader(object);
            std::istream stream = reader;
            buffer->setData(stream, offset);
        })
    ;

    handle_class<DrawContext> drawContext(md, "DrawContext",
        R"DOC(Records rendering commands for a frame.
    
        )DOC");
    drawContext
        .def("renderPass", &DrawContext::renderPass)
        .def("pipeline", &DrawContext::pipeline)
        .def("descriptorSet", &DrawContext::descriptorSet)
        .def("setUniform", [](DrawContext* self, DescriptorSet* ds, binding_t binding, py::object uniform) {
            PyObjectReader reader(uniform);
            std::istream stream = reader;
            ds->setUniform(self, binding, stream);
        },  R"DOC(Set the data for a uniform in this drawing context.
        
            Note that uniforms are per-frame, so the data is specific to this drawing
            context.

            Args:
                descriptorSet (DescriptorSet): the descriptor set containing the uniform
                binding (int): the binding slot number of the uniform
                uniform (object): the data, which may be an array-like object or a simple
                    class with array-like members.
            )DOC",
            py::arg("descriptorSet"), py::arg("binding"), py::arg("uniform"))
        .def("vertexBuffer", py::overload_cast<binding_t, Buffer*, size_t>(&DrawContext::vertexBuffer),
            py::arg("binding"), py::arg("buffer"), py::arg("offset") = 0)
        .def("indexBuffer", py::overload_cast<Buffer*, size_t, DType>(&DrawContext::indexBuffer),
            py::arg("buffer"), py::arg("offset") = 0, py::arg("dtype") = DType::uint32)
        .def("pushConstants", [](DrawContext* dc, py::object object, int offset) {
            PyObjectReader reader(object);
            std::istream stream = reader;
            auto buf = std::make_unique<char>(reader.byteCount);
            stream.read(buf.get(), reader.byteCount);
            dc->pushConstants(buf.get(), reader.byteCount, offset);
        }, py::arg("data"), py::arg("offset")=0)
        .def("drawVertices", &DrawContext::drawVertices)
        .def("drawIndices", &DrawContext::drawIndices)
        .def("present", &DrawContext::present)
    ;

    py::class_<PythonDrawScope> drawScope(md, "DrawScope",
        R"DOC(A context manager for drawing.
    
        Typical usage:

        >>> with DrawScope(window) as dc:
        >>>   dc.pipeline(myPipeline)
        >>>   dc.drawVertices(42)

        The DrawContext will be automatically presented when the DrawScope exits.
        )DOC");
    drawScope
        .def(py::init<Window*>())
        .def("__enter__", &PythonDrawScope::enter)
        .def("__exit__", &PythonDrawScope::exit)
    ;


    /*------------- Declarative (retained) API ---------------------------------*/

    auto ms = hf.def_submodule("pyscene", R"DOC(Python declarative API for hotfish.

        This module defines a set of high-level primitives which can be connected
        together to form either a scene graph or a render graph (the latter giving
        slightly more control over parallelism and dependencies). These graphs can
        be rendered with a single command, cached to improve performance, and
        frozen into an optimized (opaque) rendering block. The various use cases
        are demonstrated in the hotfish samples.
    )DOC");

    py::class_<Scene> scene(ms, "Scene",
        R"DOC(A complete scene with associated resources.
        
        Scenes are the root of all scene- and render graphs. Any resources used
        by the graph are associated with the Scene and will be released when the
        scene is deleted.

        Scenes may (with some limitations) reference each other, but these
        references will be automatically removed when one of the Scenes is deleted.
        )DOC");
    scene
        .def(py::init(), "Create a new empty Scene")
        .def("loadWavefrontObj", py::overload_cast<std::string_view>(&Scene::loadWavefrontObj))
        .def("addResource", [](Scene* scene, const std::string& data) {
            return scene->resources.add(std::begin(data), std::end(data));
        })
        .def("releaseResources", [](Scene* scene) { scene->resources.releaseAll(); })
    ;

    handle_class<SceneNode> sceneNode(ms, "SceneNode",
        R"DOC(Abstract base class for all SceneNode objects.)DOC");
    sceneNode
        .def_readwrite("name", &SceneNode::name)
        .def_readonly("properties", &SceneNode::properties)
        .def("__getitem__", [](SceneNode* self, std::string_view name) {
            return self->find(name);
        });
    ;

    handle_class<Container> container(
        ms, "Container", sceneNode,
        R"DOC(Classic scene graph container.

        Containers are the 'classic' scene graph nodes, which contain any number of
        child nodes drawn in sequence. Child nodes can modify the appearance of
        subsequent nodes (siblings and their descendants). The container restores
        the original state after all the child nodes are drawn. This means child
        nodes cannot affect the state of their cousins or more distant relations.

        Typically a container will contain a list of transforms or other state
        mutators, followed by a list of drawables. For example:

            texturedMesh = Container(scene)
            texturedMesh.add(texture)
            texturedMesh.add(material)
            texturedMesh. add(mesh)
            # drawing `texturedMesh` will apply `texture` and `material` before
            # drawing `mesh`.
        \endcode)DOC");

    handle_class<Parallel> parallel(
        ms, "Parallel", sceneNode,
        R"DOC(A collection of nodes to be executed in parallel.
        
        Parallel containers draw their children in parallel, each with its own
        state. Unlike classic scene graph `Container` nodes, children of a
        `Parallel` collection do not have any effect on each other. The rendering
        back-end may elect to draw the children in any order and/or simultaneously.
        This makes parallel containers a poor choice when the order of drawing matters.
        )DOC");

    py::class_<scene::Resource> sceneResource(ms, "SceneResource",
        R"DOC(A resource used by a SceneNode.)DOC");
    sceneResource
        .def_readonly("size", &scene::Resource::size)
    ;

    handle_class<Mesh> mesh(ms, "Mesh", sceneNode,
        R"DOC(A polygon mesh.
        
        This node causes a set of drawing command to be issued for the polygons
        in the mesh. By convention, meshes assume counter-clockwise vertex
        ordering on the front face.
        )DOC");
    // mesh
    //     .def("getIndexResource", &Mesh::getIndexResource)
    // ;
}