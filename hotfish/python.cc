#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#include <hotfish/physics/tensor.hpp>
#include <dlpack/dlpack.h>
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

PYBIND11_MODULE(hotfish, hf) {
    hf.doc() = R"DOC(Python bindings for the hotfish library.
    
        The hotfish library is higher-level interface to the Vulkan library. It
        aims to provide a simple learning curve without sacrificing performance.
        Low-level access to Vulkan primitives is provided through the hotfish.direct
        module, and a higher-level API based on scene graphs and render graphs is
        available through the hotfish.pyscene module.

        Physics support is provided in hotfish.physics.
    )DOC";

    py::enum_<DType>(hf, "DType", R"DOC(Data types supported by tensor and rendering pipelines)DOC")
        .value("float8",  DType::float8,  "8-bit float")
        .value("float16", DType::float16, "16-bit float")
        .value("float32", DType::float32, "32-bit float")
        .value("float64", DType::float64, "64-bit float")
        .value("int8",  DType::int8,  "8-bit integer")
        .value("int16", DType::int16, "16-bit integer")
        .value("int32", DType::int32, "32-bit integer")
        .value("int64", DType::int64, "64-bit integer")
        .value("uint8",  DType::uint8,  "8-bit unsigned integer")
        .value("uint16", DType::uint16, "16-bit unsigned integer")
        .value("uint32", DType::uint32, "32-bit unsigned integer")
        .value("uint64", DType::uint64, "64-bit unsigned integer")
        .export_values()
    ;

    /*---------------------------------- DIRECT API ---------------------------------------------------*/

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

    py::class_<VertexLayout> vertexLayout(md, "VertexLayout",
        R"DOC(Vertex attribute for a shader (location, offset, size, type))DOC");
    vertexLayout
        .def_readwrite("location", &VertexLayout::location, "Location binding for shader")
        .def_readwrite("byteOffset", &VertexLayout::byteOffset, "Offset in bytes within the buffer")
        .def_readwrite("elementCount", &VertexLayout::elementCount, "Number of elements in the attribute, e.g. a vec4 has 4 elements")
        .def_readwrite("dtype", &VertexLayout::dtype, "Data type of each element, e.g. float for vec4")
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
        .def("addVertexBinding", [](PipelineBuilder* self, int stride, const std::vector<VertexLayout>& attributes) {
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
        .def("setData", [](Buffer* buffer, int offset, const scene::Resource& resource) {
            buffer->setData(offset, resource.data, resource.size);
        })
        .def("setData", [](Buffer* buffer, int offset, py::object object) {
            PyObjectReader reader(object);
            std::istream stream = reader;
            buffer->setData(offset, stream);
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

    /*---------------------------------- PHYSICS API ---------------------------------------------------*/

    auto pp = hf.def_submodule("physics", R"DOC(Hotfish physics API.

        This module provides physics support with a tensor pipeline flavor that
        interoperates nicely with numpy, tensorflow, pytorch, and other libraries
        using the DLPack ABI.
        )DOC");

    py::enum_<HfDeviceType>(pp, "DeviceType", "Compute device types")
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

    py::class_<PyTensor>(pp, "Tensor")
        .def_static("from_dlpack", &tensor_from_object, "Create a tensor from an object supporting the __dlpack__ protocol")
        .def_static("zeros", &PyTensor::zeros, "Create a tensor filled with zeros",
            py::arg("shape"), py::arg("dtype") = DType::float32, py::arg("device") = py::none(), py::kw_only(), py::arg("like") = PyTensor())
        .def("__dlpack__", [](PyTensor& self, py::object stream, py::object max_version) {
            (void)stream;
            if (max_version.is_none())
                return py_to_dlpack_legacy(self);
            else
                return py_to_dlpack(self);
        }, py::arg("stream") = py::none(), py::arg("max_version") = py::none())
        .def("__dlpack_device__", [](const PyTensor& self) {
            if (!self.handle) throw std::runtime_error("Tensor is null");
            HfDevice dev;
            if (hf_tensor_device(self.handle, &dev) != HF_STATUS_OK)
                throw std::runtime_error("Unexpected error");
            return py::make_tuple(dev.device_type, dev.device_index);
        })
        .def_property_readonly("shape", &PyTensor::shape, "Gets the tensor's shape tuple")
        .def_property_readonly("dtype", &PyTensor::dtype, "Gets the tensor's data type")
    ;

    /*---------------------------------- GRAPH API ---------------------------------------------------*/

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