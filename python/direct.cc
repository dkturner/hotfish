#define HOTFISH_SAUCE
#include "bindings.hpp"
#include "pyobjectreader.hpp"
#include "pystreambuf.hpp"

#include <pybind11/operators.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <fstream>
#include <optional>

namespace hotfish::python {

PythonDrawContext::PythonDrawContext(py::object owner)
    : owner(std::move(owner)), window(this->owner.cast<Window*>()),
      context(window->drawContext()) {}

PythonDrawContext::~PythonDrawContext() {
    if (active()) {
        try {
            present();
        } catch (...) {
            // A destructor cannot report errors from presenting.
        }
    }
}

DrawContext& PythonDrawContext::get(Window* expected) const {
    if (!context || window->shouldClose())
        throw std::logic_error("draw context is no longer active");
    if (expected && window != expected)
        throw std::invalid_argument("draw context belongs to another window");
    return *context;
}

void PythonDrawContext::present() {
    auto* frame = std::exchange(context, nullptr);
    if (frame && !window->shouldClose())
        frame->present();
}

namespace {

class PythonDrawScope {
public:
    explicit PythonDrawScope(py::object window) : window(std::move(window)) {
        this->window.cast<Window&>();
    }

    std::shared_ptr<PythonDrawContext> enter() {
        if (frame && frame->active())
            throw std::logic_error("draw scope is already active");
        frame = std::make_shared<PythonDrawContext>(window);
        return frame;
    }

    void exit(const py::object& exception, const py::object&, const py::object&) {
        if (!frame)
            return;
        if (exception.is_none()) {
            frame->present();
        } else {
            try {
                frame->present();
            } catch (...) {
                // Preserve the exception raised inside the scope.
            }
        }
        frame.reset();
    }

private:
    py::object window;
    std::shared_ptr<PythonDrawContext> frame;
};

Image* loadImageFile(ResourceGroup& group, const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open image: " + path.string());
    return group.loadImage(file);
}

void checkBufferRange(const Buffer& buffer, std::size_t offset, std::size_t size) {
    if (offset > buffer.size() || size > buffer.size() - offset)
        throw py::value_error("data exceeds the buffer range");
}

std::string readBytes(DataStream& stream, std::optional<std::size_t> size) {
    const auto length = std::min(stream.bytesRemaining(), size.value_or(stream.bytesRemaining()));
    std::string data(length, '\0');
    std::size_t read = 0;
    while (read < length) {
        auto count = stream.fetchChunk(data.data() + read, length - read);
        if (!count)
            break;
        read += count;
    }
    data.resize(read);
    return data;
}

} // namespace

void bindDirect(py::module_& root) {
    auto module = root.def_submodule("direct", "Low-level Vulkan rendering through Hotfish.");
    module.attr("DType") = root.attr("DType");
    for (const char* name : {"float8", "float16", "float32", "float64", "int8", "int16",
                             "int32", "int64", "uint8", "uint16", "uint32", "uint64"})
        module.attr(name) = root.attr(name);
    py::register_exception<ShaderCompileError>(module, "ShaderCompileError", PyExc_RuntimeError);

    py::class_<streambuf>(module, "streambuf")
        .def(py::init<py::object&, std::size_t>(), py::arg("file_like"), py::arg("buffer_size") = 0);
    py::enum_<WindowCreateFlags>(module, "WindowCreateFlags")
        .value("DEFAULT", defaultWindowStyle)
        .value("FULLSCREEN", fullscreenWindow)
        .value("SIZE_UNSCALED_DPI", unscaledDPI)
        .value("ENABLE_VALIDATION", validationEnabled)
        .def(py::self | py::self)
        .def(py::self & py::self);
    py::enum_<MultisampleLevel>(module, "MultisampleLevel")
        .value("NONE", MSAA_NONE).value("X2", MSAA_2X).value("X4", MSAA_4X)
        .value("X8", MSAA_8X).value("X16", MSAA_16X).value("X32", MSAA_32X)
        .value("X64", MSAA_64X);
    py::enum_<BufferUsageFlag>(module, "BufferUsageFlag")
        .value("TEXEL", BufferUsageFlag::Texel).value("UNIFORM", BufferUsageFlag::Uniform)
        .value("STORAGE", BufferUsageFlag::Storage).value("INDICES", BufferUsageFlag::Indices)
        .value("VERTICES", BufferUsageFlag::Vertices).value("WRITABLE", BufferUsageFlag::Writable)
        .value("SHARED", BufferUsageFlag::Shared)
        .def(py::self | py::self)
        .def(py::self & py::self);
    py::enum_<PrimitiveTopology>(module, "PrimitiveTopology")
        .value("POINT_LIST", PrimitiveTopology::POINT_LIST)
        .value("LINE_LIST", PrimitiveTopology::LINE_LIST)
        .value("LINE_STRIP", PrimitiveTopology::LINE_STRIP)
        .value("TRIANGLE_LIST", PrimitiveTopology::TRIANGLE_LIST)
        .value("TRIANGLE_STRIP", PrimitiveTopology::TRIANGLE_STRIP)
        .value("TRIANGLE_FAN", PrimitiveTopology::TRIANGLE_FAN)
        .value("LINE_LIST_WITH_ADJACENCY", PrimitiveTopology::LINE_LIST_WITH_ADJACENCY)
        .value("LINE_STRIP_WITH_ADJACENCY", PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY)
        .value("TRIANGLE_LIST_WITH_ADJACENCY", PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY)
        .value("TRIANGLE_STRIP_WITH_ADJACENCY", PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY)
        .value("PATCH_LIST", PrimitiveTopology::PATCH_LIST);
    py::enum_<ShaderType>(module, "ShaderType")
        .value("VERTEX", ShaderType::vertex).value("FRAGMENT", ShaderType::fragment)
        .value("TESSELLATION_CONTROL", ShaderType::tesselationControl)
        .value("TESSELLATION_EVALUATION", ShaderType::tesselationEvaluation)
        .value("GEOMETRY", ShaderType::geometry).value("COMPUTE", ShaderType::compute);
    py::enum_<PipelineAttachmentType>(module, "PipelineAttachmentType")
        .value("COLOR", colorAttachment).value("DEPTH", depthAttachment);
    py::enum_<SubpassDependencyInput>(module, "SubpassDependencyInput")
        .value("COLOR_ATTACHMENT_OUTPUT", colorAttachmentOutput)
        .value("COMPUTE_SHADER_OUTPUT", computeShaderOutput)
        .value("COMPLETE_PASS_OUTPUT", completePassOutput);
    py::enum_<BlendOp::Value>(module, "BlendOp")
        .value("ADD", BlendOp::add).value("SUBTRACT", BlendOp::subtract)
        .value("REVERSE_SUBTRACT", BlendOp::reverseSubtract)
        .value("MIN", BlendOp::min).value("MAX", BlendOp::max);
    py::enum_<BlendFactor::Value>(module, "BlendFactor")
        .value("ZERO", BlendFactor::zero).value("ONE", BlendFactor::one)
        .value("SOURCE_COLOR", BlendFactor::sourceColor)
        .value("ONE_MINUS_SOURCE_COLOR", BlendFactor::oneMinusSourceColor)
        .value("DEST_COLOR", BlendFactor::destColor)
        .value("ONE_MINUS_DEST_COLOR", BlendFactor::oneMinusDestColor)
        .value("SOURCE_ALPHA", BlendFactor::sourceAlpha)
        .value("ONE_MINUS_SOURCE_ALPHA", BlendFactor::oneMinusSourceAlpha)
        .value("DEST_ALPHA", BlendFactor::destAlpha)
        .value("ONE_MINUS_DEST_ALPHA", BlendFactor::oneMinusDestAlpha)
        .value("CONSTANT", BlendFactor::constant)
        .value("ONE_MINUS_CONSTANT", BlendFactor::oneMinusConstant)
        .value("CONSTANT_ALPHA", BlendFactor::constantAlpha)
        .value("ONE_MINUS_CONSTANT_ALPHA", BlendFactor::oneMinusConstantAlpha)
        .value("SOURCE_ALPHA_SATURATE", BlendFactor::sourceAlphaSaturate)
        .value("SOURCE1_COLOR", BlendFactor::source1Color)
        .value("ONE_MINUS_SOURCE1_COLOR", BlendFactor::oneMinusSource1Color)
        .value("SOURCE1_ALPHA", BlendFactor::source1Alpha)
        .value("ONE_MINUS_SOURCE1_ALPHA", BlendFactor::oneMinusSource1Alpha);
    py::enum_<CursorMode>(module, "CursorMode")
        .value("NORMAL", normalCursor).value("HIDDEN", hiddenCursor).value("LOCKED", lockedCursor);
    py::enum_<PointerEvent::Type>(module, "PointerEventType")
        .value("PRESS", PointerEvent::Type::press)
        .value("RELEASE", PointerEvent::Type::release)
        .value("CANCEL", PointerEvent::Type::cancel);
    py::class_<PointerEvent>(module, "PointerEvent")
        .def_readonly("type", &PointerEvent::type)
        .def_readonly("position", &PointerEvent::position);
    py::class_<MouseButtonState>(module, "MouseButtonState")
        .def("leftPressed", &MouseButtonState::leftPressed)
        .def("rightPressed", &MouseButtonState::rightPressed)
        .def("middlePressed", &MouseButtonState::middlePressed);
    py::class_<KeyboardModifierState>(module, "KeyboardModifierState")
        .def("shiftPressed", &KeyboardModifierState::shiftPressed)
        .def("controlPressed", &KeyboardModifierState::controlPressed)
        .def("altPressed", &KeyboardModifierState::altPressed)
        .def("superPressed", &KeyboardModifierState::SuperPressed);
    py::class_<Size2D>(module, "Size2D")
        .def(py::init<int, int>(), py::arg("width") = 0, py::arg("height") = 0)
        .def_readwrite("width", &Size2D::width).def_readwrite("height", &Size2D::height)
        .def(py::self == py::self).def(py::self != py::self);
    py::class_<WindowCoordinate>(module, "WindowCoordinate")
        .def(py::init<double, double>(), py::arg("x") = 0, py::arg("y") = 0)
        .def_readwrite("x", &WindowCoordinate::x).def_readwrite("y", &WindowCoordinate::y)
        .def(py::self == py::self).def(py::self != py::self);
    py::class_<VertexLayout>(module, "VertexLayout")
        .def(py::init<int, std::size_t, std::size_t, DType>(),
             py::arg("location") = 0, py::arg("byteOffset") = 0,
             py::arg("elementCount") = 1, py::arg("dtype") = DType::float32)
        .def_readwrite("location", &VertexLayout::location)
        .def_readwrite("byteOffset", &VertexLayout::byteOffset)
        .def_readwrite("elementCount", &VertexLayout::elementCount)
        .def_readwrite("dtype", &VertexLayout::dtype);
    py::class_<DTypeVec>(module, "DTypeVec")
        .def(py::init<DType, std::size_t>(), py::arg("type"), py::arg("nelems") = 1)
        .def_readwrite("type", &DTypeVec::type).def_readwrite("nelems", &DTypeVec::nelems);
    py::class_<Shader>(module, "Shader")
        .def(py::init<const std::vector<uint32_t>&>(), py::arg("words"))
        .def_static("compile", &Shader::compile, py::arg("source"), py::arg("type"))
        .def_static("fromFile", [](const std::filesystem::path& path) {
            return Shader::fromFile(path.string());
        })
        .def("sizeBytes", &Shader::sizeBytes);
    py::class_<DataStream>(module, "DataStream")
        .def("bytesRemaining", &DataStream::bytesRemaining)
        .def("read", [](DataStream& stream, std::optional<std::size_t> size) {
            return py::bytes(readBytes(stream, size));
        }, py::arg("size") = py::none());

    using Policy = py::return_value_policy;
    py::class_<ResourceGroup> group(module, "ResourceGroup");
    py::class_<Window, ResourceGroup> window(module, "Window");
    borrowed_class<Pipeline> pipeline(module, "Pipeline");
    borrowed_class<RenderPass> renderPass(module, "RenderPass");
    borrowed_class<Subpass> subpass(module, "Subpass");
    borrowed_class<DescriptorSet> descriptor(module, "DescriptorSet");
    borrowed_class<Buffer> buffer(module, "Buffer");
    borrowed_class<Image> image(module, "Image");
    borrowed_class<Semaphore> semaphore(module, "Semaphore");
    py::class_<PipelineBuilder> pipelineBuilder(module, "PipelineBuilder");
    py::class_<DescriptorSetBuilder> descriptorBuilder(module, "DescriptorSetBuilder");
    py::class_<PythonDrawContext, std::shared_ptr<PythonDrawContext>> frame(module, "DrawContext");

    group
        .def("addResourceGroup", &ResourceGroup::addResourceGroup, py::keep_alive<0, 1>())
        .def("addPipeline", &ResourceGroup::addPipeline, py::keep_alive<0, 1>())
        .def("addDescriptorSet", &ResourceGroup::addDescriptorSet, py::keep_alive<0, 1>())
        .def("addRenderPass", [](ResourceGroup& group, MultisampleLevel level) {
            return group.addRenderPass(level);
        }, py::arg("multisampleLevel") = MSAA_NONE, Policy::reference_internal)
        .def("addRenderPass", &ResourceGroup::addRenderPass, py::arg("multisampleLevel"),
             Policy::reference_internal)
        .def("allocateBuffer", [](ResourceGroup& group, std::size_t size, BufferUsageFlag usage) {
            return group.allocateBuffer(size, usage);
        }, py::arg("size"), py::arg("usage"), Policy::reference_internal)
        .def("allocateBuffer", [](ResourceGroup& group, std::size_t size, bool shared) {
            auto usage = BufferUsage{};
            return group.allocateBuffer(size, shared ? usage | BufferUsageFlag::Shared : usage);
        }, py::arg("size"), py::arg("shared") = false, Policy::reference_internal)
        .def("loadImageFromFile", loadImageFile, py::arg("filename"), Policy::reference_internal)
        .def("loadImage", [](ResourceGroup& group, streambuf& buffer) {
            streambuf::istream stream(buffer);
            return group.loadImage(stream);
        }, py::arg("file_like"), Policy::reference_internal)
        .def("loadImage", [](ResourceGroup& group, py::object source) {
            if (py::isinstance<py::str>(source) || py::hasattr(source, "__fspath__"))
                return loadImageFile(group, source.cast<std::filesystem::path>());
            auto input = py::hasattr(source, "read") ? source.attr("read")() : source;
            auto bytes = objectBytes(input);
            return group.loadImage(bytes.data(), bytes.size());
        }, py::arg("source"), Policy::reference_internal)
        .def("createSemaphore", &ResourceGroup::createSemaphore,
             py::arg("initialValue") = 0, Policy::reference_internal)
        .def_property_readonly("parent", &ResourceGroup::parent, Policy::reference)
        .def("window", &ResourceGroup::window, Policy::reference);

    window
        .def(py::init(&Window::create), py::arg("flags") = defaultWindowStyle,
             py::arg("title") = "hotfish python demo", py::arg("width") = 800, py::arg("height") = 600)
        .def("close", &Window::close)
        .def("shouldClose", &Window::shouldClose)
        .def("pollEvents", &Window::pollEvents)
        .def("waitIdle", &Window::waitIdle)
        .def("drawContext", [](py::object self) {
            return std::make_shared<PythonDrawContext>(std::move(self));
        })
        .def("maxMultisampleLevel", &Window::maxMultisampleLevel)
        .def("swapchainSize", &Window::swapchainSize)
        .def("frameSlotCount", &Window::frameSlotCount)
        .def("windowSize", &Window::windowSize)
        .def_property_readonly("size", &Window::windowSize)
        .def("mousePosition", &Window::mousePosition)
        .def("mouseButtons", &Window::mouseButtons)
        .def("keyboardModifiers", &Window::keyboardModifiers)
        .def("deltaScroll", &Window::deltaScroll)
        .def("pointerEvents", [](const Window& self) {
            auto events = self.pointerEvents();
            return std::vector<PointerEvent>(events.begin(), events.end());
        })
        .def("rawMouseMotion", &Window::rawMouseMotion, py::arg("on") = true)
        .def("cursorMode", py::overload_cast<>(&Window::cursorMode))
        .def("cursorMode", py::overload_cast<CursorMode>(&Window::cursorMode));

    renderPass
        .def("addSubpass", &RenderPass::addSubpass, Policy::reference_internal)
        .def("getSubpass", &RenderPass::getSubpass, py::arg("index"), Policy::reference_internal)
        .def("subpassCount", &RenderPass::subpassCount)
        .def("sampleCount", &RenderPass::sampleCount)
        .def("finalized", &RenderPass::finalized)
        .def("finalize", &RenderPass::finalize);
    subpass
        .def("renderPass", &Subpass::renderPass, Policy::reference)
        .def("index", &Subpass::index)
        .def("clearColor", &Subpass::clearColor, py::arg("color"))
        .def("waitFor", &Subpass::waitFor, py::arg("predecessor").none(false))
        .def("stageDependency", &Subpass::stageDependency, py::arg("stage"),
             py::arg("predecessor").none(false), py::arg("output"));
    pipeline.def("renderPass", &Pipeline::renderPass, Policy::reference_internal);

    pipelineBuilder
        .def("depthTest", &PipelineBuilder::depthTest, py::arg("enabled"))
        .def("backfaceCull", &PipelineBuilder::backfaceCull, py::arg("enabled"), py::arg("clockwise") = false)
        .def("colorBlend", [](PipelineBuilder& builder, BlendOp::Value colorOp,
                              BlendFactor::Value colorSrc, BlendFactor::Value colorDst,
                              BlendOp::Value alphaOp, BlendFactor::Value alphaSrc, BlendFactor::Value alphaDst) {
            builder.colorBlend(colorOp, colorSrc, colorDst, alphaOp, alphaSrc, alphaDst);
        }, py::arg("colorOp") = BlendOp::add, py::arg("colorSrcFactor") = BlendFactor::sourceAlpha,
           py::arg("colorDstFactor") = BlendFactor::oneMinusSourceAlpha, py::arg("alphaOp") = BlendOp::add,
           py::arg("alphaSrcFactor") = BlendFactor::one, py::arg("alphaDstFactor") = BlendFactor::zero)
        .def("vertexShader", py::overload_cast<std::string_view>(&PipelineBuilder::vertexShader))
        .def("vertexShader", py::overload_cast<const Shader&>(&PipelineBuilder::vertexShader))
        .def("fragmentShader", py::overload_cast<std::string_view>(&PipelineBuilder::fragmentShader))
        .def("fragmentShader", py::overload_cast<const Shader&>(&PipelineBuilder::fragmentShader))
        .def("topology", &PipelineBuilder::topology)
        .def("addVertexBinding", [](PipelineBuilder& builder, int stride, const std::vector<VertexLayout>& attributes) {
            return builder.addVertexBinding(stride, attributes.size(), attributes.data());
        }, py::arg("stride"), py::arg("attributes"))
        .def("addVertexBinding", [](PipelineBuilder& builder, int loc, DType type,
                                     const std::vector<std::size_t>& sizes) {
            return builder.addVertexBinding(loc, type, sizes.size(), sizes.data());
        }, py::arg("location"), py::arg("dtype"), py::arg("sizes"))
        .def("addDescriptorSet", &PipelineBuilder::addDescriptorSet, py::arg("descriptorSet").none(false))
        .def("addPushConstants", py::overload_cast<std::size_t>(&PipelineBuilder::addPushConstants),
             py::arg("size"))
        .def("addPushConstants", [](PipelineBuilder& builder, py::object data) {
            return builder.addPushConstants(objectBytes(data).size());
        }, py::arg("data"))
        .def("attach", py::overload_cast<Window*>(&PipelineBuilder::attach), py::arg("window").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("attach", py::overload_cast<RenderPass*>(&PipelineBuilder::attach), py::arg("renderPass").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("attach", py::overload_cast<Subpass*>(&PipelineBuilder::attach), py::arg("subpass").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>());

    descriptorBuilder
        .def("addUniform", py::overload_cast<std::size_t>(&DescriptorSetBuilder::addUniform), py::arg("size"))
        .def("addUniform", [](DescriptorSetBuilder& builder, Buffer& buffer, std::optional<std::size_t> size,
                               std::size_t offset) {
            if (offset > buffer.size())
                throw py::value_error("uniform offset exceeds the buffer size");
            auto count = size.value_or(buffer.size() - offset);
            checkBufferRange(buffer, offset, count);
            return builder.addUniform(&buffer, count, offset);
        }, py::arg("buffer"), py::arg("byteCount") = py::none(), py::arg("offset") = 0, py::keep_alive<1, 2>())
        .def("addUniform", [](DescriptorSetBuilder& builder, py::object data) {
            auto bytes = objectBytes(data);
            if (bytes.empty())
                throw py::value_error("uniform data is empty");
            return builder.addUniform(bytes.size());
        }, py::arg("data"))
        .def("addData", [](DescriptorSetBuilder& builder, Buffer& buffer, std::size_t count, std::size_t offset) {
            checkBufferRange(buffer, offset, count);
            return builder.addData(&buffer, count, offset);
        }, py::arg("buffer"), py::arg("byteCount"), py::arg("offset") = 0, py::keep_alive<1, 2>())
        .def("addPerFrameData", [](DescriptorSetBuilder& builder, std::size_t count, BufferUsageFlag usage) {
            return builder.addPerFrameData(count, usage);
        }, py::arg("byteCount"), py::arg("usage") = BufferUsageFlag::Storage)
        .def("addDynamicBuffer", [](DescriptorSetBuilder& builder, Buffer& buffer, std::size_t count) {
            checkBufferRange(buffer, 0, count);
            return builder.addDynamicBuffer(&buffer, count);
        }, py::arg("buffer"), py::arg("byteCount"), py::keep_alive<1, 2>())
        .def("addTexture", &DescriptorSetBuilder::addTexture, py::arg("image").none(false), py::keep_alive<1, 2>())
        .def("addTextureArray", [](py::object self, py::iterable images) {
            auto references = py::tuple(images);
            auto textures = references.cast<std::vector<Image*>>();
            if (textures.empty() || std::ranges::find(textures, nullptr) != textures.end())
                throw py::value_error("expected one or more images");
            auto result = self.cast<DescriptorSetBuilder&>().addTextureArray(textures);
            py::detail::keep_alive_impl(self, references);
            return result;
        }, py::arg("images"))
        .def("addInputAttachment", &DescriptorSetBuilder::addInputAttachment,
             py::arg("type"), py::arg("index") = 0)
        .def("create", &DescriptorSetBuilder::create, Policy::reference_internal);

    descriptor
        .def("setUniform", [](DescriptorSet& set, PythonDrawContext& frame, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            set.setUniform(&frame.get(), binding, data.data(), data.size());
        }, py::arg("drawingContext"), py::arg("binding"), py::arg("data"))
        .def("setOffset", [](DescriptorSet& set, PythonDrawContext& frame, dynamic_binding_t binding,
                              std::size_t offset) {
            set.setOffset(&frame.get(), binding, offset);
        }, py::arg("drawingContext"), py::arg("binding"), py::arg("offset"));
    image.def_property_readonly("width", &Image::width)
        .def_property_readonly("height", &Image::height).def_property_readonly("depth", &Image::depth);
    buffer
        .def_property_readonly("size", &Buffer::size)
        .def("setData", [](Buffer& buffer, std::size_t offset, DataStream& stream) {
            auto length = stream.bytesRemaining();
            checkBufferRange(buffer, offset, length);
            return length ? buffer.setData(offset, &stream) : 0;
        }, py::arg("offset"), py::arg("data"))
        .def("setData", [](Buffer& buffer, std::size_t offset, py::object input) {
            auto data = objectBytes(input);
            checkBufferRange(buffer, offset, data.size());
            if (!data.empty())
                buffer.setData(offset, data.data(), data.size());
        }, py::arg("offset"), py::arg("data"));
    semaphore
        .def("signal", &Semaphore::signal)
        .def("value", &Semaphore::value)
        .def("wait", [](Semaphore& self, uint64_t value) {
            py::gil_scoped_release release;
            self.wait(value);
        });

    frame
        .def("renderPass", [](PythonDrawContext& frame, RenderPass& pass) { frame.get().renderPass(&pass); })
        .def("pipeline", [](PythonDrawContext& frame, Pipeline& pipeline) { frame.get().pipeline(&pipeline); })
        .def("descriptorSet", [](PythonDrawContext& frame, set_t slot, DescriptorSet& set) {
            frame.get().descriptorSet(slot, &set);
        }, py::arg("set"), py::arg("descriptorSet"))
        .def("setUniform", [](PythonDrawContext& frame, DescriptorSet& set, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            set.setUniform(&frame.get(), binding, data.data(), data.size());
        }, py::arg("descriptorSet"), py::arg("binding"), py::arg("uniform"))
        .def("setPerFrameData", [](PythonDrawContext& frame, DescriptorSet& set, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            frame.get().setPerFrameData(&set, binding, data.data(), data.size());
        }, py::arg("descriptorSet"), py::arg("binding"), py::arg("data"))
        .def("vertexBuffer", [](PythonDrawContext& frame, binding_t binding, Buffer& buffer, std::size_t offset) {
            checkBufferRange(buffer, offset, 1);
            frame.get().vertexBuffer(binding, &buffer, offset);
        }, py::arg("binding"), py::arg("buffer"), py::arg("offset") = 0)
        .def("vertexBuffer", [](PythonDrawContext& frame, Buffer& buffer, std::size_t offset) {
            checkBufferRange(buffer, offset, 1);
            frame.get().vertexBuffer(0, &buffer, offset);
        }, py::arg("buffer"), py::arg("offset") = 0)
        .def("indexBuffer", [](PythonDrawContext& frame, Buffer& buffer, std::size_t offset, DType type) {
            checkBufferRange(buffer, offset, dtype_size(type));
            frame.get().indexBuffer(&buffer, offset, type);
        }, py::arg("buffer"), py::arg("offset") = 0, py::arg("dtype") = DType::uint32)
        .def("pushConstants", [](PythonDrawContext& frame, py::object input, std::size_t offset) {
            auto data = objectBytes(input);
            frame.get().pushConstants(data.data(), data.size(), offset);
        }, py::arg("data"), py::arg("offset") = 0)
        .def("primitiveTopology", [](PythonDrawContext& frame, PrimitiveTopology topology) {
            frame.get().primitiveTopology(topology);
        })
        .def("drawVertices", [](PythonDrawContext& frame, uint32_t count, uint32_t instances,
                                uint32_t first, uint32_t firstInstance) {
            frame.get().drawVertices(count, instances, first, firstInstance);
        }, py::arg("vertexCount"), py::arg("instanceCount") = 1,
           py::arg("firstVertex") = 0, py::arg("firstInstance") = 0)
        .def("drawIndices", [](PythonDrawContext& frame, uint32_t count) { frame.get().drawIndices(count); })
        .def("framebufferSize", [](const PythonDrawContext& frame) { return frame.get().framebufferSize(); })
        .def("frameSlot", [](const PythonDrawContext& frame) { return frame.get().frameSlot(); })
        .def("swapchainIndex", [](const PythonDrawContext& frame) { return frame.get().swapchainIndex(); })
        .def("wait", [](PythonDrawContext& frame, Semaphore& semaphore, uint64_t value) {
            frame.get().wait(&semaphore, value);
        })
        .def("signal", [](PythonDrawContext& frame, Semaphore& semaphore, uint64_t value) {
            frame.get().signal(&semaphore, value);
        })
        .def("present", &PythonDrawContext::present);

    py::class_<PythonDrawScope>(module, "DrawScope", "Present a frame on leaving the context manager.")
        .def(py::init<py::object>(), py::arg("window"))
        .def("__enter__", &PythonDrawScope::enter)
        .def("__exit__", &PythonDrawScope::exit);
}

} // namespace hotfish::python
