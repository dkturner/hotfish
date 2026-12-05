// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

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
    if (!active())
        throw std::logic_error("draw context is no longer active");
    if (expected && window != expected)
        throw std::invalid_argument("draw context belongs to another window");
    return *context;
}

void PythonDrawContext::present() {
    auto* frame = std::exchange(context, nullptr);
    if (frame && frame->isActive())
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

    py::class_<streambuf>(module, "streambuf", "Adapt a Python file-like object to a C++ stream buffer.")
        .def(py::init<py::object&, std::size_t>(), py::arg("file_like"), py::arg("buffer_size") = 0);
    py::enum_<WindowCreateFlags>(module, "WindowCreateFlags", HF_DOC(hotfish::WindowCreateFlags))
        .value("DEFAULT", defaultWindowStyle)
        .value("FULLSCREEN", fullscreenWindow)
        .value("SIZE_UNSCALED_DPI", unscaledDPI)
        .value("ENABLE_VALIDATION", validationEnabled)
        .def(py::self | py::self)
        .def(py::self & py::self);
    py::enum_<MultisampleLevel>(module, "MultisampleLevel", HF_DOC(hotfish::MultisampleLevel))
        .value("NONE", MSAA_NONE).value("X2", MSAA_2X).value("X4", MSAA_4X)
        .value("X8", MSAA_8X).value("X16", MSAA_16X).value("X32", MSAA_32X)
        .value("X64", MSAA_64X);
    py::enum_<ImageFormat>(module, "ImageFormat", HF_DOC(hotfish::ImageFormat))
        .value("RGBA32", ImageFormat::RGBA32).value("RGBA32_SRGB", ImageFormat::RGBA32_sRGB)
        .value("BGRA32", ImageFormat::BGRA32).value("BGRA32_SRGB", ImageFormat::BGRA32_sRGB)
        .value("RGBA_FLOAT16", ImageFormat::RGBA_Float16).value("RGBA_FLOAT32", ImageFormat::RGBA_Float32)
        .value("R8", ImageFormat::R8).value("R8_SRGB", ImageFormat::R8_sRGB);
    py::enum_<CubeFace>(module, "CubeFace", HF_DOC(hotfish::CubeFace))
        .value("POSITIVE_X", CubeFace::positiveX).value("NEGATIVE_X", CubeFace::negativeX)
        .value("POSITIVE_Y", CubeFace::positiveY).value("NEGATIVE_Y", CubeFace::negativeY)
        .value("POSITIVE_Z", CubeFace::positiveZ).value("NEGATIVE_Z", CubeFace::negativeZ);
    py::enum_<BufferUsageFlag>(module, "BufferUsageFlag", HF_DOC(hotfish::BufferUsageFlag))
        .value("TEXEL", BufferUsageFlag::Texel).value("UNIFORM", BufferUsageFlag::Uniform)
        .value("STORAGE", BufferUsageFlag::Storage).value("INDICES", BufferUsageFlag::Indices)
        .value("VERTICES", BufferUsageFlag::Vertices).value("WRITABLE", BufferUsageFlag::Writable)
        .value("SHARED", BufferUsageFlag::Shared)
        .value("CUDA_SHARED", BufferUsageFlag::CudaShared, HF_DOC(hotfish::BufferUsageFlag::CudaShared))
        .def(py::self | py::self)
        .def(py::self & py::self);
    py::enum_<PrimitiveTopology>(module, "PrimitiveTopology", HF_DOC(hotfish::PrimitiveTopology))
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
    py::enum_<ShaderType>(module, "ShaderType", HF_DOC(hotfish::ShaderType))
        .value("VERTEX", ShaderType::vertex).value("FRAGMENT", ShaderType::fragment)
        .value("TESSELLATION_CONTROL", ShaderType::tesselationControl)
        .value("TESSELLATION_EVALUATION", ShaderType::tesselationEvaluation)
        .value("GEOMETRY", ShaderType::geometry).value("COMPUTE", ShaderType::compute);
    py::enum_<PipelineAttachmentType>(module, "PipelineAttachmentType", HF_DOC(hotfish::PipelineAttachmentType))
        .value("COLOR", colorAttachment).value("DEPTH", depthAttachment);
    py::enum_<SubpassDependencyInput>(module, "SubpassDependencyInput", HF_DOC(hotfish::SubpassDependencyInput))
        .value("COLOR_ATTACHMENT_OUTPUT", colorAttachmentOutput)
        .value("COMPUTE_SHADER_OUTPUT", computeShaderOutput)
        .value("COMPLETE_PASS_OUTPUT", completePassOutput);
    py::enum_<BlendOp::Value>(module, "BlendOp", HF_DOC(hotfish::BlendOp))
        .value("ADD", BlendOp::add).value("SUBTRACT", BlendOp::subtract)
        .value("REVERSE_SUBTRACT", BlendOp::reverseSubtract)
        .value("MIN", BlendOp::min).value("MAX", BlendOp::max);
    py::enum_<BlendFactor::Value>(module, "BlendFactor", HF_DOC(hotfish::BlendFactor))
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
    py::enum_<CursorMode>(module, "CursorMode", HF_DOC(hotfish::CursorMode))
        .value("NORMAL", normalCursor).value("HIDDEN", hiddenCursor).value("LOCKED", lockedCursor);
    py::enum_<PointerEvent::Type>(module, "PointerEventType", HF_DOC(hotfish::PointerEvent::Type))
        .value("PRESS", PointerEvent::Type::press)
        .value("RELEASE", PointerEvent::Type::release)
        .value("CANCEL", PointerEvent::Type::cancel);
    py::class_<PointerEvent>(module, "PointerEvent", HF_DOC(hotfish::PointerEvent))
        .def_readonly("type", &PointerEvent::type, HF_DOC(hotfish::PointerEvent::type))
        .def_readonly("position", &PointerEvent::position, HF_DOC(hotfish::PointerEvent::position));
    py::class_<MouseButtonState>(module, "MouseButtonState", HF_DOC(hotfish::MouseButtonState))
        .def("leftPressed", &MouseButtonState::leftPressed, HF_DOC(hotfish::MouseButtonState::leftPressed))
        .def("rightPressed", &MouseButtonState::rightPressed, HF_DOC(hotfish::MouseButtonState::rightPressed))
        .def("middlePressed", &MouseButtonState::middlePressed, HF_DOC(hotfish::MouseButtonState::middlePressed));
    py::class_<KeyboardModifierState>(module, "KeyboardModifierState", HF_DOC(hotfish::KeyboardModifierState))
        .def("shiftPressed", &KeyboardModifierState::shiftPressed,
             HF_DOC(hotfish::KeyboardModifierState::shiftPressed))
        .def("controlPressed", &KeyboardModifierState::controlPressed,
             HF_DOC(hotfish::KeyboardModifierState::controlPressed))
        .def("altPressed", &KeyboardModifierState::altPressed, HF_DOC(hotfish::KeyboardModifierState::altPressed))
        .def("superPressed", &KeyboardModifierState::SuperPressed,
             HF_DOC(hotfish::KeyboardModifierState::SuperPressed));
    py::enum_<EditKeyEvent::Key>(module, "EditKey")
        .value("LEFT", EditKeyEvent::Key::left).value("RIGHT", EditKeyEvent::Key::right)
        .value("HOME", EditKeyEvent::Key::home).value("END", EditKeyEvent::Key::end)
        .value("BACKSPACE", EditKeyEvent::Key::backspace).value("DELETE", EditKeyEvent::Key::deleteForward)
        .value("TAB", EditKeyEvent::Key::tab).value("ENTER", EditKeyEvent::Key::enter)
        .value("ESCAPE", EditKeyEvent::Key::escape).value("A", EditKeyEvent::Key::a)
        .value("C", EditKeyEvent::Key::c).value("V", EditKeyEvent::Key::v).value("X", EditKeyEvent::Key::x);
    py::class_<EditKeyEvent>(module, "EditKeyEvent", HF_DOC(hotfish::EditKeyEvent))
        .def_readonly("key", &EditKeyEvent::key)
        .def_readonly("modifiers", &EditKeyEvent::modifiers);
    py::class_<WindowInputEvent>(module, "WindowInputEvent", HF_DOC(hotfish::WindowInputEvent))
        .def_readonly("sequence", &WindowInputEvent::sequence, HF_DOC(hotfish::WindowInputEvent::sequence))
        .def_readonly("data", &WindowInputEvent::data);
    py::class_<Size2D>(module, "Size2D", HF_DOC(hotfish::Size2D))
        .def(py::init<int, int>(), py::arg("width") = 0, py::arg("height") = 0)
        .def_readwrite("width", &Size2D::width, HF_DOC(hotfish::Size2D::width))
        .def_readwrite("height", &Size2D::height, HF_DOC(hotfish::Size2D::height))
        .def(py::self == py::self).def(py::self != py::self);
    py::class_<WindowCoordinate>(module, "WindowCoordinate", HF_DOC(hotfish::WindowCoordinate))
        .def(py::init<double, double>(), py::arg("x") = 0, py::arg("y") = 0)
        .def_readwrite("x", &WindowCoordinate::x, HF_DOC(hotfish::WindowCoordinate::x))
        .def_readwrite("y", &WindowCoordinate::y, HF_DOC(hotfish::WindowCoordinate::y))
        .def(py::self == py::self).def(py::self != py::self);
    py::class_<VertexLayout>(module, "VertexLayout", HF_DOC(hotfish::VertexLayout))
        .def(py::init<int, std::size_t, std::size_t, DType>(),
             py::arg("location") = 0, py::arg("byteOffset") = 0,
             py::arg("elementCount") = 1, py::arg("dtype") = DType::float32)
        .def_readwrite("location", &VertexLayout::location, HF_DOC(hotfish::VertexLayout::location))
        .def_readwrite("byteOffset", &VertexLayout::byteOffset, HF_DOC(hotfish::VertexLayout::byteOffset))
        .def_readwrite("elementCount", &VertexLayout::elementCount, HF_DOC(hotfish::VertexLayout::elementCount))
        .def_readwrite("dtype", &VertexLayout::dtype, HF_DOC(hotfish::VertexLayout::dtype));
    py::class_<DTypeVec>(module, "DTypeVec", HF_DOC(hotfish::DTypeVec))
        .def(py::init<DType, std::size_t>(), py::arg("type"), py::arg("nelems") = 1)
        .def_readwrite("type", &DTypeVec::type, HF_DOC(hotfish::DTypeVec::type))
        .def_readwrite("nelems", &DTypeVec::nelems, HF_DOC(hotfish::DTypeVec::nelems));
    py::class_<Shader>(module, "Shader", HF_DOC(hotfish::Shader))
        .def(py::init<const std::vector<uint32_t>&>(),
             HF_DOC(hotfish::Shader::Shader, "(const std::vector<uint32_t>&)"), py::arg("words"))
        .def_static("compile", &Shader::compile,
             HF_DOC(hotfish::Shader::compile), py::arg("source"), py::arg("type"))
        .def_static("fromFile", [](const std::filesystem::path& path) {
            return Shader::fromFile(path.string());
        }, HF_DOC(hotfish::Shader::fromFile))
        .def("sizeBytes", &Shader::sizeBytes, HF_DOC(hotfish::Shader::sizeBytes));
    py::class_<DataStream>(module, "DataStream", HF_DOC(hotfish::DataStream))
        .def("bytesRemaining", &DataStream::bytesRemaining, HF_DOC(hotfish::DataStream::bytesRemaining))
        .def("read", [](DataStream& stream, std::optional<std::size_t> size) {
            return py::bytes(readBytes(stream, size));
        }, "Read up to size bytes, or the rest of the stream when size is omitted.", py::arg("size") = py::none());

    using Policy = py::return_value_policy;
    py::class_<ResourceGroup> group(module, "ResourceGroup", HF_DOC(hotfish::ResourceGroup));
    py::class_<Device, ResourceGroup> device(module, "Device", HF_DOC(hotfish::Device));
    py::class_<Window, Device> window(module, "Window", HF_DOC(hotfish::Window));
    borrowed_class<ComputePipeline>(module, "ComputePipeline", HF_DOC(hotfish::ComputePipeline));
    py::enum_<ComputeAccess>(module, "ComputeAccess", HF_DOC(hotfish::ComputeAccess))
        .value("READ", ComputeAccess::read).value("WRITE", ComputeAccess::write)
        .value("READ_WRITE", ComputeAccess::readWrite);
    py::class_<ComputeBinding>(module, "ComputeBinding", HF_DOC(hotfish::ComputeBinding))
        .def(py::init([](Buffer& buffer, ComputeAccess access, std::size_t offset, std::optional<std::size_t> size) {
            checkBufferRange(buffer, offset, 0);
            auto bytes = size.value_or(buffer.size() - offset);
            checkBufferRange(buffer, offset, bytes);
            return ComputeBinding{{&buffer, offset, bytes}, access};
        }), py::arg("buffer"), py::arg("access"), py::arg("offset") = 0,
            py::arg("size") = py::none(), py::keep_alive<1, 2>());
    borrowed_class<Pipeline> pipeline(module, "Pipeline", HF_DOC(hotfish::Pipeline));
    borrowed_class<RenderPass> renderPass(module, "RenderPass", HF_DOC(hotfish::RenderPass));
    borrowed_class<Subpass> subpass(module, "Subpass", HF_DOC(hotfish::Subpass));
    borrowed_class<DescriptorSet> descriptor(module, "DescriptorSet", HF_DOC(hotfish::DescriptorSet));
    borrowed_class<Buffer> buffer(module, "Buffer", HF_DOC(hotfish::Buffer));
    borrowed_class<Image> image(module, "Image", HF_DOC(hotfish::Image));
    borrowed_class<Semaphore> semaphore(module, "Semaphore", HF_DOC(hotfish::Semaphore));
    py::class_<PipelineBuilder> pipelineBuilder(module, "PipelineBuilder", HF_DOC(hotfish::PipelineBuilder));
    py::class_<DescriptorSetBuilder> descriptorBuilder(module, "DescriptorSetBuilder",
         HF_DOC(hotfish::DescriptorSetBuilder));
    py::class_<PythonDrawContext, std::shared_ptr<PythonDrawContext>> frame(module, "DrawContext",
         HF_DOC(hotfish::DrawContext));

    group
        .def("addComputePipeline", &ResourceGroup::addComputePipeline,
             HF_DOC(hotfish::ResourceGroup::addComputePipeline), py::arg("shader"), py::arg("bindingCount"),
             py::arg("pushConstantBytes") = 0, Policy::reference_internal)
        .def("addResourceGroup", &ResourceGroup::addResourceGroup,
             HF_DOC(hotfish::ResourceGroup::addResourceGroup), py::keep_alive<0, 1>())
        .def("addPipeline", &ResourceGroup::addPipeline,
             HF_DOC(hotfish::ResourceGroup::addPipeline), py::keep_alive<0, 1>())
        .def("addDescriptorSet", &ResourceGroup::addDescriptorSet,
             HF_DOC(hotfish::ResourceGroup::addDescriptorSet), py::keep_alive<0, 1>())
        .def("addRenderPass", [](ResourceGroup& group, MultisampleLevel level) {
            return group.addRenderPass(level);
        },
             HF_DOC(hotfish::ResourceGroup::addRenderPass, "(int)"), py::arg("multisampleLevel") = MSAA_NONE, Policy::reference_internal)
        .def("addRenderPass", py::overload_cast<int>(&ResourceGroup::addRenderPass),
             HF_DOC(hotfish::ResourceGroup::addRenderPass, "(int)"), py::arg("multisampleLevel"),
             Policy::reference_internal)
        .def("addRenderPass", py::overload_cast<Image*>(&ResourceGroup::addRenderPass),
             HF_DOC(hotfish::ResourceGroup::addRenderPass, "(Image*)"), py::arg("target").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("allocateImage", &ResourceGroup::allocateImage, HF_DOC(hotfish::ResourceGroup::allocateImage),
             py::arg("width"), py::arg("height"), py::arg("format") = ImageFormat::RGBA32,
             py::arg("cubemap") = false, Policy::reference_internal)
        .def("allocateBuffer", [](ResourceGroup& group, std::size_t size, BufferUsageFlag usage) {
            return group.allocateBuffer(size, usage);
        },
             HF_DOC(hotfish::ResourceGroup::allocateBuffer), py::arg("size"), py::arg("usage"), Policy::reference_internal)
        .def("allocateBuffer", [](ResourceGroup& group, std::size_t size, bool shared) {
            auto usage = BufferUsage{};
            return group.allocateBuffer(size, shared ? usage | BufferUsageFlag::Shared : usage);
        },
             HF_DOC(hotfish::ResourceGroup::allocateBuffer), py::arg("size"), py::arg("shared") = false, Policy::reference_internal)
        .def("loadImageFromFile", loadImageFile,
             HF_DOC(hotfish::ResourceGroup::loadImageFromFile), py::arg("filename"), Policy::reference_internal)
        .def("loadImage", [](ResourceGroup& group, streambuf& buffer) {
            streambuf::istream stream(buffer);
            return group.loadImage(stream);
        },
             HF_DOC(hotfish::ResourceGroup::loadImage, "(std::istream&)"), py::arg("file_like"), Policy::reference_internal)
        .def("loadImage", [](ResourceGroup& group, py::object source) {
            if (py::isinstance<py::str>(source) || py::hasattr(source, "__fspath__"))
                return loadImageFile(group, source.cast<std::filesystem::path>());
            auto input = py::hasattr(source, "read") ? source.attr("read")() : source;
            auto bytes = objectBytes(input);
            return group.loadImage(bytes.data(), bytes.size());
        }, "Decode a path, a byte buffer, or a binary file-like object and upload the image.", py::arg("source"), Policy::reference_internal)
        .def("createSemaphore", &ResourceGroup::createSemaphore, HF_DOC(hotfish::ResourceGroup::createSemaphore),
             py::arg("initialValue") = 0, Policy::reference_internal)
        .def_property_readonly("parent", &ResourceGroup::parent,
             HF_DOC(hotfish::ResourceGroup::parent), Policy::reference)
        .def("window", &ResourceGroup::window, HF_DOC(hotfish::ResourceGroup::window), Policy::reference);

    device
        .def(py::init(&Device::create), HF_DOC(hotfish::Device::create), py::arg("validation") = false)
        .def("waitIdle", &Device::waitIdle, HF_DOC(hotfish::Device::waitIdle))
        .def("dispatch", [](Device& device, ComputePipeline& pipeline, const std::vector<ComputeBinding>& bindings,
                            std::array<uint32_t, 3> groups, py::object constants) {
            auto bytes = objectBytes(constants);
            device.dispatch({&pipeline, bindings, std::as_bytes(std::span(bytes)), groups});
        }, HF_DOC(hotfish::Device::dispatch), py::arg("pipeline"), py::arg("bindings"),
           py::arg("groups") = std::array<uint32_t, 3>{1, 1, 1}, py::arg("pushConstants") = py::bytes());

    window
        .def(py::init(&Window::create), HF_DOC(hotfish::Window::create), py::arg("flags") = defaultWindowStyle,
             py::arg("title") = "hotfish python demo", py::arg("width") = 800, py::arg("height") = 600)
        .def("close", &Window::close, HF_DOC(hotfish::Window::close))
        .def("shouldClose", &Window::shouldClose, HF_DOC(hotfish::Window::shouldClose))
        .def("pollEvents", &Window::pollEvents, HF_DOC(hotfish::Window::pollEvents))
        .def("waitIdle", &Window::waitIdle, HF_DOC(hotfish::Window::waitIdle))
        .def("drawContext", [](py::object self) {
            return std::make_shared<PythonDrawContext>(std::move(self));
        }, HF_DOC(hotfish::Window::drawContext))
        .def("maxMultisampleLevel", &Window::maxMultisampleLevel, HF_DOC(hotfish::Window::maxMultisampleLevel))
        .def("swapchainSize", &Window::swapchainSize, HF_DOC(hotfish::Window::swapchainSize))
        .def("frameSlotCount", &Window::frameSlotCount, HF_DOC(hotfish::Window::frameSlotCount))
        .def("windowSize", &Window::windowSize, HF_DOC(hotfish::Window::windowSize))
        .def_property_readonly("size", &Window::windowSize, HF_DOC(hotfish::Window::windowSize))
        .def("mousePosition", &Window::mousePosition, HF_DOC(hotfish::Window::mousePosition))
        .def("mouseButtons", &Window::mouseButtons, HF_DOC(hotfish::Window::mouseButtons))
        .def("keyboardModifiers", &Window::keyboardModifiers, HF_DOC(hotfish::Window::keyboardModifiers))
        .def("deltaScroll", &Window::deltaScroll, HF_DOC(hotfish::Window::deltaScroll))
        .def("pointerEvents", [](const Window& self) {
            auto events = self.pointerEvents();
            return std::vector<PointerEvent>(events.begin(), events.end());
        }, HF_DOC(hotfish::Window::pointerEvents))
        .def("inputEvents", [](const Window& self) {
            auto events = self.inputEvents();
            return std::vector<WindowInputEvent>(events.begin(), events.end());
        }, HF_DOC(hotfish::Window::inputEvents))
        .def("clipboardText", &Window::clipboardText, HF_DOC(hotfish::Window::clipboardText))
        .def("setClipboardText", &Window::setClipboardText, HF_DOC(hotfish::Window::setClipboardText), py::arg("text"))
        .def("rawMouseMotion", &Window::rawMouseMotion,
             HF_DOC(hotfish::Window::rawMouseMotion), py::arg("on") = true)
        .def("cursorMode", py::overload_cast<>(&Window::cursorMode), HF_DOC(hotfish::Window::cursorMode, "()"))
        .def("cursorMode", py::overload_cast<CursorMode>(&Window::cursorMode),
             HF_DOC(hotfish::Window::cursorMode, "(CursorMode)"));

    renderPass
        .def("addSubpass", &RenderPass::addSubpass,
             HF_DOC(hotfish::RenderPass::addSubpass), Policy::reference_internal)
        .def("getSubpass", &RenderPass::getSubpass,
             HF_DOC(hotfish::RenderPass::getSubpass), py::arg("index"), Policy::reference_internal)
        .def("subpassCount", &RenderPass::subpassCount, HF_DOC(hotfish::RenderPass::subpassCount))
        .def("sampleCount", &RenderPass::sampleCount, HF_DOC(hotfish::RenderPass::sampleCount))
        .def("finalized", &RenderPass::finalized, HF_DOC(hotfish::RenderPass::finalized))
        .def("finalize", &RenderPass::finalize, HF_DOC(hotfish::RenderPass::finalize));
    subpass
        .def("renderPass", &Subpass::renderPass, HF_DOC(hotfish::Subpass::renderPass), Policy::reference)
        .def("index", &Subpass::index, HF_DOC(hotfish::Subpass::index))
        .def("clearColor", &Subpass::clearColor, HF_DOC(hotfish::Subpass::clearColor), py::arg("color"))
        .def("waitFor", &Subpass::waitFor, HF_DOC(hotfish::Subpass::waitFor), py::arg("predecessor").none(false))
        .def("stageDependency", &Subpass::stageDependency,
             HF_DOC(hotfish::Subpass::stageDependency), py::arg("stage"),
             py::arg("predecessor").none(false), py::arg("output"));
    pipeline.def("renderPass", &Pipeline::renderPass,
         HF_DOC(hotfish::Pipeline::renderPass), Policy::reference_internal);

    pipelineBuilder
        .def("depthTest", &PipelineBuilder::depthTest,
             HF_DOC(hotfish::PipelineBuilder::depthTest), py::arg("enabled"))
        .def("backfaceCull", &PipelineBuilder::backfaceCull,
             HF_DOC(hotfish::PipelineBuilder::backfaceCull), py::arg("enabled"), py::arg("clockwise") = false)
        .def("colorBlend", [](PipelineBuilder& builder, BlendOp::Value colorOp,
                              BlendFactor::Value colorSrc, BlendFactor::Value colorDst,
                              BlendOp::Value alphaOp, BlendFactor::Value alphaSrc, BlendFactor::Value alphaDst) {
            builder.colorBlend(colorOp, colorSrc, colorDst, alphaOp, alphaSrc, alphaDst);
        },
             HF_DOC(hotfish::PipelineBuilder::colorBlend), py::arg("colorOp") = BlendOp::add, py::arg("colorSrcFactor") = BlendFactor::sourceAlpha,
           py::arg("colorDstFactor") = BlendFactor::oneMinusSourceAlpha, py::arg("alphaOp") = BlendOp::add,
           py::arg("alphaSrcFactor") = BlendFactor::one, py::arg("alphaDstFactor") = BlendFactor::zero)
        .def("vertexShader", py::overload_cast<std::string_view>(&PipelineBuilder::vertexShader),
             HF_DOC(hotfish::PipelineBuilder::vertexShader, "(std::string_view)"))
        .def("vertexShader", py::overload_cast<const Shader&>(&PipelineBuilder::vertexShader),
             HF_DOC(hotfish::PipelineBuilder::vertexShader, "(const Shader&)"))
        .def("fragmentShader", py::overload_cast<std::string_view>(&PipelineBuilder::fragmentShader),
             HF_DOC(hotfish::PipelineBuilder::fragmentShader, "(std::string_view)"))
        .def("fragmentShader", py::overload_cast<const Shader&>(&PipelineBuilder::fragmentShader),
             HF_DOC(hotfish::PipelineBuilder::fragmentShader, "(const Shader&)"))
        .def("topology", &PipelineBuilder::topology, HF_DOC(hotfish::PipelineBuilder::topology))
        .def("addVertexBinding", [](PipelineBuilder& builder, int stride, const std::vector<VertexLayout>& attributes) {
            return builder.addVertexBinding(stride, attributes.size(), attributes.data());
        },
             HF_DOC(hotfish::PipelineBuilder::addVertexBinding, "(int,int,const VertexLayout*)"), py::arg("stride"), py::arg("attributes"))
        .def("addVertexBinding", [](PipelineBuilder& builder, int loc, DType type,
                                     const std::vector<std::size_t>& sizes) {
            return builder.addVertexBinding(loc, type, sizes.size(), sizes.data());
        },
             HF_DOC(hotfish::PipelineBuilder::addVertexBinding, "(int,DType,int,const std::size_t*)"), py::arg("location"), py::arg("dtype"), py::arg("sizes"))
        .def("addDescriptorSet", &PipelineBuilder::addDescriptorSet,
             HF_DOC(hotfish::PipelineBuilder::addDescriptorSet), py::arg("descriptorSet").none(false))
        .def("addPushConstants", [](PipelineBuilder& builder, std::size_t size) {
            return builder.addPushConstants(size);
        },
             HF_DOC(hotfish::PipelineBuilder::addPushConstants, "(size_t)"),
             py::arg("size"))
        .def("addPushConstants", [](PipelineBuilder& builder, py::object data) {
            return builder.addPushConstants(objectBytes(data).size());
        }, HF_DOC(hotfish::PipelineBuilder::addPushConstants, "(size_t)"), py::arg("data"))
        .def("attach", py::overload_cast<Window*>(&PipelineBuilder::attach),
             HF_DOC(hotfish::PipelineBuilder::attach, "(Window*)"), py::arg("window").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("attach", py::overload_cast<RenderPass*>(&PipelineBuilder::attach),
             HF_DOC(hotfish::PipelineBuilder::attach, "(RenderPass*)"), py::arg("renderPass").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("attach", py::overload_cast<Subpass*>(&PipelineBuilder::attach),
             HF_DOC(hotfish::PipelineBuilder::attach, "(Subpass*)"), py::arg("subpass").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>());

    descriptorBuilder
        .def("addUniform", [](DescriptorSetBuilder& builder, std::size_t size) {
            return builder.addUniform(size);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addUniform, "(size_t)"), py::arg("size"))
        .def("addUniform", [](DescriptorSetBuilder& builder, Buffer& buffer, std::optional<std::size_t> size,
                               std::size_t offset) {
            if (offset > buffer.size())
                throw py::value_error("uniform offset exceeds the buffer size");
            auto count = size.value_or(buffer.size() - offset);
            checkBufferRange(buffer, offset, count);
            return builder.addUniform(&buffer, count, offset);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addUniform, "(Buffer*,size_t,size_t)"), py::arg("buffer"), py::arg("byteCount") = py::none(), py::arg("offset") = 0, py::keep_alive<1, 2>())
        .def("addUniform", [](DescriptorSetBuilder& builder, py::object data) {
            auto bytes = objectBytes(data);
            if (bytes.empty())
                throw py::value_error("uniform data is empty");
            return builder.addUniform(bytes.size());
        }, HF_DOC(hotfish::DescriptorSetBuilder::addUniform, "(size_t)"), py::arg("data"))
        .def("addData", [](DescriptorSetBuilder& builder, Buffer& buffer, std::size_t count, std::size_t offset) {
            checkBufferRange(buffer, offset, count);
            return builder.addData(&buffer, count, offset);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addData, "(Buffer*,size_t,size_t)"), py::arg("buffer"), py::arg("byteCount"), py::arg("offset") = 0, py::keep_alive<1, 2>())
        .def("addPerFrameData", [](DescriptorSetBuilder& builder, std::size_t count, BufferUsageFlag usage) {
            return builder.addPerFrameData(count, usage);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addPerFrameData), py::arg("byteCount"), py::arg("usage") = BufferUsageFlag::Storage)
        .def("addDynamicBuffer", [](DescriptorSetBuilder& builder, Buffer& buffer, std::size_t count) {
            checkBufferRange(buffer, 0, count);
            return builder.addDynamicBuffer(&buffer, count);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addDynamicBuffer), py::arg("buffer"), py::arg("byteCount"), py::keep_alive<1, 2>())
        .def("addTexture", &DescriptorSetBuilder::addTexture,
             HF_DOC(hotfish::DescriptorSetBuilder::addTexture), py::arg("image").none(false), py::keep_alive<1, 2>())
        .def("addTextureArray", [](py::object self, py::iterable images) {
            auto references = py::tuple(images);
            auto textures = references.cast<std::vector<Image*>>();
            if (textures.empty() || std::ranges::find(textures, nullptr) != textures.end())
                throw py::value_error("expected one or more images");
            auto result = self.cast<DescriptorSetBuilder&>().addTextureArray(textures);
            py::detail::keep_alive_impl(self, references);
            return result;
        }, HF_DOC(hotfish::DescriptorSetBuilder::addTextureArray, "(const std::vector<Image*>&)"), py::arg("images"))
        .def("addInputAttachment", &DescriptorSetBuilder::addInputAttachment,
             HF_DOC(hotfish::DescriptorSetBuilder::addInputAttachment),
             py::arg("type"), py::arg("index") = 0)
        .def("create", &DescriptorSetBuilder::create,
             HF_DOC(hotfish::DescriptorSetBuilder::create), Policy::reference_internal);

    descriptor
        .def("setUniform", [](DescriptorSet& set, PythonDrawContext& frame, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            set.setUniform(&frame.get(), binding, data.data(), data.size());
        },
             HF_DOC(hotfish::DescriptorSet::setUniform, "(DrawContext*,binding_t,const char*,size_t)"), py::arg("drawingContext"), py::arg("binding"), py::arg("data"))
        .def("setOffset", [](DescriptorSet& set, PythonDrawContext& frame, dynamic_binding_t binding,
                              std::size_t offset) {
            set.setOffset(&frame.get(), binding, offset);
        },
             HF_DOC(hotfish::DescriptorSet::setOffset), py::arg("drawingContext"), py::arg("binding"), py::arg("offset"));
    image.def_property_readonly("width", &Image::width, HF_DOC(hotfish::Image::width))
        .def_property_readonly("height", &Image::height, HF_DOC(hotfish::Image::height))
        .def_property_readonly("depth", &Image::depth, HF_DOC(hotfish::Image::depth));
    buffer
        .def_property_readonly("size", &Buffer::size, HF_DOC(hotfish::Buffer::size))
        .def("getData", [](Buffer& buffer, std::size_t offset, std::optional<std::size_t> size) {
            checkBufferRange(buffer, offset, 0);
            auto count = size.value_or(buffer.size() - offset);
            checkBufferRange(buffer, offset, count);
            std::string bytes(count, '\0');
            buffer.getData(offset, bytes.data(), bytes.size());
            return py::bytes(bytes);
        }, HF_DOC(hotfish::Buffer::getData), py::arg("offset") = 0, py::arg("size") = py::none())
        .def("setData", [](Buffer& buffer, std::size_t offset, DataStream& stream) {
            auto length = stream.bytesRemaining();
            checkBufferRange(buffer, offset, length);
            return length ? buffer.setData(offset, &stream) : 0;
        }, HF_DOC(hotfish::Buffer::setData, "(size_t,DataStream*)"), py::arg("offset"), py::arg("data"))
        .def("setData", [](Buffer& buffer, std::size_t offset, py::object input) {
            auto data = objectBytes(input);
            checkBufferRange(buffer, offset, data.size());
            if (!data.empty())
                buffer.setData(offset, data.data(), data.size());
        }, HF_DOC(hotfish::Buffer::setData, "(size_t,const char*,size_t)"), py::arg("offset"), py::arg("data"));
    semaphore
        .def("signal", &Semaphore::signal, HF_DOC(hotfish::Semaphore::signal))
        .def("value", &Semaphore::value, HF_DOC(hotfish::Semaphore::value))
        .def("wait", [](Semaphore& self, uint64_t value) {
            py::gil_scoped_release release;
            self.wait(value);
        }, HF_DOC(hotfish::Semaphore::wait, "(uint64_t)"));

    frame
        .def("dispatch", [](PythonDrawContext& frame, ComputePipeline& pipeline,
                             const std::vector<ComputeBinding>& bindings,
                             std::array<uint32_t, 3> groups, py::object constants) {
            auto bytes = objectBytes(constants);
            frame.get().dispatch({&pipeline, bindings, std::as_bytes(std::span(bytes)), groups});
        }, HF_DOC(hotfish::DrawContext::dispatch), py::arg("pipeline"), py::arg("bindings"),
           py::arg("groups") = std::array<uint32_t, 3>{1, 1, 1}, py::arg("pushConstants") = py::bytes())
        .def("renderPass", [](PythonDrawContext& frame, RenderPass& pass) { frame.get().renderPass(&pass); },
             HF_DOC(hotfish::DrawContext::renderPass, "(RenderPass*)"), py::arg("renderPass"))
        .def("renderPass", [](PythonDrawContext& frame, RenderPass& pass, CubeFace face) {
            frame.get().renderPass(&pass, face);
        }, HF_DOC(hotfish::DrawContext::renderPass, "(RenderPass*,CubeFace)"), py::arg("renderPass"), py::arg("face"))
        .def("pipeline", [](PythonDrawContext& frame, Pipeline& pipeline) { frame.get().pipeline(&pipeline); },
             HF_DOC(hotfish::DrawContext::pipeline))
        .def("descriptorSet", [](PythonDrawContext& frame, set_t slot, DescriptorSet& set) {
            frame.get().descriptorSet(slot, &set);
        }, HF_DOC(hotfish::DrawContext::descriptorSet), py::arg("set"), py::arg("descriptorSet"))
        .def("setUniform", [](PythonDrawContext& frame, DescriptorSet& set, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            set.setUniform(&frame.get(), binding, data.data(), data.size());
        },
             HF_DOC(hotfish::DescriptorSet::setUniform, "(DrawContext*,binding_t,const char*,size_t)"), py::arg("descriptorSet"), py::arg("binding"), py::arg("uniform"))
        .def("setPerFrameData", [](PythonDrawContext& frame, DescriptorSet& set, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            frame.get().setPerFrameData(&set, binding, data.data(), data.size());
        },
             HF_DOC(hotfish::DescriptorSet::setPerFrameData), py::arg("descriptorSet"), py::arg("binding"), py::arg("data"))
        .def("vertexBuffer", [](PythonDrawContext& frame, binding_t binding, Buffer& buffer, std::size_t offset) {
            checkBufferRange(buffer, offset, 1);
            frame.get().vertexBuffer(binding, &buffer, offset);
        },
             HF_DOC(hotfish::DrawContext::vertexBuffer, "(binding_t,Buffer*,size_t)"), py::arg("binding"), py::arg("buffer"), py::arg("offset") = 0)
        .def("vertexBuffer", [](PythonDrawContext& frame, Buffer& buffer, std::size_t offset) {
            checkBufferRange(buffer, offset, 1);
            frame.get().vertexBuffer(0, &buffer, offset);
        }, "Bind a vertex buffer at binding zero, starting at the given byte offset.", py::arg("buffer"), py::arg("offset") = 0)
        .def("indexBuffer", [](PythonDrawContext& frame, Buffer& buffer, std::size_t offset, DType type) {
            checkBufferRange(buffer, offset, dtype_size(type));
            frame.get().indexBuffer(&buffer, offset, type);
        },
             HF_DOC(hotfish::DrawContext::indexBuffer, "(Buffer*,size_t,DType)"), py::arg("buffer"), py::arg("offset") = 0, py::arg("dtype") = DType::uint32)
        .def("pushConstants", [](PythonDrawContext& frame, py::object input, std::size_t offset) {
            auto data = objectBytes(input);
            frame.get().pushConstants(data.data(), data.size(), offset);
        },
             HF_DOC(hotfish::DrawContext::pushConstants, "(const char*,size_t,size_t)"), py::arg("data"), py::arg("offset") = 0)
        .def("primitiveTopology", [](PythonDrawContext& frame, PrimitiveTopology topology) {
            frame.get().primitiveTopology(topology);
        }, HF_DOC(hotfish::DrawContext::primitiveTopology))
        .def("drawVertices", [](PythonDrawContext& frame, uint32_t count, uint32_t instances,
                                uint32_t first, uint32_t firstInstance) {
            frame.get().drawVertices(count, instances, first, firstInstance);
        }, HF_DOC(hotfish::DrawContext::drawVertices), py::arg("vertexCount"), py::arg("instanceCount") = 1,
           py::arg("firstVertex") = 0, py::arg("firstInstance") = 0)
        .def("drawIndices", [](PythonDrawContext& frame, uint32_t count) { frame.get().drawIndices(count); },
             HF_DOC(hotfish::DrawContext::drawIndices))
        .def("framebufferSize", [](const PythonDrawContext& frame) { return frame.get().framebufferSize(); },
             HF_DOC(hotfish::DrawContext::framebufferSize))
        .def("frameSlot", [](const PythonDrawContext& frame) { return frame.get().frameSlot(); },
             HF_DOC(hotfish::DrawContext::frameSlot))
        .def("swapchainIndex", [](const PythonDrawContext& frame) { return frame.get().swapchainIndex(); },
             HF_DOC(hotfish::DrawContext::swapchainIndex))
        .def("wait", [](PythonDrawContext& frame, Semaphore& semaphore, uint64_t value) {
            frame.get().wait(&semaphore, value);
        }, HF_DOC(hotfish::DrawContext::wait))
        .def("signal", [](PythonDrawContext& frame, Semaphore& semaphore, uint64_t value) {
            frame.get().signal(&semaphore, value);
        }, HF_DOC(hotfish::DrawContext::signal))
        .def("present", &PythonDrawContext::present, HF_DOC(hotfish::DrawContext::present));

    py::class_<PythonDrawScope>(module, "DrawScope", "Present a frame on leaving the context manager.")
        .def(py::init<py::object>(), py::arg("window"))
        .def("__enter__", &PythonDrawScope::enter)
        .def("__exit__", &PythonDrawScope::exit);
}

} // namespace hotfish::python
