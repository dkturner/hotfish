// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"
#include <hotfish/ray.hpp>
#include <hotfish/geometry.hpp>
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
    : owner(std::move(owner)), device(this->owner.cast<Device*>()),
      context(device->drawContext()) {}

PythonDrawContext::~PythonDrawContext() {
    if (active()) {
        try {
            present();
        } catch (...) {
            // A destructor cannot report errors from presenting.
        }
    }
}

DrawContext& PythonDrawContext::get(Device* expected) const {
    if (!active())
        throw std::logic_error("draw context is no longer active");
    if (expected && device != expected)
        throw std::invalid_argument("draw context belongs to another device");
    return *context;
}

void PythonDrawContext::present() {
    auto* frame = std::exchange(context, nullptr);
    if (frame && frame->isActive())
        frame->present();
}

std::shared_ptr<ComputeSubmission> PythonDrawContext::submit() {
    auto& frame = get();
    auto completion = frame.submit();
    context = nullptr;
    return completion;
}

namespace {

class PythonDrawScope {
public:
    explicit PythonDrawScope(py::object device) : device(std::move(device)) {
        this->device.cast<Device&>();
    }

    std::shared_ptr<PythonDrawContext> enter() {
        if (frame && frame->active())
            throw std::logic_error("draw scope is already active");
        frame = std::make_shared<PythonDrawContext>(device);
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
    py::object device;
    std::shared_ptr<PythonDrawContext> frame;
};

Image* loadImageFile(ResourceGroup& group, const std::filesystem::path& path) {
    py::gil_scoped_release release;
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open image: " + path.string());
    return group.loadImage(file);
}

void checkBufferRange(const Buffer& buffer, std::size_t offset, std::size_t size) {
    if (offset > buffer.size() || size > buffer.size() - offset)
        throw py::value_error("data exceeds the buffer range");
}

BufferRegion remaining(Buffer& buffer, size_t offset) {
    checkBufferRange(buffer, offset, 0);
    return {&buffer, offset, buffer.size() - offset};
}

template<auto Draw>
void drawIndirect(PythonDrawContext& frame, Buffer& arguments, uint32_t drawCount, size_t offset,
                  uint32_t stride, Buffer* countBuffer, size_t countOffset) {
    checkBufferRange(arguments, offset, 0);
    BufferRegion count{};
    if (countBuffer) {
        checkBufferRange(*countBuffer, countOffset, sizeof(uint32_t));
        count = {countBuffer, countOffset, sizeof(uint32_t)};
    } else if (countOffset) {
        throw py::value_error("count_offset requires a count_buffer");
    }
    (frame.get().*Draw)({&arguments, offset, arguments.size() - offset}, drawCount, stride, count);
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
        .value("R32_FLOAT", ImageFormat::R32_Float).value("R32_SINT", ImageFormat::R32_SInt)
        .value("D32_FLOAT", ImageFormat::D32_Float)
        .value("R8", ImageFormat::R8).value("R8_SRGB", ImageFormat::R8_sRGB);
    py::enum_<CubeFace>(module, "CubeFace", HF_DOC(hotfish::CubeFace))
        .value("POSITIVE_X", CubeFace::positiveX).value("NEGATIVE_X", CubeFace::negativeX)
        .value("POSITIVE_Y", CubeFace::positiveY).value("NEGATIVE_Y", CubeFace::negativeY)
        .value("POSITIVE_Z", CubeFace::positiveZ).value("NEGATIVE_Z", CubeFace::negativeZ);
    py::enum_<BufferUsageFlag>(module, "BufferUsageFlag", HF_DOC(hotfish::BufferUsageFlag))
        .value("TEXEL", BufferUsageFlag::Texel).value("UNIFORM", BufferUsageFlag::Uniform)
        .value("STORAGE", BufferUsageFlag::Storage).value("INDICES", BufferUsageFlag::Indices)
        .value("VERTICES", BufferUsageFlag::Vertices).value("WRITABLE", BufferUsageFlag::Writable)
        .value("INDIRECT", BufferUsageFlag::Indirect, HF_DOC(hotfish::BufferUsageFlag::Indirect))
        .value("SHARED", BufferUsageFlag::Shared)
        .value("CUDA_SHARED", BufferUsageFlag::CudaShared, HF_DOC(hotfish::BufferUsageFlag::CudaShared))
        .def(py::self | py::self)
        .def(py::self & py::self);
    py::enum_<VertexInputRate>(module, "VertexInputRate", HF_DOC(hotfish::VertexInputRate))
        .value("VERTEX", VertexInputRate::vertex, HF_DOC(hotfish::VertexInputRate::vertex))
        .value("INSTANCE", VertexInputRate::instance, HF_DOC(hotfish::VertexInputRate::instance));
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
        .value("CANCEL", PointerEvent::Type::cancel).value("MOVE", PointerEvent::Type::move);
    py::class_<WindowCoordinate>(module, "WindowCoordinate", HF_DOC(hotfish::WindowCoordinate))
        .def(py::init<double, double>(), py::arg("x") = 0, py::arg("y") = 0)
        .def_readwrite("x", &WindowCoordinate::x, HF_DOC(hotfish::WindowCoordinate::x))
        .def_readwrite("y", &WindowCoordinate::y, HF_DOC(hotfish::WindowCoordinate::y))
        .def(py::self == py::self).def(py::self != py::self);
    py::class_<PointerEvent>(module, "PointerEvent", HF_DOC(hotfish::PointerEvent))
        .def_readonly("type", &PointerEvent::type, HF_DOC(hotfish::PointerEvent::type))
        .def_readonly("position", &PointerEvent::position, HF_DOC(hotfish::PointerEvent::position));
    py::class_<MouseButtonState>(module, "MouseButtonState", HF_DOC(hotfish::MouseButtonState))
        .def("left_pressed", &MouseButtonState::leftPressed, HF_DOC(hotfish::MouseButtonState::leftPressed))
        .def("right_pressed", &MouseButtonState::rightPressed, HF_DOC(hotfish::MouseButtonState::rightPressed))
        .def("middle_pressed", &MouseButtonState::middlePressed, HF_DOC(hotfish::MouseButtonState::middlePressed));
    py::class_<KeyboardModifierState>(module, "KeyboardModifierState", HF_DOC(hotfish::KeyboardModifierState))
        .def("shift_pressed", &KeyboardModifierState::shiftPressed,
             HF_DOC(hotfish::KeyboardModifierState::shiftPressed))
        .def("control_pressed", &KeyboardModifierState::controlPressed,
             HF_DOC(hotfish::KeyboardModifierState::controlPressed))
        .def("alt_pressed", &KeyboardModifierState::altPressed, HF_DOC(hotfish::KeyboardModifierState::altPressed))
        .def("super_pressed", &KeyboardModifierState::SuperPressed,
             HF_DOC(hotfish::KeyboardModifierState::SuperPressed));
    py::enum_<Key>(module, "Key", HF_DOC(hotfish::Key))
        .value("UNKNOWN", Key::unknown)
        .value("SPACE", Key::space).value("APOSTROPHE", Key::apostrophe).value("COMMA", Key::comma)
        .value("MINUS", Key::minus).value("PERIOD", Key::period).value("SLASH", Key::slash)
        .value("DIGIT_0", Key::digit0).value("DIGIT_1", Key::digit1).value("DIGIT_2", Key::digit2)
        .value("DIGIT_3", Key::digit3).value("DIGIT_4", Key::digit4).value("DIGIT_5", Key::digit5)
        .value("DIGIT_6", Key::digit6).value("DIGIT_7", Key::digit7).value("DIGIT_8", Key::digit8)
        .value("DIGIT_9", Key::digit9)
        .value("SEMICOLON", Key::semicolon).value("EQUAL", Key::equal)
        .value("A", Key::a).value("B", Key::b).value("C", Key::c).value("D", Key::d).value("E", Key::e)
        .value("F", Key::f).value("G", Key::g).value("H", Key::h).value("I", Key::i).value("J", Key::j)
        .value("K", Key::k).value("L", Key::l).value("M", Key::m).value("N", Key::n).value("O", Key::o)
        .value("P", Key::p).value("Q", Key::q).value("R", Key::r).value("S", Key::s).value("T", Key::t)
        .value("U", Key::u).value("V", Key::v).value("W", Key::w).value("X", Key::x).value("Y", Key::y)
        .value("Z", Key::z)
        .value("LEFT_BRACKET", Key::leftBracket).value("BACKSLASH", Key::backslash)
        .value("RIGHT_BRACKET", Key::rightBracket).value("GRAVE_ACCENT", Key::graveAccent)
        .value("WORLD_1", Key::world1).value("WORLD_2", Key::world2)
        .value("ESCAPE", Key::escape).value("ENTER", Key::enter).value("TAB", Key::tab)
        .value("BACKSPACE", Key::backspace).value("INSERT", Key::insert).value("DELETE", Key::deleteKey)
        .value("RIGHT", Key::right).value("LEFT", Key::left).value("DOWN", Key::down).value("UP", Key::up)
        .value("PAGE_UP", Key::pageUp).value("PAGE_DOWN", Key::pageDown).value("HOME", Key::home)
        .value("END", Key::end)
        .value("CAPS_LOCK", Key::capsLock).value("SCROLL_LOCK", Key::scrollLock).value("NUM_LOCK", Key::numLock)
        .value("PRINT_SCREEN", Key::printScreen).value("PAUSE", Key::pause)
        .value("F1", Key::f1).value("F2", Key::f2).value("F3", Key::f3).value("F4", Key::f4).value("F5", Key::f5)
        .value("F6", Key::f6).value("F7", Key::f7).value("F8", Key::f8).value("F9", Key::f9).value("F10", Key::f10)
        .value("F11", Key::f11).value("F12", Key::f12).value("F13", Key::f13).value("F14", Key::f14)
        .value("F15", Key::f15).value("F16", Key::f16).value("F17", Key::f17).value("F18", Key::f18)
        .value("F19", Key::f19).value("F20", Key::f20).value("F21", Key::f21).value("F22", Key::f22)
        .value("F23", Key::f23).value("F24", Key::f24).value("F25", Key::f25)
        .value("KEYPAD_0", Key::keypad0).value("KEYPAD_1", Key::keypad1).value("KEYPAD_2", Key::keypad2)
        .value("KEYPAD_3", Key::keypad3).value("KEYPAD_4", Key::keypad4).value("KEYPAD_5", Key::keypad5)
        .value("KEYPAD_6", Key::keypad6).value("KEYPAD_7", Key::keypad7).value("KEYPAD_8", Key::keypad8)
        .value("KEYPAD_9", Key::keypad9)
        .value("KEYPAD_DECIMAL", Key::keypadDecimal).value("KEYPAD_DIVIDE", Key::keypadDivide)
        .value("KEYPAD_MULTIPLY", Key::keypadMultiply).value("KEYPAD_SUBTRACT", Key::keypadSubtract)
        .value("KEYPAD_ADD", Key::keypadAdd).value("KEYPAD_ENTER", Key::keypadEnter)
        .value("KEYPAD_EQUAL", Key::keypadEqual)
        .value("LEFT_SHIFT", Key::leftShift).value("LEFT_CONTROL", Key::leftControl)
        .value("LEFT_ALT", Key::leftAlt).value("LEFT_SUPER", Key::leftSuper).value("RIGHT_SHIFT", Key::rightShift)
        .value("RIGHT_CONTROL", Key::rightControl).value("RIGHT_ALT", Key::rightAlt)
        .value("RIGHT_SUPER", Key::rightSuper).value("MENU", Key::menu);
    py::enum_<KeyAction>(module, "KeyAction", HF_DOC(hotfish::KeyAction))
        .value("PRESS", KeyAction::press).value("REPEAT", KeyAction::repeat).value("RELEASE", KeyAction::release);
    py::class_<KeyEvent>(module, "KeyEvent", HF_DOC(hotfish::KeyEvent))
        .def_readonly("key", &KeyEvent::key, HF_DOC(hotfish::KeyEvent::key))
        .def_readonly("scancode", &KeyEvent::scancode, HF_DOC(hotfish::KeyEvent::scancode))
        .def_readonly("action", &KeyEvent::action, HF_DOC(hotfish::KeyEvent::action))
        .def_readonly("modifiers", &KeyEvent::modifiers, HF_DOC(hotfish::KeyEvent::modifiers));
    py::class_<ScrollEvent>(module, "ScrollEvent", HF_DOC(hotfish::ScrollEvent))
        .def_readonly("position", &ScrollEvent::position)
        .def_readonly("delta", &ScrollEvent::delta);
    py::class_<FileDropEvent>(module, "FileDropEvent", HF_DOC(hotfish::FileDropEvent))
        .def_readonly("paths", &FileDropEvent::paths, HF_DOC(hotfish::FileDropEvent::paths));
    py::class_<WindowInputEvent>(module, "WindowInputEvent", HF_DOC(hotfish::WindowInputEvent))
        .def_readonly("sequence", &WindowInputEvent::sequence, HF_DOC(hotfish::WindowInputEvent::sequence))
        .def_readonly("data", &WindowInputEvent::data);
    py::class_<Size2D>(module, "Size2D", HF_DOC(hotfish::Size2D))
        .def(py::init<int, int>(), py::arg("width") = 0, py::arg("height") = 0)
        .def_readwrite("width", &Size2D::width, HF_DOC(hotfish::Size2D::width))
        .def_readwrite("height", &Size2D::height, HF_DOC(hotfish::Size2D::height))
        .def(py::self == py::self).def(py::self != py::self);
    py::class_<VertexLayout>(module, "VertexLayout", HF_DOC(hotfish::VertexLayout))
        .def(py::init<int, std::size_t, std::size_t, DType>(),
             py::arg("location") = 0, py::arg("byte_offset") = 0,
             py::arg("element_count") = 1, py::arg("dtype") = DType::float32)
        .def_readwrite("location", &VertexLayout::location, HF_DOC(hotfish::VertexLayout::location))
        .def_readwrite("byte_offset", &VertexLayout::byteOffset, HF_DOC(hotfish::VertexLayout::byteOffset))
        .def_readwrite("element_count", &VertexLayout::elementCount, HF_DOC(hotfish::VertexLayout::elementCount))
        .def_readwrite("dtype", &VertexLayout::dtype, HF_DOC(hotfish::VertexLayout::dtype));
    py::class_<DTypeVec>(module, "DTypeVec", HF_DOC(hotfish::DTypeVec))
        .def(py::init<DType, std::size_t>(), py::arg("type"), py::arg("nelems") = 1)
        .def_readwrite("type", &DTypeVec::type, HF_DOC(hotfish::DTypeVec::type))
        .def_readwrite("nelems", &DTypeVec::nelems, HF_DOC(hotfish::DTypeVec::nelems));
    py::class_<Shader>(module, "Shader", HF_DOC(hotfish::Shader))
        .def(py::init<const std::vector<uint32_t>&>(),
             HF_DOC(hotfish::Shader::Shader, "(const std::vector<uint32_t>&)"), py::arg("words"))
        .def_static("compile", &Shader::compile,
             HF_DOC(hotfish::Shader::compile), py::arg("source"), py::arg("type"), py::call_guard<py::gil_scoped_release>())
        .def_static("from_file", [](const std::filesystem::path& path) {
            return Shader::fromFile(path.string());
        }, HF_DOC(hotfish::Shader::fromFile))
        .def("size_bytes", &Shader::sizeBytes, HF_DOC(hotfish::Shader::sizeBytes));
    py::class_<DataStream>(module, "DataStream", HF_DOC(hotfish::DataStream))
        .def("bytes_remaining", &DataStream::bytesRemaining, HF_DOC(hotfish::DataStream::bytesRemaining))
        .def("read", [](DataStream& stream, std::optional<std::size_t> size) {
            return py::bytes(readBytes(stream, size));
        }, "Read up to size bytes, or the rest of the stream when size is omitted.", py::arg("size") = py::none());

    using Policy = py::return_value_policy;
    py::class_<UploadBatch>(module, "UploadBatch", HF_DOC(hotfish::UploadBatch))
        .def("submit", &UploadBatch::submit, HF_DOC(hotfish::UploadBatch::submit),
             py::call_guard<py::gil_scoped_release>())
        .def("cancel", &UploadBatch::cancel, HF_DOC(hotfish::UploadBatch::cancel))
        .def("__enter__", [](UploadBatch& batch) -> UploadBatch& { return batch; }, Policy::reference_internal)
        .def("__exit__", [](UploadBatch& batch, py::object type, py::object, py::object) {
            if (type.is_none()) {
                py::gil_scoped_release release;
                batch.submit();
            } else {
                batch.cancel();
            }
        });
    py::class_<ResourceGroup> group(module, "ResourceGroup", HF_DOC(hotfish::ResourceGroup));
    py::class_<Device, ResourceGroup> device(module, "Device", HF_DOC(hotfish::Device));
    py::class_<Window, Device> window(module, "Window", HF_DOC(hotfish::Window));
    borrowed_class<ComputePipeline>(module, "ComputePipeline", HF_DOC(hotfish::ComputePipeline));
    py::enum_<ComputeAccess>(module, "ComputeAccess", HF_DOC(hotfish::ComputeAccess))
        .value("READ", ComputeAccess::read).value("WRITE", ComputeAccess::write)
        .value("READ_WRITE", ComputeAccess::readWrite);
    borrowed_class<Buffer> buffer(module, "Buffer", HF_DOC(hotfish::Buffer));
    borrowed_class<Image> image(module, "Image", HF_DOC(hotfish::Image));
    py::class_<ComputeBinding>(module, "ComputeBinding", HF_DOC(hotfish::ComputeBinding))
        .def(py::init(&ComputeBinding::storageImage), py::arg("image"), py::arg("access"), py::keep_alive<1, 2>())
        .def(py::init([](Buffer& buffer, ComputeAccess access, std::size_t offset, std::optional<std::size_t> size) {
            checkBufferRange(buffer, offset, 0);
            auto bytes = size.value_or(buffer.size() - offset);
            checkBufferRange(buffer, offset, bytes);
            return ComputeBinding{{&buffer, offset, bytes}, access};
        }), py::arg("buffer"), py::arg("access"), py::arg("offset") = 0,
            py::arg("size") = py::none(), py::keep_alive<1, 2>());
    py::class_<PassTiming>(module, "PassTiming", HF_DOC(hotfish::PassTiming))
        .def_readonly("label", &PassTiming::label)
        .def_readonly("gpu_milliseconds", &PassTiming::gpuMilliseconds);
    py::class_<FrameProfile>(module, "FrameProfile", HF_DOC(hotfish::FrameProfile))
        .def_readonly("cpu_submit_milliseconds", &FrameProfile::cpuSubmitMilliseconds)
        .def_readonly("gpu_milliseconds", &FrameProfile::gpuMilliseconds)
        .def_readonly("passes", &FrameProfile::passes);
    py::class_<ComputeSubmission, std::shared_ptr<ComputeSubmission>>(
        module, "ComputeSubmission", HF_DOC(hotfish::ComputeSubmission))
        .def("profile", &ComputeSubmission::profile, HF_DOC(hotfish::ComputeSubmission::profile),
             py::call_guard<py::gil_scoped_release>())
        .def("ready", &ComputeSubmission::ready, HF_DOC(hotfish::ComputeSubmission::ready))
        .def("wait", &ComputeSubmission::wait, HF_DOC(hotfish::ComputeSubmission::wait),
             py::call_guard<py::gil_scoped_release>());
    borrowed_class<Pipeline> pipeline(module, "Pipeline", HF_DOC(hotfish::Pipeline));
    borrowed_class<RenderPass> renderPass(module, "RenderPass", HF_DOC(hotfish::RenderPass));
    borrowed_class<Subpass> subpass(module, "Subpass", HF_DOC(hotfish::Subpass));
    borrowed_class<DescriptorSet> descriptor(module, "DescriptorSet", HF_DOC(hotfish::DescriptorSet));
    borrowed_class<Semaphore> semaphore(module, "Semaphore", HF_DOC(hotfish::Semaphore));
    py::class_<PipelineBuilder> pipelineBuilder(module, "PipelineBuilder", HF_DOC(hotfish::PipelineBuilder));
    py::class_<DescriptorSetBuilder> descriptorBuilder(module, "DescriptorSetBuilder",
         HF_DOC(hotfish::DescriptorSetBuilder));
    py::class_<PythonDrawContext, std::shared_ptr<PythonDrawContext>> frame(module, "DrawContext",
         HF_DOC(hotfish::DrawContext));

    py::class_<InstanceCuller>(module, "InstanceCuller", HF_DOC(hotfish::InstanceCuller))
        .def(py::init<ResourceGroup&, uint32_t, uint32_t, bool>(),
             py::arg("group"), py::arg("capacity"), py::arg("instance_stride"), py::kw_only(),
             py::arg("host_visible") = false, py::keep_alive<1, 2>(), HF_DOC(hotfish::InstanceCuller::InstanceCuller))
        .def("record", [](InstanceCuller& culler, PythonDrawContext& frame, const linalg::Mat4f& clip,
                          Buffer& bounds, Buffer& instances, uint32_t count, uint32_t vertices,
                          uint32_t first, size_t boundsOffset, uint32_t boundsStride, size_t instanceOffset) {
            culler.record(frame.get(), clip, remaining(bounds, boundsOffset), remaining(instances, instanceOffset),
                          {vertices, count, first, 0}, boundsStride);
        }, py::arg("frame"), py::arg("clip_from_world"), py::arg("bounds"), py::arg("instances"),
           py::arg("instance_count"), py::arg("vertex_count"), py::kw_only(), py::arg("first_vertex") = 0,
           py::arg("bounds_offset") = 0, py::arg("bounds_stride") = 16, py::arg("instance_offset") = 0,
           HF_DOC(hotfish::InstanceCuller::record))
        .def("record_indexed", [](InstanceCuller& culler, PythonDrawContext& frame, const linalg::Mat4f& clip,
                                  Buffer& bounds, Buffer& instances, uint32_t count, uint32_t indices,
                                  uint32_t first, int32_t vertexOffset, size_t boundsOffset,
                                  uint32_t boundsStride, size_t instanceOffset) {
            culler.recordIndexed(frame.get(), clip, remaining(bounds, boundsOffset), remaining(instances, instanceOffset),
                                 {indices, count, first, vertexOffset, 0}, boundsStride);
        }, py::arg("frame"), py::arg("clip_from_world"), py::arg("bounds"), py::arg("instances"),
           py::arg("instance_count"), py::arg("index_count"), py::kw_only(), py::arg("first_index") = 0,
           py::arg("vertex_offset") = 0, py::arg("bounds_offset") = 0, py::arg("bounds_stride") = 16,
           py::arg("instance_offset") = 0, HF_DOC(hotfish::InstanceCuller::recordIndexed))
        .def_property_readonly("instances", &InstanceCuller::instances, Policy::reference_internal,
                               HF_DOC(hotfish::InstanceCuller::instances))
        .def_property_readonly("source_indices", &InstanceCuller::sourceIndices, Policy::reference_internal,
                               HF_DOC(hotfish::InstanceCuller::sourceIndices))
        .def_property_readonly("arguments", &InstanceCuller::arguments, Policy::reference_internal,
                               HF_DOC(hotfish::InstanceCuller::arguments));

    group
        .def("upload_batch", &ResourceGroup::uploadBatch, HF_DOC(hotfish::ResourceGroup::uploadBatch),
             py::keep_alive<0, 1>())
        .def("add_compute_pipeline", &ResourceGroup::addComputePipeline,
             HF_DOC(hotfish::ResourceGroup::addComputePipeline), py::arg("shader"), py::arg("binding_count"),
             py::arg("push_constant_bytes") = 0, py::kw_only(), py::arg("storage_image_count") = 0,
             Policy::reference_internal, py::call_guard<py::gil_scoped_release>())
        .def("add_resource_group", &ResourceGroup::addResourceGroup,
             HF_DOC(hotfish::ResourceGroup::addResourceGroup), py::keep_alive<0, 1>())
        .def("add_pipeline", &ResourceGroup::addPipeline,
             HF_DOC(hotfish::ResourceGroup::addPipeline), py::keep_alive<0, 1>())
        .def("add_descriptor_set", &ResourceGroup::addDescriptorSet,
             HF_DOC(hotfish::ResourceGroup::addDescriptorSet), py::keep_alive<0, 1>())
        .def("add_render_pass", [](ResourceGroup& group, MultisampleLevel level) {
            return group.addRenderPass(level);
        },
             HF_DOC(hotfish::ResourceGroup::addRenderPass, "(int)"), py::arg("multisample_level") = MSAA_NONE, Policy::reference_internal)
        .def("add_render_pass", py::overload_cast<int>(&ResourceGroup::addRenderPass),
             HF_DOC(hotfish::ResourceGroup::addRenderPass, "(int)"), py::arg("multisample_level"),
             Policy::reference_internal)
        .def("add_render_pass", py::overload_cast<Image*>(&ResourceGroup::addRenderPass),
             HF_DOC(hotfish::ResourceGroup::addRenderPass, "(Image*)"), py::arg("target").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("add_render_pass", py::overload_cast<Image*, MultisampleLevel>(&ResourceGroup::addRenderPass),
             HF_DOC(hotfish::ResourceGroup::addRenderPass, "(Image*,MultisampleLevel)"),
             py::arg("target").none(false), py::arg("multisample_level"),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("allocate_image", &ResourceGroup::allocateImage, HF_DOC(hotfish::ResourceGroup::allocateImage),
             py::arg("width"), py::arg("height"), py::arg("format") = ImageFormat::RGBA32,
             py::arg("cubemap") = false, py::kw_only(), py::arg("storage") = false,
             Policy::reference_internal, py::call_guard<py::gil_scoped_release>())
        .def("allocate_buffer", [](ResourceGroup& group, std::size_t size, BufferUsageFlag usage) {
            py::gil_scoped_release release;
            return group.allocateBuffer(size, usage);
        },
             HF_DOC(hotfish::ResourceGroup::allocateBuffer), py::arg("size"), py::arg("usage"), Policy::reference_internal)
        .def("allocate_buffer", [](ResourceGroup& group, std::size_t size, bool shared) {
            auto usage = BufferUsage{};
            py::gil_scoped_release release;
            return group.allocateBuffer(size, shared ? usage | BufferUsageFlag::Shared : usage);
        },
             HF_DOC(hotfish::ResourceGroup::allocateBuffer), py::arg("size"), py::arg("shared") = false, Policy::reference_internal)
        .def("load_image_from_file", loadImageFile,
             HF_DOC(hotfish::ResourceGroup::loadImageFromFile), py::arg("filename"), Policy::reference_internal)
        .def("load_image", [](ResourceGroup& group, streambuf& buffer) {
            streambuf::istream stream(buffer);
            return group.loadImage(stream);
        },
             HF_DOC(hotfish::ResourceGroup::loadImage, "(std::istream&)"), py::arg("file_like"), Policy::reference_internal)
        .def("load_image", [](ResourceGroup& group, py::object source) {
            if (py::isinstance<py::str>(source) || py::hasattr(source, "__fspath__"))
                return loadImageFile(group, source.cast<std::filesystem::path>());
            auto input = py::hasattr(source, "read") ? source.attr("read")() : source;
            auto bytes = objectBytes(input);
            py::gil_scoped_release release;
            return group.loadImage(bytes.data(), bytes.size());
        }, "Decode a path, a byte buffer, or a binary file-like object and upload the image.", py::arg("source"), Policy::reference_internal)
        .def("create_semaphore", &ResourceGroup::createSemaphore, HF_DOC(hotfish::ResourceGroup::createSemaphore),
             py::arg("initial_value") = 0, Policy::reference_internal)
        .def_property_readonly("parent", &ResourceGroup::parent,
             HF_DOC(hotfish::ResourceGroup::parent), Policy::reference)
        .def("window", &ResourceGroup::window, HF_DOC(hotfish::ResourceGroup::window), Policy::reference);

    py::class_<AdapterInfo>(module, "AdapterInfo", HF_DOC(hotfish::AdapterInfo))
        .def_readonly("name", &AdapterInfo::name)
        .def_readonly("uuid", &AdapterInfo::uuid)
        .def_readonly("vendor_id", &AdapterInfo::vendorId)
        .def_readonly("device_id", &AdapterInfo::deviceId)
        .def_readonly("video_encode_h264", &AdapterInfo::videoEncodeH264, HF_DOC(hotfish::AdapterInfo::videoEncodeH264))
        .def_readonly("ray_query", &AdapterInfo::rayQuery)
        .def_readonly("max_draw_indirect_count", &AdapterInfo::maxDrawIndirectCount, HF_DOC(hotfish::AdapterInfo::maxDrawIndirectCount))
        .def_readonly("draw_indirect_first_instance", &AdapterInfo::drawIndirectFirstInstance, HF_DOC(hotfish::AdapterInfo::drawIndirectFirstInstance))
        .def_readonly("draw_indirect_count", &AdapterInfo::drawIndirectCount, HF_DOC(hotfish::AdapterInfo::drawIndirectCount));

    using XYZ = std::array<float, 3>;
    auto point = [](XYZ p) { return linalg::Vec3f(p[0], p[1], p[2]); };
    py::class_<RayGeometry, std::shared_ptr<RayGeometry>>(module, "RayGeometry")
        .def(py::init<const geom::TriangleMesh&>(), py::arg("mesh"))
        .def("update", &RayGeometry::update, py::arg("mesh"))
        .def_static("sphere", [point](XYZ center, float radius) {
            return RayGeometry::sphere(point(center), radius);
        }, py::arg("center"), py::arg("radius"))
        .def_static("box", [point](XYZ lo, XYZ hi) { return RayGeometry::box(point(lo), point(hi)); },
                    py::arg("lower"), py::arg("upper"))
        .def_static("procedural", [point](XYZ lo, XYZ hi, std::string body) {
            return RayGeometry::procedural(point(lo), point(hi), std::move(body));
        }, py::arg("lower"), py::arg("upper"), py::arg("intersection"));
    py::class_<RayScene, std::shared_ptr<RayScene>>(module, "RayScene")
        .def("add_instance", &RayScene::addInstance, py::arg("geometry"),
             py::arg("transform") = linalg::Mat4f::I(), py::arg("material") = 0, py::arg("mask") = 255)
        .def("set_transform", &RayScene::setTransform, py::arg("instance"), py::arg("transform"))
        .def("build", &RayScene::build)
        .def_property_readonly("native", &RayScene::native)
        .def_property_readonly("buffer", &RayScene::buffer, Policy::reference_internal)
        .def("glsl", &RayScene::glsl, py::arg("set") = 0, py::arg("binding") = 0);
    group
        .def("ray_geometry", [](ResourceGroup&, const geom::TriangleMesh& mesh) {
            return std::make_shared<RayGeometry>(mesh);
        }, py::arg("mesh"))
        .def("ray_scene", [](ResourceGroup& group, bool software) {
            return std::make_shared<RayScene>(group, software);
        }, py::kw_only(), py::arg("software") = false, py::keep_alive<0, 1>());

    py::class_<UploadStats>(module, "UploadStats", HF_DOC(hotfish::UploadStats))
        .def_readonly("submissions", &UploadStats::submissions)
        .def_readonly("bytes", &UploadStats::bytes)
        .def_readonly("staging_bytes", &UploadStats::stagingBytes)
        .def_readonly("separate_queue", &UploadStats::separateQueue);

    py::class_<CudaSharingInfo>(module, "CudaSharingInfo", HF_DOC(hotfish::CudaSharingInfo))
        .def_readonly("device_index", &CudaSharingInfo::deviceIndex)
        .def_readonly("unavailable_reason", &CudaSharingInfo::unavailableReason);

    device
        .def(py::init(py::overload_cast<bool, bool, std::string_view>(&Device::create)),
             HF_DOC(hotfish::Device::create, "(bool,bool,std::string_view)"),
             py::arg("validation") = false, py::kw_only(), py::arg("graphics") = false, py::arg("adapter") = "")
        .def_static("adapters", &Device::adapters, HF_DOC(hotfish::Device::adapters))
        .def_property_readonly("upload_stats", &Device::uploadStats, HF_DOC(hotfish::Device::uploadStats))
        .def_property_readonly("adapter", &Device::adapter, HF_DOC(hotfish::Device::adapter))
        .def_property_readonly("cuda_sharing", &Device::cudaSharing, HF_DOC(hotfish::Device::cudaSharing))
        .def("draw_context", [](py::object self) {
            return std::make_shared<PythonDrawContext>(std::move(self));
        }, HF_DOC(hotfish::Device::drawContext))
        .def("frame_slot_count", &Device::frameSlotCount, HF_DOC(hotfish::Device::frameSlotCount))
        .def("wait_idle", &Device::waitIdle, HF_DOC(hotfish::Device::waitIdle))
        .def("dispatch", [](Device& device, ComputePipeline& pipeline, const std::vector<ComputeBinding>& bindings,
                            std::array<uint32_t, 3> groups, py::object constants) {
            auto bytes = objectBytes(constants);
            device.dispatch({&pipeline, bindings, std::as_bytes(std::span(bytes)), groups});
        }, HF_DOC(hotfish::Device::dispatch), py::arg("pipeline"), py::arg("bindings"),
           py::arg("groups") = std::array<uint32_t, 3>{1, 1, 1}, py::arg("push_constants") = py::bytes())
        .def("submit_compute", [](Device& device, ComputePipeline& pipeline, const std::vector<ComputeBinding>& bindings,
                                   std::array<uint32_t, 3> groups, py::object constants) {
            auto bytes = objectBytes(constants);
            const ComputeDispatch command{&pipeline, bindings, std::as_bytes(std::span(bytes)), groups};
            return device.submitCompute({&command, 1});
        }, HF_DOC(hotfish::Device::submitCompute), py::arg("pipeline"), py::arg("bindings"),
           py::arg("groups") = std::array<uint32_t, 3>{1, 1, 1}, py::arg("push_constants") = py::bytes(),
           py::keep_alive<0, 1>());

    py::enum_<VideoEncoder>(module, "VideoEncoder", HF_DOC(hotfish::VideoEncoder))
        .value("AUTO", VideoEncoder::automatic)
        .value("VULKAN", VideoEncoder::vulkan)
        .value("SOFTWARE", VideoEncoder::software);
    py::enum_<VideoTiming>(module, "VideoTiming", HF_DOC(hotfish::VideoTiming))
        .value("FIXED", VideoTiming::fixed)
        .value("REALTIME", VideoTiming::realtime);
    py::class_<VideoRecorder>(module, "VideoRecorder", HF_DOC(hotfish::VideoRecorder))
        .def(py::init([](Device& device, const std::filesystem::path& path, uint32_t fps, uint32_t bitrate,
                         VideoEncoder encoder, VideoTiming timing) {
            return std::make_unique<VideoRecorder>(device, path, VideoSettings{fps, bitrate, encoder, timing});
        }), py::arg("device"), py::arg("path"), py::kw_only(), py::arg("fps") = 60,
            py::arg("bitrate") = 12000000, py::arg("encoder") = VideoEncoder::automatic,
            py::arg("timing") = VideoTiming::fixed, py::keep_alive<1, 2>())
        .def("__enter__", [](VideoRecorder& self) -> VideoRecorder& { return self; }, py::return_value_policy::reference_internal)
        .def("__exit__", [](VideoRecorder& self, py::object, py::object, py::object) {
            py::gil_scoped_release release;
            self.close();
        })
        .def("close", &VideoRecorder::close, HF_DOC(hotfish::VideoRecorder::close), py::call_guard<py::gil_scoped_release>())
        .def("capture", [](VideoRecorder& self, PythonDrawContext& frame, Image& image) {
            self.capture(frame.get(), image);
        }, py::arg("frame"), py::arg("image"), HF_DOC(hotfish::VideoRecorder::capture))
        .def_property_readonly("encoder", &VideoRecorder::encoder, HF_DOC(hotfish::VideoRecorder::encoder))
        .def_property_readonly("fallback_reason", &VideoRecorder::fallbackReason, HF_DOC(hotfish::VideoRecorder::fallbackReason))
        .def_property_readonly("frame_count", &VideoRecorder::frameCount, HF_DOC(hotfish::VideoRecorder::frameCount));

    window
        .def("record_video", [](Window& self, const std::filesystem::path& path, uint32_t fps, uint32_t bitrate,
                                VideoEncoder encoder, VideoTiming timing) {
            return self.recordVideo(path, {fps, bitrate, encoder, timing});
        }, py::arg("path"), py::kw_only(), py::arg("fps") = 60, py::arg("bitrate") = 12000000,
           py::arg("encoder") = VideoEncoder::automatic, py::arg("timing") = VideoTiming::fixed,
           py::keep_alive<0, 1>(), HF_DOC(hotfish::Window::recordVideo))
        .def(py::init(py::overload_cast<WindowCreateFlags, std::string_view, int, int,
                                       std::string_view, std::string_view>(&Window::create)),
             HF_DOC(hotfish::Window::create, "(WindowCreateFlags,std::string_view,int,int,std::string_view,std::string_view)"),
             py::arg("flags") = defaultWindowStyle, py::arg("title") = "hotfish python demo",
             py::arg("width") = 800, py::arg("height") = 600, py::kw_only(),
             py::arg("adapter") = "", py::arg("app_id") = "")
        .def("close", &Window::close, HF_DOC(hotfish::Window::close))
        .def("set_icon", &Window::setIcon, py::arg("path") = py::none(), HF_DOC(hotfish::Window::setIcon))
        .def("should_close", &Window::shouldClose, HF_DOC(hotfish::Window::shouldClose))
        .def("poll_events", &Window::pollEvents, HF_DOC(hotfish::Window::pollEvents))
        .def("wait_idle", &Window::waitIdle, HF_DOC(hotfish::Window::waitIdle))
        .def("draw_context", [](py::object self) {
            return std::make_shared<PythonDrawContext>(std::move(self));
        }, HF_DOC(hotfish::Window::drawContext))
        .def("max_multisample_level", &Window::maxMultisampleLevel, HF_DOC(hotfish::Window::maxMultisampleLevel))
        .def("swapchain_size", &Window::swapchainSize, HF_DOC(hotfish::Window::swapchainSize))
        .def("frame_slot_count", &Window::frameSlotCount, HF_DOC(hotfish::Window::frameSlotCount))
        .def("resize", &Window::resize, py::arg("width"), py::arg("height"))
        .def("minimize", &Window::minimize)
        .def("restore", &Window::restore)
        .def("window_size", &Window::windowSize, HF_DOC(hotfish::Window::windowSize))
        .def_property_readonly("size", &Window::windowSize, HF_DOC(hotfish::Window::windowSize))
        .def("mouse_position", &Window::mousePosition, HF_DOC(hotfish::Window::mousePosition))
        .def("mouse_buttons", &Window::mouseButtons, HF_DOC(hotfish::Window::mouseButtons))
        .def("keyboard_modifiers", &Window::keyboardModifiers, HF_DOC(hotfish::Window::keyboardModifiers))
        .def("delta_scroll", &Window::deltaScroll, HF_DOC(hotfish::Window::deltaScroll))
        .def("begin_file_drag", [](Window& window, const std::vector<std::filesystem::path>& paths) {
            return window.beginFileDrag(paths);
        }, py::arg("paths"), HF_DOC(hotfish::Window::beginFileDrag), py::call_guard<py::gil_scoped_release>())
        .def("pointer_events", [](const Window& self) {
            auto events = self.pointerEvents();
            return std::vector<PointerEvent>(events.begin(), events.end());
        }, HF_DOC(hotfish::Window::pointerEvents))
        .def("input_events", [](const Window& self) {
            auto events = self.inputEvents();
            return std::vector<WindowInputEvent>(events.begin(), events.end());
        }, HF_DOC(hotfish::Window::inputEvents))
        .def("clipboard_text", &Window::clipboardText, HF_DOC(hotfish::Window::clipboardText))
        .def("set_clipboard_text", &Window::setClipboardText, HF_DOC(hotfish::Window::setClipboardText), py::arg("text"))
        .def("raw_mouse_motion", &Window::rawMouseMotion,
             HF_DOC(hotfish::Window::rawMouseMotion), py::arg("on") = true)
        .def("cursor_mode", py::overload_cast<>(&Window::cursorMode), HF_DOC(hotfish::Window::cursorMode, "()"))
        .def("cursor_mode", py::overload_cast<CursorMode>(&Window::cursorMode),
             HF_DOC(hotfish::Window::cursorMode, "(CursorMode)"));

    renderPass
        .def("add_subpass", &RenderPass::addSubpass,
             HF_DOC(hotfish::RenderPass::addSubpass), Policy::reference_internal)
        .def("get_subpass", &RenderPass::getSubpass,
             HF_DOC(hotfish::RenderPass::getSubpass), py::arg("index"), Policy::reference_internal)
        .def("subpass_count", &RenderPass::subpassCount, HF_DOC(hotfish::RenderPass::subpassCount))
        .def("sample_count", &RenderPass::sampleCount, HF_DOC(hotfish::RenderPass::sampleCount))
        .def("finalized", &RenderPass::finalized, HF_DOC(hotfish::RenderPass::finalized))
        .def("finalize", &RenderPass::finalize, HF_DOC(hotfish::RenderPass::finalize));
    subpass
        .def_readwrite("profile_label", &Subpass::profileLabel, "Name of this subpass in frame timings.")
        .def("render_pass", &Subpass::renderPass, HF_DOC(hotfish::Subpass::renderPass), Policy::reference)
        .def("index", &Subpass::index, HF_DOC(hotfish::Subpass::index))
        .def("clear_color", &Subpass::clearColor, HF_DOC(hotfish::Subpass::clearColor), py::arg("color"))
        .def("color_format", &Subpass::colorFormat, HF_DOC(hotfish::Subpass::colorFormat), py::arg("format"))
        .def("wait_for", &Subpass::waitFor, HF_DOC(hotfish::Subpass::waitFor), py::arg("predecessor").none(false))
        .def("stage_dependency", &Subpass::stageDependency,
             HF_DOC(hotfish::Subpass::stageDependency), py::arg("stage"),
             py::arg("predecessor").none(false), py::arg("output"));
    pipeline.def("render_pass", &Pipeline::renderPass,
         HF_DOC(hotfish::Pipeline::renderPass), Policy::reference_internal);

    pipelineBuilder
        .def("depth_test", &PipelineBuilder::depthTest,
             HF_DOC(hotfish::PipelineBuilder::depthTest), py::arg("enabled"))
        .def("depth_write", &PipelineBuilder::depthWrite,
             HF_DOC(hotfish::PipelineBuilder::depthWrite), py::arg("enabled"))
        .def("backface_cull", &PipelineBuilder::backfaceCull,
             HF_DOC(hotfish::PipelineBuilder::backfaceCull), py::arg("enabled"), py::arg("clockwise") = false)
        .def("color_blend", [](PipelineBuilder& builder, BlendOp::Value colorOp,
                              BlendFactor::Value colorSrc, BlendFactor::Value colorDst,
                              BlendOp::Value alphaOp, BlendFactor::Value alphaSrc, BlendFactor::Value alphaDst) {
            builder.colorBlend(colorOp, colorSrc, colorDst, alphaOp, alphaSrc, alphaDst);
        },
             HF_DOC(hotfish::PipelineBuilder::colorBlend), py::arg("color_op") = BlendOp::add, py::arg("color_src_factor") = BlendFactor::sourceAlpha,
           py::arg("color_dst_factor") = BlendFactor::oneMinusSourceAlpha, py::arg("alpha_op") = BlendOp::add,
           py::arg("alpha_src_factor") = BlendFactor::one, py::arg("alpha_dst_factor") = BlendFactor::zero)
        .def("vertex_shader", py::overload_cast<std::string_view>(&PipelineBuilder::vertexShader),
             HF_DOC(hotfish::PipelineBuilder::vertexShader, "(std::string_view)"))
        .def("vertex_shader", py::overload_cast<const Shader&>(&PipelineBuilder::vertexShader),
             HF_DOC(hotfish::PipelineBuilder::vertexShader, "(const Shader&)"))
        .def("fragment_shader", py::overload_cast<std::string_view>(&PipelineBuilder::fragmentShader),
             HF_DOC(hotfish::PipelineBuilder::fragmentShader, "(std::string_view)"))
        .def("fragment_shader", py::overload_cast<const Shader&>(&PipelineBuilder::fragmentShader),
             HF_DOC(hotfish::PipelineBuilder::fragmentShader, "(const Shader&)"))
        .def("topology", &PipelineBuilder::topology, HF_DOC(hotfish::PipelineBuilder::topology))
        .def("add_vertex_binding", [](PipelineBuilder& builder, int stride,
                                     const std::vector<VertexLayout>& attributes, VertexInputRate rate) {
            return builder.addVertexBinding(stride, attributes.size(), attributes.data(), rate);
        },
             HF_DOC(hotfish::PipelineBuilder::addVertexBinding, "(int,int,const VertexLayout*,VertexInputRate)"),
             py::arg("stride"), py::arg("attributes"), py::arg("rate") = VertexInputRate::vertex)
        .def("add_vertex_binding", [](PipelineBuilder& builder, int loc, DType type,
                                     const std::vector<std::size_t>& sizes, VertexInputRate rate) {
            return builder.addVertexBinding(loc, type, sizes.size(), sizes.data(), rate);
        },
             HF_DOC(hotfish::PipelineBuilder::addVertexBinding, "(int,DType,int,const std::size_t*,VertexInputRate)"),
             py::arg("location"), py::arg("dtype"), py::arg("sizes"), py::arg("rate") = VertexInputRate::vertex)
        .def("add_descriptor_set", &PipelineBuilder::addDescriptorSet,
             HF_DOC(hotfish::PipelineBuilder::addDescriptorSet), py::arg("descriptor_set").none(false))
        .def("add_push_constants", [](PipelineBuilder& builder, std::size_t size) {
            return builder.addPushConstants(size);
        },
             HF_DOC(hotfish::PipelineBuilder::addPushConstants, "(size_t)"),
             py::arg("size"))
        .def("add_push_constants", [](PipelineBuilder& builder, py::object data) {
            return builder.addPushConstants(objectBytes(data).size());
        }, HF_DOC(hotfish::PipelineBuilder::addPushConstants, "(size_t)"), py::arg("data"))
        .def("attach", py::overload_cast<Window*>(&PipelineBuilder::attach),
             HF_DOC(hotfish::PipelineBuilder::attach, "(Window*)"), py::arg("window").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("attach", py::overload_cast<RenderPass*>(&PipelineBuilder::attach),
             HF_DOC(hotfish::PipelineBuilder::attach, "(RenderPass*)"), py::arg("render_pass").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>())
        .def("attach", py::overload_cast<Subpass*>(&PipelineBuilder::attach),
             HF_DOC(hotfish::PipelineBuilder::attach, "(Subpass*)"), py::arg("subpass").none(false),
             Policy::reference_internal, py::keep_alive<0, 2>());

    descriptorBuilder
        .def("add_uniform", [](DescriptorSetBuilder& builder, std::size_t size) {
            return builder.addUniform(size);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addUniform, "(size_t)"), py::arg("size"))
        .def("add_uniform", [](DescriptorSetBuilder& builder, Buffer& buffer, std::optional<std::size_t> size,
                               std::size_t offset) {
            if (offset > buffer.size())
                throw py::value_error("uniform offset exceeds the buffer size");
            auto count = size.value_or(buffer.size() - offset);
            checkBufferRange(buffer, offset, count);
            return builder.addUniform(&buffer, count, offset);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addUniform, "(Buffer*,size_t,size_t)"), py::arg("buffer"), py::arg("byte_count") = py::none(), py::arg("offset") = 0, py::keep_alive<1, 2>())
        .def("add_uniform", [](DescriptorSetBuilder& builder, py::object data) {
            auto bytes = objectBytes(data);
            if (bytes.empty())
                throw py::value_error("uniform data is empty");
            return builder.addUniform(bytes.size());
        }, HF_DOC(hotfish::DescriptorSetBuilder::addUniform, "(size_t)"), py::arg("data"))
        .def("add_data", [](DescriptorSetBuilder& builder, Buffer& buffer, std::size_t count, std::size_t offset) {
            checkBufferRange(buffer, offset, count);
            return builder.addData(&buffer, count, offset);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addData, "(Buffer*,size_t,size_t)"), py::arg("buffer"), py::arg("byte_count"), py::arg("offset") = 0, py::keep_alive<1, 2>())
        .def("add_per_frame_data", [](DescriptorSetBuilder& builder, std::size_t count, BufferUsageFlag usage) {
            return builder.addPerFrameData(count, usage);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addPerFrameData), py::arg("byte_count"), py::arg("usage") = BufferUsageFlag::Storage)
        .def("add_dynamic_buffer", [](DescriptorSetBuilder& builder, Buffer& buffer, std::size_t count) {
            checkBufferRange(buffer, 0, count);
            return builder.addDynamicBuffer(&buffer, count);
        },
             HF_DOC(hotfish::DescriptorSetBuilder::addDynamicBuffer), py::arg("buffer"), py::arg("byte_count"), py::keep_alive<1, 2>())
        .def("add_texture", &DescriptorSetBuilder::addTexture,
             HF_DOC(hotfish::DescriptorSetBuilder::addTexture), py::arg("image").none(false), py::keep_alive<1, 2>())
        .def("add_texture_array", [](py::object self, py::iterable images) {
            auto references = py::tuple(images);
            auto textures = references.cast<std::vector<Image*>>();
            if (textures.empty() || std::ranges::find(textures, nullptr) != textures.end())
                throw py::value_error("expected one or more images");
            auto result = self.cast<DescriptorSetBuilder&>().addTextureArray(textures);
            py::detail::keep_alive_impl(self, references);
            return result;
        }, HF_DOC(hotfish::DescriptorSetBuilder::addTextureArray, "(const std::vector<Image*>&)"), py::arg("images"))
        .def("add_input_attachment", &DescriptorSetBuilder::addInputAttachment,
             HF_DOC(hotfish::DescriptorSetBuilder::addInputAttachment),
             py::arg("type"), py::arg("index") = 0)
        .def("create", &DescriptorSetBuilder::create,
             HF_DOC(hotfish::DescriptorSetBuilder::create), Policy::reference_internal);

    descriptor
        .def("set_uniform", [](DescriptorSet& set, PythonDrawContext& frame, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            set.setUniform(&frame.get(), binding, data.data(), data.size());
        },
             HF_DOC(hotfish::DescriptorSet::setUniform, "(DrawContext*,binding_t,const char*,size_t)"), py::arg("drawing_context"), py::arg("binding"), py::arg("data"))
        .def("set_offset", [](DescriptorSet& set, PythonDrawContext& frame, dynamic_binding_t binding,
                              std::size_t offset) {
            set.setOffset(&frame.get(), binding, offset);
        },
             HF_DOC(hotfish::DescriptorSet::setOffset), py::arg("drawing_context"), py::arg("binding"), py::arg("offset"));
    image.def_property_readonly("mip_levels", &Image::mipLevels)
        .def_property_readonly("width", &Image::width, HF_DOC(hotfish::Image::width))
        .def_property_readonly("height", &Image::height, HF_DOC(hotfish::Image::height))
        .def_property_readonly("depth", &Image::depth, HF_DOC(hotfish::Image::depth));
    buffer
        .def_property_readonly("size", &Buffer::size, HF_DOC(hotfish::Buffer::size))
        .def("get_data", [](Buffer& buffer, std::size_t offset, std::optional<std::size_t> size) {
            checkBufferRange(buffer, offset, 0);
            auto count = size.value_or(buffer.size() - offset);
            checkBufferRange(buffer, offset, count);
            std::string bytes(count, '\0');
            buffer.getData(offset, bytes.data(), bytes.size());
            return py::bytes(bytes);
        }, HF_DOC(hotfish::Buffer::getData), py::arg("offset") = 0, py::arg("size") = py::none())
        .def("set_data", [](Buffer& buffer, std::size_t offset, DataStream& stream) {
            auto length = stream.bytesRemaining();
            checkBufferRange(buffer, offset, length);
            py::gil_scoped_release release;
            return length ? buffer.setData(offset, &stream) : 0;
        }, HF_DOC(hotfish::Buffer::setData, "(size_t,DataStream*)"), py::arg("offset"), py::arg("data"))
        .def("set_data", [](Buffer& buffer, std::size_t offset, py::object input) {
            auto data = objectBytes(input);
            checkBufferRange(buffer, offset, data.size());
            py::gil_scoped_release release;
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
        .def("enable_profiling", [](PythonDrawContext& frame) { return frame.get().enableProfiling(); },
             HF_DOC(hotfish::DrawContext::enableProfiling))
        .def("dispatch", [](PythonDrawContext& frame, ComputePipeline& pipeline,
                             const std::vector<ComputeBinding>& bindings,
                             std::array<uint32_t, 3> groups, py::object constants) {
            auto bytes = objectBytes(constants);
            frame.get().dispatch({&pipeline, bindings, std::as_bytes(std::span(bytes)), groups});
        }, HF_DOC(hotfish::DrawContext::dispatch), py::arg("pipeline"), py::arg("bindings"),
           py::arg("groups") = std::array<uint32_t, 3>{1, 1, 1}, py::arg("push_constants") = py::bytes())
        .def("render_pass", [](PythonDrawContext& frame, RenderPass& pass) { frame.get().renderPass(&pass); },
             HF_DOC(hotfish::DrawContext::renderPass, "(RenderPass*)"), py::arg("render_pass"))
        .def("render_pass", [](PythonDrawContext& frame, RenderPass& pass, CubeFace face) {
            frame.get().renderPass(&pass, face);
        }, HF_DOC(hotfish::DrawContext::renderPass, "(RenderPass*,CubeFace)"), py::arg("render_pass"), py::arg("face"))
        .def("pipeline", [](PythonDrawContext& frame, Pipeline& pipeline) { frame.get().pipeline(&pipeline); },
             HF_DOC(hotfish::DrawContext::pipeline))
        .def("descriptor_set", [](PythonDrawContext& frame, set_t slot, DescriptorSet& set) {
            frame.get().descriptorSet(slot, &set);
        }, HF_DOC(hotfish::DrawContext::descriptorSet), py::arg("set"), py::arg("descriptor_set"))
        .def("set_uniform", [](PythonDrawContext& frame, DescriptorSet& set, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            set.setUniform(&frame.get(), binding, data.data(), data.size());
        },
             HF_DOC(hotfish::DescriptorSet::setUniform, "(DrawContext*,binding_t,const char*,size_t)"), py::arg("descriptor_set"), py::arg("binding"), py::arg("uniform"))
        .def("set_per_frame_data", [](PythonDrawContext& frame, DescriptorSet& set, binding_t binding, py::object input) {
            auto data = objectBytes(input);
            frame.get().setPerFrameData(&set, binding, data.data(), data.size());
        },
             HF_DOC(hotfish::DescriptorSet::setPerFrameData), py::arg("descriptor_set"), py::arg("binding"), py::arg("data"))
        .def("vertex_buffer", [](PythonDrawContext& frame, binding_t binding, Buffer& buffer, std::size_t offset) {
            checkBufferRange(buffer, offset, 1);
            frame.get().vertexBuffer(binding, &buffer, offset);
        },
             HF_DOC(hotfish::DrawContext::vertexBuffer, "(binding_t,Buffer*,size_t)"), py::arg("binding"), py::arg("buffer"), py::arg("offset") = 0)
        .def("vertex_buffer", [](PythonDrawContext& frame, Buffer& buffer, std::size_t offset) {
            checkBufferRange(buffer, offset, 1);
            frame.get().vertexBuffer(0, &buffer, offset);
        }, "Bind a vertex buffer at binding zero, starting at the given byte offset.", py::arg("buffer"), py::arg("offset") = 0)
        .def("index_buffer", [](PythonDrawContext& frame, Buffer& buffer, std::size_t offset, DType type) {
            checkBufferRange(buffer, offset, dtype_size(type));
            frame.get().indexBuffer(&buffer, offset, type);
        },
             HF_DOC(hotfish::DrawContext::indexBuffer, "(Buffer*,size_t,DType)"), py::arg("buffer"), py::arg("offset") = 0, py::arg("dtype") = DType::uint32)
        .def("push_constants", [](PythonDrawContext& frame, py::object input, std::size_t offset) {
            auto data = objectBytes(input);
            frame.get().pushConstants(data.data(), data.size(), offset);
        },
             HF_DOC(hotfish::DrawContext::pushConstants, "(const char*,size_t,size_t)"), py::arg("data"), py::arg("offset") = 0)
        .def("primitive_topology", [](PythonDrawContext& frame, PrimitiveTopology topology) {
            frame.get().primitiveTopology(topology);
        }, HF_DOC(hotfish::DrawContext::primitiveTopology))
        .def("draw_vertices", [](PythonDrawContext& frame, uint32_t count, uint32_t instances,
                                uint32_t first, uint32_t firstInstance) {
            frame.get().drawVertices(count, instances, first, firstInstance);
        }, HF_DOC(hotfish::DrawContext::drawVertices), py::arg("vertex_count"), py::arg("instance_count") = 1,
           py::arg("first_vertex") = 0, py::arg("first_instance") = 0)
        .def("draw_indices", [](PythonDrawContext& frame, uint32_t count, uint32_t instances,
                               uint32_t first, int32_t vertexOffset, uint32_t firstInstance) {
            frame.get().drawIndices(count, instances, first, vertexOffset, firstInstance);
        }, HF_DOC(hotfish::DrawContext::drawIndices), py::arg("index_count"), py::arg("instance_count") = 1,
           py::arg("first_index") = 0, py::arg("vertex_offset") = 0, py::arg("first_instance") = 0)
        .def("draw_vertices_indirect", &drawIndirect<&DrawContext::drawVerticesIndirect>,
             HF_DOC(hotfish::DrawContext::drawVerticesIndirect), py::arg("arguments"), py::arg("draw_count") = 1,
             py::kw_only(), py::arg("offset") = 0, py::arg("stride") = sizeof(DrawIndirectCommand),
             py::arg("count_buffer") = nullptr, py::arg("count_offset") = 0)
        .def("draw_indices_indirect", &drawIndirect<&DrawContext::drawIndicesIndirect>,
             HF_DOC(hotfish::DrawContext::drawIndicesIndirect), py::arg("arguments"), py::arg("draw_count") = 1,
             py::kw_only(), py::arg("offset") = 0, py::arg("stride") = sizeof(DrawIndexedIndirectCommand),
             py::arg("count_buffer") = nullptr, py::arg("count_offset") = 0)
        .def("framebuffer_size", [](const PythonDrawContext& frame) { return frame.get().framebufferSize(); },
             HF_DOC(hotfish::DrawContext::framebufferSize))
        .def("render_target_size", [](const PythonDrawContext& frame, const RenderPass& pass) {
            return frame.get().renderTargetSize(pass);
        }, HF_DOC(hotfish::DrawContext::renderTargetSize), py::arg("render_pass"))
        .def("frame_slot", [](const PythonDrawContext& frame) { return frame.get().frameSlot(); },
             HF_DOC(hotfish::DrawContext::frameSlot))
        .def("swapchain_index", [](const PythonDrawContext& frame) { return frame.get().swapchainIndex(); },
             HF_DOC(hotfish::DrawContext::swapchainIndex))
        .def("wait", [](PythonDrawContext& frame, Semaphore& semaphore, uint64_t value) {
            frame.get().wait(&semaphore, value);
        }, HF_DOC(hotfish::DrawContext::wait))
        .def("signal", [](PythonDrawContext& frame, Semaphore& semaphore, uint64_t value) {
            frame.get().signal(&semaphore, value);
        }, HF_DOC(hotfish::DrawContext::signal))
        .def("present", &PythonDrawContext::present, HF_DOC(hotfish::DrawContext::present))
        .def("submit", &PythonDrawContext::submit, HF_DOC(hotfish::DrawContext::submit), py::keep_alive<0, 1>());

    py::class_<PythonDrawScope>(module, "DrawScope", "Submit the active frame on leaving the context manager.")
        .def(py::init<py::object>(), py::arg("device"))
        .def("__enter__", &PythonDrawScope::enter)
        .def("__exit__", &PythonDrawScope::exit);
}

} // namespace hotfish::python
