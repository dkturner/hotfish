// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/tensor.hpp>

#include <algorithm>
#include <bit>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace hotfish::tensor {
namespace {

constexpr uint32_t workgroupSize = 64;
constexpr uint32_t maxRank = 8;

uint32_t elements(const Shape& shape) {
    if (shape.size() > maxRank)
        throw std::invalid_argument("tensor rank exceeds eight");
    uint64_t count = 1;
    for (auto extent : shape) {
        count *= extent;
        if (!extent || count > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("tensor extents must be positive with a 32-bit element count");
    }
    return static_cast<uint32_t>(count);
}

Shape packedStrides(const Shape& shape) {
    Shape strides(shape.size());
    uint32_t stride = 1;
    for (size_t i = shape.size(); i != 0;) {
        --i;
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

size_t tensorElementBytes(DType dtype) {
    if (dtype != DType::float32 && dtype != DType::uint32)
        throw std::invalid_argument("tensor storage supports float32 and uint32");
    return dtype_size(dtype);
}

size_t viewBytes(const Shape& shape, const Shape& strides, size_t elementBytes) {
    uint64_t count = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        uint64_t advance = uint64_t(shape[i] - 1) * strides[i];
        if (advance > std::numeric_limits<uint32_t>::max() - count)
            throw std::invalid_argument("tensor strides exceed the 32-bit address range");
        count += advance;
    }
    if (count > std::numeric_limits<size_t>::max() / elementBytes)
        throw std::invalid_argument("tensor storage exceeds the host address range");
    return static_cast<size_t>(count) * elementBytes;
}

Shape broadcast(const Shape& a, const Shape& b) {
    Shape result(std::max(a.size(), b.size()), 1);
    for (const auto* shape : {&a, &b}) {
        auto offset = result.size() - shape->size();
        for (size_t i = 0; i < shape->size(); ++i) {
            auto extent = (*shape)[i];
            auto& current = result[i + offset];
            if (current != 1 && extent != 1 && current != extent)
                throw std::invalid_argument("tensor shapes cannot broadcast");
            current = std::max(current, extent);
        }
    }
    elements(result);
    return result;
}

bool overlaps(BufferRegion a, BufferRegion b) {
    return a.buffer == b.buffer && a.byteOffset < b.byteOffset + b.byteSize &&
           b.byteOffset < a.byteOffset + a.byteSize;
}

void requireFrameBindings(std::span<const Argument> inputs, std::span<const TensorView> outputs,
                          const DrawContext* frame = nullptr) {
    for (const auto& input : inputs)
        if (const auto* view = std::get_if<TensorView>(&input))
            view->requireFrame(frame);
    for (const auto& view : outputs)
        view.requireFrame(frame);
}

} // namespace

TensorView::TensorView(BufferRegion region, Shape shape, Shape strides, DType dtype)
    : dimensions(std::move(shape)), elementStrides(std::move(strides)), storage(region), type(dtype) {
    auto elementBytes = tensorElementBytes(dtype);
    elements(dimensions);
    if (elementStrides.empty())
        elementStrides = packedStrides(dimensions);
    if (elementStrides.size() != dimensions.size())
        throw std::invalid_argument("tensor view needs one stride per axis");
    auto bytes = viewBytes(dimensions, elementStrides, elementBytes);
    if (!region.buffer || region.byteOffset % elementBytes ||
        region.byteOffset > region.buffer->size() ||
        region.byteSize > region.buffer->size() - region.byteOffset || bytes > region.byteSize)
        throw std::invalid_argument("tensor view exceeds its buffer region or has an unaligned offset");
    storage.byteSize = bytes;
}

TensorView TensorView::forFrame(DrawContext& frame, BufferRegion region, Shape shape) {
    if (!frame.isActive())
        throw std::logic_error("a frame-local tensor view requires an active frame");
    TensorView view(region, std::move(shape));
    view.ownerFrame = &frame;
    view.frameTime = frame.timestamp();
    return view;
}

bool TensorView::isPacked() const {
    return elementStrides == packedStrides(dimensions);
}

void TensorView::requireFrame(const DrawContext* frame) const {
    if (ownerFrame && (ownerFrame != frame || !frame->isActive() || frameTime != frame->timestamp()))
        throw std::invalid_argument("a frame-local tensor view can only be used in its originating frame");
}

Tensor::Tensor(ResourceGroup& owner, Shape shape, BufferUsage usage, DType dtype)
    : resources(owner.addResourceGroup()), values([&] {
        elements(shape);
        auto bytes = viewBytes(shape, packedStrides(shape), tensorElementBytes(dtype));
        return TensorView({resources->allocateBuffer(bytes, uint32_t(usage) | uint32_t(BufferUsageFlag::Storage)),
                           0, bytes}, std::move(shape), {}, dtype);
    }()) {}

static IBuffer& externalBuffer(const TensorView& values) {
    auto* buffer = dynamic_cast<IBuffer*>(values.region().buffer);
    if (!buffer)
        throw std::invalid_argument("external tensor access requires a Vulkan buffer");
    return *buffer;
}

Tensor::ExternalMemory Tensor::beginExternalAccess() {
    auto data = externalBuffer(values).beginExternalAccess(std::nullopt);
    return {data.data, data.cudaDevice};
}

Tensor::ExternalMemory Tensor::beginExternalAccess(std::uintptr_t cudaStream) {
    auto data = externalBuffer(values).beginExternalAccess(cudaStream);
    return {data.data, data.cudaDevice};
}

void Tensor::endExternalAccess() {
    externalBuffer(values).endExternalAccess();
}

size_t storageBufferAlignment(Device& device) {
    auto* vulkan = dynamic_cast<IVulkanDevice*>(&device);
    if (!vulkan)
        throw std::invalid_argument("tensor storage alignment requires a Vulkan device");
    return vulkan->vkDeviceProperties()->limits.minStorageBufferOffsetAlignment;
}

struct ExprNode {
    enum class Kind { input, parameter, constant, literal, binary, gather, select, insert, unsqueeze, sum, norm,
                      scatterSum, squareRoot, floor, gridIndex, materialize };

    Kind kind;
    Shape shape;
    DType type = DType::float32;
    std::string name;
    float value = 0;
    char op = 0;
    uint32_t axis = 0, index = 0;
    std::shared_ptr<const ExprNode> lhs, rhs;
    std::shared_ptr<const std::vector<uint32_t>> data;
};

namespace {

using Kind = ExprNode::Kind;

void requireFloat(DType type) {
    if (type != DType::float32)
        throw std::invalid_argument("tensor arithmetic and reductions require float32 expressions");
}

void requireIndices(DType type) {
    if (type != DType::uint32)
        throw std::invalid_argument("tensor indices must have dtype uint32");
}

Shape removeAxis(Shape shape, uint32_t axis) {
    if (axis >= shape.size())
        throw std::invalid_argument("tensor axis is out of range");
    shape.erase(shape.begin() + axis);
    return shape;
}

struct Layout {
    Shape shape;
    Shape strides;
    uint32_t size;
    explicit Layout(Shape shape) : shape(std::move(shape)), strides(packedStrides(this->shape)),
                                   size(elements(this->shape)) {}
};

std::string literal(uint32_t number) { return std::to_string(number) + "u"; }

const char* typeName(DType type) { return type == DType::uint32 ? "uint" : "float"; }

std::string coordinate(const std::string& index, const Layout& layout, size_t axis) {
    return "(" + index + " / " + literal(layout.strides[axis]) + " % " + literal(layout.shape[axis]) + ")";
}

// The input has already been checked to broadcast to the output shape.
std::string broadcastIndex(const std::string& index, const Layout& output, const Layout& input) {
    if (input.shape == output.shape)
        return index;
    const auto shift = output.shape.size() - input.shape.size();
    std::string result = "0u";
    for (size_t axis = 0; axis < input.shape.size(); ++axis)
        if (input.shape[axis] != 1)
            result += " + " + coordinate(index, output, axis + shift) + " * " + literal(input.strides[axis]);
    return "(" + result + ")";
}

uint32_t broadcastIndex(uint32_t index, const Layout& output, const Layout& input) {
    if (input.shape == output.shape)
        return index;
    const auto shift = output.shape.size() - input.shape.size();
    uint32_t result = 0;
    for (size_t axis = 0; axis < input.shape.size(); ++axis) {
        const auto outAxis = axis + shift;
        if (input.shape[axis] != 1)
            result += (index / output.strides[outAxis] % output.shape[outAxis]) * input.strides[axis];
    }
    return result;
}

// Introduce an axis at a fixed index, keeping the coordinates on the other axes.
std::string axisIndex(const std::string& index, const Layout& input, uint32_t axis, const std::string& fixed) {
    const auto stride = literal(input.strides[axis]);
    const auto band = literal(input.strides[axis] * input.shape[axis]);
    return "(" + index + " / " + stride + " * " + band + " + " + fixed + " * " + stride +
           " + " + index + " % " + stride + ")";
}

uint32_t axisIndex(uint32_t index, const Layout& input, uint32_t axis, uint32_t fixed) {
    const auto stride = input.strides[axis];
    return index / stride * (stride * input.shape[axis]) + fixed * stride + index % stride;
}

} // namespace

Expr::Expr(float constant)
    : node(std::make_shared<ExprNode>(ExprNode{.kind = Kind::constant, .value = constant})) {}

const Shape& Expr::shape() const { return node->shape; }
DType Expr::dtype() const { return node->type; }
const std::string& Expr::name() const { return node->name; }
bool Expr::isParameter() const { return node->kind == Kind::parameter; }
Expr Expr::operator[](const Expr& indices) const { return gather(*this, indices); }

Expr input(std::string name, Shape shape, DType dtype) {
    elements(shape);
    if (dtype != DType::float32 && dtype != DType::uint32)
        throw std::invalid_argument("tensor inputs support float32 and uint32");
    return Expr(std::make_shared<ExprNode>(ExprNode{
        .kind = Kind::input, .shape = std::move(shape), .type = dtype, .name = std::move(name),
    }));
}

Expr parameter(std::string name) {
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::parameter, .name = std::move(name)}));
}

Expr constant(Shape shape, std::span<const uint32_t> values) {
    if (elements(shape) != values.size())
        throw std::invalid_argument("tensor constant data must match its shape");
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::literal, .shape = std::move(shape),
        .type = DType::uint32, .data = std::make_shared<std::vector<uint32_t>>(values.begin(), values.end())}));
}

Expr constant(Shape shape, std::span<const float> values) {
    if (elements(shape) != values.size())
        throw std::invalid_argument("tensor constant data must match its shape");
    auto data = std::make_shared<std::vector<uint32_t>>();
    data->reserve(values.size());
    std::ranges::transform(values, std::back_inserter(*data), [](float x) { return std::bit_cast<uint32_t>(x); });
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::literal, .shape = std::move(shape),
        .data = std::move(data)}));
}

Expr Expr::binary(char op, const Expr& lhs, const Expr& rhs) {
    requireFloat(lhs.dtype());
    requireFloat(rhs.dtype());
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::binary,
        .shape = broadcast(lhs.shape(), rhs.shape()), .op = op, .lhs = lhs.node, .rhs = rhs.node,
    }));
}

Expr operator+(const Expr& lhs, const Expr& rhs) { return Expr::binary('+', lhs, rhs); }
Expr operator-(const Expr& lhs, const Expr& rhs) { return Expr::binary('-', lhs, rhs); }
Expr operator*(const Expr& lhs, const Expr& rhs) { return Expr::binary('*', lhs, rhs); }
Expr operator/(const Expr& lhs, const Expr& rhs) { return Expr::binary('/', lhs, rhs); }
Expr maximum(const Expr& lhs, const Expr& rhs) { return Expr::binary('m', lhs, rhs); }
Expr less(const Expr& lhs, const Expr& rhs) { return Expr::binary('<', lhs, rhs); }
Expr atan2(const Expr& y, const Expr& x) { return Expr::binary('a', y, x); }

Expr sqrt(const Expr& values) {
    requireFloat(values.dtype());
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::squareRoot, .shape = values.shape(), .lhs = values.node}));
}

Expr floor(const Expr& values) {
    requireFloat(values.dtype());
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::floor, .shape = values.shape(), .lhs = values.node}));
}

Expr grid_index(const Expr& coordinates, uint32_t width, uint32_t height) {
    requireFloat(coordinates.dtype());
    if (coordinates.shape().empty() || coordinates.shape().back() != 3 || !width || !height ||
        uint64_t(width) * height > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("grid indices need XYZ coordinates and positive 32-bit plane extents");
    auto shape = coordinates.shape();
    shape.pop_back();
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::gridIndex, .shape = std::move(shape),
        .type = DType::uint32, .axis = width, .index = height, .lhs = coordinates.node}));
}

Expr materialize(const Expr& values) {
    return Expr(std::make_shared<ExprNode>(ExprNode{
        .kind = Kind::materialize, .shape = values.shape(), .type = values.dtype(), .lhs = values.node}));
}

Expr stack(std::span<const Expr> values) {
    if (values.empty() || values.size() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("stack needs a nonempty list of expressions");
    const auto& component = values.front().shape();
    auto shape = component;
    shape.push_back(uint32_t(values.size()));
    elements(shape);
    Expr result(0.f);
    for (uint32_t i = 0; i < values.size(); ++i) {
        requireFloat(values[i].dtype());
        if (values[i].shape() != component)
            throw std::invalid_argument("stack requires matching shapes");
        auto inserted = Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::insert, .shape = shape,
                            .axis = uint32_t(component.size()), .index = i, .lhs = values[i].node}));
        result = i == 0 ? inserted : result + inserted;
    }
    return result;
}

Expr gather(const Expr& values, const Expr& indices) {
    requireIndices(indices.dtype());
    if (values.shape().empty())
        throw std::invalid_argument("gather requires values with at least one axis");
    auto shape = indices.shape();
    shape.insert(shape.end(), values.shape().begin() + 1, values.shape().end());
    elements(shape);
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::gather,
        .shape = std::move(shape), .type = values.dtype(), .lhs = values.node, .rhs = indices.node,
    }));
}

Expr select(const Expr& values, uint32_t axis, uint32_t index) {
    auto shape = removeAxis(values.shape(), axis);
    if (index >= values.shape()[axis])
        throw std::invalid_argument("tensor selection index is out of range");
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::select,
        .shape = std::move(shape), .type = values.dtype(), .axis = axis, .index = index, .lhs = values.node,
    }));
}

Expr unsqueeze(const Expr& values, uint32_t axis) {
    auto shape = values.shape();
    if (axis > shape.size())
        throw std::invalid_argument("tensor axis is out of range");
    shape.insert(shape.begin() + axis, 1);
    elements(shape);
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::unsqueeze,
        .shape = std::move(shape), .type = values.dtype(), .axis = axis, .lhs = values.node,
    }));
}

Expr sum(const Expr& values, uint32_t axis) {
    requireFloat(values.dtype());
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::sum,
        .shape = removeAxis(values.shape(), axis), .axis = axis, .lhs = values.node,
    }));
}

Expr norm(const Expr& values, uint32_t axis) {
    requireFloat(values.dtype());
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::norm,
        .shape = removeAxis(values.shape(), axis), .axis = axis, .lhs = values.node,
    }));
}

Expr scatter_sum(const Expr& indices, const Expr& values, uint32_t size) {
    requireIndices(indices.dtype());
    requireFloat(values.dtype());
    if (indices.shape().size() > values.shape().size() ||
        !std::equal(indices.shape().begin(), indices.shape().end(), values.shape().begin()))
        throw std::invalid_argument("scatter indices must match the leading shape of the values");
    Shape shape{size};
    shape.insert(shape.end(), values.shape().begin() + indices.shape().size(), values.shape().end());
    elements(shape);
    return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::scatterSum,
        .shape = std::move(shape), .lhs = indices.node, .rhs = values.node,
    }));
}

std::vector<Expr> vjp(std::span<const Expr> outputs, std::span<const Expr> wrt,
                      std::span<const Expr> cotangents) {
    if (outputs.empty() || outputs.size() != cotangents.size())
        throw std::invalid_argument("vjp requires one cotangent per output");
    for (const auto& target : wrt) {
        requireFloat(target.dtype());
        if (target.node->kind != Kind::input && target.node->kind != Kind::parameter)
            throw std::invalid_argument("vjp targets must be tensor inputs or scalar parameters");
    }

    const auto fill = [](const Shape& shape, float value) {
        return Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::constant, .shape = shape, .value = value}));
    };
    const auto unbroadcast = [](Expr value, const Shape& shape) {
        const auto extra = value.shape().size() - shape.size();
        for (size_t i = 0; i < extra; ++i)
            value = sum(value, 0);
        for (uint32_t axis = 0; axis < shape.size(); ++axis)
            if (shape[axis] == 1 && value.shape()[axis] != 1)
                value = unsqueeze(sum(value, axis), axis);
        return value;
    };

    std::vector<std::shared_ptr<const ExprNode>> order;
    std::unordered_set<const ExprNode*> visited;
    const auto visit = [&](auto&& walk, const std::shared_ptr<const ExprNode>& node) -> void {
        if (!node || node->type != DType::float32 || !visited.insert(node.get()).second)
            return;
        walk(walk, node->lhs);
        walk(walk, node->rhs);
        order.push_back(node);
    };
    std::unordered_map<const ExprNode*, Expr> adjoints;
    const auto add = [&](const std::shared_ptr<const ExprNode>& node, const Expr& value) {
        if (node->kind == Kind::constant || node->kind == Kind::literal)
            return;
        if (node->shape != value.shape())
            throw std::logic_error("tensor adjoint does not match its operand shape");
        auto [it, inserted] = adjoints.try_emplace(node.get(), value);
        if (!inserted)
            it->second = it->second + value;
    };
    for (size_t i = 0; i < outputs.size(); ++i) {
        requireFloat(outputs[i].dtype());
        requireFloat(cotangents[i].dtype());
        if (outputs[i].shape() != cotangents[i].shape())
            throw std::invalid_argument("vjp cotangents must have the exact shape of their outputs");
        visit(visit, outputs[i].node);
        add(outputs[i].node, cotangents[i]);
    }

    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const auto& node = *it;
        const auto found = adjoints.find(node.get());
        if (found == adjoints.end())
            continue;
        const Expr g = found->second;
        const Expr a(node->lhs), b(node->rhs);
        switch (node->kind) {
        case Kind::binary: {
            const auto lhs = [&](const Expr& value) { add(node->lhs, unbroadcast(value, a.shape())); };
            const auto rhs = [&](const Expr& value) { add(node->rhs, unbroadcast(value, b.shape())); };
            switch (node->op) {
            case '+': lhs(g); rhs(g); break;
            case '-': lhs(g); rhs(0.f - g); break;
            case '*': lhs(g * b); rhs(g * a); break;
            case '/': {
                const auto scaled = g / b;
                lhs(scaled);
                rhs((0.f - scaled) * Expr(node));
                break;
            }
            case 'm': {
                const auto mask = Expr::binary('<', a, b);
                lhs(g * (1.f - mask));
                rhs(g * mask);
                break;
            }
            case 'a': {
                const auto scale = g / maximum(1e-12f, a * a + b * b);
                lhs(scale * b);
                rhs(0.f - scale * a);
                break;
            }
            case '<': break; // Branch selection is locally constant.
            }
            break;
        }
        case Kind::gather:
            add(node->lhs, scatter_sum(b, g, a.shape().front()));
            break;
        case Kind::scatterSum:
            add(node->rhs, gather(g, a));
            break;
        case Kind::select:
            add(node->lhs, Expr(std::make_shared<ExprNode>(ExprNode{.kind = Kind::insert, .shape = a.shape(),
                .axis = node->axis, .index = node->index, .lhs = g.node})));
            break;
        case Kind::insert:
        case Kind::unsqueeze:
            add(node->lhs, select(g, node->axis, node->index));
            break;
        case Kind::sum:
            add(node->lhs, unsqueeze(g, node->axis) + fill(a.shape(), 0.f));
            break;
        case Kind::norm: {
            const Expr magnitude(node);
            const auto safe = magnitude + (1.f - Expr::binary('<', 0.f, magnitude));
            add(node->lhs, a * unsqueeze(g / safe, node->axis));
            break;
        }
        case Kind::squareRoot:
            add(node->lhs, 0.5f * g / maximum(1e-12f, Expr(node)));
            break;
        case Kind::materialize:
            add(node->lhs, materialize(g));
            break;
        case Kind::input:
        case Kind::parameter:
        case Kind::constant:
        case Kind::literal:
        case Kind::floor:
        case Kind::gridIndex:
            break;
        }
    }

    std::vector<Expr> gradients;
    gradients.reserve(wrt.size());
    for (const auto& target : wrt) {
        const auto found = adjoints.find(target.node.get());
        gradients.push_back(found == adjoints.end() ? fill(target.shape(), 0.f) : found->second);
    }
    return gradients;
}

Expr grad(const Expr& loss, const Expr& wrt) {
    const Expr one(1.f);
    return vjp({&loss, 1}, {&wrt, 1}, {&one, 1}).front();
}

struct Program::Impl {
    struct Input {
        Kind kind;
        Layout layout;
        DType type;
        uint32_t buffer = 0, pushOffset = 0;
    };

    struct Instruction {
        Kind kind;
        Layout layout;
        DType type;
        size_t a = 0, b = 0;
        char op;
        float value;
        uint32_t axis, index;
        size_t scratchSlot = 0;
        std::shared_ptr<const std::vector<uint32_t>> data;
    };

    struct Stage {
        struct Binding {
            size_t slot;
            DType type;
            ComputeAccess access;
        };
        std::vector<Binding> bindings;
        std::vector<uint32_t> pushWords;
        std::string source;
        ComputePipeline* pipeline = nullptr;
        std::array<uint32_t, 3> groups;
    };

    struct Invocation {
        std::vector<ComputeBinding> bindings;
        std::vector<uint32_t> constants;

        ComputeDispatch dispatch(const Stage& stage) const {
            return {stage.pipeline, bindings, std::as_bytes(std::span(constants)), stage.groups};
        }
    };

    uint32_t inputBuffers = 0, pushWords = 0;
    std::vector<Input> inputs;
    std::vector<Instruction> instructions;
    std::vector<size_t> outputs;
    std::unique_ptr<ResourceGroup> resources;
    std::vector<BufferRegion> scratch;
    std::vector<Stage> stages;

    template<class Submit>
    auto withCommands(std::span<const Argument> inputs, std::span<const TensorView> outputs, Submit submit) const {
        requireFrameBindings(inputs, outputs);
        auto invocations = bind(inputs, outputs);
        std::vector<ComputeDispatch> commands;
        commands.reserve(invocations.size());
        for (size_t i = 0; i < invocations.size(); ++i)
            commands.push_back(invocations[i].dispatch(stages[i]));
        return submit(commands);
    }

    size_t lower(const ExprNode& node, std::unordered_map<const ExprNode*, size_t>& values,
                 const std::unordered_map<const ExprNode*, size_t>& args) {
        if (auto found = values.find(&node); found != values.end())
            return found->second;
        Instruction step{.kind = node.kind, .layout = Layout(node.shape), .type = node.type,
                         .op = node.op, .value = node.value, .axis = node.axis, .index = node.index, .data = node.data};
        if (node.lhs)
            step.a = lower(*node.lhs, values, args);
        if (node.rhs)
            step.b = lower(*node.rhs, values, args);
        if (node.kind == Kind::input || node.kind == Kind::parameter) {
            auto found = args.find(&node);
            if (found == args.end())
                throw std::invalid_argument("missing declaration for tensor input " + node.name);
            step.a = found->second;
        }
        auto index = instructions.size();
        instructions.push_back(std::move(step));
        values.emplace(&node, index);
        return index;
    }

    // Each emitter owns the buffer access and packed push-constant layout of one dispatch.
    struct ShaderEmitter {
        struct Scope {
            std::string indent;
            std::map<std::pair<size_t, std::string>, std::string> values;
        };

        const Impl& program;
        std::ostringstream body;
        std::map<size_t, Stage::Binding> bindings;
        std::set<uint32_t> words;
        size_t variableCount = 0;

        explicit ShaderEmitter(const Impl& program) : program(program) {}

        std::string buffer(size_t slot, DType type, ComputeAccess access) {
            bindings.try_emplace(slot, Stage::Binding{slot, type, access});
            return "b" + std::to_string(slot) + ".data";
        }

        std::string push(uint32_t word) {
            words.insert(word);
            return "args.p" + std::to_string(word);
        }

        void line(const Scope& scope, const std::string& statement) {
            body << scope.indent << statement << "\n";
        }

        std::string temporary() { return "v" + std::to_string(variableCount++); }

        std::string emit(size_t id, const std::string& index, Scope& scope) {
            auto key = std::pair{id, index};
            if (auto found = scope.values.find(key); found != scope.values.end())
                return found->second;
            const auto& step = program.instructions[id];
            const auto type = std::string(typeName(step.type));
            auto result = temporary();
            auto assign = [&](const std::string& expression) {
                line(scope, type + " " + result + " = " + expression + ";");
            };
            switch (step.kind) {
            case Kind::constant:
                assign("uintBitsToFloat(" + literal(std::bit_cast<uint32_t>(step.value)) + ")");
                break;
            case Kind::literal:
                assign(buffer(step.scratchSlot, step.type, ComputeAccess::read) + "[" + index + "]");
                break;
            case Kind::parameter:
                assign("uintBitsToFloat(" + push(program.inputs[step.a].pushOffset) + ")");
                break;
            case Kind::input: {
                const auto& input = program.inputs[step.a];
                std::string offset = "0u";
                for (size_t axis = 0; axis < input.layout.shape.size(); ++axis)
                    if (input.layout.shape[axis] != 1)
                        offset += " + " + coordinate(index, input.layout, axis) + " * " + push(input.pushOffset + axis);
                assign(buffer(input.buffer, step.type, ComputeAccess::read) + "[" + offset + "]");
                break;
            }
            case Kind::binary: {
                auto a = emit(step.a, broadcastIndex(index, step.layout, program.instructions[step.a].layout), scope);
                auto b = emit(step.b, broadcastIndex(index, step.layout, program.instructions[step.b].layout), scope);
                if (step.op == 'm')
                    assign("(" + a + " < " + b + " ? " + b + " : " + a + ")");
                else if (step.op == '<')
                    assign("(" + a + " < " + b + " ? 1.0 : 0.0)");
                else if (step.op == 'a')
                    assign("(" + b + " != 0.0 ? atan(" + a + ", " + b + ") : (" + a +
                           " > 0.0 ? 1.57079632679 : (" + a + " < 0.0 ? -1.57079632679 : 0.0)))");
                else
                    assign(a + " " + step.op + " " + b);
                break;
            }
            case Kind::select:
                result = emit(step.a, axisIndex(index, program.instructions[step.a].layout, step.axis,
                                               literal(step.index)), scope);
                break;
            case Kind::insert: {
                const auto stride = literal(step.layout.strides[step.axis]);
                const auto band = literal(step.layout.strides[step.axis] * step.layout.shape[step.axis]);
                assign("0.0");
                line(scope, "if (" + coordinate(index, step.layout, step.axis) + " == " + literal(step.index) + ") {");
                Scope inside{scope.indent + "    "};
                const auto source = "(" + index + " / " + band + " * " + stride + " + " + index + " % " + stride + ")";
                line(inside, result + " = " + emit(step.a, source, inside) + ";");
                line(scope, "}");
                break;
            }
            case Kind::unsqueeze:
                result = emit(step.a, index, scope);
                break;
            case Kind::gather: {
                const auto& source = program.instructions[step.a].layout;
                const auto width = literal(source.strides.front());
                auto row = emit(step.b, "(" + index + " / " + width + ")", scope);
                assign(step.type == DType::uint32 ? "0u" : "0.0");
                line(scope, "if (" + row + " < " + literal(source.shape.front()) + ") {");
                Scope inside{scope.indent + "    "};
                auto value = emit(step.a, "(" + row + " * " + width + " + " + index + " % " + width + ")", inside);
                line(inside, result + " = " + value + ";");
                line(scope, "}");
                break;
            }
            case Kind::sum:
            case Kind::norm: {
                const auto& source = program.instructions[step.a].layout;
                auto axis = temporary();
                assign("0.0");
                line(scope, "for (uint " + axis + " = 0u; " + axis + " < " +
                            literal(source.shape[step.axis]) + "; ++" + axis + ") {");
                Scope inside{scope.indent + "    "};
                auto item = emit(step.a, axisIndex(index, source, step.axis, axis), inside);
                line(inside, result + " += " + (step.kind == Kind::norm ? item + " * " + item : item) + ";");
                line(scope, "}");
                if (step.kind == Kind::norm)
                    line(scope, result + " = sqrt(" + result + ");");
                break;
            }
            case Kind::squareRoot:
                assign("sqrt(" + emit(step.a, index, scope) + ")");
                break;
            case Kind::floor:
                assign("floor(" + emit(step.a, index, scope) + ")");
                break;
            case Kind::gridIndex: {
                const auto base = "(" + index + " * 3u";
                const auto x = emit(step.a, base + ")", scope), y = emit(step.a, base + " + 1u)", scope);
                const auto z = emit(step.a, base + " + 2u)", scope);
                const auto valid = temporary();
                line(scope, "vec3 " + valid + " = vec3(" + x + ", " + y + ", " + z + ");");
                assign("0xffffffffu");
                line(scope, "if (all(greaterThanEqual(" + valid + ", vec3(0))) && all(lessThan(" + valid +
                            ", vec3(4294967296.0)))) {");
                Scope inside{scope.indent + "    "};
                const auto cell = temporary();
                line(inside, "uvec3 " + cell + " = uvec3(" + valid + ");");
                const auto xy = temporary(), layer = literal(step.axis * step.index);
                line(inside, "if (" + cell + ".x < " + literal(step.axis) + " && " + cell + ".y < " +
                             literal(step.index) + ") {");
                Scope indexed{inside.indent + "    "};
                line(indexed, "uint " + xy + " = " + cell + ".x + " + literal(step.axis) + " * " + cell + ".y;");
                line(indexed, "if (" + cell + ".z <= (0xfffffffeu - " + xy + ") / " + layer + ") " + result +
                              " = " + xy + " + " + layer + " * " + cell + ".z;");
                line(inside, "}");
                line(scope, "}");
                break;
            }
            case Kind::scatterSum:
            case Kind::materialize:
                assign(buffer(step.scratchSlot, step.type, ComputeAccess::read) + "[" + index + "]");
                break;
            }
            scope.values.emplace(std::move(key), result);
            return result;
        }

        Stage finish(uint32_t count) const {
            Stage stage;
            stage.groups = {(count - 1) / workgroupSize + 1, 1, 1};
            std::ostringstream glsl;
            glsl.imbue(std::locale::classic());
            glsl << "#version 450\nlayout(local_size_x = " << workgroupSize << ") in;\n";
            for (const auto& [slot, binding] : bindings) {
                glsl << "layout(std430, binding = " << stage.bindings.size() << ") ";
                if (binding.access == ComputeAccess::read) glsl << "readonly ";
                if (binding.access == ComputeAccess::write) glsl << "writeonly ";
                glsl << "buffer B" << slot << " { " << typeName(binding.type) << " data[]; } b" << slot << ";\n";
                stage.bindings.push_back(binding);
            }
            if (!words.empty()) {
                glsl << "layout(push_constant, std430) uniform Arguments {\n";
                for (auto word : words)
                    glsl << "    uint p" << word << ";\n";
                glsl << "} args;\n";
                stage.pushWords.assign(words.begin(), words.end());
            }
            glsl << "void main() {\n    uint i = gl_GlobalInvocationID.x;\n"
                 << "    if (i >= " << count << "u) return;\n" << body.str() << "}\n";
            stage.source = glsl.str();
            return stage;
        }
    };

    void emitScatterStages(Instruction& step) {
        step.scratchSlot = inputBuffers + outputs.size() + scratch.size();
        auto bytes = viewBytes(step.layout.shape, step.layout.strides, dtype_size(step.type));
        auto* storage = resources->allocateBuffer(bytes, BufferUsageFlag::Storage);
        scratch.push_back({storage, 0, bytes});

        ShaderEmitter clear(*this);
        auto cleared = clear.buffer(step.scratchSlot, DType::uint32, ComputeAccess::write);
        clear.line({"    "}, cleared + "[i] = 0u;");
        stages.push_back(clear.finish(step.layout.size));

        ShaderEmitter scatter(*this);
        ShaderEmitter::Scope scope{"    "};
        const auto width = literal(step.layout.strides.front());
        auto row = scatter.emit(step.a, "(i / " + width + ")", scope);
        scatter.line(scope, "if (" + row + " >= " + literal(step.layout.shape.front()) + ") return;");
        auto value = scatter.emit(step.b, "i", scope);
        auto target = scatter.buffer(step.scratchSlot, DType::uint32, ComputeAccess::readWrite) +
                      "[" + row + " * " + width + " + i % " + width + "]";
        // Use core uint32 atomics on the bit pattern of the float accumulator.
        scatter.line(scope, "uint old = atomicAdd(" + target + ", 0u);");
        scatter.line(scope, "while (true) {");
        ShaderEmitter::Scope loop{"        "};
        scatter.line(loop, "uint updated = floatBitsToUint(uintBitsToFloat(old) + " + value + ");");
        scatter.line(loop, "uint previous = atomicCompSwap(" + target + ", old, updated);");
        scatter.line(loop, "if (previous == old) break;");
        scatter.line(loop, "old = previous;");
        scatter.line(scope, "}");
        stages.push_back(scatter.finish(instructions[step.b].layout.size));
    }

    void emitStages(ResourceGroup& owner) {
        resources = owner.addResourceGroup();
        for (auto& step : instructions) {
            if (step.kind == Kind::literal) {
                const auto bytes = std::as_bytes(std::span(*step.data));
                auto* storage = resources->allocateBuffer(bytes.size(), BufferUsageFlag::Storage | BufferUsageFlag::Writable);
                storage->setData(0, reinterpret_cast<const char*>(bytes.data()), bytes.size());
                step.scratchSlot = inputBuffers + outputs.size() + scratch.size();
                scratch.push_back({storage, 0, bytes.size()});
            } else if (step.kind == Kind::scatterSum) {
                emitScatterStages(step);
            } else if (step.kind == Kind::materialize) {
                step.scratchSlot = inputBuffers + outputs.size() + scratch.size();
                const auto bytes = viewBytes(step.layout.shape, step.layout.strides, dtype_size(step.type));
                scratch.push_back({resources->allocateBuffer(bytes, BufferUsageFlag::Storage), 0, bytes});
                ShaderEmitter emitter(*this);
                ShaderEmitter::Scope scope{"    "};
                const auto value = emitter.emit(step.a, "i", scope);
                const auto target = emitter.buffer(step.scratchSlot, step.type, ComputeAccess::write);
                emitter.line(scope, target + "[i] = " + value + ";");
                stages.push_back(emitter.finish(step.layout.size));
            }
        }

        // Outputs with equal domains share a dispatch and the values emitted in its main block.
        std::vector<std::vector<size_t>> groups;
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto& shape = instructions[outputs[i]].layout.shape;
            auto group = std::ranges::find_if(groups, [&](const auto& group) {
                return instructions[outputs[group.front()]].layout.shape == shape;
            });
            if (group == groups.end())
                groups.push_back({i});
            else
                group->push_back(i);
        }
        for (const auto& group : groups) {
            ShaderEmitter emitter(*this);
            ShaderEmitter::Scope scope{"    "};
            for (auto output : group) {
                auto id = outputs[output];
                auto value = emitter.emit(id, "i", scope);
                auto buffer = emitter.buffer(inputBuffers + output, instructions[id].type, ComputeAccess::write);
                emitter.line(scope, buffer + "[i] = " + value + ";");
            }
            stages.push_back(emitter.finish(instructions[outputs[group.front()]].layout.size));
        }
        for (auto& stage : stages) {
            auto shader = Shader::compile(stage.source, ShaderType::compute);
            stage.pipeline = resources->addComputePipeline(
                shader, stage.bindings.size(), stage.pushWords.size() * sizeof(uint32_t));
        }
    }

    std::vector<Invocation> bind(std::span<const Argument> args, std::span<const TensorView> targets) const {
        if (args.size() != inputs.size() || targets.size() != outputs.size())
            throw std::invalid_argument("tensor program argument count mismatch");

        std::vector<BufferRegion> regions;
        std::vector<uint32_t> constants;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            if (input.kind == Kind::parameter) {
                const auto* value = std::get_if<float>(&args[i]);
                if (!value)
                    throw std::invalid_argument("tensor program expected a scalar");
                constants.push_back(std::bit_cast<uint32_t>(*value));
            } else {
                const auto* view = std::get_if<TensorView>(&args[i]);
                if (!view || view->shape() != input.layout.shape || view->dtype() != input.type)
                    throw std::invalid_argument("tensor program input shape or dtype mismatch");
                constants.insert(constants.end(), view->strides().begin(), view->strides().end());
                regions.push_back(view->region());
            }
        }
        for (size_t i = 0; i < targets.size(); ++i) {
            const auto& step = instructions[outputs[i]];
            const auto& out = targets[i];
            if (out.shape() != step.layout.shape || out.strides() != step.layout.strides ||
                out.dtype() != step.type)
                throw std::invalid_argument("tensor program requires packed outputs with the compiled shape and dtype");
            for (auto region : regions)
                if (overlaps(region, out.region()))
                    throw std::invalid_argument("tensor program outputs must not overlap any other binding");
            regions.push_back(out.region());
        }
        regions.insert(regions.end(), scratch.begin(), scratch.end());

        std::vector<Invocation> result;
        result.reserve(stages.size());
        for (const auto& stage : stages) {
            auto& invocation = result.emplace_back();
            for (const auto& binding : stage.bindings)
                invocation.bindings.push_back({regions[binding.slot], binding.access});
            for (auto word : stage.pushWords)
                invocation.constants.push_back(constants[word]);
        }
        return result;
    }
};

Program::Program(std::shared_ptr<const Impl> impl) : impl(std::move(impl)) {}
Program::Program(Program&&) noexcept = default;
Program& Program::operator=(Program&&) noexcept = default;
Program::~Program() = default;
const std::string& Program::glsl() const { return impl->stages.front().source; }
std::array<uint32_t, 3> Program::workgroups() const { return impl->stages.front().groups; }

std::vector<std::string> Program::shaders() const {
    std::vector<std::string> result;
    result.reserve(impl->stages.size());
    for (const auto& stage : impl->stages)
        result.push_back(stage.source);
    return result;
}

Program Program::make(ResourceGroup& resources, std::span<const Expr> inputs, std::span<const Expr> outputs) {
    if (outputs.empty())
        throw std::invalid_argument("tensor program needs at least one output");
    auto program = std::make_shared<Impl>();
    std::unordered_map<const ExprNode*, size_t> arguments, values;
    std::unordered_set<std::string> names;
    for (const auto& input : inputs) {
        const auto& node = *input.node;
        if (node.kind != Kind::input && node.kind != Kind::parameter)
            throw std::invalid_argument("tensor program inputs must be declarations");
        if (node.name.empty() || !names.insert(node.name).second)
            throw std::invalid_argument("tensor program inputs need unique, nonempty names");
        arguments.emplace(&node, program->inputs.size());
        Impl::Input arg{.kind = node.kind, .layout = Layout(node.shape), .type = node.type,
                        .pushOffset = program->pushWords};
        if (node.kind == Kind::input) {
            arg.buffer = program->inputBuffers++;
            program->pushWords += node.shape.size();
        } else {
            ++program->pushWords;
        }
        program->inputs.push_back(std::move(arg));
    }
    for (const auto& output : outputs)
        program->outputs.push_back(program->lower(*output.node, values, arguments));
    program->emitStages(resources);
    return Program(std::move(program));
}

Program compile(ResourceGroup& resources, std::span<const Expr> inputs, std::span<const Expr> outputs) {
    return Program::make(resources, inputs, outputs);
}

std::vector<HostResult> Program::evaluateTyped(std::span<const HostArgument> args) const {
    if (args.size() != impl->inputs.size())
        throw std::invalid_argument("tensor program argument count mismatch");
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& input = impl->inputs[i];
        if (input.kind == Kind::parameter) {
            if (!std::holds_alternative<float>(args[i]))
                throw std::invalid_argument("tensor program expected a scalar");
        } else if (input.type == DType::uint32) {
            const auto* values = std::get_if<std::span<const uint32_t>>(&args[i]);
            if (!values || values->size() != input.layout.size)
                throw std::invalid_argument("tensor program expected packed uint32 input");
        } else {
            const auto* values = std::get_if<std::span<const float>>(&args[i]);
            if (!values || values->size() != input.layout.size)
                throw std::invalid_argument("tensor program expected packed float32 input");
        }
    }

    // Store both scalar types by bit pattern so index data stays exact.
    std::vector<std::vector<uint32_t>> values;
    values.reserve(impl->instructions.size());
    auto fromFloat = [](float number) { return std::bit_cast<uint32_t>(number); };
    auto asFloat = [](uint32_t word) { return std::bit_cast<float>(word); };
    for (const auto& step : impl->instructions) {
        auto& out = values.emplace_back(step.layout.size);
        switch (step.kind) {
        case Kind::constant:
            std::ranges::fill(out, fromFloat(step.value));
            break;
        case Kind::literal:
            out = *step.data;
            break;
        case Kind::parameter:
            out[0] = fromFloat(std::get<float>(args[step.a]));
            break;
        case Kind::input:
            if (step.type == DType::uint32)
                std::ranges::copy(std::get<std::span<const uint32_t>>(args[step.a]), out.begin());
            else
                std::ranges::transform(std::get<std::span<const float>>(args[step.a]), out.begin(), fromFloat);
            break;
        case Kind::binary:
            for (uint32_t i = 0; i < out.size(); ++i) {
                const auto ai = broadcastIndex(i, step.layout, impl->instructions[step.a].layout);
                const auto bi = broadcastIndex(i, step.layout, impl->instructions[step.b].layout);
                const auto a = asFloat(values[step.a][ai]), b = asFloat(values[step.b][bi]);
                switch (step.op) {
                case '+': out[i] = fromFloat(a + b); break;
                case '-': out[i] = fromFloat(a - b); break;
                case '*': out[i] = fromFloat(a * b); break;
                case '/': out[i] = fromFloat(a / b); break;
                case 'm': out[i] = fromFloat(std::max(a, b)); break;
                case '<': out[i] = fromFloat(a < b ? 1.f : 0.f); break;
                case 'a': out[i] = fromFloat(std::atan2(a, b)); break;
                }
            }
            break;
        case Kind::select:
            for (uint32_t i = 0; i < out.size(); ++i)
                out[i] = values[step.a][axisIndex(i, impl->instructions[step.a].layout, step.axis, step.index)];
            break;
        case Kind::insert:
            for (uint32_t i = 0; i < values[step.a].size(); ++i)
                out[axisIndex(i, step.layout, step.axis, step.index)] = values[step.a][i];
            break;
        case Kind::unsqueeze:
        case Kind::materialize:
            out = values[step.a];
            break;
        case Kind::squareRoot:
            std::ranges::transform(values[step.a], out.begin(), [&](auto word) { return fromFloat(std::sqrt(asFloat(word))); });
            break;
        case Kind::floor:
            std::ranges::transform(values[step.a], out.begin(), [&](auto word) { return fromFloat(std::floor(asFloat(word))); });
            break;
        case Kind::gridIndex:
            for (uint32_t i = 0; i < out.size(); ++i) {
                const auto& p = values[step.a];
                const std::array coords{asFloat(p[3u * i]), asFloat(p[3u * i + 1]), asFloat(p[3u * i + 2])};
                constexpr auto invalid = std::numeric_limits<uint32_t>::max();
                out[i] = invalid;
                if (!std::ranges::all_of(coords, [](float x) { return x >= 0.f && x < 4294967296.f; })) continue;
                const auto x = uint32_t(coords[0]), y = uint32_t(coords[1]), z = uint32_t(coords[2]);
                if (x >= step.axis || y >= step.index) continue;
                const uint64_t flat = uint64_t(x) + uint64_t(step.axis) * y + uint64_t(step.axis * step.index) * z;
                if (flat < invalid) out[i] = uint32_t(flat);
            }
            break;
        case Kind::gather: {
            const auto& source = impl->instructions[step.a].layout;
            const auto width = source.strides.front();
            for (uint32_t i = 0; i < out.size(); ++i) {
                auto row = values[step.b][i / width];
                if (row < source.shape.front())
                    out[i] = values[step.a][row * width + i % width];
            }
            break;
        }
        case Kind::sum:
        case Kind::norm: {
            const auto& source = impl->instructions[step.a].layout;
            const bool euclidean = step.kind == Kind::norm;
            for (uint32_t i = 0; i < out.size(); ++i) {
                float total = 0;
                for (uint32_t axis = 0; axis < source.shape[step.axis]; ++axis) {
                    auto item = asFloat(values[step.a][axisIndex(i, source, step.axis, axis)]);
                    total += euclidean ? item * item : item;
                }
                out[i] = fromFloat(euclidean ? std::sqrt(total) : total);
            }
            break;
        }
        case Kind::scatterSum: {
            const auto width = step.layout.strides.front();
            for (uint32_t i = 0; i < values[step.b].size(); ++i) {
                auto row = values[step.a][i / width];
                if (row < step.layout.shape.front()) {
                    auto& accumulator = out[row * width + i % width];
                    accumulator = fromFloat(asFloat(accumulator) + asFloat(values[step.b][i]));
                }
            }
            break;
        }
        }
    }

    std::vector<HostResult> result;
    for (auto id : impl->outputs) {
        if (impl->instructions[id].type == DType::uint32) {
            result.emplace_back(values[id]);
        } else {
            std::vector<float> output;
            output.reserve(values[id].size());
            std::ranges::transform(values[id], std::back_inserter(output), asFloat);
            result.emplace_back(std::move(output));
        }
    }
    return result;
}

std::vector<std::vector<float>> Program::evaluate(std::span<const HostArgument> args) const {
    auto typed = evaluateTyped(args);
    std::vector<std::vector<float>> result;
    for (auto& output : typed) {
        auto* values = std::get_if<std::vector<float>>(&output);
        if (!values)
            throw std::invalid_argument("evaluate supports float32 outputs; use evaluateTyped for uint32 outputs");
        result.push_back(std::move(*values));
    }
    return result;
}

void Program::run(Device& device, std::span<const Argument> inputs, std::span<const TensorView> outputs) const {
    impl->withCommands(inputs, outputs, [&](const auto& commands) { device.dispatchBatch(commands); });
}

std::shared_ptr<ComputeSubmission> Program::submit(Device& device, std::span<const Argument> inputs,
                                                    std::span<const TensorView> outputs) const {
    return impl->withCommands(inputs, outputs, [&](const auto& commands) { return device.submitCompute(commands); });
}

void Program::record(DrawContext& frame, std::span<const Argument> inputs, std::span<const TensorView> outputs) const {
    requireFrameBindings(inputs, outputs, &frame);
    auto invocations = impl->bind(inputs, outputs);
    for (size_t i = 0; i < invocations.size(); ++i)
        frame.dispatch(invocations[i].dispatch(impl->stages[i]));
}

struct Sequence::Impl {
    struct Step {
        std::shared_ptr<const Program::Impl> program;
        std::vector<Program::Impl::Invocation> invocations;
    };
    std::vector<Step> steps;
    std::vector<std::weak_ptr<IResourceOwner>> resources;
    IVulkanDevice* device = nullptr;
    size_t dispatchCount = 0;

    std::vector<std::shared_ptr<ResourceGroupStorage>> retain() const {
        std::vector<std::shared_ptr<ResourceGroupStorage>> groups;
        for (const auto& weak : resources) {
            auto resource = weak.lock();
            if (!resource)
                throw std::logic_error("a tensor sequence buffer or pipeline no longer exists");
            resource->checkAccess();
            auto group = resource->activeGroup();
            if (std::ranges::find(groups, group) == groups.end())
                groups.emplace_back(std::move(group));
        }
        return groups;
    }

    template <typename Dispatch>
    void execute(uint32_t repetitions, Dispatch dispatch) const {
        for (uint32_t repeat = 0; repeat < repetitions; ++repeat)
            for (const auto& step : steps)
                for (size_t i = 0; i < step.invocations.size(); ++i)
                    dispatch(step.invocations[i].dispatch(step.program->stages[i]));
    }

    template<class Submit>
    auto withCommands(Device& target, uint32_t repetitions, Submit submit) const {
        std::vector<ComputeDispatch> commands;
        if (!repetitions || !dispatchCount)
            return submit(commands);
        if (dynamic_cast<IVulkanDevice*>(&target) != device)
            throw std::invalid_argument("tensor sequence belongs to another device");
        auto retained = retain();
        if (repetitions > commands.max_size() / dispatchCount)
            throw std::length_error("too many tensor sequence dispatches");
        commands.reserve(repetitions * dispatchCount);
        execute(repetitions, [&](const auto& command) { commands.push_back(command); });
        return submit(commands);
    }
};

Sequence::Sequence() : impl(std::make_unique<Impl>()) {}
Sequence::~Sequence() = default;
Sequence::Sequence(Sequence&&) noexcept = default;
Sequence& Sequence::operator=(Sequence&&) noexcept = default;

void Sequence::append(const Program& program, std::span<const Argument> inputs,
                      std::span<const TensorView> outputs) {
    requireFrameBindings(inputs, outputs);
    auto invocations = program.impl->bind(inputs, outputs);
    auto* device = impl->device;
    std::vector<std::weak_ptr<IResourceOwner>> resources;
    auto require = [&](IResourceOwner& resource) {
        auto group = resource.activeGroup();
        if (device && group->device != device)
            throw std::invalid_argument("tensor sequence programs and buffers must use the same device");
        device = group->device;
        auto owner = resource.weak_from_this();
        auto same = [&](const auto& other) { return !owner.owner_before(other) && !other.owner_before(owner); };
        if (std::ranges::none_of(impl->resources, same) && std::ranges::none_of(resources, same))
            resources.push_back(std::move(owner));
    };
    for (size_t i = 0; i < invocations.size(); ++i) {
        auto* pipeline = dynamic_cast<IComputePipeline*>(program.impl->stages[i].pipeline);
        if (!pipeline)
            throw std::invalid_argument("tensor sequencing requires a Vulkan compute pipeline");
        require(*pipeline);
        for (const auto& binding : invocations[i].bindings) {
            auto* buffer = dynamic_cast<IBuffer*>(binding.region.buffer);
            if (!buffer || !buffer->usage().has(BufferUsageFlag::Storage))
                throw std::invalid_argument("tensor sequencing requires Vulkan storage buffers");
            require(*buffer);
            const auto& limits = device->vkDeviceProperties()->limits;
            if (binding.region.byteOffset % limits.minStorageBufferOffsetAlignment ||
                binding.region.byteSize > limits.maxStorageBufferRange)
                throw std::invalid_argument("invalid tensor sequence storage buffer range or alignment");
        }
    }
    impl->resources.reserve(impl->resources.size() + resources.size());
    impl->steps.reserve(impl->steps.size() + 1);
    impl->resources.insert(impl->resources.end(), resources.begin(), resources.end());
    impl->dispatchCount += invocations.size();
    impl->steps.push_back({program.impl, std::move(invocations)});
    impl->device = device;
}

void Sequence::run(Device& device, uint32_t repetitions) const {
    if (!repetitions || !impl->dispatchCount)
        return;
    impl->withCommands(device, repetitions, [&](const auto& commands) { device.dispatchBatch(commands); });
}

std::shared_ptr<ComputeSubmission> Sequence::submit(Device& device, uint32_t repetitions) const {
    return impl->withCommands(device, repetitions, [&](const auto& commands) { return device.submitCompute(commands); });
}

void Sequence::record(DrawContext& frame, uint32_t repetitions) const {
    if (!repetitions || !impl->dispatchCount)
        return;
    auto retained = impl->retain();
    impl->execute(repetitions, [&](const auto& command) { frame.dispatch(command); });
}

} // namespace hotfish::tensor
