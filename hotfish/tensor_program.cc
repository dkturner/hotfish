// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include "tensor_stream.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace hotfish::tensor {
namespace {

constexpr uint32_t workgroupSize = 64;
// The minimum workgroup count Vulkan guarantees on each axis.
constexpr uint32_t maxGroups = 65535;
constexpr uint32_t maxRank = 8;

struct DimensionNames {
    std::mutex mutex;
    std::vector<std::string> names;
    std::unordered_map<std::string, uint32_t> codes;
};

DimensionNames& dimensionNames() {
    static DimensionNames registry;
    return registry;
}

bool hasDynamic(const Shape& shape) {
    return std::ranges::any_of(shape, isDynamic);
}

// Product of the static extents. Dynamic extents count as one.
uint32_t staticElements(const Shape& shape) {
    if (shape.size() > maxRank)
        throw std::invalid_argument("tensor rank exceeds eight");
    uint64_t count = 1;
    for (auto extent : shape) {
        if (isDynamic(extent))
            continue;
        count *= extent;
        if (!extent || count > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("tensor extents must be positive with a 32-bit element count");
    }
    return static_cast<uint32_t>(count);
}

uint32_t elements(const Shape& shape) {
    if (hasDynamic(shape))
        throw std::invalid_argument("tensor storage requires static extents");
    return staticElements(shape);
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

bool isFloating(DType type) {
    return type == DType::float16 || type == DType::bfloat16 || type == DType::float32;
}

const char* dtypeName(DType type) {
    switch (type) {
    case DType::float16: return "float16";
    case DType::bfloat16: return "bfloat16";
    case DType::float32: return "float32";
    case DType::uint8: return "uint8";
    case DType::int32: return "int32";
    case DType::uint32: return "uint32";
    default: return "an unsupported dtype";
    }
}

size_t tensorElementBytes(DType dtype) {
    if (!isFloating(dtype) && dtype != DType::uint8 && dtype != DType::int32 && dtype != DType::uint32)
        throw std::invalid_argument("tensor storage supports float16, bfloat16, float32, uint8, int32 and uint32");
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

// Dynamic extents broadcast only against themselves or one.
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
    staticElements(result);
    return result;
}

void requireFrameBindings(std::span<const Argument> inputs, std::span<const TensorView> outputs,
                          const DrawContext* frame = nullptr) {
    for (const auto& input : inputs)
        if (const auto* view = std::get_if<TensorView>(&input))
            view->requireFrame(frame);
    for (const auto& view : outputs)
        view.requireFrame(frame);
}

// Round to the nearest half-precision value, ties to even.
uint16_t toHalf(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    const auto sign = uint16_t((bits >> 16) & 0x8000u);
    const auto magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u)
        return sign | 0x7e00u;
    if (magnitude >= 0x477ff000u) // 65520 and above round to infinity.
        return sign | 0x7c00u;
    if (magnitude < 0x38800000u) // Below the smallest normal half.
        return sign | uint16_t(std::nearbyint(std::bit_cast<float>(magnitude) * 16777216.f));
    auto half = uint32_t(((magnitude >> 23) - 112) << 10 | (magnitude & 0x7fffffu) >> 13);
    const auto rest = magnitude & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (half & 1)))
        ++half;
    return sign | uint16_t(half);
}

float fromHalf(uint16_t half) {
    const uint32_t sign = uint32_t(half & 0x8000u) << 16;
    const uint32_t exponent = (half >> 10) & 0x1fu, mantissa = half & 0x3ffu;
    if (!exponent)
        return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(float(mantissa) * 5.9604644775390625e-8f));
    if (exponent == 31)
        return std::bit_cast<float>(sign | 0x7f800000u | mantissa << 13);
    return std::bit_cast<float>(sign | (exponent + 112) << 23 | mantissa << 13);
}

float roundFloat(float value, DType type) {
    if (type == DType::float16)
        return fromHalf(toHalf(value));
    if (type == DType::bfloat16) {
        const auto bits = std::bit_cast<uint32_t>(value);
        // Round to nearest, ties to even. Keep a payload bit so a NaN never becomes infinity.
        const auto rounded = (bits & 0x7fffffffu) > 0x7f800000u
            ? (bits >> 16) | 0x40u : (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
        return std::bit_cast<float>(rounded << 16);
    }
    return value;
}

} // namespace

uint32_t dim(std::string_view name) {
    if (name.empty())
        throw std::invalid_argument("dynamic extents need a name");
    auto& registry = dimensionNames();
    std::lock_guard lock(registry.mutex);
    auto [found, inserted] = registry.codes.try_emplace(std::string(name), uint32_t(registry.names.size()));
    if (inserted) {
        if (registry.names.size() > std::numeric_limits<uint32_t>::max() - firstDynamicExtent) {
            registry.codes.erase(found);
            throw std::length_error("too many dynamic extent names");
        }
        registry.names.emplace_back(name);
    }
    return firstDynamicExtent + found->second;
}

std::string dimName(uint32_t extent) {
    if (!isDynamic(extent))
        throw std::invalid_argument("extent is not dynamic");
    auto& registry = dimensionNames();
    std::lock_guard lock(registry.mutex);
    const auto id = extent - firstDynamicExtent;
    return id < registry.names.size() ? registry.names[id] : "dim" + std::to_string(id);
}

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

Tensor::ExternalMemory beginExternalAccess(const TensorView& view, std::optional<std::uintptr_t> cudaStream) {
    view.requireFrame(nullptr);
    const auto storage = view.region();
    auto memory = externalBuffer(view).beginExternalAccess(cudaStream, storage.byteOffset, storage.byteSize);
    return {static_cast<char*>(memory.data) + storage.byteOffset, memory.cudaDevice};
}

void endExternalAccess(const TensorView& view) {
    view.requireFrame(nullptr);
    externalBuffer(view).endExternalAccess();
}

Tensor::ExternalMemory Tensor::beginExternalAccess() {
    return tensor::beginExternalAccess(values);
}

Tensor::ExternalMemory Tensor::beginExternalAccess(std::uintptr_t cudaStream) {
    return tensor::beginExternalAccess(values, cudaStream);
}

void Tensor::endExternalAccess() {
    tensor::endExternalAccess(values);
}

size_t storageBufferAlignment(Device& device) {
    auto* vulkan = dynamic_cast<IVulkanDevice*>(&device);
    if (!vulkan)
        throw std::invalid_argument("tensor storage alignment requires a Vulkan device");
    return vulkan->vkDeviceProperties()->limits.minStorageBufferOffsetAlignment;
}

enum class Op : uint8_t {
    add, subtract, multiply, divide, maximum, minimum, power, atan2, less, equal,
    negate, sqrt, floor, exp, log, sin, cos, tanh, abs,
    sum, sumValid, mean, norm, max, min,
};

// Einstein summation over labelled axes. Labels index the extents. Summed labels are those
// absent from the output. An output label absent from both operands broadcasts.
struct Contraction {
    std::vector<uint32_t> lhs, rhs, out;
    Shape extents;
    bool binary = false;
};

struct ExprNode {
    enum class Kind { input, parameter, constant, literal, unary, binary, choose, cast, gather, select, insert,
                      unsqueeze, reshape, permute, concat, slice, reduce, contract, scatter, gridIndex, extent, materialize };

    Kind kind;
    Shape shape;
    DType type = DType::float32;
    std::string name;
    double value = 0;
    Op op{};
    uint32_t axis = 0, index = 0;
    // A scalar constant written in host code adopts the type of the operand it meets.
    bool weak = false;
    std::shared_ptr<const ExprNode> lhs, rhs, third;
    std::shared_ptr<const std::vector<uint32_t>> data;
    std::vector<uint32_t> axes;
    std::shared_ptr<const Contraction> contraction;
};

struct ExprAccess {
    static Expr make(ExprNode node) { return Expr(std::make_shared<const ExprNode>(std::move(node))); }
    static Expr wrap(std::shared_ptr<const ExprNode> node) { return Expr(std::move(node)); }
    static const std::shared_ptr<const ExprNode>& of(const Expr& value) { return value.node; }
};

namespace {

using Kind = ExprNode::Kind;
using NodePtr = std::shared_ptr<const ExprNode>;

Expr make(ExprNode node) { return ExprAccess::make(std::move(node)); }
Expr wrap(NodePtr node) { return ExprAccess::wrap(std::move(node)); }
const NodePtr& of(const Expr& value) { return ExprAccess::of(value); }

void requireFloating(DType type, const std::string& operation) {
    if (!isFloating(type))
        throw std::invalid_argument(operation + " requires float16, bfloat16 or float32 expressions");
}

void requireIndices(DType type) {
    if (type != DType::uint8 && type != DType::uint32 && type != DType::int32)
        throw std::invalid_argument("tensor indices must have dtype uint8, uint32 or int32");
}

void requireIntegral(double value, DType type) {
    const auto low = type == DType::int32 ? double(std::numeric_limits<int32_t>::min()) : 0.0;
    const auto high = type == DType::uint8 ? double(std::numeric_limits<uint8_t>::max())
                    : type == DType::int32 ? double(std::numeric_limits<int32_t>::max())
                                           : double(std::numeric_limits<uint32_t>::max());
    if (std::floor(value) != value || value < low || value > high)
        throw std::invalid_argument(std::string("constant does not fit in ") + dtypeName(type));
}

NodePtr adopt(const NodePtr& node, DType type) {
    if (!node->weak || node->type == type)
        return node;
    if (!isFloating(type))
        requireIntegral(node->value, type);
    auto copy = *node;
    copy.type = type;
    copy.weak = false;
    return std::make_shared<const ExprNode>(std::move(copy));
}

DType common(DType a, DType b) {
    if (a == b)
        return a;
    if (isFloating(a) && isFloating(b))
        return DType::float32;
    throw std::invalid_argument(std::string("tensor operands of types ") + dtypeName(a) + " and " + dtypeName(b) +
                                " need an explicit cast");
}

std::pair<NodePtr, NodePtr> unify(const Expr& lhs, const Expr& rhs, DType& type) {
    auto a = of(lhs), b = of(rhs);
    if (a->weak && !b->weak)
        a = adopt(a, b->type);
    else if (b->weak && !a->weak)
        b = adopt(b, a->type);
    type = common(a->type, b->type);
    return {a, b};
}

Shape removeAxis(Shape shape, uint32_t axis) {
    if (axis >= shape.size())
        throw std::invalid_argument("tensor axis is out of range");
    shape.erase(shape.begin() + axis);
    return shape;
}

Expr binary(Op op, const Expr& lhs, const Expr& rhs) {
    DType type;
    auto [a, b] = unify(lhs, rhs, type);
    if (op == Op::power || op == Op::atan2)
        requireFloating(type, "pow and atan2");
    const bool mask = op == Op::less || op == Op::equal;
    return make({.kind = Kind::binary, .shape = broadcast(a->shape, b->shape),
                 .type = mask ? DType::float32 : type, .op = op, .lhs = a, .rhs = b});
}

Expr unary(Op op, const Expr& values) {
    const auto type = values.dtype();
    if (op == Op::negate) {
        if (type == DType::uint8 || type == DType::uint32)
            throw std::invalid_argument("negation requires a signed expression");
    } else if (op != Op::abs) {
        requireFloating(type, "this elementwise function");
    }
    return make({.kind = Kind::unary, .shape = values.shape(), .type = type, .op = op, .lhs = of(values)});
}

Expr reduce(Op op, const Expr& values, uint32_t axis) {
    if (op == Op::mean || op == Op::norm)
        requireFloating(values.dtype(), "mean and norm");
    return make({.kind = Kind::reduce, .shape = removeAxis(values.shape(), axis), .type = values.dtype(),
                 .op = op, .axis = axis, .lhs = of(values)});
}

Expr fill(const Shape& shape, double value, DType type = DType::float32) {
    staticElements(shape);
    return make({.kind = Kind::constant, .shape = shape, .type = type, .value = value});
}

// The extent of an axis as a float32 scalar, read from the bindings when it is dynamic.
Expr extentOf(uint32_t extent) {
    if (!isDynamic(extent))
        return fill({}, extent);
    return make({.kind = Kind::extent, .axis = extent});
}

Expr contract(const Expr& lhs, const Expr* rhs, Contraction spec) {
    NodePtr a = of(lhs), b;
    DType type = a->type;
    if (rhs)
        std::tie(a, b) = unify(lhs, *rhs, type);
    requireFloating(type, "tensor contraction");
    const auto check = [&](const ExprNode& node, const std::vector<uint32_t>& labels) {
        if (labels.size() != node.shape.size())
            throw std::invalid_argument("contraction needs one label per operand axis");
        std::set<uint32_t> seen;
        for (size_t axis = 0; axis < labels.size(); ++axis) {
            const auto label = labels[axis];
            if (label >= spec.extents.size() || !seen.insert(label).second)
                throw std::invalid_argument("contraction labels may not repeat within an operand");
            if (node.shape[axis] != 1 && node.shape[axis] != spec.extents[label])
                throw std::invalid_argument("contraction operand extents do not match");
        }
    };
    check(*a, spec.lhs);
    if (b)
        check(*b, spec.rhs);
    else
        spec.rhs.clear();
    spec.binary = b != nullptr;
    Shape shape;
    std::set<uint32_t> seen;
    for (auto label : spec.out) {
        if (label >= spec.extents.size() || !seen.insert(label).second)
            throw std::invalid_argument("contraction output labels must be distinct");
        shape.push_back(spec.extents[label]);
    }
    staticElements(shape);
    return make({.kind = Kind::contract, .shape = std::move(shape), .type = type, .lhs = a, .rhs = b,
                 .contraction = std::make_shared<const Contraction>(std::move(spec))});
}

std::vector<uint32_t> inversePermutation(const std::vector<uint32_t>& axes) {
    std::vector<uint32_t> inverse(axes.size());
    for (uint32_t k = 0; k < axes.size(); ++k)
        inverse[axes[k]] = k;
    return inverse;
}

} // namespace

Expr::Expr(float constant)
    : node(std::make_shared<ExprNode>(ExprNode{.kind = Kind::constant, .value = constant, .weak = true})) {}

const Shape& Expr::shape() const { return node->shape; }
DType Expr::dtype() const { return node->type; }
const std::string& Expr::name() const { return node->name; }
bool Expr::isParameter() const { return node->kind == Kind::parameter; }
Expr Expr::operator[](const Expr& indices) const { return gather(*this, indices); }

Expr input(std::string name, Shape shape, DType dtype) {
    staticElements(shape);
    tensorElementBytes(dtype);
    return make({.kind = Kind::input, .shape = std::move(shape), .type = dtype, .name = std::move(name)});
}

Expr parameter(std::string name) {
    return make({.kind = Kind::parameter, .name = std::move(name)});
}

namespace {

template <typename T>
Expr literalOf(Shape shape, std::span<const T> values, DType type) {
    if (elements(shape) != values.size())
        throw std::invalid_argument("tensor constant data must match its shape");
    auto data = std::make_shared<std::vector<uint32_t>>();
    data->reserve(values.size());
    std::ranges::transform(values, std::back_inserter(*data), [](T x) -> uint32_t {
        if constexpr (std::is_same_v<T, uint8_t>)
            return x;
        else
            return std::bit_cast<uint32_t>(x);
    });
    return make({.kind = Kind::literal, .shape = std::move(shape), .type = type, .data = std::move(data)});
}

} // namespace

Expr constant(Shape shape, std::span<const float> values) { return literalOf(std::move(shape), values, DType::float32); }
Expr constant(Shape shape, std::span<const uint8_t> values) { return literalOf(std::move(shape), values, DType::uint8); }
Expr constant(Shape shape, std::span<const uint32_t> values) { return literalOf(std::move(shape), values, DType::uint32); }
Expr constant(Shape shape, std::span<const int32_t> values) { return literalOf(std::move(shape), values, DType::int32); }

Expr full(Shape shape, double value, DType dtype) {
    tensorElementBytes(dtype);
    if (!isFloating(dtype))
        requireIntegral(value, dtype);
    else
        value = roundFloat(float(value), dtype);
    return fill(shape, value, dtype);
}

Expr operator+(const Expr& lhs, const Expr& rhs) { return binary(Op::add, lhs, rhs); }
Expr operator-(const Expr& lhs, const Expr& rhs) { return binary(Op::subtract, lhs, rhs); }
Expr operator*(const Expr& lhs, const Expr& rhs) { return binary(Op::multiply, lhs, rhs); }
Expr operator/(const Expr& lhs, const Expr& rhs) { return binary(Op::divide, lhs, rhs); }
Expr operator-(const Expr& values) { return unary(Op::negate, values); }
Expr maximum(const Expr& lhs, const Expr& rhs) { return binary(Op::maximum, lhs, rhs); }
Expr minimum(const Expr& lhs, const Expr& rhs) { return binary(Op::minimum, lhs, rhs); }
Expr pow(const Expr& base, const Expr& exponent) { return binary(Op::power, base, exponent); }
Expr less(const Expr& lhs, const Expr& rhs) { return binary(Op::less, lhs, rhs); }
Expr greater(const Expr& lhs, const Expr& rhs) { return binary(Op::less, rhs, lhs); }
Expr equal(const Expr& lhs, const Expr& rhs) { return binary(Op::equal, lhs, rhs); }
Expr atan2(const Expr& y, const Expr& x) { return binary(Op::atan2, y, x); }
Expr sqrt(const Expr& values) { return unary(Op::sqrt, values); }
Expr floor(const Expr& values) { return unary(Op::floor, values); }
Expr exp(const Expr& values) { return unary(Op::exp, values); }
Expr log(const Expr& values) { return unary(Op::log, values); }
Expr sin(const Expr& values) { return unary(Op::sin, values); }
Expr cos(const Expr& values) { return unary(Op::cos, values); }
Expr tanh(const Expr& values) { return unary(Op::tanh, values); }
Expr abs(const Expr& values) { return unary(Op::abs, values); }

Expr where(const Expr& condition, const Expr& whenTrue, const Expr& whenFalse) {
    DType type;
    auto [a, b] = unify(whenTrue, whenFalse, type);
    const auto& c = of(condition);
    tensorElementBytes(c->type);
    auto shape = broadcast(broadcast(c->shape, a->shape), b->shape);
    return make({.kind = Kind::choose, .shape = std::move(shape), .type = type, .lhs = a, .rhs = b, .third = c});
}

Expr cast(const Expr& values, DType dtype) {
    tensorElementBytes(dtype);
    if (values.dtype() == dtype && !of(values)->weak)
        return values;
    return make({.kind = Kind::cast, .shape = values.shape(), .type = dtype, .lhs = of(values)});
}

Expr grid_index(const Expr& coordinates, uint32_t width, uint32_t height) {
    requireFloating(coordinates.dtype(), "grid_index");
    if (coordinates.shape().empty() || coordinates.shape().back() != 3 || !width || !height ||
        isDynamic(width) || isDynamic(height) || uint64_t(width) * height > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("grid indices need XYZ coordinates and positive 32-bit plane extents");
    auto shape = coordinates.shape();
    shape.pop_back();
    return make({.kind = Kind::gridIndex, .shape = std::move(shape), .type = DType::uint32,
                 .axis = width, .index = height, .lhs = of(coordinates)});
}

Expr materialize(const Expr& values) {
    return make({.kind = Kind::materialize, .shape = values.shape(), .type = values.dtype(), .lhs = of(values)});
}

Expr stack(std::span<const Expr> values) {
    if (values.empty() || values.size() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("stack needs a nonempty list of expressions");
    const auto& component = values.front().shape();
    const auto type = values.front().dtype();
    auto shape = component;
    shape.push_back(uint32_t(values.size()));
    staticElements(shape);
    Expr result(0.f);
    for (uint32_t i = 0; i < values.size(); ++i) {
        if (values[i].shape() != component || values[i].dtype() != type)
            throw std::invalid_argument("stack requires matching shapes and dtypes");
        auto inserted = make({.kind = Kind::insert, .shape = shape, .type = type,
                              .axis = uint32_t(component.size()), .index = i, .lhs = of(values[i])});
        result = i == 0 ? inserted : result + inserted;
    }
    return result;
}

Expr concat(std::span<const Expr> parts, int32_t axis) {
    if (parts.empty())
        throw std::invalid_argument("concat needs at least one tensor");
    const auto& first = parts.front();
    const auto& shape = first.shape();
    const auto rank = int32_t(shape.size());
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank)
        throw std::invalid_argument("concat axis is out of range");
    if (parts.size() == 1) return first;

    uint64_t width = 0;
    for (const auto& part : parts) {
        if (part.dtype() != first.dtype() || part.shape().size() != shape.size())
            throw std::invalid_argument("concat needs matching ranks and dtypes");
        for (size_t i = 0; i < shape.size(); ++i)
            if (i != size_t(axis) && part.shape()[i] != shape[i])
                throw std::invalid_argument("concat extents must match outside the joined axis");
        if (isDynamic(part.shape()[axis]))
            throw std::invalid_argument("concat needs static extents on the joined axis");
        width += part.shape()[axis];
        if (width >= firstDynamicExtent)
            throw std::invalid_argument("concat extent exceeds the static tensor extent range");
    }
    auto joined = shape;
    joined[axis] = uint32_t(width);
    staticElements(joined);

    // A balanced tree selects a part in logarithmic depth and preserves declaration order.
    const auto join = [axis](auto&& self, std::span<const Expr> range) -> Expr {
        if (range.size() == 1) return range.front();
        const auto mid = range.size() / 2;
        const auto left = self(self, range.first(mid)), right = self(self, range.subspan(mid));
        auto shape = left.shape();
        shape[axis] += right.shape()[axis];
        return make({.kind = Kind::concat, .shape = std::move(shape), .type = left.dtype(),
                     .axis = uint32_t(axis), .lhs = of(left), .rhs = of(right)});
    };
    return join(join, parts);
}

std::unique_ptr<Tensor> Tensor::concat(std::span<const Tensor* const> parts, int32_t axis) {
    if (parts.empty() || !parts.front() || !parts.front()->ownerDevice())
        throw std::invalid_argument("concat needs at least one tensor on a device");
    auto& device = *parts.front()->ownerDevice();
    std::vector<Expr> inputs;
    std::vector<Argument> buffers;
    for (const auto* part : parts) {
        if (!part || part->ownerDevice() != &device)
            throw std::invalid_argument("concat inputs must belong to the same device");
        const auto& view = part->view();
        inputs.push_back(input("part" + std::to_string(inputs.size()), view.shape(), view.dtype()));
        buffers.emplace_back(view);
    }
    const auto expression = tensor::concat(inputs, axis);
    const auto usage = externalBuffer(parts.front()->view()).usage();
    auto result = std::make_unique<Tensor>(device, expression.shape(), usage, expression.dtype());
    auto program = compile(device, inputs, std::span(&expression, 1));
    program.run(device, buffers, std::span(&result->view(), 1));
    return result;
}

Expr gather(const Expr& values, const Expr& indices) {
    requireIndices(indices.dtype());
    if (values.shape().empty())
        throw std::invalid_argument("gather requires values with at least one axis");
    auto shape = indices.shape();
    shape.insert(shape.end(), values.shape().begin() + 1, values.shape().end());
    staticElements(shape);
    return make({.kind = Kind::gather, .shape = std::move(shape), .type = values.dtype(),
                 .lhs = of(values), .rhs = of(indices)});
}

Expr select(const Expr& values, uint32_t axis, uint32_t index) {
    auto shape = removeAxis(values.shape(), axis);
    if (isDynamic(values.shape()[axis]))
        throw std::invalid_argument("tensor selection requires a static axis");
    if (index >= values.shape()[axis])
        throw std::invalid_argument("tensor selection index is out of range");
    return make({.kind = Kind::select, .shape = std::move(shape), .type = values.dtype(),
                 .axis = axis, .index = index, .lhs = of(values)});
}

Expr unsqueeze(const Expr& values, uint32_t axis) {
    auto shape = values.shape();
    if (axis > shape.size())
        throw std::invalid_argument("tensor axis is out of range");
    shape.insert(shape.begin() + axis, 1);
    staticElements(shape);
    return make({.kind = Kind::unsqueeze, .shape = std::move(shape), .type = values.dtype(),
                 .axis = axis, .lhs = of(values)});
}

Expr reshape(const Expr& values, Shape shape) {
    const auto dynamic = [](const Shape& extents) {
        Shape codes;
        std::ranges::copy_if(extents, std::back_inserter(codes), isDynamic);
        std::ranges::sort(codes);
        return codes;
    };
    if (staticElements(shape) != staticElements(values.shape()) || dynamic(shape) != dynamic(values.shape()))
        throw std::invalid_argument("reshape must preserve the number of elements");
    if (shape == values.shape())
        return values;
    return make({.kind = Kind::reshape, .shape = std::move(shape), .type = values.dtype(), .lhs = of(values)});
}

Expr permute(const Expr& values, std::span<const uint32_t> axes) {
    const auto& source = values.shape();
    std::vector<uint32_t> order(axes.begin(), axes.end());
    auto sorted = order;
    std::ranges::sort(sorted);
    std::vector<uint32_t> identity(source.size());
    std::iota(identity.begin(), identity.end(), 0u);
    if (sorted != identity)
        throw std::invalid_argument("permute needs each axis exactly once");
    if (order == identity)
        return values;
    Shape shape;
    for (auto axis : order)
        shape.push_back(source[axis]);
    return make({.kind = Kind::permute, .shape = std::move(shape), .type = values.dtype(), .lhs = of(values),
                 .axes = std::move(order)});
}

Expr transpose(const Expr& values, uint32_t first, uint32_t second) {
    std::vector<uint32_t> axes(values.shape().size());
    std::iota(axes.begin(), axes.end(), 0u);
    if (first >= axes.size() || second >= axes.size())
        throw std::invalid_argument("tensor axis is out of range");
    std::swap(axes[first], axes[second]);
    return permute(values, axes);
}

Expr sum(const Expr& values, uint32_t axis) { return reduce(Op::sum, values, axis); }
Expr sum_valid(const Expr& values, uint32_t axis, const Expr& lengths) {
    const auto& input = values.shape();
    auto shape = removeAxis(input, axis);
    if (isDynamic(input[axis]) || lengths.dtype() != DType::uint32 ||
        lengths.shape() != Shape(input.begin(), input.begin() + axis))
        throw std::invalid_argument("bounded sum needs a static axis and one uint32 length per leading index");
    return make({.kind = Kind::reduce, .shape = std::move(shape), .type = values.dtype(),
                 .op = Op::sumValid, .axis = axis, .lhs = of(values), .rhs = of(lengths)});
}
Expr mean(const Expr& values, uint32_t axis) { return reduce(Op::mean, values, axis); }
Expr amax(const Expr& values, uint32_t axis) { return reduce(Op::max, values, axis); }
Expr amin(const Expr& values, uint32_t axis) { return reduce(Op::min, values, axis); }
Expr norm(const Expr& values, uint32_t axis) { return reduce(Op::norm, values, axis); }

static Expr scatterReduce(const Expr& indices, const Expr& values, uint32_t size, Op op) {
    requireIndices(indices.dtype());
    tensorElementBytes(values.dtype());
    if (indices.shape().size() > values.shape().size() ||
        !std::equal(indices.shape().begin(), indices.shape().end(), values.shape().begin()))
        throw std::invalid_argument("scatter indices must match the leading shape of the values");
    Shape shape{size};
    shape.insert(shape.end(), values.shape().begin() + indices.shape().size(), values.shape().end());
    staticElements(shape);
    auto contributions = adopt(of(values), DType::float32);
    const auto type = contributions->type;
    return make({.kind = Kind::scatter, .shape = std::move(shape), .type = type,
                 .op = op, .lhs = of(indices), .rhs = std::move(contributions)});
}

Expr scatter_sum(const Expr& indices, const Expr& values, uint32_t size) {
    return scatterReduce(indices, values, size, Op::add);
}

Expr scatter_min(const Expr& indices, const Expr& values, uint32_t size) {
    return scatterReduce(indices, values, size, Op::minimum);
}

Expr scatter_max(const Expr& indices, const Expr& values, uint32_t size) {
    return scatterReduce(indices, values, size, Op::maximum);
}

Expr matmul(const Expr& lhs, const Expr& rhs) {
    const auto& a = lhs.shape();
    const auto& b = rhs.shape();
    if (a.empty() || b.empty())
        throw std::invalid_argument("matmul operands need at least one axis");
    const bool rowVector = a.size() == 1, columnVector = b.size() == 1;
    const Shape batchA(a.begin(), a.end() - (rowVector ? 1 : 2));
    const Shape batchB(b.begin(), b.end() - (columnVector ? 1 : 2));
    Contraction spec{.extents = broadcast(batchA, batchB)};
    const auto rank = uint32_t(spec.extents.size());
    const auto inner = a.back();
    if (inner != (columnVector ? b.front() : b[b.size() - 2]))
        throw std::invalid_argument("matmul inner extents differ");
    const uint32_t row = rank, contracted = rank + 1, column = rank + 2;
    spec.extents.insert(spec.extents.end(), {rowVector ? 1u : a[a.size() - 2], inner, columnVector ? 1u : b.back()});
    for (auto label = uint32_t(rank - batchA.size()); label < rank; ++label)
        spec.lhs.push_back(label);
    if (!rowVector)
        spec.lhs.push_back(row);
    spec.lhs.push_back(contracted);
    for (auto label = uint32_t(rank - batchB.size()); label < rank; ++label)
        spec.rhs.push_back(label);
    spec.rhs.push_back(contracted);
    if (!columnVector)
        spec.rhs.push_back(column);
    for (uint32_t label = 0; label < rank; ++label)
        spec.out.push_back(label);
    if (!rowVector)
        spec.out.push_back(row);
    if (!columnVector)
        spec.out.push_back(column);
    return contract(lhs, &rhs, std::move(spec));
}

Expr einsum(std::string_view subscripts, std::span<const Expr> operands) {
    std::string text;
    std::ranges::copy_if(subscripts, std::back_inserter(text), [](char c) { return !std::isspace((unsigned char)c); });
    const auto arrow = text.find("->");
    std::vector<std::string> terms;
    const auto operandText = text.substr(0, arrow);
    for (size_t begin = 0;;) {
        const auto comma = operandText.find(',', begin);
        terms.push_back(operandText.substr(begin, comma - begin));
        if (comma == std::string::npos)
            break;
        begin = comma + 1;
    }
    if (operands.empty() || terms.size() != operands.size())
        throw std::invalid_argument("einsum needs one subscript term per operand");

    struct Term { std::string before, after; bool ellipsis = false; };
    const auto parse = [](const std::string& term) {
        Term parsed;
        const auto dots = term.find("...");
        parsed.ellipsis = dots != std::string::npos;
        parsed.before = term.substr(0, dots);
        if (parsed.ellipsis)
            parsed.after = term.substr(dots + 3);
        for (const auto* part : {&parsed.before, &parsed.after})
            if (!std::ranges::all_of(*part, [](char c) { return std::isalpha((unsigned char)c); }))
                throw std::invalid_argument("einsum subscripts use letters and at most one ellipsis per term");
        return parsed;
    };
    std::vector<Term> parsed;
    uint32_t ellipsisRank = 0;
    for (size_t k = 0; k < terms.size(); ++k) {
        parsed.push_back(parse(terms[k]));
        const auto explicitAxes = parsed.back().before.size() + parsed.back().after.size();
        const auto rank = operands[k].shape().size();
        if (parsed.back().ellipsis ? explicitAxes > rank : explicitAxes != rank)
            throw std::invalid_argument("einsum subscript rank does not match its operand");
        if (parsed.back().ellipsis)
            ellipsisRank = std::max(ellipsisRank, uint32_t(rank - explicitAxes));
    }

    // Labels 0 to ellipsisRank - 1 are broadcast axes. Letters follow in order of appearance.
    std::map<char, uint32_t> letters;
    std::map<char, uint32_t> uses;
    Shape extents(ellipsisRank, 1);
    const auto label = [&](char letter) {
        auto [found, inserted] = letters.try_emplace(letter, uint32_t(extents.size()));
        if (inserted)
            extents.push_back(1);
        return found->second;
    };
    std::vector<std::vector<uint32_t>> labels(operands.size());
    for (size_t k = 0; k < operands.size(); ++k) {
        const auto& shape = operands[k].shape();
        const auto& term = parsed[k];
        for (char c : term.before) {
            labels[k].push_back(label(c));
            ++uses[c];
        }
        const auto broadcastAxes = uint32_t(shape.size() - term.before.size() - term.after.size());
        for (auto axis = ellipsisRank - broadcastAxes; axis < ellipsisRank; ++axis)
            labels[k].push_back(axis);
        for (char c : term.after) {
            labels[k].push_back(label(c));
            ++uses[c];
        }
        for (size_t axis = 0; axis < shape.size(); ++axis) {
            auto& extent = extents[labels[k][axis]];
            if (shape[axis] != 1 && extent != 1 && extent != shape[axis])
                throw std::invalid_argument("einsum extents differ for one label");
            if (shape[axis] != 1)
                extent = shape[axis];
        }
    }

    std::vector<uint32_t> out;
    if (arrow != std::string::npos) {
        const auto result = parse(text.substr(arrow + 2));
        for (char c : result.before + (result.ellipsis ? std::string(1, '.') : std::string()) + result.after) {
            if (c == '.') {
                for (uint32_t axis = 0; axis < ellipsisRank; ++axis)
                    out.push_back(axis);
            } else if (auto found = letters.find(c); found != letters.end()) {
                out.push_back(found->second);
            } else {
                throw std::invalid_argument("einsum output labels must appear in an operand");
            }
        }
    } else {
        for (uint32_t axis = 0; axis < ellipsisRank; ++axis)
            out.push_back(axis);
        for (const auto& [c, count] : uses)
            if (count == 1)
                out.push_back(letters.at(c));
    }

    if (operands.size() == 1)
        return contract(operands[0], nullptr, {.lhs = labels[0], .out = out, .extents = extents});
    Expr result = operands[0];
    auto current = labels[0];
    for (size_t k = 1; k < operands.size(); ++k) {
        std::vector<uint32_t> keep;
        if (k + 1 == operands.size()) {
            keep = out;
        } else {
            for (const auto* source : {&current, &labels[k]})
                for (auto id : *source) {
                    const bool later = std::ranges::find(out, id) != out.end() ||
                        std::any_of(labels.begin() + k + 1, labels.end(),
                                    [&](const auto& other) { return std::ranges::find(other, id) != other.end(); });
                    if (later && std::ranges::find(keep, id) == keep.end())
                        keep.push_back(id);
                }
        }
        result = contract(result, &operands[k], {.lhs = current, .rhs = labels[k], .out = keep, .extents = extents});
        current = std::move(keep);
    }
    return result;
}

std::vector<Expr> vjp(std::span<const Expr> outputs, std::span<const Expr> wrt,
                      std::span<const Expr> cotangents) {
    if (outputs.empty() || outputs.size() != cotangents.size())
        throw std::invalid_argument("vjp requires one cotangent per output");
    for (const auto& target : wrt) {
        requireFloating(target.dtype(), "vjp");
        if (of(target)->kind != Kind::input && of(target)->kind != Kind::parameter)
            throw std::invalid_argument("vjp targets must be tensor inputs or scalar parameters");
    }

    const auto unbroadcast = [](Expr value, const Shape& shape) {
        // The adjoint of a set of column selects is a sum of inserts.
        // Emit the row together before reducing broadcast axes so all its
        // components can share the same intermediate expressions.
        const auto& node = of(value);
        if (value.shape() != shape && node->type == DType::float32 && node->kind == Kind::binary &&
            node->op == Op::add && node->rhs->kind == Kind::insert && node->rhs->axis + 1 == value.shape().size() &&
            value.shape().back() <= 16)
            value = materialize(value);
        const auto extra = value.shape().size() - shape.size();
        for (size_t i = 0; i < extra; ++i)
            value = sum(value, 0);
        for (uint32_t axis = 0; axis < shape.size(); ++axis)
            if (shape[axis] == 1 && value.shape()[axis] != 1)
                value = unsqueeze(sum(value, axis), axis);
        return value;
    };

    std::vector<NodePtr> order;
    std::unordered_set<const ExprNode*> visited;
    const auto visit = [&](auto&& walk, const NodePtr& node) -> void {
        if (!node || !isFloating(node->type) || !visited.insert(node.get()).second)
            return;
        walk(walk, node->lhs);
        walk(walk, node->rhs);
        walk(walk, node->third);
        order.push_back(node);
    };
    std::unordered_map<const ExprNode*, Expr> adjoints;
    const auto add = [&](const NodePtr& node, const Expr& value) {
        if (node->kind == Kind::constant || node->kind == Kind::literal || node->kind == Kind::extent ||
            !isFloating(node->type))
            return;
        if (node->shape != value.shape())
            throw std::logic_error("tensor adjoint does not match its operand shape");
        auto [it, inserted] = adjoints.try_emplace(node.get(), value);
        if (!inserted)
            it->second = it->second + value;
    };
    for (size_t i = 0; i < outputs.size(); ++i) {
        requireFloating(outputs[i].dtype(), "vjp");
        requireFloating(cotangents[i].dtype(), "vjp");
        if (outputs[i].shape() != cotangents[i].shape())
            throw std::invalid_argument("vjp cotangents must have the exact shape of their outputs");
        visit(visit, of(outputs[i]));
        add(of(outputs[i]), cotangents[i]);
    }

    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const auto& node = *it;
        const auto found = adjoints.find(node.get());
        if (found == adjoints.end())
            continue;
        const Expr g = found->second;
        const Expr y = wrap(node);
        const Expr a = node->lhs ? wrap(node->lhs) : Expr(0.f), b = node->rhs ? wrap(node->rhs) : Expr(0.f);
        switch (node->kind) {
        case Kind::binary: {
            const auto lhs = [&](const Expr& value) { add(node->lhs, unbroadcast(value, a.shape())); };
            const auto rhs = [&](const Expr& value) { add(node->rhs, unbroadcast(value, b.shape())); };
            switch (node->op) {
            case Op::add: lhs(g); rhs(g); break;
            case Op::subtract: lhs(g); rhs(-g); break;
            case Op::multiply: lhs(g * b); rhs(g * a); break;
            case Op::divide: {
                const auto scaled = g / b;
                lhs(scaled);
                rhs(-scaled * y);
                break;
            }
            case Op::maximum: {
                const auto mask = less(a, b);
                lhs(g * (1.f - mask));
                rhs(g * mask);
                break;
            }
            case Op::minimum: {
                const auto mask = less(b, a);
                lhs(g * (1.f - mask));
                rhs(g * mask);
                break;
            }
            case Op::power:
                lhs(g * b * pow(a, b - 1.f));
                rhs(g * y * log(where(greater(a, 0.f), a, 1.f)));
                break;
            case Op::atan2: {
                const auto scale = g / maximum(1e-12f, a * a + b * b);
                lhs(scale * b);
                rhs(-(scale * a));
                break;
            }
            default: break; // Comparisons are locally constant.
            }
            break;
        }
        case Kind::unary:
            switch (node->op) {
            case Op::negate: add(node->lhs, -g); break;
            case Op::sqrt: add(node->lhs, 0.5f * g / maximum(1e-12f, y)); break;
            case Op::exp: add(node->lhs, g * y); break;
            case Op::log: add(node->lhs, g / a); break;
            case Op::sin: add(node->lhs, g * cos(a)); break;
            case Op::cos: add(node->lhs, -(g * sin(a))); break;
            case Op::tanh: add(node->lhs, g * (1.f - y * y)); break;
            case Op::abs: add(node->lhs, g * (less(0.f, a) - less(a, 0.f))); break;
            default: break; // floor
            }
            break;
        case Kind::choose:
            add(node->lhs, unbroadcast(where(wrap(node->third), g, 0.f), a.shape()));
            add(node->rhs, unbroadcast(where(wrap(node->third), 0.f, g), b.shape()));
            break;
        case Kind::cast:
            add(node->lhs, g);
            break;
        case Kind::concat:
            add(node->lhs, make({.kind = Kind::slice, .shape = a.shape(), .type = g.dtype(),
                                 .axis = node->axis, .index = 0, .lhs = of(g)}));
            add(node->rhs, make({.kind = Kind::slice, .shape = b.shape(), .type = g.dtype(),
                                 .axis = node->axis, .index = a.shape()[node->axis], .lhs = of(g)}));
            break;
        case Kind::slice: {
            // Scatter the slice's cotangent back into its original interval.
            const auto axis = node->axis;
            const auto padding = [&](uint32_t width) {
                auto shape = a.shape();
                shape[axis] = width;
                return fill(shape, 0, g.dtype());
            };
            std::vector<Expr> parts;
            if (node->index) parts.push_back(padding(node->index));
            parts.push_back(g);
            const auto end = node->index + g.shape()[axis];
            if (end < a.shape()[axis]) parts.push_back(padding(a.shape()[axis] - end));
            add(node->lhs, concat(parts, int32_t(axis)));
            break;
        }
        case Kind::gather:
            add(node->lhs, scatter_sum(b, g, a.shape().front()));
            break;
        case Kind::scatter: {
            auto gradient = gather(g, a);
            if (node->op != Op::add) {
                const auto mask = equal(b, gather(y, a));
                const auto ties = gather(scatter_sum(a, mask, y.shape().front()), a);
                gradient = gradient * mask / maximum(ties, 1.f);
            }
            add(node->rhs, gradient);
            break;
        }
        case Kind::select:
            add(node->lhs, make({.kind = Kind::insert, .shape = a.shape(), .type = g.dtype(),
                                 .axis = node->axis, .index = node->index, .lhs = of(g)}));
            break;
        case Kind::insert:
        case Kind::unsqueeze:
            add(node->lhs, select(g, node->axis, node->index));
            break;
        case Kind::reshape:
            add(node->lhs, reshape(g, a.shape()));
            break;
        case Kind::permute:
            add(node->lhs, permute(g, inversePermutation(node->axes)));
            break;
        case Kind::reduce: {
            const auto spread = [&](const Expr& value) { return unsqueeze(value, node->axis) + fill(a.shape(), 0); };
            switch (node->op) {
            case Op::sum: add(node->lhs, spread(g)); break;
            case Op::sumValid: {
                std::vector<uint32_t> indices(a.shape()[node->axis]);
                std::iota(indices.begin(), indices.end(), 0u);
                auto valid = less(constant({uint32_t(indices.size())}, std::span<const uint32_t>(indices)),
                                  unsqueeze(b, node->axis));
                while (valid.shape().size() < a.shape().size())
                    valid = unsqueeze(valid, valid.shape().size());
                add(node->lhs, where(valid, spread(g), 0.f));
                break;
            }
            case Op::mean: add(node->lhs, spread(g / extentOf(a.shape()[node->axis]))); break;
            case Op::norm: {
                const auto safe = y + (1.f - less(0.f, y));
                add(node->lhs, a * unsqueeze(g / safe, node->axis));
                break;
            }
            default: { // max and min share the derivative among ties.
                const auto mask = equal(a, unsqueeze(y, node->axis));
                add(node->lhs, mask * unsqueeze(g / sum(mask, node->axis), node->axis));
                break;
            }
            }
            break;
        }
        case Kind::contract: {
            const auto& spec = *node->contraction;
            const auto gradient = [&](const std::vector<uint32_t>& labels, const Shape& shape,
                                      const Expr* other, const std::vector<uint32_t>& otherLabels) {
                Contraction adjoint{.lhs = spec.out, .rhs = otherLabels, .extents = spec.extents};
                for (size_t axis = 0; axis < labels.size(); ++axis) {
                    if (shape[axis] == 1 && spec.extents[labels[axis]] != 1) {
                        // A broadcast axis sums its contributions into a fresh unit label.
                        adjoint.out.push_back(uint32_t(adjoint.extents.size()));
                        adjoint.extents.push_back(1);
                    } else {
                        adjoint.out.push_back(labels[axis]);
                    }
                }
                return contract(g, other, std::move(adjoint));
            };
            if (spec.binary) {
                add(node->lhs, gradient(spec.lhs, a.shape(), &b, spec.rhs));
                add(node->rhs, gradient(spec.rhs, b.shape(), &a, spec.lhs));
            } else {
                add(node->lhs, gradient(spec.lhs, a.shape(), nullptr, {}));
            }
            break;
        }
        case Kind::materialize:
            add(node->lhs, materialize(g));
            break;
        case Kind::input:
        case Kind::parameter:
        case Kind::constant:
        case Kind::literal:
        case Kind::gridIndex:
        case Kind::extent:
            break;
        }
    }

    std::vector<Expr> gradients;
    gradients.reserve(wrt.size());
    for (const auto& target : wrt) {
        const auto found = adjoints.find(of(target).get());
        gradients.push_back(cast(found == adjoints.end() ? fill(target.shape(), 0) : found->second, target.dtype()));
    }
    return gradients;
}

Expr grad(const Expr& loss, const Expr& wrt) {
    const Expr one(1.f);
    return vjp({&loss, 1}, {&wrt, 1}, {&one, 1}).front();
}

namespace {

std::string literal(uint64_t number) { return std::to_string(number) + "u"; }

enum class Num { real, sint, uint };

Num numOf(DType type) {
    return isFloating(type) ? Num::real : type == DType::int32 ? Num::sint : Num::uint;
}

uint32_t scatterIdentity(Op op, DType type) {
    if (op == Op::add) return 0;
    const bool lowest = op == Op::maximum;
    if (isFloating(type)) return lowest ? 0xff800000u : 0x7f800000u;
    if (type == DType::int32) return lowest ? 0x80000000u : 0x7fffffffu;
    if (lowest) return 0;
    return type == DType::uint8 ? 255u : UINT32_MAX;
}

// GLSL type of a value held in registers. Narrow values use 32-bit operations.
const char* computeType(DType type) {
    switch (numOf(type)) {
    case Num::real: return "float";
    case Num::sint: return "int";
    default: return "uint";
    }
}

const char* storageType(DType type) {
    switch (type) {
    case DType::float16: return "float16_t";
    case DType::bfloat16: return "uint16_t";
    case DType::uint8: return "uint8_t";
    default: return computeType(type);
    }
}

const char* zero(DType type) {
    switch (numOf(type)) {
    case Num::real: return "0.0";
    case Num::sint: return "0";
    default: return "0u";
    }
}

// Scratch buffers use full-width values for intermediates and atomic accumulators.
DType scratchType(DType type) {
    if (isFloating(type))
        return DType::float32;
    return type == DType::uint8 ? DType::uint32 : type;
}

using Extents = std::map<uint32_t, uint32_t>;

Shape resolve(const Shape& shape, const Extents& extents) {
    Shape result;
    for (auto extent : shape)
        result.push_back(isDynamic(extent) ? extents.at(extent) : extent);
    return result;
}

std::array<uint32_t, 3> groupsFor(uint32_t count) {
    const auto groups = (count - 1) / workgroupSize + 1;
    if (groups <= maxGroups)
        return {groups, 1, 1};
    return {maxGroups, (groups - 1) / maxGroups + 1, 1};
}

struct Layout {
    Shape shape;
    Shape strides; // Packed strides of a static shape.
    uint32_t size = 0; // Element count of a static shape.
    bool dynamic = false;
    explicit Layout(Shape extents) : shape(std::move(extents)), dynamic(hasDynamic(shape)) {
        auto count = staticElements(shape);
        if (!dynamic) {
            strides = packedStrides(shape);
            size = count;
        }
    }
};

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

uint32_t axisIndex(uint32_t index, const Layout& input, uint32_t axis, uint32_t fixed) {
    const auto stride = input.strides[axis];
    return index / stride * (stride * input.shape[axis]) + fixed * stride + index % stride;
}

} // namespace

std::string ElementEmitter::helpers() {
    return "float hf_pow(float a, float b) {\n"
           "    if (b == 0.0) return 1.0;\n"
           "    if (b == 1.0) return a;\n"
           "    if (b == 2.0) return a * a;\n"
           "    float m = exp2(b * log2(abs(a)));\n"
           "    if (a >= 0.0 || isnan(a)) return m;\n"
           "    if (floor(b) != b) return uintBitsToFloat(0x7fc00000u);\n"
           "    return mod(b, 2.0) == 1.0 ? -m : m;\n"
           "}\n";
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
        size_t a = 0, b = 0, c = 0;
        Op op;
        double value;
        uint32_t axis, index;
        size_t scratchSlot = 0;
        uint32_t partialCount = 0; // Static number of packed partials per output in scratchSlot.
        std::optional<size_t> runtimeReduction;
        std::shared_ptr<const std::vector<uint32_t>> data;
        std::vector<uint32_t> axes;
        std::shared_ptr<const Contraction> contraction;
    };

    // Intermediate storage. Dynamic slots grow on demand and keep earlier buffers, which
    // pending submissions and sequences may still use, until the program is released.
    struct Scratch {
        Layout layout;
        size_t elementBytes;
        mutable BufferRegion region{};
    };

    struct Stage {
        struct Binding {
            size_t slot;
            DType type;
            ComputeAccess access;
        };
        std::vector<Binding> bindings;
        std::vector<uint32_t> pushWords;
        std::set<size_t> fusedConcats;
        std::string source;
        ComputePipeline* pipeline = nullptr;
        std::optional<size_t> runtimeReduction; // A partial-producing stage expanded at bind time.
        bool combinesPartials = false;
        Layout domain{{}};
        std::array<uint32_t, 3> groups{};
    };

    struct Invocation {
        std::vector<ComputeBinding> bindings;
        std::vector<uint32_t> constants;
        std::array<uint32_t, 3> groups;
        ComputePipeline* pipeline = nullptr;

        ComputeDispatch dispatch(BufferRegion indirect = {}) const {
            return {pipeline, bindings, std::as_bytes(std::span(constants)), groups, indirect};
        }
    };

    uint32_t inputBuffers = 0, pushWords = 0;
    std::vector<Input> inputs;
    std::vector<Instruction> instructions;
    std::vector<size_t> outputs;
    // Dynamic extent codes. Push word pushWords + k carries the bound value of symbols[k].
    std::vector<uint32_t> symbols;
    std::unique_ptr<ResourceGroup> resources;
    std::vector<Scratch> scratch;
    mutable std::mutex scratchMutex;
    std::vector<Stage> stages;
    std::vector<size_t> runtimeReductions; // Instruction IDs, in execution order.

    // Within a partial pass these words hold its input and output widths.
    // Consumers read the last output width, or zero for a fused reduction.
    uint32_t reductionWord(size_t reduction) const { return pushWords + symbols.size() + 2 * reduction; }

    uint32_t symbolWord(uint32_t extent) const {
        auto found = std::ranges::find(symbols, extent);
        if (found == symbols.end())
            throw std::logic_error("unregistered dynamic tensor extent");
        return pushWords + uint32_t(found - symbols.begin());
    }

    void addSymbols(const Shape& shape) {
        for (auto extent : shape)
            if (isDynamic(extent) && std::ranges::find(symbols, extent) == symbols.end())
                symbols.push_back(extent);
    }

    template<class Submit>
    auto withCommands(std::span<const Argument> inputs, std::span<const TensorView> outputs, Submit submit) const {
        requireFrameBindings(inputs, outputs);
        auto invocations = bind(inputs, outputs);
        std::vector<ComputeDispatch> commands;
        commands.reserve(invocations.size());
        for (const auto& invocation : invocations)
            commands.push_back(invocation.dispatch());
        return submit(commands);
    }

    size_t lower(const ExprNode& node, std::unordered_map<const ExprNode*, size_t>& values,
                 const std::unordered_map<const ExprNode*, size_t>& args) {
        if (auto found = values.find(&node); found != values.end())
            return found->second;
        Instruction step{.kind = node.kind, .layout = Layout(node.shape), .type = node.type, .op = node.op,
                         .value = node.value, .axis = node.axis, .index = node.index, .data = node.data,
                         .axes = node.axes, .contraction = node.contraction};
        if (node.lhs)
            step.a = lower(*node.lhs, values, args);
        if (node.rhs)
            step.b = lower(*node.rhs, values, args);
        if (node.third)
            step.c = lower(*node.third, values, args);
        if (node.kind == Kind::input || node.kind == Kind::parameter) {
            auto found = args.find(&node);
            if (found == args.end())
                throw std::invalid_argument("missing declaration for tensor input " + node.name);
            step.a = found->second;
        }
        addSymbols(node.shape);
        if (node.kind == Kind::extent)
            addSymbols({node.axis});
        if (node.contraction)
            addSymbols(node.contraction->extents);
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
            // Values emitted outside a block stay in scope inside it.
            Scope nested() const { return {indent + "    ", values}; }
        };

        const Impl& program;
        std::ostringstream body;
        std::map<size_t, Stage::Binding> bindings;
        std::set<uint32_t> words;
        std::set<size_t> fusedConcats;
        bool insideConcat = false, unrolling = false;
        size_t variableCount = 0;
        bool usesPow = false, usesHalfCast = false, usesBFloat = false, usesFloatAtomicAdd = false;

        explicit ShaderEmitter(const Impl& program) : program(program) {}

        // Scratch identities are private to the plan. Dense local names let
        // identical stages for different colors share a compiled pipeline.
        std::unordered_map<size_t, size_t> scratchNames;
        size_t bufferName(size_t slot) {
            auto first = program.inputBuffers + program.outputs.size();
            if (slot < first) return slot;
            return first + scratchNames.try_emplace(slot, scratchNames.size()).first->second;
        }

        std::string buffer(size_t slot, DType type, ComputeAccess access) {
            bindings.try_emplace(slot, Stage::Binding{slot, type, access});
            return "b" + std::to_string(bufferName(slot)) + ".data";
        }

        std::string load(size_t slot, DType type, const std::string& offset) {
            auto element = buffer(slot, type, ComputeAccess::read) + "[" + offset + "]";
            switch (type) {
            case DType::float16: return "float(" + element + ")";
            case DType::bfloat16: return "uintBitsToFloat(uint(" + element + ") << 16u)";
            case DType::uint8: return "uint(" + element + ")";
            default: return element;
            }
        }

        std::string toStorage(DType type, const std::string& value) {
            switch (type) {
            case DType::float16: return "float16_t(" + value + ")";
            case DType::bfloat16:
                usesBFloat = true;
                return "uint16_t(hf_bfloat(" + value + "))";
            case DType::uint8: return "uint8_t(" + value + ")";
            default: return value;
            }
        }

        static std::string wrapByte(DType type, const std::string& value) {
            return type == DType::uint8 ? "((" + value + ") & 255u)" : value;
        }

        std::string push(uint32_t word) {
            words.insert(word);
            return "args.p" + std::to_string(word);
        }

        std::string extent(uint32_t value) {
            return isDynamic(value) ? push(program.symbolWord(value)) : literal(value);
        }

        std::string product(const Shape& shape, size_t begin, size_t end) {
            uint64_t constant = 1;
            std::vector<std::string> terms;
            for (auto axis = begin; axis < end; ++axis) {
                if (isDynamic(shape[axis]))
                    terms.push_back(push(program.symbolWord(shape[axis])));
                else
                    constant *= shape[axis];
            }
            if (terms.empty())
                return literal(constant);
            if (constant != 1)
                terms.push_back(literal(constant));
            std::string result = terms.front();
            for (size_t k = 1; k < terms.size(); ++k)
                result += " * " + terms[k];
            return terms.size() == 1 ? result : "(" + result + ")";
        }

        std::string stride(const Layout& layout, size_t axis) {
            return product(layout.shape, axis + 1, layout.shape.size());
        }

        std::string count(const Layout& layout) { return product(layout.shape, 0, layout.shape.size()); }

        // Preserve the two coordinates of a flattened row/column index.
        // Splitting it again should recover the original expressions, so that
        // broadcasts and gathers share values across vector components.
        using IndexPair = std::pair<std::string, std::string>;
        std::map<IndexPair, IndexPair> packed;

        std::string pack(const std::string& row, const std::string& width, const std::string& col) {
            if (width == "1u") return row;
            auto index = "(" + row + " * " + width + " + " + col + ")";
            packed[{index, width}] = {row, col};
            return index;
        }

        IndexPair split(const std::string& index, const std::string& width) {
            if (width == "1u") return {index, "0u"};
            if (auto it = packed.find({index, width}); it != packed.end()) return it->second;
            return {"(" + index + " / " + width + ")", "(" + index + " % " + width + ")"};
        }

        // The index is always an element of the layout, so the outer axis needs no modulus.
        std::string coordinate(const std::string& index, const Layout& layout, size_t axis) {
            auto step = stride(layout, axis);
            auto value = split(index, step).first;
            return axis == 0 ? value : split(value, extent(layout.shape[axis])).second;
        }

        // Map logical coordinates to a strided view. Omitting the reduction
        // axis gives the base of a row, including for transposed inputs.
        std::string inputOffset(const Input& input, const Layout& domain, const std::string& index,
                                uint32_t omitted = UINT32_MAX) {
            std::string offset;
            for (uint32_t axis = 0; axis < input.layout.shape.size(); ++axis) {
                if (axis == omitted || input.layout.shape[axis] == 1) continue;
                if (!offset.empty()) offset += " + ";
                offset += coordinate(index, domain, axis > omitted ? axis - 1 : axis) + " * " + push(input.pushOffset + axis);
            }
            return offset.empty() ? "0u" : offset;
        }

        std::string broadcastIndex(const std::string& index, const Layout& output, const Layout& input) {
            if (input.shape == output.shape)
                return index;
            const auto shift = output.shape.size() - input.shape.size();
            // Peel off trailing axes, then repack only non-broadcast ones.
            auto remaining = index;
            std::vector<std::string> coordinates(input.shape.size());
            for (size_t axis = input.shape.size(); axis-- > 0;) {
                auto [row, column] = split(remaining, extent(output.shape[axis + shift]));
                coordinates[axis] = axis + shift == 0 ? remaining : column;
                remaining = row;
            }
            std::string result;
            for (size_t axis = 0; axis < input.shape.size(); ++axis) {
                if (input.shape[axis] == 1) continue;
                result = result.empty() ? coordinates[axis] : pack(result, extent(input.shape[axis]), coordinates[axis]);
            }
            return result.empty() ? "0u" : result;
        }

        // Introduce an axis at a fixed index, keeping the coordinates on the other axes.
        std::string axisIndex(const std::string& index, const Layout& input, uint32_t axis, const std::string& fixed) {
            const auto step = stride(input, axis);
            const auto band = product(input.shape, axis, input.shape.size());
            if (step == "1u")
                return pack(index, band, fixed);
            return "(" + index + " / " + step + " * " + band + " + " + fixed + " * " + step +
                   " + " + index + " % " + step + ")";
        }

        void line(const Scope& scope, const std::string& statement) {
            body << scope.indent << statement << "\n";
        }

        std::string temporary() { return "v" + std::to_string(variableCount++); }

        const Instruction& at(size_t id) const { return program.instructions[id]; }

        std::string binaryCode(Op op, Num num, const std::string& a, const std::string& b) {
            switch (op) {
            case Op::add: return a + " + " + b;
            case Op::subtract: return a + " - " + b;
            case Op::multiply: return a + " * " + b;
            case Op::divide:
                if (num == Num::real)
                    return a + " / " + b;
                if (num == Num::uint)
                    return "(" + b + " == 0u ? 0u : " + a + " / " + b + ")";
                return "(" + b + " == 0 ? 0 : (" + b + " == -1 ? -" + a + " : " + a + " / " + b + "))";
            case Op::maximum: return "(" + a + " < " + b + " ? " + b + " : " + a + ")";
            case Op::minimum: return "(" + b + " < " + a + " ? " + b + " : " + a + ")";
            case Op::power:
                usesPow = true;
                return "hf_pow(" + a + ", " + b + ")";
            case Op::atan2:
                return "(" + b + " != 0.0 ? atan(" + a + ", " + b + ") : (" + a +
                       " > 0.0 ? 1.57079632679 : (" + a + " < 0.0 ? -1.57079632679 : 0.0)))";
            case Op::less: return "(" + a + " < " + b + " ? 1.0 : 0.0)";
            case Op::equal: return "(" + a + " == " + b + " ? 1.0 : 0.0)";
            default: throw std::logic_error("unknown binary tensor operation");
            }
        }

        std::string castCode(const std::string& x, DType from, DType to) {
            const auto source = numOf(from), target = numOf(to);
            if (to == DType::uint8) {
                if (source == Num::real)
                    return "(isnan(" + x + ") ? 0u : uint(clamp(" + x + ", 0.0, 255.0)))";
                return wrapByte(to, "uint(" + x + ")");
            }
            if (source == Num::real && target == Num::sint)
                return "(isnan(" + x + ") ? 0 : int(clamp(" + x + ", -2147483648.0, 2147483520.0)))";
            if (source == Num::real && target == Num::uint)
                return "(isnan(" + x + ") ? 0u : uint(clamp(" + x + ", 0.0, 4294967040.0)))";
            if (target != Num::real)
                return std::string(computeType(to)) + "(" + x + ")";
            const auto value = source == Num::real ? x : "float(" + x + ")";
            if (to == DType::float16) {
                usesHalfCast = true;
                return "hf_half(" + value + ")";
            }
            if (to == DType::bfloat16) {
                usesBFloat = true;
                return "uintBitsToFloat(hf_bfloat(" + value + ") << 16u)";
            }
            return value;
        }

        // Accumulate an interval of the original axis or of a previous pass's packed partials.
        std::string reduceRange(const Instruction& step, const std::string& row, const std::string& start,
                                const std::string& end, Scope& scope, const std::string& partialWidth = {}) {
            const auto num = numOf(step.type);
            std::string initial = zero(step.type);
            if (step.op == Op::max)
                initial = num == Num::real ? "uintBitsToFloat(0xff800000u)" : num == Num::sint ? "int(0x80000000u)" : "0u";
            else if (step.op == Op::min)
                initial = num == Num::real ? "uintBitsToFloat(0x7f800000u)" : num == Num::sint ? "0x7fffffff" : "0xffffffffu";
            const auto& source = at(step.a);
            const Input* view = partialWidth.empty() && step.runtimeReduction && source.kind == Kind::input
                ? &program.inputs[source.a] : nullptr;
            std::string base;
            if (view) {
                base = temporary();
                line(scope, "uint " + base + " = " + inputOffset(*view, step.layout, row, step.axis) + ";");
            }
            const auto acc = temporary(), k = temporary();
            line(scope, std::string(computeType(step.type)) + " " + acc + " = " + initial + ";");
            auto limit = end;
            if (step.op == Op::sumValid && partialWidth.empty()) {
                auto leading = split(row, stride(source.layout, step.axis)).first;
                limit = "min(" + end + ", " + emit(step.b, leading, scope) + ")";
            }
            line(scope, "for (uint " + k + " = " + start + "; " + k + " < " + limit + "; ++" + k + ") {");
            auto inner = scope.nested();
            std::string item;
            if (!partialWidth.empty())
                item = load(step.scratchSlot, scratchType(step.type), "(" + row + " * " + partialWidth + " + " + k + ")");
            else if (view)
                item = load(view->buffer, view->type, base + " + " + k + " * " + push(view->pushOffset + step.axis));
            else
                item = emit(step.a, axisIndex(row, source.layout, step.axis, k), inner);
            if (step.op == Op::max || step.op == Op::min) {
                const auto op = step.op == Op::max ? Op::maximum : Op::minimum;
                line(inner, acc + " = " + binaryCode(op, num, acc, item) + ";");
            } else if (step.op == Op::norm && partialWidth.empty()) {
                line(inner, acc + " += " + item + " * " + item + ";");
            } else {
                line(inner, acc + " += " + item + ";");
            }
            line(scope, "}");
            return acc;
        }

        // Reduce short vectors in one traversal. Scalar work broadcast across
        // the last axis (weights, masks, etc.) is shared by all components.
        void emitVectorSum(const Instruction& step, const std::string& buffer, Scope& scope) {
            const auto& source = at(step.a);
            const auto width = source.layout.shape.back();
            const auto n = extent(source.layout.shape[1]);
            std::vector<std::string> sums;
            for (uint32_t c = 0; c < width; ++c) {
                sums.push_back(temporary());
                line(scope, "float " + sums.back() + " = 0.0;");
            }
            auto k = temporary();
            auto limit = step.op == Op::sumValid ? "min(" + n + ", " + emit(step.b, "i", scope) + ")" : n;
            line(scope, "for (uint " + k + " = 0u; " + k + " < " + limit + "; ++" + k + ") {");
            auto inner = scope.nested();
            auto base = pack("i", n, k);
            for (uint32_t c = 0; c < width; ++c) {
                auto value = emit(step.a, pack(base, literal(width), literal(c)), inner);
                line(inner, sums[c] + " += " + value + ";");
            }
            line(scope, "}");
            for (uint32_t c = 0; c < width; ++c)
                line(scope, buffer + "[i * " + literal(width) + " + " + literal(c) + "] = " + sums[c] + ";");
        }

        std::string emit(size_t id, const std::string& index, Scope& scope) {
            auto key = std::pair{id, index};
            if (auto found = scope.values.find(key); found != scope.values.end())
                return found->second;
            const auto& step = at(id);
            const auto type = std::string(computeType(step.type));
            auto result = temporary();
            auto assign = [&](const std::string& expression) {
                line(scope, type + " " + result + " = " + expression + ";");
            };
            switch (step.kind) {
            case Kind::constant:
                if (isFloating(step.type))
                    assign("uintBitsToFloat(" + literal(std::bit_cast<uint32_t>(float(step.value))) + ")");
                else if (step.type == DType::int32)
                    assign("int(" + literal(std::bit_cast<uint32_t>(int32_t(step.value))) + ")");
                else
                    assign(literal(uint32_t(step.value)));
                break;
            case Kind::literal:
                assign(load(step.scratchSlot, scratchType(step.type), index));
                break;
            case Kind::parameter:
                assign("uintBitsToFloat(" + push(program.inputs[step.a].pushOffset) + ")");
                break;
            case Kind::extent:
                assign("float(" + extent(step.axis) + ")");
                break;
            case Kind::input: {
                const auto& input = program.inputs[step.a];
                assign(load(input.buffer, step.type, inputOffset(input, input.layout, index)));
                break;
            }
            case Kind::unary: {
                const auto x = emit(step.a, index, scope);
                switch (step.op) {
                case Op::negate: assign("-" + x); break;
                case Op::abs: assign(numOf(step.type) == Num::uint ? x : "abs(" + x + ")"); break;
                case Op::sqrt: assign("sqrt(" + x + ")"); break;
                case Op::floor: assign("floor(" + x + ")"); break;
                case Op::exp: assign("exp(" + x + ")"); break;
                case Op::log: assign("log(" + x + ")"); break;
                case Op::sin: assign("sin(" + x + ")"); break;
                case Op::cos: assign("cos(" + x + ")"); break;
                // Large arguments overflow some driver implementations of tanh.
                case Op::tanh: assign("tanh(clamp(" + x + ", -15.0, 15.0))"); break;
                default: throw std::logic_error("unknown unary tensor operation");
                }
                break;
            }
            case Kind::binary: {
                const auto a = emit(step.a, broadcastIndex(index, step.layout, at(step.a).layout), scope);
                const auto b = emit(step.b, broadcastIndex(index, step.layout, at(step.b).layout), scope);
                assign(wrapByte(step.type, binaryCode(step.op, numOf(at(step.a).type), a, b)));
                break;
            }
            case Kind::choose: {
                const auto c = emit(step.c, broadcastIndex(index, step.layout, at(step.c).layout), scope);
                const auto a = emit(step.a, broadcastIndex(index, step.layout, at(step.a).layout), scope);
                const auto b = emit(step.b, broadcastIndex(index, step.layout, at(step.b).layout), scope);
                assign("(" + c + " != " + zero(at(step.c).type) + " ? " + a + " : " + b + ")");
                break;
            }
            case Kind::cast:
                assign(castCode(emit(step.a, index, scope), at(step.a).type, step.type));
                break;
            case Kind::select:
                result = emit(step.a, axisIndex(index, at(step.a).layout, step.axis, literal(step.index)), scope);
                break;
            case Kind::concat: {
                if (step.scratchSlot) {
                    assign(load(step.scratchSlot, scratchType(step.type), index));
                    break;
                }
                const bool nested = std::exchange(insideConcat, true);
                if (!nested) fusedConcats.insert(id);
                // Each outer row contains a contiguous band from each operand.
                const auto band = product(step.layout.shape, step.axis, step.layout.shape.size());
                const auto& left = at(step.a).layout;
                const auto& right = at(step.b).layout;
                const auto leftBand = product(left.shape, step.axis, left.shape.size());
                const auto rightBand = product(right.shape, step.axis, right.shape.size());
                const auto row = temporary(), offset = temporary();
                line(scope, "uint " + row + " = " + index + " / " + band + ";");
                line(scope, "uint " + offset + " = " + index + " % " + band + ";");
                line(scope, type + " " + result + ";");
                const auto readPart = [&](size_t part, const std::string& width, const std::string& within) {
                    auto branch = scope.nested();
                    const auto source = temporary();
                    line(branch, "uint " + source + " = " + row + " * " + width + " + " + within + ";");
                    line(branch, result + " = " + emit(part, source, branch) + ";");
                };
                line(scope, "if (" + offset + " < " + leftBand + ") {");
                readPart(step.a, leftBand, offset);
                line(scope, "} else {");
                readPart(step.b, rightBand, offset + " - " + leftBand);
                line(scope, "}");
                insideConcat = nested;
                break;
            }
            case Kind::slice: {
                const auto& input = at(step.a).layout;
                const auto inBand = product(input.shape, step.axis, input.shape.size());
                const auto outBand = product(step.layout.shape, step.axis, step.layout.shape.size());
                const auto offset = extent(step.index) + " * " + stride(input, step.axis);
                const auto source = temporary();
                line(scope, "uint " + source + " = " + index + " / " + outBand + " * " + inBand +
                            " + " + offset + " + " + index + " % " + outBand + ";");
                result = emit(step.a, source, scope);
                break;
            }
            case Kind::insert: {
                const auto step_ = stride(step.layout, step.axis);
                const auto band = product(step.layout.shape, step.axis, step.layout.shape.size());
                assign(zero(step.type));
                line(scope, "if (" + coordinate(index, step.layout, step.axis) + " == " + literal(step.index) + ") {");
                auto inside = scope.nested();
                const auto source = "(" + index + " / " + band + " * " + step_ + " + " + index + " % " + step_ + ")";
                line(inside, result + " = " + emit(step.a, source, inside) + ";");
                line(scope, "}");
                break;
            }
            case Kind::unsqueeze:
            case Kind::reshape:
                result = emit(step.a, index, scope);
                break;
            case Kind::permute: {
                const auto& source = at(step.a).layout;
                std::string offset;
                for (size_t axis = 0; axis < step.axes.size(); ++axis) {
                    if (step.layout.shape[axis] == 1)
                        continue;
                    auto term = coordinate(index, step.layout, axis);
                    auto step_ = stride(source, step.axes[axis]);
                    if (step_ != "1u")
                        term += " * " + step_;
                    offset += (offset.empty() ? "" : " + ") + term;
                }
                result = emit(step.a, offset.empty() ? "0u" : "(" + offset + ")", scope);
                break;
            }
            case Kind::gather: {
                const auto& source = at(step.a).layout;
                const auto width = stride(source, 0);
                const auto [indices, component] = split(index, width);
                const auto row = "uint(" + emit(step.b, indices, scope) + ")";
                assign(zero(step.type));
                line(scope, "if (" + row + " < " + extent(source.shape.front()) + ") {");
                auto inside = scope.nested();
                auto value = emit(step.a, pack(row, width, component), inside);
                line(inside, result + " = " + value + ";");
                line(scope, "}");
                break;
            }
            case Kind::reduce: {
                const auto& source = at(step.a).layout;
                const auto n = extent(source.shape[step.axis]);
                // Expose the components of short dot products to the surrounding
                // expression. Avoid multiplying code size for nested sums.
                if (step.op == Op::sum && step.axis + 1 == source.shape.size() && source.shape.back() <= 4 &&
                    !unrolling && !step.partialCount && !step.runtimeReduction) {
                    unrolling = true;
                    assign(zero(step.type));
                    for (uint32_t c = 0; c < source.shape.back(); ++c) {
                        auto value = emit(step.a, pack(index, n, literal(c)), scope);
                        line(scope, result + " += " + value + ";");
                    }
                    unrolling = false;
                } else if (step.runtimeReduction) {
                    const auto parts = push(program.reductionWord(*step.runtimeReduction) + 1);
                    assign(zero(step.type));
                    line(scope, "if (" + parts + " != 0u) {");
                    auto blocked = scope.nested();
                    const auto partial = reduceRange(step, index, "0u", parts, blocked, parts);
                    line(blocked, result + " = " + partial + ";");
                    line(scope, "} else {");
                    auto fused = scope.nested();
                    const auto direct = reduceRange(step, index, "0u", n, fused);
                    line(fused, result + " = " + direct + ";");
                    line(scope, "}");
                } else {
                    const auto parts = step.partialCount ? literal(step.partialCount) : "";
                    result = reduceRange(step, index, "0u", parts.empty() ? n : parts, scope, parts);
                }
                if (step.op == Op::norm)
                    line(scope, result + " = sqrt(" + result + ");");
                else if (step.op == Op::mean)
                    line(scope, result + " /= float(" + n + ");");
                else if (step.type == DType::uint8 && (step.op == Op::sum || step.op == Op::sumValid))
                    line(scope, result + " &= 255u;");
                break;
            }
            case Kind::contract: {
                const auto& spec = *step.contraction;
                std::map<uint32_t, std::string> coordinates;
                for (size_t axis = 0; axis < spec.out.size(); ++axis)
                    coordinates[spec.out[axis]] = step.layout.shape[axis] == 1 ? "0u" : coordinate(index, step.layout, axis);
                std::vector<uint32_t> summed;
                for (const auto* labels : {&spec.lhs, &spec.rhs})
                    for (auto label : *labels)
                        if (!coordinates.contains(label) && std::ranges::find(summed, label) == summed.end())
                            summed.push_back(label);
                assign("0.0");
                std::vector<Scope> scopes{scope};
                for (auto label : summed) {
                    auto variable = temporary();
                    coordinates[label] = variable;
                    line(scopes.back(), "for (uint " + variable + " = 0u; " + variable + " < " +
                                        extent(spec.extents[label]) + "; ++" + variable + ") {");
                    scopes.push_back(scopes.back().nested());
                }
                const auto offset = [&](size_t operand, const std::vector<uint32_t>& labels) {
                    const auto& layout = at(operand).layout;
                    std::string value;
                    for (size_t axis = 0; axis < labels.size(); ++axis) {
                        if (layout.shape[axis] == 1)
                            continue;
                        auto term = coordinates.at(labels[axis]);
                        auto step_ = stride(layout, axis);
                        if (step_ != "1u")
                            term += " * " + step_;
                        value += (value.empty() ? "" : " + ") + term;
                    }
                    return value.empty() ? std::string("0u") : "(" + value + ")";
                };
                auto& inner = scopes.back();
                auto product = emit(step.a, offset(step.a, spec.lhs), inner);
                if (spec.binary)
                    product += " * " + emit(step.b, offset(step.b, spec.rhs), inner);
                line(inner, result + " += " + product + ";");
                for (size_t k = scopes.size() - 1; k > 0; --k)
                    line(scopes[k - 1], "}");
                break;
            }
            case Kind::gridIndex: {
                const auto base = "(" + index + " * 3u";
                const auto x = emit(step.a, base + ")", scope), y = emit(step.a, base + " + 1u)", scope);
                const auto z = emit(step.a, base + " + 2u)", scope);
                const auto valid = temporary();
                line(scope, "vec3 " + valid + " = vec3(" + x + ", " + y + ", " + z + ");");
                assign("0xffffffffu");
                line(scope, "if (all(greaterThanEqual(" + valid + ", vec3(0))) && all(lessThan(" + valid +
                            ", vec3(4294967296.0)))) {");
                auto inside = scope.nested();
                const auto cell = temporary();
                line(inside, "uvec3 " + cell + " = uvec3(" + valid + ");");
                const auto xy = temporary(), layer = literal(uint64_t(step.axis) * step.index);
                line(inside, "if (" + cell + ".x < " + literal(step.axis) + " && " + cell + ".y < " +
                             literal(step.index) + ") {");
                auto indexed = inside.nested();
                line(indexed, "uint " + xy + " = " + cell + ".x + " + literal(step.axis) + " * " + cell + ".y;");
                line(indexed, "if (" + cell + ".z <= (0xfffffffeu - " + xy + ") / " + layer + ") " + result +
                              " = " + xy + " + " + layer + " * " + cell + ".z;");
                line(inside, "}");
                line(scope, "}");
                break;
            }
            case Kind::materialize:
                if (!step.scratchSlot) {
                    result = emit(step.a, index, scope);
                    break;
                }
                [[fallthrough]];
            case Kind::scatter:
                assign(wrapByte(step.type, load(step.scratchSlot, scratchType(step.type), index)));
                break;
            }
            scope.values.emplace(std::move(key), result);
            return result;
        }

        Stage finish(const Layout& domain, const std::string& parts = {}) {
            Stage stage;
            stage.fusedConcats = std::move(fusedConcats);
            stage.domain = domain;
            const bool fixed = !domain.dynamic && parts.empty();
            const bool simple = fixed && groupsFor(domain.size)[1] == 1;
            if (fixed)
                stage.groups = groupsFor(domain.size);
            const auto total = count(domain) + (parts.empty() ? "" : " * " + parts);
            std::ostringstream glsl;
            glsl.imbue(std::locale::classic());
            glsl << "#version 450\n";
            const auto needsStorage = [&](size_t bytes) {
                return std::ranges::any_of(bindings, [bytes](const auto& entry) {
                    return dtype_size(entry.second.type) == bytes;
                });
            };
            if (needsStorage(2))
                glsl << "#extension GL_EXT_shader_16bit_storage : require\n";
            if (needsStorage(1))
                glsl << "#extension GL_EXT_shader_8bit_storage : require\n";
            if (usesFloatAtomicAdd)
                glsl << "#extension GL_EXT_shader_atomic_float : require\n";
            glsl << "layout(local_size_x = " << workgroupSize << ") in;\n";
            for (const auto& [slot, binding] : bindings) {
                glsl << "layout(std430, binding = " << stage.bindings.size() << ") ";
                if (binding.access == ComputeAccess::read) glsl << "readonly ";
                if (binding.access == ComputeAccess::write) glsl << "writeonly ";
                glsl << "buffer B" << bufferName(slot) << " { " << storageType(binding.type) << " data[]; } b"
                     << bufferName(slot) << ";\n";
                stage.bindings.push_back(binding);
            }
            if (!words.empty()) {
                glsl << "layout(push_constant, std430) uniform Arguments {\n";
                for (auto word : words)
                    glsl << "    uint p" << word << ";\n";
                glsl << "} args;\n";
                stage.pushWords.assign(words.begin(), words.end());
            }
            if (usesPow) glsl << ElementEmitter::helpers();
            if (usesHalfCast)
                // Widen the packed bits explicitly. Some drivers eliminate a consecutive
                // packHalf2x16/unpackHalf2x16 pair, including the required storage rounding.
                glsl << "float hf_half(float value) {\n"
                        "    uint bits = packHalf2x16(vec2(value, 0.0));\n"
                        "    uint sign = (bits & 0x8000u) << 16u;\n"
                        "    uint exponent = (bits >> 10u) & 31u, mantissa = bits & 1023u;\n"
                        "    if (exponent == 0u) return uintBitsToFloat(sign | floatBitsToUint(float(mantissa) * 5.9604644775390625e-8));\n"
                        "    uint biased = exponent == 31u ? 255u : exponent + 112u;\n"
                        "    return uintBitsToFloat(sign | (biased << 23u) | (mantissa << 13u));\n"
                        "}\n";
            if (usesBFloat)
                glsl << "uint hf_bfloat(float value) {\n"
                        "    uint bits = floatBitsToUint(value);\n"
                        "    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16u) | 0x40u;\n"
                        "    return (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;\n"
                        "}\n";
            glsl << "void main() {\n";
            if (simple) {
                glsl << "    uint i = gl_GlobalInvocationID.x;\n    if (i >= " << total << ") return;\n";
            } else {
                // Large or dynamic domains use a second grid axis. Compare rows to avoid 32-bit overflow.
                glsl << "    uint hf_width = gl_NumWorkGroups.x * " << workgroupSize << "u;\n"
                     << "    uint hf_count = " << total << ";\n"
                     << "    uint hf_rows = hf_count / hf_width;\n"
                     << "    if (gl_GlobalInvocationID.y > hf_rows || (gl_GlobalInvocationID.y == hf_rows &&\n"
                     << "        gl_GlobalInvocationID.x >= hf_count % hf_width)) return;\n"
                     << "    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * hf_width;\n";
            }
            glsl << body.str() << "}\n";
            stage.source = glsl.str();
            return stage;
        }
    };

    size_t addScratch(const Layout& layout, DType type, ComputeAccess) {
        const auto slot = inputBuffers + outputs.size() + scratch.size();
        auto& entry = scratch.emplace_back(Scratch{layout, dtype_size(type)});
        if (!layout.dynamic) {
            const auto bytes = viewBytes(layout.shape, layout.strides, entry.elementBytes);
            entry.region = {resources->allocateBuffer(bytes, BufferUsageFlag::Storage), 0, bytes};
        }
        return slot;
    }

    BufferRegion uploadWords(std::span<const uint32_t> words) {
        const auto bytes = std::as_bytes(words);
        auto* storage = resources->allocateBuffer(bytes.size(), BufferUsageFlag::Storage | BufferUsageFlag::Writable);
        storage->setData(0, reinterpret_cast<const char*>(bytes.data()), bytes.size());
        return {storage, 0, bytes.size()};
    }

    // Column k lists the kth contribution to each destination. Adjacent rows
    // read adjacent entries, including when the original indices are unsorted.
    std::vector<uint32_t> scatterSegments(const Instruction& indices, uint32_t rows) const {
        if (indices.kind != Kind::literal || isDynamic(rows) || rows > indices.data->size())
            return {};
        std::vector<uint32_t> counts(rows);
        for (auto row : *indices.data)
            if (row < rows)
                ++counts[row];
        const auto width = std::ranges::max(counts);
        const uint64_t words = uint64_t(width) * rows;
        // Quadratic shell supports have up to 144 terms per control. Allow
        // partially occupied tables for panels sharing a global row space.
        if (!width || width > 4 * workgroupSize || words > 4 * uint64_t(indices.data->size()) || words >= firstDynamicExtent)
            return {};
        if (auto* device = dynamic_cast<IVulkanDevice*>(resources->ownerDevice());
            device && words * sizeof(uint32_t) > device->vkDeviceProperties()->limits.maxStorageBufferRange)
            return {};
        std::vector<uint32_t> table(words, UINT32_MAX);
        std::ranges::fill(counts, 0u);
        for (uint32_t i = 0; i < indices.data->size(); ++i) {
            const auto row = (*indices.data)[i];
            if (row < rows)
                table[counts[row]++ * rows + row] = i;
        }
        return table;
    }

    struct SegmentTable {
        size_t slot = 0;
        uint32_t width = 0;
    };
    using SegmentTables = std::map<std::pair<size_t, uint32_t>, SegmentTable>;

    bool emitSegmentedScatter(Instruction& step, SegmentTable segments) {
        const auto storage = scratchType(step.type);
        ShaderEmitter reduce(*this);
        ShaderEmitter::Scope scope{"    "};
        const auto table = reduce.buffer(segments.slot, DType::uint32, ComputeAccess::read);
        const auto width = reduce.stride(step.layout, 0);
        reduce.line(scope, "uint row = i / " + width + ";");
        reduce.line(scope, std::string(computeType(step.type)) + " acc = " + zero(step.type) + ";");
        const auto rows = step.layout.shape.front();
        reduce.line(scope, "for (uint k = 0u; k < " + literal(segments.width) + "; ++k) {");
        auto inner = scope.nested();
        reduce.line(inner, "uint sourceRow = " + table + "[k * " + literal(rows) + " + row];");
        reduce.line(inner, "if (sourceRow == 0xffffffffu) break;");
        reduce.line(inner, "uint source = sourceRow * " + width + " + i % " + width + ";");
        const auto value = reduce.emit(step.b, "source", inner);
        reduce.line(inner, "acc += " + value + ";");
        reduce.line(scope, "}");
        const bool final = outputs.size() == 1 && &step == &instructions[outputs.front()];
        step.scratchSlot = final ? inputBuffers : addScratch(step.layout, storage, ComputeAccess::write);
        const auto type = final ? step.type : storage;
        reduce.line(scope, reduce.buffer(step.scratchSlot, type, ComputeAccess::write) +
                           "[i] = " + reduce.toStorage(type, "acc") + ";");
        stages.push_back(reduce.finish(step.layout));
        return final;
    }

    // Returns true when the reduction has written the program's sole output directly.
    bool emitScatterStages(Instruction& step, SegmentTables& tables) {
        const auto storage = scratchType(step.type);
        const auto values = instructions[step.b].kind;
        // Stored values make each iteration a load. An unmaterialized expression
        // keeps the existing parallel evaluation over source elements.
        const bool stored = values == Kind::input || values == Kind::materialize || values == Kind::literal;
        if (stored && step.op == Op::add && instructions[step.a].kind == Kind::literal) {
            // Reuse the same read-only topology across the diagonal and all
            // tangent products, even when their component counts differ.
            const auto rows = step.layout.shape.front();
            auto [it, inserted] = tables.try_emplace(std::pair{step.a, rows});
            if (inserted) {
                const auto words = scatterSegments(instructions[step.a], rows);
                if (!words.empty()) {
                    it->second = {inputBuffers + outputs.size() + scratch.size(), uint32_t(words.size() / rows)};
                    scratch.push_back({Layout({uint32_t(words.size())}), sizeof(uint32_t), uploadWords(words)});
                }
            }
            if (it->second.width) return emitSegmentedScatter(step, it->second);
        }

        // Packed, full-width results can be cleared and accumulated in place.
        // Narrow results still convert from a full-width accumulator after the scatter.
        const bool final = outputs.size() == 1 && &step == &instructions[outputs.front()] && storage == step.type;
        step.scratchSlot = final ? inputBuffers : addScratch(step.layout, storage, ComputeAccess::readWrite);
        ShaderEmitter clear(*this);
        auto cleared = clear.buffer(step.scratchSlot, DType::uint32, ComputeAccess::write);
        clear.line({"    "}, cleared + "[i] = " + literal(scatterIdentity(step.op, step.type)) + ";");
        stages.push_back(clear.finish(step.layout));

        ShaderEmitter scatter(*this);
        ShaderEmitter::Scope scope{"    "};
        const auto width = scatter.stride(step.layout, 0);
        auto row = "uint(" + scatter.emit(step.a, "(i / " + width + ")", scope) + ")";
        scatter.line(scope, "if (" + row + " >= " + scatter.extent(step.layout.shape.front()) + ") return;");
        auto value = scatter.emit(step.b, "i", scope);
        const auto target = "[" + row + " * " + width + " + i % " + width + "]";
        auto* device = dynamic_cast<IVulkanDevice*>(resources->ownerDevice());
        scatter.usesFloatAtomicAdd = step.op == Op::add && isFloating(step.type) && device &&
                                     device->features.storageBufferFloat32AtomicAdd;
        if (isFloating(step.type) && !scatter.usesFloatAtomicAdd) {
            // A failed compare-and-swap returns the current bits.
            const auto word = scatter.buffer(step.scratchSlot, DType::uint32, ComputeAccess::readWrite) + target;
            scatter.line(scope, "uint old = " + literal(scatterIdentity(step.op, step.type)) + ";");
            scatter.line(scope, "while (true) {");
            ShaderEmitter::Scope loop{"        "};
            const auto update = scatter.binaryCode(step.op, Num::real, "uintBitsToFloat(old)", value);
            scatter.line(loop, "uint updated = floatBitsToUint(" + update + ");");
            scatter.line(loop, "uint previous = atomicCompSwap(" + word + ", old, updated);");
            scatter.line(loop, "if (previous == old) break;");
            scatter.line(loop, "old = previous;");
            scatter.line(scope, "}");
        } else {
            const std::string atomic = step.op == Op::add ? "atomicAdd" :
                                       step.op == Op::minimum ? "atomicMin" : "atomicMax";
            scatter.line(scope, atomic + "(" + scatter.buffer(step.scratchSlot, storage, ComputeAccess::readWrite) +
                                target + ", " + value + ");");
        }
        stages.push_back(scatter.finish(instructions[step.b].layout));
        return final;
    }

    // The components of an expression made by stack(), in order: a sum of inserts that fill each index of
    // its last axis once. Returns nothing for any other expression.
    std::optional<std::vector<size_t>> stackedComponents(size_t id) const {
        const auto& top = instructions[id];
        // A stack needs a distinct insert for each component. Avoid allocating
        // an expression-sized table when inspecting large flat materializations.
        if (top.layout.shape.empty() || isDynamic(top.layout.shape.back()) ||
            top.layout.shape.back() > instructions.size())
            return std::nullopt;
        const auto axis = uint32_t(top.layout.shape.size() - 1);
        std::vector<size_t> components(top.layout.shape.back(), std::numeric_limits<size_t>::max());
        size_t filled = 0;
        std::vector<size_t> pending{id};
        while (!pending.empty()) {
            const auto& step = instructions[pending.back()];
            pending.pop_back();
            if (step.layout.shape != top.layout.shape)
                return std::nullopt;
            if (step.kind == Kind::binary && step.op == Op::add) {
                pending.push_back(step.a);
                pending.push_back(step.b);
            } else if (step.kind == Kind::insert && step.axis == axis &&
                       components.at(step.index) == std::numeric_limits<size_t>::max()) {
                components[step.index] = step.a;
                ++filled;
            } else {
                return std::nullopt;
            }
        }
        if (filled != components.size())
            return std::nullopt;
        return components;
    }

    bool fitsDevice(const Stage& stage) const {
        auto* device = dynamic_cast<IVulkanDevice*>(resources->ownerDevice());
        if (!device) return true;
        const auto& limits = device->vkDeviceProperties()->limits;
        const auto maxBuffers = std::min(limits.maxDescriptorSetStorageBuffers, limits.maxPerStageDescriptorStorageBuffers);
        return stage.bindings.size() <= maxBuffers && stage.pushWords.size() * sizeof(uint32_t) <= limits.maxPushConstantsSize;
    }

    void emitOutputStages() {
        if (outputs.size() == 1) {
            const auto& step = instructions[outputs.front()];
            if (step.kind == Kind::reduce && (step.op == Op::sum || step.op == Op::sumValid) && step.axis == 1 &&
                step.type == DType::float32 && !step.partialCount && !step.runtimeReduction &&
                step.layout.shape.size() == 2 && step.layout.shape.back() >= 2 && step.layout.shape.back() <= 4) {
                ShaderEmitter emitter(*this);
                ShaderEmitter::Scope scope{"    "};
                auto buffer = emitter.buffer(inputBuffers, step.type, ComputeAccess::write);
                emitter.emitVectorSum(step, buffer, scope);
                stages.push_back(emitter.finish(Layout({step.layout.shape.front()})));
                return;
            }
        }

        // Outputs with equal domains share a dispatch and the values emitted in its main block. An output
        // made by stack() is written a row at a time, so that its components share the work they have in
        // common: its domain is the shape of one component.
        std::vector<std::optional<std::vector<size_t>>> rows;
        for (const auto output : outputs)
            rows.push_back(stackedComponents(output));
        auto domain = [&](size_t output) -> const Layout& {
            return instructions[rows[output] ? rows[output]->front() : outputs[output]].layout;
        };
        std::vector<std::vector<size_t>> groups;
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto& shape = domain(i).shape;
            auto group = std::ranges::find_if(groups, [&](const auto& group) { return domain(group.front()).shape == shape; });
            if (group == groups.end())
                groups.push_back({i});
            else
                group->push_back(i);
        }
        const auto emitGroup = [&](auto&& emit, std::span<const size_t> group) -> void {
            ShaderEmitter emitter(*this);
            ShaderEmitter::Scope scope{"    "};
            for (auto output : group) {
                auto id = outputs[output];
                const auto type = instructions[id].type;
                auto buffer = emitter.buffer(inputBuffers + output, type, ComputeAccess::write);
                auto store = [&](const std::string& index, const std::string& value) {
                    emitter.line(scope, buffer + "[" + index + "] = " + emitter.toStorage(type, value) + ";");
                };
                if (!rows[output]) {
                    store("i", emitter.emit(id, "i", scope));
                    continue;
                }
                const auto& components = *rows[output];
                for (size_t k = 0; k < components.size(); ++k)
                    store("i * " + literal(components.size()) + " + " + literal(k), emitter.emit(components[k], "i", scope));
            }
            auto stage = emitter.finish(domain(group.front()));
            if (group.size() > 1 && !fitsDevice(stage)) {
                const auto middle = group.size() / 2;
                emit(emit, group.first(middle));
                emit(emit, group.subspan(middle));
            } else {
                stages.push_back(std::move(stage));
            }
        };
        for (const auto& group : groups)
            emitGroup(emitGroup, group);
    }

    // Write each side in a separate dispatch. Its row maps to the corresponding band
    // in the joined tensor, even when the concatenation axis is inside the shape.
    void emitSplitConcat(Instruction& step) {
        const auto storage = scratchType(step.type);
        step.scratchSlot = addScratch(step.layout, storage, ComputeAccess::write);
        const auto write = [&](size_t part, uint32_t start) {
            ShaderEmitter emitter(*this);
            ShaderEmitter::Scope scope{"    "};
            const auto& layout = instructions[part].layout;
            const auto band = emitter.product(layout.shape, step.axis, layout.shape.size());
            const auto fullBand = emitter.product(step.layout.shape, step.axis, step.layout.shape.size());
            const auto offset = emitter.extent(start) + " * " + emitter.stride(layout, step.axis);
            const auto index = "i / " + band + " * " + fullBand + " + " + offset + " + i % " + band;
            const auto value = emitter.emit(part, "i", scope);
            const auto target = emitter.buffer(step.scratchSlot, storage, ComputeAccess::write);
            emitter.line(scope, target + "[" + index + "] = " + emitter.toStorage(storage, value) + ";");
            stages.push_back(emitter.finish(layout));
        };
        write(step.a, 0);
        write(step.b, instructions[step.a].layout.shape[step.axis]);
    }

    static uint32_t reductionThreshold(uint32_t rows) { return rows <= 256 ? 512u : 4096u; }

    // A single shader reads either original values or packed partials. Only
    // the final consumer applies mean, norm or narrow-integer conversion.
    void emitPartialPass(const Instruction& step, ShaderEmitter& emitter, size_t target, const std::string& width,
                         const std::string& parts, const std::string& block, bool fromPartials) {
        ShaderEmitter::Scope scope{"    "};
        emitter.line(scope, "uint row = i / " + parts + ";");
        emitter.line(scope, "uint start = (i % " + parts + ") * " + block + ";");
        const auto end = "start + min(" + block + ", " + width + " - start)";
        const auto value = emitter.reduceRange(step, "row", "start", end, scope, fromPartials ? width : "");
        const auto out = emitter.buffer(target, scratchType(step.type), ComputeAccess::write);
        emitter.line(scope, out + "[i] = " + value + ";");
    }

    void planReduction(size_t id, bool allowRuntime) {
        // The planner may run again after splitting a concat. Each pass must start from the expression.
        auto& step = instructions[id];
        step.partialCount = 0;
        step.runtimeReduction.reset();
        auto width = instructions[step.a].layout.shape[step.axis];
        if (isDynamic(width)) {
            if (!allowRuntime) return;
            const size_t reduction = runtimeReductions.size();
            runtimeReductions.push_back(id);
            step.runtimeReduction = reduction;
            // Reserve two logical slots. Binding allocates only the levels the
            // actual width needs and alternates their roles for further levels.
            step.scratchSlot = inputBuffers + outputs.size() + scratch.size();
            for (int i = 0; i < 2; ++i) scratch.push_back({Layout({}), sizeof(uint32_t)});
            for (bool combine : {false, true}) {
                ShaderEmitter emitter(*this);
                const auto inputWidth = combine ? emitter.push(reductionWord(reduction)) : emitter.extent(width);
                const auto parts = emitter.push(reductionWord(reduction) + 1);
                const auto block = "max(64u, 1u + (" + inputWidth + " - 1u) / " + parts + ")";
                emitPartialPass(step, emitter, step.scratchSlot + size_t(combine), inputWidth, parts, block, combine);
                auto stage = emitter.finish(step.layout, parts);
                stage.runtimeReduction = reduction;
                stage.combinesPartials = combine;
                stages.push_back(std::move(stage));
            }
            return;
        }
        // Many independent outputs already provide parallel work. Split shorter axes only
        // when output parallelism is limited. Small vector reductions stay fused.
        const auto threshold = reductionThreshold(staticElements(step.layout.shape));
        if (width < threshold) return;
        uint32_t block = 64;
        if (auto* device = dynamic_cast<IVulkanDevice*>(resources->ownerDevice())) {
            // A broadcast can expose many rows from a small input buffer. Keep the partials
            // within one storage binding, including every legal binding of a named extent.
            const auto maxRows = step.layout.dynamic ? UINT32_MAX / width : step.layout.size;
            const auto maxParts = device->vkDeviceProperties()->limits.maxStorageBufferRange / sizeof(uint32_t) / maxRows;
            if (maxParts < 2) return;
            block = std::max(block, uint32_t(1 + (width - 1) / maxParts));
        }
        while (width >= threshold) {
            const auto parts = 1 + (width - 1) / block;
            auto shape = step.layout.shape;
            shape.push_back(parts);
            const Layout partials(std::move(shape));
            const auto slot = addScratch(partials, scratchType(step.type), ComputeAccess::write);
            ShaderEmitter emitter(*this);
            emitPartialPass(step, emitter, slot, literal(width), literal(parts), literal(block), step.partialCount != 0);
            stages.push_back(emitter.finish(partials));
            step.partialCount = parts;
            width = parts;
            step.scratchSlot = slot;
        }
    }

    using LiteralTable = std::map<size_t, const std::vector<uint32_t>*>;

    void planStages(const std::set<size_t>& splitConcats, LiteralTable& literals, bool allowRuntime) {
        const size_t firstScratch = inputBuffers + outputs.size();
        bool outputWritten = false;
        SegmentTables tables;
        for (size_t id = 0; id < instructions.size(); ++id) {
            auto& step = instructions[id];
            if (step.kind == Kind::literal) {
                step.scratchSlot = firstScratch + scratch.size();
                scratch.push_back({step.layout, sizeof(uint32_t)});
                literals.emplace(step.scratchSlot, step.data.get());
            } else if (step.kind == Kind::reduce) {
                planReduction(id, allowRuntime);
            } else if (step.kind == Kind::scatter) {
                outputWritten = emitScatterStages(step, tables);
            } else if (step.kind == Kind::concat && splitConcats.contains(id)) {
                emitSplitConcat(step);
            } else if (step.kind == Kind::materialize) {
                const auto storage = scratchType(step.type);
                step.scratchSlot = addScratch(step.layout, storage, ComputeAccess::write);
                ShaderEmitter emitter(*this);
                ShaderEmitter::Scope scope{"    "};
                const auto target = emitter.buffer(step.scratchSlot, storage, ComputeAccess::write);
                const auto& source = instructions[step.a];
                if (source.kind == Kind::reduce && source.op == Op::sum && source.axis == 1 &&
                    source.type == DType::float32 && !source.partialCount && !source.runtimeReduction &&
                    step.layout.shape.size() == 2 && step.layout.shape.back() >= 2 && step.layout.shape.back() <= 16) {
                    emitter.emitVectorSum(source, target, scope);
                    stages.push_back(emitter.finish(Layout({step.layout.shape.front()})));
                    continue;
                }
                // Materialized local blocks have the same row fusion opportunity
                // as program outputs. Share the strain and its derivatives across lanes.
                // A scalar predicate on an entire stack is uniform across the
                // dispatch. For converged iterative solves skip the expensive
                // row expression while still defining every scratch element.
                const bool guarded = source.kind == Kind::choose && instructions[source.c].layout.size == 1 &&
                                     instructions[source.b].kind == Kind::constant &&
                                     instructions[source.a].layout.shape == step.layout.shape;
                auto rows = !step.layout.shape.empty() && step.layout.shape.back() <= 16
                          ? stackedComponents(guarded ? source.a : step.a) : std::nullopt;
                if (rows) {
                    if (guarded) {
                        const auto condition = emitter.emit(source.c, "0u", scope);
                        const auto fallback = emitter.emit(source.b, "0u", scope);
                        const auto width = literal(rows->size());
                        emitter.line(scope, "if (" + condition + " == " + zero(instructions[source.c].type) + ") {");
                        auto body = scope.nested();
                        emitter.line(body, "for (uint j = 0u; j < " + width + "; ++j) " + target +
                                           "[i * " + width + " + j] = " + fallback + ";");
                        emitter.line(body, "return;");
                        emitter.line(scope, "}");
                    }
                    for (size_t j = 0; j < rows->size(); ++j) {
                        auto value = emitter.emit((*rows)[j], "i", scope);
                        emitter.line(scope, target + "[i * " + literal(rows->size()) + " + " + literal(j) +
                                                "] = " + value + ";");
                    }
                    stages.push_back(emitter.finish(instructions[rows->front()].layout));
                } else {
                    const auto value = emitter.emit(step.a, "i", scope);
                    emitter.line(scope, target + "[i] = " + value + ";");
                    stages.push_back(emitter.finish(step.layout));
                }
            }
        }

        if (!outputWritten)
            emitOutputStages();
    }

    void emitStages(ResourceGroup& owner) {
        // Keep small joins fused. Split only joins in a stage that exceeds the actual
        // device budget. Each retry exposes smaller subtrees of the balanced join.
        std::set<size_t> splitConcats;
        LiteralTable literals;
        bool allowRuntime = true;
        for (;;) {
            stages.clear();
            scratch.clear();
            runtimeReductions.clear();
            literals.clear();
            resources = owner.addResourceGroup();
            planStages(splitConcats, literals, allowRuntime);
            const auto previous = splitConcats.size();
            for (auto& stage : stages) {
                if (!fitsDevice(stage))
                    splitConcats.insert(stage.fusedConcats.begin(), stage.fusedConcats.end());
                stage.fusedConcats.clear();
            }
            if (splitConcats.size() != previous) continue;
            // The fused and blocked branches together may exceed descriptor or
            // push-constant limits even though the original program fits.
            if (!runtimeReductions.empty() && std::ranges::any_of(stages, [&](const Stage& s) { return !fitsDevice(s); })) {
                splitConcats.clear();
                allowRuntime = false;
                continue;
            }
            break;
        }
        const size_t firstScratch = inputBuffers + outputs.size();
        // Repeated colors and solver sweeps often share identical shader code.
        // Invocations keep independent resource bindings and push constants.
        std::map<std::string_view, ComputePipeline*> pipelines;
        for (auto& stage : stages) {
            if (!fitsDevice(stage))
                throw TensorStageLimit("tensor stage exceeds the device's storage binding or push constant limit");
            for (const auto& binding : stage.bindings) {
                if (auto literal = literals.find(binding.slot); literal != literals.end()) {
                    scratch[binding.slot - firstScratch].region = uploadWords(*literal->second);
                    literals.erase(literal);
                }
            }
            auto& pipeline = pipelines[stage.source];
            if (!pipeline) {
                auto shader = Shader::compile(stage.source, ShaderType::compute);
                pipeline = resources->addComputePipeline(shader, stage.bindings.size(),
                                                         stage.pushWords.size() * sizeof(uint32_t));
            }
            stage.pipeline = pipeline;
        }
    }

    // Record a dynamic extent bound by a view, or check a static one.
    static void unifyShape(const Shape& declared, const Shape& actual, Extents& extents, const char* error) {
        if (declared.size() != actual.size())
            throw std::invalid_argument(error);
        for (size_t axis = 0; axis < declared.size(); ++axis) {
            if (!isDynamic(declared[axis])) {
                if (declared[axis] != actual[axis])
                    throw std::invalid_argument(error);
                continue;
            }
            auto [found, inserted] = extents.try_emplace(declared[axis], actual[axis]);
            if (!inserted && found->second != actual[axis])
                throw std::invalid_argument("dynamic extent " + dimName(declared[axis]) + " is bound to both " +
                                            std::to_string(found->second) + " and " + std::to_string(actual[axis]));
        }
    }

    void requireSymbols(const Extents& extents) const {
        for (auto symbol : symbols)
            if (!extents.contains(symbol))
                throw std::invalid_argument("dynamic extent " + dimName(symbol) + " is not bound by any input or output");
        for (const auto& step : instructions)
            if (step.layout.dynamic)
                elements(resolve(step.layout.shape, extents));
    }

    // Used while holding scratchMutex. Bound sequences retain the old region
    // when a later binding grows this slot.
    BufferRegion scratchRegion(const Scratch& entry, size_t bytes) const {
        if (!entry.region.buffer || bytes > entry.region.byteSize) {
            const auto capacity = std::max(bytes, entry.region.byteSize * 2);
            entry.region = {resources->allocateBuffer(capacity, BufferUsageFlag::Storage), 0, capacity};
        }
        return {entry.region.buffer, 0, bytes};
    }

    struct BoundReduction {
        uint32_t rows;
        std::vector<uint32_t> widths; // Partial counts after each dispatched pass.
    };

    BoundReduction bindReduction(const Instruction& step, const Extents& extents,
                                 std::vector<BufferRegion>& regions) const {
        BoundReduction reduction{elements(resolve(step.layout.shape, extents))};
        auto width = extents.at(instructions[step.a].layout.shape[step.axis]);
        const auto threshold = reductionThreshold(reduction.rows);
        uint32_t range = UINT32_MAX;
        if (auto* device = dynamic_cast<IVulkanDevice*>(resources->ownerDevice()))
            range = device->vkDeviceProperties()->limits.maxStorageBufferRange;
        const auto maxParts = uint32_t(range / sizeof(uint32_t) / reduction.rows);
        while (width >= threshold && maxParts >= 2) {
            // Bound scratch even when a broadcast exposes more rows than can
            // fit in a single buffer. All counts and offsets stay within uint32.
            const auto block = std::max(64u, 1 + (width - 1) / maxParts);
            width = 1 + (width - 1) / block;
            reduction.widths.push_back(width);
        }
        const auto slot = step.scratchSlot;
        const auto firstScratch = inputBuffers + outputs.size();
        for (size_t i = 0; i < reduction.widths.size() && i < 2; ++i)
            regions[slot + i] = scratchRegion(scratch[slot + i - firstScratch],
                                              size_t(reduction.rows) * reduction.widths[i] * sizeof(uint32_t));
        // The fused branch does not read partials but Vulkan still needs a binding.
        if (reduction.widths.empty())
            regions[slot] = scratchRegion(scratch[slot - firstScratch], sizeof(uint32_t));
        return reduction;
    }

    std::vector<Invocation> bind(std::span<const Argument> args, std::span<const TensorView> targets) const {
        if (args.size() != inputs.size() || targets.size() != outputs.size())
            throw std::invalid_argument("tensor program argument count mismatch");

        Extents extents;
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
                if (!view || view->dtype() != input.type)
                    throw std::invalid_argument("tensor program input shape or dtype mismatch");
                unifyShape(input.layout.shape, view->shape(), extents, "tensor program input shape or dtype mismatch");
                constants.insert(constants.end(), view->strides().begin(), view->strides().end());
                regions.push_back(view->region());
            }
        }
        for (size_t i = 0; i < targets.size(); ++i) {
            const auto& step = instructions[outputs[i]];
            const auto& out = targets[i];
            constexpr auto error = "tensor program requires packed outputs with the compiled shape and dtype";
            if (out.dtype() != step.type || !out.isPacked())
                throw std::invalid_argument(error);
            unifyShape(step.layout.shape, out.shape(), extents, error);
            for (auto region : regions)
                if (overlaps(region, out.region()))
                    throw std::invalid_argument("tensor program outputs must not overlap any other binding");
            regions.push_back(out.region());
        }
        requireSymbols(extents);
        for (auto symbol : symbols)
            constants.push_back(extents.at(symbol));
        std::vector<BoundReduction> reductions;
        {
            std::lock_guard lock(scratchMutex);
            for (const auto& entry : scratch) {
                if (!entry.layout.dynamic) {
                    regions.push_back(entry.region);
                    continue;
                }
                const auto shape = resolve(entry.layout.shape, extents);
                regions.push_back(scratchRegion(entry, viewBytes(shape, packedStrides(shape), entry.elementBytes)));
            }
            for (auto id : runtimeReductions)
                reductions.push_back(bindReduction(instructions[id], extents, regions));
        }

        constants.resize(constants.size() + 2 * reductions.size());
        std::vector<Invocation> result;
        result.reserve(stages.size());
        const auto append = [&](const Stage& stage, std::array<uint32_t, 3> groups) {
            auto& invocation = result.emplace_back();
            invocation.pipeline = stage.pipeline;
            invocation.groups = groups;
            for (const auto& binding : stage.bindings)
                invocation.bindings.push_back({regions[binding.slot], binding.access});
            for (auto word : stage.pushWords)
                invocation.constants.push_back(constants[word]);
        };
        for (const auto& stage : stages) {
            if (!stage.runtimeReduction) {
                append(stage, stage.domain.dynamic ? groupsFor(elements(resolve(stage.domain.shape, extents))) : stage.groups);
                continue;
            }
            const auto index = *stage.runtimeReduction;
            const auto& reduction = reductions[index];
            const auto slot = instructions[runtimeReductions[index]].scratchSlot;
            const auto word = reductionWord(index);
            if (reduction.widths.empty()) continue;
            if (!stage.combinesPartials) {
                constants[word + 1] = reduction.widths.front();
                append(stage, groupsFor(reduction.rows * reduction.widths.front()));
                continue;
            }
            for (size_t pass = 1; pass < reduction.widths.size(); ++pass) {
                constants[word] = reduction.widths[pass - 1];
                constants[word + 1] = reduction.widths[pass];
                append(stage, groupsFor(reduction.rows * reduction.widths[pass]));
                std::swap(regions[slot], regions[slot + 1]);
            }
        }
        return result;
    }

    // Dynamic extents in packed host inputs are inferred one unknown at a time.
    Extents inferExtents(std::span<const HostArgument> args) const {
        Extents extents;
        const auto sizeOf = [](const HostArgument& arg) {
            return std::visit([](const auto& value) -> size_t {
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>, float>)
                    return 1;
                else
                    return value.size();
            }, arg);
        };
        for (bool progress = true; progress;) {
            progress = false;
            for (size_t i = 0; i < inputs.size(); ++i) {
                if (inputs[i].kind != Kind::input)
                    continue;
                uint64_t known = 1;
                std::vector<uint32_t> unknown;
                for (auto extent : inputs[i].layout.shape) {
                    if (!isDynamic(extent))
                        known *= extent;
                    else if (auto found = extents.find(extent); found != extents.end())
                        known *= found->second;
                    else
                        unknown.push_back(extent);
                }
                const auto size = sizeOf(args[i]);
                if (unknown.size() != 1 || !known || size % known)
                    continue;
                const auto value = size / known;
                if (!value || value >= firstDynamicExtent)
                    throw std::invalid_argument("tensor program input size cannot bind dynamic extent " +
                                                dimName(unknown.front()));
                extents.emplace(unknown.front(), uint32_t(value));
                progress = true;
            }
        }
        for (auto symbol : symbols)
            if (!extents.contains(symbol))
                throw std::invalid_argument("the reference evaluator cannot infer dynamic extent " + dimName(symbol) +
                                            " from packed input sizes");
        return extents;
    }
};

namespace {
void scalarElement(const Expr& x) {
    if (x.dtype() != DType::float32 || !x.shape().empty())
        throw std::invalid_argument("element expressions require float32 scalars");
}

void elementNode(const ExprNode& n) {
    if (n.type != DType::float32 || !n.shape.empty() ||
        (n.kind != Kind::binary && n.kind != Kind::unary && n.kind != Kind::choose && n.kind != Kind::constant &&
         n.kind != Kind::parameter && n.kind != Kind::input && n.kind != Kind::materialize))
        throw std::invalid_argument("expected pointwise float32 element operations");
}

std::unordered_map<const ExprNode*, size_t> elementInputs(std::span<const Expr> inputs) {
    std::unordered_map<const ExprNode*, size_t> args;
    for (auto& x : inputs) {
        scalarElement(x);
        auto& n = *of(x);
        if ((n.kind != Kind::input && n.kind != Kind::parameter) || !args.emplace(&n, args.size()).second)
            throw std::invalid_argument("expected distinct scalar element inputs");
    }
    return args;
}
}  // namespace

ElementDerivatives elementDerivatives(const Expr& energy, std::span<const Expr> variables) {
    scalarElement(energy);
    elementInputs(variables);
    auto differentiate = [&](const Expr& y) { return vjp(std::array{y}, variables, std::array{Expr(1)}); };
    ElementDerivatives d{differentiate(energy), {}};
    for (size_t i = 0; i < variables.size(); ++i) {
        auto row = differentiate(d.gradient[i]);
        d.hessian.insert(d.hessian.end(), row.begin() + i, row.end());
    }
    return d;
}

std::vector<Expr> mapElements(std::span<const Expr> inputs, std::span<const Expr> outputs,
                              std::span<const Expr> arguments) {
    if (inputs.size() != arguments.size()) throw std::invalid_argument("expected one argument per element variable");
    auto indices = elementInputs(inputs);
    Shape shape;
    for (const auto& a : arguments) {
        if (a.dtype() != DType::float32) throw std::invalid_argument("expected float32 element argument");
        shape = broadcast(shape, a.shape());
    }
    std::unordered_map<const ExprNode*, NodePtr> memo;
    auto visit = [&](auto&& self, const NodePtr& n) -> NodePtr {
        if (!n) return {};
        if (auto it = memo.find(n.get()); it != memo.end()) return it->second;
        elementNode(*n);
        if (n->kind == Kind::input || n->kind == Kind::parameter) {
            auto it = indices.find(n.get());
            if (it == indices.end()) throw std::invalid_argument("undeclared element input " + n->name);
            return of(arguments[it->second]);
        }
        auto c = *n;
        c.lhs = self(self, n->lhs);
        c.rhs = self(self, n->rhs);
        c.third = self(self, n->third);
        for (auto operand : {c.lhs, c.rhs, c.third})
            if (operand) c.shape = broadcast(c.shape, operand->shape);
        auto r = std::make_shared<const ExprNode>(std::move(c));
        memo.emplace(n.get(), r);
        return r;
    };
    std::vector<Expr> result;
    for (const auto& y : outputs) {
        auto r = wrap(visit(visit, of(y)));
        result.push_back(r.shape() == shape ? r : r + full(shape, 0));
    }
    return result;
}

// Finite element inputs are finite by contract. Prune structural zeros from
// sparse Jacobians and share common subexpressions across gradient/Hessian
// lanes before either batching or emitting the fused block.
std::vector<Expr> ElementEmitter::optimize(std::span<const Expr> outputs) {
    std::unordered_map<const ExprNode*, NodePtr> memo;
    using Key = std::tuple<Kind, Op, uint32_t, const ExprNode*, const ExprNode*, const ExprNode*>;
    std::map<Key, NodePtr> common;
    auto simplify = [&](auto&& self, const NodePtr& n) -> NodePtr {
        if (!n || n->kind == Kind::input || n->kind == Kind::parameter) return n;
        if (auto it = memo.find(n.get()); it != memo.end()) return it->second;
        elementNode(*n);
        auto a = self(self, n->lhs), b = self(self, n->rhs), c = self(self, n->third);
        auto is = [](const NodePtr& v, double k) { return v && v->kind == Kind::constant && v->value == k; };
        NodePtr r;
        if (n->kind == Kind::binary) {
            switch (n->op) {
                case Op::add:
                    if (is(a, 0))
                        r = b;
                    else if (is(b, 0))
                        r = a;
                    break;
                case Op::subtract:
                    if (is(b, 0)) r = a;
                    break;
                case Op::multiply:
                    if (is(a, 0) || is(b, 1))
                        r = a;
                    else if (is(b, 0) || is(a, 1))
                        r = b;
                    break;
                case Op::divide:
                    if (is(b, 1)) r = a;
                    break;
                default:
                    break;
            }
        }
        if (n->kind == Kind::unary && n->op == Op::negate && is(a, 0)) r = a;
        if (n->kind == Kind::materialize) r = a;
        if (!r) {
            auto& slot = common[{n->kind, n->op, std::bit_cast<uint32_t>(float(n->value)), a.get(), b.get(), c.get()}];
            if (!slot) {
                auto x = *n;
                x.lhs = a;
                x.rhs = b;
                x.third = c;
                slot = std::make_shared<const ExprNode>(std::move(x));
            }
            r = slot;
        }
        memo.emplace(n.get(), r);
        return r;
    };
    std::vector<Expr> result;
    for (auto& y : outputs) result.push_back(wrap(simplify(simplify, of(y))));
    return result;
}

std::string ElementEmitter::emit(std::span<const Expr> inputs, std::span<const std::string> sources,
                                 std::span<const Expr> outputs, std::span<const std::string> destinations) {
    if (inputs.size() != sources.size() || outputs.size() != destinations.size())
        throw std::logic_error("element kernel argument count mismatch");
    Program::Impl plan;
    auto args = elementInputs(inputs);
    std::unordered_map<const ExprNode*, size_t> values;
    for (auto& y : outputs) plan.outputs.push_back(plan.lower(*of(y), values, args));
    Program::Impl::ShaderEmitter emitter(plan);
    Program::Impl::ShaderEmitter::Scope scope{"    ", {}};
    for (auto [n, id] : values) {
        elementNode(*n);
        if (auto it = args.find(n); it != args.end()) scope.values[{id, "0u"}] = "(" + sources[it->second] + ")";
    }
    std::string stores;
    for (size_t i = 0; i < outputs.size(); ++i)
        stores += "    " + destinations[i] + " = " + emitter.emit(plan.outputs[i], "0u", scope) + ";\n";
    return "{\n" + emitter.body.str() + stores + "}\n";
}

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
    bool storage8 = false, storage16 = false;
    auto requireStorage = [&](DType type) {
        storage8 |= dtype_size(type) == 1;
        storage16 |= dtype_size(type) == 2;
    };
    for (const auto& input : inputs) {
        const auto& node = *of(input);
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
            requireStorage(node.type);
            program->addSymbols(node.shape);
        } else {
            ++program->pushWords;
        }
        program->inputs.push_back(std::move(arg));
    }
    for (const auto& output : outputs) {
        program->outputs.push_back(program->lower(*of(output), values, arguments));
        requireStorage(output.dtype());
    }
    if (auto* device = dynamic_cast<IVulkanDevice*>(resources.ownerDevice())) {
        if (storage16 && !device->features.storageBuffer16BitAccess)
            throw feature_not_available("float16 and bfloat16 buffers need 16-bit storage buffer access",
                                        VK_ERROR_FEATURE_NOT_PRESENT);
        if (storage8 && !device->features.storageBuffer8BitAccess)
            throw feature_not_available("uint8 buffers need 8-bit storage buffer access",
                                        VK_ERROR_FEATURE_NOT_PRESENT);
    }
    program->emitStages(resources);
    return Program(std::move(program));
}

Program compile(ResourceGroup& resources, std::span<const Expr> inputs, std::span<const Expr> outputs) {
    return Program::make(resources, inputs, outputs);
}

StreamInputIndex::StreamInputIndex(std::span<const Expr> declarations) {
    for (size_t i = 0; i < declarations.size(); ++i) indices.emplace(of(declarations[i]).get(), i);
}

std::vector<size_t> StreamInputIndex::used(std::span<const Expr> outputs) const {
    std::unordered_set<const ExprNode*> visited;
    std::vector<size_t> used;
    const auto visit = [&](auto&& self, const NodePtr& node) -> void {
        if (!node || !visited.insert(node.get()).second) return;
        if (node->kind == Kind::input || node->kind == Kind::parameter) {
            const auto found = indices.find(node.get());
            if (found == indices.end())
                throw std::invalid_argument("stream expression uses an input outside this graph");
            used.push_back(found->second);
            return;
        }
        self(self, node->lhs);
        self(self, node->rhs);
        self(self, node->third);
    };
    for (const auto& value : outputs) visit(visit, of(value));
    return used;
}

std::vector<Expr> StreamInputIndex::substitute(std::span<const Expr> outputs,
                                             const std::function<std::optional<Expr>(size_t)>& producer) const {
    std::unordered_map<const ExprNode*, NodePtr> memo;
    const auto rewrite = [&](auto&& self, const NodePtr& node) -> NodePtr {
        if (!node) return {};
        if (auto found = memo.find(node.get()); found != memo.end()) return found->second;
        NodePtr result = node;
        if (auto input = indices.find(node.get()); input != indices.end()) {
            if (auto value = producer(input->second)) {
                result = self(self, of(*value));
                // A FIFO store rounds a narrow float even when its arithmetic ran in float32.
                if (node->type == DType::float16 || node->type == DType::bfloat16)
                    result = of(cast(cast(wrap(result), DType::float32), node->type));
            }
        } else {
            auto lhs = self(self, node->lhs), rhs = self(self, node->rhs), third = self(self, node->third);
            if (lhs != node->lhs || rhs != node->rhs || third != node->third) {
                auto copy = std::make_shared<ExprNode>(*node);
                copy->lhs = std::move(lhs);
                copy->rhs = std::move(rhs);
                copy->third = std::move(third);
                result = std::move(copy);
            }
        }
        memo.emplace(node.get(), result);
        return result;
    };
    std::vector<Expr> rewritten;
    for (const auto& output : outputs) rewritten.push_back(wrap(rewrite(rewrite, of(output))));
    return rewritten;
}

namespace {

float asFloat(uint32_t word) { return std::bit_cast<float>(word); }
uint32_t fromFloat(float number) { return std::bit_cast<uint32_t>(number); }
int32_t asInt(uint32_t word) { return std::bit_cast<int32_t>(word); }

float power(float a, float b) {
    if (b == 0.f)
        return 1.f;
    if (b == 2.f)
        return a * a;
    return std::pow(a, b);
}

uint32_t binaryWord(Op op, Num num, uint32_t x, uint32_t y) {
    if (num == Num::real) {
        const auto a = asFloat(x), b = asFloat(y);
        switch (op) {
        case Op::add: return fromFloat(a + b);
        case Op::subtract: return fromFloat(a - b);
        case Op::multiply: return fromFloat(a * b);
        case Op::divide: return fromFloat(a / b);
        case Op::maximum: return fromFloat(a < b ? b : a);
        case Op::minimum: return fromFloat(b < a ? b : a);
        case Op::power: return fromFloat(power(a, b));
        case Op::atan2: return fromFloat(std::atan2(a, b));
        case Op::less: return fromFloat(a < b ? 1.f : 0.f);
        case Op::equal: return fromFloat(a == b ? 1.f : 0.f);
        default: break;
        }
    } else {
        // Two's complement arithmetic wraps on unsigned words.
        const bool sign = num == Num::sint;
        const auto lt = [&](uint32_t p, uint32_t q) { return sign ? asInt(p) < asInt(q) : p < q; };
        switch (op) {
        case Op::add: return x + y;
        case Op::subtract: return x - y;
        case Op::multiply: return x * y;
        case Op::divide:
            if (!y)
                return 0;
            if (!sign)
                return x / y;
            if (asInt(y) == -1)
                return 0u - x;
            return std::bit_cast<uint32_t>(asInt(x) / asInt(y));
        case Op::maximum: return lt(x, y) ? y : x;
        case Op::minimum: return lt(y, x) ? y : x;
        case Op::less: return fromFloat(lt(x, y) ? 1.f : 0.f);
        case Op::equal: return fromFloat(x == y ? 1.f : 0.f);
        default: break;
        }
    }
    throw std::logic_error("unknown binary tensor operation");
}

uint32_t unaryWord(Op op, Num num, uint32_t x) {
    if (num != Num::real) {
        if (op == Op::negate)
            return 0u - x;
        return num == Num::sint && asInt(x) < 0 ? 0u - x : x; // abs
    }
    const auto a = asFloat(x);
    switch (op) {
    case Op::negate: return fromFloat(-a);
    case Op::abs: return fromFloat(std::abs(a));
    case Op::sqrt: return fromFloat(std::sqrt(a));
    case Op::floor: return fromFloat(std::floor(a));
    case Op::exp: return fromFloat(std::exp(a));
    case Op::log: return fromFloat(std::log(a));
    case Op::sin: return fromFloat(std::sin(a));
    case Op::cos: return fromFloat(std::cos(a));
    case Op::tanh: return fromFloat(std::tanh(a));
    default: throw std::logic_error("unknown unary tensor operation");
    }
}

uint32_t castWord(uint32_t word, DType from, DType to) {
    const auto source = numOf(from), target = numOf(to);
    if (source == Num::real) {
        const auto x = asFloat(word);
        if (target == Num::real)
            return fromFloat(roundFloat(x, to));
        if (std::isnan(x))
            return 0;
        if (to == DType::uint8)
            return uint32_t(std::clamp(x, 0.f, 255.f));
        if (target == Num::sint)
            return std::bit_cast<uint32_t>(int32_t(std::clamp(x, -2147483648.f, 2147483520.f)));
        return uint32_t(std::clamp(x, 0.f, 4294967040.f));
    }
    if (target == Num::real) {
        const auto x = source == Num::sint ? float(asInt(word)) : float(word);
        return fromFloat(roundFloat(x, to));
    }
    return to == DType::uint8 ? word & 255u : word;
}

bool nonzero(uint32_t word, DType type) {
    return isFloating(type) ? asFloat(word) != 0.f : word != 0;
}

uint32_t constantWord(double value, DType type) {
    switch (numOf(type)) {
    case Num::real: return fromFloat(float(value));
    case Num::sint: return std::bit_cast<uint32_t>(int32_t(value));
    default: return uint32_t(value);
    }
}

} // namespace

std::vector<HostResult> Program::evaluateTyped(std::span<const HostArgument> args) const {
    if (args.size() != impl->inputs.size())
        throw std::invalid_argument("tensor program argument count mismatch");
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& input = impl->inputs[i];
        if (input.kind == Kind::parameter) {
            if (!std::holds_alternative<float>(args[i]))
                throw std::invalid_argument("tensor program expected a scalar");
            continue;
        }
        const bool matches = input.type == DType::uint8 ? std::holds_alternative<std::span<const uint8_t>>(args[i])
                           : input.type == DType::uint32 ? std::holds_alternative<std::span<const uint32_t>>(args[i])
                           : input.type == DType::int32 ? std::holds_alternative<std::span<const int32_t>>(args[i])
                           : std::holds_alternative<std::span<const float>>(args[i]);
        if (!matches)
            throw std::invalid_argument(std::string("tensor program expected packed ") + dtypeName(input.type) + " input");
    }
    const auto extents = impl->inferExtents(args);
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& input = impl->inputs[i];
        if (input.kind == Kind::input &&
            std::visit([](const auto& value) -> size_t {
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>, float>) return 1;
                else return value.size();
            }, args[i]) != elements(resolve(input.layout.shape, extents)))
            throw std::invalid_argument(std::string("tensor program expected packed ") + dtypeName(input.type) +
                                        " input of its declared size");
    }
    impl->requireSymbols(extents);
    std::vector<Layout> layouts;
    layouts.reserve(impl->instructions.size());
    for (const auto& step : impl->instructions)
        layouts.emplace_back(resolve(step.layout.shape, extents));
    const auto resolvedExtent = [&](uint32_t extent) { return isDynamic(extent) ? extents.at(extent) : extent; };

    // Store every scalar type by bit pattern so integer data stays exact.
    std::vector<std::vector<uint32_t>> values;
    values.reserve(impl->instructions.size());
    for (size_t id = 0; id < impl->instructions.size(); ++id) {
        const auto& step = impl->instructions[id];
        const auto& layout = layouts[id];
        auto& out = values.emplace_back(layout.size);
        switch (step.kind) {
        case Kind::constant:
            std::ranges::fill(out, constantWord(step.value, step.type));
            break;
        case Kind::literal:
            out = *step.data;
            break;
        case Kind::parameter:
            out[0] = fromFloat(std::get<float>(args[step.a]));
            break;
        case Kind::extent:
            out[0] = fromFloat(float(resolvedExtent(step.axis)));
            break;
        case Kind::input:
            if (step.type == DType::uint8)
                std::ranges::copy(std::get<std::span<const uint8_t>>(args[step.a]), out.begin());
            else if (step.type == DType::uint32)
                std::ranges::copy(std::get<std::span<const uint32_t>>(args[step.a]), out.begin());
            else if (step.type == DType::int32)
                std::ranges::transform(std::get<std::span<const int32_t>>(args[step.a]), out.begin(),
                                       [](int32_t x) { return std::bit_cast<uint32_t>(x); });
            else
                std::ranges::transform(std::get<std::span<const float>>(args[step.a]), out.begin(), [&](float x) {
                    return fromFloat(roundFloat(x, step.type));
                });
            break;
        case Kind::unary:
            std::ranges::transform(values[step.a], out.begin(),
                                   [&](uint32_t word) { return unaryWord(step.op, numOf(step.type), word); });
            break;
        case Kind::binary: {
            const auto num = numOf(impl->instructions[step.a].type);
            const auto mask = step.type == DType::uint8 ? 255u : ~0u;
            for (uint32_t i = 0; i < out.size(); ++i)
                out[i] = binaryWord(step.op, num, values[step.a][broadcastIndex(i, layout, layouts[step.a])],
                                    values[step.b][broadcastIndex(i, layout, layouts[step.b])]) & mask;
            break;
        }
        case Kind::choose: {
            const auto conditionType = impl->instructions[step.c].type;
            for (uint32_t i = 0; i < out.size(); ++i)
                out[i] = nonzero(values[step.c][broadcastIndex(i, layout, layouts[step.c])], conditionType)
                    ? values[step.a][broadcastIndex(i, layout, layouts[step.a])]
                    : values[step.b][broadcastIndex(i, layout, layouts[step.b])];
            break;
        }
        case Kind::cast:
            std::ranges::transform(values[step.a], out.begin(), [&](uint32_t word) {
                return castWord(word, impl->instructions[step.a].type, step.type);
            });
            break;
        case Kind::select:
            for (uint32_t i = 0; i < out.size(); ++i)
                out[i] = values[step.a][axisIndex(i, layouts[step.a], step.axis, step.index)];
            break;
        case Kind::concat: {
            const auto stride = layout.strides[step.axis];
            const auto left = layouts[step.a].shape[step.axis] * stride;
            const auto right = layouts[step.b].shape[step.axis] * stride;
            const auto band = left + right;
            for (size_t row = 0; row < out.size() / band; ++row) {
                auto destination = out.begin() + row * band;
                std::copy_n(values[step.a].begin() + row * left, left, destination);
                std::copy_n(values[step.b].begin() + row * right, right, destination + left);
            }
            break;
        }
        case Kind::slice: {
            const auto stride = layout.strides[step.axis];
            const auto inBand = layouts[step.a].shape[step.axis] * stride;
            const auto outBand = layout.shape[step.axis] * stride;
            const auto offset = resolvedExtent(step.index) * stride;
            for (size_t row = 0; row < out.size() / outBand; ++row)
                std::copy_n(values[step.a].begin() + row * inBand + offset, outBand, out.begin() + row * outBand);
            break;
        }
        case Kind::insert:
            for (uint32_t i = 0; i < values[step.a].size(); ++i)
                out[axisIndex(i, layout, step.axis, step.index)] = values[step.a][i];
            break;
        case Kind::unsqueeze:
        case Kind::reshape:
        case Kind::materialize:
            out = values[step.a];
            break;
        case Kind::permute: {
            const auto& source = layouts[step.a];
            for (uint32_t i = 0; i < out.size(); ++i) {
                uint32_t offset = 0;
                for (size_t axis = 0; axis < step.axes.size(); ++axis)
                    offset += i / layout.strides[axis] % layout.shape[axis] * source.strides[step.axes[axis]];
                out[i] = values[step.a][offset];
            }
            break;
        }
        case Kind::gridIndex:
            for (uint32_t i = 0; i < out.size(); ++i) {
                const auto& p = values[step.a];
                const std::array coords{asFloat(p[3u * i]), asFloat(p[3u * i + 1]), asFloat(p[3u * i + 2])};
                constexpr auto invalid = std::numeric_limits<uint32_t>::max();
                out[i] = invalid;
                if (!std::ranges::all_of(coords, [](float x) { return x >= 0.f && x < 4294967296.f; })) continue;
                const auto x = uint32_t(coords[0]), y = uint32_t(coords[1]), z = uint32_t(coords[2]);
                if (x >= step.axis || y >= step.index) continue;
                const uint64_t flat = uint64_t(x) + uint64_t(step.axis) * y + uint64_t(step.axis) * step.index * z;
                if (flat < invalid) out[i] = uint32_t(flat);
            }
            break;
        case Kind::gather: {
            const auto& source = layouts[step.a];
            const auto width = source.strides.front();
            for (uint32_t i = 0; i < out.size(); ++i) {
                auto row = values[step.b][i / width];
                if (row < source.shape.front())
                    out[i] = values[step.a][row * width + i % width];
            }
            break;
        }
        case Kind::reduce: {
            const auto& source = layouts[step.a];
            const auto num = numOf(step.type);
            const auto n = source.shape[step.axis];
            for (uint32_t i = 0; i < out.size(); ++i) {
                uint32_t accumulator;
                switch (step.op) {
                case Op::max:
                    accumulator = num == Num::real ? 0xff800000u : num == Num::sint ? 0x80000000u : 0u;
                    break;
                case Op::min:
                    accumulator = num == Num::real ? 0x7f800000u : num == Num::sint ? 0x7fffffffu : 0xffffffffu;
                    break;
                default:
                    accumulator = 0;
                }
                const auto limit = step.op == Op::sumValid
                    ? std::min(n, values[step.b][i / source.strides[step.axis]]) : n;
                for (uint32_t k = 0; k < limit; ++k) {
                    const auto item = values[step.a][axisIndex(i, source, step.axis, k)];
                    switch (step.op) {
                    case Op::max: accumulator = binaryWord(Op::maximum, num, accumulator, item); break;
                    case Op::min: accumulator = binaryWord(Op::minimum, num, accumulator, item); break;
                    case Op::norm:
                        accumulator = fromFloat(asFloat(accumulator) + asFloat(item) * asFloat(item));
                        break;
                    default: accumulator = binaryWord(Op::add, num, accumulator, item);
                    }
                }
                if (step.op == Op::norm)
                    accumulator = fromFloat(std::sqrt(asFloat(accumulator)));
                else if (step.op == Op::mean)
                    accumulator = fromFloat(asFloat(accumulator) / float(n));
                out[i] = step.type == DType::uint8 ? accumulator & 255u : accumulator;
            }
            break;
        }
        case Kind::contract: {
            const auto& spec = *step.contraction;
            const auto& lhs = layouts[step.a];
            const auto* rhs = spec.binary ? &layouts[step.b] : nullptr;
            std::vector<uint32_t> summed;
            for (const auto* labels : {&spec.lhs, &spec.rhs})
                for (auto label : *labels)
                    if (std::ranges::find(spec.out, label) == spec.out.end() &&
                        std::ranges::find(summed, label) == summed.end())
                        summed.push_back(label);
            std::vector<uint32_t> coordinates(spec.extents.size());
            const auto offset = [&](const Layout& operand, const std::vector<uint32_t>& labels) {
                uint32_t value = 0;
                for (size_t axis = 0; axis < labels.size(); ++axis)
                    if (operand.shape[axis] != 1)
                        value += coordinates[labels[axis]] * operand.strides[axis];
                return value;
            };
            for (uint32_t i = 0; i < out.size(); ++i) {
                for (size_t axis = 0; axis < spec.out.size(); ++axis)
                    coordinates[spec.out[axis]] = i / layout.strides[axis] % layout.shape[axis];
                for (auto label : summed)
                    coordinates[label] = 0;
                float total = 0;
                // Visit summed labels in the nesting order of the generated loops.
                for (bool more = true; more;) {
                    auto term = asFloat(values[step.a][offset(lhs, spec.lhs)]);
                    if (rhs)
                        term *= asFloat(values[step.b][offset(*rhs, spec.rhs)]);
                    total += term;
                    more = false;
                    for (size_t k = summed.size(); k-- > 0;) {
                        if (++coordinates[summed[k]] < resolvedExtent(spec.extents[summed[k]])) {
                            more = true;
                            break;
                        }
                        coordinates[summed[k]] = 0;
                    }
                }
                out[i] = fromFloat(total);
            }
            break;
        }
        case Kind::scatter: {
            std::ranges::fill(out, scatterIdentity(step.op, step.type));
            const auto num = numOf(step.type);
            const auto mask = step.type == DType::uint8 ? 255u : ~0u;
            const auto width = layout.strides.front();
            for (uint32_t i = 0; i < values[step.b].size(); ++i) {
                auto row = values[step.a][i / width];
                if (row < layout.shape.front()) {
                    auto& accumulator = out[row * width + i % width];
                    accumulator = binaryWord(step.op, num, accumulator, values[step.b][i]) & mask;
                }
            }
            break;
        }
        }
    }

    std::vector<HostResult> result;
    for (auto id : impl->outputs) {
        const auto type = impl->instructions[id].type;
        if (type == DType::uint8) {
            result.emplace_back(std::vector<uint8_t>(values[id].begin(), values[id].end()));
        } else if (type == DType::uint32) {
            result.emplace_back(values[id]);
        } else if (type == DType::int32) {
            std::vector<int32_t> output(values[id].size());
            std::ranges::transform(values[id], output.begin(), asInt);
            result.emplace_back(std::move(output));
        } else {
            std::vector<float> output(values[id].size());
            std::ranges::transform(values[id], output.begin(), [&](uint32_t word) {
                return roundFloat(asFloat(word), type);
            });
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
            throw std::invalid_argument("evaluate supports floating-point outputs; use evaluateTyped for integers");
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
    for (const auto& invocation : invocations)
        frame.dispatch(invocation.dispatch());
}

namespace {

// Evaluates one loop or branch test on the GPU. The control buffer holds a latch per loop, then
// indirect dispatch arguments for every governed slot, then the workgroup counts each slot restores.
// A pass writes its direct children's arguments, and zeroes deeper loops' arguments when it stops,
// because their own tests are skipped with it.
constexpr const char* controlShader = R"glsl(#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Condition { uint word[]; } condition;
layout(std430, binding = 1) buffer Control { uint word[]; } control;
layout(push_constant, std430) uniform Arguments {
    uint latch, first, floating, childBegin, childEnd, descendantEnd, slotBase, templateBase;
} args;
shared bool running;
void main() {
    uint lane = gl_LocalInvocationIndex;
    if (lane == 0u) {
        uint bits = condition.word[0];
        bool holds = args.floating != 0u ? (bits & 0x7fffffffu) != 0u : bits != 0u;
        running = holds && (args.first != 0u || control.word[args.latch] != 0u);
        control.word[args.latch] = running ? 1u : 0u;
    }
    barrier();
    for (uint slot = args.childBegin + lane; slot < args.descendantEnd; slot += 64u) {
        uint base = args.slotBase + 3u * slot;
        if (slot < args.childEnd) {
            uint source = args.templateBase + 3u * slot;
            for (uint axis = 0u; axis < 3u; ++axis)
                control.word[base + axis] = running ? control.word[source + axis] : 0u;
        } else if (!running) {
            for (uint axis = 0u; axis < 3u; ++axis)
                control.word[base + axis] = 0u;
        }
    }
}
)glsl";

} // namespace

struct Sequence::Impl {
    using Invocation = Program::Impl::Invocation;

    struct Dispatch {
        std::shared_ptr<const Program::Impl> program; // Keeps pipelines and scratch storage alive.
        std::shared_ptr<const Invocation> invocation;
    };
    struct Loop;
    using Node = std::variant<Dispatch, std::shared_ptr<const Loop>>;
    struct Loop {
        BufferRegion condition;
        bool floating;
        uint32_t iterations;
        std::vector<Node> body;
        std::vector<std::shared_ptr<Tensor>> ownedTensors;
    };

    std::vector<Node> nodes;
    std::vector<std::shared_ptr<Tensor>> ownedTensors;
    std::vector<std::weak_ptr<IResourceOwner>> resources;
    IVulkanDevice* device = nullptr;

    // Commands are flattened from the nodes when the sequence first runs after a change.
    mutable std::mutex mutex;
    mutable bool built = false;
    mutable std::vector<Invocation> controlTests;
    mutable std::vector<ComputeDispatch> dispatches;
    mutable std::vector<size_t> descriptorSources;
    mutable std::shared_ptr<const std::byte> plan;
    mutable std::unique_ptr<ResourceGroup> control;

    void require(IResourceOwner& resource, std::vector<std::weak_ptr<IResourceOwner>>& added) const {
        auto owner = resource.weak_from_this();
        auto same = [&](const auto& other) { return !owner.owner_before(other) && !other.owner_before(owner); };
        if (std::ranges::none_of(resources, same) && std::ranges::none_of(added, same))
            added.push_back(std::move(owner));
    }

    void appendInvocations(std::shared_ptr<const Program::Impl> program, std::vector<Invocation> invocations) {
        std::lock_guard lock(mutex);
        auto* target = device;
        std::vector<std::weak_ptr<IResourceOwner>> added;
        auto addResource = [&](IResourceOwner& resource) {
            auto group = resource.activeGroup();
            if (target && group->device != target)
                throw std::invalid_argument("tensor sequence programs and buffers must use the same device");
            target = group->device;
            require(resource, added);
        };
        for (const auto& invocation : invocations) {
            auto* pipeline = dynamic_cast<IComputePipeline*>(invocation.pipeline);
            if (!pipeline)
                throw std::invalid_argument("tensor sequencing requires a Vulkan compute pipeline");
            addResource(*pipeline);
            for (const auto& binding : invocation.bindings) {
                auto* buffer = dynamic_cast<IBuffer*>(binding.region.buffer);
                if (!buffer || !buffer->usage().has(BufferUsageFlag::Storage))
                    throw std::invalid_argument("tensor sequencing requires Vulkan storage buffers");
                addResource(*buffer);
                const auto& limits = target->vkDeviceProperties()->limits;
                if (binding.region.byteOffset % limits.minStorageBufferOffsetAlignment ||
                    binding.region.byteSize > limits.maxStorageBufferRange)
                    throw std::invalid_argument("invalid tensor sequence storage buffer range or alignment");
            }
        }
        std::vector<Dispatch> stages;
        stages.reserve(invocations.size());
        for (auto& invocation : invocations)
            stages.push_back({program, std::make_shared<const Invocation>(std::move(invocation))});
        resources.reserve(resources.size() + added.size());
        nodes.reserve(nodes.size() + stages.size());
        resources.insert(resources.end(), added.begin(), added.end());
        for (auto& stage : stages)
            nodes.emplace_back(std::move(stage));
        device = target;
        built = false;
    }

    void useDevice(IVulkanDevice* other) {
        if (device && other && device != other)
            throw std::invalid_argument("tensor sequence programs and buffers must use the same device");
        if (other)
            device = other;
    }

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

    struct LoopLayout {
        uint32_t latch, childBegin, childEnd, descendantEnd;
        std::vector<LoopLayout> nested;
    };

    void build() const {
        if (built)
            return;
        dispatches.clear();
        controlTests.clear();
        control.reset();
        uint32_t latches = 0;
        std::vector<std::array<uint32_t, 3>> templates;
        const auto allocate = [&](auto&& self, const Loop& loop) -> LoopLayout {
            LoopLayout layout{.latch = latches++, .childBegin = uint32_t(templates.size())};
            for (const auto& node : loop.body) {
                if (const auto* dispatch = std::get_if<Dispatch>(&node))
                    templates.push_back(dispatch->invocation->groups);
                else
                    templates.push_back({1, 1, 1});
            }
            layout.childEnd = uint32_t(templates.size());
            for (const auto& node : loop.body)
                if (const auto* nested = std::get_if<std::shared_ptr<const Loop>>(&node))
                    layout.nested.push_back(self(self, **nested));
            layout.descendantEnd = uint32_t(templates.size());
            return layout;
        };
        std::vector<LoopLayout> layouts;
        for (const auto& node : nodes)
            if (const auto* loop = std::get_if<std::shared_ptr<const Loop>>(&node))
                layouts.push_back(allocate(allocate, **loop));

        Buffer* buffer = nullptr;
        ComputePipeline* pipeline = nullptr;
        const auto slotBase = latches, templateBase = latches + 3 * uint32_t(templates.size());
        if (latches) {
            control = device->publicDevice()->addResourceGroup();
            std::vector<uint32_t> words(templateBase + 3 * templates.size());
            for (size_t slot = 0; slot < templates.size(); ++slot)
                std::ranges::copy(templates[slot], words.begin() + templateBase + 3 * slot);
            const auto bytes = words.size() * sizeof(uint32_t);
            buffer = control->allocateBuffer(bytes, BufferUsageFlag::Storage | BufferUsageFlag::Indirect |
                                                    BufferUsageFlag::Writable);
            buffer->setData(0, reinterpret_cast<const char*>(words.data()), bytes);
            pipeline = control->addComputePipeline(Shader::compile(controlShader, ShaderType::compute), 2,
                                                   8 * sizeof(uint32_t));
        }
        const auto slot = [&](uint32_t index) {
            return BufferRegion{buffer, (slotBase + 3 * size_t(index)) * sizeof(uint32_t), 3 * sizeof(uint32_t)};
        };
        const auto emit = [&](auto&& self, const Loop& loop, const LoopLayout& layout,
                              std::optional<uint32_t> governor) -> void {
            const auto testSlot = governor ? slot(*governor) : BufferRegion{};
            const auto test = [&](bool first) {
                // The dispatch borrows the two vectors owned by this invocation.
                const auto& invocation = controlTests.emplace_back(Invocation{
                    .bindings = {{loop.condition, ComputeAccess::read},
                                 {{buffer, 0, buffer->size()}, ComputeAccess::readWrite}},
                    .constants = {layout.latch, first, loop.floating, layout.childBegin, layout.childEnd,
                                  layout.descendantEnd, slotBase, templateBase},
                    .groups = {1, 1, 1}, .pipeline = pipeline});
                return invocation.dispatch(testSlot);
            };
            const auto firstTest = test(true), laterTest = test(false);
            for (uint32_t pass = 0; pass < loop.iterations; ++pass) {
                dispatches.push_back(pass ? laterTest : firstTest);
                size_t nested = 0;
                for (uint32_t k = 0; k < loop.body.size(); ++k) {
                    const auto& node = loop.body[k];
                    if (const auto* dispatch = std::get_if<Dispatch>(&node))
                        dispatches.push_back(dispatch->invocation->dispatch(slot(layout.childBegin + k)));
                    else
                        self(self, *std::get<std::shared_ptr<const Loop>>(node), layout.nested[nested++],
                             layout.childBegin + k);
                }
            }
        };
        size_t next = 0;
        for (const auto& node : nodes) {
            if (const auto* dispatch = std::get_if<Dispatch>(&node))
                dispatches.push_back(dispatch->invocation->dispatch());
            else
                emit(emit, *std::get<std::shared_ptr<const Loop>>(node), layouts[next++], std::nullopt);
        }

        // Descriptor contents depend only on the pipeline layout and ordered buffer regions.
        // Constants, indirect arguments and access tracking remain specific to each dispatch.
        const auto regionKey = [](const ComputeBinding& binding) {
            const auto& r = binding.region;
            return std::tuple{reinterpret_cast<std::uintptr_t>(r.buffer), r.byteOffset, r.byteSize};
        };
        const auto less = [&](size_t a, size_t b) {
            const auto& lhs = dispatches[a];
            const auto& rhs = dispatches[b];
            if (lhs.pipeline != rhs.pipeline) return std::less<>{}(lhs.pipeline, rhs.pipeline);
            return std::ranges::lexicographical_compare(lhs.bindings, rhs.bindings, {}, regionKey, regionKey);
        };
        std::set<size_t, decltype(less)> first(less);
        descriptorSources.clear();
        for (size_t i = 0; i < dispatches.size(); ++i)
            descriptorSources.push_back(*first.insert(i).first);
        if (first.size() == dispatches.size()) descriptorSources.clear();
        plan = std::make_shared<const std::byte>();
        built = true;
    }

    template<class Submit>
    auto withBatch(Device* target, uint32_t repetitions, Submit submit) const {
        std::lock_guard lock(mutex);
        if (!repetitions || nodes.empty())
            return submit(ComputeBatch{});
        if (target && dynamic_cast<IVulkanDevice*>(target) != device)
            throw std::invalid_argument("tensor sequence belongs to another device");
        auto retained = retain();
        build();
        return submit(ComputeBatch{dispatches, repetitions, descriptorSources, plan});
    }
};

Sequence::Sequence() : impl(std::make_unique<Impl>()) {}
Sequence::~Sequence() = default;
Sequence::Sequence(Sequence&&) noexcept = default;
Sequence& Sequence::operator=(Sequence&&) noexcept = default;

size_t Sequence::writableBytes() const {
    std::lock_guard lock(impl->mutex);
    std::unordered_set<Buffer*> buffers;
    size_t bytes = 0;
    auto visit = [&](auto&& self, const std::vector<Impl::Node>& nodes) -> void {
        for (const auto& node : nodes) {
            if (const auto* dispatch = std::get_if<Impl::Dispatch>(&node)) {
                for (const auto& binding : dispatch->invocation->bindings)
                    if (binding.access != ComputeAccess::read && buffers.insert(binding.region.buffer).second)
                        bytes += binding.region.buffer->size();
            } else self(self, std::get<std::shared_ptr<const Impl::Loop>>(node)->body);
        }
    };
    visit(visit, impl->nodes);
    return bytes;
}

void Sequence::retainTensor(std::shared_ptr<Tensor> tensor) {
    impl->ownedTensors.emplace_back(std::move(tensor));
}

void Sequence::append(const Program& program, std::span<const Argument> inputs,
                      std::span<const TensorView> outputs) {
    requireFrameBindings(inputs, outputs);
    auto invocations = program.impl->bind(inputs, outputs);
    impl->appendInvocations(program.impl, std::move(invocations));
}

void Sequence::appendDispatch(ComputePipeline& pipeline, std::span<const ComputeBinding> bindings,
                              std::array<uint32_t, 3> groups, std::span<const std::byte> constants) {
    if (constants.size() % sizeof(uint32_t))
        throw std::invalid_argument("compute push constants must be word aligned");
    std::vector<Impl::Invocation> invocations(1);
    auto& invocation = invocations.front();
    invocation.pipeline = &pipeline;
    invocation.groups = groups;
    invocation.bindings.assign(bindings.begin(), bindings.end());
    invocation.constants.resize(constants.size() / sizeof(uint32_t));
    if (!constants.empty())
        std::memcpy(invocation.constants.data(), constants.data(), constants.size());
    impl->appendInvocations(nullptr, std::move(invocations));
}

void Sequence::extend(const Sequence& body, uint32_t repetitions, Device& device) {
    if (!repetitions) return;
    // StreamGraph always builds a distinct destination sequence.
    std::scoped_lock lock(impl->mutex, body.impl->mutex);
    if (body.impl->nodes.empty()) return;
    if (body.impl->device != dynamic_cast<IVulkanDevice*>(&device))
        throw std::invalid_argument("stream graph stage belongs to another device");
    impl->useDevice(body.impl->device);
    const auto& nodes = body.impl->nodes;
    if (repetitions > (impl->nodes.max_size() - impl->nodes.size()) / nodes.size())
        throw std::length_error("too many stream graph stages");
    impl->nodes.reserve(impl->nodes.size() + nodes.size() * repetitions);
    for (uint32_t i = 0; i < repetitions; ++i)
        impl->nodes.insert(impl->nodes.end(), nodes.begin(), nodes.end());
    impl->ownedTensors.insert(impl->ownedTensors.end(), body.impl->ownedTensors.begin(), body.impl->ownedTensors.end());
    impl->resources.insert(impl->resources.end(), body.impl->resources.begin(), body.impl->resources.end());
    impl->built = false;
}

void Sequence::appendIf(const TensorView& condition, const Sequence& body) {
    appendWhile(condition, body, 1);
}

void Sequence::appendWhile(const TensorView& condition, const Sequence& body, uint32_t maxIterations) {
    condition.requireFrame(nullptr);
    if (dtype_size(condition.dtype()) != sizeof(uint32_t))
        throw std::invalid_argument("sequence conditions must be float32, int32 or uint32");
    auto* buffer = dynamic_cast<IBuffer*>(condition.region().buffer);
    if (!buffer || !buffer->usage().has(BufferUsageFlag::Storage))
        throw std::invalid_argument("sequence conditions require Vulkan storage buffers");
    auto* conditionDevice = buffer->activeGroup()->device;
    if (condition.region().byteOffset % conditionDevice->vkDeviceProperties()->limits.minStorageBufferOffsetAlignment)
        throw std::invalid_argument("sequence conditions need an offset aligned for storage buffers");
    std::vector<Impl::Node> nodes;
    std::vector<std::shared_ptr<Tensor>> ownedTensors;
    std::vector<std::weak_ptr<IResourceOwner>> resources;
    {
        std::lock_guard lock(body.impl->mutex);
        nodes = body.impl->nodes;
        ownedTensors = body.impl->ownedTensors;
        resources = body.impl->resources;
    }
    std::lock_guard lock(impl->mutex);
    impl->useDevice(conditionDevice);
    impl->useDevice(body.impl->device);
    std::vector<std::weak_ptr<IResourceOwner>> added;
    impl->require(*buffer, added);
    for (const auto& resource : resources)
        if (auto owner = resource.lock())
            impl->require(*owner, added);
    if (!maxIterations)
        return;
    impl->resources.insert(impl->resources.end(), added.begin(), added.end());
    const auto region = condition.region();
    impl->nodes.push_back(std::make_shared<const Impl::Loop>(Impl::Loop{
        {region.buffer, region.byteOffset, sizeof(uint32_t)}, condition.dtype() == DType::float32, maxIterations,
        std::move(nodes), std::move(ownedTensors)}));
    impl->built = false;
}

void Sequence::run(Device& device, uint32_t repetitions) const {
    impl->withBatch(&device, repetitions, [&](ComputeBatch batch) {
        if (!batch.commands.empty()) {
            impl->device->submitComputeBatch(batch)->wait();
            _collectSubmissions(*impl->device);
        }
    });
}

std::shared_ptr<ComputeSubmission> Sequence::submit(Device& device, uint32_t repetitions) const {
    return impl->withBatch(&device, repetitions, [&](ComputeBatch batch) {
        return batch.commands.empty() ? device.submitCompute({}) : impl->device->submitComputeBatch(batch);
    });
}

void Sequence::record(DrawContext& frame, uint32_t repetitions) const {
    impl->withBatch(nullptr, repetitions, [&](ComputeBatch batch) {
        if (batch.commands.empty()) return;
        if (auto* context = dynamic_cast<IDrawContext*>(&frame)) {
            context->recordComputeBatch(batch);
        } else {
            for (uint32_t repeat = 0; repeat < repetitions; ++repeat)
                for (const auto& command : batch.commands)
                    frame.dispatch(command);
        }
    });
}

} // namespace hotfish::tensor
