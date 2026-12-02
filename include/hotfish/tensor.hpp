#ifndef INC_HOTFISH_TENSOR_HPP
#define INC_HOTFISH_TENSOR_HPP

#include <hotfish/hotfish.hpp>

#include <variant>

namespace hotfish::tensor {

using Shape = std::vector<uint32_t>;

/// A strided float32 or uint32 interpretation of a Direct buffer region.
class TensorView {
public:
    /// Use element strides. An empty stride list selects a packed row-major layout.
    HOTFISH_PUBLIC TensorView(BufferRegion region, Shape shape, Shape strides = {}, DType dtype = DType::float32);
    const Shape& shape() const { return dimensions; }
    const Shape& strides() const { return elementStrides; }
    BufferRegion region() const { return storage; }
    /// Scalar type stored in the buffer.
    DType dtype() const { return type; }

private:
    Shape dimensions, elementStrides;
    BufferRegion storage;
    DType type;
};

/// Owns packed tensor storage allocated from a Direct resource group.
class Tensor {
public:
    HOTFISH_PUBLIC Tensor(ResourceGroup& resources, Shape shape, BufferUsage usage = {},
                          DType dtype = DType::float32);
    const TensorView& view() const { return values; }

private:
    std::unique_ptr<ResourceGroup> resources;
    TensorView values;
};

struct ExprNode;

/// A symbolic tensor expression with inferred shape and scalar type.
class Expr {
public:
    /// Create a scalar constant.
    HOTFISH_PUBLIC Expr(float constant);
    HOTFISH_PUBLIC const Shape& shape() const;
    HOTFISH_PUBLIC DType dtype() const;
    /// Gather rows using a uint32 expression.
    HOTFISH_PUBLIC Expr operator[](const Expr& indices) const;

    friend HOTFISH_PUBLIC Expr operator+(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr operator-(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr operator*(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr operator/(const Expr& lhs, const Expr& rhs);

private:
    std::shared_ptr<const ExprNode> node;
    explicit Expr(std::shared_ptr<const ExprNode> node) : node(std::move(node)) {}
    static Expr binary(char op, const Expr& lhs, const Expr& rhs);

    friend HOTFISH_PUBLIC Expr input(std::string name, Shape shape, DType dtype);
    friend HOTFISH_PUBLIC Expr parameter(std::string name);
    friend HOTFISH_PUBLIC Expr gather(const Expr& values, const Expr& indices);
    friend HOTFISH_PUBLIC Expr select(const Expr& values, uint32_t axis, uint32_t index);
    friend HOTFISH_PUBLIC Expr unsqueeze(const Expr& values, uint32_t axis);
    friend HOTFISH_PUBLIC Expr maximum(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr sum(const Expr& values, uint32_t axis);
    friend HOTFISH_PUBLIC Expr norm(const Expr& values, uint32_t axis);
    friend HOTFISH_PUBLIC Expr scatter_sum(const Expr& indices, const Expr& values, uint32_t size);
    friend class Program;
};

/// Declare a tensor input with a compile-time shape.
HOTFISH_PUBLIC Expr input(std::string name, Shape shape, DType dtype = DType::float32);
/// Declare a runtime scalar parameter.
HOTFISH_PUBLIC Expr parameter(std::string name);

/// Replace the first axis of values with the shape of indices. Out-of-range indices yield zero.
HOTFISH_PUBLIC Expr gather(const Expr& values, const Expr& indices);
/// Select a fixed index on an axis and remove that axis.
HOTFISH_PUBLIC Expr select(const Expr& values, uint32_t axis, uint32_t index);
/// Insert a size-one axis.
HOTFISH_PUBLIC Expr unsqueeze(const Expr& values, uint32_t axis);
/// Elementwise maximum of two float32 expressions.
HOTFISH_PUBLIC Expr maximum(const Expr& lhs, const Expr& rhs);
/// Sum float32 elements along an axis and remove that axis.
HOTFISH_PUBLIC Expr sum(const Expr& values, uint32_t axis);
/// Take the float32 Euclidean norm along an axis and remove that axis.
HOTFISH_PUBLIC Expr norm(const Expr& values, uint32_t axis);
/// Replace the index-shaped prefix of values with one axis of the given size, summing repeated destinations.
/// Out-of-range indices are skipped. Vulkan may sum floating-point contributions in any order.
HOTFISH_PUBLIC Expr scatter_sum(const Expr& indices, const Expr& values, uint32_t size);

using Argument = std::variant<float, TensorView>;
using HostArgument = std::variant<std::span<const float>, float, std::span<const uint32_t>>;
using HostResult = std::variant<std::vector<float>, std::vector<uint32_t>>;

/// A reusable Vulkan program that evaluates tensor expressions in ordered dispatches.
class Program {
public:
    HOTFISH_PUBLIC Program(Program&&) noexcept;
    HOTFISH_PUBLIC Program& operator=(Program&&) noexcept;
    HOTFISH_PUBLIC ~Program();

    /// Generated GLSL for the first dispatch.
    HOTFISH_PUBLIC const std::string& glsl() const;
    /// Generated GLSL in dispatch order.
    HOTFISH_PUBLIC std::vector<std::string> shaders() const;
    /// Workgroup counts for the first dispatch.
    HOTFISH_PUBLIC std::array<uint32_t, 3> workgroups() const;
    /// Evaluate float32 outputs on the CPU with packed inputs for reference.
    HOTFISH_PUBLIC std::vector<std::vector<float>> evaluate(std::span<const HostArgument> inputs) const;
    /// Evaluate typed outputs on the CPU with packed inputs for reference.
    HOTFISH_PUBLIC std::vector<HostResult> evaluateTyped(std::span<const HostArgument> inputs) const;
    /// Execute the program and wait for completion.
    HOTFISH_PUBLIC void run(Device& device, std::span<const Argument> inputs,
                            std::span<const TensorView> outputs) const;
    /// Record the program before the frame's first render pass.
    HOTFISH_PUBLIC void record(DrawContext& frame, std::span<const Argument> inputs,
                               std::span<const TensorView> outputs) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    explicit Program(std::unique_ptr<Impl> impl);
    static Program make(ResourceGroup& resources, std::span<const Expr> inputs,
                        std::span<const Expr> outputs);

    friend HOTFISH_PUBLIC Program compile(ResourceGroup& resources, std::span<const Expr> inputs,
                                         std::span<const Expr> outputs);
};

/// Compile symbolic expressions into Vulkan dispatches. Arguments are bound in declaration order.
HOTFISH_PUBLIC Program compile(ResourceGroup& resources, std::span<const Expr> inputs,
                               std::span<const Expr> outputs);

} // namespace hotfish::tensor

#endif
