#ifndef INC_HOTFISH_TENSOR_HPP
#define INC_HOTFISH_TENSOR_HPP

#include <hotfish/hotfish.hpp>

#include <variant>

namespace hotfish::tensor {

using Shape = std::vector<uint32_t>;

/// A strided float32 interpretation of a Direct buffer region.
class TensorView {
public:
    /// Use element strides. An empty stride list selects a packed row-major layout.
    HOTFISH_PUBLIC TensorView(BufferRegion region, Shape shape, Shape strides = {});
    const Shape& shape() const { return dimensions; }
    const Shape& strides() const { return elementStrides; }
    BufferRegion region() const { return storage; }

private:
    Shape dimensions, elementStrides;
    BufferRegion storage;
};

/// Owns packed float32 storage allocated from a Direct resource group.
class Tensor {
public:
    HOTFISH_PUBLIC Tensor(ResourceGroup& resources, Shape shape, BufferUsage usage = {});
    const TensorView& view() const { return values; }

private:
    std::unique_ptr<ResourceGroup> resources;
    TensorView values;
};

struct ExprNode;

/// A symbolic float32 tensor expression with inferred shape.
class Expr {
public:
    /// Create a scalar constant.
    HOTFISH_PUBLIC Expr(float constant);
    HOTFISH_PUBLIC const Shape& shape() const;

    friend HOTFISH_PUBLIC Expr operator+(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr operator-(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr operator*(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr operator/(const Expr& lhs, const Expr& rhs);

private:
    std::shared_ptr<const ExprNode> node;
    explicit Expr(std::shared_ptr<const ExprNode> node) : node(std::move(node)) {}
    static Expr binary(char op, const Expr& lhs, const Expr& rhs);

    friend HOTFISH_PUBLIC Expr input(std::string name, Shape shape);
    friend HOTFISH_PUBLIC Expr parameter(std::string name);
    friend class Program;
};

/// Declare a tensor input with a compile-time shape.
HOTFISH_PUBLIC Expr input(std::string name, Shape shape);
/// Declare a runtime scalar parameter.
HOTFISH_PUBLIC Expr parameter(std::string name);

using Argument = std::variant<float, TensorView>;
using HostArgument = std::variant<std::span<const float>, float>;

/// A reusable Vulkan program compiled from symbolic expressions with a shared output shape.
class Program {
public:
    HOTFISH_PUBLIC Program(Program&&) noexcept;
    HOTFISH_PUBLIC Program& operator=(Program&&) noexcept;
    HOTFISH_PUBLIC ~Program();

    /// Generated Vulkan GLSL for this program.
    HOTFISH_PUBLIC const std::string& glsl() const;
    /// Number of workgroups dispatched by the program.
    HOTFISH_PUBLIC std::array<uint32_t, 3> workgroups() const;
    /// Evaluate the program on the CPU with packed inputs for reference.
    HOTFISH_PUBLIC std::vector<std::vector<float>> evaluate(std::span<const HostArgument> inputs) const;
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

/// Compile float32 expressions into one dispatch. Arguments are bound in declaration order.
HOTFISH_PUBLIC Program compile(ResourceGroup& resources, std::span<const Expr> inputs,
                               std::span<const Expr> outputs);

} // namespace hotfish::tensor

#endif
