// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <functional>
#include <hotfish/ray.hpp>
#include <hotfish/shadergraph.hpp>
#include <hotfish/tensor.hpp>

namespace hotfish::shader {
/// A compiled compute dispatch or full-screen triangle. The device, target and
/// storage buffers must remain alive through execution.
struct KernelProgram {
    ComputePipeline* compute = nullptr;
    Pipeline* graphics = nullptr;
    DescriptorSet* descriptors = nullptr;
    std::array<uint32_t, 3> groups{};
    std::vector<ComputeBinding> bindings;
    uint32_t constantBytes = 0;
    HOTFISH_PUBLIC void run(Device&, std::span<const std::byte> constants = {}) const;
    HOTFISH_PUBLIC void append(tensor::Sequence&, std::span<const std::byte> constants = {}) const;
    HOTFISH_PUBLIC void draw(DrawContext&, std::span<const std::byte> constants = {}) const;
};

/// Typed, lexically scoped GLSL construction for compute, full-screen and
/// material fragment stages. Build callbacks run once during construction.
class ShaderKernel {
public:
    using Dimensions = std::array<uint32_t, 3>;
    using Bounds = std::array<std::array<float, 3>, 2>;
    struct Value {
        std::string type, name;
        std::weak_ptr<int> scope;
    };
    using Values = std::vector<Value>;
    using Body = std::function<Values(Values)>;
    using Condition = std::function<Value(Values)>;
    using Target = std::variant<std::monostate, Window*, RenderPass*, Subpass*>;
    enum Stage { Compute, Fullscreen, Scene };
    HOTFISH_PUBLIC ShaderKernel(Stage, Dimensions domain = {1, 1, 1}, Dimensions localSize = {64, 1, 1});
    ShaderKernel(const ShaderKernel&) = delete;
    static ShaderKernel compute(Dimensions domain, Dimensions localSize = {64, 1, 1}) {
        return {Compute, domain, localSize};
    }
    static ShaderKernel fullscreen() { return {Fullscreen}; }
    HOTFISH_PUBLIC Value invocation(uint32_t axis) const;
    HOTFISH_PUBLIC Value pixel() const;
    HOTFISH_PUBLIC Value ref(std::string type, std::string expression) const;
    HOTFISH_PUBLIC Value literal(float) const;
    HOTFISH_PUBLIC Value integer(int32_t) const;
    HOTFISH_PUBLIC Value unsignedInteger(uint32_t) const;
    HOTFISH_PUBLIC Value boolean(bool) const;
    /// Select vector components (e.g. "yzx") or a member of a ray hit.
    HOTFISH_PUBLIC Value member(Value, std::string field) const;
    HOTFISH_PUBLIC Value unary(std::string op, Value);
    /// Construct vectors, cast scalars or apply a typed GLSL intrinsic.
    /// Numeric functions broadcast floating point scalars to the vector width.
    HOTFISH_PUBLIC Value builtin(std::string function, Values arguments);
    HOTFISH_PUBLIC Value let(std::string type, std::string expression);
    HOTFISH_PUBLIC void check(const Value&, std::string_view type = {}) const;
    HOTFISH_PUBLIC Value call(std::string function, std::string type, Values args);
    HOTFISH_PUBLIC Value binary(std::string op, Value lhs, Value rhs);
    HOTFISH_PUBLIC Value select(Value test, Value yes, Value no);
    HOTFISH_PUBLIC Value uniform(uint32_t width = 1);
    HOTFISH_PUBLIC size_t storage(tensor::TensorView, ComputeAccess access = ComputeAccess::read);
    HOTFISH_PUBLIC Value load(size_t binding, Value index);
    HOTFISH_PUBLIC void store(size_t binding, Value index, Value value, bool atomic = false);
    HOTFISH_PUBLIC Value field(tensor::TensorView, Bounds bounds);
    HOTFISH_PUBLIC Value sample(Value field, Value position);
    HOTFISH_PUBLIC Value trace(std::shared_ptr<RayScene>, Value origin, Value direction, Value nearT, Value farT,
                               uint32_t mask = 255);
    HOTFISH_PUBLIC Value visible(std::shared_ptr<RayScene>, Value origin, Value target, Value epsilon,
                                 uint32_t mask = 255);
    HOTFISH_PUBLIC Value fresnel(Value cosine, Value from, Value to);
    HOTFISH_PUBLIC Value refract(Value direction, Value normal, Value eta);
    HOTFISH_PUBLIC void beginWhen(Value condition);
    HOTFISH_PUBLIC void end();
    HOTFISH_PUBLIC void forRange(Value first, Value stop, const std::function<void(Value)>&);
    HOTFISH_PUBLIC Values branch(Value condition, const std::function<Values()>& yes,
                                 const std::function<Values()>& no);
    HOTFISH_PUBLIC Values iterate(Values initial, uint32_t limit, const Body&, const Condition& condition = {});
    HOTFISH_PUBLIC void fragment(Value color);
    HOTFISH_PUBLIC std::string glsl() const;
    HOTFISH_PUBLIC KernelProgram compile(ResourceGroup&, Target target = {}) const;
    /// Create argument references in order, then connect the corresponding pins in block().
    HOTFISH_PUBLIC Value argument(std::string type);
    HOTFISH_PUBLIC ShaderBlock* block(ShaderGraph&, const std::vector<AbstractOutput*>& inputs,
                                      const Values& outputs) const;

private:
    struct Storage {
        tensor::TensorView view;
        std::string type;
        ComputeAccess access;
        size_t offset;
    };
    Stage stage;
    Dimensions domain, local;
    std::vector<std::shared_ptr<int>> scopes;
    std::vector<Storage> buffers;
    std::vector<std::string> lines, args;
    std::shared_ptr<RayScene> scene;
    std::string helpers, color;
    uint32_t serial = 0, constants = 0;
    std::string name();
    void emit(std::string line);
    void begin(std::string header);
    size_t bind(tensor::TensorView, std::string, ComputeAccess);
    std::string address(size_t, Value) const;
    Value useScene(std::shared_ptr<RayScene>, uint32_t);
    Value condition(Value);
};
}  // namespace hotfish::shader
