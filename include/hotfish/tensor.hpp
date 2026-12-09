// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Vulkan tensor storage, symbolic expressions, and ordered compute programs.

#ifndef INC_HOTFISH_TENSOR_HPP
#define INC_HOTFISH_TENSOR_HPP

#include <hotfish/hotfish.hpp>

#include <variant>

namespace hotfish::geom { class SignedDistanceField; }

namespace hotfish::tensor {

/// Axis extents from outermost to innermost. An empty shape represents a scalar.
using Shape = std::vector<uint32_t>;

/// A strided float32 or uint32 interpretation of a Direct buffer region.
class TensorView {
public:
    /// Use element strides. An empty stride list selects a packed row-major layout.
    HOTFISH_PUBLIC TensorView(BufferRegion region, Shape shape, Shape strides = {}, DType dtype = DType::float32);
    /// Create a packed float32 view usable only while recording this frame.
    static HOTFISH_PUBLIC TensorView forFrame(DrawContext& frame, BufferRegion region, Shape shape);
    /// Get the shape expected by this buffer view.
    const Shape& shape() const { return dimensions; }
    /// Get strides measured in elements, in the same axis order as the shape.
    const Shape& strides() const { return elementStrides; }
    /// Get the backing buffer and its byte range.
    BufferRegion region() const { return storage; }
    /// Scalar type stored in the buffer.
    DType dtype() const { return type; }
    /// Check whether all dimensions use packed row-major strides.
    HOTFISH_PUBLIC bool isPacked() const;
    /// Reject a frame-local view unless used in its originating active frame.
    HOTFISH_PUBLIC void requireFrame(const DrawContext* frame) const;

private:
    Shape dimensions, elementStrides;
    BufferRegion storage;
    DType type;
    const DrawContext* ownerFrame = nullptr;
    std::chrono::high_resolution_clock::time_point frameTime{};
};

/// Owns packed tensor storage allocated from a Direct resource group.
class Tensor {
public:
    /// Borrowed pointer and device information for the current external access period.
    struct ExternalMemory {
        /// Base address of the allocation in host memory or on the CUDA device.
        void* data;
        int cudaDevice; ///< CUDA device index, or -1 for host memory.
    };

    /// Allocate packed row-major storage owned by a child of the supplied resource group.
    HOTFISH_PUBLIC Tensor(ResourceGroup& resources, Shape shape, BufferUsage usage = {},
                          DType dtype = DType::float32);
    /// Get the tensor's packed buffer view.
    const TensorView& view() const { return values; }

    /// Wait for Vulkan and hand the storage over to the host or CUDA runtime.
    /// Requires host-coherent Shared storage or a CudaShared allocation. Finish recording frames first.
    HOTFISH_PUBLIC ExternalMemory beginExternalAccess();
    /// Queue the Vulkan-to-CUDA handoff on this CUDA stream and return without waiting on the host.
    /// Use the allocation only on this stream until endExternalAccess queues the handoff back to Vulkan.
    HOTFISH_PUBLIC ExternalMemory beginExternalAccess(std::uintptr_t cudaStream);
    /// Complete external work and return the allocation to Vulkan.
    /// For stream-scoped access, enqueue the dependency and return without waiting on the host.
    HOTFISH_PUBLIC void endExternalAccess();

private:
    std::unique_ptr<ResourceGroup> resources;
    TensorView values;
};

/// Byte alignment required for compute storage buffer offsets on this device.
HOTFISH_PUBLIC size_t storageBufferAlignment(Device& device);

/// Copy rows between CUDA allocations during external access. The caller owns both allocations.
HOTFISH_PUBLIC void copyCudaRows(int cudaDevice, void* destination, size_t destinationPitch,
                                const void* source, size_t sourcePitch, size_t width, size_t rows);

/// Sample a signed distance grid directly from Vulkan tensor buffers.
class SignedDistanceSampler {
public:
    /// Upload a snapshot of the field to the resource group.
    HOTFISH_PUBLIC SignedDistanceSampler(ResourceGroup& resources, const geom::SignedDistanceField& field);
    HOTFISH_PUBLIC ~SignedDistanceSampler();
    /// Sample packed float32 (N, 3) points into packed (N, 4) distance and gradient rows, synchronously.
    /// Coordinates clamp to the grid. Nonfinite points produce NaNs.
    HOTFISH_PUBLIC void run(Device& device, const TensorView& points, const TensorView& samples) const;
    /// Record sampling in the current frame, before consuming the output.
    HOTFISH_PUBLIC void record(DrawContext& frame, const TensorView& points, const TensorView& samples) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

struct ExprNode;

/// A symbolic tensor expression with inferred shape and scalar type.
class Expr {
public:
    /// Create a scalar constant.
    HOTFISH_PUBLIC Expr(float constant);
    /// Get the inferred extents of the expression result.
    HOTFISH_PUBLIC const Shape& shape() const;
    /// Get the inferred scalar type of the expression result.
    HOTFISH_PUBLIC DType dtype() const;
    /// The name of an input declaration. Other expressions have an empty name.
    HOTFISH_PUBLIC const std::string& name() const;
    /// Whether this declaration binds a scalar push constant instead of a tensor buffer.
    HOTFISH_PUBLIC bool isParameter() const;
    /// Gather rows using a uint32 expression.
    HOTFISH_PUBLIC Expr operator[](const Expr& indices) const;

    /// Add two float32 expressions elementwise with broadcasting.
    friend HOTFISH_PUBLIC Expr operator+(const Expr& lhs, const Expr& rhs);
    /// Subtract the right float32 expression from the left elementwise with broadcasting.
    friend HOTFISH_PUBLIC Expr operator-(const Expr& lhs, const Expr& rhs);
    /// Multiply two float32 expressions elementwise with broadcasting.
    friend HOTFISH_PUBLIC Expr operator*(const Expr& lhs, const Expr& rhs);
    /// Divide the left float32 expression by the right elementwise with broadcasting.
    friend HOTFISH_PUBLIC Expr operator/(const Expr& lhs, const Expr& rhs);

private:
    std::shared_ptr<const ExprNode> node;
    explicit Expr(std::shared_ptr<const ExprNode> node) : node(std::move(node)) {}
    static Expr binary(char op, const Expr& lhs, const Expr& rhs);

    friend HOTFISH_PUBLIC Expr input(std::string name, Shape shape, DType dtype);
    friend HOTFISH_PUBLIC Expr parameter(std::string name);
    friend HOTFISH_PUBLIC Expr constant(Shape shape, std::span<const float> values);
    friend HOTFISH_PUBLIC Expr constant(Shape shape, std::span<const uint32_t> values);
    friend HOTFISH_PUBLIC Expr gather(const Expr& values, const Expr& indices);
    friend HOTFISH_PUBLIC Expr select(const Expr& values, uint32_t axis, uint32_t index);
    friend HOTFISH_PUBLIC Expr unsqueeze(const Expr& values, uint32_t axis);
    friend HOTFISH_PUBLIC Expr maximum(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr less(const Expr& lhs, const Expr& rhs);
    friend HOTFISH_PUBLIC Expr sqrt(const Expr& values);
    friend HOTFISH_PUBLIC Expr floor(const Expr& values);
    friend HOTFISH_PUBLIC Expr grid_index(const Expr& coordinates, uint32_t width, uint32_t height);
    friend HOTFISH_PUBLIC Expr atan2(const Expr& y, const Expr& x);
    friend HOTFISH_PUBLIC Expr stack(std::span<const Expr> values);
    friend HOTFISH_PUBLIC Expr materialize(const Expr& values);
    friend HOTFISH_PUBLIC Expr sum(const Expr& values, uint32_t axis);
    friend HOTFISH_PUBLIC Expr norm(const Expr& values, uint32_t axis);
    friend HOTFISH_PUBLIC Expr scatter_sum(const Expr& indices, const Expr& values, uint32_t size);
    friend HOTFISH_PUBLIC std::vector<Expr> vjp(std::span<const Expr> outputs, std::span<const Expr> wrt,
                                              std::span<const Expr> cotangents);
    friend class Program;
};

/// Declare a tensor input with a compile-time shape.
HOTFISH_PUBLIC Expr input(std::string name, Shape shape, DType dtype = DType::float32);
/// Declare a runtime scalar parameter.
HOTFISH_PUBLIC Expr parameter(std::string name);
/// Embed a packed, immutable float32 tensor in the program.
HOTFISH_PUBLIC Expr constant(Shape shape, std::span<const float> values);
/// Embed a packed, immutable uint32 tensor in the program.
HOTFISH_PUBLIC Expr constant(Shape shape, std::span<const uint32_t> values);

/// Replace the first axis of values with the shape of indices. Out-of-range indices yield zero.
HOTFISH_PUBLIC Expr gather(const Expr& values, const Expr& indices);
/// Select a fixed index on an axis and remove that axis.
HOTFISH_PUBLIC Expr select(const Expr& values, uint32_t axis, uint32_t index);
/// Insert a size-one axis.
HOTFISH_PUBLIC Expr unsqueeze(const Expr& values, uint32_t axis);
/// Elementwise maximum of two float32 expressions.
HOTFISH_PUBLIC Expr maximum(const Expr& lhs, const Expr& rhs);
/// Float32 comparison mask with zero derivative on either branch.
HOTFISH_PUBLIC Expr less(const Expr& lhs, const Expr& rhs);
HOTFISH_PUBLIC Expr sqrt(const Expr& values);
HOTFISH_PUBLIC Expr floor(const Expr& values);
/// Convert XYZ cell coordinates to x-fastest uint32 indices. Invalid cells yield UINT32_MAX.
HOTFISH_PUBLIC Expr grid_index(const Expr& coordinates, uint32_t width, uint32_t height);
HOTFISH_PUBLIC Expr atan2(const Expr& y, const Expr& x);
/// Stack matching float32 expressions along a new trailing axis.
HOTFISH_PUBLIC Expr stack(std::span<const Expr> values);
/// Evaluate a reused intermediate in its own dispatch.
HOTFISH_PUBLIC Expr materialize(const Expr& values);
/// Sum float32 elements along an axis and remove that axis.
HOTFISH_PUBLIC Expr sum(const Expr& values, uint32_t axis);
/// Take the float32 Euclidean norm along an axis and remove that axis.
HOTFISH_PUBLIC Expr norm(const Expr& values, uint32_t axis);
/// Replace the index-shaped prefix of values with one axis of the given size, summing repeated destinations.
/// Out-of-range indices are skipped. Vulkan may sum floating-point contributions in any order.
HOTFISH_PUBLIC Expr scatter_sum(const Expr& indices, const Expr& values, uint32_t size);

/// Differentiate float32 outputs with respect to float32 inputs or scalar parameters.
/// One cotangent of the same shape is required per output. Results are in wrt order.
HOTFISH_PUBLIC std::vector<Expr> vjp(std::span<const Expr> outputs, std::span<const Expr> wrt,
                                  std::span<const Expr> cotangents);
/// Differentiate a scalar loss with respect to a float32 input or scalar parameter.
HOTFISH_PUBLIC Expr grad(const Expr& loss, const Expr& wrt);

/// Runtime input bound to either a scalar parameter or a Vulkan buffer view.
using Argument = std::variant<float, TensorView>;
/// Reference evaluator input containing packed host data or a scalar parameter.
using HostArgument = std::variant<std::span<const float>, float, std::span<const uint32_t>>;
/// Packed typed output from the CPU reference evaluator.
using HostResult = std::variant<std::vector<float>, std::vector<uint32_t>>;

/// A reusable Vulkan program that evaluates tensor expressions in ordered dispatches.
class Program {
public:
    /// Transfer ownership of the compiled program state.
    HOTFISH_PUBLIC Program(Program&&) noexcept;
    /// Replace the program with the compiled state moved from another program.
    HOTFISH_PUBLIC Program& operator=(Program&&) noexcept;
    /// Release this reference to the program state. Sequences retain programs appended to them.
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
    /// Submit the program and return a handle that can wait for its GPU results.
    HOTFISH_PUBLIC std::shared_ptr<ComputeSubmission> submit(Device& device, std::span<const Argument> inputs,
                                                             std::span<const TensorView> outputs) const;
    /// End the active render pass, if any, and record the program in this frame.
    HOTFISH_PUBLIC void record(DrawContext& frame, std::span<const Argument> inputs,
                               std::span<const TensorView> outputs) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl;
    explicit Program(std::shared_ptr<const Impl> impl);
    static Program make(ResourceGroup& resources, std::span<const Expr> inputs,
                        std::span<const Expr> outputs);

    friend HOTFISH_PUBLIC Program compile(ResourceGroup& resources, std::span<const Expr> inputs,
                                         std::span<const Expr> outputs);
    friend class Sequence;
};

/// Compile symbolic expressions into Vulkan dispatches. Arguments are bound in declaration order.
HOTFISH_PUBLIC Program compile(ResourceGroup& resources, std::span<const Expr> inputs,
                               std::span<const Expr> outputs);

/// An ordered list of tensor programs bound to persistent buffers and scalar values.
class Sequence {
public:
    /// Create an empty sequence of dispatch stages.
    HOTFISH_PUBLIC Sequence();
    /// Release the stored dispatch stages and their program references.
    HOTFISH_PUBLIC ~Sequence();
    /// Move the stages and their bindings into a new sequence.
    HOTFISH_PUBLIC Sequence(Sequence&&) noexcept;
    /// Replace the stored stages and bindings with those moved from another sequence.
    HOTFISH_PUBLIC Sequence& operator=(Sequence&&) noexcept;

    /// Append a program with fixed inputs and outputs. The program stays alive with the sequence.
    /// The caller owns the bound buffers. A stage's outputs may not overlap its own bindings.
    HOTFISH_PUBLIC void append(const Program& program, std::span<const Argument> inputs,
                               std::span<const TensorView> outputs);
    /// Submit the sequence as one batch, in order, and wait for completion.
    HOTFISH_PUBLIC void run(Device& device, uint32_t repetitions = 1) const;
    /// Submit the sequence as one batch and return without waiting on the host.
    HOTFISH_PUBLIC std::shared_ptr<ComputeSubmission> submit(Device& device, uint32_t repetitions = 1) const;
    /// End the active render pass, if any, and record the sequence in this frame.
    HOTFISH_PUBLIC void record(DrawContext& frame, uint32_t repetitions = 1) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace hotfish::tensor

#endif
