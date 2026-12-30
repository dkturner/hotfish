// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Vulkan tensor storage, symbolic expressions, and ordered compute programs.

#ifndef INC_HOTFISH_TENSOR_HPP
#define INC_HOTFISH_TENSOR_HPP

#include <hotfish/hotfish.hpp>

#include <functional>
#include <string_view>
#include <variant>

namespace hotfish::geom { class SignedDistanceField; }

/// Tensor storage and GPU programs. See [Compile a tensor update and run it on Vulkan](tensor.md).
namespace hotfish::tensor {

/// Axis extents from outermost to innermost. An empty shape represents a scalar.
/// An extent made by dim() names a dimension whose size is known only when a program runs.
using Shape = std::vector<uint32_t>;

/// Extent codes at or above this value name dimensions bound at run time. See dim().
inline constexpr uint32_t firstDynamicExtent = 0xffff0000u;
/// Check whether an extent names a dimension bound at run time.
constexpr bool isDynamic(uint32_t extent) { return extent >= firstDynamicExtent; }
/// Get the extent code of a dimension whose size is bound when a program runs.
/// The same name always gives the same code. Bindings that share a name must agree on its size.
HOTFISH_PUBLIC uint32_t dim(std::string_view name);
/// Get the name of an extent code made by dim().
HOTFISH_PUBLIC std::string dimName(uint32_t extent);

/// A strided interpretation of a Direct buffer region in a supported tensor element type.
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
        /// Address of the first view element in host memory or on the CUDA device.
        void* data;
        int cudaDevice; ///< CUDA device index, or -1 for host memory.
    };

    /// Allocate packed row-major storage owned by a child of the supplied resource group.
    HOTFISH_PUBLIC Tensor(ResourceGroup& resources, Shape shape, BufferUsage usage = {},
                          DType dtype = DType::float32);
    /// Join same-device tensors along an existing axis into a new packed allocation.
    /// Waits for the copy and preserves the first tensor's buffer usage.
    static HOTFISH_PUBLIC std::unique_ptr<Tensor> concat(std::span<const Tensor* const> parts, int32_t axis = 0);
    /// The device owning this allocation.
    Device* ownerDevice() const { return resources->ownerDevice(); }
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

/// Hand a persistent tensor view to an external consumer. Access requires host-coherent or CUDA-shared
/// storage. A CUDA stream handle queues the handoffs on that stream. Omit it to wait on the host.
HOTFISH_PUBLIC Tensor::ExternalMemory beginExternalAccess(const TensorView& view,
                                                          std::optional<std::uintptr_t> cudaStream = {});
/// Return the view's storage to Vulkan before submitting work that uses it.
HOTFISH_PUBLIC void endExternalAccess(const TensorView& view);

/// Byte alignment required for compute storage buffer offsets on this device.
HOTFISH_PUBLIC size_t storageBufferAlignment(Device& device);

/// Copy rows between CUDA allocations during external access. The caller owns both allocations.
HOTFISH_PUBLIC void copyCudaRows(int cudaDevice, void* destination, size_t destinationPitch,
                                const void* source, size_t sourcePitch, size_t width, size_t rows);

/// A CUDA allocation that Vulkan can import, made by allocateCudaMemory().
struct CudaAllocation {
    void* base;      ///< First byte of the allocation in the CUDA address space.
    size_t size;     ///< Allocation size in bytes, rounded up to the device granularity.
    int cudaDevice;  ///< CUDA device that owns the allocation.
    uint64_t serial; ///< Distinguishes allocations that reuse an address.
};

/// Allocate device-local CUDA memory that Vulkan can import with importCudaBuffer().
/// Returns nullptr when the allocation fails or CUDA support is unavailable.
/// PyTorch can allocate from it through the C entry points hotfish_cuda_malloc and hotfish_cuda_free.
HOTFISH_PUBLIC void* allocateCudaMemory(size_t size, int cudaDevice);
/// Release memory from allocateCudaMemory(). Vulkan buffers imported from it keep it alive.
HOTFISH_PUBLIC void freeCudaMemory(void* pointer);
/// Find the importable allocation that contains a CUDA address, if there is one.
HOTFISH_PUBLIC std::optional<CudaAllocation> findCudaAllocation(const void* pointer);
/// Import the allocation containing a pointer from allocateCudaMemory() as a Vulkan storage buffer,
/// and return the region from the pointer to the end of the allocation. The buffer covers the whole
/// allocation and aliases CUDA memory with no handoff: finish CUDA writes before Vulkan reads it, and
/// wait for Vulkan before CUDA uses the results. For stream-ordered access, bracket CUDA work with
/// beginExternalAccess(view, stream) and endExternalAccess(view).
/// Keep the CUDA allocation mapped for external access. The Vulkan import remains valid after freeCudaMemory().
HOTFISH_PUBLIC BufferRegion importCudaBuffer(ResourceGroup& resources, const void* pointer);

class Sequence;

/// Sample a signed distance grid directly from Vulkan tensor buffers.
class SignedDistanceSampler {
public:
    /// Upload a snapshot of the field to the resource group.
    HOTFISH_PUBLIC SignedDistanceSampler(ResourceGroup& resources, const geom::SignedDistanceField& field);
    HOTFISH_PUBLIC ~SignedDistanceSampler();
    /// Sample packed float32 (N, 3) points into packed (N, 4) distance and gradient rows, synchronously.
    /// Coordinates clamp to the grid. Nonfinite points produce NaNs.
    HOTFISH_PUBLIC void run(Device& device, const TensorView& points, const TensorView& samples) const;
    /// Append a sampling dispatch with fixed buffers. The sampler must outlive the sequence.
    HOTFISH_PUBLIC void append(Sequence& sequence, const TensorView& points, const TensorView& samples) const;
    /// Record sampling in the current frame, before consuming the output.
    HOTFISH_PUBLIC void record(DrawContext& frame, const TensorView& points, const TensorView& samples) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

struct ExprNode;
struct ExprAccess;

/// A symbolic tensor expression with inferred shape and scalar type.
///
/// Tensors hold float16, bfloat16, float32, uint8, int32 or uint32 elements. Floating-point arithmetic
/// runs at float32 precision. A float16 or bfloat16 result rounds when it is stored or converted from
/// another type. Unsigned byte arithmetic wraps modulo 256. Mixing integer types or mixing integers
/// with floating-point operands requires cast(). A scalar constant such as `2.f` takes the other
/// operand's type and must fit it exactly when it is an integer.
class Expr {
public:
    /// Create a scalar constant that adopts the type of the other operand.
    HOTFISH_PUBLIC Expr(float constant);
    /// Get the inferred extents of the expression result.
    HOTFISH_PUBLIC const Shape& shape() const;
    /// Get the inferred scalar type of the expression result.
    HOTFISH_PUBLIC DType dtype() const;
    /// The name of an input declaration. Other expressions have an empty name.
    HOTFISH_PUBLIC const std::string& name() const;
    /// Whether this declaration binds a scalar push constant instead of a tensor buffer.
    HOTFISH_PUBLIC bool isParameter() const;
    /// Gather rows using an integer expression.
    HOTFISH_PUBLIC Expr operator[](const Expr& indices) const;

    /// Add two expressions elementwise with broadcasting.
    friend HOTFISH_PUBLIC Expr operator+(const Expr& lhs, const Expr& rhs);
    /// Subtract the right expression from the left elementwise with broadcasting.
    friend HOTFISH_PUBLIC Expr operator-(const Expr& lhs, const Expr& rhs);
    /// Multiply two expressions elementwise with broadcasting.
    friend HOTFISH_PUBLIC Expr operator*(const Expr& lhs, const Expr& rhs);
    /// Divide elementwise with broadcasting. Integer division truncates, and dividing by zero gives zero.
    friend HOTFISH_PUBLIC Expr operator/(const Expr& lhs, const Expr& rhs);
    /// Negate a floating-point or int32 expression.
    friend HOTFISH_PUBLIC Expr operator-(const Expr& values);

private:
    std::shared_ptr<const ExprNode> node;
    explicit Expr(std::shared_ptr<const ExprNode> node) : node(std::move(node)) {}
    friend struct ExprAccess;
};

/// Declare a tensor input. The shape may contain dynamic extents made by dim().
HOTFISH_PUBLIC Expr input(std::string name, Shape shape, DType dtype = DType::float32);
/// Declare a runtime float32 scalar parameter.
HOTFISH_PUBLIC Expr parameter(std::string name);
/// Embed a packed, immutable float32 tensor in the program.
HOTFISH_PUBLIC Expr constant(Shape shape, std::span<const float> values);
/// Embed a packed, immutable uint8 tensor in the program.
HOTFISH_PUBLIC Expr constant(Shape shape, std::span<const uint8_t> values);
/// Embed a packed, immutable uint32 tensor in the program.
HOTFISH_PUBLIC Expr constant(Shape shape, std::span<const uint32_t> values);
/// Embed a packed, immutable int32 tensor in the program.
HOTFISH_PUBLIC Expr constant(Shape shape, std::span<const int32_t> values);
/// Fill a shape with one value of the given type. Integer types require a whole number in range.
HOTFISH_PUBLIC Expr full(Shape shape, double value, DType dtype = DType::float32);

/// Replace the first axis of values with the shape of indices. Out-of-range or negative indices yield zero.
HOTFISH_PUBLIC Expr gather(const Expr& values, const Expr& indices);
/// Select a fixed index on a static axis and remove that axis.
HOTFISH_PUBLIC Expr select(const Expr& values, uint32_t axis, uint32_t index);
/// Insert a size-one axis.
HOTFISH_PUBLIC Expr unsqueeze(const Expr& values, uint32_t axis);
/// Reinterpret the packed elements with a new shape of the same size.
/// Dynamic extents must appear in both shapes the same number of times.
HOTFISH_PUBLIC Expr reshape(const Expr& values, Shape shape);
/// Reorder axes: axis k of the result is axis `axes[k]` of values.
HOTFISH_PUBLIC Expr permute(const Expr& values, std::span<const uint32_t> axes);
/// Swap two axes.
HOTFISH_PUBLIC Expr transpose(const Expr& values, uint32_t first, uint32_t second);

/// Elementwise maximum with broadcasting.
HOTFISH_PUBLIC Expr maximum(const Expr& lhs, const Expr& rhs);
/// Elementwise minimum with broadcasting.
HOTFISH_PUBLIC Expr minimum(const Expr& lhs, const Expr& rhs);
/// Floating-point power. A negative base needs a whole exponent, and zero to the power zero is one.
HOTFISH_PUBLIC Expr pow(const Expr& base, const Expr& exponent);
/// Float32 mask that is one where lhs < rhs, with zero derivative.
HOTFISH_PUBLIC Expr less(const Expr& lhs, const Expr& rhs);
/// Float32 mask that is one where lhs > rhs, with zero derivative.
HOTFISH_PUBLIC Expr greater(const Expr& lhs, const Expr& rhs);
/// Float32 mask that is one where lhs == rhs, with zero derivative.
HOTFISH_PUBLIC Expr equal(const Expr& lhs, const Expr& rhs);
/// Choose elementwise between two values of one type where the condition is nonzero.
/// The derivative flows only to the chosen value, but both values are evaluated.
HOTFISH_PUBLIC Expr where(const Expr& condition, const Expr& whenTrue, const Expr& whenFalse);
/// Convert to another tensor dtype. Floats convert to integers by truncation, saturating at the range
/// limits, with NaN giving zero. Integer casts to uint8 keep the low eight bits. int32 and uint32
/// convert to each other by two's complement.
HOTFISH_PUBLIC Expr cast(const Expr& values, DType dtype);

HOTFISH_PUBLIC Expr sqrt(const Expr& values);
HOTFISH_PUBLIC Expr floor(const Expr& values);
HOTFISH_PUBLIC Expr exp(const Expr& values);
/// Natural logarithm. Negative values give NaN.
HOTFISH_PUBLIC Expr log(const Expr& values);
HOTFISH_PUBLIC Expr sin(const Expr& values);
HOTFISH_PUBLIC Expr cos(const Expr& values);
HOTFISH_PUBLIC Expr tanh(const Expr& values);
/// Absolute value of a floating-point or integer expression.
HOTFISH_PUBLIC Expr abs(const Expr& values);
HOTFISH_PUBLIC Expr atan2(const Expr& y, const Expr& x);
/// Convert XYZ cell coordinates to x-fastest uint32 indices. Invalid cells yield UINT32_MAX.
HOTFISH_PUBLIC Expr grid_index(const Expr& coordinates, uint32_t width, uint32_t height);
/// Stack expressions of one shape and dtype along a new trailing axis.
HOTFISH_PUBLIC Expr stack(std::span<const Expr> values);
/// Join same-dtype expressions along an existing axis. Negative axes count from the end.
/// Other extents must match and may be named. Joining multiple parts requires known widths on the joined axis.
HOTFISH_PUBLIC Expr concat(std::span<const Expr> parts, int32_t axis = 0);
/// Evaluate a reused intermediate in its own dispatch.
HOTFISH_PUBLIC Expr materialize(const Expr& values);

/// Sum along an axis and remove that axis. Integer sums wrap.
HOTFISH_PUBLIC Expr sum(const Expr& values, uint32_t axis);
/// Sum the first lengths entries along a static axis, clamping to its size.
/// The uint32 lengths have the shape of the axes preceding the reduction.
HOTFISH_PUBLIC Expr sum_valid(const Expr& values, uint32_t axis, const Expr& lengths);
/// Average floating-point values along an axis and remove that axis.
HOTFISH_PUBLIC Expr mean(const Expr& values, uint32_t axis);
/// Take the largest element along an axis and remove that axis. Ties share the derivative equally.
HOTFISH_PUBLIC Expr amax(const Expr& values, uint32_t axis);
/// Take the smallest element along an axis and remove that axis. Ties share the derivative equally.
HOTFISH_PUBLIC Expr amin(const Expr& values, uint32_t axis);
/// Take the floating-point Euclidean norm along an axis and remove that axis.
HOTFISH_PUBLIC Expr norm(const Expr& values, uint32_t axis);
/// Replace the index-shaped prefix of values with one axis of the given size, summing repeated destinations.
/// The size may be a dynamic extent. Out-of-range indices are skipped.
/// Vulkan may sum floating-point contributions in any order.
HOTFISH_PUBLIC Expr scatter_sum(const Expr& indices, const Expr& values, uint32_t size);

/// Scatter the minimum into each row. Empty rows use positive infinity or the largest integer.
HOTFISH_PUBLIC Expr scatter_min(const Expr& indices, const Expr& values, uint32_t size);
/// Scatter the maximum into each row. Empty rows use negative infinity or the smallest integer.
HOTFISH_PUBLIC Expr scatter_max(const Expr& indices, const Expr& values, uint32_t size);

/// Matrix product with NumPy semantics: vectors gain and then lose a unit axis, and leading
/// batch axes broadcast. Each result element is a serial loop over the contracted axis.
HOTFISH_PUBLIC Expr matmul(const Expr& lhs, const Expr& rhs);
/// Contract floating-point operands with an Einstein summation subscript such as "bij,bjk->bik".
/// Labels are letters, "..." stands for broadcast leading axes, and an omitted output keeps the
/// ellipsis followed by the labels used once, in alphabetical order. A label may not repeat
/// within one operand. More than two operands contract from left to right.
HOTFISH_PUBLIC Expr einsum(std::string_view subscripts, std::span<const Expr> operands);
/// Contract operands listed as arguments, as in einsum("ij,jk->ik", a, b).
template <typename... Rest>
Expr einsum(std::string_view subscripts, const Expr& first, const Rest&... rest) {
    const std::array<Expr, 1 + sizeof...(Rest)> operands{first, Expr(rest)...};
    return einsum(subscripts, std::span<const Expr>(operands));
}

/// Differentiate floating-point outputs with respect to floating-point inputs or scalar parameters.
/// One cotangent of the same shape is required per output. Results are in wrt order.
HOTFISH_PUBLIC std::vector<Expr> vjp(std::span<const Expr> outputs, std::span<const Expr> wrt,
                                  std::span<const Expr> cotangents);
/// Differentiate a scalar loss with respect to a floating-point input or scalar parameter.
HOTFISH_PUBLIC Expr grad(const Expr& loss, const Expr& wrt);

/// Runtime input bound to either a scalar parameter or a Vulkan buffer view.
using Argument = std::variant<float, TensorView>;
/// Reference evaluator input containing packed host data or a scalar parameter.
/// Float16 and bfloat16 inputs take float values, rounded to the declared precision.
using HostArgument = std::variant<std::span<const float>, float, std::span<const uint32_t>, std::span<const int32_t>,
                                  std::span<const uint8_t>>;
/// Packed typed output. Float16 and bfloat16 results are floats rounded to the declared precision.
using HostResult = std::variant<std::vector<float>, std::vector<uint32_t>, std::vector<int32_t>, std::vector<uint8_t>>;

/// Apply a scalar float32 expression graph independently over broadcast arguments.
/// The result is an ordinary differentiable expression. Reductions belong outside the element.
HOTFISH_PUBLIC std::vector<Expr> mapElements(std::span<const Expr> inputs, std::span<const Expr> outputs,
                                             std::span<const Expr> arguments);

/// Local derivatives in the order of the scalar inputs. The Hessian is packed
/// by rows of the upper triangle. No global matrix is assembled.
struct ElementDerivatives {
    std::vector<Expr> gradient, hessian;
};
HOTFISH_PUBLIC ElementDerivatives elementDerivatives(const Expr& energy, std::span<const Expr> variables);

/// A reusable Vulkan program that evaluates tensor expressions in ordered dispatches.
class Program {
public:
    /// Transfer ownership of the compiled program state.
    HOTFISH_PUBLIC Program(Program&&) noexcept;
    /// Replace the program with the compiled state moved from another program.
    HOTFISH_PUBLIC Program& operator=(Program&&) noexcept;
    /// Release this reference to the program state. Sequences retain programs appended to them.
    HOTFISH_PUBLIC ~Program();

    /// Generated GLSL for the first compiled stage.
    HOTFISH_PUBLIC const std::string& glsl() const;
    /// Generated GLSL in stage order. Runtime reduction widths determine which partial stages execute and repeat.
    HOTFISH_PUBLIC std::vector<std::string> shaders() const;
    /// Workgroup counts for the first compiled stage, or zeros when its size depends on dynamic extents.
    HOTFISH_PUBLIC std::array<uint32_t, 3> workgroups() const;
    /// Evaluate float outputs on the CPU with packed inputs for reference.
    HOTFISH_PUBLIC std::vector<std::vector<float>> evaluate(std::span<const HostArgument> inputs) const;
    /// Evaluate typed outputs on the CPU with packed inputs for reference.
    /// Dynamic extents are inferred from input sizes, so each must be the only unknown extent of some input.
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
    friend struct ElementEmitter;
};

/// Compile symbolic expressions into Vulkan dispatches. Arguments are bound in declaration order.
/// Dynamic extents are read from the bound views each time the program runs.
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

    /// Bytes in distinct writable storage buffers retained by bound dispatches,
    /// including outputs and conditional branches. Excludes driver and command storage.
    HOTFISH_PUBLIC size_t writableBytes() const;

    /// Append a program with fixed inputs and outputs. The program stays alive with the sequence.
    /// The caller owns the bound buffers. A stage's outputs may not overlap its own bindings.
    HOTFISH_PUBLIC void append(const Program& program, std::span<const Argument> inputs,
                               std::span<const TensorView> outputs);
    /// Append a fixed direct compute dispatch. Copies the bindings and constants.
    /// The caller owns the pipeline and buffers until recording or submission.
    HOTFISH_PUBLIC void appendDispatch(ComputePipeline& pipeline, std::span<const ComputeBinding> bindings,
                                       std::array<uint32_t, 3> groups, std::span<const std::byte> constants = {});
    /// Append a copy of body that runs only when the first element of condition is nonzero.
    /// The condition is read on the GPU when the step is reached, so earlier steps may write it.
    /// It must be a float32, int32 or uint32 view whose offset meets storageBufferAlignment().
    HOTFISH_PUBLIC void appendIf(const TensorView& condition, const Sequence& body);
    /// Append a copy of body that repeats while the first element of condition is nonzero, testing
    /// before each pass, for at most maxIterations passes. The body usually rewrites the condition,
    /// for example with less(tolerance, residual). Every pass is recorded, so skipped passes still
    /// cost a small dispatch each. Conditions follow the rules of appendIf().
    HOTFISH_PUBLIC void appendWhile(const TensorView& condition, const Sequence& body, uint32_t maxIterations);
    /// Submit the sequence as one batch, in order, and wait for completion.
    HOTFISH_PUBLIC void run(Device& device, uint32_t repetitions = 1) const;
    /// Submit the sequence as one batch and return without waiting on the host.
    HOTFISH_PUBLIC std::shared_ptr<ComputeSubmission> submit(Device& device, uint32_t repetitions = 1) const;
    /// End the active render pass, if any, and record the sequence in this frame.
    HOTFISH_PUBLIC void record(DrawContext& frame, uint32_t repetitions = 1) const;

private:
    friend class StreamGraph;
    void extend(const Sequence& body, uint32_t repetitions, Device& device);
    void retainTensor(std::shared_ptr<Tensor> tensor);
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class TensorStream;

class StreamGraph;
using Views = std::vector<TensorView>;
using Seeds = std::vector<std::optional<TensorView>>;
using Gradients = std::vector<std::optional<Expr>>;
using StageVJP = std::function<Gradients(StreamGraph&, const Views&, const Views&, const Seeds&)>;

/// External stage dependencies. The reverse rule receives the pre-write inputs,
/// post-write outputs and cotangents. Disable replay for nondeterministic stages.
struct StageRule {
    Views inputs, outputs;
    StageVJP vjp;
    bool replay = true;
    std::shared_ptr<StreamGraph> body;
};

/// Disjoint groups of row indices in execution order.
struct Coloring {
    std::vector<std::vector<uint32_t>> groups;
    uint32_t size;
    HOTFISH_PUBLIC Coloring(std::vector<std::vector<uint32_t>> groups, uint32_t size);
    HOTFISH_PUBLIC std::unique_ptr<Tensor> packedIndices(ResourceGroup&) const;
};

/// Solve symmetric systems packed in xx, xy, xz, yy, yz, zz order.
HOTFISH_PUBLIC Expr solveSymmetric3x3(const Expr& matrix, const Expr& rhs, float determinantFloor = 1e-6f);

struct State;

/// One scheduled operation for reverse-mode compilation. An empty expression
/// list identifies a bound sequence whose derivative is supplied by its caller.
struct StreamStep {
    StageRule rule;
    Sequence forward;
    uint32_t repetitions = 1;
    std::vector<Expr> declarations, expressions;
    std::vector<TensorView> inputs, outputs;
};

/// A deferred graph of tensor computations and bounded FIFO streams on one device.
/// Compile a window of writes, reads and external outputs into a reusable Sequence.
class StreamGraph {
public:
    /// Create an empty graph. The device must outlive the graph and compiled sequence.
    HOTFISH_PUBLIC explicit StreamGraph(Device& device);
    HOTFISH_PUBLIC Device& device() const;
    /// Allocate temporary storage retained by compiled sequences.
    HOTFISH_PUBLIC TensorView temporary(Shape shape, DType dtype = DType::float32);
    HOTFISH_PUBLIC State state(const TensorView& storage);
    HOTFISH_PUBLIC void colored(const State&, const Coloring&, const std::function<Expr(Expr, Expr)>& update);
    HOTFISH_PUBLIC Expr sampleSDF(const SignedDistanceSampler&, const TensorView& points);
    HOTFISH_PUBLIC Expr sampleSDF(const SignedDistanceSampler&, const Expr& points);
    HOTFISH_PUBLIC void stageWithVJP(const Sequence&, StageRule rule, uint32_t repetitions = 1);
    HOTFISH_PUBLIC void repeat(const StreamGraph& body, uint32_t repetitions);
    /// Implicit differentiation of a contractive map with a fixed number of adjoint iterations.
    HOTFISH_PUBLIC void fixedPoint(const StreamGraph& body, Views state, Views parameters, uint32_t iterations,
                                   std::optional<uint32_t> adjointIterations = {});
    /// Execute forward and reverse, leaving the forward outputs in their final state.
    HOTFISH_PUBLIC Sequence compileVJP(Views outputs, Views wrt, Views seeds, Views gradients,
                                       std::optional<uint32_t> checkpointInterval = {}) const;
    /// Bind a persistent tensor view as an expression. Its data is read when a consuming stage executes.
    HOTFISH_PUBLIC Expr input(const TensorView& view);
    /// Capture an expression in graph-owned storage before subsequent state updates.
    HOTFISH_PUBLIC Expr snapshot(const Expr& value);
    /// Insert an ordered sequence of bound operations. The graph takes a snapshot of the
    /// body and runs it repetitions times between the preceding and following operations.
    HOTFISH_PUBLIC void stage(const Sequence& body, uint32_t repetitions = 1);
    /// Create a FIFO with up to slots chunks in flight. Shape describes one fixed-capacity chunk.
    /// Its first extent is the maximum number of valid rows.
    HOTFISH_PUBLIC TensorStream stream(Shape shape, uint32_t slots = 2, DType dtype = DType::float32);
    /// Store an expression into a persistent output view when the sequence executes.
    HOTFISH_PUBLIC void output(const Expr& value, const TensorView& destination);
    /// Schedule a balanced window of reads and writes. The sequence owns its stream storage.
    /// Keep externally supplied buffers alive through execution. A capacity or dependency cycle
    /// is reported before submission.
    HOTFISH_PUBLIC Sequence compile() const;
    /// Split a graph without FIFO streams into ordered steps with live input bindings.
    /// Keep the graph alive while using the returned views and sequences.
    HOTFISH_PUBLIC std::vector<StreamStep> linearize() const;

private:
    StreamGraph frozen() const;
    Sequence compileImpl(std::vector<StreamStep>* steps) const;
    friend class TensorStream;
    struct Impl;
    std::shared_ptr<Impl> impl;
};

/// A live read of a persistent buffer. Snapshot it before overwriting to retain its old value.
struct State {
    StreamGraph graph;
    TensorView storage;
    Expr value;
    Expr snapshot() { return graph.snapshot(value); }
    void update(const Expr& next) { graph.output(next, storage); }
};

/// A fixed-capacity tensor expression for one FIFO entry. Any number of consumers can reuse it.
struct StreamChunk : Expr {
    Expr count; ///< Scalar uint32 number of valid leading rows.
};

/// Handle for recording writes and reads of whole tensor chunks in one StreamGraph.
class TensorStream {
public:
    /// Enqueue a chunk. A scalar uint32 count selects valid leading rows, capped at the chunk height.
    /// Omitting count makes all rows valid.
    HOTFISH_PUBLIC void write(const Expr& items, const std::optional<Expr>& count = std::nullopt);
    /// Forward both the payload and the valid row count from another read.
    void write(const StreamChunk& chunk) { write(chunk, chunk.count); }
    /// Consume the next FIFO entry once. Using the returned expressions again reads the same entry.
    HOTFISH_PUBLIC StreamChunk read();

private:
    friend class StreamGraph;
    TensorStream(std::shared_ptr<StreamGraph::Impl> graph, size_t index);
    std::shared_ptr<StreamGraph::Impl> graph;
    size_t index;
};

} // namespace hotfish::tensor

extern "C" {
/// PyTorch pluggable allocator entry point backed by hotfish::tensor::allocateCudaMemory().
HOTFISH_PUBLIC void* hotfish_cuda_malloc(size_t size, int device, void* stream);
/// PyTorch pluggable allocator entry point that synchronizes the stream and frees the memory.
HOTFISH_PUBLIC void hotfish_cuda_free(void* pointer, size_t size, int device, void* stream);
}

#endif
