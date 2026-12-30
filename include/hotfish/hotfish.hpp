// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Direct API for Vulkan devices, resources, frame recording, and input.

#ifndef INC_HOTFISH_HOTFISH_HPP
#define INC_HOTFISH_HOTFISH_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <variant>
#include <hotfish/platform.hpp>

namespace hotfish {

namespace linalg { struct Mat4f; }
namespace tensor {
class TensorView;
}

/// @brief Base class for all resource-holding classes
class Resource {
protected:
    virtual ~Resource() = default;
};

/**
 * \brief Shader type
 * 
 * Note: This enum aligns with VkPipelineStageFlagBits.
 */
enum class ShaderType {
    vertex                = 0x00000008, ///< Process vertex attributes.
    tesselationControl    = 0x00000010, ///< Set patch data and tessellation levels.
    tesselationEvaluation = 0x00000020, ///< Evaluate positions on a tessellated patch.
    geometry              = 0x00000040, ///< Process or emit primitives.
    fragment              = 0x00000080, ///< Shade fragments and write attachment outputs.
    compute               = 0x00000800, ///< Run compute workgroups.
};

/// @brief A compiled shader that can be used in Vulkan pipelines
class Shader {
public:
    /// @brief Copy constructor
    Shader(const Shader& other) : array(other.array) {}
    /// @brief Move constructor
    Shader(Shader&& other) : array(std::move(other.array)) {}
    /// @brief Assignment operator
    Shader& operator = (const Shader& other) { array = other.array; return *this;}
    /// @brief Construct from SPIRV code
    Shader(const std::vector<uint32_t>& other) : array(other) {}
    /// @brief Construct from SPIRV code
    Shader(std::vector<uint32_t>&& other) : array(std::move(other)) {}

    /// @brief Construct from an object that can be converted to SPIRV code by calling toSpirv
    ///
    /// This constructor calls `toSpirv(provider)` and expects it to return
    /// a `std::vector<uint32_t>`.
    template <typename SpirvProvider,
              typename = std::enable_if_t<std::is_same_v<
                  decltype(toSpirv(std::declval<SpirvProvider>())),
                  std::vector<uint32_t>>>>
    Shader(const SpirvProvider& provider) : array(toSpirv(provider)) {}

    /// @brief Construct from an iterator over uint32_t values
    template <typename Iterator>
    Shader(Iterator begin, Iterator end) : array(begin, end) {}
    /// @brief Construct from raw bytes
    Shader(const char* data, size_t size) { fromBytes(data, size); }
    /// @brief Construct from raw bytes
    Shader(const uint8_t* data, size_t size) { fromBytes((const char*)data, size); }
    /// @brief Construct from an input stream
    HOTFISH_PUBLIC Shader(const std::istream& stream);
    /// @brief Load a shader from a file
    static Shader HOTFISH_PUBLIC fromFile(std::string_view filename);
    /// @brief Compile a shader from source code
    static Shader HOTFISH_PUBLIC compile(std::string_view source, ShaderType type);
    /// @brief Size of the shader code
    std::size_t sizeBytes() const { return array.size() * sizeof(uint32_t); }
    /// @brief Pointer to the shader code
    const uint32_t* data() const { return array.data(); }

private:
    std::vector<uint32_t> array;

    inline void fromBytes(const char* data, size_t size) {
        array.reserve(size);
        // SPIR-V is somewhat annoying in defining the code as a stream of
        // words, not bytes. We may need to endian-swap.
        if (size < 8 || (size & 3) != 0)
            throw std::runtime_error("not a valid SPIR-V binary");
        const uint32_t* wordPtr = reinterpret_cast<const uint32_t*>(data);
        size_t wordSize = size >> 2;
        uint32_t magic = *wordPtr;
        if (magic == 0x07230203) {
            // endianness is good, pass it straight through
            array.insert(array.begin(), wordPtr, wordPtr + wordSize);
        } else if (magic == 0x03022307) {
            for (int i = 0; i < wordSize; ++i) {
                array.push_back(((wordPtr[i] & 0xff000000) >> 24) |
                                ((wordPtr[i] & 0x00ff0000) >> 8) |
                                ((wordPtr[i] & 0x0000ff00) << 8) |
                                ((wordPtr[i] & 0x000000ff) << 24));
            }
        } else {
            throw std::runtime_error("not a valid SPIR-V binary");
        }
    }
};

/// @brief Exception raised during shader compilation
class HOTFISH_PUBLIC ShaderCompileError : public std::runtime_error {
    std::string m_code;
public:
    /// @brief Construct with a message
    ShaderCompileError(std::string_view message)
        : std::runtime_error(message.data()), m_code() {}
    /// @brief Construct with a message and code
    ShaderCompileError(std::string_view message, std::string_view code)
        : std::runtime_error(message.data()), m_code(code) {}
    /// @brief Get the code that caused the error, if provided
    const std::string& code() const { return m_code; };
};

/// @brief Image format
///
/// Note: aligns with VkFormat
enum class ImageFormat {
    BGRA32 = 44,         ///< @brief Little-endian ARGB with 32-bit pixels
    BGRA32_sRGB = 50,    ///< @brief Little-endian ARGB with 32-bit pixels, sRGB nonlinear encoding
    RGBA32 = 37,         ///< @brief Big-endian RGBA (first byte is the R channel)
    RGBA32_sRGB = 43,    ///< @brief Big-endian RGBA (first byte is the R channel), sRGB nonlinear encoding
    RGBA_Float16 = 97,   ///< @brief RGBA order, each component is a 16-bit float
    RGBA_Float32 = 109,  ///< @brief RGBA order, each component is a 32-bit float
    R32_Float = 100,     ///< Single 32-bit float
    R32_SInt = 99,       ///< Single signed 32-bit integer
    D32_Float = 126,     ///< @brief Single 32-bit float, suitable for depth buffers
    R8 = 9,              ///< @brief Single 8-bit unsigned and normalized
    R8_sRGB = 15,        ///< @brief Single 8-bit, sRGB nonlinear encoding (e.g. for monochrome images)
    E5BGR9 = 123,        ///< @brief Little-endian HDR 9-bit with 5-bit shared exponent
};

/// A cubemap face in texture layer order.
enum class CubeFace {
    positiveX, ///< Layer 0, facing positive X.
    negativeX, ///< Layer 1, facing negative X.
    positiveY, ///< Layer 2, facing positive Y.
    negativeY, ///< Layer 3, facing negative Y.
    positiveZ, ///< Layer 4, facing positive Z.
    negativeZ  ///< Layer 5, facing negative Z.
};

/// @brief Return the number of bytes per pixel for an image format
inline unsigned imageFormatBytesPerPixel(ImageFormat format) {
    switch (format) {
        case ImageFormat::BGRA32:
        case ImageFormat::BGRA32_sRGB:
        case ImageFormat::RGBA32:
        case ImageFormat::RGBA32_sRGB:
        case ImageFormat::R32_Float:
        case ImageFormat::R32_SInt:
        case ImageFormat::D32_Float:
        case ImageFormat::E5BGR9:
            return 4;
        case ImageFormat::R8:
        case ImageFormat::R8_sRGB:
            return 1;
        case ImageFormat::RGBA_Float16:
            return 8;
        case ImageFormat::RGBA_Float32:
            return 16;
    }
    return 0;
}

/// @brief Custom image data descriptor
struct ImageDescriptor {
    ImageFormat format;     ///< @brief Image format
    uint32_t width;         ///< @brief Width
    uint32_t height;        ///< @brief Height
    uint32_t depth;         ///< @brief Depth
    uint32_t arrayLayers;   ///< @brief Number of array layers
    uint32_t mipLevels;     ///< Number of levels generated from the base image. Zero requests the full chain for byte textures.
    bool cubemap;           ///< @brief `true` if the image is a cubemap
    bool suppliedMips = false; ///< Supply all levels, largest first, with consecutive layers and 4-byte level alignment.
};

class RenderPass;

/**
 * \brief Subpass dependency flags
 * 
 * Note: This enum aligns with VkPipelineStageFlagBits.
 */
enum SubpassDependencyInput {
    colorAttachmentOutput = 0x00000400, ///< Color attachment writes.
    computeShaderOutput = 0x00000800,    ///< Compute shader work.
    completePassOutput = 0x00002000,     ///< End of the predecessor's pipeline.
};

/// One stage of a render pass, with optional dependencies on earlier stages.
class Subpass : public Resource {
   public:
    /// Optional name in a frame profile. Unnamed subpasses use "render".
    std::string profileLabel;

    /// Selects the consuming shader stage when declaring a subpass dependency.
    struct DepBuilder {
        /// Subpass that waits for an earlier subpass.
        Subpass* subpass;
        /// Shader stage that consumes the earlier output.
        ShaderType stage;

        /// Wait at the selected stage for the specified predecessor output.
        void dependsOn(Subpass* predecessor, SubpassDependencyInput predecessorOutput) {
            subpass->stageDependency(stage, predecessor, predecessorOutput);
        }
    };
    /// Get the render pass that owns this subpass.
    virtual RenderPass* renderPass() = 0;
    /// Get the zero-based index in the render pass.
    virtual int index() const = 0;
    /// Set the clear color for a color attachment first used in this subpass.
    virtual void clearColor(const std::array<float, 4>& color) = 0;
    /**
     * Set the format of the color attachment that this subpass draws into, such as
     * ImageFormat::RGBA_Float16 to keep colors brighter than 1.
     *
     * Consecutive subpasses share a color attachment until one that a later subpass waits for, so
     * they share its format too. Only such an intermediate attachment can have its own format: the
     * last subpasses draw into the pass's target, in the target's format.
     */
    virtual void colorFormat(ImageFormat format) = 0;
    /// Wait at a shader stage for the specified output of an earlier subpass.
    virtual void stageDependency(
        ShaderType stageToWait,
        Subpass* passToWaitFor,
        SubpassDependencyInput outputToBeUsed) = 0;
    /**
     * Waits to start fragment shading until the previous pass has output the
     * colour attachment (i.e. this pass will use pixels drawn by the previous
     * pass, the most common case).
     */
    inline void waitFor(Subpass* predecessor) {
        stageDependency(
            ShaderType::fragment,
            predecessor,
            colorAttachmentOutput);
    }
    /**
     * Convenience method so that you can write 
     * `subpass->shader(ShaderType::fragment).dependsOn(otherSubpass, colorAttachmentOutput)`.
     */
    inline DepBuilder shader(ShaderType stage) {
        return DepBuilder { .subpass=this, .stage=stage };
    }
   protected:
    virtual ~Subpass() = default;
};

/// A sequence of subpasses that render to a shared set of attachments.
class RenderPass : public Resource {
   public:
    /// Get the number of samples per pixel.
    virtual int sampleCount() const = 0;
    /// Append a subpass before the render pass is finalized.
    virtual Subpass* addSubpass() = 0;
    /// Get a subpass by its zero-based index.
    virtual Subpass* getSubpass(int i) = 0;
    /// Get the number of subpasses.
    virtual int subpassCount() const = 0;
    /// Check whether the render pass has been finalized.
    virtual bool finalized() const = 0;
    /// Finalize the render pass and its subpass dependencies.
    virtual void finalize() = 0;

   protected:
    virtual ~RenderPass() = default;
};

/// A compiled graphics pipeline attached to a render pass.
class Pipeline : public Resource {
   public:
    /// Get the render pass associated with the pipeline.
    virtual RenderPass* renderPass() = 0;
   protected:
    virtual ~Pipeline() = default;
};

class Device;
class Window;

/// Index of a binding within a pipeline or descriptor set.
typedef uint32_t binding_t;
/// Index of a descriptor binding with a draw-time byte offset.
typedef uint32_t dynamic_binding_t;
/// Index of a descriptor set in a pipeline layout.
typedef uint32_t set_t;
/// Byte offset of a push constant range.
typedef int32_t offset_t;

/// Operation used to combine source and destination colors or alpha.
class BlendOp {
   public:
    /// Arithmetic operations applied to the scaled source and destination values.
    enum Value {
        add = 0,             ///< Add source and destination.
        subtract = 1,        ///< Subtract destination from source.
        reverseSubtract = 2, ///< Subtract source from destination.
        min = 3,             ///< Use the componentwise minimum of the unscaled colors.
        max = 4,             ///< Use the componentwise maximum of the unscaled colors.
    };
    BlendOp() = default;
    /// Construct from an explicit blend operation.
    constexpr BlendOp(Value value) : value(value) {}
    /// Return the stored blend operation.
    constexpr operator Value() const { return value; }
    explicit operator bool() const = delete;
    /// Convert the operation to a compatible numeric or backend enum value.
    template<typename T> T as() const { return static_cast<T>(value); }
   private:
    Value value;
};

/// Multisampling levels for render pass attachments.
enum MultisampleLevel {
    MSAA_NONE = 0, ///< One sample per pixel.
    MSAA_2X = 1,   ///< Two samples per pixel.
    MSAA_4X = 2,   ///< Four samples per pixel.
    MSAA_8X = 3,   ///< Eight samples per pixel.
    MSAA_16X = 4,  ///< Sixteen samples per pixel.
    MSAA_32X = 5,  ///< Thirty-two samples per pixel.
    MSAA_64X = 6   ///< Sixty-four samples per pixel.
};

/// Factor applied to source or destination color or alpha before blending.
class BlendFactor {
   public:
    /// Factors available for color and alpha blending.
    enum Value {
        zero = 0,                   ///< Zero contribution.
        one = 1,                    ///< Full contribution.
        sourceColor = 2,            ///< Corresponding component of the shader output.
        oneMinusSourceColor = 3,    ///< One minus the corresponding source component.
        destColor = 4,              ///< Corresponding component of the current attachment value.
        oneMinusDestColor = 5,      ///< One minus the corresponding destination component.
        sourceAlpha = 6,            ///< Alpha from the shader output.
        oneMinusSourceAlpha = 7,    ///< One minus the source alpha.
        destAlpha = 8,              ///< Alpha from the current attachment value.
        oneMinusDestAlpha = 9,      ///< One minus the destination alpha.
        constant = 10,              ///< Corresponding component of the blend constant.
        oneMinusConstant = 11,      ///< One minus the corresponding blend constant component.
        constantAlpha = 12,         ///< Alpha component of the blend constant.
        oneMinusConstantAlpha = 13, ///< One minus the blend constant alpha.
        sourceAlphaSaturate = 14,   ///< Minimum of source alpha and one minus destination alpha for RGB, and one for alpha.
        source1Color = 15,          ///< Corresponding component of the second shader output in dual-source blending.
        oneMinusSource1Color = 16,  ///< One minus the corresponding component of the second shader output.
        source1Alpha = 17,          ///< Alpha of the second shader output.
        oneMinusSource1Alpha = 18,  ///< One minus the alpha of the second shader output.
    };
    BlendFactor() = default;
    /// Construct from an explicit blend factor.
    constexpr BlendFactor(Value value) : value(value) {}
    /// Return the stored blend factor.
    constexpr operator Value() const { return value; }
    explicit operator bool() const = delete;
    /// Convert the factor to a compatible numeric or backend enum value.
    template<typename T> T as() const { return static_cast<T>(value); }
   private:
    Value value;
};

/// @brief Primitive data types
enum class DType : uint32_t {
    float8  = 0x00,  ///< 8-bit float, E4M3 format
    float16 = 0x01,  ///< 16-bit float, IEEE 754 format
    float32 = 0x02,  ///< 32-bit float
    float64 = 0x03,  ///< 64-bit float
    bfloat16 = 0x05, ///< 16-bit float with the same exponent width as float32
    int8    = 0x10,  ///< 8-bit signed
    int16   = 0x11,  ///< 16-bit signed
    int32   = 0x12,  ///< 32-bit signed
    int64   = 0x13,  ///< 64-bit signed
    uint8   = 0x20,  ///< 8-bit unsigned
    uint16  = 0x21,  ///< 16-bit unsigned
    uint32  = 0x22,  ///< 32-bit unsigned
    uint64  = 0x23   ///< 64-bit unsigned
};

/// @brief Return the size of a data type in bytes
inline size_t dtype_size(DType dtype) { return 1 << (int(dtype) & 3); }
/// @brief `true` if the dtype is floating-point
inline bool dtype_is_float(DType dtype) { return (int(dtype) & 0xf0) == 0; }

/// @brief A vector of primitive types
struct DTypeVec {
    DType type;         ///< Primitive type
    std::size_t nelems; ///< Number of elements in the vector
};

/// @brief Return the size of a vector data type in bytes
inline size_t dtype_size(DTypeVec vectype) { return dtype_size(vectype.type) * vectype.nelems; }

/// @brief Convenience constexprs for standard data formats
struct DTypes {
    constexpr static DTypeVec vec2 = {DType::float32, 2};   ///< float 2-vector
    constexpr static DTypeVec vec3 = {DType::float32, 3};   ///< float 3-vector
    constexpr static DTypeVec vec4 = {DType::float32, 4};   ///< float 4-vector
    constexpr static DTypeVec mat3 = {DType::float32, 9};   ///< float 3x3 matrix
    constexpr static DTypeVec mat4 = {DType::float32, 16};  ///< float 4x4 matrix
};

/// @brief Primitive topology type for drawing
enum class PrimitiveTopology : uint32_t {
    POINT_LIST = 0,                       ///< List of points
    LINE_LIST = 1,                        ///< List of lines as pairs of points
    LINE_STRIP = 2,                       ///< Line segments as sequence of points
    TRIANGLE_LIST = 3,                    ///< List of triangles as triples of points
    TRIANGLE_STRIP = 4,                   ///< List of points, each consecutive triple is a triangle
    TRIANGLE_FAN = 5,                     ///< List of points, the first + each consecutive pair make a triangle
    LINE_LIST_WITH_ADJACENCY = 6,         ///< List of points, each quadruple is a line + two adjacency points
    LINE_STRIP_WITH_ADJACENCY = 7,        ///< List of points, each triple extends the strip with two adjacency points
    TRIANGLE_LIST_WITH_ADJACENCY = 8,     ///< As TRIANGLE_LIST, with adjacency points
    TRIANGLE_STRIP_WITH_ADJACENCY = 9,    ///< As TRIANGLE_STRIP, with adjacency
    PATCH_LIST = 10                       ///< List of patches
};

/// How often a binding advances through its records.
enum class VertexInputRate {
    vertex,   ///< Fetch one record per vertex.
    instance  ///< Fetch one record per instance, starting at firstInstance.
};

/// @brief The layout of a vertex attribute defined in a shader and bound to a buffer
///
/// This structure defines the location of a single vertex attribute: there may
/// be multiple attributes in a single binding (e.g. an interlaced struct of
/// positions and normals). Each vertex attribute is uniquely identified by its
/// `location`.
struct VertexLayout {
    int location;         ///< Shader input location number
    size_t byteOffset;    ///< Byte offset within the binding structure
    size_t elementCount;  ///< Number of elements in the attribute (e.g. 3 for vec3).
    DType dtype;          ///< Data type of each element (e.g. float for vec3).
};

/// @brief Flags indicating how a buffer will be used
enum class BufferUsageFlag : uint32_t {
    Texel = 0x00008,     ///< Texel storage
    Uniform = 0x00010,   ///< Uniform binding
    Storage = 0x00020,   ///< Storage buffer (SSBO)
    Indices = 0x00040,   ///< Index buffer
    Vertices = 0x00080,  ///< Vertex buffer
    Indirect = 0x00100,  ///< Indirect draw or dispatch arguments and GPU draw counts
    Writable = 0x10000,  ///< Buffer can be written to multiple times
    Shared = 0x20000,    ///< Buffer is in shared memory
    CudaShared = 0x40000, ///< Allocate dedicated Vulkan memory that CUDA can import.
};

/// @brief Flag union
inline constexpr BufferUsageFlag operator |(BufferUsageFlag a, BufferUsageFlag b) {
    return BufferUsageFlag(uint32_t(a) | uint32_t(b));
}

/// @brief Flag intersection
inline constexpr BufferUsageFlag operator &(BufferUsageFlag a, BufferUsageFlag b) {
    return BufferUsageFlag(uint32_t(a) & uint32_t(b));
}

/// @brief Flags indicating how a buffer will be used
class BufferUsage {
    uint32_t bits;
public:
    /// @brief Default flags, general usage
    static constexpr uint32_t Default = uint32_t( ///< Default flags if not specified
        BufferUsageFlag::Uniform | BufferUsageFlag::Storage |
        BufferUsageFlag::Indices | BufferUsageFlag::Vertices |
        BufferUsageFlag::Writable);

    /// Use the default allocation flags.
    BufferUsage() : bits(Default) {}
    /// @brief Initialize with flags
    BufferUsage(BufferUsageFlag flags) : bits(uint32_t(flags)) {}
    /// @brief Initialize with flags
    BufferUsage(uint32_t bits) : bits(bits) {}

    /// @brief `true` if the buffer can be written to
    constexpr bool writable() const noexcept {
        return bits & uint32_t(BufferUsageFlag::Writable | BufferUsageFlag::Shared | BufferUsageFlag::CudaShared);
    }
    /// @brief `true` if the buffer is in shared memory
    constexpr bool shared() const noexcept { return bits & uint32_t(BufferUsageFlag::Shared); }
    /// @brief Test whether a specific flag (or set of flags) is set
    constexpr bool has(BufferUsageFlag f) const noexcept { return (bits & uint32_t(f)) == uint32_t(f); }
    /// @brief Test whether any of the given flags are set
    constexpr bool hasAny(BufferUsageFlag f) const noexcept { return bits & uint32_t(f); }
    /// @brief Convert to bits
    constexpr explicit operator uint32_t() const noexcept { return bits; }
    /// @brief Equality comparison
    constexpr bool operator == (const BufferUsage& that) const noexcept { return bits == that.bits; }
    /// @brief Inequality comparison
    constexpr bool operator != (const BufferUsage& that) const noexcept { return bits != that.bits; }
    /// @brief Flag union
    BufferUsage operator | (const BufferUsageFlag& flag) const { return bits | uint32_t(flag); }
};

/// @brief Handle to a buffer accessible to the GPU
class Buffer : public Resource {
    template <typename It, typename = void>
    struct DataSetter {
        void operator ()(Buffer* buf, size_t offset, It begin, It end) {
            using Value = typename std::iterator_traits<It>::value_type;
            It n = begin;
            n++;
            if (future::to_address(n) - future::to_address(begin) == 1) {
                auto n = std::distance(begin, end);
                size_t byteCount = sizeof(Value) * n;
                auto ptr = future::to_address(begin);
                buf->setData(offset, reinterpret_cast<const char*>(ptr), byteCount);
            } else {
                auto token = buf->beginStream(offset);
                for (auto it = begin; it != end; ++it)
                    buf->enstream(token, reinterpret_cast<const char*>(&*it), sizeof(Value));
                buf->endStream(token);
            }
        }
    };
    template <typename It>
    struct DataSetter<It, std::enable_if_t<
                            std::is_same_v<
                                typename std::iterator_traits<It>::value_type,
                                std::unique_ptr<DataStream>>
                          >> {
        void operator()(Buffer* buf, size_t offset, It begin, It end) {
            auto token = buf->beginStream(offset);
            for (auto it = begin; it != end; ++it) buf->enstream(token, it->get());
            buf->endStream(token);
        }
    };
public:
    /// Read bytes from a host-visible buffer after its GPU use has completed.
    virtual void getData(size_t offset, char* bytes, size_t byteCount) {
        throw std::logic_error("buffer is not host-visible");
    }
    /// @brief Set data from an iterator range
    /// @tparam It Iterator type
    /// @param offset Offset into the buffer to start writing
    /// @param begin Iterator for the beginning of the range
    /// @param end Iterator for the end of the range
    template <typename It>
    inline void setData(size_t offset, It begin, It end) {
        DataSetter<It>()(this, offset, begin, end);
    }

    /// @brief Set data from an iterator range
    /// @tparam It Iterator type
    /// @param start Iterator for the beginning of the range
    /// @param end Iterator for the end of the range
    template <typename It>
    inline void setData(It start, It end) {
        setData(0, start, end);
    }

    /// @brief Set data from an in-memory array
    /// @param offset Offset into the buffer to start writing
    /// @param bytes Pointer to the data to read
    /// @param byteCount Number of bytes to write
    virtual void setData(size_t offset, const char* bytes, size_t byteCount) = 0;

    /// @brief Set data from a stream
    /// @param offset Offset into the buffer to start writing
    /// @param stream Stream to read from
    /// @return The number of bytes read from the stream
    virtual size_t setData(size_t offset, DataStream* stream) = 0;

    /// @brief Set data from a stream
    /// @param offset Offset into the buffer to start writing
    /// @param stream Stream to read from
    /// @return The number of bytes read from the stream
    inline size_t setData(size_t offset, std::istream& stream) {
        StreamDataStream ss(stream);
        return setData(offset, &ss);
    }

    /// @brief Returns the size of the buffer
    size_t size() const { return bufferSize; }

protected:
    size_t bufferSize;  ///< Buffer size

    /// @brief Construct with buffer size
    /// @param bufferSize Buffer size
    Buffer(size_t bufferSize) : bufferSize(bufferSize) {}
    virtual ~Buffer() = default;

    /// @brief Begin streaming data at an offset
    virtual void* beginStream(std::size_t offset) = 0;
    /// @brief Stream data from CPU memory
    virtual void enstream(void* token, const char* data, size_t size) = 0;
    /// @brief Stream data from a `DataStream`
    virtual void enstream(void* token, DataStream* stream) = 0;
    /// @brief Complete streaming
    virtual void endStream(void* token) = 0;
};

/// @brief Wraps a region of a @ref Buffer
struct BufferRegion {
    Buffer* buffer;    ///< The on-device buffer
    size_t byteOffset; ///< The offset into the buffer
    size_t byteSize;   ///< The number of bytes in the region

    /// @brief Empty buffer region
    static const BufferRegion& empty() {
        static const BufferRegion emptyRegion{};
        return emptyRegion;
    }
};

/// Packed arguments for one non-indexed indirect draw.
struct DrawIndirectCommand {
    uint32_t vertexCount;
    uint32_t instanceCount;
    uint32_t firstVertex;
    uint32_t firstInstance;
};

/// Packed arguments for one indexed indirect draw. Only vertexOffset is signed.
struct DrawIndexedIndirectCommand {
    uint32_t indexCount;
    uint32_t instanceCount;
    uint32_t firstIndex;
    int32_t vertexOffset;
    uint32_t firstInstance;
};

/// Storage access performed by a compute shader through a binding.
enum class ComputeAccess {
    read,      ///< The shader reads the bound range.
    write,     ///< The shader writes the bound range.
    readWrite  ///< The shader both reads and writes the bound range.
};

class Image;

/// A storage buffer range or whole storage image. Declare all shader reads and writes.
struct ComputeBinding {
    /// Exact byte range visible to the shader at this binding.
    BufferRegion region;
    /// Access needed by the shader for dependency tracking.
    ComputeAccess access;
    /// Set only for storage image bindings. The buffer region must then be empty.
    Image* image = nullptr;
    static ComputeBinding storageImage(Image& image, ComputeAccess access) { return {{}, access, &image}; }
};

/// A compute shader pipeline with storage buffers followed by storage images in descriptor set zero.
class ComputePipeline : public Resource {
protected:
    virtual ~ComputePipeline() = default;
};

/// One dispatch with bindings in ascending binding order and optional push constants.
struct ComputeDispatch {
    /// Compute pipeline to bind for this dispatch.
    ComputePipeline* pipeline;
    /// Storage bindings in consecutive binding order.
    std::span<const ComputeBinding> bindings;
    /// Bytes supplied to the pipeline's push constant range.
    std::span<const std::byte> pushConstants = {};
    /// Number of workgroups along the x, y, and z axes.
    std::array<uint32_t, 3> groups = {1, 1, 1};
    /// Optional 12 bytes of x, y and z workgroup counts that earlier GPU work may write. When set, the
    /// counts read as the dispatch starts replace groups, and zero counts skip the dispatch. The buffer
    /// needs BufferUsageFlag::Indirect and the offset a multiple of four. Groups still bound the counts.
    BufferRegion indirect = {};
};

/// One GPU interval in execution order. Durations include dependencies at pass boundaries.
struct PassTiming {
    std::string label;       ///< Subpass name, compute, compute batch or image copy.
    double gpuMilliseconds;  ///< Time between consecutive GPU markers in milliseconds.
};

/// Timings for one profiled frame. CPU and GPU intervals can overlap.
struct FrameProfile {
    /// Wall time from entering submit through queue submission, excluding presentation and fence waiting.
    double cpuSubmitMilliseconds = 0;
    /// GPU frame duration in milliseconds. Absent when the queue lacks timestamps.
    std::optional<double> gpuMilliseconds;
    /// Render subpasses, compute dispatches or batches, and image copies in execution order.
    std::vector<PassTiming> passes;
};

/// Completion of an asynchronous GPU submission.
class ComputeSubmission {
public:
    virtual ~ComputeSubmission() = default;
    /// Check whether the submitted GPU work has finished.
    virtual bool ready() const = 0;
    /// Wait for the submitted GPU work before accessing its results on the host.
    virtual void wait() = 0;
    /// Wait for this profiled frame and return its timings. Unprofiled submissions return no value immediately.
    virtual std::optional<FrameProfile> profile() { return std::nullopt; }
};

/// @brief Handle for an image on the device
/// Handle to an image accessible to the GPU.
class Image : public Resource {
public:
    uint32_t mipLevels() const { return mipLevelCount; } ///< Number of sampled mip levels.
    int width() const { return imgWidth; }        ///< Get the width in pixels
    int height() const { return imgHeight; }      ///< Get the height in pixels
    int depth() const { return imgDepth; }        ///< Get the depth in pixels

protected:
    uint32_t mipLevelCount = 1;
    int imgWidth;    ///< image width
    int imgHeight;   ///< image height
    int imgDepth;    ///< image depth
    virtual ~Image() = default;
};

/// @brief Handle for a device timeline semaphore
class Semaphore : public Resource {
public:
    /// @brief Queue signalling the semaphore to a timeline value
    /// @param value Timeline value
    virtual void signal(uint64_t value) = 0;

    /// @brief Get the current value
    virtual uint64_t value() const = 0;

    /// @brief Queue waiting for the semaphore to reach a timeline value
    /// @param value Timeline value to wait for
    inline void wait(uint64_t value) {
        Semaphore* self = this;
        wait(&self, &value, 1, false, UINT64_MAX);
    }

    /// @brief Queue waiting on multiple semaphores to reach a timeline value
    /// @tparam It Semaphore range iterator type
    /// @param begin Beginning of the semaphore range
    /// @param end End of the semaphore range
    /// @param value Timeline value to wait on
    template <typename It>
    inline static void wait(It begin, It end, uint64_t value) {
        std::vector<Semaphore*> list(begin, end);
        std::vector<uint64_t> values(list.size(), value);
        wait(list.data(), values.data(), list.size(), false, UINT64_MAX);
    }

    /// @brief Queue waiting on one of a set of semaphores to reach a timeline value
    /// @tparam It Semaphore range iterator type
    /// @param begin Beginning of the semaphore range 
    /// @param end End of the semaphore range 
    /// @param value Timeline value to wait on
    template<typename It>
    inline static void waitAny(It begin, It end, uint64_t value) {
        std::vector<Semaphore*> list(begin, end);
        std::vector<uint64_t> values(list.size(), value);
        wait(list.data(), values.data(), list.size(), true, UINT64_MAX);
    }

private:
    static bool HOTFISH_PUBLIC wait(Semaphore** semaphores, uint64_t* values, size_t count,
                     bool wait_any, uint64_t timeout_ns);
    friend class SemaphoreScope;
};

class DrawContext;

/// @brief Handle for a descriptor set
class DescriptorSet : public Resource {
public:
    /// @brief Set the value of a uniform
    /// @tparam TUniform Uniform POD data type
    /// @param dc Drawing context
    /// @param binding Binding number of the uniform
    /// @param uniform Uniform value
    template <typename TUniform>
    void setUniform(DrawContext* dc, binding_t binding, const TUniform& uniform) {
        setUniform(dc, binding,
                   reinterpret_cast<const char*>(&uniform),
                   sizeof(TUniform));
    }

    /// @brief Set the value of a uniform
    /// @param dc Drawing context
    /// @param binding Binding number of the uniform
    /// @param data Pointer to uniform data
    /// @param byteCount Number of bytes to copy
    virtual void setUniform(DrawContext* dc, binding_t binding,
                            const char* data, size_t byteCount) = 0;
    
    /// @brief Set the value of a uniform from a stream
    /// @param dc Drawing context
    /// @param binding Binding number of the uniform
    /// @param stream Stream from which to read uniform data
    virtual void setUniform(DrawContext* dc, binding_t binding,
                            std::istream& stream) = 0;

    /// @brief Set data in a per-frame buffer
    ///
    /// Per-frame buffers are storage buffers with a separate region for each frame slot.
    /// @param dc Drawing context
    /// @param binding Binding number of the buffer
    /// @param data Pointer to the data to set
    /// @param byteCount Number of bytes to copy
    virtual void setPerFrameData(DrawContext* dc, binding_t binding,
                                 const char* data, size_t byteCount) = 0;

    /// @brief Get a pointer to the per-frame data for a drawing context's frame
    /// @tparam Element Type of the per-frame data
    /// @param dc Drawing context
    /// @param binding Binding number of the buffer
    /// @return A pointer to the correct element for the drawing context's frame
    template <typename Element>
    inline Element* getPerFrameDataPointer(DrawContext* dc, binding_t binding) {
        return reinterpret_cast<Element*>(getPerFrameDataPointer(dc, binding));
    }

    /// @brief Get a pointer to the per-frame data for a drawing context's frame
    /// @param dc Drawing context
    /// @param binding Binding number of the buffer
    /// @return A pointer to the start of the frame data
    virtual char* getPerFrameDataPointer(DrawContext* dc, binding_t binding) = 0;

    /// @brief Set the offset for a dynamic buffer
    /// @param dc Drawing context
    /// @param binding Binding number of the buffer
    /// @param offset Offset into the data to use for the current frame
    virtual void setOffset(DrawContext* dc, dynamic_binding_t binding, std::size_t offset) = 0;

protected:
    virtual ~DescriptorSet() = default;
};

/// The kind of attachment read by a pipeline.
enum PipelineAttachmentType {
    colorAttachment = 2, ///< Select from color attachments.
    depthAttachment = 3, ///< Select from depth attachments.
};

/// Collects bindings for a descriptor set.
class DescriptorSetBuilder {
   public:
    virtual ~DescriptorSetBuilder() = default;
    /// Allocate a uniform binding sized for one value of the given type.
    template <typename TUniform>
    inline binding_t addUniform() {
        return addUniform(sizeof(TUniform));
    }
    /// Allocate a uniform binding with the specified byte size.
    virtual binding_t addUniform(size_t size) = 0;
    /// Bind a region of an existing buffer as a uniform.
    virtual binding_t addUniform(Buffer* buffer, size_t byteCount, size_t offset) = 0;
    /// Bind the supplied byte region as a uniform.
    inline binding_t addUniform(BufferRegion region) {
        return addUniform(region.buffer, region.byteSize, region.byteOffset);
    }
    /// Bind the entire buffer as a uniform.
    inline binding_t addUniform(Buffer* buffer) {
        return addUniform(buffer, buffer->size(), 0);
    }   
    /// Copy a typed array into storage allocated from the resource group.
    template <typename TElement>
    inline binding_t addData(class ResourceGroup* rg, const TElement* data, size_t count) {
        return addData(rg, reinterpret_cast<const char*>(data), count * sizeof(TElement));
    }
    /// Allocate a storage binding and copy the supplied bytes into it.
    inline binding_t addData(class ResourceGroup* rg, const char* data, size_t byteCount);
    /// Bind a typed array in an existing buffer using a byte offset and an element count.
    template <typename TElement>
    inline binding_t addData(Buffer* buffer, int elementCount, size_t offset) {
        return addData(buffer, sizeof(TElement) * elementCount, offset);
    }
    /// Bind a region of an existing buffer as storage.
    virtual binding_t addData(Buffer* buffer, size_t byteCount, size_t offset) = 0;
    /// Bind the backing buffer with a dynamic offset so a draw can select its region.
    template <typename MultiframeBuffer>
    inline dynamic_binding_t addData(MultiframeBuffer& buffer) {
        Buffer* innerBuf = buffer.storage();
        return addDynamicBuffer(innerBuf, innerBuf->size());
    }
    /// Allocate a buffer with a separate region of the given size for each frame slot.
    virtual binding_t addPerFrameData(size_t byteCount, BufferUsage usage) = 0;
    /// Bind a buffer with a byte offset that can be set for each frame.
    virtual dynamic_binding_t addDynamicBuffer(Buffer* buffer, size_t byteCount) = 0;
    /// Bind an image for sampling by shaders.
    virtual binding_t addTexture(Image* image) = 0;
    /// Bind an array of images for sampling by shaders.
    virtual binding_t addTextureArray(const std::vector<Image*>& images) = 0;
    /// Bind an iterator range of images as a texture array.
    template<typename Iterator>
    inline binding_t addTextureArray(Iterator begin, Iterator end) {
        std::vector<Image*> images(begin, end);
        return addTextureArray(images);
    }
    /// Select the input by its ordinal among attachments of the given type.
    virtual binding_t addInputAttachment(PipelineAttachmentType type, unsigned index = 0) = 0;
    /// Register a callback invoked when the created descriptor set is disposed.
    virtual void addDisposalCallback(
        std::function<void(DescriptorSet*)> onDispose) = 0;
    /// Create the descriptor set from the accumulated bindings.
    virtual DescriptorSet* create() = 0;
};

/// Configures a graphics pipeline before attaching it to a render pass.
class PipelineBuilder {
   public:
    virtual ~PipelineBuilder() = default;
    /// Set the compiled vertex shader.
    virtual void vertexShader(const Shader& shader) = 0;
    /// Add a vertex binding with an explicit byte stride and attribute layouts.
    /// Choose the instance rate to advance all attributes once per instance.
    virtual binding_t addVertexBinding(int stride, int numAttributes,
                                       const VertexLayout* attributes,
                                       VertexInputRate rate = VertexInputRate::vertex) = 0;
    /// Add a tightly packed binding for consecutive attributes of the same data type.
    inline binding_t addVertexBinding(int loc, DType dtype, int numAttributes, const std::size_t* elementCounts,
                                      VertexInputRate rate = VertexInputRate::vertex) {
        std::vector<VertexLayout> attrs(numAttributes);
        int ofs = 0;
        for (int i = 0; i < numAttributes; ++ i) {
            attrs[i].location = loc;
            attrs[i].byteOffset = ofs;
            attrs[i].elementCount = elementCounts[i];
            attrs[i].dtype = dtype;
            ofs += elementCounts[i] * dtype_size(dtype);
            ++loc;
        }
        return addVertexBinding(ofs, numAttributes, attrs.data(), rate);
    }
    /// Add a vertex binding with a byte stride and a list of attribute layouts.
    inline binding_t addVertexBinding(
        int stride, std::initializer_list<VertexLayout> attributes,
        VertexInputRate rate = VertexInputRate::vertex) {
        return addVertexBinding(stride, std::size(attributes),
                                std::data(attributes), rate);
    }
    /// Add a packed binding with consecutive shader locations and the given element counts.
    inline binding_t addVertexBinding(int loc, DType dtype,
                                      std::initializer_list<std::size_t> sizes,
                                      VertexInputRate rate = VertexInputRate::vertex) {
        return addVertexBinding(loc, dtype, sizes.size(), sizes.begin(), rate);
    }
    /// Set the compiled fragment shader.
    virtual void fragmentShader(const Shader& shader) = 0;
    /// Add a descriptor set layout and return its pipeline set index.
    virtual set_t addDescriptorSet(const DescriptorSet* descriptorSet) = 0;
    /// Reserve a range of push constants and return its byte offset.
    virtual offset_t addPushConstants(size_t size) = 0;
    /// Reserve enough push constant bytes for one value of the given type.
    template<typename T> offset_t addPushConstants() { return addPushConstants(sizeof(T)); }
    /// Enable or disable depth testing, and writing depth with it.
    virtual void depthTest(bool enabled) = 0;
    /// Enable or disable depth writes while keeping the depth test, as translucent draws do. Call after depthTest.
    virtual void depthWrite(bool enabled) = 0;
    /// Configure back-face culling and the front-face winding.
    virtual void backfaceCull(bool enabled, bool clockwise=false) = 0;
    /// Set the blend operation and factors for color and alpha.
    virtual void colorBlend(
        BlendOp colorOp=BlendOp::add, 
        BlendFactor colorSrcFactor=BlendFactor::sourceAlpha, 
        BlendFactor colorDstFactor=BlendFactor::oneMinusSourceAlpha,
        BlendOp alphaOp=BlendOp::add,
        BlendFactor alphaSrcFactor=BlendFactor::one,
        BlendFactor alphaDstFactor=BlendFactor::zero) = 0;
    /// Set the initial primitive topology.
    virtual void topology(PrimitiveTopology topology) = 0;
    /// Register a callback invoked when the created pipeline is disposed.
    virtual void addDisposalCallback(
        std::function<void(Pipeline*)> onDispose) = 0;

    /// Build a pipeline for the specified subpass.
    virtual Pipeline* attach(Subpass* subpass) = 0;
    /// Build a pipeline for the first subpass, creating it if the render pass is empty.
    virtual Pipeline* attach(RenderPass* renderPass) = 0;
    /// Build a pipeline with its own render pass on the window.
    virtual Pipeline* attach(Window* window) = 0;

    /// Compile GLSL source and set it as the vertex shader.
    void vertexShader(std::string_view shader) {
        vertexShader(Shader::compile(shader, ShaderType::vertex));
    }

    /// Compile GLSL source and set it as the fragment shader.
    void fragmentShader(std::string_view shader) {
        fragmentShader(Shader::compile(shader, ShaderType::fragment));
    }
};

/// A recording scope for one group's staged transfers. Submit before GPU use.
/// Destruction cancels any unsubmitted transfers. Already submitted pages
/// and writes to host-visible buffers are unaffected.
class UploadBatch {
public:
    HOTFISH_PUBLIC ~UploadBatch();
    HOTFISH_PUBLIC UploadBatch(UploadBatch&&) noexcept;
    /// Submit remaining transfers without waiting for the GPU.
    HOTFISH_PUBLIC void submit();
    /// Discard the unfinished page. Discard incomplete assets after cancellation.
    HOTFISH_PUBLIC void cancel() noexcept;

private:
    friend class ResourceGroup;
    struct Impl;
    explicit UploadBatch(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl;
};

/// @brief Scope for GPU resources. Handles returned by a group are borrowed.
///
/// Workers may create and populate separate child groups concurrently.
/// Use one writer per group and hand off completed groups through a synchronized
/// channel such as a future. Keep ancestors and the device alive until workers
/// finish. Frame submission and window operations stay on the rendering thread.
///
/// Destroying the group closes it to new draws. Frames already using its
/// resources retain them until the GPU work completes.
class ResourceGroup {
   public:
    /// Opaque handle for a uniform binding associated with a resource group.
    template <typename TUniform>
    class UniformBinding {
        friend class ResourceGroup;
        ResourceGroup* group;
        binding_t binding;
        UniformBinding(ResourceGroup* group, binding_t binding) : group(group), binding(binding) { }
    };
    virtual ~ResourceGroup() = default;
    /// Get the parent resource group, if any.
    virtual const ResourceGroup* parent() const = 0;
    /// Create a resource group nested under this one.
    virtual std::unique_ptr<ResourceGroup> addResourceGroup() = 0;
    /// Batch staged image and buffer uploads on this group. Only one batch
    /// may be open per group. Full staging pages submit automatically.
    HOTFISH_PUBLIC UploadBatch uploadBatch();
    /// Create a builder for a graphics pipeline owned by this group.
    virtual std::unique_ptr<PipelineBuilder> addPipeline() = 0;
    /// Create a compute pipeline with bindingCount consecutive storage bindings in set zero.
    /// The last storageImageCount bindings are storage images, the others are storage buffers.
    virtual ComputePipeline* addComputePipeline(const Shader& shader, uint32_t bindingCount,
                                                uint32_t pushConstantBytes = 0, uint32_t storageImageCount = 0) {
        throw std::logic_error("compute is unavailable on this resource group");
    }
    /// Create a builder for a descriptor set owned by this group.
    virtual std::unique_ptr<DescriptorSetBuilder> addDescriptorSet() = 0;
    /// Create a render pass with the requested multisample level.
    virtual RenderPass* addRenderPass(int multisampleLevel = 0) = 0;
    /// Create a single-sample render pass that stores color in an allocated image.
    virtual RenderPass* addRenderPass(Image* target) {
        throw std::logic_error("image render targets are unavailable on this resource group");
    }
    /// Render with MSAA and resolve into a single-sample target image.
    virtual RenderPass* addRenderPass(Image* target, MultisampleLevel level) {
        if (level == MSAA_NONE) return addRenderPass(target);
        throw std::logic_error("multisampled image targets are unavailable on this resource group");
    }
    /// Allocate a GPU buffer of the given byte size.
    virtual Buffer* allocateBuffer(size_t size, BufferUsage usage = BufferUsage::Default) = 0;
    /// Allocate a fixed-size texture for rendering and sampling. Cubemap faces must be square.
    /// Enable storage for compute image loads and stores on supported 2D color formats.
    virtual Image* allocateImage(uint32_t width, uint32_t height, ImageFormat format = ImageFormat::RGBA32,
                                 bool cubemap = false, bool storage = false) {
        throw std::logic_error("image allocation is unavailable on this resource group");
    }
    /// Decode an image from a stream and upload it to the GPU.
    virtual Image* loadImage(std::istream& stream) = 0;
    /// Decode an image from memory and upload it to the GPU.
    virtual Image* loadImage(const char* data, size_t size) = 0;
    /// Upload raw pixels described by an image format, dimensions, and layer layout.
    virtual Image* loadImage(const ImageDescriptor& descriptor, const char* data) = 0;
    /// Decode an image from a file and upload it to the GPU.
    HOTFISH_PUBLIC Image* loadImageFromFile(std::string_view filename);
    /// Create a timeline semaphore with the given initial value.
    virtual Semaphore* createSemaphore(uint64_t initialValue = 0) = 0;
    /// Get the window associated with the resource group.
    virtual Window* window() = 0;
    /// Get the device that owns this resource group.
    virtual Device* ownerDevice() const { return nullptr; }
};

inline binding_t DescriptorSetBuilder::addData(
    ResourceGroup* rg, const char* data, size_t byteCount) {
    Buffer* buf = nullptr;
    if (byteCount != 0) { 
        buf = rg->allocateBuffer(byteCount);
        buf->setData(0, data, byteCount);
    }
    return addData(buf, byteCount, 0);
}

struct Size2D;

/// Records rendering commands and synchronization for a single frame.
class DrawContext {
public:
    /// Check whether the frame is still being recorded.
    HOTFISH_PUBLIC bool isActive() const noexcept;

    /// End the active render pass, if any, and record compute work in this frame.
    virtual void dispatch(const ComputeDispatch& command) {
        throw std::logic_error("compute is unavailable on this drawing context");
    }
    /// Get the index of this frame's presentation image, or -1 for a headless frame.
    virtual int swapchainIndex() const = 0;
    /// Get the presentation framebuffer size or the latest headless pass size in pixels.
    virtual Size2D framebufferSize() const = 0;
    /// Get the time at which recording of this frame began.
    virtual std::chrono::high_resolution_clock::time_point timestamp() const = 0;
    /// Select the render pass used by subsequent commands.
    virtual void renderPass(RenderPass* renderPass) = 0;
    /// Select a cubemap face to render with this pass.
    virtual void renderPass(RenderPass* renderPass, CubeFace face) {
        throw std::logic_error("cubemap render targets are unavailable on this drawing context");
    }
    /// Bind a graphics pipeline for subsequent draws.
    virtual void pipeline(Pipeline* pipeline) = 0;
    /// Bind a descriptor set at the given pipeline set index.
    virtual void descriptorSet(set_t set, DescriptorSet* descriptorSet) = 0;
    /// Bind a vertex buffer at the specified binding and byte offset.
    virtual void vertexBuffer(binding_t binding, Buffer* buffer, size_t offset) = 0;
    /// Bind consecutive vertex buffers using each region's byte offset.
    virtual void vertexBuffers(binding_t binding, const BufferRegion* buffers, size_t count) = 0;
    /// Bind a vertex buffer at offset zero at the given binding.
    inline void vertexBuffer(binding_t binding, Buffer* buffer) { vertexBuffer(binding, buffer, 0); }
    /// Bind a vertex buffer at binding zero and offset zero.
    inline void vertexBuffer(Buffer* buffer) { vertexBuffer(0, buffer, 0); }
    /// Bind a vertex buffer region at binding zero.
    inline void vertexBuffer(BufferRegion region) {
        vertexBuffers(0, &region, 1);
    }
    /// Bind an index buffer with the specified byte offset and index data type.
    virtual void indexBuffer(Buffer* buffer, size_t offset, DType dtype = DType::uint32) = 0;
    /// Bind a uint32 index buffer at byte offset zero.
    inline void indexBuffer(Buffer* buffer) { indexBuffer(buffer, 0); }
    /// Bind an index buffer at the start of the given region.
    inline void indexBuffer(BufferRegion region, DType dtype = DType::uint32) {
        indexBuffer(region.buffer, region.byteOffset, dtype);
    }
    /// Write push constant data at the specified byte offset.
    virtual void pushConstants(const char* data, size_t size, size_t offset) = 0;
    /// Copy the bytes of a typed value to the push constant range.
    template<typename T> inline void pushConstants(const T& data, size_t offset = 0) {
        pushConstants(reinterpret_cast<const char*>(&data), sizeof(T), offset);
    }
    /// Set the primitive topology for subsequent draws.
    virtual void primitiveTopology(PrimitiveTopology topology) = 0;
    /// Draw vertices from the currently bound vertex buffers.
    virtual void drawVertices(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0, uint32_t firstInstance = 0) = 0;
    /// Draw instances using the bound index buffer. firstIndex counts elements from the binding offset.
    /// Add vertexOffset to each fetched index and start instance-rate inputs at firstInstance.
    virtual void drawIndices(uint32_t indexCount, uint32_t instanceCount = 1, uint32_t firstIndex = 0,
                             int32_t vertexOffset = 0, uint32_t firstInstance = 0) = 0;
    /// Draw from four uint32 words per record (vertexCount, instanceCount, firstVertex, firstInstance).
    /// Offsets and stride are in bytes, aligned to four. Both buffers require Indirect usage.
    /// With a GPU uint32 count buffer, drawCount is the maximum. Check AdapterInfo for support.
    virtual void drawVerticesIndirect(BufferRegion arguments, uint32_t drawCount = 1,
                                      uint32_t stride = sizeof(DrawIndirectCommand), BufferRegion countBuffer = {}) = 0;
    /// Draw from five 32-bit words (indexCount, instanceCount, firstIndex, signed vertexOffset, firstInstance).
    /// Offsets and stride are in bytes, aligned to four. Both buffers require Indirect usage.
    /// With a GPU uint32 count buffer, drawCount is the maximum. Check AdapterInfo for support.
    virtual void drawIndicesIndirect(BufferRegion arguments, uint32_t drawCount = 1,
                                     uint32_t stride = sizeof(DrawIndexedIndirectCommand), BufferRegion countBuffer = {}) = 0;
    /// Submit the recorded commands. Window frames also present their image.
    virtual void present() = 0;
    /// Make this frame wait for the semaphore to reach the given timeline value.
    virtual void wait(Semaphore* semaphore, uint64_t value) = 0;
    /// Signal the semaphore to the given timeline value when this frame completes.
    virtual void signal(Semaphore* semaphore, uint64_t value) = 0;
    /// Write a typed uniform value to the descriptor set for this frame.
    template <typename TUniform>
    void setUniform(DescriptorSet* ds, binding_t binding,
                    const TUniform& uniform) {
        ds->setUniform(this, binding, reinterpret_cast<const char*>(&uniform),
                      sizeof(TUniform));
    }
    /// Write the given bytes to the descriptor binding for this frame slot.
    inline void setPerFrameData(DescriptorSet* ds, binding_t binding,
                         const char* data, size_t byteLength) {
        ds->setPerFrameData(this, binding, data, byteLength);
    }

    /// Slot for CPU-writable per-frame data. The image index names the presentation target.
    virtual int frameSlot() const { return swapchainIndex(); }

    /// Copy a target rendered this frame or a previously written storage image into a packed
    /// GPU tensor, ending the active pass.
    /// RGBA_Float32 uses (H,W,4). R32_Float and R32_SInt use (H,W) float32 and int32 respectively.
    /// The destination byte offset must be a multiple of the source pixel size.
    /// Rows are in framebuffer order, starting at the top. Further compute or render passes may follow the copy.
    virtual void copyToTensor(Image& image, const tensor::TensorView& destination) {
        throw std::logic_error("render-to-tensor is unavailable on this drawing context");
    }
    /// Profile the entire current frame, including commands already recorded. Returns true if GPU
    /// timestamps are available. Otherwise the Vulkan backend reports CPU submission time alone.
    /// Call submit() and read ComputeSubmission::profile() to retrieve the timings.
    virtual bool enableProfiling() { return false; }

    /// Submit the frame and return a GPU completion handle. Window frames also present their image.
    virtual std::shared_ptr<ComputeSubmission> submit() {
        throw std::logic_error("frame submission is unavailable on this drawing context");
    }
    /// Get the device that records this frame.
    virtual Device* ownerDevice() const { return nullptr; }
    /// Get the pixel size of a pass target before or during recording of the pass.
    virtual Size2D renderTargetSize(const RenderPass& pass) const;

protected:
    virtual ~DrawContext() {}
};

/// Opaque CUDA handle for an imported external semaphore.
typedef void* cuda_mapped_semaphore_t;
/// Opaque CUDA stream handle. A null handle selects the default stream.
typedef void* cuda_stream_t;

/// Optional CUDA interop interface for Vulkan buffers and timeline semaphores.
class CudaDevice {
   public:
    /// Get the CUDA device ordinal, or a negative value if no compatible device is available.
    virtual int deviceIndex() const = 0;
    /// Check whether this interface has a compatible CUDA device.
    bool valid() const { return deviceIndex() >= 0; }
    /// Get the major and minor CUDA compute capability.
    virtual std::pair<int, int> computeCapability() const = 0;
    /// Import an exportable Vulkan buffer and return its CUDA device pointer.
    virtual void* mapBuffer(Buffer* buffer) = 0;
    /// Import the backing allocation of a buffer wrapper that exposes storage().
    template<typename DynamicBuffer>
    inline void* mapBuffer(DynamicBuffer& buffer) {
        return mapBuffer(buffer.storage());
    }
    /// Import a Vulkan timeline semaphore for use in CUDA streams.
    virtual cuda_mapped_semaphore_t mapSemaphore(Semaphore* semaphore) = 0;
    /// Queue a CUDA stream signal on a Vulkan timeline semaphore.
    void queueSignal(Semaphore* semaphore, uint64_t value, cuda_stream_t stream = 0) {
        auto cudaSem = mapSemaphore(semaphore);
        queueSignal(stream, &cudaSem, &value, 1);
    }
    /// Queue a CUDA stream wait on a Vulkan timeline semaphore.
    void queueWait(Semaphore* semaphore, uint64_t value, cuda_stream_t stream = 0) {
        auto cudaSem = mapSemaphore(semaphore);
        queueWait(stream, &cudaSem, &value, 1);
    }
    /// Queue a signal on a semaphore that has already been imported into CUDA.
    void queueSignal(cuda_mapped_semaphore_t semaphore, uint64_t value, cuda_stream_t stream = 0) {
        queueSignal(stream, &semaphore, &value, 1);
    }
    /// Queue a wait on a semaphore that has already been imported into CUDA.
    void queueWait(cuda_mapped_semaphore_t semaphore, uint64_t value, cuda_stream_t stream = 0) {
        queueWait(stream, &semaphore, &value, 1);
    }
    /// Queue signals on a range of imported semaphores, all to the same timeline value.
    template <typename TIter>
    void queueSignal(TIter begin, TIter end, uint64_t value, cuda_stream_t stream = 0) {
        std::vector<cuda_mapped_semaphore_t> arr(begin, end);
        std::vector<uint64_t> values(arr.size(), value);
        queueSignal(stream, arr.data(), values.data(), arr.size());
    }
    /// Queue waits on a range of imported semaphores, all for the same timeline value.
    template <typename TIter>
    void queueWait(TIter begin, TIter end, uint64_t value, cuda_stream_t stream = 0) {
        std::vector<cuda_mapped_semaphore_t> arr(begin, end);
        std::vector<uint64_t> values(arr.size(), value);
        queueWait(stream, arr.data(), values.data(), arr.size());
    }
    /// Queue a signal for each entry's signalSemaphore (an imported semaphore) and signalValue.
    template<typename It>
    void queueSignal(It begin, It end, cuda_stream_t stream = 0) {
        std::vector<cuda_mapped_semaphore_t> arr;
        std::vector<uint64_t> values;
        for (It it = begin; it != end; ++it) {
            arr.push_back(it->signalSemaphore);
            values.push_back(it->signalValue);
        }
        queueSignal(stream, arr.data(), values.data(), arr.size());
    }
    /// Queue a wait for each entry's waitSemaphore (an imported semaphore) and waitValue.
    template <typename It>
    void queueWait(It begin, It end, cuda_stream_t stream = 0) {
        std::vector<cuda_mapped_semaphore_t> arr;
        std::vector<uint64_t> values;
        for (It it = begin; it != end; ++it) {
            arr.push_back(it->waitSemaphore);
            values.push_back(it->waitValue);
        }
        queueWait(stream, arr.data(), values.data(), arr.size());
    }
    /// Wait for previously submitted CUDA work on the device to finish.
    virtual void deviceSynchronize() = 0;

   protected:
    virtual ~CudaDevice() {}
    /// Queue one signal for each pair of imported semaphore and timeline value.
    virtual void queueSignal(cuda_stream_t stream,
                             cuda_mapped_semaphore_t* semaphores,
                             uint64_t* values, size_t count) = 0;
    /// Queue one wait for each pair of imported semaphore and timeline value.
    virtual void queueWait(cuda_stream_t stream,
                           cuda_mapped_semaphore_t* semaphores,
                           uint64_t* values, size_t count) = 0;
};

/// Flags controlling how a window and its Vulkan device are created.
enum WindowCreateFlags {
    defaultWindowStyle = 0x00, ///< Create an ordinary window using the monitor's content scale.
    fullscreenWindow = 0x01,   ///< Cover the primary display with a borderless, non-exclusive window.
    unscaledDPI = 0x02,         ///< Skip automatic window-size scaling on platforms with pixel-based window coordinates.
    validationEnabled = 0x100, ///< Enable Vulkan validation.
};

/// Combine window creation flags.
inline WindowCreateFlags operator | (WindowCreateFlags a, WindowCreateFlags b) {
    return static_cast<WindowCreateFlags>(static_cast<int>(a) | static_cast<int>(b));
}
/// Keep the flags present in both window creation masks.
inline WindowCreateFlags operator & (WindowCreateFlags a, WindowCreateFlags b) {
    return static_cast<WindowCreateFlags>(static_cast<int>(a) & static_cast<int>(b));
}

/// @brief A size in screen-space (pixels).
struct Size2D {
    int width;   ///< Width in pixels
    int height;  ///< Height in pixels
    /// @brief Equality comparison
    inline bool operator == (const Size2D& other) const {
        return width == other.width && height == other.height;
    }
    /// @brief Inequality comparison
    inline bool operator != (const Size2D& other) const { return !(*this == other); }
};

/// @brief A window coordinate in screen space (pixels).
struct WindowCoordinate {
    double x;  ///< X coordinate in pixels
    double y;  ///< Y coordinate in pixels
    static constexpr double epsilon = 0.0001;  ///< Smallest change in window coordinates
    /// @brief Equality comparison
    inline bool operator ==(const WindowCoordinate& other) const {
        double dx = x - other.x;
        double dy = y - other.y;
        return dx*dx + dy*dy < epsilon;
    }
    /// @brief Inequality comparison
    inline bool operator !=(const WindowCoordinate& other) const {
        return !(*this == other);
    }
};

/// A primary-button, drag motion, or pointer cancellation event.
struct PointerEvent {
    /// Kind of pointer event.
    enum class Type {
        press,   ///< Primary mouse button was pressed.
        release, ///< Primary mouse button was released.
        cancel,  ///< Cancel pointer interaction when the window loses focus.
        move     ///< The pointer moved while the primary mouse button was held.
    };
    Type type;  ///< The type of this event.
    WindowCoordinate position;  ///< Window content coordinates at the event.
};

/// Controls cursor visibility and capture.
enum CursorMode {
    normalCursor = 0x00034001, ///< Show and move the cursor normally.
    hiddenCursor = 0x00034002, ///< Hide the cursor while it is over the window.
    lockedCursor = 0x00034003, ///< Capture the pointer for relative motion and hide its cursor.
};

/// Physical key identifiers using the GLFW key token values and US keyboard layout.
enum class Key : int {
    unknown = -1,
    space = 32, apostrophe = 39, comma = 44, minus = 45, period = 46, slash = 47,
    digit0 = 48, digit1 = 49, digit2 = 50, digit3 = 51, digit4 = 52, digit5 = 53, digit6 = 54,
    digit7 = 55, digit8 = 56, digit9 = 57,
    semicolon = 59, equal = 61,
    a = 65, b = 66, c = 67, d = 68, e = 69, f = 70, g = 71, h = 72, i = 73, j = 74, k = 75, l = 76,
    m = 77, n = 78, o = 79, p = 80, q = 81, r = 82, s = 83, t = 84, u = 85, v = 86, w = 87, x = 88,
    y = 89, z = 90,
    leftBracket = 91, backslash = 92, rightBracket = 93, graveAccent = 96, world1 = 161,
    world2 = 162,
    escape = 256, enter = 257, tab = 258, backspace = 259, insert = 260, deleteKey = 261,
    right = 262, left = 263, down = 264, up = 265, pageUp = 266, pageDown = 267, home = 268,
    end = 269,
    capsLock = 280, scrollLock = 281, numLock = 282, printScreen = 283, pause = 284,
    f1 = 290, f2 = 291, f3 = 292, f4 = 293, f5 = 294, f6 = 295, f7 = 296, f8 = 297, f9 = 298,
    f10 = 299, f11 = 300, f12 = 301, f13 = 302, f14 = 303, f15 = 304, f16 = 305, f17 = 306,
    f18 = 307, f19 = 308, f20 = 309, f21 = 310, f22 = 311, f23 = 312, f24 = 313, f25 = 314,
    keypad0 = 320, keypad1 = 321, keypad2 = 322, keypad3 = 323, keypad4 = 324, keypad5 = 325,
    keypad6 = 326, keypad7 = 327, keypad8 = 328, keypad9 = 329,
    keypadDecimal = 330, keypadDivide = 331, keypadMultiply = 332, keypadSubtract = 333,
    keypadAdd = 334, keypadEnter = 335, keypadEqual = 336,
    leftShift = 340, leftControl = 341, leftAlt = 342, leftSuper = 343, rightShift = 344,
    rightControl = 345, rightAlt = 346, rightSuper = 347, menu = 348,
};

/// Transitions reported by the window system.
enum class KeyAction { release = 0, press = 1, repeat = 2 };

// WinCon uses these names for its own modifier flags.
#ifdef SHIFT_PRESSED
#undef SHIFT_PRESSED
#endif

/// Keyboard modifiers observed by the window.
class KeyboardModifierState {
public:
    /// Modifier and lock bits supplied with window input.
    enum Value {
        SHIFT_PRESSED   = 0x0001, ///< Shift key is held.
        CONTROL_PRESSED = 0x0002, ///< Control key is held.
        ALT_PRESSED     = 0x0004, ///< Alt key is held.
        SUPER_PRESSED   = 0x0008, ///< Super or Command key is held.
        CAPS_LOCK       = 0x0010, ///< Caps Lock is active.
        NUM_LOCK        = 0x0020  ///< Num Lock is active.
    };
    /// Initialize an empty modifier mask.
    KeyboardModifierState() = default;
    /// Construct from the integer modifier mask supplied by the window system.
    explicit KeyboardModifierState(int v): value(Value(v)) {}
    /// Check whether Shift is pressed.
    constexpr bool shiftPressed() const { return (value & SHIFT_PRESSED) != 0; }
    /// Check whether Control is pressed.
    constexpr bool controlPressed() const { return (value & CONTROL_PRESSED) != 0; }
    /// Check whether Alt is pressed.
    constexpr bool altPressed() const { return (value & ALT_PRESSED) != 0; }
    /// Check whether the Super key is pressed.
    constexpr bool SuperPressed() const { return (value & SUPER_PRESSED) != 0; }
    /// Add the given bits to the modifier mask.
    KeyboardModifierState& operator |= (Value v) {
        value = Value(int(value) | int(v));
        return *this;
    }

private:
    Value value{};
};

/// A physical keyboard event. Committed text is delivered separately.
struct KeyEvent {
    Key key; ///< Layout-independent key token, or Key::unknown for an unmapped key.
    int scancode; ///< Platform-specific physical key code, including for unmapped keys.
    KeyAction action; ///< Press, repeat, or release.
    KeyboardModifierState modifiers; ///< Modifier mask at the time of the event.
};

/// A mouse wheel or trackpad scroll event.
struct ScrollEvent {
    WindowCoordinate position; ///< Window content coordinates of the pointer.
    WindowCoordinate delta; ///< The scroll delta reported by the window system.
};

/// Files or directories dropped onto a window in one operation.
struct FileDropEvent {
    std::vector<std::string> paths; ///< Owned UTF-8 paths in the order supplied by the window system.
};

/// An ordered window input event. Text is delivered as a Unicode code point.
struct WindowInputEvent {
    /// Pointer, key, committed text, scroll, or file drop payload.
    using Data = std::variant<PointerEvent, KeyEvent, char32_t, ScrollEvent, FileDropEvent>;
    std::uint64_t sequence; ///< Monotonically increasing within the window, starting at one.
    /// Payload delivered in sequence order.
    Data data;
};

/// Mouse button state observed by the window.
class MouseButtonState {
public:
    /// Mask bits for the primary, secondary, and middle mouse buttons.
    enum Value {
        LEFT_PRESSED = 0x01,   ///< Left mouse button is held.
        RIGHT_PRESSED = 0x02,  ///< Right mouse button is held.
        MIDDLE_PRESSED = 0x04  ///< Middle mouse button is held.
    };

    /// Default-construct a mask. Brace-initialize it to zero the stored bits.
    MouseButtonState() = default;
    /// Construct from the given mouse button mask.
    constexpr MouseButtonState(Value value) : value(value) { }
    /// Return the underlying mask of button bits.
    constexpr operator Value() const { return value; }
    explicit operator bool() const = delete;
    
    /// Check whether the left button is pressed.
    constexpr bool leftPressed() const { return (value & LEFT_PRESSED) != 0; }
    /// Check whether the right button is pressed.
    constexpr bool rightPressed() const { return (value & RIGHT_PRESSED) != 0; }
    /// Check whether the middle button is pressed.
    constexpr bool middlePressed() const { return (value & MIDDLE_PRESSED) != 0; }

    /// Add the button bits from another mask.
    MouseButtonState& operator |= (const MouseButtonState& flagToSet) {
        value = static_cast<Value>(static_cast<int>(value) | static_cast<int>(flagToSet.value));
        return *this;
    }

private:
    Value value;
};

inline Size2D DrawContext::renderTargetSize(const RenderPass&) const {
    return framebufferSize();
}

/// Identity of a physical Vulkan device.
struct AdapterInfo {
    std::string name; ///< Name reported by the Vulkan driver.
    std::string uuid; ///< Device UUID in lowercase, hyphenated form.
    uint32_t vendorId; ///< Vulkan vendor ID.
    uint32_t deviceId; ///< Vulkan device ID.
    bool rayQuery = false; ///< Supports Vulkan inline ray queries and acceleration structures.
    uint32_t maxDrawIndirectCount = 1; ///< Maximum records per indirect call, one without multi-draw support.
    bool drawIndirectFirstInstance = false; ///< Indirect records may specify a nonzero firstInstance.
    bool drawIndirectCount = false; ///< The GPU may supply the draw count in a buffer.
    bool videoEncodeH264 = false; ///< Advertises a Vulkan H.264 encode queue. Profile and extent are checked at capture.
};

/// CUDA tensor sharing capability for a device's Vulkan adapter.
struct CudaSharingInfo {
    std::optional<int> deviceIndex; ///< Matching CUDA device ordinal when sharing is available.
    std::string unavailableReason; ///< Why CUDA sharing is unavailable, or an empty string.
};

/// Snapshot of staged device uploads since device creation.
struct UploadStats {
    uint64_t submissions; ///< Number of submitted transfer batches.
    uint64_t bytes; ///< Submitted staging bytes, including alignment padding.
    uint64_t stagingBytes; ///< Currently allocated staging buffer capacity.
    bool separateQueue; ///< Whether initial uploads can use a second queue.
};

/// A GPU device and root resource group.
class Device : public ResourceGroup {
public:
    /// Create a headless Vulkan compute device.
    static HOTFISH_PUBLIC std::unique_ptr<Device> create(bool validation = false);
    /// Create a headless Vulkan device with optional graphics support for image-backed render passes.
    static HOTFISH_PUBLIC std::unique_ptr<Device> create(bool validation, bool graphics);
    /// Create a headless Vulkan device on the specified adapter UUID. An empty UUID selects automatically.
    static HOTFISH_PUBLIC std::unique_ptr<Device> create(bool validation, bool graphics, std::string_view adapter);
    /// List physical Vulkan devices visible to the process. Display support depends on the window surface.
    static HOTFISH_PUBLIC std::vector<AdapterInfo> adapters();
    /// Inspect upload activity without waiting for the GPU.
    HOTFISH_PUBLIC UploadStats uploadStats() const;
    /// Get the physical Vulkan adapter selected for this device.
    HOTFISH_PUBLIC AdapterInfo adapter() const;
    /// Check whether the adapter and runtime support CUDA sharing for Hotfish tensors.
    HOTFISH_PUBLIC CudaSharingInfo cudaSharing() const;
    /// Acquire a frame for rendering. A headless frame requires an image-backed render pass.
    virtual DrawContext* drawContext() {
        throw std::logic_error("graphics frames are unavailable on this device");
    }
    /// Number of independently synchronized graphics frame slots on this device.
    virtual int frameSlotCount() { return 0; }
    /// Submit compute work and wait for its completion.
    virtual void dispatch(const ComputeDispatch& command) {
        throw std::logic_error("compute is unavailable on this device");
    }
    /// Submit ordered compute dispatches and wait for their completion.
    virtual void dispatchBatch(std::span<const ComputeDispatch> commands) {
        for (const auto& command : commands)
            dispatch(command);
    }
    /// Wait for outstanding device work to finish.
    virtual void waitIdle() = 0;
    /// Submit ordered compute dispatches and return a completion handle without waiting on the host.
    virtual std::shared_ptr<ComputeSubmission> submitCompute(std::span<const ComputeDispatch> commands) {
        throw std::logic_error("asynchronous compute is unavailable on this device");
    }
};

/// Cull a stream of instances against a Vulkan view frustum and compact it in input order.
/// Each recording overwrites the same GPU buffers. Consume them before recording again.
/// Use a separate culler for each result that must remain available simultaneously.
class InstanceCuller {
public:
    /// Reserve space for capacity records. The instance stride is a positive multiple of four bytes.
    /// Set hostVisible for diagnostics that read the outputs after submission completes.
    HOTFISH_PUBLIC InstanceCuller(ResourceGroup& group, uint32_t capacity, uint32_t instanceStride,
                                  bool hostVisible = false);
    HOTFISH_PUBLIC ~InstanceCuller();

    /// Record compute work before the render pass. Bounds are float32 world-space (x, y, z, radius)
    /// spheres with a nonnegative radius. Both input regions require Storage usage and four-byte
    /// aligned offsets. They may share a buffer. Supply projection times view with clip Z in [0,w].
    /// The input instanceCount selects the candidate prefix. firstInstance must be zero.
    HOTFISH_PUBLIC void record(DrawContext& frame, const linalg::Mat4f& clipFromWorld, BufferRegion bounds,
                                BufferRegion instances, DrawIndirectCommand draw, uint32_t boundsStride = 16);
    /// As record(), producing one indexed indirect draw with the given first index and vertex offset.
    HOTFISH_PUBLIC void recordIndexed(DrawContext& frame, const linalg::Mat4f& clipFromWorld, BufferRegion bounds,
                                       BufferRegion instances, DrawIndexedIndirectCommand draw, uint32_t boundsStride = 16);

    /// Packed visible instance records. Bind as an instance-rate vertex stream.
    HOTFISH_PUBLIC Buffer& instances() const;
    /// Original zero-based uint32 index of each compacted record, in the same order.
    HOTFISH_PUBLIC Buffer& sourceIndices() const;
    /// One indirect command. The uint32 at byte offset four holds the GPU-written instance count.
    HOTFISH_PUBLIC Buffer& arguments() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/// H.264 backend. Automatic tries Vulkan Video first, then software.
enum class VideoEncoder { automatic, vulkan, software };

/// Fixed records every captured frame. Realtime samples by elapsed time and holds frames when busy.
enum class VideoTiming { fixed, realtime };

struct VideoSettings {
    uint32_t fps = 60; ///< Integer frame rate from 1 to 120.
    uint32_t bitrate = 12000000; ///< Target bits per second.
    VideoEncoder encoder = VideoEncoder::automatic;
    VideoTiming timing = VideoTiming::fixed;
};

/// In-process H.264 MP4 writer. The graphics device must outlive the recorder.
/// The first captured frame determines the output size. Subsequent frames are scaled to fit.
class VideoRecorder {
public:
    HOTFISH_PUBLIC VideoRecorder(Device& device, const std::filesystem::path& path, VideoSettings settings = {});
    HOTFISH_PUBLIC ~VideoRecorder();
    VideoRecorder(const VideoRecorder&) = delete;
    VideoRecorder& operator=(const VideoRecorder&) = delete;
    /// Capture a rendered 2D color target before submitting its frame.
    HOTFISH_PUBLIC void capture(DrawContext& frame, Image& image);
    /// Drain submitted frames, finalize the MP4 and report any encoder or write failure.
    HOTFISH_PUBLIC void close();
    /// Selected backend, or the requested preference before the first capture.
    HOTFISH_PUBLIC VideoEncoder encoder() const;
    /// Reason automatic selection used software, if any.
    HOTFISH_PUBLIC std::string fallbackReason() const;
    /// Number of frames accepted for encoding after submission.
    HOTFISH_PUBLIC uint64_t frameCount() const;
private:
    friend class Window;
    struct Impl;
    std::shared_ptr<Impl> impl;
};

/// A window with a Vulkan presentation surface, input state and GPU resources.
class Window : public Device {
   public:
    virtual ~Window() = default;
    /// Capture presented color frames until the returned recorder is closed or destroyed.
    HOTFISH_PUBLIC std::unique_ptr<VideoRecorder> recordVideo(const std::filesystem::path& path,
                                                             VideoSettings settings = {});
    /// Check whether closing the window has been requested.
    virtual bool shouldClose() = 0;
    /// Process pending window and input events.
    virtual void pollEvents() = 0;
    /// Request that the window close.
    virtual void close() = 0;
    /// Set the window icon (the application Dock icon on macOS) from an image file such as a PNG.
    /// Call on the main thread. Omit the path to restore the default icon.
    /// Returns false if runtime icons are unsupported. Throws if the image cannot be loaded.
    HOTFISH_PUBLIC bool setIcon(const std::optional<std::filesystem::path>& path = std::nullopt);
    /// Wait for outstanding device work to finish.
    void waitIdle() override = 0;
    /// Acquire a drawing context for the next frame.
    /// During a resize, framebufferSize() on the context gives this frame's rendering extent.
    DrawContext* drawContext() override = 0;
    /// Get the highest multisample level supported by the device.
    virtual int maxMultisampleLevel() = 0;
    /// Get the number of images in the presentation swapchain.
    virtual int swapchainSize() = 0;
    /// Request a new window content size in screen coordinates on the main thread.
    HOTFISH_PUBLIC void resize(int width, int height);
    /// Request minimization. The window manager may ignore this request.
    HOTFISH_PUBLIC void minimize();
    /// Restore an iconified window where supported by the window manager.
    HOTFISH_PUBLIC void restore();
    /// Get the dimensions of the window content area.
    virtual Size2D windowSize() = 0;
    /// Get the CUDA interop interface associated with this window.
    virtual CudaDevice* cudaDevice() = 0;
    /// Enable or disable raw mouse motion when supported.
    virtual bool rawMouseMotion(bool on = true) = 0;
    /// Get the current cursor mode.
    virtual CursorMode cursorMode() = 0;
    /// Set the cursor mode and return the previous mode.
    virtual CursorMode cursorMode(CursorMode mode) = 0;
    /// Get the pointer position in window content coordinates.
    virtual WindowCoordinate mousePosition() = 0;
    /// Get the current mouse button state.
    virtual MouseButtonState mouseButtons() = 0;
    /// Primary-button events and focus loss collected by the last pollEvents().
    virtual std::span<const PointerEvent> pointerEvents() const { return {}; }
    /// Pointer, key, committed text, scroll, and file drop events from the last poll, in delivery order.
    virtual std::span<const WindowInputEvent> inputEvents() const { return {}; }
    /// Read UTF-8 text from the system clipboard.
    virtual std::string clipboardText() const { return {}; }
    /// Set the system clipboard's UTF-8 text.
    virtual void setClipboardText(std::string_view text) {}
    /// Get the current keyboard modifier state.
    virtual KeyboardModifierState keyboardModifiers() = 0;
    /// Get the scroll offset collected by the last event poll.
    virtual WindowCoordinate deltaScroll() = 0;

    /// Start a desktop copy drag of existing files or directories during a primary-button gesture.
    /// Call on the window thread. Returns false if the gesture is no longer active or the desktop
    /// declines the drag. Acceptance does not imply that the target copied the files.
    virtual bool beginFileDrag(std::span<const std::filesystem::path> paths) { return false; }

    /// Poll window events until a close is requested.
    void mainLoop() {
        while (!shouldClose()) pollEvents();
    }

    /// Number of frame slots, independent of the current number of swapchain images.
    int frameSlotCount() override { return swapchainSize(); }

    /// Create a window and initialize its Vulkan device and presentation resources.
    static std::unique_ptr<Window> HOTFISH_PUBLIC create(
        WindowCreateFlags flags = defaultWindowStyle,
        std::string_view title = "Hotfish demo", int width = 800, int height = 600);
    /// Create a window on the specified adapter UUID. An empty UUID selects automatically.
    static std::unique_ptr<Window> HOTFISH_PUBLIC create(
        WindowCreateFlags flags, std::string_view title, int width, int height, std::string_view adapter);
    /// Create a window with an optional adapter UUID and Wayland application ID.
    /// Use the desktop entry filename without ".desktop" as the ID so the desktop can find the icon.
    static std::unique_ptr<Window> HOTFISH_PUBLIC create(
        WindowCreateFlags flags, std::string_view title, int width, int height,
        std::string_view adapter, std::string_view appId);
};

/// Acquires a frame and submits it when the scope ends. A window frame also presents its image.
struct DrawScope {
    /// Acquire the next graphics frame from the device.
    DrawScope(Device* device) : context(device->drawContext()) {}
    DrawScope(const DrawScope&) = delete;
    DrawScope& operator=(const DrawScope&) = delete;
    /// Transfer responsibility for submitting the acquired frame.
    DrawScope(DrawScope&& other) noexcept : context(std::exchange(other.context, nullptr)) {}
    /// Submit the frame if it is still owned by this scope.
    ~DrawScope() noexcept(false) {
        if (std::uncaught_exceptions() == 0) {
            present();
        } else {
            try { present(); } catch (...) {}
        }
    }
    /// Submit the frame once and release the context held by this scope.
    void present() {
        if (auto* frame = std::exchange(context, nullptr); frame && frame->isActive())
            frame->present();
    }
    /// Submit the frame and release the context, returning a GPU completion handle.
    std::shared_ptr<ComputeSubmission> submit() {
        if (auto* frame = std::exchange(context, nullptr))
            return frame->submit();
        throw std::logic_error("draw scope has no active frame");
    }
    /// Access the active drawing context.
    DrawContext& operator*() const {
        if (!context)
            throw std::logic_error("draw scope has no active frame");
        return *context;
    }
    /// Access the context pointer held by this scope.
    DrawContext* operator->() { return context; }
    /// Convert to the context pointer, which is null after submitting through this scope.
    operator DrawContext* () { return context; }

   private:
    DrawContext* context;
};

/// Measures elapsed time in integral ticks at a compile-time tick rate.
template <int FramesPerSecond = 120>
class Timer {
   public:
    /// Unsigned count of elapsed ticks.
    typedef uint64_t tick_t;
    /// Clock used to measure elapsed time.
    typedef std::chrono::high_resolution_clock clock_t;
    /// Timestamp type used for the timer origin.
    typedef std::chrono::time_point<clock_t> time_point_t;
    /// Integral duration with one tick every 1/FramesPerSecond seconds.
    typedef std::chrono::duration<uint64_t, std::ratio<1, FramesPerSecond>>
        interval_t;
    /// Number of ticks per second.
    static constexpr int framesPerSecond = FramesPerSecond;

    /// Start timing at the current clock value.
    Timer() { start = clock_t::now(); }

    /// Get the number of whole ticks since construction or the last reset.
    tick_t operator()() const {
        interval_t elapsed =
            std::chrono::duration_cast<interval_t>(clock_t::now() - start);
        return elapsed.count();
    }

    /// Convert the current elapsed tick count to seconds.
    template <typename FloatType = float>
    FloatType toSeconds() const {
        return (*this)() * 1.0f / FramesPerSecond;
    }

    /// Convert an explicit tick count to seconds.
    template <typename FloatType = float>
    FloatType toSeconds(tick_t tick) const {
        return tick * 1.0f / FramesPerSecond;
    }

    /// Convert seconds to the nearest whole tick.
    template <typename FloatType>
    tick_t fromSeconds(FloatType seconds) const {
        return std::round(seconds * FramesPerSecond);
    }

    /// Move the timer origin to the current clock value.
    void reset() {
        start = clock_t::now();
    }

   private:
    time_point_t start;
};

}  // namespace hotfish

#endif  // INC_HOTFISH_HOTFISH_HPP
