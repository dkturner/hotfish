#ifndef INC_HOTFISH_HOTFISH_HPP
#define INC_HOTFISH_HOTFISH_HPP

#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined _WIN32 || defined __CYGWIN__
#ifdef BUILDING_HOTFISH_DLL
#ifdef __GNUC__
#define HOTFISH_PUBLIC __attribute__((dllexport))
#else
#define HOTFISH_PUBLIC \
    __declspec(    \
        dllexport)  // Note: actually gcc seems to also supports this syntax.
#endif
#else
#ifdef __GNUC__
#define HOTFISH_PUBLIC __attribute__((dllimport))
#else
#define HOTFISH_PUBLIC \
    __declspec(    \
        dllimport)  // Note: actually gcc seems to also supports this syntax.
#endif
#endif
#define HOTFISH_LOCAL
#else
#if __GNUC__ >= 4
#define HOTFISH_PUBLIC __attribute__((visibility("default")))
#define HOTFISH_LOCAL __attribute__((visibility("hidden")))
#else
#define HOTFISH_PUBLIC
#define HOTFISH_LOCAL
#endif
#endif

#ifdef __CUDACC__
#define HOTFISH_CUDASHAREDFN __host__ __device__
#else
#define HOTFISH_CUDASHAREDFN
#endif

namespace hotfish {

namespace future {

// Polyfills for C++20 features

#if __cpp_lib_to_address == 201711L
using std::to_address;
#else
template <typename T>
constexpr T* to_address(T* p) noexcept {
    static_assert(!std::is_function_v<T>);
    return p;
}

template <typename T>
constexpr auto to_address(const T& p) noexcept
    -> decltype(std::pointer_traits<T>::to_address(p)) {
    return std::pointer_traits<T>::to_address(p);
}

template <typename T, typename... U>
constexpr auto to_address(const T& p, U...) noexcept {
    return to_address(p.operator->());
}
#endif

}  // namespace future

class hotfish_runtime_error : public std::runtime_error {
   public:
    int error_code;
    hotfish_runtime_error(const char* message, int error_code): std::runtime_error(message) {}
};

class configuration_error : public hotfish_runtime_error {
   public:
    configuration_error(const char* message, int error_code): hotfish_runtime_error(message, error_code) {}
};

class feature_not_available : public hotfish_runtime_error {
   public:
    feature_not_available(const char* message, int error_code): hotfish_runtime_error(message, error_code) {}
};

class Resource {
   protected:
    virtual ~Resource() = default;
};

/**
 * This enum aligns with VkPipelineStageFlagBits.
 */
enum ShaderType {
    vertexShader = 0x00000008,
    tesselationControlShader = 0x00000010,
    tesselationEvaluationShader = 0x00000020,
    geometryShader = 0x00000040,
    fragmentShader = 0x00000080,
    computeShader = 0x00000800,
};

class Shader {
   public:
    Shader(const Shader& other) : array(other.array) {}
    Shader(const std::vector<uint32_t>& other) : array(other) {}
    template<typename Iterator>
    Shader(Iterator begin, Iterator end) : array(begin, end) {}
    Shader(const char* data, size_t size) { fromBytes(data, size); }
    Shader(const uint8_t* data, size_t size) { fromBytes((const char*)data, size); }
    HOTFISH_PUBLIC Shader(const std::istream& stream);
    static Shader HOTFISH_PUBLIC fromFile(std::string_view filename);
    static Shader HOTFISH_PUBLIC compile(std::string_view source, ShaderType type);

    std::size_t sizeBytes() const { return array.size() * sizeof(uint32_t); }

    const uint32_t* data() const { return array.data(); }

   private:
    std::vector<uint32_t> array;

    inline void fromBytes(const char* data, size_t size) {
        array.clear();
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

class ShaderCompileError : std::exception {
   public:
    ShaderCompileError(const std::string& message) { this->message = message; }

    operator const char*() const { return this->message.data(); }

   private:
    std::string message;
};

class RenderPass;

/**
 * This enum aligns with VkPipelineStageFlagBits.
 */
enum SubpassDependencyInput {
    colorAttachmentOutput = 0x00000400,
    computeShaderOutput = 0x00000800,
    completePassOutput = 0x00002000,
};

class Subpass : public Resource {
   public:
    struct DepBuilder {
        Subpass* subpass;
        ShaderType stage;

        void dependsOn(Subpass* predecessor, SubpassDependencyInput predecessorOutput) {
            subpass->stageDependency(stage, predecessor, predecessorOutput);
        }
    };
    virtual RenderPass* renderPass() = 0;
    virtual int index() const = 0;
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
            fragmentShader,
            predecessor,
            colorAttachmentOutput);
    }
    /**
     * Convenience method so that you can write 
     * `subpass->shader(fragmentShader).dependsOn(otherSubpass, colorAttachmentOutput)`.
     */
    inline DepBuilder shader(ShaderType stage) {
        return DepBuilder { .subpass=this, .stage=stage };
    }
   protected:
    virtual ~Subpass() = default;
};

class RenderPass : public Resource {
   public:
    virtual Subpass* addSubpass() = 0;
    virtual Subpass* getSubpass(int i) = 0;
    virtual int subpassCount() const = 0;
    virtual bool finalized() const = 0;
    virtual void finalize() = 0;

   protected:
    virtual ~RenderPass() = default;
};

class Pipeline : public Resource {
   public:
    virtual RenderPass* renderPass() = 0;
   protected:
    virtual ~Pipeline() = default;
};

class Window;

typedef uint32_t binding_t;
typedef uint32_t dynamic_binding_t;
typedef uint32_t set_t;
typedef int32_t offset_t;

class BlendOp {
   public:
    enum Value {
        add = 0,
        subtract = 1,
        reverseSubtract = 2,
        min = 3,
        max = 4,
    };
    BlendOp() = default;
    constexpr BlendOp(Value value) : value(value) {}
    constexpr operator Value() const { return value; }
    explicit operator bool() const = delete;
    template<typename T> T as() const { return static_cast<T>(value); }
   private:
    Value value;
};

enum MultisampleLevel {
    MSAA_NONE = 0,
    MSAA_2X = 1,
    MSAA_4X = 2,
    MSAA_8X = 3,
    MSAA_16X = 4,
    MSAA_32X = 5,
    MSAA_64X = 6
};

class BlendFactor {
   public:
    enum Value {
        zero = 0,
        one = 1,
        sourceColor = 2,
        oneMinusSourceColor = 3,
        destColor = 4,
        oneMinusDestColor = 5,
        sourceAlpha = 6,
        oneMinusSourceAlpha = 7,
        destAlpha = 8,
        oneMinusDestAlpha = 9,
        constant = 10,
        oneMinusConstant = 11,
        constantAlpha = 12,
        oneMinusConstantAlpha = 13,
        sourceAlphaSaturate = 14,
        source1Color = 15,
        oneMinusSource1Color = 16,
        source1Alpha = 17,
        oneMinusSource1Alpha = 18,
    };
    BlendFactor() = default;
    constexpr BlendFactor(Value value) : value(value) {}
    constexpr operator Value() const { return value; }
    explicit operator bool() const = delete;
    template<typename T> T as() const { return static_cast<T>(value); }
   private:
    Value value;
};

enum DType {
    float32 = 0x02,
    float64 = 0x03,
    int8    = 0x10,
    int16   = 0x11,
    int32   = 0x12,
    int64   = 0x13,
    uint8   = 0x20,
    uint16  = 0x21,
    uint32  = 0x22,
    uint64  = 0x23
};

inline size_t dtype_size(DType dtype) { return 1 << (dtype & 3); }
inline bool dtype_is_float(DType dtype) { return (dtype & 0xf0) == 0; }

enum PrimitiveTopology {
    POINT_LIST = 0,
    LINE_LIST = 1,
    LINE_STRIP = 2,
    TRIANGLE_LIST = 3,
    TRIANGLE_STRIP = 4,
    TRIANGLE_FAN = 5,
    LINE_LIST_WITH_ADJACENCY = 6,
    LINE_STRIP_WITH_ADJACENCY = 7,
    TRIANGLE_LIST_WITH_ADJACENCY = 8,
    TRIANGLE_STRIP_WITH_ADJACENCY = 9,
    PATCH_LIST = 10
};

struct AttributeLayout {
    size_t byteOffset;
    size_t stride;
    DType dtype;
};

struct VertexAttribute {
    int location;
    size_t byteOffset;
    size_t elementCount;
    DType dtype;
};

enum BufferMapping {
    deviceMemory = 0,
    sharedMemory = 1,
};

class Buffer : public Resource {
   public:
    Buffer(size_t bufferSize) : bufferSize(bufferSize) {}

    template <typename It>
    inline void setData(It start, It end, size_t offset) {
        auto n = std::distance(start, end);
        size_t byteCount = sizeof(typename std::iterator_traits<It>::value_type) * n;
        auto ptr = future::to_address(start);
        setData(reinterpret_cast<const char*>(ptr), byteCount, offset);
    }
    template <typename It>
    inline void setData(It start, It end) {
        setData(start, end, 0);
    }
    virtual void setData(const char* bytes, size_t byteCount, size_t offset) = 0;
    virtual void setData(std::istream& stream, size_t offset) = 0;
    size_t size() const { return bufferSize; }

   protected:
    size_t bufferSize;
    virtual ~Buffer() = default;
};

struct BufferRegion {
    Buffer* buffer;
    size_t byteOffset;
    size_t byteSize;
};

class Image : public Resource {
   public:
    int width() const { return imgWidth; }
    int height() const { return imgHeight; }
    int depth() const { return imgDepth; }

   protected:
    int imgWidth;
    int imgHeight;
    int imgDepth;
    virtual ~Image() = default;
};

class Semaphore : public Resource {
   public:
    virtual void signal(uint64_t value) = 0;
    virtual uint64_t value() const = 0;

    inline void wait(uint64_t value) {
        Semaphore* self = this;
        wait(&self, &value, 1, false, UINT64_MAX);
    }
    template <typename It>
    inline static void wait(It first, It last, uint64_t value) {
        std::vector<Semaphore*> list(first, last);
        std::vector<uint64_t > values(value, list.size());
        wait(list.data(), values.data(), list.size(), false, UINT64_MAX);
    }
    template<typename It>
    inline static void waitAny(It first, It last, uint64_t value) {
        std::vector<Semaphore*> list(first, last);
        std::vector<uint64_t> values(value, list.size());
        wait(list.data(), values.data(), list.size(), true, UINT64_MAX);
    }

   private:
    static bool wait(Semaphore** semaphores, uint64_t* values, size_t count,
                     bool wait_any, uint64_t timeout_ns);
    friend class SemaphoreScope;
};

class DrawContext;

class DescriptorSet : public Resource {
   public:
    template <typename TUniform>
    void setUniform(DrawContext* dc, binding_t binding, const TUniform& uniform) {
        setUniform(dc, binding,
                   reinterpret_cast<const char*>(&uniform),
                   sizeof(TUniform));
    }
    virtual void setUniform(DrawContext* dc, binding_t binding,
                            const char* data, size_t byteCount) = 0;
    virtual void setUniform(DrawContext* dc, binding_t binding,
                            std::istream& stream) = 0;
    virtual void setPerFrameData(DrawContext* dc, binding_t binding,
                                 const char* data, size_t byteCount) = 0;
    template <typename Element>
    inline Element* getPerFrameDataPointer(DrawContext* dc, binding_t binding) {
        return reinterpret_cast<Element*>(getPerFrameDataPointer(dc, binding));
    }
    virtual char* getPerFrameDataPointer(DrawContext* dc, binding_t binding) = 0;
    virtual void setOffset(dynamic_binding_t binding, int offset) = 0;

   protected:
    virtual ~DescriptorSet() = default;
};

enum PipelineAttachmentType {
    colorAttachment = 2,
    depthAttachment = 3,
};

class DescriptorSetBuilder {
   public:
    virtual ~DescriptorSetBuilder() = default;
    template <typename TUniform>
    inline binding_t addUniform() {
        return addUniform(sizeof(TUniform));
    }
    virtual binding_t addUniform(size_t size) = 0;
    virtual binding_t addUniform(Buffer* buffer, size_t byteCount, size_t offset) = 0;
    inline binding_t addUniform(BufferRegion region) {
        return addUniform(region.buffer, region.byteSize, region.byteOffset);
    }
    inline binding_t addUniform(Buffer* buffer) {
        return addUniform(buffer, buffer->size(), 0);
    }   
    template <typename TElement>
    inline binding_t addData(class ResourceGroup* rg, const TElement* data, size_t count) {
        return addData(rg, reinterpret_cast<const char*>(data), count * sizeof(TElement));
    }
    inline binding_t addData(class ResourceGroup* rg, const char* data, size_t byteCount);
    template <typename TElement>
    inline binding_t addData(Buffer* buffer, int elementCount, size_t offset) {
        return addData(buffer, sizeof(TElement) * elementCount, offset);
    }
    virtual binding_t addData(Buffer* buffer, size_t byteCount, size_t offset) = 0;
    template <typename MultiframeBuffer>
    inline dynamic_binding_t addData(MultiframeBuffer& buffer) {
        Buffer* innerBuf = buffer.storage();
        return addDynamicBuffer(innerBuf, innerBuf->size());
    }
    virtual binding_t addPerFrameData(size_t byteCount, BufferMapping memory = sharedMemory) = 0;
    virtual dynamic_binding_t addDynamicBuffer(Buffer* buffer, size_t byteCount) = 0;
    virtual binding_t addTexture(Image* image) = 0;
    virtual binding_t addTextureArray(const std::vector<Image*>& images) = 0;
    template<typename Iterator>
    inline binding_t addTextureArray(Iterator begin, Iterator end) {
        std::vector<Image*> images(begin, end);
        return addTextureArray(images);
    }
    virtual binding_t addInputAttachment(PipelineAttachmentType type) = 0;
    virtual void addDisposalCallback(
        std::function<void(DescriptorSet*)> onDispose) = 0;
    virtual DescriptorSet* create() = 0;
};

class PipelineBuilder {
   public:
    virtual ~PipelineBuilder() = default;
    virtual void vertexShader(const Shader& shader) = 0;
    virtual binding_t addVertexBinding(int stride, int numAttributes,
                                       const VertexAttribute* attributes) = 0;
    inline binding_t addVertexBinding(int loc, DType dtype, int numAttributes, const int* elementCounts) {
        VertexAttribute attrs[numAttributes];
        int ofs = 0;
        for (int i = 0; i < numAttributes; ++ i) {
            attrs[i].location = loc;
            attrs[i].byteOffset = ofs;
            attrs[i].elementCount = elementCounts[i];
            attrs[i].dtype = dtype;
            ofs += elementCounts[i] * dtype_size(dtype);
            ++loc;
        }
        return addVertexBinding(ofs, numAttributes, attrs);
    }
    inline binding_t addVertexBinding(
        int stride, std::initializer_list<VertexAttribute> attributes) {
        return addVertexBinding(stride, std::size(attributes),
                                std::data(attributes));
    }
    inline binding_t addVertexBinding(int loc, DType dtype,
                                      std::initializer_list<int> sizes) {
        return addVertexBinding(loc, dtype, sizes.size(), sizes.begin());
    }
    virtual void fragmentShader(const Shader& shader) = 0;
    virtual set_t addDescriptorSet(const DescriptorSet* descriptorSet) = 0;
    virtual offset_t addPushConstants(size_t size) = 0;
    template<typename T> offset_t addPushConstants() { return addPushConstants(sizeof(T)); }
    virtual void depthTest(bool enabled) = 0;
    virtual void backfaceCull(bool enabled, bool clockwise=false) = 0;
    virtual void colorBlend(
        BlendOp colorOp=BlendOp::add, 
        BlendFactor colorSrcFactor=BlendFactor::sourceAlpha, 
        BlendFactor colorDstFactor=BlendFactor::oneMinusSourceAlpha,
        BlendOp alphaOp=BlendOp::add,
        BlendFactor alphaSrcFactor=BlendFactor::one,
        BlendFactor alphaDstFactor=BlendFactor::zero) = 0;
    virtual void topology(PrimitiveTopology topology) = 0;
    virtual void addDisposalCallback(
        std::function<void(Pipeline*)> onDispose) = 0;

    virtual Pipeline* attach(Subpass* subpass) = 0;
    virtual Pipeline* attach(RenderPass* renderPass) = 0;
    virtual Pipeline* attach(Window* window) = 0;

    void vertexShader(std::string_view shader) {
        vertexShader(Shader::compile(shader, ShaderType::vertexShader));
    }

    void fragmentShader(std::string_view shader) {
        fragmentShader(Shader::compile(shader, ShaderType::fragmentShader));
    }
};

class ResourceGroup {
   public:
    template <typename TUniform>
    class UniformBinding {
        friend class ResourceGroup;
        ResourceGroup* group;
        binding_t binding;
        UniformBinding(ResourceGroup* group, binding_t binding) : group(group), binding(binding) { }
    };
    virtual ~ResourceGroup() = default;
    virtual const ResourceGroup* parent() const = 0;
    virtual std::unique_ptr<ResourceGroup> addResourceGroup() = 0;
    virtual std::unique_ptr<PipelineBuilder> addPipeline() = 0;
    virtual std::unique_ptr<DescriptorSetBuilder> addDescriptorSet() = 0;
    virtual RenderPass* addRenderPass(int multisampleLevel = 0) = 0;
    virtual Buffer* allocateBuffer(size_t size, BufferMapping memory = deviceMemory) = 0;
    virtual Image* loadImage(std::istream& stream) = 0;
    virtual Image* loadImage(const char* data, size_t size) = 0;
    Image* HOTFISH_PUBLIC loadImageFromFile(std::string_view filename);
    virtual Semaphore* createSemaphore(uint64_t initialValue = 0) = 0;
    virtual Window* window() = 0;
};

inline binding_t DescriptorSetBuilder::addData(
    ResourceGroup* rg, const char* data, size_t byteCount) {
    Buffer* buf = nullptr;
    if (byteCount != 0) { 
        buf = rg->allocateBuffer(byteCount);
        buf->setData(data, byteCount, 0);
    }
    return addData(buf, byteCount, 0);
}

class DrawContext {
   public:
    virtual void renderPass(RenderPass* renderPass) = 0;
    virtual void pipeline(Pipeline* pipeline) = 0;
    virtual void descriptorSet(set_t set, DescriptorSet* descriptorSet) = 0;
    virtual void vertexBuffer(binding_t binding, Buffer* buffer, size_t offset) = 0;
    virtual void vertexBuffers(binding_t binding, const BufferRegion* buffers, size_t count) = 0;
    inline void vertexBuffer(binding_t binding, Buffer* buffer) { vertexBuffer(binding, buffer, 0); }
    inline void vertexBuffer(Buffer* buffer) { vertexBuffer(0, buffer, 0); }
    inline void vertexBuffer(BufferRegion region) {
        vertexBuffer(0, region.buffer, region.byteOffset);
    }
    virtual void indexBuffer(Buffer* buffer, size_t offset, DType dtype=uint32) = 0;
    inline void indexBuffer(Buffer* buffer) { indexBuffer(buffer, 0); }
    inline void indexBuffer(BufferRegion region, DType dtype=uint32) {
        indexBuffer(region.buffer, region.byteOffset, dtype);
    }
    virtual void pushConstants(const char* data, size_t size, size_t offset) = 0;
    template<typename T> inline void pushConstants(const T& data, size_t offset = 0) {
        pushConstants(reinterpret_cast<const char*>(&data), sizeof(T), offset);
    }
    virtual void primitiveTopology(PrimitiveTopology topology) = 0;
    virtual void drawVertices(int vertexCount) = 0;
    virtual void drawIndices(int indexCount) = 0;
    virtual void present() = 0;
    virtual void wait(Semaphore* semaphore, uint64_t value) = 0;
    virtual void signal(Semaphore* semaphore, uint64_t value) = 0;
    template <typename TUniform>
    void setUniform(DescriptorSet* ds, binding_t binding,
                    const TUniform& uniform) {
        ds->setUniform(this, binding, reinterpret_cast<const char*>(&uniform),
                      sizeof(TUniform));
    }
    inline void setPerFrameData(DescriptorSet* ds, binding_t binding,
                         const char* data, size_t byteLength) {
        ds->setPerFrameData(this, binding, data, byteLength);
    }

   protected:
    virtual ~DrawContext() {}
};

typedef void* cuda_mapped_semaphore_t;
typedef void* cuda_stream_t;

class CudaDevice {
   public:
    virtual int deviceIndex() const = 0;
    bool valid() const { return deviceIndex() >= 0; }
    virtual std::pair<int, int> computeCapability() const = 0;
    virtual void* mapBuffer(Buffer* buffer) = 0;
    template<typename DynamicBuffer>
    inline void* mapBuffer(DynamicBuffer& buffer) {
        return mapBuffer(buffer.storage());
    }
    virtual cuda_mapped_semaphore_t mapSemaphore(Semaphore* semaphore) = 0;
    void queueSignal(Semaphore* semaphore, uint64_t value, cuda_stream_t stream = 0) {
        auto cudaSem = mapSemaphore(semaphore);
        queueSignal(stream, &cudaSem, &value, 1);
    }
    void queueWait(Semaphore* semaphore, uint64_t value, cuda_stream_t stream = 0) {
        auto cudaSem = mapSemaphore(semaphore);
        queueWait(stream, &cudaSem, &value, 1);
    }
    void queueSignal(cuda_mapped_semaphore_t semaphore, uint64_t value, cuda_stream_t stream = 0) {
        queueSignal(stream, &semaphore, &value, 1);
    }
    void queueWait(cuda_mapped_semaphore_t semaphore, uint64_t value, cuda_stream_t stream = 0) {
        queueWait(stream, &semaphore, &value, 1);
    }
    template <typename TIter>
    void queueSignal(TIter begin, TIter end, uint64_t value, cuda_stream_t stream = 0) {
        std::vector<cuda_mapped_semaphore_t> arr(begin, end);
        std::vector<uint64_t> values(value, arr.size());
        queueSignal(stream, arr.data(), values.data(), arr.size());
    }
    template <typename TIter>
    void queueWait(TIter begin, TIter end, uint64_t value, cuda_stream_t stream = 0) {
        std::vector<cuda_mapped_semaphore_t> arr(begin, end);
        std::vector<uint64_t> values(value, arr.size());
        queueWait(stream, arr.data(), values.data(), arr.size());
    }
    template<typename It>
    void queueSignal(It begin, It end, cuda_stream_t stream = 0) {
        std::vector<cuda_mapped_semaphore_t> arr;
        std::vector<uint64_t> values;
        int i = 0;
        for (It it = begin; it != end; ++it) {
            arr[i] = it->signalSemaphore;
            values[i] = it->signalValue;
        }
        queueSignal(stream, arr.data(), values.data(), arr.size());
    }
    template <typename It>
    void queueWait(It begin, It end, cuda_stream_t stream = 0) {
        std::vector<cuda_mapped_semaphore_t> arr;
        std::vector<uint64_t> values;
        int i = 0;
        for (It it = begin; it != end; ++it) {
            arr[i] = it->waitSemaphore;
            values[i] = it->waitValue;
        }
        queueSignal(stream, arr.data(), values.data(), arr.size());
    }
    virtual void deviceSynchronize() = 0;

   protected:
    virtual ~CudaDevice() {}
    virtual void queueSignal(cuda_stream_t stream,
                             cuda_mapped_semaphore_t* semaphores,
                             uint64_t* values, size_t count) = 0;
    virtual void queueWait(cuda_stream_t stream,
                           cuda_mapped_semaphore_t* semaphores,
                           uint64_t* values, size_t count) = 0;
};

enum WindowCreateFlags {
    defaultWindowStyle = 0x00,
    fullscreenWindow = 0x01,
    unscaledDPI = 0x02,
    validationEnabled = 0x100,
};

inline WindowCreateFlags operator | (WindowCreateFlags a, WindowCreateFlags b) {
    return static_cast<WindowCreateFlags>(static_cast<int>(a) | static_cast<int>(b));
}
inline WindowCreateFlags operator & (WindowCreateFlags a, WindowCreateFlags b) {
    return static_cast<WindowCreateFlags>(static_cast<int>(a) & static_cast<int>(b));
}

struct Size2D {
    int width;
    int height;

    inline bool operator == (const Size2D& other) {
        return width == other.width && height == other.height;
    }
    inline bool operator != (const Size2D& other) { return !(*this == other); }
};

struct WindowCoordinate {
    double x;
    double y;
    static constexpr double epsilon = 0.0001;

    inline bool operator ==(const WindowCoordinate& other) const {
        double dx = x - other.x;
        double dy = y - other.y;
        return dx*dx + dy*dy < epsilon;
    }
    inline bool operator !=(const WindowCoordinate& other) const {
        return !(*this == other);
    }
};

enum CursorMode {
    normalCursor = 0x00034001,
    hiddenCursor = 0x00034002,
    lockedCursor = 0x00034003,
};

class MouseButtonState {
   public:
    enum Value {
        LEFT_PRESSED = 0x01,
        RIGHT_PRESSED = 0x02,
        MIDDLE_PRESSED = 0x04
    };

    MouseButtonState() = default;
    constexpr MouseButtonState(Value value) : value(value) { }
    constexpr operator Value() const { return value; }
    explicit operator bool() const = delete;
    
    constexpr bool leftPressed() const { return (value & LEFT_PRESSED) != 0; }
    constexpr bool rightPressed() const { return (value & RIGHT_PRESSED) != 0; }
    constexpr bool middlePressed() const { return (value & MIDDLE_PRESSED) != 0; }

    MouseButtonState& operator |= (const MouseButtonState& flagToSet) {
        value = static_cast<Value>(static_cast<int>(value) | static_cast<int>(flagToSet.value));
        return *this;
    }

   private:
    Value value;
};

class Window : public ResourceGroup {
   public:
    virtual ~Window() = default;
    virtual bool shouldClose() = 0;
    virtual void pollEvents() = 0;
    virtual void close() = 0;
    virtual void waitIdle() = 0;
    virtual DrawContext* drawContext() = 0;
    virtual int maxMultisampleLevel() = 0;
    virtual Size2D windowSize() = 0;
    virtual CudaDevice* cudaDevice() = 0;
    virtual bool rawMouseMotion(bool on = true) = 0;
    virtual CursorMode cursorMode() = 0;
    virtual CursorMode cursorMode(CursorMode mode) = 0;
    virtual WindowCoordinate mousePosition() = 0;
    virtual MouseButtonState mouseButtons() = 0;

    void mainLoop() {
        while (!shouldClose()) pollEvents();
    }

    static std::unique_ptr<Window> HOTFISH_PUBLIC create(
        WindowCreateFlags flags = defaultWindowStyle,
        std::string_view title = "Hotfish demo", int width = 800, int height = 600);
};

struct DrawScope {
    DrawScope(Window* window) : context(window->drawContext()) {}
    ~DrawScope() { context->present(); }
    DrawContext* operator->() { return context; }
    operator DrawContext* () { return context; }

   private:
    DrawContext* context;
};

template <int FramesPerSecond = 120>
class Timer {
   public:
    typedef uint64_t tick_t;
    typedef std::chrono::high_resolution_clock clock_t;
    typedef std::chrono::time_point<clock_t> time_point_t;
    typedef std::chrono::duration<uint64_t, std::ratio<1, FramesPerSecond>>
        interval_t;
    static constexpr int framesPerSecond = FramesPerSecond;

    Timer() { start = clock_t::now(); }

    tick_t operator()() const {
        interval_t elapsed =
            std::chrono::duration_cast<interval_t>(clock_t::now() - start);
        return elapsed.count();
    }

    template <typename FloatType = float>
    FloatType toSeconds() const {
        return (*this)() * 1.0f / FramesPerSecond;
    }

    template <typename FloatType = float>
    FloatType toSeconds(tick_t tick) const {
        return tick * 1.0f / FramesPerSecond;
    }

    template <typename FloatType>
    tick_t fromSeconds(FloatType seconds) const {
        return std::round(seconds * FramesPerSecond);
    }

    void reset() {
        start = clock_t::now();
    }

   private:
    time_point_t start;
};

}  // namespace hotfish

#endif  // INC_HOTFISH_HOTFISH_HPP