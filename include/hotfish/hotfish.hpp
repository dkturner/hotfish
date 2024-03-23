#ifndef __INC_HOTFISH_HPP__
#define __INC_HOTFISH_HPP__

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
#include <atomic>
#include <mutex>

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

class Resource {
   protected:
    virtual ~Resource() = default;
};

enum ShaderType { vertex, fragment, tesselation, geometry, compute };

class Shader {
   public:
    Shader(const Shader& other) : array(other.array) {}
    Shader(const std::vector<uint32_t>& other) : array(other) {}
    Shader(const uint32_t* begin, const uint32_t* end) : array(begin, end) {}
    HOTFISH_PUBLIC Shader(const std::istream& stream);
    static Shader HOTFISH_PUBLIC fromFile(std::string_view filename);
    static Shader HOTFISH_PUBLIC compile(std::string_view source, ShaderType type);

    std::size_t sizeBytes() const { return array.size() * sizeof(uint32_t); }

    const uint32_t* data() const { return array.data(); }

   private:
    std::vector<uint32_t> array;
};

class ShaderCompileError : std::exception {
   public:
    ShaderCompileError(const std::string& message) { this->message = message; }

    operator const char*() const { return this->message.data(); }

   private:
    std::string message;
};

class Subpass : public Resource {
   protected:
    virtual ~Subpass() = default;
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

class RenderPass : public Resource {
   public:
    virtual Subpass* addSubpass() = 0;
    virtual Subpass* getSubpass(int i) = 0;
    virtual int subpassCount() = 0;

   protected:
    virtual ~RenderPass() = default;
};

class Pipeline : public Resource {
   protected:
    virtual ~Pipeline() = default;
};

class Window;

typedef uint32_t binding_t;
typedef uint32_t dynamic_binding_t;
typedef uint32_t set_t;
typedef int32_t offset_t;

enum BlendOp {
    OP_ADD = 0,
    OP_SUBTRACT = 1,
    OP_REVERSE_SUBTRACT = 2,
    OP_MIN = 3,
    OP_MAX = 4,
};

enum BlendFactor {
    BF_ZERO = 0,
    BF_ONE = 1,
    BF_SRC_COLOR = 2,
    BF_ONE_MINUS_SRC_COLOR = 3,
    BF_DST_COLOR = 4,
    BF_ONE_MINUS_DST_COLOR = 5,
    BF_SRC_ALPHA = 6,
    BF_ONE_MINUS_SRC_ALPHA = 7,
    BF_DST_ALPHA = 8,
    BF_ONE_MINUS_DST_ALPHA = 9,
    BF_CONSTANT_COLOR = 10,
    BF_ONE_MINUS_CONSTANT_COLOR = 11,
    BF_CONSTANT_ALPHA = 12,
    BF_ONE_MINUS_CONSTANT_ALPHA = 13,
    BF_SRC_ALPHA_SATURATE = 14,
    BF_SRC1_COLOR = 15,
    BF_ONE_MINUS_SRC1_COLOR = 16,
    BF_SRC1_ALPHA = 17,
    BF_ONE_MINUS_SRC1_ALPHA = 18,
};

enum DType {
    float32 = 0x02,
    float64 = 0x03,
    int32 = 0x12,
    int64 = 0x13,
};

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

inline size_t dtype_size(DType dtype) {
    return 1 << (dtype & 3);
}

struct VertexAttribute {
    int location;
    int offset;
    int size;
    DType dtype;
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

class ResourceGroup;

class TripleBuffer {
   public:
    struct Region {
        size_t offset;
        Semaphore* semaphore;
        uint64_t value;
    };

    TripleBuffer(ResourceGroup* rg, size_t size);

    inline operator Buffer*() { return buffer; }

    Region* next() {
        std::lock_guard g(lock);
        if (++index == 3)
            index = 0;
        return &regions[index];
    }

   private:
    Buffer* buffer;
    size_t pageSize;
    std::vector<Region> regions;
    std::mutex lock;
    std::atomic<int> index;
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
    virtual void setOffset(dynamic_binding_t binding, int offset) = 0;

   protected:
    virtual ~DescriptorSet() = default;
};

class DescriptorSetBuilder {
   public:
    virtual ~DescriptorSetBuilder() = default;
    template <typename TUniform>
    inline binding_t addUniform() {
        return addUniform(sizeof(TUniform));
    }
    virtual binding_t addUniform(size_t size) = 0;
    template <typename TElement>
    inline binding_t addData(Buffer* buffer, int elementCount, size_t offset) {
        return addData(buffer, sizeof(TElement) * elementCount, offset);
    }
    virtual binding_t addData(Buffer* buffer, size_t byteCount, size_t offset) = 0;
    inline dynamic_binding_t addData(TripleBuffer& buffer) {
        Buffer* innerBuf = buffer;
        return addDynamicBuffer(innerBuf, innerBuf->size());
    }
    virtual dynamic_binding_t addDynamicBuffer(Buffer* buffer, size_t byteCount) = 0;
    virtual binding_t addTexture(Image* image) = 0;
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
    inline binding_t addVertexBinding(DType dtype, int numAttributes, const int* sizes) {
        VertexAttribute attrs[numAttributes];
        int loc = 0;
        int ofs = 0;
        for (int i = 0; i < numAttributes; ++ i) {
            attrs[loc].location = loc;
            attrs[loc].offset = ofs;
            attrs[loc].size = sizes[i];
            attrs[loc].dtype = dtype;
            ofs += sizes[i] * dtype_size(dtype);
            ++loc;
        }
        return addVertexBinding(ofs, numAttributes, attrs);
    }
    inline binding_t addVertexBinding(
        int stride, std::initializer_list<VertexAttribute> attributes) {
        return addVertexBinding(stride, std::size(attributes),
                                std::data(attributes));
    }
    inline binding_t addVertexBinding(DType dtype,
                                      std::initializer_list<int> sizes) {
        return addVertexBinding(dtype, sizes.size(), sizes.begin());
    }
    virtual void fragmentShader(const Shader& shader) = 0;
    virtual set_t addDescriptorSet(const DescriptorSet* descriptorSet) = 0;
    virtual offset_t addPushConstants(size_t size) = 0;
    template<typename T> offset_t addPushConstants() { return addPushConstants(sizeof(T)); }
    virtual void depthTest(bool enabled) = 0;
    virtual void backfaceCull(bool enabled, bool clockwise=false) = 0;
    virtual void colorBlend(
        BlendOp colorOp=OP_ADD, 
        BlendFactor colorSrcFactor=BF_SRC_ALPHA, 
        BlendFactor colorDstFactor=BF_ONE_MINUS_SRC_ALPHA,
        BlendOp alphaOp=OP_ADD,
        BlendFactor alphaSrcFactor=BF_ONE,
        BlendFactor alphaDstFactor=BF_ZERO) = 0;
    virtual void addDisposalCallback(
        std::function<void(Pipeline*)> onDispose) = 0;

    virtual Pipeline* attach(Subpass* subpass) = 0;
    virtual Pipeline* attach(RenderPass* renderPass) = 0;
    virtual Pipeline* attach(Window* window) = 0;

    void vertexShader(std::string_view shader) {
        vertexShader(Shader::compile(shader, ShaderType::vertex));
    }

    void fragmentShader(std::string_view shader) {
        fragmentShader(Shader::compile(shader, ShaderType::fragment));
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
    virtual Buffer* allocateBuffer(size_t size, bool shared = false) = 0;
    virtual Image* loadImage(std::istream& stream) = 0;
    Image* HOTFISH_PUBLIC loadImage(std::string_view filename);
    virtual Semaphore* createSemaphore(uint64_t initialValue = 0) = 0;
};

inline TripleBuffer::TripleBuffer(ResourceGroup* rg, size_t size) {
    buffer = rg->allocateBuffer(3 * size);
    pageSize = size;
    for (int i = 0; i < 3; ++i) {
        regions.push_back(Region {
            .offset = pageSize * i,
            .semaphore = rg->createSemaphore(),
            .value = 0,
        });
    }
    index = -1;
}

class DrawContext {
   public:
    virtual void renderPass(RenderPass* renderPass) = 0;
    virtual void pipeline(Pipeline* pipeline) = 0;
    virtual void descriptorSet(set_t set, DescriptorSet* descriptorSet) = 0;
    virtual void vertexBuffer(Buffer* buffer, size_t offset) = 0;
    inline void vertexBuffer(Buffer* buffer) { vertexBuffer(buffer, 0); }
    virtual void indexBuffer(Buffer* buffer, size_t offset) = 0;
    inline void indexBuffer(Buffer* buffer) { indexBuffer(buffer, 0); }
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
    HOTFISH_WINDOW_DEFAULT = 0x00,
    HOTFISH_WINDOW_FULLSCREEN = 0x01,
    HOTFISH_WINDOW_SIZE_UNSCALED_DPI = 0x02,
    HOTFISH_WINDOW_ENABLE_VALIDATION = 0x100,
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

    void mainLoop() {
        while (!shouldClose()) pollEvents();
    }

    static std::unique_ptr<Window> HOTFISH_PUBLIC create(
        WindowCreateFlags flags = WindowCreateFlags::HOTFISH_WINDOW_DEFAULT,
        std::string_view title = "Hotfish demo", int width = 800, int height = 600);
};

struct DrawScope {
    DrawScope(Window* window) : context(window->drawContext()) {}
    ~DrawScope() { context->present(); }
    DrawContext* operator->() { return context; }

   private:
    DrawContext* context;
};

namespace helpers {

class SceneNodeVisitorBase {
   public:
    virtual void visitContainer() = 0;
    virtual void visitSequence() = 0;
    virtual void visitApply() = 0;
    virtual void visitTransform() = 0;
    virtual void visitMesh() = 0;
    virtual void visitLight() = 0;
};

template<typename T>
T* dict_set(std::map<std::string, T*>& dict, std::string_view name, T* newValue) {
    auto it = dict.find(name.data());
    if (it != dict.end()) {
        auto old = it->second;
        it->second = newValue;
        return old;
    } else {
        dict.emplace(name.data(), newValue);
        return nullptr;
    }
}

template<typename T>
T* dict_get(const std::map<std::string, T*>& dict, std::string_view name) {
    auto it = dict.find(name.data());
    if (it == dict.end())
        return nullptr;
    return it->second;
}
}  // namespace helpers

template<typename Collection>
struct CollectionView {
    CollectionView(Collection& collection) : collection(collection) { }
    typedef typename Collection::iterator iterator;
    typedef typename Collection::const_iterator const_iterator;

    iterator begin() { return std::begin(collection); }
    iterator end() { return std::end(collection); }
    const_iterator cbegin() const { return std::cbegin(collection); }
    const_iterator cend() const { return std::cend(collection); }
    template<typename T>
    CollectionView& operator =(T ignored) { return *this; }

   private:
    Collection& collection;
};

template<typename T>
class ReadOnly {
   public:
    ReadOnly(const T& value): m_value(value) {}
    inline operator T& () { return m_value; }
    inline operator const T& () const { return m_value; }
    template<typename X> inline const X& operator = (const X& rhs) { return rhs; }
    inline T operator ->() { return m_value; }
    inline const T& operator ->() const { return m_value; }

   private:
    T m_value;
};

class Scene;
typedef int resource_t;

class SceneNode {
   public:
    std::string name;
    std::map<std::string, std::string> properties;
    ReadOnly<Scene*> scene;

    virtual ~SceneNode() = default;
    template <typename Visitor, typename... Args>
    void accept(Visitor& visitor, Args... args);
    template <typename RetVal, typename Visitor, typename... Args>
    RetVal accept(Visitor& visitor, Args... args);
    template <typename NodeType>
    NodeType* find(std::string_view name);
    inline SceneNode* find(std::string_view name) {
        return find<SceneNode>(name);
    }

   protected:
    SceneNode(Scene* scene) : scene(scene) {}
    virtual void acceptImpl(helpers::SceneNodeVisitorBase& visitor) = 0;
};

class Scene {
   public:
    struct Indexer {
        Indexer(Scene* container, const char* name)
            : container(container), name(name) {}

        inline operator SceneNode*() { return container->rootNodes.at(name); }
        inline SceneNode* operator=(SceneNode* replacement) {
            helpers::dict_set(container->rootNodes, name, replacement);
            return replacement;
        }
        template <typename ConcreteNode>
        ConcreteNode* as() {
            return static_cast<ConcreteNode*>(helpers::dict_get(container->rootNodes, name));
        }

       private:
        std::string name;
        Scene* container;
    };

    struct RootNodesView : public CollectionView<std::map<std::string, SceneNode*>> {
        RootNodesView(Scene* scene) : scene(scene), CollectionView(scene->rootNodes) {}
        inline Indexer operator[](std::string_view name) {
            return Indexer(scene, name.data());
        }
        inline SceneNode* operator[](std::string_view name) const {
            return scene->rootNodes.at(name.data());
        }
       private:
        Scene* scene;
    };

    struct Resource {
        Resource(char* data, size_t size) : data(data), size(size) {}
        const char* data;
        const size_t size;
    };

    struct Resources {
        template<typename T> class _Iterator {
            Scene& scene;
            resource_t index;
           public:
            using iterator_category = std::forward_iterator_tag;
            using value_type = T;
            using difference_type = std::ptrdiff_t;
            using pointer = T*;
            using reference = T&;
            explicit _Iterator(Scene& scene, resource_t index) : scene(scene), index(index) {}
            inline _Iterator& operator ++() { ++index; return *this; }
            inline _Iterator& operator++(int) { auto retval = *this; ++(*this); return retval; }
            inline bool operator ==(_Iterator other) const { return &scene == &other.scene && index == other.index; }
            inline bool operator !=(_Iterator other) const { return !(*this == other); }
            inline value_type operator *() const { 
                return Resource(
                    scene.m_resources[index].data(),
                    std::size(scene.m_resources[index])
                );
            }
        };
        using iterator = _Iterator<Resource>;
        using const_iterator = _Iterator<const Resource>;
        Resources(Scene& scene) : scene(scene) {}
        Resource operator[](resource_t index) const {
            return Resource(scene.m_resources[index].data(),
                            std::size(scene.m_resources[index]));
        }

       private:
        Scene& scene;
    };

    const Resources resources;
    RootNodesView nodes;
    CollectionView<std::vector<SceneNode*>> all;

    Scene() : nodes(this), all(allNodes), resources(*this) { }
    inline ~Scene() {
        for (auto node : allNodes)
            delete node;
    }

    template <typename It>
    inline resource_t addResource(It start, It end) {
        resource_t resourceIdx = std::size(m_resources);
        auto n = std::distance(start, end);
        size_t byteCount =
            sizeof(typename std::iterator_traits<It>::value_type) * n;
        auto ptr = future::to_address(start);
        auto base = reinterpret_cast<const char*>(ptr);
        m_resources.push_back(std::vector<char>(base, base + byteCount));
        return resourceIdx;
    }

    inline void releaseResources() { m_resources.clear(); }

    template <typename Node, typename... Args>
    inline Node* add(Args... args) {
        SceneNode* node = new Node(this, args...);
        allNodes.push_back(node);
        return static_cast<Node*>(node);
    }

    SceneNode* HOTFISH_PUBLIC loadWavefrontObj(std::istream& stream);
    SceneNode* HOTFISH_PUBLIC loadWavefrontObj(std::string_view filename);
    SceneNode* HOTFISH_PUBLIC loadBlender(std::istream& stream);
    SceneNode* HOTFISH_PUBLIC loadBlender(std::string_view filename);

   private:
    friend class SceneNode;
    std::vector<std::vector<char>> m_resources;
    std::map<std::string, SceneNode*> rootNodes;
    std::vector<SceneNode*> allNodes;
};

class ContainerBase : public SceneNode {
   public:
    CollectionView<std::vector<SceneNode*>> children;

   protected:
    std::vector<SceneNode*> m_children;
    friend class Scene;
    ContainerBase(Scene* scene) : SceneNode(scene), children(m_children) {}
    virtual void insertChild(int index, SceneNode* child) {
        auto it = m_children.begin();
        std::advance(it, index);
        m_children.insert(it, child);
    }
    virtual void removeChild(int index) {
        auto it = m_children.begin();
        std::advance(it, index);
        m_children.erase(it);
    }
};

class Container : public ContainerBase {
   public:
    void add(SceneNode* child) {
        insertChild(m_children.size(), child);
    }
    void remove(SceneNode* child) {
        for (int i = 0; i < m_children.size();) {
            if (m_children[i] == child)
                removeChild(i);
            else
                ++i;
        }
    }

   protected:
    friend class Scene;
    Container(Scene* scene) : ContainerBase(scene) { }
    void acceptImpl(helpers::SceneNodeVisitorBase& visitor) {
        visitor.visitContainer();
    }
};

class Sequence : public ContainerBase {
   protected:
    friend class Scene;
    Sequence(Scene* scene) : ContainerBase(scene) {}
    void acceptImpl(helpers::SceneNodeVisitorBase& visitor) {
        visitor.visitSequence();
    }
};

class Apply : public ContainerBase {
   public:
    Apply* state(SceneNode* state) {
        if (hasState)
            removeChild(0);
        hasState = (state != nullptr);
        if (hasState)
            insertChild(0, state);
        return this;
    }
    SceneNode* state() {
        if (!hasState)
            return nullptr;
        return m_children[0];
    }
    template<typename Node>
    Node* then(Node* next) {
        if (hasState) {
            if (m_children.size() == 2)
                removeChild(1);
            if (next != nullptr)
                insertChild(1, next);
        } else {
            if (m_children.size() == 1)
                removeChild(0);
            if (next != nullptr)
                insertChild(0, next);
        }
        return next;
    }
    SceneNode* then() {
        if (hasState) {
            if (m_children.size() == 1)
                return nullptr;
            return m_children[1];
        } else {
            if (m_children.size() == 0)
                return nullptr;
            return m_children[0];
        }
    }

   protected:
    friend class Scene;
    bool hasState;
    Apply(Scene* scene) : ContainerBase(scene), hasState(false) {}
    void acceptImpl(helpers::SceneNodeVisitorBase& visitor) {
        visitor.visitApply();
    }
};

class Transform : public SceneNode {
   public:
    float matrix[4][4];

    template<typename T>
    void set(const T& otherMatrix) {
        for (int i = 0; i < 4; ++ i)
            for (int j = 0; j < 4; ++ j)
                matrix[i][j] = otherMatrix[i][j];
    }

    template<typename T>
    T get() {
        return T(matrix[0][0], matrix[0][1], matrix[0][2], matrix[0][3],
                 matrix[1][0], matrix[1][2], matrix[1][2], matrix[1][3],
                 matrix[2][0], matrix[2][2], matrix[2][2], matrix[2][3],
                 matrix[3][0], matrix[3][2], matrix[3][2], matrix[3][3]);
    }

   protected:
    friend class Scene;
    Transform(Scene* scene) : SceneNode(scene) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) matrix[i][j] = 0.0f;
        for (int i = 0; i < 4; ++i) matrix[i][i] = 1.0f;
    }
    Transform(Scene* scene, float data[4][4]) : SceneNode(scene) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) matrix[i][j] = data[i][j];
    }
    Transform(Scene* scene, float col0[4], float col1[4], float col2[4], float col3[4])
     : SceneNode(scene) {
        for (int i = 0; i < 4; ++i) {
            matrix[0][i] = col0[i];
            matrix[1][i] = col1[i];
            matrix[2][i] = col2[i];
            matrix[3][i] = col3[i];
        }
    }
    Transform(Scene* scene, float m00, float m01, float m02, float m03,
                            float m10, float m11, float m12, float m13,
                            float m20, float m21, float m22, float m23,
                            float m30, float m31, float m32, float m33)
     : SceneNode(scene) {
        matrix[0][0] = m00; matrix[0][1] = m01; matrix[0][2] = m02; matrix[0][3] = m03;
        matrix[1][0] = m10; matrix[1][1] = m11; matrix[1][2] = m12; matrix[1][3] = m13;
        matrix[2][0] = m20; matrix[2][1] = m21; matrix[2][2] = m22; matrix[2][3] = m23;
        matrix[3][0] = m30; matrix[3][1] = m31; matrix[3][2] = m32; matrix[3][3] = m33;
    }
    void acceptImpl(helpers::SceneNodeVisitorBase& visitor) {
        visitor.visitTransform();
    }
};

class Mesh : public SceneNode {
   public:
    resource_t vertexResource;
    resource_t indexResource;
    size_t stride;
    std::vector<VertexAttribute> vertexAttributes;
    inline Scene::Resource getVertexResource() const { return scene->resources[vertexResource]; }
    inline Scene::Resource getIndexResource() const { return scene->resources[indexResource]; }
    inline int vertexCount() const { return scene->resources[vertexResource].size / stride; }
    inline int indexCount() const { return scene->resources[indexResource].size / 4; }

   protected:
    friend class Scene;
    Mesh(Scene* scene) : SceneNode(scene) {}
    void acceptImpl(helpers::SceneNodeVisitorBase& visitor) {
        visitor.visitMesh();
    }
};

class Light : public SceneNode {
   protected:
    friend class Scene;
    Light(Scene* scene) : SceneNode(scene) {}
    void acceptImpl(helpers::SceneNodeVisitorBase& visitor) {
        visitor.visitLight();
    }
};

namespace helpers {
template <typename RetVal, typename Visitor, typename... Args>
class SceneNodeVisitor : public SceneNodeVisitorBase {
   public:
    void visitContainer() override {
        invoke = [](Visitor& visitor, SceneNode* node, Args... args) {
            return visitor.visit(static_cast<Container*>(node), args...);
        };
    }
    void visitSequence() override {
        invoke = [](Visitor& visitor, SceneNode* node, Args... args) {
            return visitor.visit(static_cast<Sequence*>(node), args...);
        };
    }
    void visitApply() override {
        invoke = [](Visitor& visitor, SceneNode* node, Args... args) {
            return visitor.visit(static_cast<Apply*>(node), args...);
        };
    }
    void visitTransform() override {
        invoke = [](Visitor& visitor, SceneNode* node, Args... args) {
            return visitor.visit(static_cast<Transform*>(node), args...);
        };
    }
    void visitMesh() override {
        invoke = [](Visitor& visitor, SceneNode* node, Args... args) {
            return visitor.visit(static_cast<Mesh*>(node), args...);
        };
    }
    void visitLight() override {
        invoke = [](Visitor& visitor, SceneNode* node, Args... args) {
            return visitor.visit(static_cast<Light*>(node), args...);
        };
    }
    std::function<RetVal(Visitor&, SceneNode*, Args...)> invoke;
};

template<typename NodeType>
struct Finder {
    NodeType* visit(SceneNode* node, const std::string_view& name) {
        if (name.compare(node->name) == 0)
            return dynamic_cast<NodeType*>(node);
        return nullptr;
    }
    NodeType* visit(ContainerBase* node, const std::string_view& name) {
        for (auto child: node->children) {
            auto result = child->accept<NodeType*>(*this, name);
            if (result != nullptr)
                return result;
        }
        return nullptr;
    }
};

}  // namespace helpers

template <typename Visitor, typename... Args>
inline void SceneNode::accept(Visitor& visitor, Args... args) {
    helpers::SceneNodeVisitor<void, Visitor, Args...> wrapper;
    acceptImpl(wrapper);
    wrapper.invoke(visitor, this, args...);
}
template <typename RetVal, typename Visitor, typename... Args>
inline RetVal SceneNode::accept(Visitor& visitor, Args... args) {
    helpers::SceneNodeVisitor<RetVal, Visitor, Args...> wrapper;
    acceptImpl(wrapper);
    return wrapper.invoke(visitor, this, args...);
}
template <typename NodeType>
inline NodeType* SceneNode::find(std::string_view name) {
    helpers::Finder<NodeType> visitor;
    return accept<NodeType*>(visitor, name);
}

}  // namespace hotfish

#endif