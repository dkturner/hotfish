#ifndef __INC_HOTFISH_HPP__
#define __INC_HOTFISH_HPP__

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>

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

typedef enum { vertex, fragment, geometry, compute } ShaderType;

class Shader {
   public:
    Shader(const Shader& other) : array(other.array) {}
    Shader(const std::vector<uint32_t>& other) : array(other) {}
    Shader(const uint32_t* begin, const uint32_t* end) : array(begin, end) {}
    Shader(const std::istream& stream);
    static Shader fromFile(std::string_view filename);
    static Shader compile(std::string_view source, ShaderType type);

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
typedef uint32_t set_t;

enum DType {
    float32 = 0x02,
    float64 = 0x03,
    int32 = 0x12,
    int64 = 0x13,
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
    inline void setData(size_t offset, It start, It end) {
        auto n = std::distance(start, end);
        size_t byteCount = sizeof(typename std::iterator_traits<It>::value_type) * n;
        auto ptr = future::to_address(start);
        setData(offset, reinterpret_cast<const uint8_t*>(ptr), byteCount);
    }
    template <typename It>
    inline void setData(It start, It end) {
        setData(0, start, end);
    }
    virtual void setData(size_t offset, const uint8_t* bytes,
                         size_t byteCount) = 0;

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

class DrawContext;

class DescriptorSet : public Resource {
   public:
    template <typename TUniform>
    void setUniform(DrawContext* dc, binding_t binding, const TUniform& uniform) {
        setUniform(dc, binding, reinterpret_cast<const uint8_t*>(&uniform),
                   sizeof(TUniform));
    }
    virtual void setUniform(DrawContext* dc, binding_t binding,
                            const uint8_t* data, size_t byteCount) = 0;

   protected:
    virtual ~DescriptorSet() = default;
};

class DescriptorSetBuilder {
   public:
    template <typename TUniform>
    inline binding_t addUniform() {
        return addUniform(sizeof(TUniform));
    }
    virtual binding_t addUniform(size_t size) = 0;
    template <typename TElement>
    inline binding_t addData(Buffer* buffer, size_t offset, int elementCount) {
        return addData(buffer, offset, sizeof(TElement) * elementCount);
    }
    virtual binding_t addData(Buffer* buffer, size_t offset,
                                  size_t byteCount) = 0;
    virtual binding_t addTexture(Image* image) = 0;
    virtual DescriptorSet* create() = 0;
};

class PipelineBuilder {
   public:
    virtual ~PipelineBuilder() = default;
    virtual void vertexShader(const Shader& shader) = 0;
    virtual binding_t addVertexBinding(int stride, int numAttributes,
                                       const VertexAttribute* attributes) = 0;
    inline binding_t addVertexBinding(
        int stride, std::initializer_list<VertexAttribute> attributes) {
        return addVertexBinding(stride, std::size(attributes),
                                std::data(attributes));
    }
    inline binding_t addVertexBinding(DType dtype,
                                      std::initializer_list<int> sizes) {
        VertexAttribute attrs[std::size(sizes)];
        int loc = 0;
        int ofs = 0;
        for (int size : sizes) {
            attrs[loc].location = loc;
            attrs[loc].offset = ofs;
            attrs[loc].size = size;
            attrs[loc].dtype = dtype;
            ofs += size * dtype_size(dtype);
            ++loc;
        }
        return addVertexBinding(ofs, std::size(sizes), attrs);
    }
    virtual void fragmentShader(const Shader& shader) = 0;
    virtual set_t addDescriptorSet(const DescriptorSet* descriptorSet) = 0;
    virtual void depthTest(bool enabled) = 0;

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
    virtual std::unique_ptr<ResourceGroup> addResourceGroup() = 0;
    virtual std::unique_ptr<PipelineBuilder> addPipeline() = 0;
    virtual std::unique_ptr<DescriptorSetBuilder> addDescriptorSet() = 0;
    virtual RenderPass* addRenderPass(int multisampleLevel = 0) = 0;
    virtual Buffer* allocateBuffer(size_t size, bool shared = false) = 0;
    virtual Image* loadImage(std::istream& stream) = 0;
    Image* loadImage(std::string_view filename);
    virtual const ResourceGroup* parent() const = 0;
};

class DrawContext {
   public:
    virtual void renderPass(RenderPass* renderPass) = 0;
    virtual void pipeline(Pipeline* pipeline) = 0;
    virtual void descriptorSet(set_t set, DescriptorSet* descriptorSet) = 0;
    virtual void vertexBuffer(Buffer* buffer, size_t offset) = 0;
    inline void vertexBuffer(Buffer* buffer) { vertexBuffer(buffer, 0); }
    virtual void indexBuffer(Buffer* buffer, size_t offset) = 0;
    inline void indexBuffer(Buffer* buffer) { indexBuffer(buffer, 0); }
    virtual void drawVertices(int vertexCount) = 0;
    virtual void drawIndices(int indexCount) = 0;
    virtual void present() = 0;
    template <typename TUniform>
    void setUniform(DescriptorSet* ds, binding_t binding,
                    const TUniform& uniform) {
        ds->setUniform(this, binding, reinterpret_cast<const uint8_t*>(&uniform),
                      sizeof(TUniform));
    }
   protected:
    virtual ~DrawContext() {}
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
    virtual DrawContext* drawContext() = 0;
    virtual int maxMultisampleLevel() = 0;
    virtual Size2D windowSize() = 0;

    void mainLoop() {
        while (!shouldClose()) pollEvents();
    }

    static std::unique_ptr<Window> create(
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
    virtual void visitMesh() = 0;
    virtual void visitLight() = 0;
};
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

class Scene;
typedef int resource_t;

class SceneNode {
   public:
    struct Indexer {
        Indexer(SceneNode* container, const char* name)
            : container(container), name(name) {}

        inline operator SceneNode*() { return container->m_children.at(name); }
        inline SceneNode* operator = (SceneNode* replacement) {
            container->m_children[name] = replacement;
            return replacement;
        }

       private:
        std::string name;
        SceneNode* container;
    };
    CollectionView<std::map<std::string, SceneNode*>> children;
    CollectionView<std::vector<SceneNode*>> parents;

    virtual ~SceneNode() = default;
    template <typename Visitor, typename... Args>
    void accept(Visitor& visitor, Args... args);
    template <typename RetVal, typename Visitor, typename... Args>
    RetVal accept(Visitor& visitor, Args... args);
    inline Indexer operator [](std::string_view name) { return Indexer(this, name.data()); }
    inline SceneNode* operator [](std::string_view name) const { return m_children.at(name.data()); }

   protected:
    Scene* scene;
    std::map<std::string, SceneNode*> m_children;
    std::vector<SceneNode*> m_parents;

    SceneNode(Scene* scene)
        : scene(scene), children(m_children), parents(m_parents) {}
    virtual void acceptImpl(helpers::SceneNodeVisitorBase& visitor) = 0;
};

class Scene {
   public:
    struct Indexer {
        Indexer(Scene* container, const char* name)
            : container(container), name(name) {}

        inline operator SceneNode*() { return container->rootNodes.at(name); }
        inline SceneNode* operator=(SceneNode* replacement) {
            container->rootNodes[name] = replacement;
            return replacement;
        }
        template <typename ConcreteNode>
        ConcreteNode* as() {
            return static_cast<ConcreteNode*>(container->rootNodes.at(name));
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
        Resource(uint8_t* data, size_t size) : data(data), size(size) {}
        const uint8_t* data;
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
            inline bool operator ==(_Iterator other) const { return &scene = &other.scene && index == other.index; }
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

    Scene() : nodes(this), resources(*this) { }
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
        auto base = reinterpret_cast<const uint8_t*>(ptr);
        m_resources.push_back(std::vector<uint8_t>(base, base + byteCount));
        return resourceIdx;
    }

    inline void releaseResources() { m_resources.clear(); }

    template <typename Node, typename... Args>
    inline Node* add(Args... args) {
        SceneNode* node = new Node(this, args...);
        allNodes.push_back(node);
        return static_cast<Node*>(node);
    }

    static std::unique_ptr<Scene> loadObj(std::istream& stream);
    static std::unique_ptr<Scene> loadObj(std::string_view filename);

   private:
    friend class SceneNode;
    std::vector<std::vector<uint8_t>> m_resources;
    std::map<std::string, SceneNode*> rootNodes;
    std::vector<SceneNode*> allNodes;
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

}  // namespace hotfish

#endif