#ifndef INC_HOTFISH_SCENEGRAPH_HPP
#define INC_HOTFISH_SCENEGRAPH_HPP

#include <list>
#include <iterator>
#include <type_traits>
#include <hotfish/hotfish.hpp>

namespace hotfish {

#define HOTFISH_ACCEPTS_VISITORS(Namespace, ClassName) \
    void acceptImpl(hotfish::helpers::SceneNodeVisitorBase& visitor);

namespace helpers {

class SceneNodeVisitorBase;

template <typename T>
T* dict_set(std::map<std::string, T*>& dict, std::string_view name,
            T* newValue) {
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

template <typename T>
T* dict_get(const std::map<std::string, T*>& dict, std::string_view name) {
    auto it = dict.find(name.data());
    if (it == dict.end()) return nullptr;
    return it->second;
}
}  // namespace helpers

// oh bring us span already
template <typename Collection>
struct CollectionView {
    CollectionView(Collection& collection) : collection(collection) {}
    CollectionView(Collection& collection, int begin, int end)
        : collection(collection), m_begin(begin), m_end(end) {}
    typedef typename Collection::iterator iterator;
    typedef typename Collection::const_iterator const_iterator;

    iterator begin() {
        auto it = std::begin(collection);
        std::advance(it, m_begin);
        return it;
    }
    iterator end() {
        if (m_end > m_begin) {
            auto it = begin();
            std::advance(it, m_end - m_begin);
            return it;
        }
        return std::end(collection);
    }
    const_iterator cbegin() const {
        auto it = std::cbegin(collection);
        std::advance(it, m_begin);
        return it;
    }
    const_iterator cend() const { 
        if (m_end > m_begin) {
            auto it = cbegin();
            std::advance(it, m_end - m_begin);
            return it;
        }
        return std::cend(collection);
    }
    template <typename T>
    CollectionView& operator=(T) {
        return *this;
    }
    size_t size() const { return std::size(collection); }

   private:
    Collection& collection;
    int m_begin = 0;
    int m_end = -1;
};

template <typename T>
class ReadOnly {
   public:
    ReadOnly(const T& value) : m_value(value) {}
    inline operator T&() { return m_value; }
    inline operator const T&() const { return m_value; }
    template <typename X>
    inline const X& operator=(const X& rhs) {
        return rhs;
    }
    inline T operator->() { return m_value; }
    inline const T& operator->() const { return m_value; }

   private:
    T m_value;
};

class Scene;
class SceneNode;
typedef int resource_t;

class Drawable {
   public:
    ~Drawable();
    void draw(DrawContext* context);
   private:
    struct impl;
    std::unique_ptr<impl> pImpl;
    friend class RenderGraph;
    Drawable();
};

class RenderGraph {
   public:
    RenderGraph(ResourceGroup* resourceGroup, Scene* scene);
    ~RenderGraph();
    Drawable* drawable(SceneNode* node);

   private:
    struct impl;
    std::unique_ptr<impl> pImpl;
};

class SceneNode {
   public:
    std::string name;
    std::map<std::string, std::string> properties;
    ReadOnly<Scene*> scene;

    virtual ~SceneNode() = default;
    template <typename Visitor, typename... Args>
    void accept(Visitor& visitor, Args&& ... args);
    template <typename RetVal, typename Visitor, typename... Args>
    RetVal accept(Visitor& visitor, Args&& ... args);
    template <typename NodeType>
    NodeType* find(std::string_view name);
    inline SceneNode* find(std::string_view name) {
        return find<SceneNode>(name);
    }

   protected:
    SceneNode(Scene* scene) : scene(scene) {}
    virtual void acceptImpl(helpers::SceneNodeVisitorBase& visitor) = 0;
};

enum ResourceResolveMode {
    binary,
    text
};

typedef std::function<
    std::unique_ptr<std::istream> (std::string_view, ResourceResolveMode mode)
> resource_resolver_t;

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
            return static_cast<ConcreteNode*>(
                helpers::dict_get(container->rootNodes, name));
        }

       private:
        std::string name;
        Scene* container;
    };

    struct RootNodesView
        : public CollectionView<std::map<std::string, SceneNode*>> {
        RootNodesView(Scene* scene)
            : scene(scene), CollectionView(scene->rootNodes) {}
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
        template <typename T>
        class _Iterator {
            Scene& scene;
            resource_t index;

           public:
            using iterator_category = std::forward_iterator_tag;
            using value_type = T;
            using difference_type = std::ptrdiff_t;
            using pointer = T*;
            using reference = T&;
            explicit _Iterator(Scene& scene, resource_t index)
                : scene(scene), index(index) {}
            inline _Iterator& operator++() {
                ++index;
                return *this;
            }
            inline _Iterator& operator++(int) {
                auto retval = *this;
                ++(*this);
                return retval;
            }
            inline bool operator==(_Iterator other) const {
                return &scene == &other.scene && index == other.index;
            }
            inline bool operator!=(_Iterator other) const {
                return !(*this == other);
            }
            inline value_type operator*() const {
                return Resource(scene.m_resources[index].data(),
                                std::size(scene.m_resources[index]));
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

    Scene() : nodes(this), all(allNodes), resources(*this) {}
    inline ~Scene() {
        for (auto node : allNodes) delete node;
    }

    template <typename It>
    inline resource_t addResource(It start, It end) {
        resource_t resourceIdx = std::size(m_resources);
        auto n = std::distance(start, end);
        size_t byteCount =
            sizeof(typename std::iterator_traits<It>::value_type) * n;
        auto ptr = future::to_address(start);
        auto ptrEnd = ptr + n;
        auto base = reinterpret_cast<const char*>(ptr);
        auto charEnd = reinterpret_cast<const char*>(ptrEnd);
        if (charEnd - base != byteCount)
            throw std::invalid_argument("Iterator is not contiguous");
        m_resources.push_back(std::vector<char>(base, base + byteCount));
        return resourceIdx;
    }

    template<typename T>
    inline resource_t addResource(std::istreambuf_iterator<T> start, std::istreambuf_iterator<T> end) {
        resource_t resourceIdx = std::size(m_resources);
        m_resources.push_back(std::vector<char>(start, end));
        return resourceIdx;
    }

    inline resource_t addResourceFromFile(std::string_view filename) {
        auto fileReader = fileResolver();
        auto data = fileReader(filename, binary);
        auto begin = std::istreambuf_iterator<char>(*data);
        auto end = std::istreambuf_iterator<char>();
        return addResource(begin, end);
    }

    inline void releaseResources() { m_resources.clear(); }

    template <typename Node, typename... Args>
    inline Node* add(Args&& ... args) {
        SceneNode* node = new Node(this, std::forward<Args>(args)...);
        allNodes.push_back(node);
        return static_cast<Node*>(node);
    }

    inline std::unique_ptr<RenderGraph> createRenderer(
        ResourceGroup* resourceGroup) {
        return std::make_unique<RenderGraph>(resourceGroup, this);
    }

    // TODO: tidy up resource handling. It's a mess.

    resource_resolver_t fileResolver(std::string_view path = "");
    SceneNode* HOTFISH_PUBLIC loadWavefrontObj(std::istream& stream);
    SceneNode* HOTFISH_PUBLIC loadWavefrontObj(std::string_view filename);
    SceneNode* HOTFISH_PUBLIC loadBlender(std::istream& stream);
    SceneNode* HOTFISH_PUBLIC loadBlender(std::string_view filename);
    SceneNode* HOTFISH_PUBLIC loadglTF(std::istream& stream, resource_resolver_t resolver);
    inline SceneNode* loadglTF(std::istream& stream) { return loadglTF(stream, fileResolver()); }
    inline SceneNode* loadglTF(std::string_view filename) {
        auto resolver = fileResolver();
        auto file = resolver(filename, text);
        return loadglTF(*file, resolver);
    }

   private:
    friend class SceneNode;
    std::vector<std::vector<char>> m_resources;
    std::map<std::string, SceneNode*> rootNodes;
    std::vector<SceneNode*> allNodes;
};

class ContainerBase : public SceneNode {
   public:
    using collection_type = CollectionView<std::vector<SceneNode*>>;
    
    collection_type children;

    size_t size() const { return m_children.size(); }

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
    collection_type childSpan(int begin, int end) {
        return collection_type(m_children, begin, end);
    }
};

/**
 * Containers are the 'classic' scene graph nodes, which contain any number of
 * child nodes drawn in sequence. Child nodes can modify the appearance of
 * subsequent nodes (siblings and their descendants). The container restores
 * the original state after all the child nodes are drawn. This means child
 * nodes cannot affect the state of their cousins or more distant relations.
 * 
 * Typically a container will contain a list of transforms or other state
 * mutators, followed by a list of drawables. For example:
 *
 * \code
 * auto texturedMesh = scene->add<Container>();
 * texturedMesh->add(texture);
 * texturedMesh->add(material);
 * texturedMesh->add(mesh);
 * // drawing `texturedMesh` will apply `texture` and `material` before
 * // drawing `mesh`.
 * \endcode
 * 
 * \see Apply, Parallel
 */
class Container : public ContainerBase {
   public:
    void add(SceneNode* child) { insertChild(m_children.size(), child); }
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
    Container(Scene* scene) : ContainerBase(scene) {}
    HOTFISH_ACCEPTS_VISITORS(hotfish, Container)
};

/**
 * Parallel containers draw their children in parallel, each with its own
 * state. Unlike classic scene graph `Container` nodes, children of a
 * `Parallel` collection do not have any effect on each other. The rendering
 * back-end may elect to draw the children in any order and/or simultaneously.
 * This makes parallel containers a poor choice when the order of drawing matters.
 * 
 * \see Apply, Container
 */
class Parallel : public ContainerBase {
   protected:
    friend class Scene;
    Parallel(Scene* scene) : ContainerBase(scene) {}
    HOTFISH_ACCEPTS_VISITORS(hotfish, Parallel)
};

/**
 * Apply containers are a hybrid of parallel and serial containers. The list
 * of children is divided into two sections: the state mutators, and the
 * drawing actions. All state mutators will be completed (in sequence) before
 * any of the drawing actions are performed. However, the drawing actions
 * will progress in parallel, without impacting each other's state. Conceptually,
 * each drawable gets an independent copy of the state to work with, and they
 * run on parallel threads.
 */
class Apply : public ContainerBase {
   public:
    Apply* set(SceneNode* state) {
        insertChild(stateCount++, state);
        return this;
    }
    template <typename Node>
    Apply* then(Node* next) {
        return this;
    }
    collection_type state() {
        return childSpan(0, stateCount);
    }
    collection_type actions() {
        return childSpan(stateCount, size());
    }

   protected:
    friend class Scene;
    int stateCount;
    Apply(Scene* scene) : ContainerBase(scene), stateCount(0) {}
    Apply(Scene* scene, SceneNode* transform, SceneNode* target) : ContainerBase(scene), stateCount(1) {
        insertChild(0, transform);
        insertChild(1, target);
    }
    HOTFISH_ACCEPTS_VISITORS(hotfish, Apply)
};

namespace helpers {
template <typename T>
static constexpr auto implements_double_index(int) -> std::enable_if_t<
    std::is_same_v<float&,
                   decltype(std::declval<decltype(std::declval<T>()[0])>()[0])>,
    bool> {
    return true;
}

template <typename T>
static constexpr bool implements_double_index(double) {
    return false;
}
};

template <typename T>
static constexpr bool implements_double_index() {
    return helpers::implements_double_index<T>(1);
}

namespace helpers {
template <typename T, typename Float = float, typename enable_t = void>
struct MaybeMatrixIterator {
    MaybeMatrixIterator(const T& arr) : arr(arr), k(0) {}
    Float operator*() const { return arr[k]; }
    MaybeMatrixIterator operator++(int) {
        MaybeMatrixIterator result(*this);
        ++k;
        return result;
    }
    const T& arr;
    int k;
};

template <typename T, typename Float>
struct MaybeMatrixIterator<
    T, Float, std::enable_if_t<hotfish::implements_double_index<T, Float>(1)>>
    final {
    MaybeMatrixIterator(const T& arr) : arr(arr), i(0), j(0) {}
    Float operator*() const { return arr[j][i]; }
    MaybeMatrixIterator operator++(int) {
        MaybeMatrixIterator result(*this);
        if (++i == 4) {
            i = 0;
            ++j;
        };
        return result;
    }
    const T& arr;
    int i, j;
};
}  // namespace helpers

/**
 * Transform nodes alter the current Model matrix with a general affine
 * transformation. For convenience, they can be constructed from and converted
 * to any objects that follow the GLSL conventions for mat4 objects (note that
 * this means data is in column- major order!)
 *
 * For example, using the GLM library (https://github.com/g-truc/glm):
 *
 * \code
 * glm::mat4 view = glm::lookAt(
 *     glm::vec3(0f,-10f,2f),   // camera is at (0, -10, 2)
 *     glm::vec3(0f, 0f, 0f),   // looking at the origin
 *     glm::vec3(0f, 0f, 1f));  // z+ is up
 * Transform* transformNode = scene->add<Transform>(view);
 * glm::mat4 viewCopy = transformNode->asGL<glm::mat4>();
 * \endcode
 */
class Transform : public SceneNode {
   public:
    float matrix[4][4];

    template <typename T>
    void set(const T& otherMatrix) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) matrix[i][j] = otherMatrix[i][j];
    }

    template <typename T>
    T get() {
        return T(matrix[0][0], matrix[0][1], matrix[0][2], matrix[0][3],
                 matrix[1][0], matrix[1][2], matrix[1][2], matrix[1][3],
                 matrix[2][0], matrix[2][2], matrix[2][2], matrix[2][3],
                 matrix[3][0], matrix[3][2], matrix[3][2], matrix[3][3]);
    }

    template<typename Matrix>
    void multiply(const Matrix& other) {
        for (int j = 0; j < 4; ++ j) {
            float i0 = other[0][0] * matrix[j][0] + other[1][0] * matrix[j][1] +
                       other[2][0] * matrix[j][2] + other[3][0] * matrix[j][3];
            float i1 = other[0][1] * matrix[j][0] + other[1][1] * matrix[j][1] +
                       other[2][1] * matrix[j][2] + other[3][1] * matrix[j][3];
            float i2 = other[0][2] * matrix[j][0] + other[1][2] * matrix[j][1] +
                       other[2][2] * matrix[j][2] + other[3][2] * matrix[j][3];
            float i3 = other[0][3] * matrix[j][0] + other[1][3] * matrix[j][1] +
                       other[2][3] * matrix[j][2] + other[3][3] * matrix[j][3];
            matrix[j][0] = i0;
            matrix[j][1] = i1;
            matrix[j][2] = i2;
            matrix[j][3] = i3;
        }
    }

    template<typename GLM>
    GLM asGL() const {
        return GLM(
            matrix[0][0], matrix[0][1], matrix[0][2], matrix[0][3],
            matrix[1][0], matrix[1][1], matrix[1][2], matrix[1][3],
            matrix[2][0], matrix[2][1], matrix[2][2], matrix[2][3],
            matrix[3][0], matrix[3][1], matrix[3][2], matrix[3][3]
        );
    }

    void rotate(float x, float y, float z, float w) {
        float xx = x*x, yy = y*y, zz=z*z, ww=w*w;
        float s = 2/(xx + yy + zz + ww);
        float r[4][4] = {
            {1 - s*(yy + zz),   s*(x*y + z*w),   s*(x*z - y*w), 0},
            {  s*(x*y - z*w), 1 - s*(xx + zz),   s*(y*z - x*w), 0},
            {  s*(x*z + y*w),   s*(y*z - x*w), 1 - s*(xx + yy), 0},
            {        0      ,         0      ,         0      , 1},
        };
        multiply(r);
    }
    void translate(float x, float y, float z) {
        for (int j = 0; j < 4; ++ j) {
            matrix[j][0] += matrix[j][3] * x;
            matrix[j][1] += matrix[j][3] * y;
            matrix[j][2] += matrix[j][3] * z;
        }
    }
    void scale(float x, float y, float z) {
        for (int j = 0; j < 4; ++j) {
            matrix[j][0] *= x;
            matrix[j][1] *= y;
            matrix[j][2] *= z;
        }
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
    Transform(Scene* scene, float col0[4], float col1[4], float col2[4],
              float col3[4])
        : SceneNode(scene) {
        for (int i = 0; i < 4; ++i) {
            matrix[0][i] = col0[i];
            matrix[1][i] = col1[i];
            matrix[2][i] = col2[i];
            matrix[3][i] = col3[i];
        }
    }
    template<typename Array>
    Transform(Scene* scene, const Array& arr) : SceneNode(scene) {
        helpers::MaybeMatrixIterator it(arr);
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                matrix[j][i] = *it++;
    }
    Transform(Scene* scene, float m00, float m01, float m02, float m03,
              float m10, float m11, float m12, float m13, float m20, float m21,
              float m22, float m23, float m30, float m31, float m32, float m33)
        : SceneNode(scene) {
        matrix[0][0] = m00;
        matrix[0][1] = m01;
        matrix[0][2] = m02;
        matrix[0][3] = m03;
        matrix[1][0] = m10;
        matrix[1][1] = m11;
        matrix[1][2] = m12;
        matrix[1][3] = m13;
        matrix[2][0] = m20;
        matrix[2][1] = m21;
        matrix[2][2] = m22;
        matrix[2][3] = m23;
        matrix[3][0] = m30;
        matrix[3][1] = m31;
        matrix[3][2] = m32;
        matrix[3][3] = m33;
    }
    HOTFISH_ACCEPTS_VISITORS(hotfish, Transform)
};

class Texture : public SceneNode {
   public:
    resource_t imageResource;
    size_t offset;
    size_t size;

   protected:
    friend class Scene;
    Texture(Scene* scene, std::string_view filename) : SceneNode(scene) {
        imageResource = scene->addResourceFromFile(filename);
        offset = 0;
        size = scene->resources[imageResource].size;
    }
    Texture(Scene* scene, resource_t imageResource, size_t size, size_t offset = 0)
        : SceneNode(scene), imageResource(imageResource), size(size), offset(offset) {}

    HOTFISH_ACCEPTS_VISITORS(hotfish, Texture)
};

struct NamedVertexAttribute {
    VertexAttribute attribute;
    std::string name;
    operator VertexAttribute& () { return attribute; }
    operator const VertexAttribute& () const { return attribute; }
};

class Material : public SceneNode {
   public:
   protected:
    friend class Scene;
    Material(Scene* scene) : SceneNode(scene) {}

    HOTFISH_ACCEPTS_VISITORS(hotfish, Material)
};

constexpr auto VERTEX_POSITION = "POSITION";
constexpr auto VERTEX_NORMAL = "NORMAL";
constexpr auto VERTEX_TEXCOORD_0 = "TEXCOORD_0";

struct VertexBinding {
    resource_t resource;
    size_t stride;
    size_t byteOffset;
    size_t byteLength;
    std::vector<NamedVertexAttribute> attributes;
};

class Mesh : public SceneNode {
   public:
    std::vector<VertexBinding> vertexBindings;
    resource_t indexResource;
    size_t indexOffset;
    int indexCount;
    DType indexType;
    PrimitiveTopology topology;

    inline Scene::Resource getVertexResource(int bindingIndex) {
        return scene->resources[vertexBindings[bindingIndex].resource];
    }

    inline Scene::Resource getIndexResource() const {
        return scene->resources[indexResource];
    }

   protected:
    friend class Scene;
    Mesh(Scene* scene) : SceneNode(scene), topology(TRIANGLE_LIST) {}

    HOTFISH_ACCEPTS_VISITORS(hotfish, Mesh)
};

class Light : public SceneNode {
   protected:
    friend class Scene;
    Light(Scene* scene) : SceneNode(scene) {}

    HOTFISH_ACCEPTS_VISITORS(hotfish, Light)
};

namespace helpers {

#define HOTFISH_VISITS(Type)                                                    \
    void visit##Type() override {                                               \
        this->invoke = [](Visitor& visitor, SceneNode* node, Args&& ... args) { \
            return visitor.visit(static_cast<Type*>(node),                      \
                std::forward<Args>(args)...);                                   \
        };                                                                      \
    }

class SceneNodeVisitorBase {
   public:
    virtual void visitContainer() = 0;
    virtual void visitParallel() = 0;
    virtual void visitApply() = 0;
    virtual void visitTexture() = 0;
    virtual void visitTransform() = 0;
    virtual void visitMaterial() = 0;
    virtual void visitMesh() = 0;
    virtual void visitLight() = 0;
};

template <typename RetVal, typename Visitor, typename... Args>
class SceneNodeVisitor : public SceneNodeVisitorBase {
   public:
    HOTFISH_VISITS(Container)
    HOTFISH_VISITS(Parallel)
    HOTFISH_VISITS(Apply)
    HOTFISH_VISITS(Transform)
    HOTFISH_VISITS(Texture)
    HOTFISH_VISITS(Material)
    HOTFISH_VISITS(Mesh)
    HOTFISH_VISITS(Light)
    std::function<RetVal(Visitor&, SceneNode*, Args...)> invoke;
};

#undef HOTFISH_VISITS
} // namespace helpers
} // namespace hotfish

#define HOTFISH_ACCEPT_IMPL(Namespace, ClassName)          \
    inline void Namespace::ClassName::acceptImpl(          \
        hotfish::helpers::SceneNodeVisitorBase& visitor) { \
        visitor.visit##ClassName();                        \
    }

HOTFISH_ACCEPT_IMPL(hotfish, Container)
HOTFISH_ACCEPT_IMPL(hotfish, Parallel)
HOTFISH_ACCEPT_IMPL(hotfish, Apply)
HOTFISH_ACCEPT_IMPL(hotfish, Transform)
HOTFISH_ACCEPT_IMPL(hotfish, Texture)
HOTFISH_ACCEPT_IMPL(hotfish, Material)
HOTFISH_ACCEPT_IMPL(hotfish, Mesh)
HOTFISH_ACCEPT_IMPL(hotfish, Light)

namespace hotfish {

template <typename Visitor, typename... Args>
inline void SceneNode::accept(Visitor& visitor, Args&& ... args) {
    helpers::SceneNodeVisitor<void, Visitor, Args...> wrapper;
    acceptImpl(wrapper);
    wrapper.invoke(visitor, this, std::forward<Args>(args)...);
}
template <typename RetVal, typename Visitor, typename... Args>
inline RetVal SceneNode::accept(Visitor& visitor, Args&& ... args) {
    helpers::SceneNodeVisitor<RetVal, Visitor, Args...> wrapper;
    acceptImpl(wrapper);
    return wrapper.invoke(visitor, this, std::forward<Args>(args)...);
}

template <typename NodeType>
struct FindByName {
    FindByName() : found(nullptr) {}
    FindByName(SceneNode* node, std::string_view name) {
        found = node->accept<NodeType*>(*this, name);
    }
    operator NodeType* () { return found; }
    operator const NodeType* () const { return found; }
    NodeType* visit(SceneNode* node, const std::string_view& name) {
        if (name.compare(node->name) == 0) return dynamic_cast<NodeType*>(node);
        return nullptr;
    }
    NodeType* visit(ContainerBase* node, const std::string_view& name) {
        for (auto child : node->children) {
            auto result = child->accept<NodeType*>(*this, name);
            if (result != nullptr) return result;
        }
        return nullptr;
    }

    NodeType* found;
};

namespace helpers {
    template<typename NodeType>
    inline bool yieldContainer(ContainerBase* node, NodeType*& current) {
        return false;
    }
    inline bool yieldContainer(ContainerBase* node, ContainerBase*& current) {
        current = node;
        return true;
    }
}

template <typename NodeType>
class FindAll {
   public:
    template<typename DerefType, typename PointerType>
    struct Iterator {
        using iterator_category = std::forward_iterator_tag;
        using difference_type = std::ptrdiff_t;
        using value_type = NodeType*;
        using pointer = NodeType**;
        using reference = NodeType*&;

        Iterator(SceneNode* node) {
        }

        void visit(SceneNode*) {}
        void visit(ContainerBase* node) {
            collection.push_front(std::make_pair(node, node->children.begin()));
            if (helpers::yieldContainer(node, current))
                return;
            ++(*this);
        }

        void visit(NodeType* node) { 
            current = node;
        }

        DerefType operator *() const { return const_cast<DerefType>(current); }
        PointerType operator ->() { return current; }
        friend bool operator==(const Iterator& a, const Iterator& b) {
            return a.current == b.current && a.collection == b.collection;
        }
        friend bool operator!=(const Iterator& a, const Iterator& b) {
            return !(a == b);
        }
        Iterator& operator ++() {
            auto old = current;
            while (collection.size() > 0) {
                auto& col = collection.front();
                while (col.second != col.first->children.end()) {
                    (*col.second)->accept(*this);
                    ++col.second;
                    if (old != current)
                        return *this;
                }
                collection.pop_front();
            }
            current = nullptr;
            return *this;
        }
        Iterator operator ++(int) {
            iterator tmp = *this;
            ++(*this);
            return tmp;
        }

       private:
        NodeType* current;
        typedef CollectionView<std::vector<SceneNode*>>::iterator col_iter_t;
        std::list<std::pair<ContainerBase*, col_iter_t>> collection;
    };

    typedef Iterator<NodeType*&, NodeType**> iterator;
    typedef Iterator<const NodeType*&, const NodeType**> const_iterator;

    FindAll(SceneNode* node) : searchRoot(node) { }

    iterator begin() noexcept { return iterator(searchRoot); }
    iterator end() noexcept { return iterator(nullptr); }
    const_iterator begin() const noexcept { return const_iterator(searchRoot); }
    const_iterator end() const noexcept { return const_iterator(nullptr); }
    const_iterator cbegin() const noexcept { return const_iterator(searchRoot); }
    const_iterator cend() const noexcept { return const_iterator(nullptr); }

   private:
    SceneNode* searchRoot;
};

template<typename NodeType>
inline NodeType* SceneNode::find(std::string_view name) {
    return FindByName<NodeType>(this, name);
}

} // namespace hotfish

#undef HOTFISH_ACCEPT_IMPL

#endif // INC_HOTFISH_SCENEGRAPH_HPP
