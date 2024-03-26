#ifndef INC_HOTFISH_SCENEGRAPH_HPP
#define INC_HOTFISH_SCENEGRAPH_HPP

#include <type_traits>
#include <hotfish/hotfish.hpp>

namespace hotfish {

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

template <typename Collection>
struct CollectionView {
    CollectionView(Collection& collection) : collection(collection) {}
    typedef typename Collection::iterator iterator;
    typedef typename Collection::const_iterator const_iterator;

    iterator begin() { return std::begin(collection); }
    iterator end() { return std::end(collection); }
    const_iterator cbegin() const { return std::cbegin(collection); }
    const_iterator cend() const { return std::cend(collection); }
    template <typename T>
    CollectionView& operator=(T ignored) {
        return *this;
    }

   private:
    Collection& collection;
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

    inline void releaseResources() { m_resources.clear(); }

    template <typename Node, typename... Args>
    inline Node* add(Args... args) {
        SceneNode* node = new Node(this, args...);
        allNodes.push_back(node);
        return static_cast<Node*>(node);
    }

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
        if (hasState) removeChild(0);
        hasState = (state != nullptr);
        if (hasState) insertChild(0, state);
        return this;
    }
    SceneNode* state() {
        if (!hasState) return nullptr;
        return m_children[0];
    }
    template <typename Node>
    Node* then(Node* next) {
        if (hasState) {
            if (m_children.size() == 2) removeChild(1);
            if (next != nullptr) insertChild(1, next);
        } else {
            if (m_children.size() == 1) removeChild(0);
            if (next != nullptr) insertChild(0, next);
        }
        return next;
    }
    SceneNode* then() {
        if (hasState) {
            if (m_children.size() == 1) return nullptr;
            return m_children[1];
        } else {
            if (m_children.size() == 0) return nullptr;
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

namespace detail {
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
    return detail::implements_double_index<T>(1);
}

namespace detail {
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
} // namespace detail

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
                       other[2][0] * matrix[j][0] + other[3][0] * matrix[j][0];
            float i1 = other[0][1] * matrix[j][0] + other[1][1] * matrix[j][1] +
                       other[2][1] * matrix[j][0] + other[3][1] * matrix[j][0];
            float i2 = other[0][2] * matrix[j][0] + other[1][2] * matrix[j][1] +
                       other[2][2] * matrix[j][0] + other[3][2] * matrix[j][0];
            float i3 = other[0][3] * matrix[j][0] + other[1][3] * matrix[j][1] +
                       other[2][3] * matrix[j][0] + other[3][3] * matrix[j][0];
            matrix[j][0] = i0;
            matrix[j][1] = i1;
            matrix[j][2] = i2;
            matrix[j][3] = i3;
        }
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
        detail::MaybeMatrixIterator it(arr);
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
    void acceptImpl(helpers::SceneNodeVisitorBase& visitor) {
        visitor.visitTransform();
    }
};

struct VertexBinding {
    resource_t resource;
    size_t stride;
    size_t offset;
    size_t length;
    std::vector<VertexAttribute> attributes;
    std::vector<std::string> attributeNames;
};

class Mesh : public SceneNode {
   public:
    std::vector<VertexBinding> vertexBindings;
    resource_t indexResource;
    PrimitiveTopology topology;

    inline Scene::Resource getVertexResource(int bindingIndex) {
        return scene->resources[vertexBindings[bindingIndex].resource];
    }

    inline Scene::Resource getIndexResource() const {
        return scene->resources[indexResource];
    }
    inline int indexCount() const {
        return scene->resources[indexResource].size / 4;
    }

   protected:
    friend class Scene;
    Mesh(Scene* scene) : SceneNode(scene), topology(TRIANGLE_LIST) {}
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

template <typename NodeType>
struct Finder {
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

} // namespace hotfish

#endif // INC_HOTFISH_SCENEGRAPH_HPP
