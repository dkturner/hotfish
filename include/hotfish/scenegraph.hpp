#ifndef INC_HOTFISH_SCENEGRAPH_HPP
#define INC_HOTFISH_SCENEGRAPH_HPP

#include <list>
#include <istream>
#include <iterator>
#include <type_traits>
#include <typeindex>
#include <hotfish/hotfish.hpp>

namespace hotfish {
namespace scene {

// These MinimalXXX structs are used as shims to ensure we don't depend too heavily on
// which matrix library is being used. As the name implies, they implement the minimal
// functionality we need from the vec and mat classes.
struct MinimalVec3 {
    MinimalVec3() : x(0), y(0), z(0) {}
    MinimalVec3(float x, float y, float z) : x(x), y(y), z(z) {}

    float operator [](int index) const {
        switch(index) {
            case 0: return x;
            case 1: return y;
            case 2: return z;
            default: throw std::out_of_range("index");
        }
    }

    float& operator [](int index) {
        switch(index) {
            case 0: return x;
            case 1: return y;
            case 2: return z;
            default: throw std::out_of_range("index");
        }
    }

    float x, y, z;
};

struct MinimalVec4 {
    MinimalVec4() : x(0), y(0), z(0), w(0) {}
    MinimalVec4(float x, float y, float z, float w) : x(x), y(y), z(z), w(w) {}

    float operator [](int index) const {
        switch(index) {
            case 0: return x;
            case 1: return y;
            case 2: return z;
            case 3: return w;
            default: throw std::out_of_range("index");
        }
    }

    float& operator [](int index) {
        switch(index) {
            case 0: return x;
            case 1: return y;
            case 2: return z;
            case 3: return w;
            default: throw std::out_of_range("index");
        }
    }

    float x, y, z, w;
};

struct MinimalMat4 {
    using vec4 = MinimalVec4;
    MinimalMat4() {}
    MinimalMat4(const vec4& col0, const vec4& col1, const vec4& col2, const vec4& col3) :
        cols { col0, col1, col2, col3 } {}
    MinimalMat4(float m00, float m01, float m02, float m03, float m10,
                float m11, float m12, float m13, float m20, float m21,
                float m22, float m23, float m30, float m31, float m32,
                float m33)
        : cols{vec4(m00, m01, m02, m03), vec4(m10, m11, m12, m13),
               vec4(m20, m21, m22, m23), vec4(m30, m31, m32, m33)} {}

    const vec4& operator[](int index) const {
        if (index < 4 && index >= 0) return cols[index];
        throw std::out_of_range("index");
    }
    vec4& operator[](int index) {
        if (index < 4 && index >= 0) return cols[index];
        throw std::out_of_range("index");
    }

private:
    MinimalVec4 cols[4];
};

template <typename Mat4>
inline Mat4 matmul(const Mat4& L, const Mat4& R) {
    return Mat4(
        L[0][0]*R[0][0]+L[1][0]*R[0][1]+L[2][0]*R[0][2]+L[3][0]*R[0][3],  //r1c1
        L[0][1]*R[0][0]+L[1][1]*R[0][1]+L[2][1]*R[0][2]+L[3][1]*R[0][3],  //r2c1
        L[0][2]*R[0][0]+L[1][2]*R[0][1]+L[2][2]*R[0][2]+L[3][2]*R[0][3],  //r3c1
        L[0][3]*R[0][0]+L[1][3]*R[0][1]+L[2][3]*R[0][2]+L[3][3]*R[0][3],  //r4c1
        L[0][0]*R[1][0]+L[1][0]*R[1][1]+L[2][0]*R[1][2]+L[3][0]*R[1][3],  //r1c2
        L[0][1]*R[1][0]+L[1][1]*R[1][1]+L[2][1]*R[1][2]+L[3][1]*R[1][3],  //r2c2
        L[0][2]*R[1][0]+L[1][2]*R[1][1]+L[2][2]*R[1][2]+L[3][2]*R[1][3],  //r3c2
        L[0][3]*R[1][0]+L[1][3]*R[1][1]+L[2][3]*R[1][2]+L[3][3]*R[1][3],  //r4c2
        L[0][0]*R[2][0]+L[1][0]*R[2][1]+L[2][0]*R[2][2]+L[3][0]*R[2][3],  //r1c3
        L[0][1]*R[2][0]+L[1][1]*R[2][1]+L[2][1]*R[2][2]+L[3][1]*R[2][3],  //r2c3
        L[0][2]*R[2][0]+L[1][2]*R[2][1]+L[2][2]*R[2][2]+L[3][2]*R[2][3],  //r3c3
        L[0][3]*R[2][0]+L[1][3]*R[2][1]+L[2][3]*R[2][2]+L[3][3]*R[2][3],  //r4c3
        L[0][0]*R[3][0]+L[1][0]*R[3][1]+L[2][0]*R[3][2]+L[3][0]*R[3][3],  //r1c4
        L[0][1]*R[3][0]+L[1][1]*R[3][1]+L[2][1]*R[3][2]+L[3][1]*R[3][3],  //r2c4
        L[0][2]*R[3][0]+L[1][2]*R[3][1]+L[2][2]*R[3][2]+L[3][2]*R[3][3],  //r3c4
        L[0][3]*R[3][0]+L[1][3]*R[3][1]+L[2][3]*R[3][2]+L[3][3]*R[3][3]   //r4c4
    );
}

template <typename Mat4>
inline Mat4 affineInverse(const Mat4& M) {
    Mat4 R {};
    for (int i = 0; i < 3; ++ i)
        for (int j = 0; j < 3; ++ j)
            R[j][i] = M[i][j];
    R[3][0] = -(R[0][0] * M[3][0] + R[1][0] * M[3][1] + R[2][0] * M[3][2]);
    R[3][1] = -(R[0][1] * M[3][0] + R[1][1] * M[3][1] + R[2][1] * M[3][2]);
    R[3][2] = -(R[0][2] * M[3][0] + R[1][2] * M[3][1] + R[2][2] * M[3][2]);
    R[3][3] = 1;
    return R;
}

// Builds a 4x4 rotation matrix of your choice from a quaternion. The
// quaternion need not be normalized.
template <typename Mat4>
inline Mat4 rotationFromQuaternion(float x, float y, float z, float w) {
    // Epsilon here seems large, but the difference between the errors
    // in the "normalized" vector and the original error would be less
    // than float32 precision below this threshold.
    constexpr float eps = 1/4096.0f;
    float xx = x*x, yy = y*y, zz = z*z, ww = w*w;
    float n2 = xx + yy + zz + ww;
    if(std::abs(n2 - 1) > eps) {
        float n = std::sqrt(n2);
        xx /= n2, yy /= n2, zz /= n2, ww /= n2;
        x /= n, y /= n, z /= n, w /= n;
    }
    const float s = 2;
    return Mat4(
        1 - s*(yy + zz), s*(x*y + z*w), s*(x*z - y*w), 0,
        s*(x*y - z*w), 1 - s*(xx + zz), s*(y*z + x*w), 0,
        s*(x*z + y*w), s*(y*z - x*w), 1 - s*(xx + yy), 0,
        0, 0, 0, 1
    );
}

// Builds a 4x4 rotation matrix of your choice from Lie algebra coordinates.
// The 3x3 rotation submatrix R is
//
//          (  0 -z  y )
//   R = exp{  z  0 -x }
//          ( -y  x  0 )
//
template <typename Mat4>
inline Mat4 rotationFromLieCoordinates(float x, float y, float z) {
    constexpr float eps = 1/4096.0f;
    float x2 = x*x, y2=y*y, z2=z*z;
    float s2 = x2 + y2 + z2;
    if (s2 < eps) return Mat4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    float s = std::sqrt(s2);
    float k = 1 / s2;
    float cos_s = std::cos(s), sin_s = std::sin(s);
    float ccos = 1 - cos_s;
    return Mat4(
        k*(x2 + cos_s*(y2 + z2)), k*(x*y*ccos + s*z*sin_s), k*(x*z*ccos - s*y*sin_s), 0,
        k*(x*y*ccos - s*z*sin_s), k*(y2 + cos_s*(x2 + z2)), k*(y*z*ccos + s*x*sin_s), 0,
        k*(x*z*ccos + s*y*sin_s), k*(y*z*ccos - s*x*sin_s), k*(z2 + cos_s*(x2 + y2)), 0,
        0, 0, 0, 1
    );
}

template <typename Vec3>
inline std::tuple<Vec3, float> quaternion(const Vec3& start, const Vec3& end, const Vec3& origin) {
    const float eps = 1e-7;
    float Ax = start[0] - origin[0];
    float Ay = start[1] - origin[1];
    float Az = start[2] - origin[2];
    float Hx = Ax + (end[0] - origin[0]);
    float Hy = Ay + (end[1] - origin[1]);
    float Hz = Az + (end[2] - origin[2]);
    float lenA = std::sqrt(Ax * Ax + Ay * Ay + Az * Az);
    if (std::abs(lenA) < eps) {
        // Start is at the origin, no amount of rotation will make the ends meet.
        return std::make_tuple(Vec3(0,0,0), 1);
    }
    Ax /= lenA;
    Ay /= lenA;
    Az /= lenA;
    float len = std::sqrt(Hx * Hx + Hy * Hy + Hz * Hz);
    if (std::abs(len) < eps) {
        // Start and end must be antiparallel, need to find a perpendicular vector. We
        // try to be somewhat consistent in how we do this, but there are infinitely
        // many solutions.
        float aAx = std::abs(Ax), aAy = std::abs(Ay), aAz = std::abs(Az);
        float px, py, pz;
        if (aAx < aAy) {
            if (aAx < aAz)
                px = 1, py = 0, pz = 0;
            else
                px = 0, py = 0, pz = 1;
        } else {
            if (aAy < aAz)
                px = 0, py = 1, pz = 0;
            else
                px = 0, py = 0, pz = 1;
        }
        float dot = px*Ax + py*Ay + pz*Az;
        px -= dot*Ax, py -= dot*Ay, pz -= dot*Az;
        len = px*px + py*py + pz*pz;
        return std::make_tuple(Vec3(px, py, pz), 0);
    }
    Hx /= len;
    Hy /= len;
    Hz /= len;
    float w = Hx * Ax + Hy * Ay + Hz * Az;
    float Rx = Ay * Hz - Az * Hy;
    float Ry = Az * Hx - Ax * Hz;
    float Rz = Ax * Hy - Ay * Hx;
    return std::make_tuple(Vec3(Rx, Ry, Rz), w);
}

template <typename Vec4, typename Vec3>
inline Vec4 quaternion(const Vec3& start, const Vec3& end, const Vec3& origin) {
    auto [r, w] = quaternion<Vec3>(start, end, origin);
    return Vec4(r[0], r[1], r[2], w);
}

template <typename Mat4>
inline Mat4 translate(const Mat4& mat, float x, float y, float z) {
    return Mat4(
        mat[0][0]+mat[0][3]*x, mat[0][1]+mat[0][3]*y, mat[0][2]+mat[0][3]*z, mat[0][3],
        mat[1][0]+mat[1][3]*x, mat[1][1]+mat[1][3]*y, mat[1][2]+mat[1][3]*z, mat[1][3],
        mat[2][0]+mat[2][3]*x, mat[2][1]+mat[2][3]*y, mat[2][2]+mat[2][3]*z, mat[2][3],
        mat[3][0]+mat[3][3]*x, mat[3][1]+mat[3][3]*y, mat[3][2]+mat[3][3]*z, mat[3][3]
    );
}

struct RGB {
    float r, g, b;
};

struct RGBA {
    float r, g, b, a;
};

struct PhysicallyBasedMaterial {
    RGBA baseColor;
    RGB emissive;
    float roughness;
    float metallic;
    float IOR;
    std::string baseColorTexture;
    int baseColorTextureUV;
    std::string metallicRoughnessTexture;
    int metallicRoughnessTextureUV;
    std::string normalTexture;
    int normalTextureUV;
};

struct TransmissiveMaterial {
    float transmission;
    std::string transmissionTexture;
    int transmissionTextureUV;
};

struct SpecularGlossiness {
    RGBA diffuseFactor;
    RGB specularFactor;
    float glossinessFactor;
};

#define HOTFISH_ACCEPTS_VISITORS(Namespace, ClassName) \
    void acceptImpl(hotfish::scene::helpers::SceneNodeVisitorBase& visitor) override;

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

namespace helpers {

template <typename Mat4A, typename Mat4B>
inline Mat4A cons(const Mat4B& m) {
    return Mat4A(m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2],
                 m[1][3], m[2][0], m[2][1], m[2][2], m[2][3], m[3][0], m[3][1],
                 m[3][2], m[3][3]);
}

template <typename Mat4A>
inline Mat4A cons(float* m) {
    return Mat4A(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9],
                 m[10], m[11], m[12], m[13], m[14], m[15]);
}

}  // namespace helpers

class Scene;
class SceneNode;
typedef int resource_t;
typedef int drawable_id;
typedef int joint_id;
constexpr joint_id invalidJoint = -1;

class Joint {
   public:
    Joint() : node(nullptr) {}
    template <typename MatrixLike>
    void setRotation(const MatrixLike& rotation) {
        float r[3][3] = {
            {rotation[0][0], rotation[0][1], rotation[0][2]},
            {rotation[1][0], rotation[1][1], rotation[1][2]},
            {rotation[2][0], rotation[2][1], rotation[2][2]},
        };
        setRotation(r);
    }
    void HOTFISH_PUBLIC setRotation(float m[3][3]);

   private:
    friend class Drawable;
    Joint(struct RigNode* node): node(node) {}
    struct RigNode* node;
};

class Marionette {
   public:
    HOTFISH_PUBLIC ~Marionette();
   private:
    struct impl;
    std::unique_ptr<impl> pImpl;
    friend class RenderGraphBuilder;
    HOTFISH_PUBLIC Marionette();
};

class Drawable {
   public:
    HOTFISH_PUBLIC ~Drawable();
    void HOTFISH_PUBLIC draw(DrawContext* context);
    template <typename GLmat4>
    inline void draw(DrawContext* context, const GLmat4& transform) {
        draw(context, &transform[0].x);
    }
    void HOTFISH_PUBLIC draw(DrawContext* context, const float transform[16]);
    Joint* HOTFISH_PUBLIC joint(joint_id id);

   private:
    struct impl;
    std::unique_ptr<impl> pImpl;
    friend class RenderGraphBuilder;
    HOTFISH_PUBLIC Drawable();
};

class RenderGraph {
   public:
    HOTFISH_PUBLIC ~RenderGraph();

    Window* HOTFISH_PUBLIC window() const;
    Drawable* HOTFISH_PUBLIC drawable(drawable_id node);
    void HOTFISH_PUBLIC drawBackground(DrawContext* dc);

    template <typename ...Ids>
    auto drawables(Ids ...args) {
        return std::make_tuple(drawable(args)...);
    }

    template <typename ...Ids>
    auto drawables(std::tuple<Ids...> ids) {
        return std::apply(
            [this](auto &&... args) { return drawables(args...); },
            ids);
    }

    template <typename Mat4>
    Mat4 view() const {
        float *view, *viewInv, *proj, *projInv;
        PVptrs(view, viewInv, proj, projInv);
        return helpers::cons<Mat4>(view);
    }

    template <typename Mat4>
    Mat4 projection() const {
        float *view, *viewInv, *proj, *projInv;
        PVptrs(view, viewInv, proj, projInv);
        return helpers::cons<Mat4>(proj);
    }

    template <typename Vec3>
    void camera(const Vec3& cameraPosition, const Vec3& focalPoint, const Vec3& upVector, float transitionSeconds = 0) {
        float cpos[3] { cameraPosition[0], cameraPosition[1], cameraPosition[2] };
        float fp[3] { focalPoint[0], focalPoint[1], focalPoint[2] };
        float up[3] { upVector[0], upVector[1], upVector[2] };
        slerpCamera(cpos, fp, up, transitionSeconds);
    }

    template <typename Mat4>
    void camera(const Mat4& viewtransform) {
        const Mat4& m = viewtransform;
        float mij[4][4] = { 
            { m[0][0], m[0][1], m[0][2], m[0][3] },
            { m[1][0], m[1][1], m[1][2], m[1][3] },
            { m[2][0], m[2][1], m[2][2], m[2][3] },
            { m[3][0], m[3][1], m[3][2], m[3][3] },
        };
        setCamera(mij);
    }

    template <typename Vec3>
    std::tuple<Vec3, Vec3> worldRay(WindowCoordinate coord) {
        float ray[2][3];
        worldRay(coord, ray);
        return std::make_tuple<Vec3, Vec3>(
            Vec3 { ray[0][0], ray[0][1], ray[0][2] },
            Vec3 { ray[1][0], ray[1][1], ray[1][2] });
    }

    WindowCoordinate HOTFISH_PUBLIC screenCoordinate(float x, float y, float z);

   private:
    friend class RenderGraphBuilder;

    struct impl;
    std::unique_ptr<impl> pImpl;

    HOTFISH_PUBLIC RenderGraph(std::unique_ptr<impl> pImpl);
    void HOTFISH_PUBLIC worldRay(WindowCoordinate coord, float result[2][3]);
    void HOTFISH_PUBLIC slerpCamera(float cpos[3], float fp[3], float up[3], float transitionTime);
    void HOTFISH_PUBLIC setCamera(float m[4][4]);
    void HOTFISH_PUBLIC PVptrs(float*& view, float*& viewInv, float*& proj, float*& projInv) const;
};

class RenderGraphBuilder {
   public:
    HOTFISH_PUBLIC RenderGraphBuilder(Scene* scene);
    HOTFISH_PUBLIC ~RenderGraphBuilder();
    std::unique_ptr<RenderGraph> HOTFISH_PUBLIC create(
        ResourceGroup* resourceGroup, RenderPass* renderPass = nullptr);
    drawable_id HOTFISH_PUBLIC addDrawable(SceneNode* node);
    template <typename ...Nodes>
    auto addDrawables(Nodes ...args) {
        return std::make_tuple(addDrawable(args)...);
    }
    joint_id HOTFISH_PUBLIC findJoint(SceneNode* node, std::string_view name);
    std::vector<joint_id> HOTFISH_PUBLIC rootJoints(drawable_id drawable);
    std::vector<joint_id> HOTFISH_PUBLIC childJoints(joint_id parentJoint);
    void HOTFISH_PUBLIC jointTransform(joint_id joint, float m[4][4]);
    template <typename MatrixLike>
    inline MatrixLike jointTransform(joint_id joint) {
        float m[4][4];
        jointTransform(joint, m);
        return helpers::cons<MatrixLike>(m);
    }
    std::string HOTFISH_PUBLIC jointName(joint_id joint);
    std::map<std::string, joint_id> HOTFISH_PUBLIC jointNames();

   private:
    friend class Marionette;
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
    template <typename NodeType>
    auto find();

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

template <typename Node, typename Iterator>
class polymorphic_type_search {
   public:
    using iterator_category = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = Node*;
    using pointer = Node**;
    using reference = Node*;

    polymorphic_type_search(Iterator begin, Iterator end): iterator(begin), end(end) {
        if (iterator != end && dynamic_cast<Node*>(*iterator) == nullptr)
            ++ (*this);
    }

    Node* operator*() {
        SceneNode* node = *iterator;
        auto current = dynamic_cast<Node*>(node);
        return current;
    }
    Node* operator->() { return &*iterator; }
    inline bool operator==(const polymorphic_type_search& b) const {
        return iterator == b.iterator;
    }
    inline bool operator!=(const polymorphic_type_search& b) const {
        return !(*this == b);
    }
    polymorphic_type_search& operator++() {
        while (++iterator != end) {
            if (dynamic_cast<Node*>(*iterator) != nullptr) {
                break;
            }
        }
        return *this;
    }
    polymorphic_type_search operator++(int) {
        polymorphic_type_search tmp = *this;
        ++(*this);
        return tmp;
    }

   private:
    Iterator iterator;
    Iterator end;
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

    template <typename Node>
    class IterateByType {
       public:
        using iterator = polymorphic_type_search<Node, std::vector<SceneNode*>::iterator>;

        IterateByType(Scene* scene) : scene(scene) { }
        iterator begin() { return iterator(scene->allNodes.begin(), scene->allNodes.end()); }
        iterator end() { return iterator(scene->allNodes.end(), scene->allNodes.end()); }

       private:
        Scene* scene;
    };

    template <typename Node>
    IterateByType<Node> nodesOfType() {
        return IterateByType<Node>(this);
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

    inline resource_t addResourceView(resource_t resource, size_t offset, size_t length) {
        // TODO: this is inefficient
        resource_t resourceIdx = std::size(m_resources);
        auto& buf = m_resources[resource];
        m_resources.push_back(std::vector<char>(buf.begin() + offset, buf.begin() + offset + length));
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

    inline std::unique_ptr<RenderGraphBuilder> addRenderer() {
        return std::make_unique<RenderGraphBuilder>(this);
    }

    template <typename ...Nodes>
    auto createDrawables(ResourceGroup* resourceGroup, Nodes ...nodes) {
        auto rgb = addRenderer();
        auto ids = rgb->addDrawables(nodes...);
        auto rg = rgb->create(resourceGroup, nullptr);
        auto drawables = rg->drawables(ids);
        return std::tuple_cat(std::make_tuple(std::move(rg)), drawables);
    }

    template <typename... Nodes>
    auto createDrawables(ResourceGroup* resourceGroup, RenderPass* renderPass, Nodes... nodes) {
        auto rgb = addRenderer();
        auto ids = rgb->addDrawables(nodes...);
        auto rg = rgb->create(resourceGroup, renderPass);
        auto drawables = rg->drawables(ids);
        return std::tuple_cat(std::make_tuple(std::move(rg)), drawables);
    }

    // TODO: tidy up resource handling. It's a mess.

    resource_resolver_t HOTFISH_PUBLIC fileResolver(std::string_view path = "");
    SceneNode* HOTFISH_PUBLIC loadWavefrontObj(std::istream& stream);
    SceneNode* HOTFISH_PUBLIC loadWavefrontObj(std::string_view filename);
    SceneNode* HOTFISH_PUBLIC loadBlender(std::istream& stream);
    SceneNode* HOTFISH_PUBLIC loadBlender(std::string_view filename);
    SceneNode* HOTFISH_PUBLIC loadglTF(std::istream& stream, resource_resolver_t resolver);
    inline SceneNode* loadglTF(std::istream& stream) { return loadglTF(stream, fileResolver()); }
    inline SceneNode* loadglTF(std::string_view filename) {
        auto resolver = fileResolver();
        auto file = resolver(filename, binary);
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

    template <typename Node>
    Node* child(std::string_view name) {
        for (auto c : m_children) {
            if (c->name == name) {
                auto typed = dynamic_cast<Node*>(c);
                if (typed != nullptr)
                    return typed;
            }
        }
        return nullptr;
    }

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
    void removeChild(SceneNode* node) {
        auto it = m_children.begin();
        for (int i = 0; it != m_children.end(); ++i, ++it)
            if (*it == node)
                removeChild(i);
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
    void add(SceneNode* child) { insertChild(size(), child); }
    void remove(SceneNode* child) { removeChild(child); }

   protected:
    friend class Scene;
    
    Container(Scene* scene) : ContainerBase(scene) {}
    
    template <typename ...Node>
    Container(Scene* scene, Node... children) : ContainerBase(scene) {
        (add(children), ...);
    }

    template <typename Iterator>
    Container(Scene* scene, Iterator begin, Iterator end) : ContainerBase(scene) {
        for (auto it = begin; it != end; ++it)
            add(*it);
    }

    template <typename List>
    Container(Scene* scene, const List& list) : ContainerBase(scene) {
        for (SceneNode* it : list)
            add(it);
    }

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
   public:
    void add(SceneNode* child) { insertChild(size(), child); }
    void remove(SceneNode* child) { removeChild(child); }

   protected:
    friend class Scene;
    Parallel(Scene* scene) : ContainerBase(scene) {}

    template <typename... Node>
    Parallel(Scene* scene, Node... children) : ContainerBase(scene) {
        (add(children), ...);
    }

    template <typename Iterator>
    Parallel(Scene* scene, Iterator begin, Iterator end)
        : ContainerBase(scene) {
        for (auto it = begin; it != end; ++it) add(*it);
    }

    template <typename List>
    Parallel(Scene* scene, const List& list) : ContainerBase(scene) {
        for (SceneNode* it : list) add(it);
    }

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
    template<typename Node, typename... Args>
    Apply* set(Args ...args) {
        Node* state = scene->add<Node>(args...);
        insertChild(stateCount++, state);
        return this;
    }
    Apply* then(SceneNode* next) {
        insertChild(size(), next);
        return this;
    }
    template <typename Node, typename... Args>
    Apply* then(Args... args) {
        Node* action = scene->add<Node>(args...);
        insertChild(size(), action);
        return this;
    }
    collection_type state() { return childSpan(0, stateCount); }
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

    void removeChild(int index) override {
        if (index < stateCount)
            --stateCount;
        ContainerBase::removeChild(index);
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
template <typename ArrayLike, typename enable_t = void>
struct MaybeMatrixIterator {
    MaybeMatrixIterator(const ArrayLike& arr) : arr(arr), k(0) {}
    float operator*() const { return arr[k]; }
    MaybeMatrixIterator operator++(int) {
        MaybeMatrixIterator result(*this);
        ++k;
        return result;
    }
    const ArrayLike& arr;
    int k;
};

template <typename MatrixLike>
struct MaybeMatrixIterator
        <MatrixLike, typename std::enable_if<hotfish::scene::implements_double_index<MatrixLike>()>::type>
{
    MaybeMatrixIterator(const MatrixLike& arr) : arr(arr), i(0), j(0) {}
    float operator*() const { return arr[j][i]; }
    MaybeMatrixIterator operator++(int) {
        MaybeMatrixIterator result(*this);
        if (++i == 4) {
            i = 0;
            ++j;
        };
        return result;
    }
    const MatrixLike& arr;
    int i, j;
};
}  // namespace helpers

/**
 * Transform nodes alter the current Model matrix with a general affine
 * transformation. For convenience, they can be constructed from and converted
 * to any objects that follow the GLSL conventions for mat4 objects (note that
 * this means data is in column-major order!)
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
    Transform* set(const T& otherMatrix) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) matrix[i][j] = otherMatrix[i][j];
        return this;
    }

    template <typename T>
    T get() {
        return T(matrix[0][0], matrix[0][1], matrix[0][2], matrix[0][3],
                 matrix[1][0], matrix[1][2], matrix[1][2], matrix[1][3],
                 matrix[2][0], matrix[2][2], matrix[2][2], matrix[2][3],
                 matrix[3][0], matrix[3][2], matrix[3][2], matrix[3][3]);
    }

    template<typename Matrix>
    Transform* multiply(const Matrix& other) {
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
        return this;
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

    Transform* rotate(float x, float y, float z, float w) {
        auto R = rotationFromQuaternion<MinimalMat4>(x, y, z, w);
        multiply(R);
        return this;
    }
    Transform* translate(float x, float y, float z) {
        for (int j = 0; j < 4; ++ j) {
            matrix[j][0] += matrix[j][3] * x;
            matrix[j][1] += matrix[j][3] * y;
            matrix[j][2] += matrix[j][3] * z;
        }
        return this;
    }
    Transform* scale(float x, float y, float z) {
        for (int j = 0; j < 4; ++j) {
            matrix[j][0] *= x;
            matrix[j][1] *= y;
            matrix[j][2] *= z;
        }
        return this;
    }
    inline Transform* scale(float s) { return scale(s, s, s); }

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

struct TextureName {
    static constexpr auto baseColor = "baseColor";
    static constexpr auto metallicRoughness = "metallicRoughness";
    static constexpr auto normal = "normal";
    static constexpr auto transmission = "transmission";
};

class Material : public ContainerBase {
   public:
    template <typename Parameters>
    const Parameters* get() const {
        auto it = map.find(std::type_index(typeid(Parameters)));
        if (it == map.end()) return nullptr;
        return &static_cast<Wrapper<Parameters>*>(it->second)->value;
    }

    template <typename Parameters>
    Parameters* set(const Parameters& value) {
        auto idx = std::type_index(typeid(Parameters));
        map[idx] = new Wrapper<Parameters>(value);
        return &static_cast<Wrapper<Parameters>*>(map[idx])->value;
    }

    Texture* getTexture(std::string_view name) {
        auto existing = textures.find(name.data());
        if (existing == textures.end())
            return nullptr;
        return existing->second;
    }

    void setTexture(std::string_view name, Texture* texture) {
        auto existing = textures.find(name.data());
        if (existing != textures.end()) {
            removeChild(existing->second);
            textures.erase(existing);
        }
        if (texture != nullptr) {
            insertChild(size(), texture);
            textures[name.data()] = texture;
        }
    }

    ~Material() {
        for (auto it : map) delete it.second;
    }

   protected:
    struct WrapperBase {
        virtual ~WrapperBase() {}
    };
    template <typename D>
    struct Wrapper : WrapperBase {
        Wrapper(const D& value) : value(value) {}
        D value;
    };
    std::unordered_map<std::type_index, WrapperBase*> map;
    std::unordered_map<std::string, Texture*> textures;

    friend class Scene;
    Material(Scene* scene) : ContainerBase(scene) {}

    template<typename ...Args>
    Material(Scene* scene, Args... args) : ContainerBase(scene) {
        void* results[] = { set(args)... };
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Material)
};

class Skin : public ContainerBase {
   public:
    SceneNode* pivot; // can be null

    int addJoint(SceneNode* joint, Transform* inverseBind = nullptr) {
        insertChild(size(), joint);
        if (inverseBind != nullptr)
            insertChild(size(), inverseBind);
        int index = joints.size();
        joints.emplace_back(Joint { joint, inverseBind });
        return index;
    }

    void removeJoint(int index) {
        removeChild(joints[index].joint);
        if (joints[index].inverseBind != nullptr)
            removeChild(joints[index].inverseBind);
        joints.erase(joints.begin() + index);
    }

    int jointCount() const { return joints.size(); }
    SceneNode* joint(int index) const { return joints[index].joint; }
    Transform* inverseBind(int index) const { return joints[index].inverseBind; }

   protected:
    struct Joint {
        SceneNode* joint;
        Transform* inverseBind;
    };
    std::vector<Joint> joints;

    friend class Scene;
    Skin(Scene* scene) : ContainerBase(scene), pivot(nullptr) {}
    HOTFISH_ACCEPTS_VISITORS(hotfish, Skin)
};

constexpr auto VERTEX_POSITION = "POSITION";
constexpr auto VERTEX_NORMAL = "NORMAL";
constexpr auto VERTEX_TANGENT = "TANGENT";
constexpr auto VERTEX_TEXCOORD_0 = "TEXCOORD_0";
constexpr auto VERTEX_TEXCOORD_1 = "TEXCOORD_1";
constexpr auto VERTEX_TEXCOORD_2 = "TEXCOORD_2";
constexpr auto VERTEX_TEXCOORD_3 = "TEXCOORD_3";
constexpr auto VERTEX_TEXCOORD_4 = "TEXCOORD_4";
constexpr auto VERTEX_TEXCOORD_5 = "TEXCOORD_5";
constexpr auto VERTEX_TEXCOORD_6 = "TEXCOORD_6";
constexpr auto VERTEX_JOINTS_0 = "JOINTS_0";
constexpr auto VERTEX_JOINTS_1 = "JOINTS_1";
constexpr auto VERTEX_WEIGHTS_0 = "WEIGHTS_0";
constexpr auto VERTEX_WEIGHTS_1 = "WEIGHTS_1";

struct VertexBinding {
    resource_t resource;
    size_t stride;
    size_t byteOffset;
    size_t byteLength;
    std::vector<NamedVertexAttribute> attributes;
};

struct IndexBinding {
    resource_t resource;
    size_t byteOffset;
    size_t indexCount;
    DType dtype = DType::uint32;
};

class Mesh : public SceneNode {
   public:
    std::vector<VertexBinding> vertexBindings;
    IndexBinding indexBinding;
    PrimitiveTopology topology;
    float bbox[2][3];

    inline Scene::Resource getVertexResource(int bindingIndex) {
        return scene->resources[vertexBindings[bindingIndex].resource];
    }

    inline Scene::Resource getIndexResource() const {
        return scene->resources[indexBinding.resource];
    }

   protected:
    friend class Scene;
    Mesh(Scene* scene) : SceneNode(scene), topology(TRIANGLE_LIST) {}

    HOTFISH_ACCEPTS_VISITORS(hotfish, Mesh)
};

class FloorPattern {
   public:
    enum Value {
        sand = 0,
        checkerboard = 1,
    };
    FloorPattern() = default;
    constexpr FloorPattern(Value value) : value(value) {}
    constexpr operator Value() const { return value; }
    explicit operator bool() const = delete;
    template <typename T>
    T as() const {
        return static_cast<T>(value);
    }

   private:
    Value value;
};

class Horizon : public SceneNode {
   public:
    float floorAltitude;
    float fog;
    float humidity;
    float timeOfDay;
    float scale; // world units per metre
    FloorPattern floorPattern;
   protected:
    friend class Scene;
    Horizon(Scene* scene) : SceneNode(scene) {
        floorAltitude = 0;
        fog = 0.1;
        humidity = 0.2;
        timeOfDay = 11;
        scale = 1;
        floorPattern = FloorPattern::sand;
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Horizon)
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
    virtual void visitSkin() = 0;
    virtual void visitMesh() = 0;
    virtual void visitHorizon() = 0;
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
    HOTFISH_VISITS(Skin)
    HOTFISH_VISITS(Mesh)
    HOTFISH_VISITS(Horizon)
    HOTFISH_VISITS(Light)
    std::function<RetVal(Visitor&, SceneNode*, Args...)> invoke;
};

#undef HOTFISH_VISITS
} // namespace helpers
} // namespace scene
} // namespace hotfish

#define HOTFISH_ACCEPT_IMPL(Namespace, ClassName)          \
    inline void Namespace::ClassName::acceptImpl(          \
        hotfish::scene::helpers::SceneNodeVisitorBase& visitor) { \
        visitor.visit##ClassName();                        \
    }

HOTFISH_ACCEPT_IMPL(hotfish::scene, Container)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Parallel)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Apply)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Transform)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Texture)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Material)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Skin)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Mesh)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Horizon)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Light)

namespace hotfish {
namespace scene {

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
        if (name.compare(node->name) == 0) {
            auto typed = dynamic_cast<NodeType*>(node);
            if (typed != nullptr) return typed;
        }
        return nullptr;
    }
    NodeType* visit(ContainerBase* node, const std::string_view& name) {
        if (name.compare(node->name) == 0) {
            auto typed = dynamic_cast<NodeType*>(node);
            if (typed != nullptr) return typed;
        }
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
            current = nullptr;
            if (node != nullptr) node->accept(*this);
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
                if (col.second != col.first->children.end()) {
                    (*col.second++)->accept(*this);
                    if (old != current)
                        return *this;
                } else {
                    collection.pop_front();
                }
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

template <typename NodeType>
inline auto SceneNode::find() {
    return FindAll<NodeType>(this);
}

#undef HOTFISH_ACCEPT_IMPL

/**
 * Helper class that represents a sphere. It can calculate great circle rotations given
 * two points, and it can find the intersection point of a ray. Used by `Arcball` to
 * calculate drag rotations.
 */
class Sphere {
   public:
    Sphere(float x, float y, float z, float radius) :
        position{x, y, z}, radius(radius), radiusSquare(radius*radius) {
    }
    template <typename Vec3>
    Sphere(Vec3 position, float radius)
        : position{position[0], position[1], position[2]},
          radius(radius),
          radiusSquare(radius * radius) {}

    template <typename Vec3>
    bool intersectedBy(const Vec3& rayOrigin, const Vec3& rayDirection, Vec3& intersection) const {
        float u[3] = { rayOrigin[0] - position[0], rayOrigin[1] - position[1], rayOrigin[2] - position[2] };
        float a = rayDirection[0]*rayDirection[0] + rayDirection[1]*rayDirection[1] + rayDirection[2]*rayDirection[2];
        float b = 2 * (u[0]*rayDirection[0] + u[1]*rayDirection[1] + u[2]*rayDirection[2]);
        float c = (u[0]*u[0] + u[1]*u[1] + u[2]*u[2]) - radiusSquare;
        float D = b * b - 4 * a * c;
        if (D < 0) {
            float ri = std::sqrt(c + radiusSquare - (b * b - D) / (4 * a));
            float s = -b / (2 * a);
            float t = ri / radius;
            intersection = Vec3(
                ((rayOrigin[0] + s*rayDirection[0]) - position[0]) * t + position[0],
                ((rayOrigin[1] + s*rayDirection[1]) - position[1]) * t + position[1],
                ((rayOrigin[2] + s*rayDirection[2]) - position[2]) * t + position[2]
            );
            return false;
        } else {
            float s = (-b - std::sqrt(D)) / (2 * a);
            intersection = Vec3(
                rayOrigin[0] + s*rayDirection[0],
                rayOrigin[1] + s*rayDirection[1],
                rayOrigin[2] + s*rayDirection[2]
            );
            return true;
        }
    }

    template <typename Vec3>
    std::tuple<Vec3, float> rotation(const Vec3& anchor, const Vec3& intersection) const {
        return quaternion(anchor, intersection, Vec3(position[0], position[1], position[2]));
    }

    template <typename Mat4, typename Vec3>
    Mat4 rotation(const Vec3& anchor, const Vec3& intersection) const {
        auto [vec, w] = rotation(anchor, intersection);
        return rotationFromQuaternion<Mat4>(vec[0], vec[1], vec[2], w);
    }

    template <typename Vec3>
    Vec3 centroid() const {
        return Vec3(position[0], position[1], position[2]);
    }

   private:
    float position[3];
    float radius, radiusSquare;
};

/**
 * A "sphereperbola" surface. This is a hemisphere glued to a hyperbola where they
 * intersect with C^1 continuity (with the inner part of the hyperbola cut out). It's
 * a frequently used alternative to spherical geometry for Arcball implementations.
 * Note that this surface implicitly rotates with the direction of the camera. The
 * hyperbolic part can be thought of as "unwrapping" the invisible side of the sphere
 * such that the pole opposite the view direction becomes the point ["circle"] at
 * infinity.
 * 
 * Used by `Arcball` to calculate drag rotations.
 */
class Sphereperbola {
   public:
    Sphereperbola(float x, float y, float z, float radius)
        : position{x, y, z}, radius(radius), radiusSquare(radius * radius) {}
    template <typename Vec3>
    Sphereperbola(Vec3 position, float radius)
        : position{position[0], position[1], position[2]},
          radius(radius),
          radiusSquare(radius * radius) {}

    template <typename Vec3>
    bool intersectedBy(const Vec3& rayOrigin, const Vec3& rayDirection,
                       Vec3& intersection) const {
        float u[3] = {rayOrigin[0] - position[0], rayOrigin[1] - position[1],
                      rayOrigin[2] - position[2]};
        float a = rayDirection[0] * rayDirection[0] +
                  rayDirection[1] * rayDirection[1] +
                  rayDirection[2] * rayDirection[2];
        float b = u[0] * rayDirection[0] + 
                  u[1] * rayDirection[1] +
                  u[2] * rayDirection[2];
        float s = -b / a;
        float x = rayOrigin[0] + s*rayDirection[0] - position[0],
              y = rayOrigin[1] + s*rayDirection[1] - position[1],
              z = rayOrigin[2] + s*rayDirection[2] - position[2];
        float r2 = x*x + y*y + z*z;
        float h = (r2 >= radiusSquare / 2)
                    ? radiusSquare / 2 / std::sqrt(r2)
                    : std::sqrt(radiusSquare - r2);
        float rayN = std::sqrt(a);
        intersection = Vec3(
            x - h*rayDirection[0] / rayN,
            y - h*rayDirection[1] / rayN,
            z - h*rayDirection[2] / rayN
        );
        return true; // every ray intersects this surface
    }

    template <typename Vec3>
    std::tuple<Vec3, float> rotation(const Vec3& anchor,
                                     const Vec3& intersection) const {
        return quaternion(anchor, intersection,
                          Vec3(position[0], position[1], position[2]));
    }

    template <typename Mat4, typename Vec3>
    Mat4 rotation(const Vec3& anchor, const Vec3& intersection) const {
        auto [vec, w] = rotation(anchor, intersection);
        return rotationFromQuaternion<Mat4>(vec[0], vec[1], vec[2], w);
    }

    template <typename Vec3>
    Vec3 centroid() const {
        return Vec3(position[0], position[1], position[2]);
    }

   private:
    float position[3];
    float radius, radiusSquare;
};

/**
 * A compsci classic - the Arcball by Ken Shoemake. Implements an intuitive
 * draggable UX for rotating objects which mimics a trackball in feel.
 */
template <typename Surface = Sphere>
class Arcball {
   public:
    Arcball(RenderGraph* renderGraph, float x, float y, float z, float r) :
        renderGraph(renderGraph), surface(x, y, z, r), dragging(false) {
    }

    /**
     * Returns true if the cursor is over the surface, and in any event
     * returns the closest point of intersection on the surface.
     */
    template<typename Vec3>
    bool cursorIsHovering(Vec3& intersection) const {
        auto mousePos = renderGraph->window()->mousePosition();
        auto [rayO, ray] = renderGraph->worldRay<Vec3>(mousePos);
        return surface.intersectedBy(rayO, ray, intersection);
    }

    bool cursorIsHovering() const {
        MinimalVec3 intersection;
        return cursorIsHovering(intersection);
    }

    /**
     * Returns true if a drag operation is in progress (this call may
     * initiate a drag process if one isn't already underway). This
     * should be called in conjunction with dragCompleted, typically
     * as follows:
     *
     * \code
     * dragRotation = glm::mat4(1);   // make sure to initialize
     * if (arcball.dragInProgress())
     *      dragRotation = arcball.dragMatrix<glm::mat4>();
     * if (arcball.dragCompleted()) {
     *      // Only apply the rotation once dragging is complete,
     *      // otherwise cumulative numerical errors mean you're
     *      // gonna have a bad time.
     *      sceneRotation = dragRotation * sceneRotation;
     *      dragRotation = glm::mat4(1);
     * }
     * // apply temporary rotation from drag during rendering, if
     * // applicable
     * scene->draw(dc, dragRotation * sceneRotation);
     * \endcode
     */
    bool dragInProgress() {
        if (renderGraph->window()->mouseButtons().leftPressed()) {
            if (!dragging && cursorIsHovering(anchor)) {
                dragging = true;
                prevCursorMode = renderGraph->window()->cursorMode(lockedCursor);
            }
        }
        if (dragging) {
            MinimalVec3 intersection;
            cursorIsHovering(intersection);
            auto [vec, w] = surface.rotation(anchor, intersection);
            rotation[0] = vec[0], rotation[1] = vec[1], rotation[2] = vec[2], rotation[3] = w;
        }
        return dragging;
    }

    /**
     * Indicated whether a drag operation has been completed since the last call,
     * in which case the caller should apply any effects arising from the drag.
     */
    bool dragCompleted() {
        if (!renderGraph->window()->mouseButtons().leftPressed()) {
            if (dragging) {
                dragging = false;
                renderGraph->window()->cursorMode(prevCursorMode);
                return true;
            }
        }
        return false;
    }

    /**
     * Drag rotation in the form of a quaternion.
     */
    template<typename Quaternion>
    Quaternion dragQuaternion() const {
        return Quaternion(rotation[0], rotation[1], rotation[2], rotation[3]);
    }

    /**
     * Drag rotation in the form of a matrix.
     */
    template<typename Mat4>
    Mat4 dragMatrix() const {
        return rotationFromQuaternion<Mat4>(rotation[0], rotation[1], rotation[2], rotation[3]);
    }

    /**
     * Returns an orientation matrix for the cursor, with both a rotation and
     * a transation to keep the cursor on the surface, oriented such that its
     * tangent vectors remain tangent to the surface with the identity rotation
     * resulting when the cursor is directly over the centroid of the surface.
     * 
     * If you only want the cursor position and don't care about orientation,
     * you should use `cursorIsHovering(Vec3& intersection)` instead.
     */
    template<typename Mat4>
    Mat4 cursorOrientation() const {
        MinimalVec3 ctr = surface.template centroid<MinimalVec3>();
        auto screenCoord = renderGraph->screenCoordinate(ctr[0], ctr[1], ctr[2]);
        MinimalVec3 origin;
        auto [rayO, ray] = renderGraph->worldRay<MinimalVec3>(screenCoord);
        surface.intersectedBy(rayO, ray, origin);
        MinimalVec3 cursorPos;
        bool hovering = cursorIsHovering(cursorPos);
        auto rotation = surface.template rotation<Mat4>(origin, cursorPos);
        return translate(rotation, cursorPos[0], cursorPos[1], cursorPos[2]);
    }

   private:
    RenderGraph* renderGraph;
    Surface surface;
    MinimalVec3 anchor;
    float rotation[4];
    bool dragging;
    CursorMode prevCursorMode;
};


/// @brief Implements orbit camera control
///
/// The camera is considered to be `viewDistance` away from a target. Dragging with the middle
/// mouse button will adjust the altitude (angle between the XY plane of the target and the camera)
/// and the azimuth (rotation about the target in the XY plane).
///
/// TODO: panning and zooming
class OrbitControl {
    RenderGraph* rg;
    enum { NONE, ROTATE, PAN } dragmode = NONE;
    CursorMode prevCursorMode;
    WindowCoordinate dragStart;
    MinimalMat4 initialView;
    float viewDistance;
    MinimalVec3 focalPoint;
    MinimalVec3 eye;
    MinimalVec3 up;
    MinimalVec3 right;
    float alt0, azi0;
    Timer<> slerpTimer;
    bool slerp = false;

public:
    /// @brief Initialize with current view matrix assuming `viewDistance` from target
    /// @param rg RenderGraph to control
    /// @param viewDistance Distance to the target
    OrbitControl(RenderGraph* rg, float viewDistance)
        : rg(rg), viewDistance(viewDistance) {}

    /// @brief Call this once per frame to update the view based on user input
    void update() {
        auto b = rg->window()->mouseButtons();
        if (dragmode == NONE) {
            if (slerp) {
                auto t = slerpTimer.toSeconds() / 0.25f;
                if (t > 1) {
                    slerp = false;
                    t = 1;
                }
                t = t * t * (3.0f - 2.0f * t);
                t = (t - 0.5f) * M_PI;
                float c = std::cos(t);
                float s = std::sin(t);
                MinimalVec3 cup = {right[0] * c + up[0] * s,
                                   right[1] * c + up[1] * s,
                                   right[2] * c + up[2] * s};
                rg->camera(eye, focalPoint, cup);
            }
            if (b.middlePressed()) {
                dragmode = ROTATE;
                dragStart = rg->window()->mousePosition();
                prevCursorMode = rg->window()->cursorMode(lockedCursor);
                initialView = rg->view<MinimalMat4>();
                auto cam = affineInverse(initialView);
                auto r = cam[0];
                auto u = cam[1];
                auto z = cam[2];
                eye = {cam[3][0], cam[3][1], cam[3][2]};
                auto s = viewDistance;
                focalPoint = {eye[0] - z[0] * s, eye[1] - z[1] * s,
                              eye[2] - z[2] * s};
                alt0 = std::asin(z[2]);
                azi0 = std::atan2(z[1], z[0]);
            }
        } else {
            auto pos = rg->window()->mousePosition();
            auto alt = alt0 + float(pos.y - dragStart.y) / 360;
            auto azi = azi0 - float(pos.x - dragStart.x) / 360;
            bool inverted = false;
            alt -= 2 * M_PI * int(alt / (2 * M_PI));
            if (alt > M_PI_2) {
                alt = M_PI - alt;
                azi += M_PI;
                inverted = true;
            } else if (alt < -M_PI_2) {
                alt = -M_PI - alt;
                azi += M_PI;
                inverted = true;
            }
            eye = {focalPoint[0] + viewDistance * std::cos(azi) * std::cos(alt),
                   focalPoint[1] + viewDistance * std::sin(azi) * std::cos(alt),
                   focalPoint[2] + viewDistance * std::sin(alt)};
            rg->camera(eye, focalPoint, {0, 0, inverted ? -1.0f : 1.0f});
            if (!b.middlePressed()) {
                dragmode = NONE;
                rg->window()->cursorMode(prevCursorMode);
                if (inverted) {
                    slerpTimer = Timer<>();
                    slerp = true;
                    auto fwd = MinimalVec3{focalPoint[0] - eye[0],
                                           focalPoint[1] - eye[1],
                                           focalPoint[2] - eye[2]};
                    auto L = std::sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1] +
                                       fwd[2] * fwd[2]);
                    fwd[0] /= L;
                    fwd[1] /= L;
                    fwd[2] /= L;
                    right = {fwd[1], -fwd[0], 0};
                    up = {right[1] * fwd[2], -right[0] * fwd[2],
                          right[0] * fwd[1] - right[1] * fwd[0]};
                }
            }
        }
    }
};

} // namespace scene
} // namespace hotfish

#endif // INC_HOTFISH_SCENEGRAPH_HPP
