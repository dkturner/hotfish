#ifndef INC_HOTFISH_GEOMETRY_HPP
#define INC_HOTFISH_GEOMETRY_HPP

#include <set>
#include <string>
#include <vector>
#include <iterator>
#include <cassert>
#include <typeindex>
#include <unordered_map>

namespace hotfish {
namespace geom {

// data structs

struct Vec3 {
    Vec3() : x(0), y(0), z(0) {}
    Vec3(float k) : x(k), y(k), z(k) {}
    Vec3(float x, float y, float z) : x(x), y(y), z(z) {}
    float& operator [](int idx) { return (&x)[idx]; }
    const float& operator [](int idx) const { return (&x)[idx]; }

    float x, y, z;
};

struct Vec2 {
    Vec2() : x(0), y(0) {}
    Vec2(float k) : x(k), y(k) {}
    Vec2(float x, float y) : x(x), y(y) {}
    float& operator[](int idx) { return (&x)[idx]; }
    const float& operator[](int idx) const { return (&x)[idx]; }

    float x, y;
};

struct TriangleIndices {
    int i0, i1, i2;
};

class DynamicArray {
    struct ArrayBase {
        std::string name;
        ArrayBase(std::string_view name) : name(name) {}
        virtual ~ArrayBase() = default;
        virtual std::type_index type() const noexcept = 0;
        virtual std::size_t size() const noexcept = 0;
        virtual void resize(std::size_t n) = 0;
        virtual std::size_t dataByteLength() const noexcept = 0;
        virtual std::unique_ptr<ArrayBase> copy() const noexcept = 0;
        virtual void insert(int i, int n) = 0;
    };

    template <typename T>
    struct TypedArray final : ArrayBase {
        std::vector<T> data;
        using iterator = typename std::vector<T>::iterator;
        explicit TypedArray(std::string_view name, std::size_t n, const T& init = T{}) : ArrayBase(name), data(n, init) {}
        template <typename TIt>
        TypedArray(std::string_view name, TIt begin, TIt end) : ArrayBase(name), data(begin, end) {}
        std::type_index type() const noexcept override { return typeid(T); }
        std::size_t size() const noexcept override { return data.size(); }
        void resize(std::size_t n) override { data.resize(n); }
        std::size_t dataByteLength() const noexcept override { return sizeof(T) * data.size(); }
        std::unique_ptr<ArrayBase> copy() const noexcept override {
            return std::unique_ptr<ArrayBase>(new TypedArray<T>(*this));
        }
        void insert(int i, int n) override { data.insert(data.begin() + i, n, T {}); }
    };

    typedef std::unique_ptr<ArrayBase> ArrayPtr;

    std::vector<ArrayPtr> a;
    std::unordered_map<std::string_view, int> m;
    int n;

public:
    class ObjectRef {
        friend class DynamicArray;
        DynamicArray* a;
        int i;
        ObjectRef(DynamicArray* array, int index) : a(array), i(index) {}
    public:
        using value_type = ObjectRef;
        using difference_type = void;
        using pointer = value_type*;
        using reference = const value_type&;
        using iterator_category = std::forward_iterator_tag;
        
        template <typename T>
        T& get(std::string_view name) {
            auto it = a->m.find(name);
            if (it == a->m.end())
                throw std::out_of_range(
                    std::string("DynamicArray does not contain property ") +
                    std::string(name));
            auto& bp = a->a[it->second];
            if (bp->type() != typeid(T))
                throw std::out_of_range(
                    std::string("DynamicArray property " + std::string(name) +
                                " is not of type " + typeid(T).name()));
            auto p = dynamic_cast<TypedArray<T>*>(bp.get());
            return p->data[this->i];
        }

        template <typename T>
        T& set(std::string_view name, const T& value) {
            return get<T>(name) = value;
        }

        bool operator == (const ObjectRef& other) { return a == other.a && i == other.i; }
        bool operator != (const ObjectRef& other) { return a != other.a || i != other.i; }
        reference operator *() { return *this; }
        pointer operator ->() { return this; }
        ObjectRef& operator ++() { ++i; return *this; }
        ObjectRef operator ++(int) { auto tmp = *this; ++i; return tmp; }
        ObjectRef operator +(int ofs) { return ObjectRef(a, i + ofs); }
    };

    template <typename T>
    class PropArrayRef {
        friend class DynamicArray;

        DynamicArray* a;
        TypedArray<T>* t;
        int p;

        PropArrayRef(DynamicArray* a, int p) : a(a), p(p) {
            t = dynamic_cast<TypedArray<T>*>(a->a[p].get());
        }
    public:
        auto begin() { return t->data.begin(); }
        auto end() { return t->data.end(); }
        template <typename It>
        void insert(typename TypedArray<T>::iterator pos, It b, It e) {
            a->insert((*a)[pos - begin()], b, e, [this](ObjectRef o, const T& v){
                t->data[o.i] = v;
            });
        }
        T* data() { return t->data.data(); }
    };

    ObjectRef append() {
        resize(n + 1);
        return ObjectRef(this, n - 1);
    }

    ObjectRef begin() { return ObjectRef(this, 0); }
    ObjectRef end() { return ObjectRef(this, n); }

    ObjectRef operator [](int index) noexcept { return ObjectRef(this, index); }

    DynamicArray() : n(0), a(), m() {}

    DynamicArray(const DynamicArray& other) : a(), m() {
        n = other.n;
        for (int i = 0; i < other.a.size(); ++ i) {
            a.push_back(other.a[i]->copy());
            m.insert_or_assign(a[i]->name, i);
        }
    }

    DynamicArray(DynamicArray&& other) noexcept : n(other.n), a(std::move(other.a)), m(std::move(other.m)) { }

    template <typename TItem, typename TIt>
    DynamicArray(std::string_view propName, TIt begin, TIt end) {
        a.push_back(std::make_unique<TypedArray<TItem>>(propName, begin, end));
        m.insert_or_assign(a[0]->name, 0);
        n = a[0]->size();
    }

    DynamicArray& operator =(const DynamicArray& other) {
        if (this != &other) {
            n = other.n;
            a.clear();
            m.clear();
            for (int i = 0; i < other.a.size(); ++ i) {
                a.push_back(other.a[i]->copy());
                m.insert_or_assign(a[i]->name, i);
            }
        }
        return *this;
    }

    DynamicArray& operator =(DynamicArray&& other) noexcept {
        if (this != &other) {
            n = other.n;
            a = std::move(other.a);
            m = std::move(other.m);
        }
        return *this;
    }

    int size() const noexcept { return n; }

    void resize(int n) {
        this->n = n;
        for (auto& it : a) it->resize(n);
    }

    template <typename It, typename Ins>
    void insert(ObjectRef location, It begin, It end, Ins inserter) {
        auto m = std::distance(begin, end);
        for (auto& p : a)
            p->insert(location.i, m);
        auto b = location;
        auto e = b + m;
        auto it = begin;
        for (auto x = b; x != e; ++ x) {
            inserter(x, *it);
            ++it;
        }
        n += m;
    }

    ObjectRef insert(int index, int count) {
        for (auto& p : a)
            p->insert(index, count);
        n += count;
        return ObjectRef(this, index);
    }

    template <typename T>
    PropArrayRef<T> addProperty(std::string_view name) {
        int i = a.size();
        a.push_back(std::make_unique<TypedArray<T>>(name, n, T{}));
        m.insert_or_assign(a.back()->name, i);
        return PropArrayRef<T>(this, i);
    }

    bool hasProperty(std::string_view name) const {
        return m.find(name) != m.end();
    }

    template <typename T>
    PropArrayRef<T> property(std::string_view name) {
        auto it = m.find(name);
        if (it == m.end())
            throw std::range_error(std::string("no property ") +
                                   std::string(name));
        return PropArrayRef<T>(this, it->second);
    }

    void renameProperty(std::string_view oldName, std::string_view newName) {
        auto it = m.find(oldName);
        if (it == m.end())
            throw std::out_of_range(
                std::string("DynamicArray does not contain property ") +
                std::string(oldName));
        int index = it->second;
        a[index]->name = std::string(newName);
        m.erase(it);
        m.insert_or_assign(newName, index);
    }

    bool deleteProperty(std::string_view name) {
        auto it = m.find(name);
        if (it == m.end())
            return false;
        a.erase(a.begin() + it->second);
        m.erase(it);
        return true;
    }

    template <typename T>
    T* data(std::string_view name) {
        auto it = m.find(name);
        if (it == m.end() || a[it->second]->type() != typeid(T))
            return nullptr;
        auto p = dynamic_cast<TypedArray<T>*>(a[it->second].get());
        return p->data.data();
    }

    template <typename T>
    const T* data(std::string_view name) const {
        auto it = m.find(name);
        if (it == m.end() || a[it->second]->type() != typeid(T)) return nullptr;
        auto p = dynamic_cast<const TypedArray<T>*>(a[it->second].get());
        return p->data.data();
    }

    std::size_t dataByteLength(std::string_view name) const {
        auto it = m.find(name);
        if (it == m.end())
            return 0;
        return a[it->second]->dataByteLength();
    }
};

// polygon topology (compressed sparse row layout)
struct SurfaceMeshData {
    static constexpr int INVALID = -1;

    DynamicArray vertices;
    DynamicArray corners;
    DynamicArray loops;
    DynamicArray polygons;
    std::vector<int> p2l_ofs;     // len = P+1; polygon p's loops at indices [p2l_ofs[f], p2l_ofs[f+1]]
    std::vector<int> l2c_ofs;     // len = L+1; loop l's corners at indices [l2c_ofs[l], l2c_ofs[l+1]]

    SurfaceMeshData() {
        vertices.addProperty<Vec3>("position");
        corners.addProperty<int>("vertex");
        p2l_ofs.push_back(0);
        l2c_ofs.push_back(0);
    }

    SurfaceMeshData(std::initializer_list<Vec3> v, std::initializer_list<std::initializer_list<int>> p) {
        auto x = vertices.addProperty<Vec3>("position");
        vertices.resize(v.size());
        x.insert(x.begin(), v.begin(), v.end());
        auto c = corners.addProperty<int>("vertex");
        p2l_ofs.push_back(0);
        l2c_ofs.push_back(0);
        loops.resize(p.size());
        polygons.resize(p.size());
        for (auto& l : p) {
            p2l_ofs.push_back(p2l_ofs.back() + 1);
            l2c_ofs.push_back(l2c_ofs.back() + l.size());
            c.insert(c.end(), l.begin(), l.end());
        }
        corners.resize(c.end() - c.begin());
    }

    const Vec3* positions() const { return vertices.data<Vec3>("position"); }
    const int* c2v() const { return corners.data<int>("vertex"); }
};


// user classes

template <typename Indexed, typename MapFn>
struct IndexIterator {
    using value_type = Indexed;
    using difference_type = int;
    using pointer = value_type*;
    using reference = const value_type&;
    using iterator_category = std::random_access_iterator_tag;

    int i {};
    MapFn map {};
    Indexed cur {};

    IndexIterator(int i, const MapFn& map = MapFn()) : i(i), map(map), cur(map(i)) {}
    reference operator *() const { return cur; }
    pointer operator ->() { return &cur; }
    IndexIterator& operator ++() { ++i; cur = map(i); return *this; }
    IndexIterator operator ++(int) { auto tmp = *this; ++(*this); return tmp; }
    IndexIterator& operator --() { --i; cur = map(i); return *this; }
    IndexIterator operator --(int) { auto tmp = *this; --(*this); return tmp; }
    IndexIterator& operator += (difference_type n) { i += n; cur = map(i); return *this; }
    IndexIterator& operator -= (difference_type n) { i -= n; cur = map(i); return *this; }
    friend bool operator ==(const IndexIterator& a, const IndexIterator& b) { return a.i == b.i; }
    friend bool operator !=(const IndexIterator& a, const IndexIterator& b) { return a.i != b.i; }
    friend bool operator <(const IndexIterator& a, const IndexIterator& b) { return a.i < b.i; }
    friend bool operator >(const IndexIterator& a, const IndexIterator& b) { return a.i > b.i; }
    friend bool operator <=(const IndexIterator& a, const IndexIterator& b) { return a.i <= b.i; }
    friend bool operator >=(const IndexIterator& a, const IndexIterator& b) { return a.i >= b.i; }
    friend IndexIterator operator +(const IndexIterator& a, difference_type n) { auto tmp = a; tmp += n; return tmp; }
    friend IndexIterator operator +(difference_type n, const IndexIterator& a) { auto tmp = a; tmp += n; return tmp; }
    friend IndexIterator operator -(const IndexIterator& a, difference_type n) { auto tmp = a; tmp += n; return tmp; }
    friend difference_type operator - (const IndexIterator& a, const IndexIterator& b) { return a.i - b.i; }
};

struct SurfaceMesh;
class Vertex;
class Corner;
class Loop;
class Polygon;

template <typename F, typename MapFn>
class MapRange {
    using iterator = IndexIterator<F, MapFn>;

    iterator b{}, e{};

public:
    MapRange(int beginIndex, int endIndex, MapFn map) :
        b(beginIndex, map),
        e(endIndex, map) {
    }

    iterator begin() const { return b; }
    iterator end() const { return e; }
    int size() const { return e.i - b.i; }
    bool empty() const { return size() == 0; }
};

template <typename MapFn>
inline auto mapRange(int begin, int end, MapFn map) {
    using R = decltype(std::declval<MapFn>()(std::declval<int>()));
    return MapRange<R, MapFn>(begin, end, map);
}

class Vertex {
    friend struct SurfaceMesh;
    friend class Corner;
    friend class Loop;
    friend class Polygon;

    const SurfaceMesh* m{};
    int v{-1};
    constexpr Vertex(const SurfaceMesh* m, int v) : m(m), v(v) {}

public:
    constexpr int index() const noexcept { return v; }
    auto corners() const noexcept;
};

struct VertexFromVec3 {
    void operator ()(DynamicArray::ObjectRef obj, const Vec3& vec) {
        obj.set("position", vec);
    }
};

class Corner {
    friend struct SurfaceMesh;
    friend class Vertex;
    friend class Loop;
    friend class Polygon;

    const SurfaceMesh* m{};
    int c {-1};
    constexpr Corner(const SurfaceMesh* m, int c) : m(m), c(c) {}

   public:
    constexpr int index() const noexcept { return c; }
    inline Vertex vertex() const noexcept;
    inline Corner next() const noexcept;
    inline Corner prev() const noexcept;
    inline Corner opp() const noexcept;
};

class Loop {
    friend struct SurfaceMesh;
    friend class Vertex;
    friend class Corner;
    friend class Polygon;

    const SurfaceMesh* m{};
    int l{-1};
    Loop(const SurfaceMesh* m, int l) : m(m), l(l) {}

public:
    constexpr int index() const noexcept { return l; }
    auto corners() const noexcept;
};

class Polygon {
    friend struct SurfaceMesh;
    friend class Vertex;
    friend class Corner;
    friend class Loop;

    const SurfaceMesh* m{};
    int p{-1};
    Polygon(const SurfaceMesh* m, int p) : m(m), p(p) {}

   public:
    constexpr int index() const noexcept { return p; }
    auto loops() const noexcept;
    auto corners() const noexcept;
};

struct SurfaceMesh : SurfaceMeshData {
    friend class Vertex;
    friend class Corner;
    friend class Loop;
    friend class Polygon;
    // vertex -> incident corners
    std::vector<int> v2c_ofs; // len = V+1
    std::vector<int> v2c_idx; // len = C (number of corners)
    // packed halfedges via corners
    std::vector<int> c_next;  // len = C; next corner in face loop
    std::vector<int> c_prev;  // len = C; previous corner in face loop
    std::vector<int> c_opp;   // len = C; opposite corner across edge (or INVALID)
    std::vector<int> v2c_any; // len = V; one of the corners at v

    SurfaceMesh(const SurfaceMesh& other) = default;
    SurfaceMesh(const SurfaceMeshData& data) : SurfaceMeshData(data) {
        rebuildConnectivity();
    }
    SurfaceMesh(SurfaceMeshData&& data) noexcept : SurfaceMeshData(std::move(data)) {
        rebuildConnectivity();
    }
    SurfaceMesh() : SurfaceMeshData() {
        v2c_ofs.push_back(0);
    }
    SurfaceMesh(std::initializer_list<Vec3> v,
                std::initializer_list<std::initializer_list<int>> p)
        : SurfaceMeshData(v, p) {
        rebuildConnectivity();
    }

    const SurfaceMeshData& operator ()() const { return *this; }
    void rebuildConnectivity();

    int numVertices() const { return vertices.size(); }
    int numPolygons() const { return polygons.size(); }
    int numLoops() const { return loops.size(); }
    int numCorners() const { return corners.size(); }
    Vertex vertex(int v) const { return Vertex(this, v); }
    Corner corner(int c) const { return Corner(this, c); }
    Loop loop(int l) const { return Loop(this, l); }
    Polygon poly(int f) const { return Polygon(this, f); }

    std::vector<TriangleIndices> triangulate(bool force_ccw = true) const;

    class Mutator {
        friend class SurfaceMesh;

        SurfaceMesh* mesh;
        bool dirty = false;
        Mutator(SurfaceMesh* mesh) : mesh(mesh) {}

        static inline int v2i(const Vertex& v) { return v.index(); }
        static inline int v2i(int i) { return i; }

    public:
        ~Mutator() {
            if (dirty)
                mesh->rebuildConnectivity();
        }
        
        Vertex addVertex(const Vec3& p) {
            auto v = mesh->vertices.append();
            v.set("position", p);
            mesh->v2c_ofs.push_back(
                mesh->v2c_ofs.empty() ? 0 : mesh->v2c_ofs.back());
            mesh->v2c_any.push_back(SurfaceMeshData::INVALID);
            return Vertex(mesh, int(mesh->vertices.size()) - 1);
        }

        template <typename It, typename Inserter = VertexFromVec3>
        auto addVertices(It begin, It end, Inserter ins = Inserter {}) {
            int i0 = mesh->vertices.size();
            mesh->vertices.insert(mesh->vertices.end(), begin, end, ins);
            int i1 = mesh->vertices.size();
            int n = i1 - i0;
            // new vertices have no corners yet
            int ci = mesh->v2c_ofs.empty() ? 0 : mesh->v2c_ofs.back();
            mesh->v2c_ofs.insert(mesh->v2c_ofs.end(), n, ci);
            mesh->v2c_any.insert(mesh->v2c_any.end(), n, INVALID);
            return mapRange(i0, i1, [this](int i) { return Vertex(mesh, i); });
        }

        template <typename... Args>
        Polygon addPoly(Args&&... vertices) {
            dirty = true;
            int p = mesh->p2l_ofs.size() - 1;
            mesh->p2l_ofs.push_back(mesh->p2l_ofs.back() + 1);
            mesh->l2c_ofs.push_back(mesh->l2c_ofs.back() + sizeof...(vertices));
            for (const auto& v : {vertices...}) {
                int i = v2i(v);
                assert(0 <= 0 && i < mesh->vertices.size() && "invalid vertex index");
                mesh->corners.append().set("vertex", i);
            }
            mesh->polygons.append();
            return Polygon(mesh, p);
        }

        void addLoop(Polygon p, std::initializer_list<int> vertices) {
            const int n = vertices.size();
            dirty = true;
            int li = mesh->p2l_ofs[p.index() + 1];
            for (int k = p.index() + 1; k < mesh->p2l_ofs.size(); ++ k)
                ++mesh->p2l_ofs[k];
            mesh->loops.insert(li, 1);
            int ci = mesh->l2c_ofs[li];
            mesh->l2c_ofs.insert(mesh->l2c_ofs.begin() + li + 1, ci);
            for (int k = li + 1; k < mesh->l2c_ofs.size(); ++ k)
                mesh->l2c_ofs[k] += n;
            mesh->corners.insert(ci, n);
            auto d = mesh->corners.property<int>("vertex").data();
            auto vi = vertices.begin();
            for (int i = 0; i < n; ++ i) {
                d[ci + i] = *vi;
                ++vi;
            }
        }
    };

    Mutator beginEdit() {
        return Mutator(this);
    }
};

inline auto Vertex::corners() const noexcept {
    int b = m->v2c_ofs[v], e = m->v2c_ofs[v + 1];
    auto mesh = m;
    return mapRange(b, e, [mesh](int i) { return Corner(mesh, mesh->v2c_idx[i]); });
}

inline Vertex Corner::vertex() const noexcept { return Vertex(m, m->c2v()[c]); }
inline Corner Corner::next() const noexcept { return Corner(m, m->c_next[c]); }
inline Corner Corner::prev() const noexcept { return Corner(m, m->c_prev[c]); }
inline Corner Corner::opp() const noexcept { return Corner(m, m->c_opp[c]); }

inline auto Loop::corners() const noexcept {
    int b = m->l2c_ofs[l], e = m->l2c_ofs[l + 1];
    auto mesh = m;
    return mapRange(b, e, [mesh](int i) { return Corner(mesh, i); });
}

inline auto Polygon::loops() const noexcept {
    int b = m->p2l_ofs[p], e = m->p2l_ofs[p + 1];
    auto mesh = m;
    return mapRange(b, e, [mesh](int i) { return Loop(mesh, i); });
}

inline auto Polygon::corners() const noexcept {
    struct Flat {
        const SurfaceMesh* m;
        int p;
        struct It {
            const SurfaceMesh* m;
            int li, lc, le;  // [li .. le)
            bool operator!=(const It& o) const {
                return li != o.li || lc != o.lc;
            }
            Corner operator*() const { return Corner(m, m->l2c_ofs[li] + lc); }
            It& operator++() {
                int b = m->l2c_ofs[li], e = m->l2c_ofs[li + 1];
                if (++lc < (e - b)) return *this;
                // advance to next non-empty loop
                do {
                    ++li;
                    lc = 0;
                } while (li < le && m->l2c_ofs[li] == m->l2c_ofs[li + 1]);
                return *this;
            }
        };
        It begin() const {
            int lb = m->p2l_ofs[p], le = m->p2l_ofs[p + 1];
            while (lb < le && m->l2c_ofs[lb] == m->l2c_ofs[lb + 1]) ++lb;
            return {m, lb, 0, le};
        }
        It end() const {
            int le = m->p2l_ofs[p + 1];
            return {m, le, 0, le};
        }
    };
    return Flat{m, p};
}

}  // namespace geom
}

#endif  // INC_HOTFISH_GEOMETRY_HPP
