#ifndef INC_HOTFISH_GEOMETRY_HPP
#define INC_HOTFISH_GEOMETRY_HPP

#include <set>
#include <vector>
#include <iterator>
#include <cassert>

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

struct VertexData {
    std::vector<Vec3> positions;
    std::vector<Vec3> c_normals;  // associated with corners
    std::vector<Vec2> c_uvs;      // associated with corners
};

// polygon topology (compressed sparse row layout)
struct SurfaceMeshData : public VertexData {
    static constexpr int INVALID = -1;

    std::vector<int> f2l_ofs;     // len = F+1; face f's loops at indices [f2l_ofs[f], f2l_ofs[f+1]]
    std::vector<int> l2c_ofs;     // len = L+1; loop l's corners at indices [l2c_ofs[l], l2c_ofs[l+1]]
    std::vector<int> c2v;         // vertex index per corner

    SurfaceMeshData() {
        f2l_ofs.push_back(0);
        l2c_ofs.push_back(0);
    }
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
class Face;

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
    friend class Face;

    const SurfaceMesh* m{};
    int v{-1};
    constexpr Vertex(const SurfaceMesh* m, int v) : m(m), v(v) {}

public:
    constexpr int index() const noexcept { return v; }
    auto corners() const noexcept;
};

class Corner {
    friend struct SurfaceMesh;
    friend class Vertex;
    friend class Loop;
    friend class Face;

    const SurfaceMesh* m{};
    int c {-1};
    constexpr Corner(const SurfaceMesh* m, int c) : m(m), c(c) {}

   public:
    constexpr int index() const noexcept { return c; }
    inline Vertex vertex() const noexcept;
    inline Corner next() const noexcept;
    inline Corner prev() const noexcept;
    inline Corner opp() const noexcept;
    inline const Vec3& normal() const noexcept;
    inline const Vec2& uv() const noexcept;
};

class Loop {
    friend struct SurfaceMesh;
    friend class Vertex;
    friend class Corner;
    friend class Face;

    const SurfaceMesh* m{};
    int l{-1};
    Loop(const SurfaceMesh* m, int l) : m(m), l(l) {}

public:
    constexpr int index() const noexcept { return l; }
    auto corners() const noexcept;
};

class Face {
    friend struct SurfaceMesh;
    friend class Vertex;
    friend class Corner;
    friend class Loop;

    const SurfaceMesh* m{};
    int f{-1};
    Face(const SurfaceMesh* m, int f) : m(m), f(f) {}

public:
    constexpr int index() const noexcept { return f; }
    auto loops() const noexcept;
    auto corners() const noexcept;
};

struct SurfaceMesh : SurfaceMeshData {
    friend class Vertex;
    friend class Corner;
    friend class Loop;
    friend class Face;
    // vertex -> incident corners
    std::vector<int> v2c_ofs; // len = V+1
    std::vector<int> v2c_idx; // len = C (number of corners)
    // packed halfedges via corners
    std::vector<int> c_next;  // len = C; next corner in face loop
    std::vector<int> c_prev;  // len = C; previous corner in face loop
    std::vector<int> c_opp;   // len = C; opposite corner across edge (or INVALID)
    std::vector<int> v2c_any; // len = V; one of the corners at v

    SurfaceMesh(const SurfaceMesh& other) = default;
    SurfaceMesh(const SurfaceMeshData& data);
    SurfaceMesh() : SurfaceMeshData() {
        v2c_ofs.push_back(0);
    }

    const SurfaceMeshData& operator ()() const { return *this; }
    void rebuildConnectivity();

    int numVertices() const { return std::size(positions); }
    int numFaces() const { return std::size(f2l_ofs) - 1; }
    int numLoops() const { return std::size(l2c_ofs) - 1; }
    int numCorners() const { return std::size(c2v); }
    Vertex vertex(int v) const { return Vertex(this, v); }
    Corner corner(int c) const { return Corner(this, c); }
    Loop loop(int l) const { return Loop(this, l); }
    Face face(int f) const { return Face(this, f); }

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
            mesh->positions.push_back(p);
            mesh->v2c_ofs.push_back(
                mesh->v2c_ofs.empty() ? 0 : mesh->v2c_ofs.back());
            mesh->v2c_any.push_back(SurfaceMeshData::INVALID);
            return Vertex(mesh, int(mesh->positions.size()) - 1);
        }

        template <typename It>
        auto addVertices(It begin, It end) {
            int i0 = mesh->positions.size();
            mesh->positions.insert(mesh->positions.end(), begin, end);
            int i1 = mesh->positions.size();
            int n = i1 - i0;
            // new vertices have no corners yet
            int ci = mesh->v2c_ofs.empty() ? 0 : mesh->v2c_ofs.back();
            mesh->v2c_ofs.insert(mesh->v2c_ofs.end(), n, ci);
            mesh->v2c_any.insert(mesh->v2c_any.end(), n, INVALID);
            return mapRange(i0, i1, [this](int i) { return Vertex(mesh, i); });
        }

        template <typename... Args>
        Face addFace(Args&&... vertices) {
            dirty = true;
            int f = mesh->f2l_ofs.size() - 1;
            mesh->f2l_ofs.push_back(mesh->f2l_ofs.back() + 1);
            mesh->l2c_ofs.push_back(mesh->l2c_ofs.back() + sizeof...(vertices));
            for (const auto& v : {vertices...}) {
                int i = v2i(v);
                assert(0 <= 0 && i < mesh->positions.size() && "invalid vertex index");
                mesh->c2v.push_back(v2i(v));
                mesh->c_normals.push_back(Vec3{});
                mesh->c_uvs.push_back(Vec2{});
            }
            return Face(mesh, f);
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

inline Vertex Corner::vertex() const noexcept { return Vertex(m, m->c2v[c]); }
inline Corner Corner::next() const noexcept { return Corner(m, m->c_next[c]); }
inline Corner Corner::prev() const noexcept { return Corner(m, m->c_prev[c]); }
inline Corner Corner::opp() const noexcept { return Corner(m, m->c_opp[c]); }
inline const Vec3& Corner::normal() const noexcept { return m->c_normals[c]; }
inline const Vec2& Corner::uv() const noexcept { return m->c_uvs[c]; }

inline auto Loop::corners() const noexcept {
    int b = m->l2c_ofs[l], e = m->l2c_ofs[l + 1];
    auto mesh = m;
    return mapRange(b, e, [mesh](int i) { return Corner(mesh, i); });
}

inline auto Face::loops() const noexcept {
    int b = m->f2l_ofs[f], e = m->f2l_ofs[f + 1];
    auto mesh = m;
    return mapRange(b, e, [mesh](int i) { return Loop(mesh, i); });
}

inline auto Face::corners() const noexcept {
    struct Flat {
        const SurfaceMesh* m;
        int f;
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
            int lb = m->f2l_ofs[f], le = m->f2l_ofs[f + 1];
            while (lb < le && m->l2c_ofs[lb] == m->l2c_ofs[lb + 1]) ++lb;
            return {m, lb, 0, le};
        }
        It end() const {
            int le = m->f2l_ofs[f + 1];
            return {m, le, 0, le};
        }
    };
    return Flat{m, f};
}

}  // namespace geom
}

#endif  // INC_HOTFISH_GEOMETRY_HPP
