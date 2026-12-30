// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Mesh topology, spatial indexing, and geometry processing utilities.

#ifndef INC_HOTFISH_GEOMETRY_HPP
#define INC_HOTFISH_GEOMETRY_HPP

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeindex>
#include <unordered_map>
#include <vector>
#include <hotfish/linalg.hpp>
#include <hotfish/platform.hpp>
#include <hotfish/dynstruct.hpp>

namespace hotfish {
class Device;
namespace tensor {
class Expr;
class Tensor;
class TensorView;
}  // namespace tensor

/**
 * \namespace hotfish::geom
 * \brief Classes for manipulating geometry using high-level abstractions (polygon, edge, loop, corner)
 *
 * This namespace implements @ref hotfish::geom::PolygonMesh, which is a container for complex geometry.
 * The geometry is stored in a relatively efficient sparse row layout, and supports dynamic properties
 * for vertices, corners, edges, loops, and polygons through the @ref hotfish::DynamicAttributeSet class.
 * Surface meshes do not support non-manifold topology (that is, every edge must have at most two
 * incident polygons). An overview of the definitions used is given in the diagram below.
 *
 * \image html surface-geometry.svg "Surface Geometry Definitions and Conventions" width=80%
 *
 * For a worked solid edit and distance field, see [Cut a solid and sample its surface](geometry.md).
 *
 * ----------------------------------------------------------------------------
 * \section topo_primitives Topological primitives
 *
 * \subsection topo_vertex Vertex
 * A **vertex** represents a unique point in 3-space shared by one or more corners.
 * - Each vertex \f$v_i\f$ has a position \f$\mathbf{p}(v_i)\in\mathbb{R}^3\f$.
 * - Let \f$C(v_i)\f$ be the set of corners incident to \f$v_i\f$.
 * - In a 2-manifold surface the incident faces around \f$v_i\f$ form either
 *   (i) one cyclic fan (interior vertex) or (ii) one open fan bounded by the boundary (boundary vertex).
 *
 * See @ref hotfish::geom::Vertex
 *
 * \subsection topo_corner Corner
 * A **corner** is the atomic oriented unit: the association of one polygon, one loop of that polygon,
 * and one vertex at a single position on the polygon boundary.
 * - Each corner \f$c\f$ belongs to exactly one polygon \f$f(c)\f$ and one loop \f$l(c)\f$.
 * - Each corner references exactly one vertex \f$v(c)\f$.
 * - Corners in a loop form a simple directed cycle via
 *   \f$c_{\mathrm{next}}(c)\f$ and \f$c_{\mathrm{prev}}(c)\f$ with \f$c_{\mathrm{prev}}(c_{\mathrm{next}}(c))=c\f$.
 * - (Manifold) A corner has at most one **opposite corner** \f$c_{\mathrm{opp}}(c)\f$ such that
 *   \f[
 *     v\!\left(c_{\mathrm{opp}}(c)\right) = v\!\left(c_{\mathrm{next}}(c)\right),\qquad
 *     v\!\left(c_{\mathrm{next}}\!\left(c_{\mathrm{opp}}(c)\right)\right) = v(c).
 *   \f]
 *
 * See @ref hotfish::geom::Corner
 *
 * \subsection topo_loop Loop
 * A **loop** is one boundary component of a polygon: an ordered cyclic sequence of \f$\ge 3\f$ corners.
 * - Each loop \f$l\f$ is associated with exactly one polygon \f$f(l)\f$.
 * - There exists a minimal \f$k\ge 3\f$ and a corner \f$c_0\in l\f$ such that \f$c_{\mathrm{next}}^{\,k}(c_0)=c_0\f$.
 * - The vertices of consecutive corners are distinct: \f$v(c)\neq v(c_{\mathrm{next}}(c))\f$ for all \f$c\in l\f$.
 * - Orientation convention: outer loops wind CCW (front-facing); inner loops (holes) wind CW.
 *
 * See @ref hotfish::geom::Loop
 *
 * \subsection topo_polygon Polygon (Face)
 * A **polygon** is a planar region bounded by one outer loop and zero or more inner loops (holes).
 * - Let \f$L(f)=\{\,l_0,\ldots,l_n\,\}\f$ be the disjoint loops of polygon \f$f\f$, with \f$l_0\f$ the outer loop.
 * - The oriented boundary of \f$f\f$ is
 *   \f[
 *     \partial f \;=\; l_0 \;-\; \sum_{i=1}^{n} l_i ,
 *   \f]
 *   which preserves the front-face orientation.
 *
 * See @ref hotfish::geom::Polygon
 *
 * \subsection topo_edge Edge
 * An **edge** is the undirected connection between two distinct vertices that are consecutive along one or more loops.
 * - For an unordered pair \f$e=\{v_a,v_b\}\f$, the edge corresponds to the set
 *   \f[
 *     E(e)=\bigl\{(c,\,c_{\mathrm{next}}(c))\; \big|\;
 *       \{\,v(c),\,v(c_{\mathrm{next}}(c))\,\}=\{v_a,v_b\}\bigr\}.
 *   \f]
 * - In a 2-manifold surface, each edge is incident to either one polygon (boundary edge) or two polygons (interior edge);
 *   hence each corner has at most one opposite corner across the edge.
 *
 * See @ref hotfish::geom::Edge
 * 
 * ----------------------------------------------------------------------------
 * \section manifold_cond Surface manifold condition
 * A polygonal surface mesh \f$M=(V,C,L,F)\f$ is a (possibly with boundary) **2-manifold** iff:
 * 1. (**Edge incidence**) Every topological edge is incident to at most two polygons.
 * 2. (**Vertex neighborhood**) For each vertex \f$v\f$, the incident faces form a single disk-like fan
 *    (interior) or a single half-disk-like fan (boundary).
 * 3. (**Loop simplicity**) Every loop is a simple, non-self-intersecting closed chain of distinct vertices.
 *
 * For **closed/watertight** manifolds (no boundary), every edge has exactly two incident polygons and
 * every boundary loop of a polygon must coincide (with opposite orientation) with a loop of an adjacent polygon.
 *
 * ----------------------------------------------------------------------------
 * \section mesh_data As-stored data
 * See @ref hotfish::geom::PolygonMeshData for details of how surfaces are stored internally.
 *  The following symbolic links are used in the implementation.
 * - Corner navigation: `c_next[c]`, `c_prev[c]`, optional `c_opp[c]`
 * - Corner → Vertex:  `c2v[c]`
 * - Face → Loops:     CSR offsets `f2l_ofs[f..f+1)` indexing loop ids
 * - Loop → Corners:   CSR offsets `l2c_ofs[l..l+1)` indexing corner ids
 * - Vertex → Corners: CSR offsets `v2c_ofs[v..v+1)` with indices in `v2c_idx`
 * - Per-corner attributes: `c_uvs[c]`, `c_normals[c]`, etc.
 *
 * ----------------------------------------------------------------------------
 * \section ownership Ownership & containment
 * \htmlonly
 * <table>
 *   <tr><th>Entity</th><th>Owned by</th><th>Contains</th><th>Key links</th></tr>
 *   <tr><td>Polygon</td><td>—</td><td>One or more Loops</td><td>f2l_ofs</td></tr>
 *   <tr><td>Loop</td><td>One Polygon</td><td>&ge;3 Corners</td><td>l2c_ofs, c_next, c_prev</td></tr>
 *   <tr><td>Corner</td><td>One Loop</td><td>One Vertex</td><td>c2v, c_next, c_prev, c_opp</td></tr>
 *   <tr><td>Vertex</td><td>—</td><td>Referenced by &ge;1 Corners</td><td>v2c_ofs, v2c_idx</td></tr>
 *   <tr><td>Edge</td><td>Implicit</td><td>Pairs of adjacent corners</td><td>derived via c_opp</td></tr>
 * </table>
 * \endhtmlonly
 *
 * ----------------------------------------------------------------------------
 * \section notes Notes
 * - Polygons with holes are supported: inner loops wind CW. This is compatible with the manifold rule.
 * - For closed meshes, every edge must have exactly two incident polygons (no boundary).
 * - UVs, normals, and other attributes are stored per corner and are averaged/processed within a sheet
 *   defined by the opposite-corner pairing (no averaging across non-manifold splits).
 *
 * @see hotfish::geom::PolygonMesh
 */
namespace geom {

using linalg::Vec4f;
using linalg::Vec3f;
using linalg::Vec2f;
using linalg::Vec3i;
using linalg::Vec2i;

/// @brief Generic template for a fuzzy key
/// @tparam T Type of value being hashed
template <typename T>
struct FuzzyKey {
    /// @brief Stored value
    T value;
    /// @brief Construct with a value
    FuzzyKey(const T& v) : value(v) {}
    /// @brief Equality
    std::size_t hash() const { return std::hash<T>()(value); }
    /// @brief Hash
    bool operator == (const FuzzyKey& other) const { return value == other.value; }
};

namespace {
    template <typename T>
    struct FuzzyHash {
        std::size_t operator ()(const T& obj) const { return obj.hash(); }
    };
}

/// @brief Fuzzy hashable key for floats
template<> struct FuzzyKey<float> {
    std::size_t key; ///< hash key
    /// @brief Construct with a floating point value
    FuzzyKey(const float& v) {
        if (v == 0.0f) {
            key = 0;
        } else {
            int exp;
            float m = std::frexp(v, &exp);
            float sm = std::ldexp(std::copysign(1.0f, m), 0);
            key = static_cast<size_t>(std::lround(std::fabs(m) * 1e5f));
            if (m < 0) key |= 1ull << 31;
            key |= exp << 18;
        }
    }
    /// @brief Equality
    bool operator == (const FuzzyKey& other) const { return key == other.key; }
    /// @brief Hash
    std::size_t hash() const { return std::hash<std::size_t>()(key); }
};

/// @brief Fuzzy key for `Vec2f`
template<> struct FuzzyKey<Vec2f> {
private:
    FuzzyKey<float> x, y;
public:
    /// @brief Construct from a vector
    FuzzyKey(const Vec2f& v) : x(v.x), y(v.y) {}
    /// @brief Equality
    bool operator==(const FuzzyKey& other) const {
        return x == other.x && y == other.y;
    }
    /// @brief Hash
    std::size_t hash() const {
        return hashmix(x.hash(), y.hash());
    }
};

/// @brief Fuzzy hashable key for `Vec3f`
template<> struct FuzzyKey<Vec3f> {
private:
    FuzzyKey<float> x, y, z;
public:
    /// @brief Construct from a vector
    FuzzyKey(const Vec3f& v) : x(v.x), y(v.y), z(v.z) {}
    /// @brief Equality
    bool operator==(const FuzzyKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
    /// @brief Hash
    std::size_t hash() const {
        return hashmix(x.hash(), y.hash(), z.hash());
    }
};

/// @brief Fuzzy hashable key for `Vec4f`
template <> struct FuzzyKey<Vec4f> {
private:
    FuzzyKey<float> x, y, z, w;
public:
    /// @brief Construct from a vector
    FuzzyKey(const Vec4f& v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
    /// @brief Equality
    bool operator==(const FuzzyKey& other) const {
        return x == other.x && y == other.y && z == other.z && w == other.w;
    }
    /// @brief Hash
    std::size_t hash() const {
        return hashmix(x.hash(), y.hash(), z.hash());
    }
};

/// @brief Fuzzy hashable key for a tuple
template <typename... Elements>
struct FuzzyTupleKey {
private:
    std::tuple<FuzzyKey<Elements>...> key;
public:
    /// @brief Construct from a variable set of parameters
    FuzzyTupleKey(Elements ...args) : key(FuzzyKey<Elements>(args)...) {}
    /// @brief Construct from a tuple
    FuzzyTupleKey(const std::tuple<Elements...>& t) : key(wraptuple(t, std::index_sequence_for<Elements...>{})) {}
    /// @brief Equality
    bool operator ==(const FuzzyTupleKey& other) const {
        return key == other.key;
    }
    /// @brief Hash
    std::size_t hash() const {
        return makehash(std::index_sequence_for<Elements...>{});
    }
private:
    template <std::size_t... Is>
    std::size_t makehash(std::index_sequence<Is...>) const {
        std::size_t seed = 0;
        ((seed ^= std::get<Is>(key).hash() + 0x9e3779b9 + (seed << 6) + (seed >> 2)), ...);
        return seed;
    }
    template <std::size_t... Is>
    std::tuple<FuzzyKey<Elements>...> wraptuple(const std::tuple<Elements...>& t, std::index_sequence<Is...>) {
        return std::tuple<FuzzyKey<Elements>...> { FuzzyKey<Elements>{ std::get<Is>(t) }... };
    }
};

/// @brief Fuzzy-compare two values, returning `true` if they are equivalent
template <typename T>
inline bool fuzzy_equal(const T& a, const T& b) {
    return FuzzyKey<T>(a) == FuzzyKey<T>(b);
}

namespace {
    struct DerefIterator {
        template <typename It>
        typename It::value_type operator ()(It it) const {
            return *it;
        }
    };
    struct Identity {
        template <typename T>
        T&& operator ()(T&& t) { return t; }
    };
    template <typename Input, typename Output>
    struct AutoConv {
        Output&& operator ()(Input&& x) { return x; }
    };
}

/// @brief A fuzzy map from inputs to transformed outputs
/// @tparam Input 
/// @tparam Output 
/// @tparam Transformer 
template <typename Input, typename Output, typename Transformer>
struct FuzzyMap {
private:
    using Key = std::decay_t<decltype(FuzzyTupleKey(std::declval<const Input&>()))>;
    std::unordered_map<Key, Output, FuzzyHash<Key>> map;
    Transformer transform;
public:
    /// @brief Construct with a transformer
    /// @param t Transform function
    FuzzyMap(Transformer t = AutoConv<Input, Output>()) : transform(t) {}
    /// @brief Get the output corresponding to an input, or transform it
    /// @param in Input
    /// @return Transformed input
    const Output& get(const Input& in) {
        Key key = FuzzyTupleKey(in);
        auto it = map.find(key);
        if (it == map.end())
            it = map.emplace(key, transform(in)).first;
        return it->second;
    }
};

/// @brief A list of fuzzily-unique items
/// @tparam Item Items in the list
template <typename Item>
struct FuzzyList {
private:
    using Key = std::decay_t<decltype(FuzzyTupleKey(std::declval<const Item&>()))>;
    std::vector<Item> items;
    std::unordered_map<Key, int, FuzzyHash<Key>> map;
public:
    /// @brief Beginning of the list
    auto begin() const { return items.begin(); }
    /// @brief End of the list
    auto end() const { return items.end(); }
    /// @brief Size of the list
    auto size() const { return items.size();}

    /// @brief Get the index of an item in the list
    /// @param item Item to find
    /// @return Index of the item
    int getIndex(const Item& item) {
        Key key = FuzzyTupleKey(item);
        auto it = map.find(key);
        if (it == map.end()) {
            it = map.emplace(key, items.size()).first;
            items.emplace_back(item);
        }
        return it->second;
    }
};

/// Transform and write each distinct decoded value once, comparing fuzzy keys.
/// Return a pair of input and output iterators for every input item, including duplicates.
template<typename InputIterator, typename OutputIterator, typename Decode = DerefIterator, typename Transform = Identity>
inline auto transform_fuzzy_unique(InputIterator begin, InputIterator end, OutputIterator out, Decode decode = Decode(), Transform transform = Transform()) {
    using Decoded = std::invoke_result_t<Decode&, InputIterator>;
    using KeyRaw = decltype(FuzzyTupleKey(std::declval<const Decoded&>()));
    using Key = std::decay_t<KeyRaw>;
    std::unordered_map<Key, OutputIterator, FuzzyHash<Key>> map;
    std::vector<std::tuple<InputIterator, OutputIterator>> result;
    for (auto it = begin; it != end; ++ it) {
        Decoded item = decode(it);
        Key key = FuzzyTupleKey(item);
        auto [pos, inserted] = map.try_emplace(key, out);
        if (inserted) *out++ = transform(item);
        result.emplace_back(it, pos->second);
    }
    return result;
}

/// @brief Boolean wrapper
/// This structure primarily exists to avoid the std::vector<bool> specialization 
struct Boolean {
    /// @brief Value storage (0 = false, 1 = true)
    char value;
    /// Initialize the stored Boolean representation to false.
    Boolean() : value(0) {}
    /// @brief Initialize `false` if `v` == 0, `true` otherwise.
    /// @param v Initializer
    Boolean(char v) : value(v != 0 ? 1 : 0) {}
    /// @brief Initialize from a `bool` value
    /// @param v Initializer
    Boolean(bool v) : value(v ? 1 : 0) {}
    /// @brief Implicit conversion to `bool`
    operator bool() const noexcept { return value != 0; }
};

/// @brief An axis aligned bounding box
struct BoundingBox {
    /// @brief minimum coordinates
    Vec3f min;
    /// @brief maximum coordinates
    Vec3f max;
    /// @brief Initialize as invalid
    BoundingBox() : min(NAN, NAN, NAN), max(NAN, NAN, NAN) {}
    /// @brief `true` if none of the coordinates are NaN
    bool valid() const noexcept {
        return !(std::isnan(min.x) || std::isnan(min.y) || std::isnan(min.z) ||
                 std::isnan(max.x) || std::isnan(max.y) || std::isnan(max.z));
    }
    /// @brief Gets the extent of the bounding box along the x axis
    inline float xExtent() const noexcept { return max.x - min.x; }
    /// @brief Gets the extent of the bounding box along the y axis
    inline float yExtent() const noexcept { return max.y - min.y; }
    /// @brief Gets the extent of the bounding box along the z axis
    inline float zExtent() const noexcept { return max.z - min.z; }
    /// @brief Extend the bounding box to include `v`
    void extend(const Vec3f& v) {
        if (std::isnan(min.x) || min.x > v.x) min.x = v.x;
        if (std::isnan(min.y) || min.y > v.y) min.y = v.y;
        if (std::isnan(min.z) || min.z > v.z) min.z = v.z;
        if (std::isnan(max.x) || max.x < v.x) max.x = v.x;
        if (std::isnan(max.y) || max.y < v.y) max.y = v.y;
        if (std::isnan(max.z) || max.z < v.z) max.z = v.z;
    }
    /// @brief Extend the bounding box to include `v`
    BoundingBox& operator|=(const Vec3f& v) {
        extend(v);
        return *this;
    }
    /// @brief Calculate the bounding box that contains both arguments
    BoundingBox operator|(const Vec3f& v) {
        BoundingBox b = *this;
        b.extend(v);
        return b;
    }
    /// @brief Extend the bounding box to include `v`
    BoundingBox& operator|=(const BoundingBox& bb) {
        extend(bb.min);
        extend(bb.max);
        return *this;
    }
    /// @brief Calculate the bounding box that contains both arguments
    BoundingBox operator|(const BoundingBox& bb) {
        BoundingBox b = *this;
        b.extend(bb.min);
        b.extend(bb.max);
        return b;
    }
    /// @brief `true` if the bounding box contains the point
    bool contains(const Vec3f& v) const noexcept {
        return min.x <= v.x && v.x <= max.x
            && min.y <= v.y && v.y <= max.y
            && min.z <= v.z && v.z <= max.z;
    }
    /// @brief Check whether two boxes overlap, including at their boundaries.
    bool overlaps(const BoundingBox& other) const noexcept {
        return min.x <= other.max.x && other.min.x <= max.x
            && min.y <= other.max.y && other.min.y <= max.y
            && min.z <= other.max.z && other.min.z <= max.z;
    }
    /// @brief Gets the ray intersection with this bounding box, or returns
    /// `false` if there is none
    /// @param orig Origin (starting point) of the ray
    /// @param dir Direction of the ray
    /// @param tmax Maximum distance for an intersection
    /// @return A float t such that orig + t * dir is the intersection point; or
    /// std::nullopt if no such point exists
    inline std::optional<float> intersect(const Vec3f& orig, const Vec3f& dir,
                                          float tmax = 1e12) const {
        // assume dir can be any value; we’ll handle zero dir components
        float tmin = 0.0f;

        for (int axis = 0; axis < 3; ++axis) {
            float o = orig[axis];
            float d = dir[axis];
            float bmin = min[axis];
            float bmax = max[axis];

            if (std::abs(d) < 1e-12f) {
                // ray parallel to slabs: must be inside slab
                if (o < bmin || o > bmax) return std::nullopt;
            } else {
                float invD = 1.0f / d;
                float t1 = (bmin - o) * invD;
                float t2 = (bmax - o) * invD;
                if (t1 > t2) std::swap(t1, t2);
                tmin = t1 > tmin ? t1 : tmin;
                tmax = t2 < tmax ? t2 : tmax;
                if (tmin > tmax) return std::nullopt;
            }
        }

        return tmin;
    }
};

/// @brief Calculate the centroid of a bounding box
inline Vec3f centroid(const BoundingBox& bb) noexcept {
    return Vec3f((bb.min.x + bb.max.x) / 2,
                (bb.min.y + bb.max.y) / 2,
                (bb.min.z + bb.max.z) / 2);
}

namespace {

template <typename Object, typename BBoxFn>
struct BBoxCentroid {
    BBoxFn bbox;
    BBoxCentroid(BBoxFn fn = BBoxFn()) : bbox(fn) {}
    Vec3f operator ()(const Object& obj) const noexcept {
        return centroid(bbox(obj));
    }
};

template <typename Object, typename BBoxFn>
struct BBoxIntersect {
    BBoxFn bbox;
    BBoxIntersect(BBoxFn fn = BBoxFn()) : bbox(fn) {}
    std::optional<float> operator ()(const Object& obj, const Vec3f& origin, const Vec3f& dir) const noexcept {
        return bbox(obj).intersect(origin, dir);
    }
};

} // anonymous namespace

/// @brief A bounding volume hierarchy for fast hit-testing
template <typename Object>
class BoundingVolumeHierarchy {
    struct BVHNode {
        BoundingBox bb;
        std::unique_ptr<BVHNode> l, r;
        std::vector<Object> c;

        BVHNode() = default;
        BVHNode(const BVHNode& other)
            : bb(other.bb), l(other.l ? std::make_unique<BVHNode>(*other.l) : nullptr),
              r(other.r ? std::make_unique<BVHNode>(*other.r) : nullptr), c(other.c) {}

        template <typename BBoxFn>
        void update(const BBoxFn& bbox) {
            bb = BoundingBox();
            for (const auto& o : c) bb |= bbox(o);
            if (l) {
                l->update(bbox);
                bb |= l->bb;
            }
            if (r) {
                r->update(bbox);
                bb |= r->bb;
            }
        }
    };

    std::function<BoundingBox(const Object&)> bbox;
    std::function<std::optional<float>(const Object&, const Vec3f&, const Vec3f&)> isect;
    std::unique_ptr<BVHNode> root;

    template <typename BBoxFn, typename CentroidFn = BBoxCentroid<Object, BBoxFn>>
    struct Builder {
        BBoxFn bbox;
        CentroidFn centroid;
        std::vector<Object> obj;
        std::vector<Vec3f> ctr;
        std::default_random_engine gen;
        Builder(BBoxFn bbox, CentroidFn centroid)
            : bbox(bbox), centroid(centroid), gen(std::random_device()()) { }

        float quickselect(int i0, int i1, int j, int k) {
            // pick a pivot for quickselect to find the median
            std::uniform_int_distribution<> d(i0, i1);
            int p1 = d(gen), p2 = d(gen), p3 = d(gen);
            float x1 = ctr[p1][j], x2 = ctr[p2][j], x3 = ctr[p3][j];
            if (x1 > x2) { std::swap(x1, x2); std::swap(p1, p2); }
            if (x2 > x3) { std::swap(x2, x3); std::swap(p2, p3); }
            if (x1 > x2) { std::swap(x1, x2); std::swap(p1, p2); }
            // pivot is p2, pivot value is x2
            std::swap(obj[p2], obj[i1]); std::swap(ctr[p2], ctr[i1]);
            int si = i0;
            for (int i = i0; i < i1; ++ i) {
                if (ctr[i][j] < x2) {
                    std::swap(obj[si], obj[i]); std::swap(ctr[si], ctr[i]);
                    ++si;
                }
            }
            std::swap(obj[si], obj[i1]); std::swap(ctr[si], ctr[i1]);
            if (k == si)
                return ctr[k][j];
            else if (k < si)
                return quickselect(i0, si - 1, j, k);
            else
                return quickselect(si + 1, i1, j, k);
        }

        std::unique_ptr<BVHNode> split(int i0, int i1) {
            auto n = std::make_unique<BVHNode>();
            if (i1 - i0 < 6) {
                std::copy(obj.begin() + i0, obj.begin() + i1 + 1, std::back_inserter(n->c));
                n->update(bbox);
                return n;
            }
#ifndef NDEBUG
            auto tbb = BoundingBox();
            for (int i = i0; i <= i1; ++ i)
                tbb |= ctr[i];
            if (tbb.xExtent() < 1e-7 && tbb.yExtent() < 1e-7 && tbb.zExtent() < 1e-7) {
                throw std::logic_error("degenerate geometry");
            }
#endif
            for (int i = i0; i <= i1; ++ i)
                n->bb |= bbox(obj[i]);
            int j = 0;
            if (n->bb.yExtent() > n->bb.xExtent())
                if (n->bb.zExtent() > n->bb.yExtent()) j = 2; else j = 1;
            else
                if (n->bb.zExtent() > n->bb.xExtent()) j = 2; else j = 0;
            int k = (i1 + i0) / 2;
            float med = quickselect(i0, i1, j, k);
            // after quickselect, we are guaranteed that x(i): i \in [i0, k] <= med and x(i): i \in [k + 1, i1] >= med
            n->l = split(i0, k);
            n->r = split(k + 1, i1);
            return n;
        }
    };

    bool intersectNode(const BVHNode* node, const Vec3f& orig, const Vec3f& dir,
                       float& bestT, const Object*& bestObj) const {
        // Leaf?
        if (node->l == nullptr && node->r == nullptr) {
            for (const auto& o : node->c) {
                auto t = isect(o, orig, dir);
                if (t && t.value() >= 0.0f && t.value() < bestT) {
                    bestT = t.value();
                    bestObj = &o;
                }
            }
            return bestObj != nullptr;
        }

        // Internal node: test children near-to-far
        const BVHNode* c0 = node->l.get();
        const BVHNode* c1 = node->r.get();

        std::optional<float> t0 = {}, t1 = {};
        if (c0 != nullptr) t0 = c0->bb.intersect(orig, dir, bestT);
        if (c1 != nullptr) t1 = c1->bb.intersect(orig, dir, bestT);

        // visit nearer first
        if (t0 && t1) {
            if (t0.value() < t1.value()) {
                intersectNode(c0, orig, dir, bestT, bestObj);
                // bestT might have improved, so re-test second against new bestT
                if (t1.value() < bestT) intersectNode(c1, orig, dir, bestT, bestObj);
            } else {
                intersectNode(c1, orig, dir, bestT, bestObj);
                if (t0.value() < bestT) intersectNode(c0, orig, dir, bestT, bestObj);
            }
        } else if (t0) {
            intersectNode(c0, orig, dir, bestT, bestObj);
        } else if (t1) {
            intersectNode(c1, orig, dir, bestT, bestObj);
        }

        return bestObj != nullptr;
    }

    template <typename Visitor>
    void visitOverlaps(const BVHNode& node, const BoundingBox& query, Visitor& visitor) const {
        if (!node.bb.overlaps(query))
            return;
        for (const auto& object : node.c)
            if (bbox(object).overlaps(query))
                visitor(object);
        if (node.l)
            visitOverlaps(*node.l, query, visitor);
        if (node.r)
            visitOverlaps(*node.r, query, visitor);
    }

    static double boxDistanceSquared(const BoundingBox& box, const Vec3f& point) {
        double distance = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const double delta = std::max({double(box.min[axis]) - point[axis],
                                           double(point[axis]) - box.max[axis], 0.0});
            distance += delta * delta;
        }
        return distance;
    }

    template <typename Distance>
    void nearest(const BVHNode& node, const Vec3f& point, double& best, const Distance& distance) const {
        for (const auto& object : node.c)
            best = std::min(best, distance(object, point));
        const BVHNode* first = node.l.get();
        const BVHNode* second = node.r.get();
        const double missing = std::numeric_limits<double>::infinity();
        double a = first ? boxDistanceSquared(first->bb, point) : missing;
        double b = second ? boxDistanceSquared(second->bb, point) : missing;
        if (b < a) {
            std::swap(first, second);
            std::swap(a, b);
        }
        if (a < best) nearest(*first, point, best, distance);
        if (b < best) nearest(*second, point, best, distance);
    }

public:
    /// @brief Construct using the center and ray intersection of each object's bounding box.
    template <typename Iterator, typename BBoxFn>
    BoundingVolumeHierarchy(Iterator begin, Iterator end, BBoxFn bbox)
        : BoundingVolumeHierarchy(begin, end, bbox, BBoxCentroid<Object, BBoxFn>(bbox)) {}

    /// @brief Construct using a custom centroid and the bounding box for ray intersection.
    template <typename Iterator, typename BBoxFn, typename CentroidFn>
    BoundingVolumeHierarchy(Iterator begin, Iterator end, BBoxFn bbox, CentroidFn centroid)
        : BoundingVolumeHierarchy(begin, end, bbox, centroid, BBoxIntersect<Object, BBoxFn>(bbox)) {}

    /// @brief Construct a bounding volume hierarchy from a range of objects
    /// @param begin First object
    /// @param end Iterator after the last object
    /// @param bbox Callable with signature `BoundingBox (const Object&)` returning the
    /// bounding box of an object
    /// @param centroid Callable with signature `Vec3f (const Object&)` returning the
    /// centroid of an object
    /// @param intersect Callable with signature 
    /// `std::optional<float> (const Object& obj, const Vec3f& origin, const Vec3f& direction)`
    /// returning the closest intersection with `obj` (if one exists).
    template <typename Iterator, typename BBoxFn, typename CentroidFn, typename IntersectFn>
    BoundingVolumeHierarchy(Iterator begin, Iterator end, BBoxFn bbox,
                            CentroidFn centroid, IntersectFn intersect)
        : bbox([bbox](const Object& obj) { return bbox(obj); }),
          isect(
            [intersect](const Object& obj, const Vec3f& origin, const Vec3f& dir) {
                return intersect(obj, origin, dir);
            }) {
        const int n = std::distance(begin, end);
        auto b = Builder<BBoxFn, CentroidFn>(bbox, centroid);
        b.obj.reserve(n);
        b.ctr.reserve(n);
        for (auto it = begin; it != end; ++it) {
            b.obj.push_back(*it);
            b.ctr.push_back(centroid(*it));
        }
        if (n > 0)
            root = b.split(0, n - 1);
    }

    /// @brief Copy constructor
    BoundingVolumeHierarchy(const BoundingVolumeHierarchy& other)
        : bbox(other.bbox), isect(other.isect),
          root(other.root ? std::make_unique<BVHNode>(*other.root) : nullptr) {}

    /// @brief Move constructor
    BoundingVolumeHierarchy(BoundingVolumeHierarchy&&) noexcept = default;

    /// @brief Recompute node bounds after the objects have moved.
    void refit() {
        if (root)
            root->update(bbox);
    }

    /// @brief Call the visitor for each object whose bounds overlap the query.
    template <typename Visitor>
    void visitOverlaps(const BoundingBox& query, Visitor&& visitor) const {
        if (root)
            visitOverlaps(*root, query, visitor);
    }

    /// Return the minimum squared Euclidean distance, or infinity for an empty hierarchy.
    /// The distance callback takes an object and the query point.
    template <typename Distance>
    double nearestDistanceSquared(const Vec3f& point, const Distance& distance) const {
        double best = std::numeric_limits<double>::infinity();
        if (root)
            nearest(*root, point, best, distance);
        return best;
    }

    /// @brief Finds the closest intersection and returns the object and the distance
    /// @param origin Origin of the intersecting ray
    /// @param dir Direction of the intersecting
    /// @param tmax Maximum distance from the origin for an intersection to be found
    /// @return `std::nullopt` if there is no intersection, otherwise a pair consisting
    /// of the intersected object and the distance from the origin
    std::optional<std::pair<const Object&, float>> intersect(const Vec3f& origin, const Vec3f& dir,
                                                             float tmax = 1e12f) const {
        if (root == nullptr) return std::nullopt;
        if (!root->bb.intersect(origin, dir, tmax)) return std::nullopt;
        const Object* obj = nullptr;
        float t = tmax;
        if (!intersectNode(root.get(), origin, dir, t, obj) || obj == nullptr)
            return std::nullopt;
        return std::pair<const Object&, float>{*obj, t};
    }
};

/// @brief Helper class to iterate over related geometric structures using their indices
/// @tparam Indexed Type of structure being iterated over
/// @tparam MapFn Functor to map an index to the required structure type or proxy
template <typename Indexed, typename MapFn>
struct IndexIterator {
    /// @brief Iterator pattern - values iterated over
    using value_type = Indexed;
    /// @brief Iterator pattern - difference between two iterators
    using difference_type = int;
    /// @brief Iterator pattern - pointer to value
    using pointer = value_type*;
    /// @brief Iterator pattern - reference to value
    using reference = const value_type&;
    /// @brief Iterator category
    using iterator_category = std::random_access_iterator_tag;

    /// @brief index of the element
    int i {};
    /// @brief Functor to map elements to desired structure or proxy
    MapFn map {};
    /// @brief Current element being pointed to
    Indexed cur {};

    /// @brief Initialize from an index and a mapping function
    /// @param i Element index
    /// @param map Mapping function
    IndexIterator(int i, const MapFn& map = MapFn()) : i(i), map(map), cur(map(i)) {}
    /// @return Reference to the current element
    reference operator *() const { return cur; }
    /// @return Pointer to the current element
    pointer operator ->() { return &cur; }
    /// @brief Move to the next element
    IndexIterator& operator ++() { ++i; cur = map(i); return *this; }
    /// @brief Move to the next element
    IndexIterator operator ++(int) { auto tmp = *this; ++(*this); return tmp; }
    /// @brief Move to the previous element
    IndexIterator& operator --() { --i; cur = map(i); return *this; }
    /// @brief Move to the previous element
    IndexIterator operator --(int) { auto tmp = *this; --(*this); return tmp; }
    /// @brief Skip `n` elements
    IndexIterator& operator += (difference_type n) { i += n; cur = map(i); return *this; }
    /// @brief Skip backward `n` elements
    IndexIterator& operator -= (difference_type n) { i -= n; cur = map(i); return *this; }
    /// @return True if the iterators point to the same element
    friend bool operator ==(const IndexIterator& a, const IndexIterator& b) { return a.i == b.i; }
    /// @return False if the iterators point to the same element
    friend bool operator !=(const IndexIterator& a, const IndexIterator& b) { return a.i != b.i; }
    /// @return True if `a` comes before `b`
    friend bool operator <(const IndexIterator& a, const IndexIterator& b) { return a.i < b.i; }
    /// @return True if `a` comes after `b`
    friend bool operator >(const IndexIterator& a, const IndexIterator& b) { return a.i > b.i; }
    /// @return True if `a` comes before or is at the same position as `b`
    friend bool operator <=(const IndexIterator& a, const IndexIterator& b) { return a.i <= b.i; }
    /// @return True if `a` comes after or is at the same position as `b`
    friend bool operator >=(const IndexIterator& a, const IndexIterator& b) { return a.i >= b.i; }
    /// @return An iterator `n` elements after `a`
    friend IndexIterator operator +(const IndexIterator& a, difference_type n) { auto tmp = a; tmp += n; return tmp; }
    /// @return An iterator `n` elements after `a`
    friend IndexIterator operator +(difference_type n, const IndexIterator& a) { auto tmp = a; tmp += n; return tmp; }
    /// @return An iterator `n` elements before `a`
    friend IndexIterator operator -(const IndexIterator& a, difference_type n) { auto tmp = a; tmp += n; return tmp; }
    /// @return The distance between `a` and `b`
    friend difference_type operator - (const IndexIterator& a, const IndexIterator& b) { return a.i - b.i; }
};

/// @brief Helper class to map a range of geometric objects
/// @tparam F Object type being mapped
/// @tparam MapFn Functor to convert indices into object proxies
template <typename F, typename MapFn>
class MapRange {
    using iterator = IndexIterator<F, MapFn>;

    iterator b{}, e{};

   public:
    /// @brief Construct a `MapRange` from a range of indices with a mapping
    /// functor
    /// @param beginIndex First index in the range
    /// @param endIndex End index (first index outside the range)
    /// @param map Functor to map an index to an object proxy
    MapRange(int beginIndex, int endIndex, MapFn map)
        : b(beginIndex, map), e(endIndex, map) {}

    /// @brief Beginning of the range
    iterator begin() const { return b; }
    /// @brief End of the range
    iterator end() const { return e; }
    /// @brief Size of the range
    int size() const { return e.i - b.i; }
    /// @return True if the range is empty
    bool empty() const { return size() == 0; }
};

/// Lazily apply a mapping function to the integers in the half-open interval [begin, end).
template <typename MapFn>
inline auto mapRange(int begin, int end, MapFn map) {
    using R = decltype(std::declval<MapFn>()(std::declval<int>()));
    return MapRange<R, MapFn>(begin, end, map);
}

struct TriangleMesh;
struct PolygonMesh;
template <typename Mesh> class MeshEdit;

/// Sparse interpolation of rows with arbitrary trailing dimensions.
class SparseBasis {
    uint32_t size = 0, count = 0, width = 0;
    std::vector<uint32_t> indices;
    std::vector<float> weights;

public:
    uint32_t controlCount() const { return size; }
    uint32_t sampleCount() const { return count; }
    uint32_t rowWidth() const { return width; }
    const auto& controlIndices() const { return indices; }
    const auto& coefficients() const { return weights; }

    template <class T>
    std::vector<T> apply(std::span<const T> values, bool transpose = false) const {
        const auto source = transpose ? count : size, target = transpose ? size : count;
        if (!source || values.size() % source) throw std::invalid_argument("invalid basis input size");
        const auto columns = values.size() / source;
        std::vector<T> out(target * columns);
        for (size_t i = 0; i < indices.size(); ++i) {
            const auto sample = i / width, control = size_t(indices[i]);
            for (size_t c = 0; c < columns; ++c)
                out[(transpose ? control : sample) * columns + c] +=
                    values[(transpose ? sample : control) * columns + c] * weights[i];
        }
        return out;
    }
    template <class T>
    std::vector<T> transposeApply(std::span<const T> rows) const {
        return apply(rows, true);
    }
    HOTFISH_PUBLIC tensor::Expr apply(const tensor::Expr& values, bool transpose = false) const;
    HOTFISH_PUBLIC tensor::Expr transposeApply(const tensor::Expr& values) const;
    HOTFISH_PUBLIC std::unique_ptr<tensor::Tensor> apply(Device& device, const tensor::TensorView& values,
                                                         bool transpose = false) const;
    HOTFISH_PUBLIC std::unique_ptr<tensor::Tensor> transposeApply(Device& device,
                                                                  const tensor::TensorView& values) const;

protected:
    SparseBasis() = default;
    friend class BSplineSurface;
    friend struct SplineBasis;
};

/// Value, tangent and curvature operators for the same parameter samples.
struct SplineBasis : SparseBasis {
    SparseBasis du, dv, duu, duv, dvv;
};

/// Clamped, non-rational tensor product surface. Rows follow v, with u varying fastest.
class BSplineSurface {
public:
    using Point = std::array<float, 3>;
    using Size = std::array<uint32_t, 2>;
    struct Weight {
        uint32_t index;
        float value, du, dv, duu, duv, dvv;
    };
    struct Derivatives {
        Point position, du, dv, duu, duv, dvv;
    };
    /// The knot counts determine the control grid dimensions. Coordinates are normalized to [0,1].
    HOTFISH_PUBLIC BSplineSurface(std::vector<Point> controls, std::vector<float> knotsU, std::vector<float> knotsV,
                                  Size degree = {3, 3});
    /// Flat XY rectangle from the origin. Each axis has spans + degree controls.
    static HOTFISH_PUBLIC BSplineSurface rectangle(float width, float height, Size spans = {1, 1},
                                                   Size degree = {3, 3});
    Size degree() const { return degrees; }
    Size shape() const { return counts; }
    const std::vector<float>& knotsU() const { return knots[0]; }
    const std::vector<float>& knotsV() const { return knots[1]; }
    const std::vector<Point>& controlPoints() const { return controls; }
    HOTFISH_PUBLIC std::vector<Weight> basis(float u, float v) const;
    HOTFISH_PUBLIC SplineBasis basis(std::span<const std::array<float, 2>> samples) const;
    HOTFISH_PUBLIC Derivatives derivatives(float u, float v) const;
    Point evaluate(float u, float v) const { return derivatives(u, v).position; }
    HOTFISH_PUBLIC Point normal(float u, float v) const;
    HOTFISH_PUBLIC TriangleMesh tessellate(uint32_t nu, uint32_t nv) const;
    void insertKnotU(float u) { insert(0, u); }
    void insertKnotV(float v) { insert(1, v); }
    /// Subdivide each nonempty knot span without changing the represented surface.
    HOTFISH_PUBLIC void refine(uint32_t u, uint32_t v);

private:
    HOTFISH_PUBLIC void insert(unsigned axis, float t);
    std::vector<Point> controls;
    std::array<std::vector<float>, 2> knots;
    Size degrees, counts;
};

/// Cutting plane given by dot(normal, point) = offset.
struct Plane {
    Vec3f normal;
    double offset = 0;
};

/// Problems reported by solid validation.
enum class SolidIssueCode {
    invalid_geometry, degenerate_face, boundary_edge, non_manifold_edge, non_manifold_vertex,
    inconsistent_winding, non_orientable, inverted_shell, self_intersection
};

struct SolidIssue {
    SolidIssueCode code;
    int face = -1;
    int otherFace = -1;
    std::string message;
};

struct SolidValidation {
    std::vector<SolidIssue> issues;
    [[nodiscard]] bool valid() const noexcept { return issues.empty(); }
};

namespace detail {

inline std::optional<float> intersectTriangle(const Vec3f& a, const Vec3f& b, const Vec3f& c,
                                              const Vec3f& origin, const Vec3f& dir, float tmax) noexcept {
    // Möller–Trumbore
    Vec3f e1 = b - a;
    Vec3f e2 = c - a;
    Vec3f p = cross(dir, e2);
    float det = dot(e1, p);
    // Test the angle, since the determinant scales with the triangle area.
    if (double(det) * det <= 1e-16 * dot(e1, e1) * dot(p, p)) return std::nullopt;
    float invDet = 1.0f / det;
    Vec3f t = origin - a;
    float u = dot(t, p) * invDet;
    if (u < 0.0f || u > 1.0f) return std::nullopt;
    Vec3f q = cross(t, e1);
    float v = dot(dir, q) * invDet;
    if (v < 0.0f || u + v > 1.0f) return std::nullopt;
    float tHit = dot(e2, q) * invDet;
    if (tHit < 1e-12f || tHit > tmax) return std::nullopt;
    return tHit;
}

} // namespace detail

/// @brief A proxy class for a triangle in a @ref TriangleMesh
class Triangle {
    friend class TriangleMesh;
    const TriangleMesh* m;
    int i;
    Triangle(const TriangleMesh* m, int i) : m(m), i(i) {}
public:
    /// Index of this triangle in its mesh.
    int index() const noexcept { return i; }
    /// @brief Return the first vertex of the triangle
    const Vec3f& v0() const noexcept;
    /// @brief Return the second vertex of the triangle
    const Vec3f& v1() const noexcept;
    /// @brief Return the third vertex of the triangle
    const Vec3f& v2() const noexcept;
    /// @brief Return the `i`th vertex of the triangle
    const Vec3f& vertex(int i) const noexcept;

    /// @brief Get the bounding box of this triangle
    inline BoundingBox bbox() const noexcept {
        auto bb = BoundingBox();
        bb |= v0(); bb |= v1(); bb |= v2();
        return bb;
    }

    /// @brief Get the centroid of this triangle
    inline Vec3f centroid() const noexcept {
        return (v0() + v1() + v2()) / 3;
    }

    /// @brief Intersect a ray with this triangle
    std::optional<float> intersect(const Vec3f& origin, const Vec3f& dir, float tmax = 1e12f) const {
        return detail::intersectTriangle(v0(), v1(), v2(), origin, dir, tmax);
    }
};

/// @brief A basic triangle mesh, expandable to multiple vertex and triangle properties
struct TriangleMesh {
    /// @brief Array of vertex data - must always contain a `Vec3f` `position` property
    DynamicAttributeSet vertices;
    /// @brief Array of triangle data - must always contain a `Vec3i` `indices` property
    DynamicAttributeSet triangles;

private:
    DynamicAttributeSet::PropArrayRef<Vec3f> posData;
    DynamicAttributeSet::PropArrayRef<Vec3i> idxData;

public:
    /// Create an empty triangle mesh with position and triangle-index attributes.
    TriangleMesh() {
        posData = vertices.addProperty<Vec3f>("position");
        idxData = triangles.addProperty<Vec3i>("indices");
    }

    /// @brief Copy constructor
    TriangleMesh(const TriangleMesh& other) : vertices(other.vertices), triangles(other.triangles) {
        posData = vertices.property<Vec3f>("position");
        idxData = triangles.property<Vec3i>("indices");
    }

    /// @brief Move constructor
    TriangleMesh(TriangleMesh&& other) = default;

    /// @brief Construct a triangle mesh from a surface mesh
    TriangleMesh(const PolygonMesh& mesh);

    /// Construct an indexed triangle mesh with checked indices.
    static HOTFISH_PUBLIC TriangleMesh fromTriangles(
        std::span<const Vec3f> positions, std::span<const Vec3i> triangles);
    /// Enclose noncoplanar points in a convex triangle mesh.
    static HOTFISH_PUBLIC TriangleMesh convexHull(std::span<const Vec3f> positions);
    /// Get the triangle at the given index.
    Triangle triangle(int index) const { return Triangle(this, index); }
    /// Start an owning edit that produces a TriangleMesh.
    MeshEdit<TriangleMesh> edit() const;
    /// Vertex bounds. Empty meshes have invalid bounds.
    HOTFISH_PUBLIC BoundingBox bounds() const noexcept;
    /// Oriented volume of a closed surface, including cavities.
    HOTFISH_PUBLIC double signedVolume() const;
    /// Separate surfaces connected by shared topological edges.
    HOTFISH_PUBLIC std::vector<TriangleMesh> connectedComponents() const;
    /// Check whether this surface bounds a consistently oriented solid.
    HOTFISH_PUBLIC SolidValidation validateSolid() const;

    /// @brief The number of vertices in the mesh
    int numVertices() const noexcept { return vertices.size(); }
    /// @brief The number of triangles in the mesh
    int numTriangles() const noexcept { return triangles.size(); }

    /// @return A pointer to the array of vertex positions
    const Vec3f* positions() const noexcept {
        if (!posData.belongsTo(vertices))
            const_cast<TriangleMesh*>(this)->posData =
                const_cast<DynamicAttributeSet&>(vertices).property<Vec3f>("position");
        return posData.data();
    }
    /// @return A pointer to the vertex indices corresponding to the corners
    const Vec3i* indices() const noexcept {
        if (!idxData.belongsTo(triangles))
            const_cast<TriangleMesh*>(this)->idxData =
                const_cast<DynamicAttributeSet&>(triangles).property<Vec3i>("indices");
        return idxData.data();
    }
    /// @return A pointer to the array of vertex positions
    Vec3f* positions() noexcept {
        return const_cast<Vec3f*>(const_cast<const TriangleMesh*>(this)->positions());
    }
    /// @return A pointer to the vertex indices corresponding to the corners
    Vec3i* indices() noexcept {
        return const_cast<Vec3i*>(const_cast<const TriangleMesh*>(this)->indices());
    }

    /// @brief Construct a bounding volume hierarchy of this mesh
    BoundingVolumeHierarchy<Triangle> boundingVolumeHierarchy() const;
};

inline const Vec3f& Triangle::v0() const noexcept { return m->positions()[m->indices()[i].i0]; }
inline const Vec3f& Triangle::v1() const noexcept { return m->positions()[m->indices()[i].i1]; }
inline const Vec3f& Triangle::v2() const noexcept { return m->positions()[m->indices()[i].i2]; }
inline const Vec3f& Triangle::vertex(int j) const noexcept { return m->positions()[m->indices()[i][j]]; }

/// A dense, uniformly spaced float32 signed distance grid. Distances are negative inside.
class SignedDistanceField {
public:
    using Size = std::array<uint32_t, 3>;
    struct Sample {
        float distance;
        Vec3f gradient;
    };

    /// Construct from samples in x-fastest order, with size in x, y, z order.
    HOTFISH_PUBLIC SignedDistanceField(Vec3f origin, Size size, float voxelSize, std::vector<float> values);
    /// Bake a closed, oriented solid. Padding reserves space for outward offsets in world units.
    static HOTFISH_PUBLIC SignedDistanceField fromMesh(const TriangleMesh& mesh, float voxelSize, float padding = 0);
    static HOTFISH_PUBLIC SignedDistanceField fromMesh(const PolygonMesh& mesh, float voxelSize, float padding = 0);
    /// Coordinates of grid sample (0, 0, 0).
    const Vec3f& origin() const noexcept { return first; }
    const Size& size() const noexcept { return dimensions; }
    float voxelSize() const noexcept { return spacing; }
    std::span<const float> values() const noexcept { return samples; }
    /// Sample the trilinear interpolant and its gradient. Coordinates clamp to the grid.
    HOTFISH_PUBLIC Sample sample(const Vec3f& point) const;
    /// Extract the given level. Positive offsets expand the solid. By default the level must fit inside the grid.
    HOTFISH_PUBLIC TriangleMesh toMesh(float offset = 0, bool allowOpen = false) const;

private:
    Vec3f first;
    Size dimensions;
    float spacing;
    std::vector<float> samples;
};

/// @brief Data storage for a @ref PolygonMesh.
///
/// This is the subset of surface mesh data that actually needs to be stored; a surface mesh
/// can be entirely reconstructed from an object of this type. Note that edges are stored in order
/// of the lower of their corner indices.
/// \see hotfish::geom for definitions of the primitive types and a description of their relationships
struct PolygonMeshData {
    /// @brief An invalid index
    static constexpr int INVALID = -1;

    /// @brief Dynamic properties for the vertices
    ///
    /// Must contain at least a "position" property of type @ref linalg::Vec3f
    DynamicAttributeSet vertices;
    /// @brief Dynamic properties for the corners
    /// Must contain at least a "vertex" property of type `int`, giving the associated vertex index
    DynamicAttributeSet corners;
    /// @brief Dynamic properties for the edges; might have zero properties
    DynamicAttributeSet edges;
    /// @brief Dynamic properties for the loops; might have zero properties
    DynamicAttributeSet loops;
    /// @brief Dynamic properties for the polygons; might have zero properties
    DynamicAttributeSet polygons;
    /// @brief A compressed sparse row (CSR) layout of a polygon's loops
    /// This vector has length `P + 1` where `P = polygons.size()` is the number of polygons.
    /// Polygon `p`'s loop indices range over [`p2l_ofs[p]`, `p2l_ofs[p+1]`). That is,
    /// `p2l_ofs[p]` indexes the first loop in the polygon, and `p2l_ofs[p+1]` indexes
    /// the first loop of the next polygon, and a polygon's loop indices are always
    /// contiguous.
    std::vector<int> p2l_ofs; 
    /// @brief A compressed sparse row (CSR) layout of a loop's corners
    /// This vector has length `L + 1` where `L = loops.size()` is the number of loops.
    /// Loop `l`'s corner indices range over [`l2c_ofs[l]`, `l2c_ofs[l+1]`).
    /// That is, `l2c_ofs[l]` indexes the first corner in the loop, and
    /// `l2c_ofs[l+1]` indexes the first corner of the next loop, and a
    /// loop's corner indices are always contiguous.
    std::vector<int> l2c_ofs;

private:
    DynamicAttributeSet::PropArrayRef<Vec3f> positionData;
    DynamicAttributeSet::PropArrayRef<int> vertexData;

public:
    /// Create empty polygon storage with position and corner-to-vertex attributes.
    PolygonMeshData() {
        positionData = vertices.addProperty<Vec3f>("position");
        vertexData = corners.addProperty<int>("vertex");
        p2l_ofs.push_back(0);
        l2c_ofs.push_back(0);
    }

    /// @brief Initialize surface mesh data from a list of vertices and simple polygons
    /// @param v A list of vertices
    /// @param p A list of polygons, each of which is a list of vertex indices
    PolygonMeshData(std::initializer_list<Vec3f> v, std::initializer_list<std::initializer_list<int>> p) {
        auto m_v_pos = positionData = vertices.addProperty<Vec3f>("position");
        auto m_c_v = vertexData = corners.addProperty<int>("vertex");
        m_v_pos.insert(m_v_pos.begin(), v.begin(), v.end());
        p2l_ofs.push_back(0);
        l2c_ofs.push_back(0);
        loops.resize(p.size());
        polygons.resize(p.size());
        for (auto& l : p) {
            p2l_ofs.push_back(p2l_ofs.back() + 1);
            l2c_ofs.push_back(l2c_ofs.back() + l.size());
            m_c_v.insert(m_c_v.end(), l.begin(), l.end());
        }
        std::set<std::pair<int, int>> ev {};
        auto c2v = m_c_v.data();
        int c_i = 0;
        int n_e = 0;
        for (auto& l : p) {
            for (int i = 0; i < l.size(); ++ i) {
                int c_n = (i + 1 == l.size()) ? c_i + 1 - l.size() : c_i + 1;
                int v1 = c2v[c_i];
                int v2 = c2v[c_n];
                if (v2 < v1)
                    std::swap(v1, v2);
                if (ev.find({v1, v2}) == ev.end()) {
                    ++ n_e;
                    ev.insert({v1, v2});
                }
                ++c_i;
            }
        }
        edges.resize(n_e);
    }

    /// @return A pointer to the array of vertex positions
    const Vec3f* positions() const noexcept {
        if (!positionData.belongsTo(vertices))
            const_cast<PolygonMeshData*>(this)->positionData =
                const_cast<DynamicAttributeSet&>(vertices).property<Vec3f>("position");
        return positionData.data();
    }
    /// Writable vertex positions. Editing positions leaves connectivity intact.
    Vec3f* positions() noexcept {
        return const_cast<Vec3f*>(static_cast<const PolygonMeshData&>(*this).positions());
    }
    /// @return A pointer to the vertex indices corresponding to the corners
    const int* c2v() const noexcept {
        if (!vertexData.belongsTo(corners))
            const_cast<PolygonMeshData*>(this)->vertexData =
                const_cast<DynamicAttributeSet&>(corners).property<int>("vertex");
        return vertexData.data();
    }
};


struct PolygonMesh;
class Vertex;
class Corner;
class Edge;
class Loop;
class Polygon;

/// @brief A surface mesh vertex
/// \see @ref geom "hotfish::geom" for definitions of the geometry primitives
class Vertex {
    friend struct PolygonMesh;
    friend class Corner;
    friend class Edge;
    friend class Loop;
    friend class Polygon;

    const PolygonMesh* m{};
    int v{-1};
    constexpr Vertex(const PolygonMesh* m, int v) : m(m), v(v) {}

public:
    /// @brief Index of the vertex
    constexpr int index() const noexcept { return v; }
    /// @brief The corners associated with this vertex
    /// @return An iterable `MapRange<Corner>`
    auto corners() const noexcept;
    /// @brief Get the position of the vertex
    /// @return The position of the vertex
    Vec3f position() const noexcept;
};

/// @brief A surface mesh corner
/// \see @ref geom "hotfish::geom" for definitions of the geometry primitives
class Corner {
    friend struct PolygonMesh;
    friend class Vertex;
    friend class Edge;
    friend class Loop;
    friend class Polygon;

    const PolygonMesh* m{};
    int c {-1};
    constexpr Corner(const PolygonMesh* m, int c) : m(m), c(c) {}

public:
    /// @brief Index of the corner
    constexpr int index() const noexcept { return c; }
    /// @brief `true` if this is a valid corner
    constexpr bool isValid() const noexcept { return c >= 0; }
    /// @brief The vertex associated with this corner
    inline Vertex vertex() const noexcept;
    /// @brief The loop this corner belongs to
    inline Loop loop() const noexcept;
    /// @brief The polygon this corner belongs to
    inline Polygon polygon() const noexcept;
    /// @brief The next corner in the loop
    inline Corner next() const noexcept;
    /// @brief The previous corner in the loop
    inline Corner prev() const noexcept;
    /// @brief The first corner in the opposite half-edge
    /// Note that this may be invalid if this loop is at the boundary of the polygon
    /// \see @ref geom "hotfish::geom"
    inline Corner opp() const noexcept;
    /// @brief The associated edge (which is between `vertex()` and `next().vertex()`)
    inline Edge edge() const noexcept;
};

/// @brief A surface mesh (full-) edge
/// \see @ref geom "hotfish::geom" for definitions of the geometry primitives
class Edge {
    friend struct PolygonMesh;
    friend class Vertex;
    friend class Corner;
    friend class Loop;
    friend class Polygon;

    const PolygonMesh* m{};
    int e {-1};
    constexpr Edge(const PolygonMesh* m, int e): m(m), e(e) {}
public:
    /// @brief Index of the edge
    constexpr int index() const noexcept { return e; }
    /// @brief First corner of the edge
    Corner firstCorner() const noexcept;
    /// @brief Second corner of the edge (or INVALID if it is a boundary)
    Corner secondCorner() const noexcept;
    /// @brief True if this is an outer boundary of the polygon (only one corner)
    bool isOuterBoundary() const noexcept;
    /// @brief True if this is an inner boundary of the polygon (one of the corners is on an interior loop)
    bool isInnerBoundary() const noexcept;
};

/// @brief A surface mesh loop
/// \see @ref geom "hotfish::geom" for definitions of the geometry primitives
class Loop {
    friend struct PolygonMesh;
    friend class Vertex;
    friend class Corner;
    friend class Edge;
    friend class Polygon;

    const PolygonMesh* m{};
    int l{-1};
    Loop(const PolygonMesh* m, int l) : m(m), l(l) {}

public:
    /// @brief Index of the loop
    constexpr int index() const noexcept { return l; }
    /// @brief The corners in the loop
    /// @return An iterable `MapRange<Corner>`
    auto corners() const noexcept;
    /// @brief The polygon this loop belongs to
    Polygon polygon() const noexcept;
    /// @brief True if the loop is an interior loop (encloses a hole in a polygon)
    bool isInterior() const noexcept;
};

/// @brief A surface mesh polygon
/// \see @ref geom "hotfish::geom" for definitions of the geometry primitives
class Polygon {
    friend struct PolygonMesh;
    friend class Vertex;
    friend class Corner;
    friend class Edge;
    friend class Loop;

    const PolygonMesh* m{};
    int p{-1};
    Polygon(const PolygonMesh* m, int p) : m(m), p(p) {}

public:
    /// @brief The index of the polygon
    constexpr int index() const noexcept { return p; }
    /// @brief The loops making up the polygon
    /// The first loop is always the outer loop
    /// @return An iterable `MapRange<Loop>`
    auto loops() const noexcept;
    /// @brief The corners in the polygon
    /// @return An iterable `MapRange<Corner>`
    auto corners() const noexcept;
    /// @brief Gets the bounding box for the polygon
    /// @return An axis-aligned bounding box
    BoundingBox bbox() const noexcept;
    /// @brief Gets the centroid of the polygon
    /// @return The centroid
    Vec3f centroid() const noexcept;
    /// @brief Calculate the intersection of a ray with this polygon
    /// @param origin Origin of the ray
    /// @param dir Direction of the ray
    /// @param tmax Maximum distance for an intersection (in units of `dir`)
    /// @return A float `t` such that `origin + t * dir` intersects the polygon, or `std::nullopt`
    /// if no such `t` exists.
    HOTFISH_PUBLIC std::optional<float> intersect(const Vec3f& origin, const Vec3f& dir,
                                                  float tmax = 1e12) const noexcept;
};

namespace {

struct VertexFromVec3 {
    void operator()(DynamicAttributeSet::ObjectRef obj, const Vec3f& vec) {
        obj.set("position", vec);
    }
};

inline int csr_find_segment(const std::vector<int>& ofs, int i) {
    int lo = 0;
    int hi = static_cast<int>(ofs.size()) - 1;  // N
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (ofs[mid] <= i)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

}  // namespace

struct VertexSplitMap;
struct TriangulationMap;

/// @brief A 2-manifold surface mesh.
/// \see @ref geom "hotfish::geom" for definitions of primitives
struct PolygonMesh : PolygonMeshData {
    friend class Vertex;
    friend class Corner;
    friend class Edge;
    friend class Loop;
    friend class Polygon;
    /// @brief A compressed sparse row (CSR) layout of corners associated with a vertex
    ///
    /// This vector is of length `V + 1`, where `V = vertices.size()` is the number of vertices.
    /// The first corner associated with a vertex `v` is at `v2c_idx[v2c_ofs[v]]`.
    /// The number of corners associated with a vertex is `v2c_ofs[v+1] - v2c_ofs[v]`.
    std::vector<int> v2c_ofs;
    /// @brief Indices of the corners associated with an edge
    ///
    /// This vector is of length `C = corners.size()`
    /// \see @ref v2c_ofs
    std::vector<int> v2c_idx;
    /// @brief For each vertex, indexes one of the corners associated with it
    /// (which corner is arbitrary)
    std::vector<int> v2c_any;
    /// @brief For each corner, indexes the next corner in the loop
    std::vector<int> c_next;
    /// @brief For each corner, indexes the previous corner in the loop
    std::vector<int> c_prev;
    /// @brief For each corner, indexes the opposite corner across the edge (may be `INVALID`)
    std::vector<int> c_opp;
    /// @brief For each corner, indexes its associated edge
    std::vector<int> c2e;
    /// @brief For each edge, indexes its lower-indexed corner
    std::vector<int> e2c_first;

    /// @brief Copy constructor
    PolygonMesh(const PolygonMesh& other) = default;
    /// Move geometry and its connectivity caches together.
    PolygonMesh(PolygonMesh&& other) noexcept = default;
    /// @brief Construct a `PolygonMesh` from `PolygonMeshData`
    PolygonMesh(const PolygonMeshData& data) : PolygonMeshData(data) {
        rebuildConnectivity();
    }
    /// @brief Move constructor
    PolygonMesh(PolygonMeshData&& data) noexcept : PolygonMeshData(std::move(data)) {
        rebuildConnectivity();
    }
    PolygonMesh() : PolygonMeshData() {
        v2c_ofs.push_back(0);
    }
    /// @brief Construct a surface mesh from a list of vertices and simple polygons
    /// @param v The list of vertices
    /// @param p The list of polygons, each of which is a list of vertex indices
    PolygonMesh(std::initializer_list<Vec3f> v,
                std::initializer_list<std::initializer_list<int>> p)
        : PolygonMeshData(v, p) {
        rebuildConnectivity();
    }

    /// Construct a surface from faces, each with an outer loop and optional inner loops.
    static HOTFISH_PUBLIC PolygonMesh fromLoops(
        std::span<const Vec3f> positions, std::span<const std::vector<std::vector<int>>> faces);
    /// Triangulate with normals, UVs, material IDs, and a topology map across render seams.
    /// Simple quads may be nonplanar. Rendering and solid queries share their
    /// shorter valid diagonal. Larger polygons and faces with holes must be planar.
    HOTFISH_PUBLIC TriangleMesh toTriangleMesh() const;
    /// Start an owning edit that produces a PolygonMesh.
    MeshEdit<PolygonMesh> edit() const;
    /// Vertex bounds. Empty meshes have invalid bounds.
    HOTFISH_PUBLIC BoundingBox bounds() const noexcept;
    /// Oriented volume of a closed surface, including cavities.
    HOTFISH_PUBLIC double signedVolume() const;
    /// Separate surfaces connected by shared topological edges.
    HOTFISH_PUBLIC std::vector<PolygonMesh> connectedComponents() const;
    /// Check whether this surface bounds a consistently oriented solid.
    HOTFISH_PUBLIC SolidValidation validateSolid() const;

    /// @brief Implicit conversion to `PolygonMeshData` for copying
    const PolygonMeshData& operator ()() const { return *this; }

    /// @brief Rebuilds the connectivity information from the underlying `PolygonMeshData`
    HOTFISH_PUBLIC void rebuildConnectivity();

    /// @brief Number of vertices
    int numVertices() const noexcept { return vertices.size(); }
    /// @brief Number of polygons
    int numPolygons() const noexcept { return polygons.size(); }
    /// @brief Number of loops
    int numLoops() const noexcept { return loops.size(); }
    /// @brief Number of edges
    int numEdges() const noexcept { return edges.size(); }
    /// @brief Number of corners
    int numCorners() const { return corners.size(); }
    /// @brief Get the vertex at index `v`
    Vertex vertex(int v) const { return Vertex(this, v); }
    /// @brief Get the corner at index `c`
    Corner corner(int c) const { return Corner(this, c); }
    /// @brief Get the loop at index `l`
    Loop loop(int l) const { return Loop(this, l); }
    /// @brief Get the polygon at index `p`
    Polygon poly(int f) const { return Polygon(this, f); }
    /// @brief Get the edge at index `e`
    Edge edge(int e) const noexcept { return Edge(this, e); }

    /// @brief Triangulates the mesh
    ///
    /// Note that the returned triangulation is over the corners, not the vertices!
    /// @param force_ccw Force counter-clockwise winding for the triangles
    /// @return A pair of: 1) a vector of triangles represented by corner indices; 
    /// 2) a vector of corresponding polygon indices
    HOTFISH_PUBLIC TriangulationMap triangulate(bool force_ccw = true) const;

    /// @brief Split the vertices of this mesh into render vertices
    ///
    /// The split is based on (fuzzy) comparison of the indicated corner attributes.
    /// Each topological vertex will be split into one or more render vertices. Two
    /// corners may share a render vertex only if every attribute in `cornerAttrs`
    /// fuzzy-compares equal. The expected usage is that normals and tangents computed
    /// using `calculateCornerNormals()` or `calculateTangentSpace()` are included
    /// in `cornerAttrs`, which means the generated render vertices will respect any
    /// `sharp` Boolean flags defined on edges or polygons.
    /// @tparam ...Args Types of the corner attributes
    /// @param ...cornerAttrs The corner attributes to consider (normals, UVs, ...)
    /// @return A @ref VertexSplitMap describing how to split the vertices into
    ///         render vertices.
    template <typename... Args>
    VertexSplitMap vertexSplit(
        DynamicAttributeSet::PropArrayRef<Args>... cornerAttrs) const;

    /// @brief Split the vertices into render vertices based on an equivalence class
    ///
    /// The split is based on the user-supplied equivalence class `eq`, which should
    /// be a callable that takes two corner indices and returns `true` if they can
    /// safely share a render vertex.
    /// @tparam Equivalent Equivalence class functor type
    /// @param eq Equivalence functor
    /// @return A @ref VertexSplitMap describing how to split the vertices into
    ///         render vertices.
    template <typename Equivalent>
    VertexSplitMap vertexSplit(Equivalent eq) const;

    /// @brief Calculates the normal for each polygon in the mesh
    ///
    /// If the polygons array has a property `normal`, then this will be returned.
    /// Otherwise, the Newell normal of the polygon's outer loop will be used.
    /// @return A vector of unit-length normals, one for each polygon
    HOTFISH_PUBLIC std::vector<Vec3f> calculatePolygonNormals() const;

    /// @brief Calculates the normal for each vertex of the mesh
    ///
    /// If the vertex array has a property `normal`, then this will be returned.
    /// Otherwise, the average of the incident polygons' normals (as per
    /// `calculatePolygonNormals`) will be used.
    /// @return A vector of unit-length normals, one for each vertex
    HOTFISH_PUBLIC std::vector<Vec3f> calculateVertexNormals() const;

    /// @brief Calculates the normal for each corner of the mesh
    ///
    /// If the corners array has a property `normal`, then this will be returned.
    /// Otherwise, each corner will either have the polygon normal (if sharp), or
    /// the vertex normal as computed by `calculateVertexNormals` (if smoothed).
    /// This method will respect the `Boolean` property `sharp` on edges and polygons,
    /// if it exists.
    /// @return A vector of unit-length normals, one for each corner
    HOTFISH_PUBLIC std::vector<Vec3f> calculateCornerNormals() const;

    /// @brief Returns a bounding volume hierarchy for this mesh's polygons
    HOTFISH_PUBLIC BoundingVolumeHierarchy<Polygon> boundingVolumeHierarchy() const;

    /// @brief Create a cuboid with edge lengths `x`, `y`, and `z`
    inline static PolygonMesh cuboid(float x = 1, float y = 1, float z = 1) {
        auto mesh = PolygonMesh({
                {-x/2, -y/2, -z/2}, {x/2, -y/2, -z/2}, {x/2, -y/2, z/2}, {-x/2, -y/2, z/2},
                {-x/2,  y/2, -z/2}, {x/2,  y/2, -z/2}, {x/2,  y/2, z/2}, {-x/2,  y/2, z/2}
            }, {
                { 0, 1, 2, 3 }, { 7, 6, 5, 4 },
                { 1, 5, 6, 2 }, { 0, 3, 7, 4 },
                { 3, 2, 6, 7 }, { 1, 0, 4, 5 }
            }
        );
        auto s = mesh.polygons.addProperty<Boolean>("sharp");
        for (int i = 0; i < mesh.numPolygons(); ++ i)
            s[i] = true;
        auto uv = mesh.corners.addProperty<Vec2f>("texcoord");
        float t = 1.0f/8;
        uv.replace(0, {
            {3*t,1}, {3*t,6*t},{5*t,6*t},{5*t,1},    {5*t,2*t},{5*t,4*t},{3*t,4*t},{3*t,2*t},
            {3*t,6*t},{3*t,4*t},{5*t,4*t},{5*t,6*t}, {3*t,0},{5*t,0},{5*t,2*t},{3*t,2*t},
            {7*t,6*t},{5*t,6*t},{5*t,4*t},{7*t,4*t}, {3*t,6*t},{1*t,6*t},{1*t,4*t},{3*t,4*t}});
        return mesh;
    }

    /// @brief Helper RAII class to safely make modifications to the mesh
    ///
    /// While a mesh is being mutated, it is not guaranteed that geometry traversal
    /// is correct. Callers should avoid using primitive relations (e.g. `corner.next()`)
    /// until the edit operation is completed.
    class Mutator {
        friend class PolygonMesh;

        PolygonMesh* mesh;
        DynamicAttributeSet::PropArrayRef<int> c2v;
        bool dirty = false;
        Mutator(PolygonMesh* mesh) : mesh(mesh), c2v(mesh->corners.property<int>("vertex")) {}

        static inline int v2i(const Vertex& v) { return v.index(); }
        static inline int v2i(int i) { return i; }

        inline int findHalfedge(int v1, int v2) noexcept {
            for (int i = mesh->v2c_ofs[v1]; i < mesh->v2c_ofs[v1 + 1]; ++ i) {
                int c = mesh->v2c_idx[i];
                int c_n = mesh->c_next[c];
                if (c2v[c_n] == v2)
                    return mesh->c2e[c];
            }
            return INVALID;
        }

        inline void insertVertexCorner(int v, int c) {
            int idx_pos = mesh->v2c_ofs[v + 1];
            for (int i = v + 1; i < mesh->v2c_ofs.size(); ++ i)
                ++mesh->v2c_ofs[i];
            mesh->v2c_idx.insert(mesh->v2c_idx.begin() + idx_pos, c);
            mesh->v2c_any[v] = c;
        }

    public:
        /// Rebuild the connectivity caches if the mutator changed the mesh.
        ~Mutator() {
            if (dirty)
                mesh->rebuildConnectivity();
        }
        
        /// @brief Add a vertex
        /// @param p Vertex to add
        /// @return Reference to the newly-added vertex
        Vertex addVertex(const Vec3f& p) {
            auto v = mesh->vertices.append();
            v.set("position", p);
            mesh->v2c_ofs.push_back(
                mesh->v2c_ofs.empty() ? 0 : mesh->v2c_ofs.back());
            mesh->v2c_any.push_back(PolygonMeshData::INVALID);
            return Vertex(mesh, int(mesh->vertices.size()) - 1);
        }

        /// @brief Add multiple vertices
        /// @tparam It Iterator of the vertices to add
        /// @tparam Inserter Functor to insert new vertices into the mesh
        /// @param begin Start of the range of vertices to add
        /// @param end End of the range of vertices to add
        /// @param ins Inserter functor with signature `void (DynamicAttributeSet::ObjectRef, It::reference)`
        /// @return An iterable `MapRange<Vertex>` of the newly-inserted vertices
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

        /// @brief Add a simple polygon given a list of vertices
        /// @tparam ...Args Variadic argument types
        /// @param ...vertices Vertex objects (can be integer indices or `Vertex` proxies)
        /// @return A reference to the added polygon
        template <typename... Args>
        Polygon addPoly(Args&&... vertices) {
            const int nvert = sizeof...(vertices);
            int p = mesh->p2l_ofs.size() - 1;
            mesh->p2l_ofs.push_back(mesh->p2l_ofs.back() + 1);
            mesh->l2c_ofs.push_back(mesh->l2c_ofs.back() + nvert);
            std::array<int, nvert> vi = { v2i(vertices)... };
            for (int i = 0; i < nvert; ++ i)
                assert(0 <= vi[i] && vi[i] < mesh->vertices.size() && "invalid vertex index");
            int c0 = mesh->numCorners();
            const int C_new = c0 + nvert;
            c2v.insert(c2v.end(), vi.begin(), vi.end());
            mesh->c_next.resize(C_new);
            mesh->c_prev.resize(C_new);
            mesh->c_opp.resize(C_new);
            mesh->c2e.resize(C_new);
            for (int i = 0; i < nvert; ++ i) {
                int j = (i + 1 == nvert) ? 0 : i + 1;
                int e = findHalfedge(vi[j], vi[i]);
                insertVertexCorner(vi[i], c0 + i);
                mesh->c_next[c0 + i] = c0 + j;
                mesh->c_prev[c0 + j] = c0 + i;
                if (e == INVALID) {
                    mesh->c_opp[c0 + i] = INVALID;
                    e = mesh->numEdges();
                    mesh->edges.append();
                    mesh->e2c_first.push_back(c0 + i);
                } else {
                    int co = mesh->e2c_first[e];
                    mesh->c_opp[c0 + i] = co;
                    mesh->c_opp[co] = c0 + i;
                }
                mesh->c2e[c0 + i] = e;
            }
            mesh->polygons.append();
            return Polygon(mesh, p);
        }

        /// @brief Adds a loop to a polygon, cutting out part of its interior
        /// @param p Polygon to cut
        /// @param vertices Indices of the vertices to use to cut the polygon
        Loop addLoop(Polygon p, std::initializer_list<int> vertices) {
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
            return Loop(mesh, li);
        }
    };

    /// @brief Begins an edit operation on the mesh
    /// @return A `Mutator` RAII object that allows editing operations to be performed
    Mutator beginEdit() {
        return Mutator(this);
    }
};

/// Solid set operations on closed, consistently oriented meshes.
enum class BooleanOp { unite, intersection, difference };

/// Side of a Boolean operation from which an output face came.
enum class MeshOperand { left, right };

/// Origin of an output face. The index refers to a polygon or triangle in its source mesh.
struct FaceOrigin {
    MeshOperand operand;
    int face;
    bool reversed;
};

/// Triangulated Boolean result and one source record per output face.
template <typename Mesh>
struct BooleanResult {
    Mesh mesh;
    std::vector<FaceOrigin> faceOrigins;
};

/// Compute a solid Boolean with face provenance. Mixed inputs produce a PolygonMesh.
HOTFISH_PUBLIC BooleanResult<PolygonMesh> meshBoolean(const PolygonMesh& left, const PolygonMesh& right, BooleanOp op);
HOTFISH_PUBLIC BooleanResult<PolygonMesh> meshBoolean(const PolygonMesh& left, const TriangleMesh& right, BooleanOp op);
HOTFISH_PUBLIC BooleanResult<PolygonMesh> meshBoolean(const TriangleMesh& left, const PolygonMesh& right, BooleanOp op);
HOTFISH_PUBLIC BooleanResult<TriangleMesh> meshBoolean(const TriangleMesh& left, const TriangleMesh& right, BooleanOp op);

/// Rules for subdividing a polygon mesh.
enum class SubdivisionScheme {
    /// Catmull-Clark: a smooth surface that approximates the input.
    catmullClark,
    /// Split each polygon without moving any point off it.
    bilinear,
};

/// Options for `subdivideMesh`. The defaults match Blender's Subdivision Surface modifier.
struct SubdivisionOptions {
    /// Number of subdivision steps. Each turns every polygon of n corners into n quads.
    int levels = 1;
    /// Subdivision rules.
    SubdivisionScheme scheme = SubdivisionScheme::catmullClark;
    /// Pin boundary vertices that belong to a single polygon, like Blender's "Keep Corners". Otherwise
    /// they follow the smoothed boundary.
    bool keepCorners = false;
    /// Move the final vertices and corner values onto the limit surface, the shape that infinitely many
    /// steps would reach, like Blender's "Use Limit Surface".
    bool limitSurface = true;
    /// With `limitSurface`, place boundary vertices that belong to a single polygon where this many
    /// subdivision steps from the source mesh would put them, rather than on the exact limit. This
    /// reproduces OpenSubdiv's legacy sharp corner patches, which Blender evaluates at its Quality
    /// setting. Zero, or a level no deeper than `levels`, gives the exact limit.
    int cornerPatchLevel = 0;
    /// Smooth blendable corner attributes such as UVs where they are continuous, interpolating them
    /// linearly along their seams and the mesh boundary, like Blender's "Keep Boundaries" UV smoothing.
    /// Otherwise they are interpolated linearly everywhere.
    bool smoothCornerAttributes = true;
};

/// Rows built as weighted sums of source rows, in compressed sparse row form: row `i` sums
/// `weights[k]` times source row `sources[k]` for `k` in [`offsets[i]`, `offsets[i + 1]`).
struct RowWeights {
    /// Start of each row's terms, followed by the total number of terms.
    std::vector<int> offsets{0};
    /// Source row of each term.
    std::vector<int> sources;
    /// Weight of each term.
    std::vector<float> weights;

    /// Number of rows.
    int size() const noexcept { return static_cast<int>(offsets.size()) - 1; }
    /// Add a term to the row being built.
    void add(int source, float weight) {
        sources.push_back(source);
        weights.push_back(weight);
    }
    /// Finish the row being built.
    void endRow() { offsets.push_back(static_cast<int>(sources.size())); }
};

/// A subdivided mesh, with the source vertices that make each of its vertices.
struct Subdivision {
    /// The subdivided mesh.
    PolygonMesh mesh;
    /// One row per output vertex: the weights of the source vertices that blend to it. Use it to carry
    /// per-vertex data the mesh's own attributes cannot blend, such as skinning influences.
    RowWeights vertexWeights;
};

/// Subdivide a mesh. Vertex and corner attributes of type float, double, Vec2f, Vec3f, or Vec4f are blended:
/// vertex attributes, including positions, follow the subdivided surface, and corner attributes are
/// interpolated as `smoothCornerAttributes` describes. Attributes of other types take the value of the
/// vertex's or corner's heaviest source. Child polygons and loops copy their source polygon's attributes, and child
/// edges along a source edge copy its attributes. Edges shared by more than two polygons are treated as
/// boundaries. Throws for polygons with holes.
HOTFISH_PUBLIC Subdivision subdivideMesh(const PolygonMesh& mesh, const SubdivisionOptions& options = {});

namespace detail {
    HOTFISH_PUBLIC TriangleMesh editBoolean(const TriangleMesh& left, const PolygonMesh& right, BooleanOp op);
    HOTFISH_PUBLIC PolygonMesh transformMesh(const PolygonMesh&, const Mat4f&);
    HOTFISH_PUBLIC TriangleMesh transformMesh(const TriangleMesh&, const Mat4f&);
    HOTFISH_PUBLIC Mat4f meshRotation(const Vec3f& axis, float radians);
    HOTFISH_PUBLIC PolygonMesh flipMesh(const PolygonMesh&);
    HOTFISH_PUBLIC TriangleMesh flipMesh(const TriangleMesh&);
    HOTFISH_PUBLIC PolygonMesh orientMesh(const PolygonMesh&);
    HOTFISH_PUBLIC TriangleMesh orientMesh(const TriangleMesh&);
    HOTFISH_PUBLIC PolygonMesh weldMesh(const PolygonMesh&, double tolerance);
    HOTFISH_PUBLIC TriangleMesh weldMesh(const TriangleMesh&, double tolerance);
    HOTFISH_PUBLIC PolygonMesh recomputeMeshNormals(const PolygonMesh&);
    HOTFISH_PUBLIC TriangleMesh recomputeMeshNormals(const TriangleMesh&);
    HOTFISH_PUBLIC PolygonMesh clipMesh(const PolygonMesh&, Plane);
    HOTFISH_PUBLIC TriangleMesh clipMesh(const TriangleMesh&, Plane);
    HOTFISH_PUBLIC std::pair<PolygonMesh, PolygonMesh> splitMesh(const PolygonMesh&, Plane);
    HOTFISH_PUBLIC std::pair<TriangleMesh, TriangleMesh> splitMesh(const TriangleMesh&, Plane);
}

/// An owning, one-shot geometry edit with a fixed output mesh type.
template <typename Mesh>
class MeshEdit {
    std::unique_ptr<Mesh> working;

    const Mesh& current() const {
        if (!working)
            throw std::logic_error("mesh edit is already finished");
        return *working;
    }

    template <typename Other>
    MeshEdit apply(const Other& right, BooleanOp op) const {
        if constexpr (std::is_same_v<Mesh, TriangleMesh> && std::is_same_v<Other, PolygonMesh>)
            return MeshEdit(detail::editBoolean(current(), right, op));
        else
            return MeshEdit(meshBoolean(current(), right, op).mesh);
    }

public:
    /// Start an edit with a copy of an existing mesh.
    explicit MeshEdit(const Mesh& mesh) : working(std::make_unique<Mesh>(mesh)) {}
    /// Start an edit by taking ownership of a mesh.
    explicit MeshEdit(Mesh&& mesh) : working(std::make_unique<Mesh>(std::move(mesh))) {}
    MeshEdit(MeshEdit&&) noexcept = default;
    MeshEdit& operator=(MeshEdit&&) noexcept = default;

    template <typename Other>
    [[nodiscard]] MeshEdit operator|(const Other& right) const { return apply(right, BooleanOp::unite); }
    template <typename Other>
    [[nodiscard]] MeshEdit operator&(const Other& right) const { return apply(right, BooleanOp::intersection); }
    template <typename Other>
    [[nodiscard]] MeshEdit operator-(const Other& right) const { return apply(right, BooleanOp::difference); }

    /// Apply an invertible affine matrix, correcting winding for reflections.
    [[nodiscard]] MeshEdit transform(const Mat4f& matrix) const {
        return MeshEdit(detail::transformMesh(current(), matrix));
    }
    [[nodiscard]] MeshEdit translate(const Vec3f& offset) const {
        return transform(linalg::translate(Mat4f::I(), offset.x, offset.y, offset.z));
    }
    [[nodiscard]] MeshEdit rotate(const Vec3f& axis, float radians) const {
        return transform(detail::meshRotation(axis, radians));
    }
    [[nodiscard]] MeshEdit scale(const Vec3f& factors) const {
        auto matrix = Mat4f::I();
        for (int i = 0; i < 3; ++i)
            matrix[i][i] = factors[i];
        return transform(matrix);
    }
    [[nodiscard]] MeshEdit scale(float factor) const { return scale(Vec3f(factor)); }
    /// Reverse face winding and its authored orientation attributes.
    [[nodiscard]] MeshEdit flipOrientation() const { return MeshEdit(detail::flipMesh(current())); }
    /// Orient closed shells, including cavity boundaries.
    [[nodiscard]] MeshEdit orientSolid() const { return MeshEdit(detail::orientMesh(current())); }
    /// Weld topology within a distance tolerance, preserving render seams.
    [[nodiscard]] MeshEdit weld(double tolerance = 0) const { return MeshEdit(detail::weldMesh(current(), tolerance)); }
    /// Recompute shading normals from the current surface.
    [[nodiscard]] MeshEdit recomputeNormals() const { return MeshEdit(detail::recomputeMeshNormals(current())); }
    /// Subdivide polygons; see `subdivideMesh`.
    [[nodiscard]] MeshEdit subdivide(const SubdivisionOptions& options = {}) const
        requires std::is_same_v<Mesh, PolygonMesh> {
        return MeshEdit(subdivideMesh(current(), options).mesh);
    }
    /// Keep the positive side of a plane and close the cut.
    [[nodiscard]] MeshEdit clipByPlane(Plane plane) const { return MeshEdit(detail::clipMesh(current(), plane)); }
    /// Return the capped positive and negative halves, respectively.
    [[nodiscard]] std::pair<MeshEdit, MeshEdit> splitByPlane(Plane plane) const {
        auto [positive, negative] = detail::splitMesh(current(), plane);
        return {MeshEdit(std::move(positive)), MeshEdit(std::move(negative))};
    }

    /// Consume the edit and return its mesh.
    [[nodiscard]] Mesh finish() {
        if (!working)
            throw std::logic_error("mesh edit is already finished");
        auto mesh = std::move(working);
        return std::move(*mesh);
    }
};

inline MeshEdit<PolygonMesh> PolygonMesh::edit() const { return MeshEdit(*this); }
inline MeshEdit<TriangleMesh> TriangleMesh::edit() const { return MeshEdit(*this); }

/// @brief A triangulation of a polygon mesh
///
/// Each triangle in the `triangles` vector is a triple of corner indices in counter-clockwise
/// winding order. The corresponding entry in the `polyIndices` vector is the index of the
/// polygon the triangle subdivides.
struct TriangulationMap {
    std::vector<Vec3i> triangles;  ///< The triangle corner indices
    std::vector<int> polyIndices;  ///< The polygon index for each triangle
};

/// @brief Tracks how vertices split in a triangulation of a polygon mesh
///
/// Due to sharp edges and seams (discontinuities) in surface parameterizations, one vertex
/// in the mesh may need to be rendered as several vertices in the triangulation, since
/// attributes for rendering are carried with the vertices to the GPU and there is no
/// distinct concept of a "corner". This structure keeps track of how the vertices have
/// been subdivided to allow for this. For each corner in the mesh there is exactly one
/// "render vertex", and each render vertex corresponds to one topological vertex in the
/// mesh, but a topological vertex may correspond to multiple render vertices, and a render
/// vertex may correspond to multiple corners. 
struct VertexSplitMap {
    std::vector<int> c2r;  ///< The index of the render vertex for each corner
    std::vector<int> r2t;  ///< The index of the topological vertex for each render vertex
    std::vector<int> n_c;  ///< The number of corners associated with each render vertex

    /// @brief Gets the number of render vertices
    inline int numRenderVertices() const { return r2t.size(); }
    /// @brief Get the render vertex associated with a corner
    inline int renderVertex(const Corner& corner) const { return c2r[corner.index()]; }
    /// @brief Get the topological vertex associated with a render vertex
    inline int topoVertex(int renderVertex) const { return r2t[renderVertex]; }
    /// @brief Get the number of corners associated with a render vertex
    inline int cornerCount(int renderVertex) const { return n_c[renderVertex]; }
};

template <typename... Args>
inline VertexSplitMap PolygonMesh::vertexSplit(
    DynamicAttributeSet::PropArrayRef<Args>... cornerAttrs) const {
    using TKey = FuzzyTupleKey<Args...>;
    using KeyIndex = std::pair<TKey, int>;
    const int* c2v = this->c2v();
    VertexSplitMap map {};
    std::vector<std::vector<KeyIndex>> v2r;
    v2r.resize(numVertices());
    map.c2r.resize(numCorners());
    for (int c = 0; c < numCorners(); ++ c) {
        auto key = TKey(cornerAttrs[c]...);
        auto& vlist = v2r[c2v[c]];
        int r;
        for (int i = 0; i < vlist.size(); ++i) {
            if (key == vlist[i].first) {
                r = vlist[i].second;
                map.n_c[r] += 1;
                map.c2r[c] = r;
                goto next;
            }
        }
        r = map.r2t.size();
        map.c2r[c] = r;
        map.r2t.push_back(c2v[c]);
        map.n_c.push_back(1);
        vlist.emplace_back(key, r);
    next:
        continue;
    }
    return map;
}


template <typename Equivalent>
inline VertexSplitMap PolygonMesh::vertexSplit(Equivalent eq) const {
    const int* c2v = this->c2v();
    VertexSplitMap map{};
    std::vector<std::vector<int>> v2r;
    std::vector<int> r2c;
    v2r.resize(numVertices());
    map.c2r.resize(numCorners());
    for (int c = 0; c < numCorners(); ++c) {
        auto& vlist = v2r[c2v[c]];
        const auto match = std::find_if(vlist.begin(), vlist.end(), [&](int r) { return eq(c, r2c[r]); });
        if (match != vlist.end()) {
            ++map.n_c[*match];
            map.c2r[c] = *match;
            continue;
        }
        const int r = map.r2t.size();
        map.c2r[c] = r;
        map.r2t.push_back(c2v[c]);
        map.n_c.push_back(1);
        r2c.push_back(c);
        vlist.push_back(r);
    }
    return map;
}

inline auto Vertex::corners() const noexcept {
    int b = m->v2c_ofs[v], e = m->v2c_ofs[v + 1];
    auto mesh = m;
    return mapRange(b, e, [mesh](int i) { return Corner(mesh, mesh->v2c_idx[i]); });
}

inline Vec3f Vertex::position() const noexcept { return m->positions()[v]; }
inline Vertex Corner::vertex() const noexcept { return Vertex(m, m->c2v()[c]); }
inline Corner Corner::next() const noexcept { return Corner(m, m->c_next[c]); }
inline Corner Corner::prev() const noexcept { return Corner(m, m->c_prev[c]); }
inline Corner Corner::opp() const noexcept { return Corner(m, m->c_opp[c]); }
inline Polygon Corner::polygon() const noexcept { return loop().polygon(); }
inline Edge Corner::edge() const noexcept { return Edge(m, m->c2e[c]); }

inline Loop Corner::loop() const noexcept {
    return Loop(m, csr_find_segment(m->l2c_ofs, c));
}

inline Corner Edge::firstCorner() const noexcept { return Corner(m, m->e2c_first[e]); }
inline Corner Edge::secondCorner() const noexcept { return firstCorner().opp(); }
inline bool Edge::isOuterBoundary() const noexcept { return !secondCorner().isValid(); }
inline bool Edge::isInnerBoundary() const noexcept {
    return firstCorner().loop().isInterior() ||
           secondCorner().isValid() && secondCorner().loop().isInterior();
}

inline Polygon Loop::polygon() const noexcept {
    return Polygon(m, csr_find_segment(m->p2l_ofs, l));
}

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

inline bool Loop::isInterior() const noexcept {
    return polygon().loops().begin().i != index();
}

inline auto Polygon::corners() const noexcept {
    struct Flat {
        const PolygonMesh* m;
        int p;
        struct It {
            const PolygonMesh* m;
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

inline BoundingBox Polygon::bbox() const noexcept {
    auto bb = BoundingBox();
    for (auto c : corners()) bb |= c.vertex().position();
    return bb;
}

inline Vec3f Polygon::centroid() const noexcept {
    auto ctr = Vec3f(0);
    int n = 0;
    for (auto c : corners()) {
        ctr += c.vertex().position();
        ++n;
    }
    return ctr / n;
}

inline TriangleMesh::TriangleMesh(const PolygonMesh& mesh) {
    posData = vertices.addProperty<Vec3f>("position");
    idxData = triangles.addProperty<Vec3i>("indices");
    auto [tri, pi] = mesh.triangulate();
    auto ci = triangles.addProperty<Vec3i>("cornerIndices");
    auto fi = triangles.addProperty<int>("polygonIndices");
    int V = mesh.numVertices();
    posData.insert(posData.begin(), mesh.positions(), mesh.positions() + V);
    ci.insert(ci.begin(), tri.begin(), tri.end());
    auto c2v = mesh.c2v();
    for (int i = 0; i < tri.size(); ++ i) {
        idxData[i] = { c2v[ci[i].i0], c2v[ci[i].i1], c2v[ci[i].i2] };
        fi[i] = pi[i];
    }
}

inline BoundingVolumeHierarchy<Triangle> TriangleMesh::boundingVolumeHierarchy() const {
    auto allTris = mapRange(0, numTriangles(), [this](int i) { return Triangle(this, i); });
    return BoundingVolumeHierarchy<Triangle>(
        allTris.begin(), allTris.end(),
        [](const Triangle& p) { return p.bbox(); },
        [](const Triangle& p) { return p.centroid(); },
        [](const Triangle& p, const Vec3f& origin, const Vec3f& dir) {
            return p.intersect(origin, dir);
        });
}

}  // namespace geom
}

#endif  // INC_HOTFISH_GEOMETRY_HPP
