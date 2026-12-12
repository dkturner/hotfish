// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Runtime GLSL structure layouts, packed data, and typed attribute arrays.

#ifndef INC_HOTFISH_DYNSTRUCT_HPP
#define INC_HOTFISH_DYNSTRUCT_HPP

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <typeindex>
#include <vector>
#include <hotfish/platform.hpp>
#include <hotfish/color.hpp>
#include <hotfish/linalg.hpp>

namespace hotfish {

/// @brief A type declaration in GLSL
struct GLSLType {
    /// @brief GLSL base type, e.g. "vec3"
    std::string_view baseType;
    /// @brief Array dimensions, e.g. `float x[3][2]` would have dimensions {3, 2}
    ///
    /// If a dimension entry is zero, treat it as unsized.
    std::vector<int> arrayDims;

    /// @brief Equality comparison
    inline bool operator ==(const GLSLType& other) const {
        if (baseType != other.baseType) return false;
        if (arrayDims.size() != other.arrayDims.size()) return false;
        for (int i = 0; i < arrayDims.size(); ++ i)
            if (arrayDims[i] != other.arrayDims[i])
                return false;
        return true;
    }

    /// @brief Inequality comparison
    inline bool operator !=(const GLSLType& other) const {
        return !(*this == other);
    }

    /// @brief Get the data size of this type
    inline std::size_t size() const {
        static std::unordered_map<std::string_view, std::size_t> sizes = {
            {"mat4", 16*4}, {"mat3", 9*4}, {"ivec2", 2*4}, {"ivec3", 3*4},
            {"vec2", 2*4}, {"vec3", 3*4}, {"vec4", 4*4},
            {"float", 4}, {"int", 4}, {"uint", 4}, {"bool", 4}
        };
        auto it = sizes.find(baseType);
        if (it == sizes.end())
            throw std::logic_error(std::string("Unrecognized GLSL base type ") +
                                   std::string(baseType));
        auto n = it->second;
        for (auto d : arrayDims)
            n *= d;
        return n;
    }
};

namespace {
    template <typename T> struct ShouldNotHappen : std::false_type {};
}

/// @brief Maps a C++ type to a GLSL type: can be specialized for custom types
template <typename T> inline GLSLType glType() {
    static_assert(ShouldNotHappen<T>::value, "glType not defined for this type");
    return {};
}

using hotfish::linalg::Mat4f;
using hotfish::linalg::Mat3f;
using hotfish::linalg::Vec2i;
using hotfish::linalg::Vec3i;
using hotfish::linalg::Vec2f;
using hotfish::linalg::Vec3f;
using hotfish::linalg::Vec4f;

/// Map a four-by-four float matrix to GLSL mat4.
template<> inline GLSLType glType<Mat4f>()    { return { "mat4", {}}; }
/// Map a three-by-three float matrix to GLSL mat3.
template<> inline GLSLType glType<Mat3f>()    { return { "mat3", {}}; }
/// Map a two-component signed integer vector to GLSL ivec2.
template<> inline GLSLType glType<Vec2i>()    { return { "ivec2", {}}; }
/// Map a three-component signed integer vector to GLSL ivec3.
template<> inline GLSLType glType<Vec3i>()    { return { "ivec3", {}}; }
/// Map a two-component float vector to GLSL vec2.
template<> inline GLSLType glType<Vec2f>()    { return { "vec2", {}}; }
/// Map a three-component float vector to GLSL vec3.
template<> inline GLSLType glType<Vec3f>()    { return { "vec3", {}}; }
/// Map a four-component float vector to GLSL vec4.
template<> inline GLSLType glType<Vec4f>()    { return { "vec4", {}}; }
/// Map a linear RGB color to a GLSL vec3.
template<> inline GLSLType glType<RGB>()      { return { "vec3", {}}; }
/// Map a linear RGBA color to a GLSL vec4.
template<> inline GLSLType glType<RGBA>()     { return { "vec4", {}}; }
/// Map an sRGB color to a GLSL vec3.
template<> inline GLSLType glType<sRGB>()     { return { "vec3", {}}; }
/// Map an sRGBA color to a GLSL vec4.
template<> inline GLSLType glType<sRGBA>()    { return { "vec4", {}}; }
/// Map a 32-bit floating-point component to GLSL float.
template<> inline GLSLType glType<float>()    { return { "float", {}}; }
/// Map a 32-bit signed integer to GLSL int.
template<> inline GLSLType glType<int32_t>()  { return { "int", {}}; }
/// Map a 32-bit unsigned integer to GLSL uint.
template<> inline GLSLType glType<uint32_t>() { return { "uint", {}}; }
/// Map a Boolean value to GLSL bool.
template<> inline GLSLType glType<bool>()     { return { "bool", {}}; }

/// @brief Construct a GLSL array-type
/// @tparam T Element type
/// @tparam ...Dims Dimension types (must be convertible to int)
/// @param ...dims Array dimensions
/// @return A `GLSLType` which is an array of `T` of the specified dimensions
template<typename T, typename... Dims>
inline GLSLType glArray(Dims&&... dims) {
    auto base = glType<T>();
    base.arrayDims = std::vector<int>({dims...});
    return base;
}

/// @brief Named variable definition
struct NameDef {
    /// @brief Variable type
    GLSLType type;
    /// @brief Name of the variable
    std::string name;

    /// Create an empty member definition for later initialization.
    NameDef() = default;
    /// @brief Construct from type and name
    NameDef(const GLSLType& type, std::string_view name)
        : type(type), name(name) {}
    /// @brief Equality
    bool operator==(const NameDef& other) const {
        return type == other.type && name == other.name;
    }
    /// @brief Inequality
    bool operator!=(const NameDef& other) const { return !(*this == other); }
};

/// @brief Convenience function to tersely construct `NameDef`s
template <typename T>
inline NameDef def(std::string_view name) {
    return {glType<T>(), name};
}

/// @brief A type, name, and value
template <typename T>
struct NameDefValue : NameDef {
    /// @brief Value assigned to the variable
    T value;
    /// Create an empty member definition with no initial byte data.
    NameDefValue() = default;
    /// @brief Construct from def and value
    NameDefValue(const NameDef& def, const T& value)
        : NameDef(def), value(value) {}
    /// @brief Construct from type, name, and value
    NameDefValue(const GLSLType& type, std::string_view name, const T& value)
        : NameDef(type, name), value(value) {}
    /// @brief Implicit conversion to value
    operator const T&() const { return value; }
    /// @brief Implicit reference as value
    operator T&() { return value; }
};

/// @brief Create a `NameDefValue` by binding a value to a `NameDef`
template <typename T>
inline NameDefValue<T> operator<=(const NameDef& lhs, const T& rhs) {
    return NameDefValue<T>(lhs, rhs);
}

/// @brief Create a `NameDefValue` with a name and value
template <typename T>
inline NameDefValue<T> def(std::string_view name, const T& value) {
    return {glType<T>(), name, value};
}

struct DynamicGLSLStructArray;
struct DynamicGLSLStruct;

/// @brief Layout of a data structure - compliant with GLSL 430 convention
struct StructureLayout {
    /// @brief Iterator type
    using iterator = typename std::vector<NameDef>::iterator;
    /// @brief Const iterator type
    using const_iterator = typename std::vector<NameDef>::const_iterator;

    /// @brief Add a member with the specified type name name
    HOTFISH_PUBLIC void add(const GLSLType& type, std::string_view name);
    /// @brief Add a `NameDef`
    void add(const NameDef& def) { add(def.type, def.name); }
    /// @brief Add from a tuple
    template <typename T1, typename T2>
    void add(const std::tuple<T1, T2>& t) {
        add(std::get<0>(t), std::get<1>(t));
    }
    /// @brief Add by type
    template <typename T>
    void add(std::string_view name) {
        add(glType<T>(), name);
    }
    /// @brief Add from an iterator range
    template <typename It>
    void add(It begin, It end) {
        for (auto it = begin; it != end; ++it) add(*it);
    }

    /// @brief Optimize the layout for memory consumption by reordering
    /// parameters
    HOTFISH_PUBLIC void optimize();

    /// @brief Get the index of the named member within the structure
    inline std::size_t indexOf(std::string_view name) const {
        auto it =
            std::find_if(m_defs.begin(), m_defs.end(),
                         [&name](const auto& it) { return it.name == name; });
        if (it == m_defs.end())
            throw std::out_of_range(std::string("parameter not found: ") +
                                    std::string(name));
        return it - m_defs.begin();
    }

    /// @brief Get the index of the named member within the structure if it
    /// exists
    inline std::tuple<bool, std::size_t> find(std::string_view name) const {
        auto it =
            std::find_if(m_defs.begin(), m_defs.end(),
                         [&name](const auto& it) { return it.name == name; });
        if (it == m_defs.end()) return {false, 0};
        return {true, it - m_defs.begin()};
    }

    /// @brief Get the byte offset of the parameter at `index`
    ///
    /// As a special case, passing in `parameters.size()` will return the size
    /// of the structure.
    /// @param index Index of the parameter, or `parameters.size()`
    /// @return The byte-offset of the parameter from the start of the structure
    std::size_t offsetOf(int index) const {
        return m_offsets[index];
    }
    /// @brief Return the byte size allocated to the member at `index`
    /// @param index Index of the member
    /// @return The number of bytes the member occupies in the structure
    HOTFISH_PUBLIC std::size_t sizeOf(int index) const;
    /// @brief Get the byte offset of the named parameter
    /// @param name Parameter name
    /// @return The byte-offset of the parameter from the start of the structure
    inline std::size_t offsetOf(std::string_view name) const {
        return offsetOf(indexOf(name));
    }

    /// @brief Return the size of the structure in bytes
    inline std::size_t byteSize() const { return m_bytesize; }

    /// @brief Return the padding at the end of the structure in bytes
    inline std::size_t pad() const { return byteSize() - offsetOf(size()); }

    /// @brief Number of members in the structure
    inline std::size_t size() const { return m_defs.size(); }

    /// @brief Create an in-memory array of this structure
    DynamicGLSLStructArray createArray(std::size_t n) const;

    /// @brief Create an in-memory dynamic structure for this layout
    DynamicGLSLStruct createStruct() const;

    /// @brief Implicit conversion to a vector of `NameDef`
    operator const std::vector<NameDef>&() const { return m_defs; }

    /// @brief Access a member by index
    NameDef& operator[](int idx) { return m_defs[idx]; }
    /// @brief Access a member by index
    const NameDef& operator[](int idx) const { return m_defs[idx]; }

    /// @brief Equality comparison for structure layout
    bool operator==(const StructureLayout& that) const {
        if (m_bytesize != that.m_bytesize ||
            m_defs.size() != that.m_defs.size())
            return false;
        for (int i = 0; i < m_defs.size(); ++i)
            if (m_defs[i] != that.m_defs[i] ||
                m_offsets[i] != that.m_offsets[i])
                return false;
        return true;
    }
    /// @brief Inequality comparison for structure layout
    bool operator!=(const StructureLayout& that) const {
        return !(*this == that);
    }

    /// @brief Beginning of the definitions
    iterator begin() { return m_defs.begin(); }
    /// @brief End of the definitions
    iterator end() { return m_defs.end(); }
    /// @brief Beginning of the definitions
    const_iterator begin() const { return m_defs.begin(); }
    /// @brief End of the definitions
    const_iterator end() const { return m_defs.end(); }
    /// @brief Beginning of the definitions
    const_iterator cbegin() const { return m_defs.begin(); }
    /// @brief End of the definitions
    const_iterator cend() const { return m_defs.begin(); }

   private:
    std::vector<NameDef> m_defs;
    std::vector<std::size_t> m_offsets = { 0 };
    std::size_t m_bytesize = 0;
};

/// @brief An array of in-memory structures, with layout defined by `StructureLayout`
class DynamicGLSLStructArray {
    inline void guardBounds(std::size_t ofs, std::size_t memSize) const {
        if (ofs + memSize > m_data.size())
            throw std::logic_error("Invalid dynamic structure access");
    }

public:
    /// @brief Proxy for an element of the array
    template <typename RefType>
    class ArrayElementRef {
        friend class DynamicGLSLStructArray;
        RefType ref;
        std::size_t baseOfs;
        ArrayElementRef(RefType ref, std::size_t baseOfs)
            : ref(ref), baseOfs(baseOfs) {}

    public:
        /// @brief Gets the specified member of the indicated type
        template <typename T>
        T& as(std::string_view member) {
            std::size_t ofs = baseOfs + ref.layout.offsetOf(member);
            ref.guardBounds(ofs, sizeof(T));
            return *reinterpret_cast<T*>(ref.m_data.data() + ofs);
        }
    };

    /// @brief Default constructor - empty array
    DynamicGLSLStructArray() : layout(), m_data(), n(0) {}

    /// @brief Construct a new array with the given layout
    DynamicGLSLStructArray(const StructureLayout& layout, std::size_t n = 0)
        : layout(layout),
          m_data(layout.byteSize() * n, 0),
          n(n) {}

    /// @brief Gets the structure at `index`
    ArrayElementRef<DynamicGLSLStructArray&> operator[](int index) {
        return ArrayElementRef<DynamicGLSLStructArray&>(*this,
                                                    index * layout.byteSize());
    }

    /// @brief Gets the structure at `index`
    ArrayElementRef<const DynamicGLSLStructArray&> operator[](int index) const {
        return ArrayElementRef<const DynamicGLSLStructArray&>(
            *this, index * layout.byteSize());
    }

    /// @brief Get a reference to `member` of the array element at `index`
    template <typename T>
    T& member(int index, std::string_view member) {
        std::size_t ofs = index * layout.byteSize() + layout.offsetOf(member);
        guardBounds(ofs, sizeof(T));
        return *reinterpret_cast<T*>(m_data.data() + ofs);
    }

    /// @brief Get a reference to `member` of the array element at `index`
    template <typename T>
    const T& member(int index, std::string_view member) const {
        std::size_t ofs = index * layout.byteSize() + layout.offsetOf(member);
        guardBounds(ofs, sizeof(T));
        return *reinterpret_cast<const T*>(m_data.data() + ofs);
    }

    /// @brief Get a reference to `member` of the array element at `index`
    template <typename T>
    T& member(int index, int member) {
        std::size_t ofs = index * layout.byteSize() + layout.offsetOf(member);
        guardBounds(ofs, sizeof(T));
        return *reinterpret_cast<T*>(m_data.data() + ofs);
    }

    /// @brief Get a reference to `member` of the array element at `index`
    template <typename T>
    const T& member(int index, int member) const {
        std::size_t ofs = index * layout.byteSize() + layout.offsetOf(member);
        guardBounds(ofs, sizeof(T));
        return *reinterpret_cast<const T*>(m_data.data() + ofs);
    }

    /// @brief Add multiple members to the array
    /// @param begin Iterator to first element to add (should be compatible with `NameDef`)
    /// @param end Iterator to end of range to add
    /// @return Index to the first added member
    template <typename It>
    std::size_t addMembers(It begin, It end) {
        auto idx = layout.size();
        if (!(begin < end)) return idx;
        auto oldSize = layout.byteSize();
        for (auto it = begin; it < end; ++ it)
            layout.add(it->type, it->name);
        auto newSize = layout.byteSize();
        std::vector<char> newData(newSize * n);
        std::size_t oldOfs = 0;
        std::size_t newOfs = 0;
        if (oldSize != 0) {
            for (int i = 0; i < n; ++i) {
                std::memcpy(newData.data() + newOfs, m_data.data() + oldOfs,
                            oldSize);
                oldOfs += oldSize;
                newOfs += newSize;
            }
        }
        m_data = std::move(newData);
        return idx;
    }

    /// @brief Add a list of definitions to the structure
    /// @param defs Definitions to add
    /// @return Index to the first added member
    std::size_t addMembers(std::initializer_list<NameDef> defs) {
        return addMembers(defs.begin(), defs.end());
    }

    /// @brief Add a new member to the structure
    /// @tparam T Type of the new member
    /// @param name Name of the new member
    /// @return The index to the newly-added member
    template <typename T>
    std::size_t addMember(std::string_view name) {
        return addMembers({{glType<T>(), name}});
    }

    /// @brief Add a new member to the structure
    /// @param type GLSL type of the new member
    /// @param name Name of the new member
    /// @return The index to the newly-added member
    std::size_t addMember(const GLSLType& type, std::string_view name) {
        return addMembers({{type, name}});
    }

    /// @brief Get the number of elements in the array
    size_t size() const { return n; }

    /// @brief Get the total size of the array in bytes
    size_t byteSize() const { return n * layout.byteSize(); }

    /// @brief Get a pointer to the array data
    const char* data() const { return m_data.data(); }

    /// @brief Resize the array, preserving data where sensible
    /// @param newSize New size of the array
    void resize(size_t newSize) {
        const size_t newByteSize = layout.byteSize() * newSize;
        this->m_data.resize(newByteSize);
        this->n = newSize;
    }

    /// @brief Append a structure to the array
    /// @param s The array to append (must be of the same type)
    /// @return The index to the first added element
    ///
    /// If the structure is not of the same type, an exception will be thrown
    std::size_t append(const DynamicGLSLStructArray& s) {
        if (this->layout != s.layout)
            throw std::invalid_argument(
                "trying to append structure of different type");
        auto idx = n;
        resize(n + s.n);
        const std::size_t bs = layout.byteSize();
        const std::size_t ofs = bs * idx;
        const std::size_t len = bs * s.n;
        guardBounds(ofs, len);
        if (len != 0)
            std::memcpy(m_data.data() + ofs, s.m_data.data(), len);
        return idx;
    }

    /// @brief Append to the array, populating matching elements from the source
    /// @param s The array to append (may be of different type)
    /// @return The index to the first added element
    ///
    /// If the structure is not of the same type, members from `s` that match
    /// the structure of this array will be copied; the other members will be
    /// initialized with zero data.
    std::size_t appendMatch(const DynamicGLSLStructArray& s) {
        if (layout == s.layout) return append(s);
        auto idx = n;
        std::vector<std::size_t> ofsmap;
        for (auto& m : s.layout) {
            auto [found, i] = layout.find(m.name);
            if (found && layout[i].type != m.type)
                throw std::logic_error(
                    "Cannot merge arrays with two members of same name and "
                    "different types");
            if (found)
                ofsmap.push_back(i);
            else
                ofsmap.push_back(-1ul);
        }
        for (int i = 0; i < ofsmap.size(); ++i)
            if (ofsmap[i] != -1ul) ofsmap[i] = layout.offsetOf(i);
        resize(n + s.n);
        const std::size_t bs = layout.byteSize();
        const std::size_t len = bs * s.n;
        std::size_t dstofs = bs * idx;
        guardBounds(dstofs, len);
        std::size_t srcofs = 0;
        for (int i = 0; i < s.n; ++i) {
            for (int j = 0; j < s.layout.size(); ++j) {
                if (ofsmap[j] != -1ul)
                    std::memcpy(m_data.data() + dstofs + ofsmap[j],
                                s.m_data.data() + srcofs + s.layout.offsetOf(j),
                                s.layout.sizeOf(j));
            }
            dstofs += bs;
            srcofs += s.layout.byteSize();
        }
        return idx;
    }

    /// @brief Append a structure to the array, merging members
    /// @param s The array to append (may be of a different type)
    /// @return The index to the first added element
    ///
    /// If the structure is not of the same type, new members will be added
    /// so that the resulting structure's members is the union of the two
    /// original sets.
    std::size_t appendMerge(const DynamicGLSLStructArray& s) {
        if (layout == s.layout) return append(s);
        auto idx = n;
        std::vector<NameDef> newMembers;
        std::vector<std::size_t> ofsmap;
        for (auto& m : s.layout) {
            auto [found, i] = layout.find(m.name);
            if (found && layout[i].type != m.type)
                throw std::logic_error(
                    "Cannot merge arrays with two members of same name and "
                    "different types");
            if (!found) {
                i = layout.size() + newMembers.size();
                newMembers.emplace_back(m);
            }
            ofsmap.push_back(i);
        }
        addMembers(newMembers.begin(), newMembers.end());
        for (int i = 0; i < ofsmap.size(); ++ i)
            ofsmap[i] = layout.offsetOf(i);
        resize(n + s.n);
        const std::size_t bs = layout.byteSize();
        const std::size_t len = bs * s.n;
        std::size_t dstofs = bs * idx;
        guardBounds(dstofs, len);
        std::size_t srcofs = 0;
        for (int i = 0; i < s.n; ++ i) {
            for (int j = 0; j < s.layout.size(); ++ j) {
                std::memcpy(m_data.data() + dstofs + ofsmap[j],
                            s.m_data.data() + srcofs + s.layout.offsetOf(j),
                            s.layout.sizeOf(j));
            }
            dstofs += bs;
            srcofs += s.layout.byteSize();
        }
        return idx;
    }

    /// @brief Appends and merges members
    ///
    /// \see append(const DynamicGLSLStructArray&)
    template <typename TStruct>
    std::size_t append(const TStruct& s) {
        return append(static_cast<const DynamicGLSLStructArray&>(s));
    }

    /// @brief Appends matching members
    ///
    /// \see appendMatch(const DynamicGLSLStructArray&)
    template <typename TStruct>
    std::size_t appendMatch(const TStruct& s) {
        return appendMatch(static_cast<const DynamicGLSLStructArray&>(s));
    }

    /// @brief Appends and merges members
    /// 
    /// \see appendMerge(const DynamicGLSLStructArray&)
    template <typename TStruct>
    std::size_t appendMerge(const TStruct& s) {
        return appendMerge(static_cast<const DynamicGLSLStructArray&>(s));
    }

    /// @brief Copy from another array into this
    ///
    /// The source array need not have the same layout, in which case only
    /// members that exist in the layout of this array will be copied.
    HOTFISH_PUBLIC void copyFrom(const DynamicGLSLStructArray& other);

protected:
    StructureLayout layout;    ///< Structure layout
    std::vector<char> m_data;  ///< Structure data
    std::size_t n;             ///< Number of elements in the structure
};

inline DynamicGLSLStructArray StructureLayout::createArray(std::size_t n) const {
    return DynamicGLSLStructArray(*this, n);
}

/// @brief A dynamic structure of runtime-defined members
class DynamicGLSLStruct : private DynamicGLSLStructArray {
    friend class DynamicGLSLStructArray;

    inline static void addToLayout(StructureLayout& layout,
                                   const NameDef& def) {
        layout.add(def);
    }
    template <typename T>
    inline static void addToLayout(StructureLayout& layout,
                                   const NameDefValue<T>& def) {
        layout.add(def);
    }
    template <typename T>
    inline static void addToLayout(StructureLayout& layout, const T& value) {
        layout.add(glType<T>(), "");
    }
    template <typename... Args>
    inline static StructureLayout makeLayout(Args&&... args) {
        StructureLayout layout;
        (addToLayout(layout, std::forward<Args>(args)), ...);
        return layout;
    }
    void setMember(int i, const NameDef& def) {
    }
    template <typename T>
    void setMember(int i, const NameDefValue<T>& defval) {
        member<T>(i) = defval.value;
    }
    template <typename... Args, std::size_t... Is>
    void setArgs(std::index_sequence<Is...>, Args&&... args) {
        (setMember(Is, args), ...);
    }

public:
    /// Construct an empty structure with no layout or backing allocation.
    DynamicGLSLStruct() : DynamicGLSLStructArray() {}
    /// @brief Construct with a given layout
    DynamicGLSLStruct(const StructureLayout& layout)
        : DynamicGLSLStructArray(layout, 1) {}

    /// @brief Add a new member to the structure
    /// @tparam T Type of the new member
    /// @param name Name of the new member
    /// @return The index to the newly-added member
    template <typename T>
    std::size_t addMember(std::string_view name) {
        auto idx = DynamicGLSLStructArray::addMembers({{glType<T>(), name}});
        if (size() == 0) resize(1);
        return idx;
    }

    /// @brief Add a new member to the structure
    /// @param type GLSL type of the new member
    /// @param name Name of the new member
    /// @return The index to the newly-added member
    std::size_t addMember(const GLSLType& type, std::string_view name) {
        auto idx = DynamicGLSLStructArray::addMembers({{type, name}});
        if (size() == 0) resize(1);
        return idx;
    }

    /// @brief Create a dynamic structure from `NameDef` or `NameDefValue`
    /// arguments
    /// @tparam ...Args
    /// @param ...args
    template <typename... Args>
    static DynamicGLSLStruct make(Args&&... args) {
        auto layout = makeLayout(std::forward<Args>(args)...);
        auto st = DynamicGLSLStruct(layout);
        st.setArgs(std::index_sequence_for<Args...>{},
                   std::forward<Args>(args)...);
        return st;
    }

    /// @brief Access a member by name
    template <typename T>
    T& member(std::string_view name) {
        return DynamicGLSLStructArray::member<T>(0, name);
    }
    /// @brief Access a member by name
    template <typename T>
    const T& member(std::string_view name) const {
        return DynamicGLSLStructArray::member<T>(0, name);
    }
    /// @brief Access a member by index
    template <typename T>
    T& member(int index) {
        return DynamicGLSLStructArray::member<T>(0, index);
    }
    /// @brief Access a member by index
    template <typename T>
    const T& member(int index) const {
        return DynamicGLSLStructArray::member<T>(0, index);
    }

    /// @brief Sets a member value, or adds a new member if it does not exist
    /// @tparam T Type of member
    /// @param name Member name
    /// @param value Value to set
    template <typename T>
    void setOrAdd(std::string_view name, const T& value) {
        auto [found, idx] = layout.find(name);
        if (!found) {
            idx = addMember<T>(name);
            resize(1); // may be needed if the struct was initially empty
        }
        member<T>(idx) = value;
    }

    /// @brief Copy the contents of another structure into this one, matching by
    /// name
    void copyFrom(const DynamicGLSLStruct& other) {
        if (other.n > 0)
            DynamicGLSLStructArray::copyFrom(other);
    }
};

inline DynamicGLSLStruct StructureLayout::createStruct() const {
    return DynamicGLSLStruct(*this);
}

// Keep existing material declarations source compatible.
/// Compatibility name for a runtime GLSL structure.
using DynamicStruct = DynamicGLSLStruct;
/// Compatibility name for an array with a runtime GLSL structure layout.
using DynamicStructArray = DynamicGLSLStructArray;

/// @brief Implements an expandable set of dynamically-typed attribute arrays, each of the same length.
///
/// The intended purpose is for storing custom attributes associated with vertices, edges. polygons, etc.
/// Attributes can be accessed as typed arrays, and elements can be accessed as a bundles of properties.
class DynamicAttributeSet {
    struct ArrayBase {
        std::string name;
        ArrayBase(std::string_view name) : name(name) {}
        virtual ~ArrayBase() = default;
        virtual std::type_index type() const noexcept = 0;
        virtual std::size_t size() const noexcept = 0;
        virtual void resize(std::size_t n) = 0;
        virtual std::size_t dataByteLength() const noexcept = 0;
        virtual std::unique_ptr<ArrayBase> copy() const noexcept = 0;
        virtual std::unique_ptr<ArrayBase> select(std::span<const int> rows) const = 0;
        virtual void insert(int i, int n) = 0;
        virtual std::unique_ptr<DataStream> stream() const noexcept = 0;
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
        std::unique_ptr<ArrayBase> select(std::span<const int> rows) const override {
            auto result = std::make_unique<TypedArray<T>>(name, 0);
            result->data.reserve(rows.size());
            for (int row : rows)
                result->data.push_back(data[row]);
            return result;
        }
        void insert(int i, int n) override { data.insert(data.begin() + i, n, T {}); }
        std::unique_ptr<DataStream> stream() const noexcept override {
            return std::make_unique<VectorDataStream<T>>(data);
        }
    };

    template <typename T>
    static TypedArray<T>* typedArray(ArrayBase* array) noexcept {
#ifdef __APPLE__
        // Hidden RTTI for the same template can have separate identities in the SDK and its clients.
        return std::string_view(array->type().name()) == typeid(T).name()
            ? static_cast<TypedArray<T>*>(array) : nullptr;
#else
        return dynamic_cast<TypedArray<T>*>(array);
#endif
    }

    typedef std::unique_ptr<ArrayBase> ArrayPtr;

    std::vector<ArrayPtr> a;
    std::unordered_map<std::string_view, int> m;
    int n;

public:
    /// @brief Reference to an array element
    class ObjectRef {
        friend class DynamicAttributeSet;
        DynamicAttributeSet* a;
        int i;
        ObjectRef(DynamicAttributeSet* array, int index) : a(array), i(index) {}
    public:
        /// @brief Iterator pattern `value_type`
        using value_type = ObjectRef;
        /// @brief Iterator pattern `difference_type`
        using difference_type = void;
        /// @brief Iterator pattern `pointer` type
        using pointer = value_type*;
        /// @brief Iterator pattern `reference` type
        using reference = const value_type&;
        /// @brief Iterator category
        using iterator_category = std::forward_iterator_tag;

        /// @brief Gets a reference to a property value
        /// @tparam T Type of the property
        /// @param name Name of the property
        /// @return A reference to that property's value for this element
        template <typename T>
        T& get(std::string_view name) {
            auto it = a->m.find(name);
            if (it == a->m.end())
                throw std::out_of_range(
                    std::string("DynamicAttributeSet does not contain property ") +
                    std::string(name));
            auto* property = typedArray<T>(a->a[it->second].get());
            if (!property)
                throw std::out_of_range(
                    std::string("DynamicAttributeSet property " + std::string(name) +
                                " is not of type " + typeid(T).name()));
            return property->data[this->i];
        }

        /// @brief Sets the value of a property
        /// @tparam T Type of the property
        /// @param name Name of the property
        /// @param value Value to set
        /// @return A reference to the property value that was set
        template <typename T>
        T& set(std::string_view name, const T& value) {
            return get<T>(name) = value;
        }

        /// @brief Reference-equality
        /// @param other Element to compare with
        /// @return `true` if this element is reference-equal to `other`
        bool operator == (const ObjectRef& other) { return a == other.a && i == other.i; }
        /// @brief Reference-inequality
        /// @param other Element to compare with
        /// @return `true` if this element is not reference-equal to `other`
        bool operator != (const ObjectRef& other) { return a != other.a || i != other.i; }
        /// @brief A reference to the element (used for iteration)
        /// @return A reference to `*this`
        reference operator *() { return *this; }
        /// @brief A pointer to the element (used for iteration)
        /// @return `this`
        pointer operator ->() { return this; }
        /// @brief Increments the element index (moves to the next element in the array)
        /// @return `*this`
        ObjectRef& operator ++() { ++i; return *this; }
        /// @brief Increments the element index and returns a reference to the previous element
        /// @return A reference to the previous element in the array
        ObjectRef operator ++(int) { auto tmp = *this; ++i; return tmp; }
        /// @brief Returns a reference to an element at a relative position in the array
        /// @param ofs The relative position
        /// @return A reference to the element at `i + ofs`
        ObjectRef operator +(int ofs) { return ObjectRef(a, i + ofs); }
    };

    /// @brief A reference to the array storage for a specific property
    /// @tparam T Type of the property
    template <typename T>
    class PropArrayRef {
        friend class DynamicAttributeSet;

        DynamicAttributeSet* a;
        TypedArray<T>* t;
        int p;

        PropArrayRef(DynamicAttributeSet* a, int p) : a(a), t(typedArray<T>(a->a[p].get())), p(p) {}
    public:
        /// Construct an unbound typed attribute reference.
        PropArrayRef() : a(nullptr), t(nullptr), p(0) {}
        /// @brief Copy constructor
        PropArrayRef(const PropArrayRef& other) = default;
        /// @brief Move constructor
        PropArrayRef(PropArrayRef&& other) = default;
        /// @brief Assignment operator
        PropArrayRef& operator =(const PropArrayRef& other) = default;

        /// @brief Return a reference to the element at `idx`
        T& operator [](int idx) { return t->data[idx]; }
        /// @brief Return a const reference to the element at `idx`
        const T& operator [](int idx) const { return t->data[idx]; }

        /// @brief Returns an iterator pointing to the first value in the property array
        /// @return An iterator of the underlying property storage
        auto begin() { return t->data.begin(); }
        /// @brief Returns an iterator point to the end of the property array
        /// @return An iterator for the end of the underlying property storage
        auto end() { return t->data.end(); }
        /// @brief Insert multiple elements into the array
        /// Note that this will default-construct the other properties for the new elements.
        /// @tparam It Iterator type for the array values to be inserted
        /// @param pos Position to insert at
        /// @param b First value to copy
        /// @param e End of the values to copy
        template <typename It>
        void insert(typename TypedArray<T>::iterator pos, It b, It e) {
            a->insert((*a)[pos - begin()], b, e, [this](ObjectRef o, const T& v){
                t->data[o.i] = v;
            });
        }
        /// @brief Replace a section of the array with the provided data
        /// @param idx Index from which to start replacing
        /// @param data Data to replace with
        void replace(int idx, std::initializer_list<T> data) {
            for (auto it = data.begin(); it != data.end(); ++it)
                t->data[idx++] = *it;
        }
        /// @brief Gets a pointer to the underlying data for this property
        T* data() { return t->data.data(); }
        /// @brief Gets a constant pointer to the underlying data for this property
        const T* data() const noexcept { return t->data.data(); }
        /// @brief `true` if this accessor belongs to the given array
        inline bool belongsTo(const DynamicAttributeSet& array) const noexcept {
            return a == &array && p >= 0 && static_cast<std::size_t>(p) < array.a.size() && array.a[p].get() == t;
        }
    };

    /// @brief Append a new element to the array
    /// @return A reference to the newly-appended element
    ObjectRef append() {
        resize(n + 1);
        return ObjectRef(this, n - 1);
    }

    /// @brief Iterator for the first element in the array
    /// @return An `ObjectRef` iterator
    ObjectRef begin() { return ObjectRef(this, 0); }

    /// @brief Iterator for the end of the array
    /// @return An `ObjectRef` iterator
    ObjectRef end() { return ObjectRef(this, n); }

    /// @brief Returns a reference to the element at a specific index
    /// @param index Index of the element
    /// @return A reference to the element
    ObjectRef operator [](int index) noexcept { return ObjectRef(this, index); }

    /// Create an empty set with no named attributes or objects.
    DynamicAttributeSet() : n(0), a(), m() {}

    /// @brief Copy constructor
    /// @param other `DynamicAttributeSet` to copy
    DynamicAttributeSet(const DynamicAttributeSet& other) : a(), m() {
        n = other.n;
        for (int i = 0; i < other.a.size(); ++ i) {
            a.push_back(other.a[i]->copy());
            m.insert_or_assign(a[i]->name, i);
        }
    }

    /// @brief Move constructor
    /// @param other `DynamicAttributeSet` from which to move data (will be left in an invalid state)
    DynamicAttributeSet(DynamicAttributeSet&& other) noexcept : n(other.n), a(std::move(other.a)), m(std::move(other.m)) { }

    /// @brief Construct a new `DynamicAttributeSet` with a single property
    /// @tparam TIt Iterator type for the initial values to copy to the array
    /// @param propName Name of the property
    /// @param begin Iterator for the first value to copy
    /// @param end Iterator for the end of the values to copy
    template <typename TIt>
    DynamicAttributeSet(std::string_view propName, TIt begin, TIt end) {
        using TItem = typename std::iterator_traits<TIt>::value_type;
        a.push_back(std::make_unique<TypedArray<TItem>>(propName, begin, end));
        m.insert_or_assign(a[0]->name, 0);
        n = a[0]->size();
    }

    /// @brief Copy-assignment
    /// @param other `DynamicAttributeSet` to copy
    /// @return A reference to this array
    DynamicAttributeSet& operator =(const DynamicAttributeSet& other) {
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

    /// @brief Move-assignment
    /// @param other `DynamicAttributeSet` to move (will be left in an invalid state)
    /// @return A reference to this array
    DynamicAttributeSet& operator =(DynamicAttributeSet&& other) noexcept {
        if (this != &other) {
            n = other.n;
            a = std::move(other.a);
            m = std::move(other.m);
        }
        return *this;
    }

    /// @brief Returns the size of the array
    /// @return The size of the array
    int size() const noexcept { return n; }

    /// Copy selected rows in the requested order, retaining every attribute type.
    DynamicAttributeSet select(std::span<const int> rows) const {
        if (std::ranges::any_of(rows, [&](int index) { return index < 0 || index >= n; }))
            throw std::out_of_range("attribute row is out of range");
        if (rows.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("too many attribute rows");
        DynamicAttributeSet result;
        result.n = static_cast<int>(rows.size());
        for (const auto& array : a) {
            result.a.push_back(array->select(rows));
            result.m.insert_or_assign(result.a.back()->name, static_cast<int>(result.a.size() - 1));
        }
        return result;
    }

    /// Copy one attribute from the specified rows of another domain.
    void copyAttribute(std::string_view name, const DynamicAttributeSet& source, std::span<const int> rows) {
        if (rows.size() != static_cast<std::size_t>(n) ||
            std::ranges::any_of(rows, [&](int index) { return index < 0 || index >= source.n; }))
            throw std::out_of_range("attribute rows do not match the target domain");
        if (m.contains(name))
            throw std::invalid_argument("target attribute already exists");
        const auto& array = source.a.at(source.m.at(name));
        a.push_back(array->select(rows));
        m.emplace(a.back()->name, static_cast<int>(a.size() - 1));
    }

    /// @brief Resizes the array, default-initializing any new properties
    /// @param n The new size of the array
    void resize(int n) {
        this->n = n;
        for (auto& it : a) it->resize(n);
    }

    /// @brief Get a view of the attributes in this set
    /// @return An iterable view of the attribute names as `std::string`
    auto attributes() const {
        return keys(this->m);
    }

    /// @brief Tests whether an attribute is of a given type
    /// @tparam T The type to test
    /// @param attribute The attribute name
    /// @return True if the attribute type matches `T`
    template <typename T>
    bool attributeIsType(std::string_view attribute) const {
        auto it = m.find(attribute);
        return it != m.end() && typedArray<T>(a[it->second].get());
    }

    /// @brief Inserts new elements using a custom inserter
    /// @tparam It Iterator for the elements to insert
    /// @tparam Ins Functor that copies a new element into the array
    /// @param location Position at which to insert
    /// @param begin Iterator for the first value to insert
    /// @param end Iterator for the end of the values to insert
    /// @param inserter Functor with signature `void (ObjectRef, It::reference)`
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

    /// @brief Inserts `count` element at `index`
    /// @param index First index to insert at
    /// @param count Number of elements to insert
    /// @return A reference to the first newly-inserted element
    ObjectRef insert(int index, int count) {
        for (auto& p : a)
            p->insert(index, count);
        n += count;
        return ObjectRef(this, index);
    }

    /// @brief Add a property to the array
    /// @tparam T Type of the property
    /// @param name Name of the property
    /// @return A reference to the property array
    template <typename T>
    PropArrayRef<T> addProperty(std::string_view name) {
        int i = a.size();
        a.push_back(std::make_unique<TypedArray<T>>(name, n, T{}));
        m.insert_or_assign(a.back()->name, i);
        return PropArrayRef<T>(this, i);
    }

    /// @brief Add a property to the array, initialized from a collection
    /// @tparam C The collection type
    /// @param name The name of the property
    /// @param elements Initializer collection (must be same size as the attribute array)
    /// @return A reference to the property array
    template <typename C>
    auto addProperty(std::string_view name, const C& elements) {
        using T = typename std::iterator_traits<typename C::iterator>::value_type;
        const auto n_e = std::size(elements);
        if (n != n_e) throw std::out_of_range("Size of array does not match number of initializers");
        int i = a.size();
        a.push_back(std::make_unique<TypedArray<T>>(name, std::begin(elements), std::end(elements)));
        m.insert_or_assign(a.back()->name, i);
        return PropArrayRef<T>(this, i);
    }

    /// @brief Checks whether this array has a named property
    /// @param name Name of the property
    /// @return `true` if the array has a property of that name
    bool hasProperty(std::string_view name) const {
        return m.find(name) != m.end();
    }

    /// @brief Gets a reference to the typed array for a property
    /// @tparam T Type of the property
    /// @param name Name of the property
    /// @return A reference to the typed property array
    template <typename T>
    PropArrayRef<T> property(std::string_view name) {
        auto it = m.find(name);
        if (it == m.end())
            throw std::range_error(std::string("no property ") +
                                   std::string(name));
        return PropArrayRef<T>(this, it->second);
    }

    /// @brief Renames a property
    /// @param oldName Old property name
    /// @param newName New property name
    void renameProperty(std::string_view oldName, std::string_view newName) {
        auto it = m.find(oldName);
        if (it == m.end())
            throw std::out_of_range(
                std::string("DynamicAttributeSet does not contain property ") +
                std::string(oldName));
        int index = it->second;
        std::string name(newName);
        auto entry = m.extract(it);
        m.erase(name);
        a[index]->name.swap(name);
        entry.key() = a[index]->name;
        m.insert(std::move(entry));
    }

    /// @brief Removes a property from the array
    /// @param name Name of the property to remove
    /// @return `true` if the property was removed; `false` otherwise
    bool deleteProperty(std::string_view name) {
        auto it = m.find(name);
        if (it == m.end())
            return false;
        const int index = it->second;
        m.erase(it);
        a.erase(a.begin() + index);
        for (auto& [_, position] : m)
            if (position > index)
                --position;
        return true;
    }

    /// @brief Get a `DataStream` for an attribute
    /// @param name Name of the attribute
    /// @return A unique pointer to a suitable stream
    std::unique_ptr<DataStream> attributeStream(std::string_view name) {
        auto it = m.find(name);
        if (it == m.end()) return std::make_unique<EmptyDataStream>();
        return a[it->second]->stream();
    }

    /// @brief Gets a pointer to the storage for a property
    /// @tparam T The property type
    /// @param name Name of the property
    /// @return A pointer to a (contiguous) array of `T` of at least length `size()`
    template <typename T>
    T* data(std::string_view name) {
        auto it = m.find(name);
        if (it == m.end())
            return nullptr;
        auto* property = typedArray<T>(a[it->second].get());
        return property ? property->data.data() : nullptr;
    }

    /// @brief Gets a pointer to the storage for a property
    /// @tparam T The property type
    /// @param name Name of the property
    /// @return A pointer to a (contiguous) array of `T` of at least length `size()`
    template <typename T>
    const T* data(std::string_view name) const {
        auto it = m.find(name);
        if (it == m.end())
            return nullptr;
        const auto* property = typedArray<T>(a[it->second].get());
        return property ? property->data.data() : nullptr;
    }

    /// @brief Gets the byte-length of the storage for a property
    /// @param name Name of the property
    /// @return The number of bytes required to store the value of this property for
    /// all array elements
    std::size_t dataByteLength(std::string_view name) const {
        auto it = m.find(name);
        if (it == m.end())
            return 0;
        return a[it->second]->dataByteLength();
    }
};

} // namespace hotfish

namespace std {

/// @brief Hash function for @ref hotfish::GLSLType
template <>
struct hash<hotfish::GLSLType> {
    /// @brief Gets the hash code for the `GLSLType` object
    std::size_t operator()(const hotfish::GLSLType& t) const {
        std::size_t h = std::hash<std::string_view>()(t.baseType);
        for (auto d : t.arrayDims) h ^= d + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

} // namespace std

#endif // INC_HOTFISH_DYNSTRUCT_HPP
