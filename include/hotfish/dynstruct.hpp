#ifndef INC_HOTFISH_DYNSTRUCT_HPP
#define INC_HOTFISH_DYNSTRUCT_HPP

#include <algorithm>
#include <cstring>
#include <memory>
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

template<> inline GLSLType glType<Mat4f>()    { return { "mat4", {}}; }
template<> inline GLSLType glType<Mat3f>()    { return { "mat3", {}}; }
template<> inline GLSLType glType<Vec2i>()    { return { "ivec2", {}}; }
template<> inline GLSLType glType<Vec3i>()    { return { "ivec3", {}}; }
template<> inline GLSLType glType<Vec2f>()    { return { "vec2", {}}; }
template<> inline GLSLType glType<Vec3f>()    { return { "vec3", {}}; }
template<> inline GLSLType glType<Vec4f>()    { return { "vec4", {}}; }
template<> inline GLSLType glType<RGB>()      { return { "vec3", {}}; }
template<> inline GLSLType glType<RGBA>()     { return { "vec4", {}}; }
template<> inline GLSLType glType<sRGB>()     { return { "vec3", {}}; }
template<> inline GLSLType glType<sRGBA>()    { return { "vec4", {}}; }
template<> inline GLSLType glType<float>()    { return { "float", {}}; }
template<> inline GLSLType glType<int32_t>()  { return { "int", {}}; }
template<> inline GLSLType glType<uint32_t>() { return { "uint", {}}; }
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

struct DynamicStructArray;
struct DynamicStruct;

/// @brief Layout of a data structure passed to shaders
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
    HOTFISH_PUBLIC std::size_t offsetOf(int index) const {
        return m_offsets[index];
    }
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
    DynamicStructArray createArray(std::size_t n) const;

    /// @brief Create an in-memory dynamic structure for this layout
    DynamicStruct createStruct() const;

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
    std::size_t m_bytesize;
};

/// @brief An array of in-memory structures, with layout defined by
/// `StructureLayout`
class DynamicStructArray {
    inline void guardBounds(std::size_t ofs, std::size_t memSize) const {
        if (ofs < 0 || ofs + memSize > m_data.size())
            throw std::logic_error("Invalid dynamic structure access");
    }

public:
    /// @brief Proxy for an element of the array
    template <typename RefType>
    class ArrayElementRef {
        friend class DynamicStructArray;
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
    DynamicStructArray() {}

    /// @brief Construct a new array with the given layout
    DynamicStructArray(const StructureLayout& layout, std::size_t n = 0)
        : layout(layout),
          m_data(layout.byteSize() * n, 0),
          n(n) {}

    /// @brief Copy constructor
    DynamicStructArray(const DynamicStructArray& other)
        : layout(other.layout),
          m_data(other.m_data),
          n(other.n) {}

    /// @brief Move constructor
    DynamicStructArray(DynamicStructArray&& other)
        : layout(std::move(other.layout)),
          m_data(std::move(other.m_data)),
          n(other.n) {}

    /// @brief Assignment operator
    DynamicStructArray& operator =(const DynamicStructArray& other) {
        layout = other.layout;
        m_data = other.m_data;
        n = other.n;
        return *this;
    }

    /// @brief Gets the structure at `index`
    ArrayElementRef<DynamicStructArray&> operator[](int index) {
        return ArrayElementRef<DynamicStructArray&>(*this,
                                                    index * layout.byteSize());
    }

    /// @brief Gets the structure at `index`
    ArrayElementRef<const DynamicStructArray&> operator[](int index) const {
        return ArrayElementRef<const DynamicStructArray&>(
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
    ///
    /// If the structure is not of the same type, an exception will be thrown
    void append(const DynamicStruct& s);

    /// @brief Copy from another array into this
    ///
    /// The source array need not have the same layout, in which case only
    /// members that exist in the layout of this array will be copied.
    HOTFISH_PUBLIC void copyFrom(const DynamicStructArray& other);

private:
    StructureLayout layout;
    std::vector<char> m_data;
    std::size_t n;
};

inline DynamicStructArray StructureLayout::createArray(std::size_t n) const {
    return DynamicStructArray(*this, n);
}

/// @brief A dynamic structure of runtime-defined members
class DynamicStruct : private DynamicStructArray {
    friend class DynamicStructArray;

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
    DynamicStruct() : DynamicStructArray() {}
    /// @brief Construct with a given layout
    DynamicStruct(const StructureLayout& layout)
        : DynamicStructArray(layout, 1) {}
    /// @brief Copy constructor
    DynamicStruct(const DynamicStruct& other) : DynamicStructArray(other) {}
    /// @brief Move constructor
    DynamicStruct(DynamicStruct&& other) : DynamicStructArray(other) {}
    /// @brief Create a dynamic structure from `NameDef` or `NameDefValue`
    /// arguments
    /// @tparam ...Args
    /// @param ...args
    template <typename... Args>
    static DynamicStruct make(Args&&... args) {
        auto layout = makeLayout(std::forward<Args>(args)...);
        auto st = DynamicStruct(layout);
        st.setArgs(std::index_sequence_for<Args...>{},
                   std::forward<Args>(args)...);
        return st;
    }

    /// @brief Assignment operator
    DynamicStruct& operator = (const DynamicStruct& other) {
        static_cast<DynamicStructArray&>(*this) = other;
        return *this;
    }

    /// @brief Access a member by name
    template <typename T>
    T& member(std::string_view name) {
        return DynamicStructArray::member<T>(0, name);
    }
    /// @brief Access a member by name
    template <typename T>
    const T& member(std::string_view name) const {
        return DynamicStructArray::member<T>(0, name);
    }
    /// @brief Access a member by index
    template <typename T>
    T& member(int index) {
        return DynamicStructArray::member<T>(0, index);
    }
    /// @brief Access a member by index
    template <typename T>
    const T& member(int index) const {
        return DynamicStructArray::member<T>(0, index);
    }

    /// @brief Copy the contents of another structure into this one, matching by
    /// name
    void copyFrom(const DynamicStruct& other) {
        DynamicStructArray::copyFrom(other);
    }
};

inline DynamicStruct StructureLayout::createStruct() const {
    return DynamicStruct(*this);
}

inline void DynamicStructArray::append(const DynamicStruct& s) {
    if (this->layout != s.layout)
        throw std::invalid_argument(
            "trying to append structure of different type");
    auto idx = n;
    resize(n + 1);
    const std::size_t bs = layout.byteSize();
    const std::size_t ofs = bs * idx;
    guardBounds(ofs, bs);
    std::memcpy(m_data.data() + ofs, s.m_data.data(), bs);
}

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
