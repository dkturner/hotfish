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
    std::size_t offsetOf(int index) const {
        return m_offsets[index];
    }
    /// @brief Return the byte size allocated to the member at `index`
    /// @param index Index of the member
    /// @return The number of bytes the member occupies in the structure
    std::size_t sizeOf(int index) const {
        return m_offsets[index + 1] - m_offsets[index];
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
    DynamicStructArray() : layout(), m_data(), n(0) {}

    /// @brief Construct a new array with the given layout
    DynamicStructArray(const StructureLayout& layout, std::size_t n = 0)
        : layout(layout),
          m_data(layout.byteSize() * n, 0),
          n(n) {}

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
        for (int i = 0; i < n; ++i) {
            std::memcpy(newData.data() + newOfs, m_data.data() + oldOfs,
                        oldSize);
            oldOfs += oldSize;
            newOfs += newSize;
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
    std::size_t append(const DynamicStructArray& s) {
        if (this->layout != s.layout)
            throw std::invalid_argument(
                "trying to append structure of different type");
        auto idx = n;
        resize(n + s.n);
        const std::size_t bs = layout.byteSize();
        const std::size_t ofs = bs * idx;
        const std::size_t len = bs * s.n;
        guardBounds(ofs, len);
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
    std::size_t appendMatch(const DynamicStructArray& s) {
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
                ofsmap.push_back(-1);
        }
        for (int i = 0; i < ofsmap.size(); ++i)
            if (ofsmap[i] != -1) ofsmap[i] = layout.offsetOf(i);
        resize(n + s.n);
        const std::size_t bs = layout.byteSize();
        const std::size_t len = bs * s.n;
        std::size_t dstofs = bs * idx;
        guardBounds(dstofs, len);
        std::size_t srcofs = 0;
        for (int i = 0; i < s.n; ++i) {
            for (int j = 0; j < s.layout.size(); ++j) {
                if (ofsmap[j] != -1)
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
    std::size_t appendMerge(const DynamicStructArray& s) {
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
    /// \see append(const DynamicStructArray&)
    template <typename TStruct>
    std::size_t append(const TStruct& s) {
        return append(static_cast<const DynamicStructArray&>(s));
    }

    /// @brief Appends matching members
    ///
    /// \see appendMatch(const DynamicStructArray&)
    template <typename TStruct>
    std::size_t appendMatch(const TStruct& s) {
        return appendMatch(static_cast<const DynamicStructArray&>(s));
    }

    /// @brief Appends and merges members
    /// 
    /// \see appendMerge(const DynamicStructArray&)
    template <typename TStruct>
    std::size_t appendMerge(const TStruct& s) {
        return appendMerge(static_cast<const DynamicStructArray&>(s));
    }

    /// @brief Copy from another array into this
    ///
    /// The source array need not have the same layout, in which case only
    /// members that exist in the layout of this array will be copied.
    HOTFISH_PUBLIC void copyFrom(const DynamicStructArray& other);

protected:
    StructureLayout layout;    ///< Structure layout
    std::vector<char> m_data;  ///< Structure data
    std::size_t n;             ///< Number of elements in the structure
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

    /// @brief Add a new member to the structure
    /// @tparam T Type of the new member
    /// @param name Name of the new member
    /// @return The index to the newly-added member
    template <typename T>
    std::size_t addMember(std::string_view name) {
        auto idx = DynamicStructArray::addMembers({{glType<T>(), name}});
        if (size() == 0) resize(1);
        return idx;
    }

    /// @brief Add a new member to the structure
    /// @param type GLSL type of the new member
    /// @param name Name of the new member
    /// @return The index to the newly-added member
    std::size_t addMember(const GLSLType& type, std::string_view name) {
        auto idx = DynamicStructArray::addMembers({{type, name}});
        if (size() == 0) resize(1);
        return idx;
    }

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
    void copyFrom(const DynamicStruct& other) {
        if (other.n > 0)
            DynamicStructArray::copyFrom(other);
    }
};

inline DynamicStruct StructureLayout::createStruct() const {
    return DynamicStruct(*this);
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
