// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#include <hotfish/shadergraph.hpp>
#include <hotfish/geometry.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <zstd.h>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <memory_resource>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <iomanip>
#include <unordered_set>

#include "debug.hpp"
#include "scene_animation.hpp"

namespace h = hotfish;
namespace s = hotfish::scene;
namespace g = hotfish::geom;
namespace f = hotfish::shader;

s::Technique* _addImportedTechnique(s::Scene& scene, const f::ShaderDef& definition,
                                    const f::PipelineConfiguration& configuration);

struct BlenderType;

struct BlenderField { // because BlenderMember was just too much
    const char* name;
    const BlenderType* type;
    const char* decl;
    std::pmr::vector<int> shape;
    int indirection;
    int totalSize;
};

struct BlenderType {
    const char* name;
    int size;
    int primitiveType;
    std::pmr::vector<BlenderField> fields;
};

template<typename TList>
int product(const TList& list) {
    int p = 1;
    for (auto x : list)
        p *= x;
    return p;
}

static constexpr std::array<std::string_view, 16> primitiveTypenames = {
    "void", "bool", "char", "uchar", "int8_t",  "uint8_t",  "short", "ushort",
    "int",  "uint", "long", "ulong", "int64_t", "uint64_t", "float", "double"};

static constexpr int bdVoid = 0, bdBool = 1, bdChar = 2, bdUchar = 3,
                     bdInt8_t = 4, bdUint8_t = 5, bdShort = 6, bdUshort = 7,
                     bdInt = 8, bdUint = 9, bdLong = 10, bdUlong = 11,
                     bdInt64_t = 12, bdUint64_t = 13, bdFloat = 14,
                     bdDouble = 15;

std::string primitiveStr(const BlenderType* type, const char* data) {
    switch (type->primitiveType) {
        case bdChar: return std::to_string(*data);
        case bdShort: return std::to_string(*reinterpret_cast<const int16_t*>(data));
        case bdInt: return std::to_string(*reinterpret_cast<const int32_t*>(data));
        case bdLong:
        case bdInt64_t: return std::to_string(*reinterpret_cast<const int64_t*>(data));
        case bdInt8_t: return std::to_string(*reinterpret_cast<const int8_t*>(data));
        case bdUchar: return std::to_string(*reinterpret_cast<const unsigned char*>(data));
        case bdUshort: return std::to_string(*reinterpret_cast<const uint16_t*>(data));
        case bdUlong:
        case bdUint64_t: return std::to_string(*reinterpret_cast<const uint64_t*>(data));
        case bdFloat: return std::to_string(*reinterpret_cast<const float*>(data));
        case bdDouble: return std::to_string(*reinterpret_cast<const double*>(data));
        case bdBool: return (*data != 0) ? "true" : "false";
        case bdVoid:
        default: return "(void)";
    }
}

int primitiveInt(const BlenderType* type, const char* data) {
    switch (type->primitiveType) {
        case bdChar: return *data;
        case bdShort: return *reinterpret_cast<const int16_t*>(data);
        case bdInt:return *reinterpret_cast<const int32_t*>(data);
        case bdLong:
        case bdInt64_t: return *reinterpret_cast<const int64_t*>(data);
        case bdInt8_t: return *reinterpret_cast<const int8_t*>(data);
        case bdUchar: return *reinterpret_cast<const unsigned char*>(data);
        case bdUshort: return *reinterpret_cast<const uint16_t*>(data);
        case bdUlong:
        case bdUint64_t: return *reinterpret_cast<const uint64_t*>(data);
        case bdFloat: return *reinterpret_cast<const float*>(data);
        case bdDouble: return *reinterpret_cast<const double*>(data);
        case bdBool: return *data != 0;
        case bdVoid:
        default: return 0;
    }
}

float primitiveFloat(const BlenderType* type, const char* data) {
    switch (type->primitiveType) {
        case bdChar: return *data;
        case bdShort: return *reinterpret_cast<const int16_t*>(data);
        case bdInt:return *reinterpret_cast<const int32_t*>(data);
        case bdLong:
        case bdInt64_t: return *reinterpret_cast<const int64_t*>(data);
        case bdInt8_t: return *reinterpret_cast<const int8_t*>(data);
        case bdUchar: return *reinterpret_cast<const unsigned char*>(data);
        case bdUshort: return *reinterpret_cast<const uint16_t*>(data);
        case bdUlong:
        case bdUint64_t: return *reinterpret_cast<const uint64_t*>(data);
        case bdFloat: return *reinterpret_cast<const float*>(data);
        case bdDouble: return *reinterpret_cast<const double*>(data);
        case bdBool: return *data != 0;
        case bdVoid:
        default: return 0;
    }
}

void* primitivePointer(const BlenderType* type, const char* data) {
    std::array<char, sizeof(void*)> ch {};
    for (int i = 0; i < type->size && i < sizeof(void*); ++ i)
        ch[i] = data[i];
    return *reinterpret_cast<void**>(ch.data());
}

static const char* hex = "0123456789ABCDEF";

std::string ptrToHex(const void* ptr) {
    if (ptr == nullptr)
        return "null";
    uint64_t val = reinterpret_cast<uint64_t>(ptr);
    char str[16];
    for (int i = 0; i < 16; ++i)
        str[i] = hex[(val >> (15 - i)) & 0x0f];
    return std::string(str, 16);
}

static std::string arrayStr(const BlenderField* field, const void* data) {
    if (field->type->primitiveType == bdChar && field->shape.size() == 1)
        return "\"" + std::string(reinterpret_cast<const char*>(data), field->shape[0]) + "\"";
    std::vector<int> index;
    index.resize(field->shape.size());
    const char* ptr = reinterpret_cast<const char*>(data);
    std::stringstream str;
    for (int i = 0; i < index.size(); ++ i)
        str << "{ ";
    while (true) {
        str << primitiveStr(field->type, ptr);
        ptr += field->type->size;
        for (int i = index.size()-1; i >= 0; i--) {
            ++index[i];
            if (index[i] == field->shape[i]) {
                str << " }";
                if (i == 0)
                    return str.str();
                index[i] = 0;
            } else
                break;
        }
        str << ", ";
    }
}

class BlenderList;
class BlenderArray;
class BlenderFile;

static std::string blendString(std::span<const char> bytes) {
    if (bytes.empty()) return {};
    const auto* end = static_cast<const char*>(std::memchr(bytes.data(), 0, bytes.size()));
    return std::string(bytes.data(), end ? end : bytes.data() + bytes.size());
}

class BlenderObject {
   public:
    class FieldValue {
       public:
        std::string str() const;

        operator std::string() const { return str(); }
        operator BlenderObject();
        operator BlenderArray();
        operator BlenderList();
        operator int() const {
            if (!m_field) throw std::runtime_error("Missing Blender integer field");
            return primitiveInt(m_field->type, m_data);
        }
        float asFloat() const {
            return primitiveFloat(m_field->type, m_data);
        }
        g::Vec2f asVec2() const {
            auto p = asArray<float>();
            if (p == nullptr) return g::Vec2f();
            return {p[0], p[1]};
        }
        g::Vec3f asVec3() const {
            auto p = asArray<float>();
            if (p == nullptr) return g::Vec3f();
            return {p[0], p[1], p[2]};
        }
        g::Vec4f asVec4() const {
            auto p = asArray<float>();
            if (p == nullptr) return g::Vec4f();
            return {p[0], p[1], p[2], p[3]};
        }
        operator void*() const {
            return primitivePointer(m_field->type, m_data);
        }

        BlenderArray asArray(std::string_view type, int size);

        template <typename T>
        T* asArray() {
            if (m_field->indirection == 0)
                return nullptr;
            return reinterpret_cast<T*>(const_cast<char*>(m_data));
        }

        template <typename T>
        const T* asArray() const {
            if (!m_field || m_field->indirection != 0 || m_field->shape.size() != 1) return nullptr;
            return reinterpret_cast<const T*>(m_data);
        }

        inline bool isNull() const { return m_data == nullptr; }

        static const FieldValue Null;

       private:
        friend class BlenderObject;
        const BlenderObject* m_object;
        const BlenderField* m_field;
        const char* m_data;

        FieldValue(const BlenderObject* object, const BlenderField* field, const char* data)
            : m_object(object), m_field(field), m_data(data) {}
        FieldValue() : m_field(nullptr), m_data(nullptr) {}
    };

    class AttributesView {
       public:
        class Iterator {
           public:
            using iterator_category = std::forward_iterator_tag;
            using value_type = std::pair<std::string, FieldValue>;
            using difference_type = std::ptrdiff_t;
            using pointer = value_type*;
            using reference = value_type&;

            inline value_type& operator*() {
                if (cur.second.isNull()) throw std::out_of_range("bad index");
                return cur;
            }
            inline const value_type& operator*() const {
                if (cur.second.isNull()) throw std::out_of_range("bad index");
                return cur;
            }
            inline Iterator& operator ++() { ++fieldIndex; setCur(); return *this; }
            inline Iterator operator++(int) { auto retval = Iterator(object, fieldIndex); ++(*this); return retval; }
            inline bool operator ==(Iterator other) const { return object == other.object && fieldIndex == other.fieldIndex; }
            inline bool operator !=(Iterator other) const { return !(*this == other); }

           private:
            friend class AttributesView;
            const BlenderObject* object;
            int fieldIndex;
            value_type cur;

            Iterator(const BlenderObject* object, int fieldIndex)
                : object(object),
                  fieldIndex(fieldIndex),
                  cur("", FieldValue::Null) {
                setCur();
            }

            inline void setCur() {
                if (fieldIndex < 0 || fieldIndex >= object->m_type->fields.size()) {
                    cur = value_type("", FieldValue::Null);
                    return;
                }
                std::string name = object->m_type->fields[fieldIndex].name;
                cur = value_type(name, object->attr(name));
            }
        };

        typedef typename AttributesView::Iterator iterator;
        typedef typename AttributesView::Iterator const_iterator;

        iterator begin() { return cbegin(); }
        iterator end() { return cend(); }
        const_iterator cbegin() const { return Iterator(obj, 0); }
        const_iterator cend() const { return Iterator(obj, obj->m_type->fields.size()); }

       private:
        friend class BlenderObject;
        const BlenderObject* obj;
        AttributesView(const BlenderObject* object): obj(object) {}
    };

    BlenderObject(const BlenderFile* file, const BlenderType* type, const char* baseData,
                  int arraySize, size_t byteSize)
        : m_file(file), m_type(type), m_baseData(baseData), m_arraySize(arraySize), m_byteSize(byteSize) {}

    BlenderObject(): m_file(nullptr), m_type(nullptr), m_baseData(nullptr), m_arraySize(0) {}

    AttributesView attributes() const { return AttributesView(this); }
    
    bool hasAttr(std::string_view fieldName) const {
        if (m_type == nullptr) return false;
        for (int i = 0; i < m_type->fields.size(); ++ i)
            if (fieldName.compare(m_type->fields[i].name) == 0)
                return true;
        return false;
    }

    FieldValue attr(std::string_view fieldName) const {
        if (m_type == nullptr)
            return FieldValue::Null;
        const char* data = m_baseData;
        for (int i = 0; i < m_type->fields.size(); ++i) {
            if (fieldName.compare(m_type->fields[i].name) == 0)
                return FieldValue(this, &m_type->fields[i], data);
            data += m_type->fields[i].totalSize;
        }
        return FieldValue::Null;
    }

    inline FieldValue operator [](std::string_view fieldName) const {
        return attr(fieldName);
    }

    BlenderObject obj(std::string_view fieldName) const {
        return attr(fieldName);
    }

    BlenderArray array(std::string_view fieldName) const;

    const BlenderType* type() const { return m_type; }

    inline bool isType(std::string_view typeName) const {
        return m_type && typeName == m_type->name;
    }

    inline bool isNull() const {
        return m_baseData == nullptr;
    }

    inline bool refEquals(const BlenderObject& other) const {
        return m_type == other.m_type && m_baseData == other.m_baseData;
    }

    inline std::string str() const {
        if (m_type->primitiveType > 0) return primitiveStr(m_type, m_baseData);
        return std::string("{ ") + m_type->name + " }";
    }

    inline int32_t intValue() const {
        return primitiveInt(m_type, m_baseData);
    }

    operator std::string () const {
        return str();
    }

    inline const void* objPtr() const { return m_baseData; }
    std::span<const char> bytes() const { return {m_baseData, m_byteSize}; }

    static const BlenderObject Null;

   private:
    friend class BlenderFile;
    friend class BlenderArray;
    const BlenderFile* m_file;
    const BlenderType* m_type;
    const char* m_baseData;
    int m_arraySize;
    size_t m_byteSize = 0;
};

const BlenderObject::FieldValue BlenderObject::FieldValue::Null = BlenderObject::FieldValue();
const BlenderObject BlenderObject::Null = BlenderObject();

class BlenderList {
   public:
    class Iterator {
       public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = BlenderObject;
        using difference_type = std::ptrdiff_t;
        using pointer = value_type*;
        using reference = value_type&;

        inline value_type& operator*() {
            if (object.isNull()) throw std::out_of_range("bad index");
            return object;
        }
        inline const value_type& operator*() const {
            if (object.isNull()) throw std::out_of_range("bad index");
            return object;
        }
        inline Iterator& operator++() {
            this->object = object.attr("next");
            return *this;
        }
        inline Iterator operator++(int) {
            auto retval = Iterator(object);
            ++(*this);
            return retval;
        }
        inline bool operator==(Iterator other) const {
            return object.refEquals(other.object);
        }
        inline bool operator!=(Iterator other) const {
            return !(*this == other);
        }
       private:
        BlenderObject object;
        friend class BlenderList;
        Iterator(BlenderObject object) : object(object) { }
    };
    typedef typename BlenderList::Iterator iterator;
    typedef typename BlenderList::Iterator const_iterator;

    iterator begin() { return cbegin(); }
    iterator end() { return cend(); }
    const_iterator cbegin() const { 
        return Iterator(list.attr("first"));
    }
    const_iterator cend() const { return Iterator(BlenderObject::Null); }

   private:
    friend class BlenderObject::FieldValue;
    BlenderObject list;

    BlenderList(const BlenderObject& list) {
        this->list = list;
    }
};

BlenderObject::FieldValue::operator BlenderList() {
    BlenderObject obj = *this;
    return BlenderList(obj);
}

class BlenderArray {
public:
    BlenderObject operator[] (int index) {
        if (index < 0 || index >= obj.m_arraySize)
            throw std::out_of_range("bad index");
        const size_t stride = field->type->size;
        if ((index + size_t(1)) * stride > obj.m_byteSize)
            throw std::runtime_error("Truncated Blender array data");
        return BlenderObject(obj.m_file, field->type, obj.m_baseData + index * stride, 1, stride);
    }

    inline bool isNull() const {
        return field == nullptr;
    }

    inline int size() const {
        return obj.m_arraySize;
    }

    template <typename T>
    T* asArray() {
        if (field->indirection == 0 && field->shape.size() != 1)
            return nullptr;
        return reinterpret_cast<T*>(const_cast<char*>(obj.m_baseData));
    }

    BlenderObject objectAt(int index) const;

    inline float floatAt(std::initializer_list<int> indices) const {
        if (indices.size() != field->shape.size())
            throw std::out_of_range("wrong number of indices");
        int index = 0;
        int j = 0;
        for (auto i : indices)
            index += reverseStrides[j++] * i;
        if (field->type->primitiveType == bdFloat)
            return *(reinterpret_cast<const float*>(obj.m_baseData) + index);
        index *= field->type->size;
        const char* data = obj.m_baseData + index;
        return primitiveFloat(field->type, data);
    }

    inline int32_t intAt(std::initializer_list<int> indices) const {
        if (indices.size() != field->shape.size())
            throw std::out_of_range("wrong number of indices");
        int index = 0;
        int j = 0;
        for (auto i : indices) index += reverseStrides[j++] * i;
        if (field->type->primitiveType == bdInt)
            return *(reinterpret_cast<const int32_t*>(obj.m_baseData) + index);
        index *= field->type->size;
        const char* data = obj.m_baseData + index;
        return primitiveInt(field->type, data);
    }

    static BlenderArray Null;

   private:
    friend class BlenderObject::FieldValue;
    BlenderObject obj;
    const BlenderField* field;
    std::vector<int> reverseStrides;
    std::shared_ptr<BlenderField> polyField;

    BlenderArray() { }

    BlenderArray(const BlenderField* field, const BlenderObject& obj): obj(obj), field(field) {
        initStrides();
    }

    BlenderArray(const BlenderField& field, const BlenderObject& obj): obj(obj) {
        polyField = std::make_shared<BlenderField>(field);
        this->field = polyField.get();
        initStrides();
    }

    void initStrides() {
        reverseStrides.resize(field->shape.size());
        int stride = 1;
        for (int i = 0; i < field->shape.size(); ++i) {
            reverseStrides[reverseStrides.size() - 1 - i] = stride;
            stride *= field->shape[i];
        }
    }
};

BlenderArray BlenderArray::Null;

BlenderObject::FieldValue::operator BlenderArray() {
    if (!m_field) return BlenderArray::Null;
    BlenderObject obj = *this;
    return BlenderArray(m_field, obj);
}

BlenderArray BlenderObject::array(std::string_view fieldName) const {
    if (!hasAttr(fieldName))
        return BlenderArray::Null;
    return attr(fieldName);
}

static bool is_big_endian(void) {
    union {
        uint32_t i;
        char c[4];
    } bint = {0x01020304};

    return bint.c[0] == 1;
}

static inline bool code_is(const char* code, const char* test) {
    return *reinterpret_cast<const uint32_t*>(code) ==
           *reinterpret_cast<const uint32_t*>(test);
}

template<typename T>
static inline void read_binary(std::istream& stream, T& output) {
    stream.read(reinterpret_cast<char*>(&output), sizeof(output));
}

inline void swapEndian(uint16_t& f16) {
    union swap16 {
        uint16_t value;
        char bytes[4];
    } src, *dst;
    src.value = f16;
    dst = reinterpret_cast<swap16*>(&f16);
    dst->bytes[1] = src.bytes[0];
    dst->bytes[0] = src.bytes[1];
}

inline void swapEndian(uint32_t& f32) {
    union swap32 {
        uint32_t value;
        char bytes[4];
    } src, *dst;
    src.value = f32;
    dst = reinterpret_cast<swap32*>(&f32);
    dst->bytes[3] = src.bytes[0];
    dst->bytes[2] = src.bytes[1];
    dst->bytes[1] = src.bytes[2];
    dst->bytes[0] = src.bytes[3];
}

inline void swapEndian(uint64_t& f64) {
    union swap64 {
        uint64_t value;
        char bytes[8];
    } src, *dst;
    src.value = f64;
    dst = reinterpret_cast<swap64*>(&f64);
    dst->bytes[7] = src.bytes[0];
    dst->bytes[6] = src.bytes[1];
    dst->bytes[5] = src.bytes[2];
    dst->bytes[4] = src.bytes[3];
    dst->bytes[3] = src.bytes[4];
    dst->bytes[2] = src.bytes[5];
    dst->bytes[1] = src.bytes[6];
    dst->bytes[0] = src.bytes[7];
}

template<typename T>
inline void swapEndianArray(char* data, int size) {
    T* typed = reinterpret_cast<T*>(data);
    int n = size / sizeof(T);
    for (int i = 0; i < n; ++ i)
        swapEndian(*(typed+i));
}

class BlendInput {
public:
    explicit BlendInput(std::istream& stream) : stream(stream) {
        refill();
        constexpr unsigned char zstdMagic[] = {0x28, 0xb5, 0x2f, 0xfd};
        if (input.size >= sizeof(zstdMagic) &&
            std::memcmp(encoded.data(), zstdMagic, sizeof(zstdMagic)) == 0) {
            decoder.reset(ZSTD_createDCtx());
            if (!decoder) throw std::bad_alloc();
        } else if (input.size >= 2 && static_cast<unsigned char>(encoded[0]) == 0x1f &&
                   static_cast<unsigned char>(encoded[1]) == 0x8b) {
            throw std::runtime_error("Legacy gzip-compressed Blender files must be decompressed before import");
        }
    }

    void read(std::span<char> destination, const char* error) {
        while (!destination.empty()) {
            if (available.empty() && !readChunk()) throw std::runtime_error(error);
            auto count = std::min(available.size(), destination.size());
            std::memcpy(destination.data(), available.data(), count);
            destination = destination.subspan(count);
            available = available.subspan(count);
        }
    }

    void finish() {
        if (decoder && (!available.empty() || readChunk()))
            throw std::runtime_error("Unexpected data after the Blender end block");
    }

private:
    std::istream& stream;
    std::array<char, 65536> encoded;
    std::array<char, 65536> decoded;
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> decoder{nullptr, ZSTD_freeDCtx};
    ZSTD_inBuffer input{};
    std::span<const char> available;
    size_t frameRemaining = 0;

    void refill() {
        stream.read(encoded.data(), encoded.size());
        if (stream.bad() || (stream.fail() && !stream.eof()))
            throw std::runtime_error("Could not read Blender file");
        input = {encoded.data(), static_cast<size_t>(stream.gcount()), 0};
    }

    bool readChunk() {
        if (!decoder) {
            if (input.pos == input.size && !stream.eof()) refill();
            available = {encoded.data() + input.pos, input.size - input.pos};
            input.pos = input.size;
            return !available.empty();
        }

        ZSTD_outBuffer output{decoded.data(), decoded.size(), 0};
        while (output.pos == 0) {
            if (input.pos == input.size && !stream.eof()) refill();
            if (input.pos == input.size && frameRemaining == 0) return false;
            frameRemaining = ZSTD_decompressStream(decoder.get(), &output, &input);
            if (ZSTD_isError(frameRemaining))
                throw std::runtime_error(std::string("Invalid compressed Blender file: ") +
                                         ZSTD_getErrorName(frameRemaining));
            if (output.pos == 0 && input.pos == input.size && stream.eof() && frameRemaining != 0)
                throw std::runtime_error("Truncated compressed Blender file");
        }
        available = {decoded.data(), output.pos};
        return true;
    }
};

struct TypedPtr {
    const BlenderType* type;
    int arraySize;
    char* data;
    size_t byteSize;
};

struct Block {
    char code[4];
    uint32_t size;
    uint64_t address;
    uint32_t type;
    uint32_t count;
    TypedPtr decoded;
};

class BlenderFile {
   public:
    BlenderObject globals;
    std::vector<BlenderObject> rootObjects;

    BlenderFile(std::istream& stream) {
        BlendInput input(stream);
        std::array<char, 17> header;
        input.read(std::span(header).first(12), "Truncated Blender file header");
        if (std::string_view(header.data(), 7) != "BLENDER")
            throw std::runtime_error("Not a valid Blender file");
        largeBlocks = header[7] != '-' && header[7] != '_';
        int endianOffset = 8;
        if (largeBlocks) {
            if (std::string_view(header.data() + 7, 5) != "17-01")
                throw std::runtime_error("Unsupported Blender file header format");
            input.read(std::span(header).subspan(12), "Truncated Blender file header");
            endianOffset = 12;
        }
        const char endian = header[endianOffset];
        const auto version = std::span(header).subspan(endianOffset + 1, largeBlocks ? 4 : 3);
        if ((endian != 'v' && (endian != 'V' || largeBlocks)) ||
            !std::ranges::all_of(version, [](char ch) { return ch >= '0' && ch <= '9'; }))
            throw std::runtime_error("Invalid Blender file header");
        endianSwap = is_big_endian() != (endian == 'V');
        ptr32bit = header[7] == '_';
        if (ptr32bit)
            ptr32Map.push_back(nullptr);
        //descr = std::make_unique<std::ofstream>("bmap.xml");
        //*descr << "<blender>";
        readBlocks(input);
        if (globBlock == blocks.end())
            throw std::runtime_error("No globals block in Blender file");
        if (sdnaBlock == blocks.end())
            throw std::runtime_error("No type information in Blender file");
        readTypes();
        for (const auto& block : blocks) {
            if (block.type >= structTypes.size())
                throw std::runtime_error("Invalid Blender block type index");
        }
        for (auto it : idBlocks) decodeReachable(it);
        decodeReachable(globBlock);
        const auto& g = globBlock->decoded;
        globals = BlenderObject(this, g.type, g.data, g.arraySize, g.byteSize);
        //*descr << "</blender>";
        //descr.reset();
    }

    /// Data-blocks with a two-letter ID code, such as "AC" for actions, in file order.
    std::vector<BlenderObject> idObjects(std::string_view code) const {
        std::vector<BlenderObject> result;
        for (auto it : idBlocks)
            if (std::string_view(it->code, 2) == code && it->decoded.type)
                result.emplace_back(this, it->decoded.type, it->decoded.data, it->decoded.arraySize,
                                    it->decoded.byteSize);
        return result;
    }

    const BlenderType* getType(std::string_view typeName) const {
        for (int i = 0; i < typeNames.size(); ++ i)
            if (typeName == typeNames[i])
                return &types.find(typeNames[i].data())->second;
        return nullptr;
    }

    BlenderObject objectFromFilePtr(const char* ptrAddress, const BlenderField* asField = nullptr) const {
        TypedPtr* typed;
        if (ptr32bit) {
            uint32_t addr32 = *reinterpret_cast<const uint32_t*>(ptrAddress);
            typed = ptr32Map[addr32];
        } else {
            typed = *reinterpret_cast<TypedPtr* const*>(ptrAddress);
        }
        if (typed == nullptr)
            return BlenderObject::Null;
        if (asField != nullptr) {
            // TODO: some cast validation here
            int arraySize = product(asField->shape);
            if (arraySize != typed->arraySize)
                throw std::runtime_error("cast reinterprets array length");
            return BlenderObject(this, asField->type, typed->data, arraySize, typed->byteSize);
        }
        return BlenderObject(this, typed->type, typed->data, typed->arraySize, typed->byteSize);
    }

   private:
    using blkit = std::pmr::list<Block>::iterator;
    struct AddressEntry {
        blkit first;
        bool duplicated = false;
    };
    bool endianSwap;
    bool ptr32bit;
    bool largeBlocks;
    // The file owns the slabs for as long as decoded pointers can refer to their contents.
    std::pmr::monotonic_buffer_resource arena;
    std::pmr::list<Block> blocks{&arena};
    std::pmr::unordered_map<uint64_t, AddressEntry> blocksByAddress{&arena};
    std::pmr::list<TypedPtr> virtualBlocks{&arena};
    std::vector<std::vector<char>> largePayloads;
    std::vector<blkit> idBlocks;
    blkit sdnaBlock;
    blkit globBlock;
    std::vector<TypedPtr*> ptr32Map;
    blkit currentId;
    struct PendingBlock {
        blkit block, owner;
        const BlenderField* field;
    };
    std::vector<PendingBlock> pending;

    // Linked action curves, poses and custom properties can span thousands of blocks.
    // Pointer slots reference stable TypedPtr records, so their targets can be decoded later.
    void decodeReachable(blkit root) {
        pending.push_back({root, blocks.end(), nullptr});
        while (!pending.empty()) {
            auto [it, owner, field] = pending.back();
            pending.pop_back();
            if (it->decoded.type) continue;
            currentId = it->code[2] == 0 && it->code[3] == 0 ? it : owner;
            decodeBlock(it, field);
        }
    }
    std::pmr::vector<std::pmr::string> names{&arena};
    std::pmr::vector<std::pmr::string> typeNames{&arena};
    std::vector<int> structTypes;
    std::pmr::map<const char*, BlenderType> types{&arena};
    std::unique_ptr<std::ofstream> descr;

    template<typename T>
    inline T fetch(const char* data) {
        if (endianSwap) {
            T result;
            char* r = reinterpret_cast<char*>(&result);
            const char* d = data + sizeof(T);
            for (int i = 0; i < sizeof(T); ++ i)
                r[i] = *(--d);
            return result;
        } else {
            T result;
            std::memcpy(&result, data, sizeof(T));
            return result;
        }
    }

    size_t pointerSize() const { return ptr32bit ? 4 : 8; }
    friend class BlenderArray;

    char* readPayload(BlendInput& input, size_t size) {
        if (size == 0) return nullptr;
        constexpr size_t chunkSize = 64 * 1024;
        if (size <= chunkSize) {
            // Decoding reads and writes typed values in place.
            auto* data = static_cast<char*>(arena.allocate(size, alignof(std::max_align_t)));
            input.read({data, size}, "Truncated Blender block data");
            return data;
        }
        // Grow large buffers only as bytes arrive, even if a truncated stream declares a huge block.
        auto& data = largePayloads.emplace_back();
        while (data.size() < size) {
            const auto offset = data.size();
            const auto length = std::min(size - offset, std::max(chunkSize, offset));
            // Cap the final growth at the declared size.
            data.reserve(offset + length);
            data.resize(offset + length);
            input.read(std::span(data).subspan(offset), "Truncated Blender block data");
        }
        return data.data();
    }

    void readBlocks(BlendInput& input) {
        globBlock = blocks.end();
        sdnaBlock = blocks.end();
        std::array<char, 32> header;
        const size_t headerSize = largeBlocks ? 32 : (ptr32bit ? 20 : 24);
        while (true) {
            input.read(std::span(header).first(headerSize), "Truncated Blender block header or missing end block");
            if (code_is(header.data(), "ENDB")) {
                input.finish();
                return;
            }
            auto it = blocks.emplace(blocks.end());
            Block& blk = *it;
            std::memcpy(blk.code, header.data(), sizeof(blk.code));
            uint64_t size;
            uint64_t count;
            if (largeBlocks) {
                blk.type = fetch<uint32_t>(header.data() + 4);
                blk.address = fetch<uint64_t>(header.data() + 8);
                size = fetch<uint64_t>(header.data() + 16);
                count = fetch<uint64_t>(header.data() + 24);
            } else {
                size = fetch<uint32_t>(header.data() + 4);
                blk.address = ptr32bit ? fetch<uint32_t>(header.data() + 8)
                                      : fetch<uint64_t>(header.data() + 8);
                blk.type = fetch<uint32_t>(header.data() + headerSize - 8);
                count = fetch<uint32_t>(header.data() + headerSize - 4);
            }
            if (size > std::numeric_limits<int>::max() || count > std::numeric_limits<int>::max())
                throw std::runtime_error("Blender block exceeds the supported size or element count");
            if (size > std::numeric_limits<uint64_t>::max() - blk.address)
                throw std::runtime_error("Invalid Blender block address range");
            blk.size = static_cast<uint32_t>(size);
            blk.count = static_cast<uint32_t>(count);
            if (code_is(blk.code, "DNA1"))
                sdnaBlock = it;
            if (code_is(blk.code, "GLOB"))
                globBlock = it;
            if (blk.code[2] == 0 && blk.code[3] == 0)
                idBlocks.push_back(it);
            blk.decoded = {nullptr, static_cast<int>(blk.count), readPayload(input, blk.size), blk.size};
            if (blk.address != 0) {
                auto [entry, inserted] = blocksByAddress.try_emplace(blk.address, it);
                if (!inserted) entry->second.duplicated = true;
            }
        }
    }

    const char* parseDecl(const std::pmr::string& decl, BlenderField* field) {
        if (decl.empty()) throw std::runtime_error("Empty Blender field declaration");
        if (decl.back() == ')') {
            field->indirection = 1;
            return decl.data();
        }
        const auto first = decl.find_first_not_of('*');
        if (first == std::string::npos)
            throw std::runtime_error("Invalid Blender field declaration");
        field->indirection = static_cast<int>(first);
        auto end = decl.size();
        while (end > first && decl[end - 1] == ']') {
            auto open = decl.rfind('[', end - 1);
            if (open == std::string::npos || open <= first)
                throw std::runtime_error("Invalid Blender array declaration");
            int dimension = 0;
            const char* last = decl.data() + end - 1;
            auto parsed = std::from_chars(decl.data() + open + 1, last, dimension);
            if (parsed.ec != std::errc{} || parsed.ptr != last || dimension <= 0)
                throw std::runtime_error("Invalid Blender array dimension");
            field->shape.insert(field->shape.begin(), dimension);
            end = open;
        }
        if (end == decl.size()) return decl.data() + first;
        const auto length = end - first;
        auto* name = static_cast<char*>(arena.allocate(length + 1, alignof(char)));
        std::memcpy(name, decl.data() + first, length);
        name[length] = '\0';
        return name;
    }

    int fieldSize(const BlenderField& field) const {
        int elements = 1;
        for (int dimension : field.shape) {
            if (dimension > std::numeric_limits<int>::max() / elements)
                throw std::runtime_error("Blender field has too many array elements");
            elements *= dimension;
        }
        const int stride = field.indirection > 0 ? (ptr32bit ? 4 : 8) : field.type->size;
        if (stride > std::numeric_limits<int>::max() / elements)
            throw std::runtime_error("Blender field exceeds the supported size");
        return stride * elements;
    }

    void readTypes() {
        const auto bytes = std::span<const char>(sdnaBlock->decoded.data, sdnaBlock->size);
        size_t offset = 0;
        auto take = [&](size_t count) {
            if (count > bytes.size() - offset)
                throw std::runtime_error("Truncated Blender SDNA record");
            const char* data = bytes.data() + offset;
            offset += count;
            return data;
        };
        auto tag = [&](const char* expected) {
            if (!code_is(take(4), expected))
                throw std::runtime_error("Unexpected section in Blender SDNA record");
        };
        auto align = [&] { take((4 - offset % 4) % 4); };
        auto readNames = [&](std::pmr::vector<std::pmr::string>& output) {
            auto count = fetch<uint32_t>(take(4));
            if (count > bytes.size() - offset)
                throw std::runtime_error("Invalid string count in Blender SDNA record");
            output.reserve(count);
            for (uint32_t i = 0; i < count; ++i) {
                const char* start = bytes.data() + offset;
                const auto* end = static_cast<const char*>(std::memchr(start, 0, bytes.size() - offset));
                if (!end)
                    throw std::runtime_error("Unterminated string in Blender SDNA record");
                output.emplace_back(start, end);
                offset += end - start + 1;
            }
            align();
        };

        tag("SDNA");
        tag("NAME");
        readNames(names);
        tag("TYPE");
        readNames(typeNames);
        tag("TLEN");
        for (const auto& name : typeNames) {
            const auto primitive = std::ranges::find(primitiveTypenames, name);
            types.emplace(name.data(), BlenderType{
                .name = name.data(),
                .size = fetch<uint16_t>(take(2)),
                .primitiveType = primitive == primitiveTypenames.end() ? bdVoid :
                    static_cast<int>(primitive - primitiveTypenames.begin()),
                .fields = std::pmr::vector<BlenderField>(&arena)
            });
        }
        align();
        tag("STRC");
        auto structCount = fetch<uint32_t>(take(4));
        if (structCount > (bytes.size() - offset) / 4)
            throw std::runtime_error("Invalid structure count in Blender SDNA record");
        structTypes.reserve(structCount);
        for (uint32_t i = 0; i < structCount; ++i) {
            auto typeIdx = fetch<uint16_t>(take(2));
            auto fieldCount = fetch<uint16_t>(take(2));
            if (typeIdx >= typeNames.size() || fieldCount > (bytes.size() - offset) / 4)
                throw std::runtime_error("Invalid structure definition in Blender SDNA record");
            structTypes.push_back(typeIdx);
            auto& type = types.at(typeNames[typeIdx].data());
            type.fields.reserve(fieldCount);
            int remaining = type.size;
            for (uint16_t j = 0; j < fieldCount; ++j) {
                auto fieldTypeIdx = fetch<uint16_t>(take(2));
                auto fieldNameIdx = fetch<uint16_t>(take(2));
                if (fieldTypeIdx >= typeNames.size() || fieldNameIdx >= names.size())
                    throw std::runtime_error("Invalid field index in Blender SDNA record");
                const auto& decl = names[fieldNameIdx];
                BlenderField field{.shape = std::pmr::vector<int>(&arena)};
                field.decl = decl.data();
                field.type = &types.at(typeNames[fieldTypeIdx].data());
                field.name = parseDecl(decl, &field);
                field.totalSize = fieldSize(field);
                if (field.totalSize > remaining)
                    throw std::runtime_error(std::string("Invalid field layout for Blender type ") + type.name);
                remaining -= field.totalSize;
                type.fields.push_back(std::move(field));
            }
        }
    }

    BlenderObject decodeBlock(blkit blkIt, const BlenderField* refField = nullptr) {
        Block& blk = *blkIt;
        const BlenderType* type;
        if (blk.type == 0) {
            if (refField == nullptr)
                return BlenderObject::Null;
            if (refField->indirection > 1) {
                if (blk.size % pointerSize() != 0)
                    throw std::runtime_error("Invalid Blender pointer array size");
                const int count = blk.size / pointerSize();
                blk.decoded.type = refField->type;
                blk.decoded.arraySize = count;
                char* data = blk.decoded.data;
                decodeObjectPtrs(data, nullptr, count);
                return BlenderObject(this, refField->type, blk.decoded.data, count, blk.size);
            }
            // infer type from referring field
            if (refField->type->primitiveType > 0) {
                if (endianSwap) {
                    if (refField->type->size == 8)
                        swapEndianArray<uint64_t>(blk.decoded.data, blk.size);
                    else if (refField->type->size == 4)
                        swapEndianArray<uint32_t>(blk.decoded.data, blk.size);
                    else if (refField->type->size == 2)
                        swapEndianArray<uint16_t>(blk.decoded.data, blk.size);
                }
                blk.decoded.type = refField->type;
                return BlenderObject(this, refField->type, blk.decoded.data, blk.count, blk.size);
            }
            // For a field such as PTCacheMem::data[8], the dimensions count pointer
            // slots in the owner. Each slot refers independently to its target block.
            type = refField->type;
        } else {
            type = &types[typeNames[structTypes[blk.type]].data()];
        }
        if (type->size != 0 && blk.size != uint64_t(type->size) * blk.count)
            throw std::runtime_error(std::string("Invalid Blender block size for ") + type->name +
                                     " (" + std::to_string(blk.size) + " bytes for " +
                                     std::to_string(blk.count) + " elements of size " +
                                     std::to_string(type->size) + ")");
        if (blk.decoded.type == nullptr) {
            blk.decoded.type = type;
            char* data = blk.decoded.data;
            if (descr) *descr << "<content type='" << type->name << "' address='" << std::hex << blk.address << std::dec << "'>";
            for (int instanceNumber = 0; instanceNumber < blk.count; ++ instanceNumber) {
                for (int i = 0; i < type->fields.size(); ++i) {
                    const BlenderField* field = &type->fields[i];
                    char* oldData = data;
                    if (descr) *descr << "<field decl='" << field->decl << "'>";
                    if (field->indirection > 0)  // pointer
                        decodeObjectPtrs(data, field, product(field->shape));
                    else if (field->type->primitiveType == 0) // inline struct
                        decodeObjectInline(&blk, data, field);
                    else if (field->shape.size() == 0) // simple value
                        decodePrimitive(data, field);
                    else // array
                        decodeArray(data, field);
                    if (descr) *descr << "</field>" << std::endl;
                    if (data - oldData != field->totalSize) {
                        throw std::logic_error(
                            std::string("Unable to decode .blend file - calculated field size did not match decoded data size for field ")
                            + field->name + std::string(" of type ") + field->type->name + std::string(" declared in type ") + type->name
                        );
                    }
                }
            }
            if (descr) *descr << "</content>" << std::endl;
        }
        return BlenderObject(this, type, blk.decoded.data, blk.count, blk.size);
    }

    void decodeObjectInline(Block* block, char*& data, const BlenderField* structField) {
        const BlenderType* type = structField->type;
        int nelem = 1;
        if (structField != nullptr) {
            for (int i = 0; i < structField->shape.size(); ++i)
                nelem *= structField->shape[i];
        }
        for (int k = 0; k < nelem; ++ k) {
            if (descr) *descr << "<struct type='" << type->name << "'>";
            for (int i = 0; i < type->fields.size(); ++i) {
                const BlenderField* field = &type->fields[i];
                if (descr) *descr << "<field decl='" << field->decl << "'>";
                if (field->indirection > 0)  // pointer
                    decodeObjectPtrs(data, field, product(field->shape));
                else if (field->type->primitiveType == 0)  // inline struct
                    decodeObjectInline(block, data, field);
                else if (field->shape.size() == 0)  // simple value
                    decodePrimitive(data, field);
                else  // array
                    decodeArray(data, field);
                if (descr) *descr << "</field>" << std::endl;
            }
            if (descr) *descr << "</struct>" << std::endl;
        }
    }

    TypedPtr* mapPointer(uint64_t oldAddress, const BlenderField* refField) {
        if (oldAddress == 0)
            return nullptr;
        auto resolve = [&](blkit it) {
            if (!it->decoded.type && (it->type || refField))
                pending.push_back({it, currentId, refField});
            return &it->decoded;
        };
        if (auto found = blocksByAddress.find(oldAddress); found != blocksByAddress.end()) {
            const auto& entry = found->second;
            // Blender can reuse an address across IDs. Prefer the current ID's block in that case.
            if (entry.duplicated && currentId != blocks.end()) {
                auto it = currentId;
                do {
                    if (oldAddress == it->address) return resolve(it);
                    ++it;
                } while (it != blocks.end() && code_is(it->code, "DATA"));
            }
            return resolve(entry.first);
        }
        // The wide header uses opaque block IDs. Some legacy files contain interior pointers.
        if (largeBlocks || refField == nullptr) return nullptr;
        for (auto it = blocks.begin(); it != blocks.end(); ++it) {
            if (oldAddress <= it->address || oldAddress >= it->address + it->size) continue;
            resolve(it);
            const auto offset = oldAddress - it->address;
            return &virtualBlocks.emplace_back(TypedPtr{
                .type = refField->type,
                .arraySize = product(refField->shape),
                .data = it->decoded.data + offset,
                .byteSize = static_cast<size_t>(it->size - offset)
            });
        }
        return nullptr;
    }

    void decodeObjectPtrs(char*& data, const BlenderField* field, int count) {
        if (ptr32bit) {
            for (int i = 0; i < count; ++i) {
                uint32_t addr32 = *reinterpret_cast<uint32_t*>(data);
                if (endianSwap)
                    swapEndian(addr32);
                *reinterpret_cast<uint32_t*>(data) = ptr32Map.size();
                if (descr) *descr << "<pointer addr='" << std::hex << addr32 << std::dec << "'/>";
                ptr32Map.push_back(nullptr);
                const size_t index = ptr32Map.size() - 1;
                ptr32Map[index] = mapPointer(addr32, field);
                data += 4;
            }
        } else {
            for (int i = 0; i < count; ++i) {
                uint64_t* addr64 = reinterpret_cast<uint64_t*>(data);
                if (endianSwap)
                    swapEndian(*addr64);
                if (descr) *descr << "<pointer addr='" << std::hex << *addr64 << std::dec << "'/>";
                const auto ptr = mapPointer(*addr64, field);
                *addr64 = reinterpret_cast<uint64_t>(ptr);
                data += 8;
            }
        }
    }

    void decodePrimitive(char*& data, const BlenderField* field) {
        char* src = data;
        if (endianSwap) {
            char temp;
            for (int i = 0, j = field->type->size - 1; i < j; ++i, --j) {
                temp = data[i];
                data[i] = data[j];
                data[j] = temp;
            }
        }
        if (descr) {
            *descr << std::hex;
            for (int i = field->type->size - 1; i >= 0; --i)
                *descr << std::setfill('0') << std::setw(2) << (int)data[i];
            *descr << std::dec;
        }
        data += field->type->size;
    }

    void decodeArray(char*& data, const BlenderField* field) {
        int nelem = 1;
        for (int i = 0; i < field->shape.size(); ++ i)
            nelem *= field->shape[i];
        if (!endianSwap) {
            data += (nelem * field->type->size);
            return;
        }
        for (int j = 0; j < nelem; ++j) {
            for (int i = 0; i < field->type->size; ++ i) {
                char tmp = data[field->type->size - i - 1];
                data[field->type->size - i - 1] = data[i];
                data[i] = tmp;
            }
            data += field->type->size;
        }
    }
};

inline BlenderObject BlenderArray::objectAt(int index) const {
    if (field->indirection != 2) throw std::logic_error("not supported");
    if (index < 0 || index >= obj.m_arraySize)
        throw std::out_of_range("Invalid Blender pointer array index");
    const auto stride = obj.m_file->pointerSize();
    if ((index + size_t(1)) * stride > obj.m_byteSize)
        throw std::runtime_error("Truncated Blender pointer array data");
    return obj.m_file->objectFromFilePtr(obj.m_baseData + index * stride);
}

std::string BlenderObject::FieldValue::str() const {
    if (!m_field) return {};
    if (m_field->indirection != 0) {
        if (m_field->indirection == 1 && m_field->type->primitiveType == bdChar && m_field->shape.empty())
            return blendString(m_object->m_file->objectFromFilePtr(m_data).bytes());
        return std::string("*") + m_field->type->name + "=" + ptrToHex(m_data);
    }
    if (m_field->shape.size() == 1 && m_field->type->primitiveType == bdChar)
        return blendString({m_data, static_cast<size_t>(m_field->totalSize)});
    if (!m_field->shape.empty()) return arrayStr(m_field, m_data);
    if (m_field->type->primitiveType > 0) return primitiveStr(m_field->type, m_data);
    return std::string("<") + m_field->type->name + ">";
}

BlenderObject::FieldValue::operator BlenderObject() {
    if (m_field == nullptr) return BlenderObject::Null;
    if (m_field->indirection == 0) {
        if (m_field->type->primitiveType > 0 && m_field->shape.size() == 0)
            throw std::bad_cast();
        // inline struct
        int arraySize = product(m_field->shape);
        return BlenderObject(m_object->m_file, m_field->type, m_data, arraySize, m_field->totalSize);
    }
    // passing nullptr instead of m_field because we want the polymorphic type
    return m_object->m_file->objectFromFilePtr(m_data, nullptr);
}

BlenderArray BlenderObject::FieldValue::asArray(std::string_view type, int size) {
    if (m_field->indirection == 0)
        throw std::bad_cast();
    const BlenderType* btype = m_object->m_file->getType(type);
    BlenderField polyField;
    polyField.type = btype;
    polyField.indirection = 0;
    polyField.totalSize = size * btype->size;
    polyField.shape = {size};
    auto obj = m_object->m_file->objectFromFilePtr(m_data, &polyField);
    return BlenderArray(polyField, obj);
}

static int cycle(int index, int size) {
    if (index >= size)
        return index - size;
    return index;
}

struct CustomDataType {
    int typeId;
    const char* typeName;
};
static CustomDataType CD_MVERT { 0, "MVert" };
static CustomDataType CD_MPOLY { 25, "MPoly" };
static CustomDataType CD_MLOOP { 26, "MLoop" };

static void copyMvert(BlenderArray src, std::string_view name, h::DynamicAttributeSet& dst) {
    g::Vec3f* d = dst.addProperty<g::Vec3f>(name).data();
    for (int i = 0; i < src.size(); ++ i) {
        BlenderObject v = src[i];
        BlenderArray co = v["co"];
        for (int j = 0; j < 3; ++ j)
            d[i][j] = co.floatAt({j});
    }
}

static void copyVec3(BlenderArray src, std::string_view name, h::DynamicAttributeSet& dst) {
    g::Vec3f* d = dst.addProperty<g::Vec3f>(name).data();
    float* s = src.asArray<float>();
    for (int i = 0; i < src.size(); ++i) {
        d[i][0] = s[3*i + 0];
        d[i][1] = s[3*i + 1];
        d[i][2] = s[3*i + 2];
    }
}

static void copyVec2(BlenderArray src, std::string_view name, h::DynamicAttributeSet& dst) {
    g::Vec2f* d = dst.addProperty<g::Vec2f>(name).data();
    float* s = src.asArray<float>();
    for (int i = 0; i < src.size(); ++i) {
        d[i][0] = s[2*i + 0];
        d[i][1] = s[2*i + 1];
    }
}

static void copyVec2i(BlenderArray src, std::string_view name, h::DynamicAttributeSet& dst) {
    g::Vec2i* d = dst.addProperty<g::Vec2i>(name).data();
    int* s = src.asArray<int>();
    for (int i = 0; i < src.size(); ++i) {
        d[i] = { s[2*i + 0], s[2*i + 1] };
    }
}

static void copyInt32(BlenderArray src, std::string_view name, h::DynamicAttributeSet& dst) {
    int32_t* d = dst.addProperty<int32_t>(name).data();
    int32_t* s = src.asArray<int32_t>();
    for (int i = 0; i < src.size(); ++ i) {
        d[i] = s[i];
    }
}

static void copyBool(BlenderArray src, std::string_view name, h::DynamicAttributeSet& dst) {
    auto d = dst.addProperty<g::Boolean>(name).data();
    auto s = src.asArray<char>();
    for (int i = 0; i < src.size(); ++ i)
        d[i] = s[i];
}

struct Node;

struct NodeLink {
    Node* node;
    std::string name;
};

// Sockets are keyed by identifier: Blender keeps identifiers stable across versions but renames
// display names (Blender 5 shows the MixRGB "Fac" socket as "Factor").
struct Node {
    std::string idname;
    std::unordered_map<std::string, NodeLink> inputLinks;
    std::unordered_map<std::string, BlenderObject> defaultValues;
    BlenderObject id;
    BlenderObject storage;
    BlenderObject outputValue;
    std::unordered_set<std::string> linkedOutputs;
    // A node-specific setting: the space of a displacement, the operation of a vector math node, or
    // whether a bump inverts its height.
    int custom1;
};

struct NodeTree {
    std::list<Node> nodes;
    std::unordered_map<const void*, Node*> byAddress;
    Node* materialOutput = nullptr;

    explicit NodeTree(BlenderObject tree) {
        constexpr int doOutput = 1 << 6;
        BlenderList sourceNodes = tree["nodes"];
        for (auto source : sourceNodes) {
            auto& node = nodes.emplace_back(Node{
                .idname = source["idname"].str(),
                .id = source.obj("id"),
                .storage = source.obj("storage"),
                .outputValue = source.obj("outputs").obj("first").obj("default_value"),
                .custom1 = source["custom1"]
            });
            BlenderList inputs = source["inputs"];
            for (const auto& input : inputs)
                node.defaultValues.emplace(input["identifier"].str(), input.obj("default_value"));
            byAddress.emplace(source.objPtr(), &node);
            if (node.idname == "ShaderNodeOutputMaterial" &&
                (!materialOutput || (int(source["flag"]) & doOutput)))
                materialOutput = &node;
        }
        constexpr int mutedLink = 1 << 4;
        BlenderList links = tree["links"];
        for (auto link : links) {
            if (int(link["flag"]) & mutedLink) continue;
            const auto from = byAddress.find(link.obj("fromnode").objPtr());
            const auto to = byAddress.find(link.obj("tonode").objPtr());
            if (from == byAddress.end() || to == byAddress.end()) continue;
            const auto output = link.obj("fromsock")["identifier"].str();
            from->second->linkedOutputs.insert(output);
            to->second->inputLinks.insert_or_assign(link.obj("tosock")["identifier"].str(),
                                                    NodeLink{from->second, output});
        }
    }
};

static h::DynamicAttributeSet getLayers(BlenderObject customData, int size) {
    h::DynamicAttributeSet result;
    result.resize(size);
    BlenderArray layers = customData["layers"];
    for (int i = 0; i < layers.size(); ++ i) {
        BlenderObject layer = layers[i];
        int tt = layer["type"];
        std::string name = layer["name"];
        switch (tt) {
            case 0:  /* CD_MVERT */         copyMvert(layer["data"], name, result); break;
            case 10: { // CD_PROP_FLT
                const auto bytes = layer.obj("data").bytes();
                if (bytes.size() < size * sizeof(float)) throw std::runtime_error("Truncated float attribute: " + name);
                std::memcpy(result.addProperty<float>(name).data(), bytes.data(), size * sizeof(float));
                break;
            }
            case 46: /* CD_PROP_INT32_2D */ copyVec2i(layer["data"], name, result); break;
            case 48: /* CD_PROP_FLOAT3 */   copyVec3(layer["data"], name, result); break;
            case 49: /* CD_PROP_FLOAT2 */   copyVec2(layer["data"], name, result); break;
            case 50: /* CD_PROP_BOOL */     copyBool(layer["data"], name, result); break;
            case 11: /* CD_PROP_INT32 */    copyInt32(layer["data"], name, result); break;
        }
    }
    return result;
}

template<typename T>
static void copyStoredAttribute(const BlenderObject& storage, std::string_view name,
                                bool single, h::DynamicAttributeSet& destination) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto bytes = storage.obj("data").bytes();
    const size_t count = single ? 1 : destination.size();
    if (count > bytes.size() / sizeof(T))
        throw std::runtime_error("Truncated Blender mesh attribute: " + std::string(name));
    auto values = destination.addProperty<T>(name);
    if (single) {
        T value;
        std::memcpy(&value, bytes.data(), sizeof(value));
        std::fill(values.begin(), values.end(), value);
    } else if (count != 0) {
        std::memcpy(values.data(), bytes.data(), count * sizeof(T));
    }
}

static void readStoredAttributes(const BlenderObject& mesh, g::PolygonMeshData& data, std::string& uvName) {
    auto attributes = mesh.obj("attribute_storage").array("dna_attributes");
    if (attributes.size() == 0) return;
    // The on-disk domains are point, edge, face and corner, in that order.
    const std::array domains{&data.vertices, &data.edges, &data.polygons, &data.corners};
    auto activeUV = blendString(mesh.obj("default_uv_map_attribute").bytes());
    if (activeUV.empty()) activeUV = blendString(mesh.obj("active_uv_map_attribute").bytes());
    for (int i = 0; i < attributes.size(); ++i) {
        const auto attribute = attributes[i];
        const int domain = attribute["domain"];
        if (domain < 0 || domain >= int(domains.size())) continue;
        auto& destination = *domains[domain];
        auto name = attribute["name"].str();
        if (name.empty() || destination.hasProperty(name)) continue;
        const auto storage = attribute.obj("data");
        const bool single = storage.isNull() ? false : storage.isType("AttributeSingle");
        if (storage.isNull() || (!single && !storage.isType("AttributeArray"))) continue;
        if (!single && int(storage["size"]) != destination.size())
            throw std::runtime_error("Invalid Blender mesh attribute length: " + name);
        switch (int(attribute["data_type"])) {
            case 0: copyStoredAttribute<g::Boolean>(storage, name, single, destination); break;
            case 3: copyStoredAttribute<int32_t>(storage, name, single, destination); break;
            case 4: copyStoredAttribute<g::Vec2i>(storage, name, single, destination); break;
            case 5: copyStoredAttribute<float>(storage, name, single, destination); break;
            case 6:
                copyStoredAttribute<g::Vec2f>(storage, name, single, destination);
                if (domain == 3 && (uvName.empty() || name == activeUV)) uvName = name;
                break;
            case 7: copyStoredAttribute<g::Vec3f>(storage, name, single, destination); break;
        }
    }
}

static glm::mat4 readMatrix(const BlenderArray& array) {
    glm::mat4 result(1);
    if (!array.isNull())
        for (int col = 0; col < 4; ++col)
            for (int row = 0; row < 4; ++row)
                result[col][row] = array.floatAt({col, row});
    return result;
}

static s::Skin::Matrix copyMatrix(const glm::mat4& matrix) {
    s::Skin::Matrix result;
    std::copy_n(glm::value_ptr(matrix), result.size(), result.begin());
    return result;
}

// Blender rotation modes: 0 is a (w, x, y, z) quaternion, 1 to 6 are the Euler orders XYZ, XZY, YXZ,
// YZX, ZXY and ZYX, and -1 is an angle about an axis.
static glm::quat blenderRotation(int mode, const float* quat, const float* euler, const float* axis, float angle) {
    if (mode == 0) {
        const glm::quat q(quat[0], quat[1], quat[2], quat[3]);
        return glm::dot(q, q) > 0 ? glm::normalize(q) : glm::quat(1, 0, 0, 0);
    }
    if (mode == -1) {
        const auto direction = glm::make_vec3(axis);
        return glm::dot(direction, direction) > 0 ? glm::angleAxis(angle, glm::normalize(direction))
                                                  : glm::quat(1, 0, 0, 0);
    }
    constexpr std::array<std::array<int, 3>, 6> orders{{
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
    }};
    glm::quat rotation(1, 0, 0, 0);
    if (mode < 1 || mode > int(orders.size()))
        return rotation;
    for (const auto index : orders[mode - 1]) {
        glm::vec3 direction(0);
        direction[index] = 1;
        rotation = glm::angleAxis(euler[index], direction) * rotation;
    }
    return rotation;
}

static glm::mat4 objectLocalTransform(const BlenderObject& object) {
    const auto rotation = blenderRotation(object["rotmode"], object.array("quat").asArray<float>(),
                                          object.array("rot").asArray<float>(),
                                          object.array("rotAxis").asArray<float>(), object["rotAngle"].asFloat());
    const auto location = glm::make_vec3(object.array("loc").asArray<float>());
    const auto scale = glm::make_vec3(object.array("size").asArray<float>());
    const auto parentInverse = readMatrix(object.array("parentinv"));
    return parentInverse * glm::translate(glm::mat4(1), location)
           * glm::mat4_cast(rotation) * glm::scale(glm::mat4(1), scale);
}

static BlenderObject findArmature(const BlenderObject& object) {
    constexpr int renderEnabled = 1 << 1; // eModifierMode_Render
    constexpr int useVertexGroups = 1 << 0; // ARM_DEF_VGROUP
    auto modifier = object.obj("modifiers").obj("first");
    while (!modifier.isNull()) {
        const auto header = modifier.isType("ModifierData") ? modifier : modifier.obj("modifier");
        if (modifier.isType("ArmatureModifierData") &&
            (int(header["mode"]) & renderEnabled) && (int(modifier["deformflag"]) & useVertexGroups)) {
            const auto target = modifier.obj("object");
            const auto armature = target.obj("data");
            if (!armature.isNull() && armature.isType("bArmature"))
                return target;
        }
        modifier = header.obj("next");
    }
    return BlenderObject::Null;
}

struct BlenderArmature {
    std::vector<s::Skin::Joint> joints;
    std::vector<glm::mat4> inverseRest;
    std::vector<float> lengths;
    std::unordered_map<std::string, uint32_t> deformJoints;
    std::vector<s::Skin::Constraint> constraints;

    void readBones(BlenderList bones, int32_t parent, const glm::mat4& parentInverse) {
        constexpr int noDeform = 1 << 12; // BONE_NO_DEFORM
        for (const auto& bone : bones) {
            const auto rest = readMatrix(bone.array("arm_mat"));
            const auto local = parentInverse * rest;
            const auto rotation = glm::normalize(glm::quat_cast(glm::mat3(local)));
            const auto index = static_cast<int32_t>(joints.size());
            auto& joint = joints.emplace_back();
            joint.name = bone["name"].str();
            joint.parent = parent;
            joint.restPose.translation = {local[3].x, local[3].y, local[3].z};
            joint.restPose.rotation = {rotation.x, rotation.y, rotation.z, rotation.w};
            const auto inverse = glm::inverse(rest);
            inverseRest.push_back(inverse);
            lengths.push_back(bone["length"].asFloat());
            if (!(int(bone["flag"]) & noDeform))
                deformJoints.emplace(joint.name, index);
            readBones(bone["childbase"], index, inverse);
        }
    }

    // Read the pose channels' IK settings, and the constraints the skin can evaluate: IK that reaches for
    // a bone of this armature, and Copy Rotation from such a bone in world or local space. Blender uses
    // a bone's first active IK constraint. It joins IK chains that end at one root bone into a single
    // solve, unless the new chain contains every goal of the solve already there, in which case the new
    // chain is solved afterwards. Pole targets, rotation goals, stretching and partial influence of IK
    // are not supported, and other constraints are ignored.
    void readConstraints(const BlenderObject& armature) {
        const auto pose = armature.obj("pose");
        if (pose.isNull())
            return;
        std::unordered_map<std::string, uint32_t> index;
        for (uint32_t i = 0; i < joints.size(); ++i)
            index.emplace(joints[i].name, i);
        auto bone = [&](const BlenderObject& data) -> std::optional<uint32_t> {
            const auto object = data.obj("tar");
            if (object.isNull() || !object.refEquals(armature))
                return std::nullopt;
            const auto found = index.find(data["subtarget"].str());
            return found == index.end() ? std::nullopt : std::optional(found->second);
        };
        constexpr int disabled = 1 << 2, muted = 1 << 9;  // CONSTRAINT_DISABLE, CONSTRAINT_OFF
        constexpr int tip = 1 << 0, position = 1 << 5;     // CONSTRAINT_IK_TIP, CONSTRAINT_IK_POS
        constexpr int noRotation = 1 << 0, limited = 1 << 3; // BONE_IK_NO_XDOF and BONE_IK_XLIMIT, per axis
        std::vector<int> rotationModes(joints.size(), 0);
        BlenderList channels = pose["chanbase"];
        for (const auto& channel : channels) {
            const auto found = index.find(channel["name"].str());
            if (found == index.end())
                continue;
            const auto j = found->second;
            rotationModes[j] = channel["rotmode"];
            const int flags = channel["ikflag"];
            const auto stiffness = channel["stiffness"].asVec3(), minimum = channel["limitmin"].asVec3(),
                       maximum = channel["limitmax"].asVec3();
            auto& freedom = joints[j].ik;
            for (size_t axis = 0; axis < 3; ++axis) {
                freedom.stiffness[axis] = flags & (noRotation << axis) ? 1.f : std::clamp(stiffness[axis], 0.f, 1.f);
                if (flags & (limited << axis)) {
                    freedom.minimum[axis] = minimum[axis];
                    freedom.maximum[axis] = maximum[axis];
                }
            }
        }
        struct Tree {
            uint32_t root;
            size_t constraint;
        };
        std::vector<Tree> trees;
        for (const auto& channel : channels) {
            const auto found = index.find(channel["name"].str());
            if (found == index.end())
                continue;
            const auto j = found->second;
            bool solved = false;
            BlenderList list = channel["constraints"];
            for (const auto& constraint : list) {
                const auto data = constraint.obj("data");
                if ((int(constraint["flag"]) & (disabled | muted)) || !(constraint["enforce"].asFloat() > 0) || data.isNull())
                    continue;
                const auto target = bone(data);
                if (data.isType("bKinematicConstraint")) {
                    const int flags = data["flag"];
                    if (solved || !target || int(data["type"]) != 0 || !(flags & position))
                        continue;
                    solved = true;
                    // Without the tail option the chain ends at the parent, reaching with its tail.
                    const auto parent = joints[j].parent;
                    if (!(flags & tip) && parent < 0)
                        continue;
                    const auto end = flags & tip ? j : uint32_t(parent);
                    std::vector<uint32_t> chain{end};
                    const int length = data["rootbone"];
                    while (joints[chain.back()].parent >= 0 && (length <= 0 || int(chain.size()) < length))
                        chain.push_back(uint32_t(joints[chain.back()].parent));
                    s::Skin::InverseKinematics::Goal goal;
                    goal.joint = end;
                    goal.effector = {0, lengths[end], 0};
                    goal.target = *target;
                    goal.weight = data["weight"].asFloat();
                    const auto iterations = uint32_t(std::max(int(data["iterations"]), 0));
                    auto tree = std::ranges::find_if(trees, [&](const Tree& tree) {
                        if (tree.root != chain.back())
                            return false;
                        const auto& goals = std::get<s::Skin::InverseKinematics>(constraints[tree.constraint]).goals;
                        return std::ranges::any_of(goals, [&](const auto& other) {
                            return std::ranges::find(chain, other.joint) == chain.end();
                        });
                    });
                    if (tree == trees.end()) {
                        trees.push_back({chain.back(), constraints.size()});
                        constraints.push_back(s::Skin::InverseKinematics{chain.back(), {goal}, iterations});
                    } else {
                        auto& solve = std::get<s::Skin::InverseKinematics>(constraints[tree->constraint]);
                        solve.goals.push_back(goal);
                        solve.iterations = std::max(solve.iterations, iterations);
                    }
                } else if (data.isType("bRotateLikeConstraint") && target) {
                    using Space = s::Skin::CopyRotation::Space;
                    using Mix = s::Skin::CopyRotation::Mix;
                    auto space = [](int value) -> std::optional<Space> {
                        if (value == 0) return Space::world; // CONSTRAINT_SPACE_WORLD
                        if (value == 1) return Space::local; // CONSTRAINT_SPACE_LOCAL
                        return std::nullopt;
                    };
                    const auto ownerSpace = space(constraint["ownspace"]), targetSpace = space(constraint["tarspace"]);
                    if (!ownerSpace || !targetSpace)
                        continue;
                    constexpr std::array<std::array<uint8_t, 3>, 6> orders{{
                        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
                    }};
                    // An automatic order follows the owner's Euler rotation mode, or is XYZ.
                    int order = data["euler_order"];
                    if (order == 0)
                        order = rotationModes[j] >= 1 && rotationModes[j] <= 6 ? rotationModes[j] : 1;
                    s::Skin::CopyRotation copy;
                    copy.joint = j;
                    copy.target = *target;
                    copy.ownerSpace = *ownerSpace;
                    copy.targetSpace = *targetSpace;
                    copy.order = orders[std::clamp(order, 1, 6) - 1];
                    const int flags = data["flag"];
                    for (size_t axis = 0; axis < 3; ++axis) {
                        copy.axes[axis] = flags & (1 << axis);       // ROTLIKE_X, ROTLIKE_Y, ROTLIKE_Z
                        copy.invert[axis] = flags & (16 << axis);    // ROTLIKE_X_INVERT and so on
                    }
                    // Replace is 0, Add 2, Before 3 and After 4. The legacy Offset mode, 1, is close to Add.
                    const int mix = data["mix_mode"];
                    copy.mix = mix == 3 ? Mix::before : mix == 4 ? Mix::after : mix == 1 || mix == 2 ? Mix::add : Mix::replace;
                    copy.influence = std::min(constraint["enforce"].asFloat(), 1.f);
                    constraints.push_back(copy);
                }
            }
        }
    }

    std::shared_ptr<const std::vector<s::Skin::Pose>> poses;
    std::vector<const s::Transform*> animationJoints;
};

// An F-curve, evaluated as Blender evaluates keyframes. F-curve modifiers are not applied.
struct BlenderCurve {
    static constexpr int constant = 0, linear = 1, bezier = 2; // BEZT_IPO_*
    struct Key {
        glm::vec2 left, point, right;
        int interpolation;
    };
    std::vector<Key> keys;
    bool extrapolateLinear = false;
    bool discrete = false;

    explicit BlenderCurve(const BlenderObject& curve) {
        constexpr int discreteValues = 1 << 12; // FCURVE_DISCRETE_VALUES
        extrapolateLinear = int(curve["extend"]) == 1; // FCURVE_EXTRAPOLATE_LINEAR
        discrete = int(curve["flag"]) & discreteValues;
        const int count = curve["totvert"];
        if (count <= 0) return;
        if (!curve.obj("bezt").isNull()) {
            auto points = curve["bezt"].asArray("BezTriple", count);
            for (int i = 0; i < count; ++i) {
                const auto point = points[i];
                const auto vec = point.array("vec");
                auto at = [&](int row) { return glm::vec2(vec.floatAt({row, 0}), vec.floatAt({row, 1})); };
                keys.push_back({at(0), at(1), at(2), int(point["ipo"])});
            }
        } else if (!curve.obj("fpt").isNull()) {
            auto points = curve["fpt"].asArray("FPoint", count);
            for (int i = 0; i < count; ++i) {
                const auto vec = points[i].array("vec");
                const glm::vec2 point(vec.floatAt({0}), vec.floatAt({1}));
                keys.push_back({point, point, point, linear});
            }
        }
    }

    float evaluate(float frame) const {
        if (frame <= keys.front().point.x) return extrapolate(keys.front(), keys[std::min<size_t>(1, keys.size() - 1)],
                                                              keys.front().left, frame);
        if (frame >= keys.back().point.x) return extrapolate(keys.back(), keys[keys.size() - std::min<size_t>(2, keys.size())],
                                                             keys.back().right, frame);
        const auto next = std::upper_bound(keys.begin(), keys.end(), frame,
                                           [](float x, const Key& key) { return x < key.point.x; });
        const auto& a = *(next - 1);
        const auto& b = *next;
        constexpr float exact = 0.01f; // BEZT_BINARYSEARCH_THRESH
        if (std::abs(frame - a.point.x) < exact) return a.point.y;
        if (std::abs(frame - b.point.x) < exact) return b.point.y;
        if (discrete || a.interpolation == constant) return a.point.y;
        if (a.interpolation != bezier) {
            if (a.interpolation != linear)
                hf_dbg("blender", "Easing interpolation {0} is evaluated as linear", a.interpolation);
            return a.point.y + (frame - a.point.x) / (b.point.x - a.point.x) * (b.point.y - a.point.y);
        }
        // Handles may not reach past the neighboring key, which keeps the curve's time monotonic.
        const float span = b.point.x - a.point.x;
        auto limit = [span](glm::vec2 end, glm::vec2 handle) {
            const float length = std::abs(handle.x - end.x);
            return length > span ? end + (handle - end) * (span / length) : handle;
        };
        const auto p0 = a.point, p1 = limit(a.point, a.right), p2 = limit(b.point, b.left), p3 = b.point;
        auto cubic = [](float c0, float c1, float c2, float c3, float u) {
            const float v = 1 - u;
            return v * v * v * c0 + 3 * v * v * u * c1 + 3 * v * u * u * c2 + u * u * u * c3;
        };
        float low = 0, high = 1;
        for (int i = 0; i < 40; ++i) {
            const float middle = (low + high) / 2;
            (cubic(p0.x, p1.x, p2.x, p3.x, middle) < frame ? low : high) = middle;
        }
        return cubic(p0.y, p1.y, p2.y, p3.y, (low + high) / 2);
    }

private:
    // Past an end key, hold its value, or continue toward its neighbor or along its outer handle.
    float extrapolate(const Key& end, const Key& neighbor, glm::vec2 handle, float frame) const {
        if (!extrapolateLinear || discrete || end.interpolation == constant || keys.size() == 1)
            return end.point.y;
        const auto toward = end.interpolation == linear ? neighbor.point : handle;
        const float dx = toward.x - end.point.x;
        return dx == 0 ? end.point.y : end.point.y + (frame - end.point.x) * (toward.y - end.point.y) / dx;
    }
};

// Split 'pose.bones["name"].property', undoing Blender's backslash escapes in the name.
static std::optional<std::pair<std::string, std::string>> keyedPath(std::string_view path, std::string_view prefix) {
    if (!path.starts_with(prefix)) return std::nullopt;
    std::string name;
    size_t i = prefix.size();
    for (; i < path.size() && path[i] != '"'; ++i) {
        if (path[i] == '\\' && i + 1 < path.size()) ++i;
        name += path[i];
    }
    if (!path.substr(i).starts_with("\"].")) return std::nullopt;
    return std::pair{std::move(name), std::string(path.substr(i + 3))};
}

// Use the assigned slot or the slot named for the object. Legacy rig poses can also use the first object slot.
// Actions saved before Blender 4.4 have no slots and keep their F-curves in a list.
static std::vector<BlenderObject> actionCurves(const BlenderObject& action, const BlenderObject& object,
                                              bool& bound, bool allowFallback) {
    std::vector<BlenderObject> result;
    auto count = [](const BlenderObject& owner, std::string_view array, std::string_view size) {
        return owner.hasAttr(size) ? std::min<int>(owner[size], owner.array(array).size()) : 0;
    };
    const int slotCount = count(action, "slot_array", "slot_array_num");
    const auto animation = object.hasAttr("adt") ? object.obj("adt") : BlenderObject::Null;
    bound = !animation.isNull() && animation.obj("action").objPtr() == action.objPtr();
    if (slotCount == 0) {
        if ((bound || allowFallback) && action.hasAttr("curves")) {
            BlenderList curves = action["curves"];
            for (const auto& curve : curves) result.push_back(curve);
        }
        return result;
    }
    int handle = -1;
    if (bound) {
        if (animation.hasAttr("slot_handle"))
            handle = animation["slot_handle"];
        else if (animation.hasAttr("action_slot_handle"))
            handle = animation["action_slot_handle"];
    }
    const auto objectName = object.obj("id")["name"].str();
    int fallback = -1;
    for (int i = 0; handle <= 0 && i < slotCount; ++i) {
        const auto slot = action.array("slot_array").objectAt(i);
        const auto identifier = slot["name"].str();
        if (identifier == objectName) {
            handle = slot["handle"];
            bound = true;
            break;
        }
        if (fallback < 0 && identifier.starts_with("OB")) fallback = slot["handle"];
    }
    if (handle <= 0 && allowFallback) handle = fallback;
    if (handle <= 0) return result;
    constexpr int keyframeStrip = 0; // ActionStrip::Type::Keyframe
    const int dataCount = count(action, "strip_keyframe_data_array", "strip_keyframe_data_array_num");
    for (int l = 0; l < count(action, "layer_array", "layer_array_num"); ++l) {
        const auto layer = action.array("layer_array").objectAt(l);
        for (int s = 0; s < count(layer, "strip_array", "strip_array_num"); ++s) {
            const auto strip = layer.array("strip_array").objectAt(s);
            const int index = strip["data_index"];
            if (int(strip["strip_type"]) != keyframeStrip || index < 0 || index >= dataCount) continue;
            const auto data = action.array("strip_keyframe_data_array").objectAt(index);
            for (int b = 0; b < count(data, "channelbag_array", "channelbag_array_num"); ++b) {
                const auto bag = data.array("channelbag_array").objectAt(b);
                if (int(bag["slot_handle"]) != handle) continue;
                for (int c = 0; c < count(bag, "fcurve_array", "fcurve_array_num"); ++c)
                    result.push_back(bag.array("fcurve_array").objectAt(c));
            }
        }
    }
    return result;
}

struct BlenderTransformValues {
    std::array<float, 3> location{}, euler{}, scale{1, 1, 1};
    std::array<float, 4> quaternion{1, 0, 0, 0}, axisAngle{0, 0, 1, 0};

    glm::quat rotation(int mode) const {
        return blenderRotation(mode, quaternion.data(), euler.data(), axisAngle.data() + 1, axisAngle[0]);
    }
};

struct BlenderTransformCurves {
    using Curve = std::optional<BlenderCurve>;
    std::array<Curve, 3> location, euler, scale;
    std::array<Curve, 4> quaternion, axisAngle;
    bool keyed = false;

    void add(std::string_view property, size_t component, const BlenderObject& curve, std::vector<float>& frames) {
        Curve* target = nullptr;
        if (property == "location" && component < 3) target = &location[component];
        else if (property == "rotation_euler" && component < 3) target = &euler[component];
        else if (property == "scale" && component < 3) target = &scale[component];
        else if (property == "rotation_quaternion" && component < 4) target = &quaternion[component];
        else if (property == "rotation_axis_angle" && component < 4) target = &axisAngle[component];
        if (!target) return;
        BlenderCurve parsed(curve);
        if (parsed.keys.empty()) return;
        if (!std::ranges::all_of(parsed.keys, [](const auto& key) { return std::isfinite(key.point.x); }) ||
            !std::ranges::is_sorted(parsed.keys, {}, [](const auto& key) { return key.point.x; }))
            throw std::runtime_error("Blender animation keys must be finite and sorted by frame");
        for (const auto& key : parsed.keys)
            frames.push_back(key.point.x);
        *target = std::move(parsed);
        keyed = true;
    }

    BlenderTransformValues sample(float frame, BlenderTransformValues values = {}) const {
        auto evaluate = [frame](auto& output, const auto& curves) {
            for (size_t i = 0; i < output.size(); ++i)
                if (curves[i]) output[i] = curves[i]->evaluate(frame);
        };
        evaluate(values.location, location);
        evaluate(values.euler, euler);
        evaluate(values.scale, scale);
        evaluate(values.quaternion, quaternion);
        evaluate(values.axisAngle, axisAngle);
        return values;
    }
};

static s::JointPose sampleBone(const BlenderTransformCurves& curves, const s::JointPose& rest,
                               int rotationMode, float frame) {
    const auto value = curves.sample(frame);
    // Blender's bone channels are local to the rest pose.
    const glm::quat restRotation(rest.rotation[3], rest.rotation[0], rest.rotation[1], rest.rotation[2]);
    const auto translation = glm::make_vec3(rest.translation.data()) + restRotation * glm::make_vec3(value.location.data());
    const auto rotation = glm::normalize(restRotation * value.rotation(rotationMode));
    return {{translation.x, translation.y, translation.z}, {rotation.x, rotation.y, rotation.z, rotation.w},
            value.scale};
}

struct BlenderBoneTrack {
    BlenderObject action;
    size_t joint;
    BlenderTransformCurves curves;
    int rotationMode;
    float first, last;
};

// Produce the legacy pose snapshots, retaining the source curves for playback between keys.
static std::vector<s::Skin::Pose> readPoses(std::span<const BlenderObject> actions, const BlenderObject& armatureObject,
                                           const std::vector<s::Skin::Joint>& joints, float fps,
                                           std::vector<BlenderBoneTrack>& tracks) {
    std::unordered_map<std::string, size_t> jointIndex;
    for (size_t i = 0; i < joints.size(); ++i) jointIndex.emplace(joints[i].name, i);
    std::vector<int> rotationModes(joints.size(), 0);
    if (const auto pose = armatureObject.obj("pose"); !pose.isNull()) {
        BlenderList channels = pose["chanbase"];
        for (const auto& channel : channels)
            if (const auto found = jointIndex.find(channel["name"].str()); found != jointIndex.end())
                rotationModes[found->second] = channel["rotmode"];
    }
    std::vector<s::Skin::Pose> poses;
    for (const auto& action : actions) {
        std::vector<BlenderTransformCurves> bones(joints.size());
        std::vector<float> frames;
        bool bound = false;
        for (const auto& curve : actionCurves(action, armatureObject, bound, true)) {
            constexpr int muted = 1 << 4; // FCURVE_MUTED
            const auto path = keyedPath(curve["rna_path"].str(), "pose.bones[\"");
            if ((int(curve["flag"]) & muted) || !path) continue;
            const auto found = jointIndex.find(path->first);
            if (found != jointIndex.end())
                bones[found->second].add(path->second, int(curve["array_index"]), curve, frames);
        }
        if (frames.empty()) continue;
        std::ranges::sort(frames);
        frames.erase(std::unique(frames.begin(), frames.end(), [](float a, float b) { return b - a < 1e-3f; }),
                     frames.end());
        const auto name = action.obj("id")["name"].str().substr(2);
        for (const float frame : frames) {
            auto& pose = poses.emplace_back();
            pose.name = name;
            pose.time = (frame - frames.front()) / fps;
            for (size_t j = 0; j < joints.size(); ++j) {
                const auto& rest = joints[j].restPose;
                pose.animated.push_back(bones[j].keyed);
                pose.joints.push_back(bones[j].keyed ? sampleBone(bones[j], rest, rotationModes[j], frame) : rest);
            }
        }
        // Pre-slot Actions can also be identified by the keyed bone paths.
        if (bound || !action.hasAttr("slot_array_num") || int(action["slot_array_num"]) == 0) {
            for (size_t j = 0; j < bones.size(); ++j)
                if (bones[j].keyed)
                    tracks.push_back({action, j, std::move(bones[j]), rotationModes[j], frames.front(), frames.back()});
        }
    }
    return poses;
}

static BlenderArray deformVertices(const BlenderObject& mesh, int count) {
    constexpr int deformVertLayer = 2; // CD_MDEFORMVERT
    auto layers = mesh.obj("vdata").array("layers");
    for (int i = 0; i < layers.size(); ++i) {
        const auto layer = layers[i];
        if (int(layer["type"]) == deformVertLayer)
            return layer["data"].asArray("MDeformVert", count);
    }
    return mesh.array("dvert");
}

static BlenderList vertexGroupNames(const BlenderObject& object, const BlenderObject& mesh) {
    return mesh.hasAttr("vertex_group_names") ? mesh["vertex_group_names"] : object["defbase"];
}

// Each vertex's weight in a named vertex group, or nothing if the mesh has no such group or no weights.
static std::optional<std::vector<float>> groupWeights(const BlenderObject& object, const BlenderObject& mesh,
                                                      const std::string& group, int count) {
    int index = -1, position = 0;
    for (const auto& name : vertexGroupNames(object, mesh)) {
        if (name["name"].str() == group) index = position;
        ++position;
    }
    auto deform = deformVertices(mesh, count);
    if (index < 0 || deform.size() == 0) return std::nullopt;
    if (deform.size() != count)
        throw std::runtime_error("Blender deform vertex count differs from mesh vertex count");
    std::vector<float> weights(count, 0.0f);
    for (int v = 0; v < count; ++v) {
        auto influences = deform[v].array("dw");
        for (int i = 0; i < influences.size(); ++i)
            if (int(influences[i]["def_nr"]) == index) weights[v] = influences[i]["weight"].asFloat();
    }
    return weights;
}

// Vertices that survive the object's render-enabled Mask modifiers, or an empty vector without masks.
// Like Blender, a vertex group mask keeps vertices weighted above its threshold, or the rest when inverted.
static std::vector<bool> maskedVertices(const BlenderObject& object, const BlenderObject& mesh, int count) {
    constexpr int renderEnabled = 1 << 1; // eModifierMode_Render
    constexpr int armatureMode = 1;       // MOD_MASK_MODE_ARM
    constexpr int invertMask = 1 << 0;    // MOD_MASK_INV
    std::vector<bool> keep;
    for (auto modifier = object.obj("modifiers").obj("first"); !modifier.isNull();) {
        const auto header = modifier.isType("ModifierData") ? modifier : modifier.obj("modifier");
        const auto next = header.obj("next");
        const auto group = modifier.isType("MaskModifierData") ? modifier["vgroup"].str() : std::string();
        if (group.empty() || !(int(header["mode"]) & renderEnabled)) {
            modifier = next;
            continue;
        }
        if (int(modifier["mode"]) == armatureMode) {
            hf_dbg("blender", "Unsupported Mask modifier armature mode on {0}", object.obj("id")["name"].str());
            modifier = next;
            continue;
        }
        // A missing group or missing weights count as zero weight.
        const auto weights = groupWeights(object, mesh, group, count);
        const bool invert = int(modifier["flag"]) & invertMask;
        const float threshold = modifier["threshold"].asFloat();
        if (keep.empty()) keep.assign(count, true);
        for (int v = 0; v < count; ++v) {
            const float weight = weights ? (*weights)[v] : 0.0f;
            keep[v] = keep[v] && ((weight > threshold) != invert);
        }
        modifier = next;
    }
    return keep;
}

// The object's render-enabled Subdivision Surface modifiers, in stack order.
static std::vector<g::SubdivisionOptions> subdivisionSteps(const BlenderObject& object) {
    constexpr int renderEnabled = 1 << 1;      // eModifierMode_Render
    constexpr int recursive = 1 << 6;          // eSubsurfModifierFlag_UseRecursiveSubdivision
    constexpr int useCreases = 1 << 4;         // eSubsurfModifierFlag_UseCrease
    constexpr int simple = 1;                  // SUBSURF_TYPE_SIMPLE
    constexpr int uvNone = 0, uvKeepBoundaries = 4; // SUBSURF_UV_SMOOTH_*
    constexpr int keepCorners = 1;             // SUBSURF_BOUNDARY_SMOOTH_PRESERVE_CORNERS
    const auto name = object.obj("id")["name"].str().substr(2);
    std::vector<g::SubdivisionOptions> steps;
    bool masked = false;
    for (auto modifier = object.obj("modifiers").obj("first"); !modifier.isNull();) {
        const auto header = modifier.isType("ModifierData") ? modifier : modifier.obj("modifier");
        const auto next = header.obj("next");
        if (modifier.isType("MaskModifierData") && !steps.empty()) masked = true;
        if (modifier.isType("SubsurfModifierData") && (int(header["mode"]) & renderEnabled) &&
            int(modifier["renderLevels"]) > 0) {
            const int flags = modifier["flags"];
            const int uvSmooth = modifier["uv_smooth"];
            auto& step = steps.emplace_back();
            step.levels = modifier["renderLevels"];
            step.scheme = int(modifier["subdivType"]) == simple ? g::SubdivisionScheme::bilinear
                                                                : g::SubdivisionScheme::catmullClark;
            step.keepCorners = int(modifier["boundary_smooth"]) == keepCorners;
            step.limitSurface = !(flags & recursive);
            step.cornerPatchLevel = modifier["quality"];
            step.smoothCornerAttributes = uvSmooth != uvNone;
            if (uvSmooth != uvNone && uvSmooth != uvKeepBoundaries)
                hf_dbg("blender", "Subdividing UVs of {0} with Keep Boundaries rather than mode {1}", name, uvSmooth);
            if (flags & useCreases)
                hf_dbg("blender", "Subdivision creases on {0} are ignored", name);
        }
        modifier = next;
    }
    if (masked) hf_dbg("blender", "Masking {0} before its Subdivision Surface modifier", name);
    return steps;
}

// Subdivide a mesh, carrying its skinning influences along. Each new vertex blends the normalized
// influences of the vertices it comes from and keeps the strongest that fit in the existing slots.
static g::PolygonMesh subdivideSkinned(g::PolygonMesh mesh, const g::SubdivisionOptions& options) {
    using JointIndices = std::array<uint32_t, 4>;
    using Influence = std::pair<uint32_t, float>;
    std::vector<std::vector<Influence>> sources(mesh.numVertices());
    int sets = 0;
    for (; mesh.vertices.hasProperty("joints[" + std::to_string(sets) + "]"); ++sets) {
        const auto suffix = "[" + std::to_string(sets) + "]";
        const auto* joints = mesh.vertices.data<JointIndices>("joints" + suffix);
        const auto* weights = mesh.vertices.data<h::Vec4f>("weights" + suffix);
        if (!joints || !weights) throw std::logic_error("Blender skin influences have unexpected types");
        for (int v = 0; v < mesh.numVertices(); ++v)
            for (int k = 0; k < 4; ++k)
                if (weights[v][k] > 0) sources[v].emplace_back(joints[v][k], weights[v][k]);
        mesh.vertices.deleteProperty("joints" + suffix);
        mesh.vertices.deleteProperty("weights" + suffix);
    }
    for (auto& influences : sources) {
        float total = 0;
        for (const auto& [joint, weight] : influences) total += weight;
        for (auto& [joint, weight] : influences) weight /= total;
    }
    mesh.corners.deleteProperty("edge"); // Blender edge indices do not survive subdivision
    mesh.edges = h::DynamicAttributeSet();
    mesh.rebuildConnectivity();
    auto result = g::subdivideMesh(mesh, options);
    if (sets == 0) return std::move(result.mesh);

    const auto& rows = result.vertexWeights;
    auto& vertices = result.mesh.vertices;
    std::vector<h::DynamicAttributeSet::PropArrayRef<JointIndices>> joints;
    std::vector<h::DynamicAttributeSet::PropArrayRef<h::Vec4f>> weights;
    for (int set = 0; set < sets; ++set) {
        const auto suffix = "[" + std::to_string(set) + "]";
        joints.push_back(vertices.addProperty<JointIndices>("joints" + suffix));
        weights.push_back(vertices.addProperty<h::Vec4f>("weights" + suffix));
    }
    std::vector<Influence> blend;
    for (int v = 0; v < rows.size(); ++v) {
        blend.clear();
        for (int k = rows.offsets[v]; k < rows.offsets[v + 1]; ++k)
            for (const auto& [joint, weight] : sources[rows.sources[k]]) {
                auto found = std::ranges::find(blend, joint, &Influence::first);
                if (found == blend.end()) found = blend.insert(blend.end(), {joint, 0.0f});
                found->second += rows.weights[k] * weight;
            }
        std::ranges::sort(blend, std::greater{}, &Influence::second);
        blend.resize(std::min(blend.size(), size_t(4 * sets)));
        float total = 0;
        for (const auto& [joint, weight] : blend) total += weight;
        for (size_t i = 0; i < blend.size(); ++i) {
            joints[i / 4][v][i % 4] = blend[i].first;
            weights[i / 4][v][i % 4] = total > 0 ? blend[i].second / total : 0.0f;
        }
    }
    return std::move(result.mesh);
}

// Temporary channels follow the same vertex stencils and material remaps as their basis.
static std::string shapeChannel(size_t slot) { return "\x1fshape" + std::to_string(slot); }

static s::MorphWeights readShapeKeys(const BlenderObject& object, const BlenderObject& mesh,
                                     h::DynamicAttributeSet& vertices, s::MorphMode mode,
                                     std::set<std::string>& mutedNames) {
    s::MorphWeights morph;
    auto positions = vertices.property<g::Vec3f>("position");
    constexpr int relativeKeys = 1; // KEY_RELATIVE
    constexpr int muted = 1 << 0;   // KEYBLOCK_MUTE
    const auto key = mesh.obj("key");
    if (key.isNull()) return morph;
    const auto meshName = mesh.obj("id")["name"].str().substr(2);
    if (int(key["type"]) != relativeKeys) {
        hf_dbg("blender", "Ignoring absolute shape keys on {0}", meshName);
        return morph;
    }
    const int count = vertices.size();
    std::vector<BlenderObject> blocks;
    BlenderList list = key["block"];
    for (const auto& block : list) blocks.push_back(block);
    auto shape = [count](const BlenderObject& block) {
        std::vector<g::Vec3f> result;
        if (int(block["totelem"]) != count) return result;
        const auto bytes = block.obj("data").bytes();
        if (bytes.size() < count * sizeof(g::Vec3f)) return result;
        result.resize(count);
        std::memcpy(result.data(), bytes.data(), count * sizeof(g::Vec3f));
        return result;
    };
    const auto basis = key.obj("refkey");
    if (!basis.isNull())
        if (const auto values = shape(basis); !values.empty())
            std::ranges::copy(values, positions.begin());
    for (const auto& block : blocks) {
        const bool isMuted = int(block["flag"]) & muted;
        const float value = isMuted ? 0.0f : block["curval"].asFloat();
        const int reference = block["relative"];
        if (block.refEquals(basis) || (mode == s::MorphMode::bake && value == 0) || reference < 0 ||
            reference >= int(blocks.size()))
            continue;
        const auto target = shape(block);
        const auto origin = shape(blocks[reference]);
        if (target.empty() || origin.empty()) {
            hf_dbg("blender", "Ignoring shape key {0} on {1}: its size differs from the mesh",
                   block["name"].str(), meshName);
            continue;
        }
        const auto group = block["vgroup"].str();
        const auto weights = group.empty() ? std::nullopt : groupWeights(object, mesh, group, count);
        g::Vec3f* displacements = nullptr;
        if (mode == s::MorphMode::retain) {
            displacements = vertices.addProperty<g::Vec3f>(shapeChannel(morph.weights.size())).data();
            morph.names.push_back(block["name"].str());
            morph.weights.push_back(value);
            if (isMuted) mutedNames.insert(morph.names.back());
        }
        for (int v = 0; v < count; ++v) {
            auto delta = (target[v] - origin[v]) * (weights ? (*weights)[v] : 1.0f);
            if (displacements) displacements[v] = delta;
            else positions[v] += value * delta;
        }
    }
    return morph;
}

// Blender polygons have one loop per face. Select the requested faces and compact all domains together.
static g::PolygonMeshData faceSubset(const g::PolygonMeshData& mesh, const std::vector<int>& faces) {
    const auto* vertex = mesh.c2v();
    const auto* edge = mesh.corners.data<int32_t>("edge");
    std::vector<int> vertices, edges, corners, offsets{0};
    std::vector<int> vertexMap(mesh.vertices.size(), -1), edgeMap(mesh.edges.size(), -1);
    auto include = [](int index, auto& remap, auto& rows) {
        if (remap.at(index) < 0) {
            remap[index] = rows.size();
            rows.push_back(index);
        }
    };
    for (int f : faces) {
        for (int k = mesh.l2c_ofs[f]; k < mesh.l2c_ofs[f + 1]; ++k) {
            corners.push_back(k);
            include(vertex[k], vertexMap, vertices);
            if (edge) include(edge[k], edgeMap, edges);
        }
        offsets.push_back(corners.size());
    }
    g::PolygonMeshData part;
    part.vertices = mesh.vertices.select(vertices);
    part.polygons = mesh.polygons.select(faces);
    part.loops = mesh.loops.select(faces);
    part.corners = mesh.corners.select(corners);
    part.edges = mesh.edges.select(edges);
    for (int& v : part.corners.property<int32_t>("vertex")) v = vertexMap[v];
    if (edge)
        for (int& e : part.corners.property<int32_t>("edge")) e = edgeMap[e];
    if (part.edges.hasProperty(".edge_verts"))
        for (auto& ends : part.edges.property<g::Vec2i>(".edge_verts"))
            ends = {vertexMap[ends.i0], vertexMap[ends.i1]};
    part.l2c_ofs = std::move(offsets);
    part.p2l_ofs.resize(faces.size() + 1);
    std::iota(part.p2l_ofs.begin(), part.p2l_ofs.end(), 0);
    return part;
}

// Drop masked vertices, the faces that use them, and the edges those faces no longer reference.
// Blender meshes have one loop per polygon.
static void keepVertices(g::PolygonMeshData& data, const std::vector<bool>& keep) {
    std::vector<int> vertexMap(keep.size(), -1), vertexRows;
    for (int v = 0; v < int(keep.size()); ++v) {
        if (!keep[v]) continue;
        vertexMap[v] = int(vertexRows.size());
        vertexRows.push_back(v);
    }
    const auto* cornerVertex = data.corners.data<int32_t>("vertex");
    const auto* cornerEdge = data.corners.data<int32_t>("edge");
    std::vector<int> faceRows, cornerRows, offsets{0}, edgeMap(data.edges.size(), -1), edgeRows;
    for (int face = 0; face < data.polygons.size(); ++face) {
        const int first = data.l2c_ofs[face], end = data.l2c_ofs[face + 1];
        if (!std::all_of(cornerVertex + first, cornerVertex + end, [&](int v) { return keep[v]; }))
            continue;
        faceRows.push_back(face);
        for (int corner = first; corner < end; ++corner) {
            cornerRows.push_back(corner);
            const int edge = cornerEdge ? cornerEdge[corner] : -1;
            if (edge >= 0 && edge < int(edgeMap.size()) && edgeMap[edge] < 0) {
                edgeMap[edge] = int(edgeRows.size());
                edgeRows.push_back(edge);
            }
        }
        offsets.push_back(int(cornerRows.size()));
    }
    data.vertices = data.vertices.select(vertexRows);
    data.polygons = data.polygons.select(faceRows);
    data.corners = data.corners.select(cornerRows);
    if (cornerEdge) {
        data.edges = data.edges.select(edgeRows);
        for (auto& edge : data.corners.property<int32_t>("edge")) edge = edgeMap[edge];
        if (data.edges.hasProperty(".edge_verts"))
            for (auto& ends : data.edges.property<g::Vec2i>(".edge_verts"))
                ends = {vertexMap[ends.i0], vertexMap[ends.i1]};
    }
    for (auto& vertex : data.corners.property<int32_t>("vertex")) vertex = vertexMap[vertex];
    data.loops.resize(int(faceRows.size()));
    data.l2c_ofs = std::move(offsets);
    data.p2l_ofs.resize(faceRows.size() + 1);
    std::iota(data.p2l_ofs.begin(), data.p2l_ofs.end(), 0);
}

static bool readVertexWeights(const BlenderObject& object, const BlenderObject& mesh,
                              const BlenderArmature& armature, h::DynamicAttributeSet& vertices) {
    auto deform = deformVertices(mesh, vertices.size());
    if (deform.size() == 0)
        return false;
    if (deform.size() != vertices.size())
        throw std::runtime_error("Blender deform vertex count differs from mesh vertex count");
    BlenderList names = vertexGroupNames(object, mesh);
    std::vector<int32_t> groupJoints;
    for (const auto& group : names) {
        const auto found = armature.deformJoints.find(group["name"].str());
        groupJoints.push_back(found == armature.deformJoints.end() ? -1 : int32_t(found->second));
    }

    using JointIndices = std::array<uint32_t, 4>;
    std::vector<h::DynamicAttributeSet::PropArrayRef<JointIndices>> joints;
    std::vector<h::DynamicAttributeSet::PropArrayRef<h::Vec4f>> weights;
    for (int v = 0; v < deform.size(); ++v) {
        auto influences = deform[v].array("dw");
        size_t influence = 0;
        for (int i = 0; i < influences.size(); ++i) {
            const auto entry = influences[i];
            const int group = entry["def_nr"];
            const float weight = entry["weight"].asFloat();
            if (group < 0 || size_t(group) >= groupJoints.size() ||
                groupJoints[group] < 0 || !std::isfinite(weight) || weight <= 0)
                continue;
            const auto set = influence / 4;
            const auto component = influence % 4;
            if (set == joints.size()) {
                const auto suffix = "[" + std::to_string(set) + "]";
                joints.push_back(vertices.addProperty<JointIndices>("joints" + suffix));
                weights.push_back(vertices.addProperty<h::Vec4f>("weights" + suffix));
            }
            joints[set][v][component] = groupJoints[group];
            weights[set][v][component] = weight;
            ++influence;
        }
    }
    return !joints.empty();
}

struct TextureReader {
    s::Scene* scene;
    s::resource_resolver_t resolver;
    std::unordered_map<const void*, s::Texture*> textures;

    TextureReader(s::Scene* scene, s::resource_resolver_t resolver)
        : scene(scene), resolver(resolver ? std::move(resolver) : s::ResourceCollection::fileResolver()) {}

    s::Texture* getTexture(const BlenderObject& ima, const BlenderObject& iuser) {
        const void* ptr = ima.objPtr();
        auto it = textures.find(ptr);
        if (it != textures.end()) return it->second;
        auto tex = readTexture(ima, iuser);
        tex->name = ima.obj("id")["name"].str().substr(2);
        textures.emplace(ptr, tex);
        return tex;
    }

    s::Texture* readPackedTexture(const BlenderObject& packed, bool srgb) {
        const auto bytes = packed.obj("data").bytes();
        const int size = packed["size"];
        if (size <= 0 || static_cast<size_t>(size) > bytes.size())
            throw std::runtime_error("Invalid packed Blender image data");
        return scene->add<s::Texture>(scene->resources.add(bytes.data(), bytes.data() + size), srgb);
    }

    s::Texture* readTexture(const BlenderObject& image, const BlenderObject&) {
        const auto encoding = image.obj("colorspace_settings")["name"].str();
        const bool srgb = encoding != "Non-Color" && encoding != "Raw";
        auto packed = image.obj("packedfile");
        if (!packed.isNull()) return readPackedTexture(packed, srgb);
        BlenderList files = image["packedfiles"];
        for (const auto& file : files) {
            packed = file.obj("packedfile");
            if (!packed.isNull()) return readPackedTexture(packed, srgb);
        }
        auto path = image["name"].str();
        if (path.starts_with("//")) {
            path.erase(0, 2);
            std::ranges::replace(path, '\\', '/');
        }
        constexpr int singleFile = 1; // IMA_SRC_FILE
        if (path.empty() || int(image["source"]) != singleFile)
            throw std::runtime_error("Blender image must be packed or reference a single file");
        auto stream = resolver(path, s::binary);
        if (!stream || !*stream)
            throw std::runtime_error("Could not open Blender image: " + path);
        const std::vector<char> bytes{std::istreambuf_iterator<char>(*stream), {}};
        if (bytes.empty()) throw std::runtime_error("Empty Blender image: " + path);
        return scene->add<s::Texture>(scene->resources.add(bytes.begin(), bytes.end()), srgb);
    }
};

struct TechniqueCache {
    s::Scene* scene;
    std::map<std::vector<std::string>, s::Technique*> existing;
    explicit TechniqueCache(s::Scene* scene) : scene(scene) {}

    s::Technique* get(const f::ShaderGraph& graph, const f::VertexParameters& vertexParams,
                      const f::PipelineConfiguration& config) {
        auto def = graph.compile(vertexParams);
        // The topology hash omits literal values and shader operation settings.
        std::vector<std::string> sources;
        for (const auto& stage : def.stages) sources.push_back(stage.bind(config).glsl());
        // Attribute locations alone cannot distinguish materials sampling different named UVs.
        for (const auto& param : vertexParams) sources.push_back(param.name);
        // Blended and solid coverage compile alike, but draw with different pipelines.
        sources.emplace_back(def.blended ? "blended" : "");
        if (auto it = existing.find(sources); it != existing.end()) return it->second;
        auto* technique = _addImportedTechnique(*scene, def, config);
        return existing.emplace(std::move(sources), technique).first->second;
    }
};

struct TextureBinding {
    std::string slotName;
    s::Texture* texture;
};

struct MaterialReader {
    using Pins = std::unordered_map<std::string, f::AbstractOutput*>;
    enum Space { tangentSpace = 0, objectSpace = 1, worldSpace = 2 };

    f::ShaderGraph sg;
    f::VertexParameters vertexParams{f::VertexParameter::position(), f::VertexParameter::normal()};
    f::PipelineConfiguration config = f::PipelineConfiguration::builtIn();
    TechniqueCache& teqCache;
    TextureReader& texReader;
    // Compile separate image samples for surface shading and vertex displacement.
    std::array<std::unordered_map<const Node*, Pins>, 2> outputs;
    std::vector<TextureBinding> texBindings;
    std::optional<h::RGB> baseColor;
    std::optional<float> roughness;
    // The world matrix of an object that texture coordinates refer to.
    std::function<glm::mat4(const BlenderObject&)> objectWorld;
    bool vertexStage = false;
    // The deformable tangent stream is selected per material. An empty name means render UVs.
    std::optional<std::string> tangentMap;
    bool needTexCoord = false;
    bool needGenerated = false;
    // Named UV maps the material reads, as vertex attributes "uv:<name>".
    std::set<std::string> uvMaps;
    // Set when the surface reaches a shader that can let light through.
    bool translucent = false;
    bool backfaceCull = false;

    MaterialReader(TechniqueCache& teqCache, TextureReader& texReader,
                   std::function<glm::mat4(const BlenderObject&)> objectWorld)
        : teqCache(teqCache), texReader(texReader), objectWorld(std::move(objectWorld)) {}

    void addTarget(const Node& node, std::string_view name, f::AbstractOutput* pin) {
        outputs[vertexStage].at(&node).emplace(name, pin);
    }

    void setDefault(f::AbstractInput* input, const BlenderObject& socket) {
        const auto value = socket["value"];
        if (value.isNull()) return;
        if (socket.isType("bNodeSocketValueFloat")) {
            if (auto* pin = dynamic_cast<f::Input<float>*>(input)) *pin = value.asFloat();
        } else if (socket.isType("bNodeSocketValueRGBA")) {
            const auto color = value.asVec4();
            if (auto* pin = dynamic_cast<f::Input<h::RGB>*>(input))
                *pin = h::RGB(color.x, color.y, color.z);
            else if (auto* pin = dynamic_cast<f::Input<h::RGBA>*>(input))
                *pin = h::RGBA(color.x, color.y, color.z, color.w);
            else if (auto* pin = dynamic_cast<f::Input<g::Vec3f>*>(input))
                *pin = g::Vec3f(color.x, color.y, color.z);
            else if (auto* pin = dynamic_cast<f::Input<g::Vec4f>*>(input))
                *pin = color;
        } else if (socket.isType("bNodeSocketValueVector")) {
            if (auto* pin = dynamic_cast<f::Input<g::Vec2f>*>(input)) *pin = value.asVec2();
            else if (auto* pin = dynamic_cast<f::Input<g::Vec3f>*>(input)) *pin = value.asVec3();
        }
    }

    bool link(f::AbstractOutput* source, f::AbstractInput* input) {
        const auto from = source->glType();
        const auto to = input->glType();
        if (from == to) {
            sg.link(source, input);
        } else if (from.baseType == "vec3" && to.baseType == "float") {
            auto* dot = sg.add<f::DotProduct3>();
            sg.link(source, &dot->v1);
            // Blender uses luminance for colors and the mean for ordinary vectors.
            dot->v2 = dynamic_cast<f::Output<h::RGB>*>(source) ?
                g::Vec3f(0.2126f, 0.7152f, 0.0722f) : g::Vec3f(1.0f / 3.0f);
            sg.link(&dot->dot, input);
        } else if (from.baseType == "float" && to.baseType == "vec3") {
            auto* vec = sg.add<f::MakeVec3>();
            sg.link(source, &vec->x);
            sg.link(source, &vec->y);
            sg.link(source, &vec->z);
            sg.link(&vec->xyz, input);
        } else if (from.baseType == "vec3" && to.baseType == "vec4") {
            auto* split = sg.add<f::Vec3Split>();
            sg.link(source, &split->xyz);
            auto* vec = sg.add<f::MakeVec4>();
            vec->x = &split->x;
            vec->y = &split->y;
            vec->z = &split->z;
            vec->w = 1.0f;
            sg.link(&vec->xyzw, input);
        } else {
            return false;
        }
        return true;
    }

    void addSource(const Node& node, const char* name, f::AbstractInput* input, bool useDefault = true) {
        if (useDefault) {
            const auto value = node.defaultValues.find(name);
            if (value != node.defaultValues.end() && !value->second.isNull())
                setDefault(input, value->second);
        }
        const auto incoming = node.inputLinks.find(name);
        if (incoming == node.inputLinks.end()) return;
        auto& upstream = *incoming->second.node;
        readNode(upstream);
        const auto& pins = outputs[vertexStage].at(&upstream);
        const auto pin = pins.find(incoming->second.name);
        if (pin == pins.end() || !link(pin->second, input))
            hf_dbg("blender", "Unsupported shader link from {0}:{1} to {2}:{3}",
                   upstream.idname, incoming->second.name, node.idname, name);
    }

    void readCoverage(f::FragmentColor& output, const BlenderObject& material) {
        if (!translucent) return;

        constexpr int deferred = 0; // MA_SURFACE_METHOD_DEFERRED (Dithered in Blender)
        constexpr int forward = 1; // MA_SURFACE_METHOD_FORWARD (Blended in Blender)
        constexpr int clip = 3; // MA_BM_CLIP
        constexpr int hashed = 4; // MA_BM_HASHED
        constexpr int blend = 5; // MA_BM_BLEND
        const auto renderMethod = material["surface_render_method"];
        const auto blendMethod = material["blend_method"];
        if (renderMethod.isNull() ? !blendMethod.isNull() && int(blendMethod) == blend
                                  : int(renderMethod) == forward) {
            output.coverage = f::FragmentColor::Coverage::Blended;
            return;
        }
        if (!renderMethod.isNull() && int(renderMethod) != deferred) return;
        if (!blendMethod.isNull() && int(blendMethod) == clip) {
            output.coverage = f::FragmentColor::Coverage::Clip;
            const auto threshold = material["alpha_threshold"];
            if (!threshold.isNull() && std::isfinite(threshold.asFloat()))
                output.alphaCutoff = std::clamp(threshold.asFloat(), 0.0f, 1.0f);
        } else if (!renderMethod.isNull() || (!blendMethod.isNull() && int(blendMethod) == hashed)) {
            output.coverage = f::FragmentColor::Coverage::Dithered;
        }
    }

    void readOutput(const Node& node, const BlenderObject& material) {
        constexpr int cullBackFaces = 1 << 2; // MA_BL_CULL_BACKFACE
        backfaceCull = material.hasAttr("blend_flag") && (int(material["blend_flag"]) & cullBackFaces);
        // Vertex displacement cannot use fragment derivatives, so it gets first choice of frame.
        const auto displacement = node.inputLinks.find("Displacement");
        if (displacement != node.inputLinks.end() &&
            displacement->second.node->idname == "ShaderNodeVectorDisplacement" &&
            displacement->second.node->custom1 == tangentSpace)
            tangentMap = "";
        auto* color = sg.add<f::FragmentColor>();
        addSource(node, "Surface", &color->color);
        readCoverage(*color, material);
        // Keep constant Principled surface inputs accessible to other passes,
        // including ray shading. Linked inputs retain their shader subgraphs.
        if (auto* source = color->color.source()) {
            if (auto* pbr = dynamic_cast<f::PhysicallyBasedMaterial*>(source->node())) {
                if (!pbr->baseColor.source()) {
                    baseColor = pbr->baseColor.defaultValue();
                    config.parameters.add<h::RGB>("baseColor");
                    pbr->baseColor = sg.param<h::RGB>("baseColor");
                }
                if (!pbr->roughness.source()) {
                    roughness = pbr->roughness.defaultValue();
                    config.parameters.add<float>("roughness");
                    pbr->roughness = sg.param<float>("roughness");
                }
            }
        }
        if (displacement == node.inputLinks.end()) return;
        auto& upstream = *displacement->second.node;
        if (upstream.idname != "ShaderNodeDisplacement" &&
            upstream.idname != "ShaderNodeVectorDisplacement") {
            hf_dbg("blender", "Unsupported Material Output displacement source: {0}", upstream.idname);
            return;
        }
        vertexStage = true;
        readNode(upstream);
        const auto& pins = outputs[vertexStage].at(&upstream);
        if (const auto offset = pins.find(displacement->second.name); offset != pins.end()) {
            auto* add = sg.add<f::TypedBinaryOperation<g::Vec3f>>(f::BinaryOperator::add);
            add->in1 = sg.objectPosition();
            sg.link(offset->second, &add->in2);
            auto* xyz = sg.add<f::Vec3Split>();
            xyz->xyz = &add->out;
            auto* position = sg.add<f::MakeVec4>();
            position->x = &xyz->x;
            position->y = &xyz->y;
            position->z = &xyz->z;
            position->w = 1.0f;
            sg.add<f::VertexPosition>()->position = &position->xyzw;
        }
        vertexStage = false;
    }

    void readPbr(const Node& node) {
        auto* pbr = sg.add<f::PhysicallyBasedMaterial>();
        using Facing = f::PhysicallyBasedMaterial::Facing;
        pbr->facing = backfaceCull ? Facing::FrontOnly : Facing::TwoSided;
        addTarget(node, "BSDF", &pbr->color);
        addSource(node, "Base Color", &pbr->baseColor);
        addSource(node, "Metallic", &pbr->metallic);
        addSource(node, "Roughness", &pbr->roughness);
        addSource(node, "IOR", &pbr->IOR);
        addSource(node, "Alpha", &pbr->alpha);
        addSource(node, "Normal", &pbr->normal, false);
        readEmission(node, pbr->emission);
        if (pbr->alpha.source() || pbr->alpha.defaultValue() < 1.0f) translucent = true;
    }

    static float socketFloat(const Node& node, const char* name, float fallback) {
        const auto found = node.defaultValues.find(name);
        if (found == node.defaultValues.end() || found->second.isNull()) return fallback;
        const auto value = found->second["value"];
        return value.isNull() ? fallback : value.asFloat();
    }

    // Emission is the color times the strength. Blender 4 renamed the color socket from Emission.
    void readEmission(const Node& node, f::Input<h::RGB>& emission) {
        const char* color = node.defaultValues.contains("Emission Color") ? "Emission Color" : "Emission";
        const char* strength = "Emission Strength";
        if (!node.defaultValues.contains(color)) return;
        const bool linked = node.inputLinks.contains(color) || node.inputLinks.contains(strength);
        // Most materials emit nothing; keep emission math out of their shaders.
        if (!linked && socketFloat(node, strength, 1.0f) == 0.0f) return;
        auto* scaled = sg.add<f::TypedBinaryOperation<h::RGB>>(f::BinaryOperator::multiply);
        addSource(node, color, &scaled->in1);
        auto* amount = sg.add<f::MakeRGB>();
        for (auto* pin : {&amount->r, &amount->g, &amount->b}) {
            *pin = 1.0f;
            addSource(node, strength, pin);
        }
        scaled->in2 = &amount->rgb;
        emission = &scaled->out;
    }

    // A transparent BSDF passes light in proportion to its color and reflects none, so its coverage
    // is one minus the color's mean.
    void readTransparent(const Node& node) {
        translucent = true;
        auto* mean = sg.add<f::DotProduct3>();
        mean->v1 = g::Vec3f(1.0f);
        addSource(node, "Color", &mean->v1);
        mean->v2 = g::Vec3f(1.0f / 3.0f);
        auto* coverage = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::subtract);
        coverage->in1 = 1.0f;
        coverage->in2 = &mean->dot;
        auto* result = sg.add<f::MakeRGBA>();
        result->r = 0.0f;
        result->g = 0.0f;
        result->b = 0.0f;
        result->a = &coverage->out;
        addTarget(node, "BSDF", &result->rgba);
    }

    void readMixShader(const Node& node) {
        auto* mix = sg.add<f::MixShader>();
        addTarget(node, "Shader", &mix->rgba);
        addSource(node, "Fac", &mix->factor);
        addSource(node, "Shader", &mix->shader1);
        addSource(node, "Shader_001", &mix->shader2);
    }

    // Blender's generated coordinates: the mesh's texture space mapped onto the unit cube.
    f::OutputRef<g::Vec3f> generatedCoordinates() {
        needGenerated = true;
        return sg.vertexAttr<g::Vec3f>("generated");
    }

    // A UV map in Blender's convention. Meshes store V flipped for Vulkan, so flip it back; an image
    // texture flips it again when it samples. An empty name means the mesh's default map.
    f::OutputRef<g::Vec3f> blenderUV(const std::string& map) {
        std::string attribute = "texcoord";
        if (map.empty()) {
            needTexCoord = true;
        } else {
            attribute = "uv:" + map;
            uvMaps.insert(map);
        }
        auto* uv = sg.add<f::Vec2Split>();
        uv->xy = sg.vertexAttr<g::Vec2f>(attribute);
        auto* v = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::subtract);
        v->in1 = 1.0f;
        v->in2 = &uv->y;
        auto* result = sg.add<f::MakeVec3>();
        result->x = &uv->x;
        result->y = &v->out;
        result->z = 0.0f;
        return &result->xyz;
    }

    f::OutputRef<g::Vec3f> transformPoint(f::OutputRef<g::Vec3f> point, const glm::mat4& matrix) {
        auto* result = sg.add<f::MakeVec3>();
        f::Input<float>* components[] = {&result->x, &result->y, &result->z};
        for (int i = 0; i < 3; ++i) {
            auto* row = sg.add<f::DotProduct3>();
            row->v1 = point;
            row->v2 = g::Vec3f(matrix[0][i], matrix[1][i], matrix[2][i]);
            auto* sum = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::add);
            sum->in1 = &row->dot;
            sum->in2 = matrix[3][i];
            *components[i] = &sum->out;
        }
        return &result->xyz;
    }

    // Object coordinates are in the mesh's own space, or in the space of the object the node names.
    // The world space is that of the imported scene, so a model placed elsewhere keeps its pattern
    // only when the node names no object.
    f::OutputRef<g::Vec3f> objectCoordinates(const BlenderObject& target) {
        auto position = sg.objectPosition();
        if (target.isNull()) return position;
        auto world = sg.transformCoordinate(position, f::VectorSpace::Object, f::VectorSpace::World,
                                            f::VectorTransform::Point);
        return transformPoint(world, glm::inverse(objectWorld(target)));
    }

    // Only linked outputs are built, so that a material asks for no mesh data it does not use.
    void readTexCoord(const Node& node) {
        const auto& linked = node.linkedOutputs;
        if (linked.contains("Generated")) addTarget(node, "Generated", generatedCoordinates());
        if (linked.contains("Normal"))
            addTarget(node, "Normal",
                      sg.intrinsic<g::Vec3f>(f::Intrinsic::normalize, sg.vertexAttr<g::Vec3f>("normal", true)));
        if (linked.contains("UV")) addTarget(node, "UV", blenderUV({}));
        if (linked.contains("Object")) addTarget(node, "Object", objectCoordinates(node.id));
        for (const auto* output : {"Camera", "Window", "Reflection"})
            if (linked.contains(output)) hf_dbg("blender", "Unsupported texture coordinate: {0}", output);
    }

    void readUVMap(const Node& node) {
        addTarget(node, "UV", blenderUV(node.storage.isNull() ? std::string() : node.storage["uv_map"].str()));
    }

    // Procedural textures read generated coordinates unless their vector input is linked.
    void readCoordinates(const Node& node, f::Input<g::Vec3f>& input) {
        if (node.inputLinks.contains("Vector"))
            addSource(node, "Vector", &input, false);
        else
            input = generatedCoordinates();
    }

    void readNoise(const Node& node) {
        constexpr int fbm = 1, threeD = 3;
        auto* noise = sg.add<f::NoiseTexture>();
        if (!node.storage.isNull()) {
            const int dimensions = node.storage.hasAttr("dimensions") ? int(node.storage["dimensions"]) : threeD;
            const int type = node.storage.hasAttr("type") ? int(node.storage["type"]) : fbm;
            if (node.storage.hasAttr("normalize")) noise->normalized = int(node.storage["normalize"]) != 0;
            if (dimensions != threeD || type != fbm)
                hf_dbg("blender", "Noise Texture: {0}D noise of type {1} is drawn as 3D fBM noise", dimensions, type);
        }
        readCoordinates(node, noise->vector);
        addSource(node, "Scale", &noise->scale);
        addSource(node, "Detail", &noise->detail);
        addSource(node, "Roughness", &noise->roughness);
        addSource(node, "Lacunarity", &noise->lacunarity);
        addSource(node, "Distortion", &noise->distortion);
        addTarget(node, "Fac", &noise->fac);
        addTarget(node, "Color", &noise->color);
    }

    void readWave(const Node& node) {
        using Wave = f::WaveTexture;
        auto* wave = sg.add<Wave>();
        if (!node.storage.isNull()) {
            const auto& storage = node.storage;
            const bool rings = int(storage["wave_type"]) == 1;
            wave->type = rings ? Wave::Type::Rings : Wave::Type::Bands;
            // Files before Blender 2.91 have diagonal bands and spherical rings.
            const char* direction = rings ? "rings_direction" : "bands_direction";
            wave->direction = storage.hasAttr(direction)
                                  ? Wave::Direction(std::clamp(int(storage[direction]), 0, 3)) : Wave::Direction::All;
            if (storage.hasAttr("wave_profile"))
                wave->profile = Wave::Profile(std::clamp(int(storage["wave_profile"]), 0, 2));
        }
        readCoordinates(node, wave->vector);
        addSource(node, "Scale", &wave->scale);
        addSource(node, "Distortion", &wave->distortion);
        addSource(node, "Detail", &wave->detail);
        addSource(node, "Detail Scale", &wave->detailScale);
        addSource(node, "Detail Roughness", &wave->detailRoughness);
        addSource(node, "Phase Offset", &wave->phase);
        addTarget(node, "Fac", &wave->fac);
        addTarget(node, "Color", sg.makeRGB(&wave->fac, &wave->fac, &wave->fac));
    }

    void readColorRamp(const Node& node) {
        using Ramp = f::ColorRamp;
        auto* ramp = sg.add<Ramp>();
        addSource(node, "Fac", &ramp->factor);
        addTarget(node, "Color", &ramp->color);
        addTarget(node, "Alpha", &ramp->alpha);
        if (node.storage.isNull()) return;
        constexpr int linear = 0, ease = 1, constant = 4, rgb = 0;
        const int interpolation = node.storage["ipotype"];
        ramp->interpolation = interpolation == ease ? Ramp::Interpolation::Ease
                            : interpolation == constant ? Ramp::Interpolation::Constant : Ramp::Interpolation::Linear;
        if (interpolation != linear && interpolation != ease && interpolation != constant)
            hf_dbg("blender", "Color Ramp: spline interpolation {0} is drawn as linear", interpolation);
        if (int(node.storage["color_mode"]) != rgb)
            hf_dbg("blender", "Color Ramp: HSV and HSL blending is drawn as RGB");
        BlenderArray stops = node.storage["data"];
        const int count = std::clamp(int(node.storage["tot"]), 0, stops.size());
        for (int i = 0; i < count; ++i) {
            auto stop = stops[i];
            ramp->stops.push_back({stop["pos"].asFloat(), h::RGBA(stop["r"].asFloat(), stop["g"].asFloat(),
                                                                  stop["b"].asFloat(), stop["a"].asFloat())});
        }
        std::ranges::stable_sort(ramp->stops, {}, &Ramp::Stop::position);
    }

    void readMapRange(const Node& node) {
        constexpr int floatData = 10; // CD_PROP_FLOAT
        auto* range = sg.add<f::MapRange>();
        if (!node.storage.isNull()) {
            if (int(node.storage["data_type"]) != floatData) {
                hf_dbg("blender", "Unsupported Map Range data type: {0}", int(node.storage["data_type"]));
                return;
            }
            range->interpolation = f::MapRange::Interpolation(std::clamp(int(node.storage["interpolation_type"]), 0, 3));
            range->clampResult = int(node.storage["clamp"]) != 0;
        }
        addSource(node, "Value", &range->value);
        addSource(node, "From Min", &range->fromMin);
        addSource(node, "From Max", &range->fromMax);
        addSource(node, "To Min", &range->toMin);
        addSource(node, "To Max", &range->toMax);
        addSource(node, "Steps", &range->steps);
        addTarget(node, "Result", &range->result);
    }

    void readVectorMath(const Node& node) {
        enum Operation { add = 0, subtract = 1, multiply = 2, divide = 3, cross = 4, dot = 7, scale = 10,
                         normalize = 11, minimum = 18, maximum = 19 };
        auto binary = [&](f::BinaryOperator op) {
            auto* result = sg.add<f::TypedBinaryOperation<g::Vec3f>>(op);
            addSource(node, "Vector", &result->in1);
            addSource(node, "Vector_001", &result->in2);
            addTarget(node, "Vector", &result->out);
        };
        switch (node.custom1) {
            case add: binary(f::BinaryOperator::add); break;
            case subtract: binary(f::BinaryOperator::subtract); break;
            case multiply: binary(f::BinaryOperator::multiply); break;
            // Blender gives zero where a divisor component is zero.
            case divide: binary(f::BinaryOperator::divide); break;
            case minimum: binary(f::BinaryOperator::min); break;
            case maximum: binary(f::BinaryOperator::max); break;
            case cross: {
                auto* result = sg.add<f::TypedIntrinsic<g::Vec3f, 2>>(f::Intrinsic::cross);
                addSource(node, "Vector", &result->arguments[0]);
                addSource(node, "Vector_001", &result->arguments[1]);
                addTarget(node, "Vector", &result->result);
                break;
            }
            case normalize: {
                auto* result = sg.add<f::TypedIntrinsic<g::Vec3f, 1>>(f::Intrinsic::normalize);
                addSource(node, "Vector", &result->arguments[0]);
                addTarget(node, "Vector", &result->result);
                break;
            }
            case dot: {
                auto* result = sg.add<f::DotProduct3>();
                addSource(node, "Vector", &result->v1);
                addSource(node, "Vector_001", &result->v2);
                addTarget(node, "Value", &result->dot);
                break;
            }
            case scale: {
                auto* factor = sg.add<f::MakeVec3>();
                for (auto* pin : {&factor->x, &factor->y, &factor->z}) {
                    *pin = 1.0f;
                    addSource(node, "Scale", pin);
                }
                auto* result = sg.add<f::TypedBinaryOperation<g::Vec3f>>(f::BinaryOperator::multiply);
                addSource(node, "Vector", &result->in1);
                result->in2 = &factor->xyz;
                addTarget(node, "Vector", &result->out);
                break;
            }
            default: hf_dbg("blender", "Unsupported vector math operation: {0}", node.custom1);
        }
    }

    void readTex(const Node& node) {
        if (node.id.isNull()) return;
        auto* tex = sg.add<f::TextureSample>(vertexStage);
        if (node.inputLinks.contains("Vector")) {
            // Blender's V runs up the image; flip it to sample.
            auto* vector = sg.add<f::Vec3Split>();
            addSource(node, "Vector", &vector->xyz, false);
            auto* v = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::subtract);
            v->in1 = 1.0f;
            v->in2 = &vector->y;
            tex->uv = sg.makeVec2(&vector->x, &v->out);
        } else {
            needTexCoord = true;
        }
        auto* channels = sg.split(&tex->rgba);
        auto rgb = sg.makeRGB(&channels->r, &channels->g, &channels->b);
        addTarget(node, "Color", rgb);
        addTarget(node, "Alpha", &channels->a);
        auto* image = texReader.getTexture(node.id, node.storage["iuser"]);
        auto slot = "tex_" + std::to_string(texBindings.size() + 1);
        tex->image = f::binding(slot);
        config.parameters.add(h::glType<int32_t>(), slot);
        config.textureSlots.emplace_back(slot);
        texBindings.emplace_back(std::move(slot), image);
    }

    void readBump(const Node& node) {
        auto* bump = sg.add<f::BumpMap>();
        // Bump uses screen-space height gradients and needs no UV tangent.
        bump->tangent = f::InputBinding{};
        addTarget(node, "Normal", &bump->bumpedNormal);
        addSource(node, "Height", &bump->height);
        addSource(node, "Normal", &bump->normal, false);
        addSource(node, "Strength", &bump->strength);
        if (node.custom1) { // Invert
            auto* distance = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::multiply);
            distance->in1 = 1.0f;
            addSource(node, "Distance", &distance->in1);
            distance->in2 = -1.0f;
            bump->distance = &distance->out;
        } else {
            addSource(node, "Distance", &bump->distance);
        }
    }

    void readNormalMap(const Node& node) {
        auto* normal = sg.add<f::NormalMap>();
        normal->tangent = f::InputBinding{};
        using Convention = f::NormalMap::Convention;
        normal->convention = node.storage.hasAttr("convention") && int(node.storage["convention"]) == 1
            ? Convention::BlenderDirectX : Convention::BlenderOpenGL;
        const auto map = node.storage.hasAttr("uv_map") ? node.storage["uv_map"].str() : std::string();
        if (!tangentMap) tangentMap = map;
        if (*tangentMap == map) {
            normal->signedTangent = f::binding("tangent");
        } else {
            // Additional frames follow the deformed surface via derivatives in Blender's UV space.
            auto* uv = sg.add<f::Vec3Split>();
            uv->xyz = blenderUV(map);
            normal->uv = sg.makeVec2(&uv->x, &uv->y);
        }
        addTarget(node, "Normal", &normal->mappedNormal);
        addSource(node, "Color", &normal->rgb);
        addSource(node, "Normal", &normal->normal, false);
        addSource(node, "Strength", &normal->strength);
    }

    void readHueSaturation(const Node& node) {
        auto* hsv = sg.add<f::HueSaturationValue>();
        addSource(node, "Color", &hsv->color);
        addSource(node, "Hue", &hsv->hue);
        addSource(node, "Saturation", &hsv->saturation);
        addSource(node, "Value", &hsv->value);
        addSource(node, "Fac", &hsv->factor);
        addTarget(node, "Color", &hsv->result);
    }

    void readMixRGB(const Node& node) {
        auto* mix = sg.add<f::MixRGB>();
        addTarget(node, "Color", &mix->rgb);
        addSource(node, "Color1", &mix->rgb1);
        addSource(node, "Color2", &mix->rgb2);
        addSource(node, "Fac", &mix->factor);
    }

    f::Vec4Split* readTangent() {
        auto* tangent = sg.add<f::Vec4Split>();
        tangent->xyzw = sg.vertexAttr<g::Vec4f>("tangent", true);
        return tangent;
    }

    f::OutputRef<g::Vec3f> tangentDirection(f::Vec4Split& tangent) {
        auto* xyz = sg.add<f::MakeVec3>();
        xyz->x = &tangent.x;
        xyz->y = &tangent.y;
        xyz->z = &tangent.z;
        return &xyz->xyz;
    }

    void readDisplacement(const Node& node) {
        auto* height = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::subtract);
        height->in2 = 0.5f;
        addSource(node, "Height", &height->in1);
        addSource(node, "Midlevel", &height->in2);
        auto* amount = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::multiply);
        amount->in1 = &height->out;
        amount->in2 = 1.0f;
        addSource(node, "Scale", &amount->in2);

        auto normal = sg.vertexAttr<g::Vec3f>("normal", true);
        if (node.custom1 == worldSpace)
            normal = sg.transformCoordinate(normal, f::VectorSpace::Object, f::VectorSpace::World,
                                            f::VectorTransform::Covector);
        auto* unit = sg.add<f::TypedIntrinsic<g::Vec3f, 1>>(f::Intrinsic::normalize);
        unit->arguments[0] = normal;
        // Blender Normal links provide a world-space normal.
        if (node.inputLinks.contains("Normal")) {
            auto* linked = sg.add<f::TypedIntrinsic<g::Vec3f, 1>>(f::Intrinsic::normalize);
            linked->arguments[0] = node.custom1 == worldSpace ? normal :
                sg.transformCoordinate(normal, f::VectorSpace::Object, f::VectorSpace::World,
                                       f::VectorTransform::Covector);
            addSource(node, "Normal", &linked->arguments[0], false);
            if (node.custom1 == worldSpace) {
                unit->arguments[0] = &linked->result;
            } else {
                unit->arguments[0] = sg.transformCoordinate(f::OutputRef<g::Vec3f>(&linked->result),
                    f::VectorSpace::World, f::VectorSpace::Object, f::VectorTransform::Covector);
            }
        }
        auto* scale = sg.add<f::MakeVec3>();
        scale->x = scale->y = scale->z = &amount->out;
        auto offset = f::OutputRef<g::Vec3f>(&unit->result) * f::OutputRef<g::Vec3f>(&scale->xyz);
        storeDisplacement(node, offset);
    }

    void readVectorDisplacement(const Node& node) {
        auto* midlevel = sg.add<f::MakeVec3>();
        auto* scale = sg.add<f::MakeVec3>();
        scale->x = scale->y = scale->z = 1.0f;
        for (auto* pin : {&midlevel->x, &midlevel->y, &midlevel->z}) addSource(node, "Midlevel", pin);
        for (auto* pin : {&scale->x, &scale->y, &scale->z}) addSource(node, "Scale", pin);
        auto* difference = sg.add<f::TypedBinaryOperation<g::Vec3f>>(f::BinaryOperator::subtract);
        difference->in2 = &midlevel->xyz;
        addSource(node, "Vector", &difference->in1);
        auto offset = f::OutputRef<g::Vec3f>(&difference->out) * f::OutputRef<g::Vec3f>(&scale->xyz);
        if (node.custom1 == tangentSpace) {
            auto* xyz = sg.add<f::Vec3Split>();
            xyz->xyz = offset;
            auto normal = sg.intrinsic<g::Vec3f>(f::Intrinsic::normalize, sg.vertexAttr<g::Vec3f>("normal", true));
            auto* frame = readTangent();
            auto tangent = sg.intrinsic<g::Vec3f>(f::Intrinsic::normalize, tangentDirection(*frame));
            auto bitangent = sg.intrinsic<g::Vec3f>(f::Intrinsic::cross, normal, tangent);
            auto* signedZ = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::multiply);
            signedZ->in1 = &xyz->z;
            signedZ->in2 = &frame->w;
            auto splat = [&](f::Output<float>* value) {
                auto* result = sg.add<f::MakeVec3>();
                result->x = result->y = result->z = value;
                return f::OutputRef<g::Vec3f>(&result->xyz);
            };
            offset = tangent * splat(&xyz->x) + normal * splat(&xyz->y) + bitangent * splat(&signedZ->out);
        }
        storeDisplacement(node, offset);
    }

    void storeDisplacement(const Node& node, f::OutputRef<g::Vec3f> offset) {
        if (node.custom1 == worldSpace)
            offset = sg.transformCoordinate(offset, f::VectorSpace::World, f::VectorSpace::Object,
                                            f::VectorTransform::Vector);
        addTarget(node, "Displacement", offset);
    }

    void readNode(const Node& node) {
        if (!outputs[vertexStage].try_emplace(&node).second) return;
        const auto& name = node.idname;
        if (name == "ShaderNodeTexImage") readTex(node);
        else if (name == "ShaderNodeHueSaturation") readHueSaturation(node);
        else if (name == "ShaderNodeMixRGB") readMixRGB(node);
        else if (name == "ShaderNodeValue" && !node.outputValue.isNull())
            addTarget(node, "Value", sg.k(node.outputValue["value"].asFloat()));
        else if (name == "ShaderNodeRGB" && !node.outputValue.isNull()) {
            const auto color = node.outputValue["value"].asVec4();
            addTarget(node, "Color", sg.makeRGB(color.x, color.y, color.z));
        } else if (vertexStage && name == "ShaderNodeDisplacement") readDisplacement(node);
        else if (vertexStage && name == "ShaderNodeVectorDisplacement") readVectorDisplacement(node);
        else if (!vertexStage && name == "ShaderNodeBsdfPrincipled") readPbr(node);
        else if (!vertexStage && name == "ShaderNodeBump") readBump(node);
        else if (!vertexStage && name == "ShaderNodeNormalMap") readNormalMap(node);
        else if (!vertexStage && name == "ShaderNodeMixShader") readMixShader(node);
        else if (!vertexStage && name == "ShaderNodeBsdfTransparent") readTransparent(node);
        else if (name == "ShaderNodeTexCoord") readTexCoord(node);
        else if (name == "ShaderNodeUVMap") readUVMap(node);
        else if (name == "ShaderNodeTexNoise") readNoise(node);
        else if (name == "ShaderNodeTexWave") readWave(node);
        else if (name == "ShaderNodeValToRGB") readColorRamp(node);
        else if (name == "ShaderNodeMapRange") readMapRange(node);
        else if (name == "ShaderNodeVectorMath") readVectorMath(node);
        else hf_dbg("blender", "Unsupported shader node: {0}", name);
    }

    s::Material* readMaterial(const BlenderObject& material) {
        const auto nodeTree = material.obj("nodetree");
        if (nodeTree.isNull()) throw std::logic_error("Blender material has no shader node tree");
        const NodeTree tree(nodeTree);
        if (tree.materialOutput) readOutput(*tree.materialOutput, material);

        if (tangentMap) vertexParams.emplace_back(h::glType<g::Vec4f>(), "tangent");
        if (needTexCoord) vertexParams.emplace_back(f::VertexParameter::texCoord());
        if (needGenerated) vertexParams.emplace_back(h::glType<g::Vec3f>(), "generated");
        for (const auto& map : uvMaps) vertexParams.emplace_back(h::glType<g::Vec2f>(), "uv:" + map);
        try {
            auto* technique = teqCache.get(sg, vertexParams, config);
            auto* result = technique->createMaterial();
            if (baseColor) result->setParam("baseColor", *baseColor);
            if (roughness) result->setParam("roughness", *roughness);
            for (const auto& binding : texBindings)
                result->bindTexture(binding.slotName, binding.texture);
            return result;
        } catch (const f::ShaderDefinitionError& error) {
            hf_dbg("blender", "Shader definition error: {0}\n{1}\n{2}",
                   error.what(), error.dotGraph, error.compileError.code());
            return nullptr;
        }
    }
};

// Build a single deformable tangent stream, selecting the Normal Map UV layer per polygon.
// Image texture coordinates are independent of this choice. Both are stored with V flipped.
static void addBlenderTangents(g::PolygonMesh& mesh, const std::vector<g::Vec3f>& normals,
                               const std::vector<std::string>& tangentUVs) {
    using h::linalg::cross;
    using h::linalg::dot;
    const auto* slots = mesh.polygons.data<int32_t>("material_index");
    std::vector<const g::Vec2f*> maps;
    for (const auto& name : tangentUVs)
        maps.push_back(name.empty() ? nullptr : mesh.corners.data<g::Vec2f>(name));

    struct Corner {
        const g::Vec2f* uv = nullptr;
        g::Vec3f tangent{};
        float sign = 0;
    };
    std::vector<Corner> corners(normals.size());
    const auto vertices = mesh.c2v();
    const auto positions = mesh.positions();
    const auto [triangles, polygons] = mesh.triangulate();
    for (size_t i = 0; i < triangles.size(); ++i) {
        const auto slot = slots ? size_t(slots[polygons[i]]) : 0;
        const auto* uv = maps[slot < maps.size() ? slot : 0];
        if (!uv) continue;
        const auto [a, b, c] = triangles[i];
        const auto e1 = positions[vertices[b]] - positions[vertices[a]];
        const auto e2 = positions[vertices[c]] - positions[vertices[a]];
        const auto uv1 = uv[b] - uv[a];
        const auto uv2 = uv[c] - uv[a];
        const float det = uv1.x * uv2.y - uv1.y * uv2.x;
        if (std::abs(det) < 1e-12f) continue;
        const auto tangent = (e1 * uv2.y - e2 * uv1.y) / det;
        const auto bitangent = (e2 * uv1.x - e1 * uv2.x) / -det;
        auto accumulate = [&](int k, g::Vec3f left, g::Vec3f right) {
            const auto n = normals[k];
            const auto t = tangent - n * dot(n, tangent);
            const float length = t.norm();
            if (!(length > 1e-10f)) return;
            // Weight directions by corner angle so triangulating a quad does not bias its frame.
            const float angle = std::atan2(cross(left, right).norm(), dot(left, right));
            corners[k].uv = uv;
            corners[k].sign = dot(cross(n, t), bitangent) < 0 ? -1.f : 1.f;
            corners[k].tangent += t * (angle / length);
        };
        accumulate(a, e1, e2);
        accumulate(b, e2 - e1, -e1);
        accumulate(c, -e2, e1 - e2);
    }

    // Smooth across connected edges only within a UV island and a single orientation.
    // A missing or collapsed UV frame has w = 0 and leaves the shading normal unchanged.
    std::vector<g::Vec4f> frames(normals.size());
    std::vector<bool> visited(normals.size());
    std::vector<int> fan;
    for (int i = 0; i < mesh.numCorners(); ++i) {
        if (visited[i]) continue;
        const auto* uv = corners[i].uv;
        if (!uv) {
            const auto axis = std::abs(normals[i].z) < .9f ? g::Vec3f(0, 0, 1) : g::Vec3f(0, 1, 0);
            frames[i] = g::Vec4f(cross(axis, normals[i]).normalized(), 0);
            continue;
        }
        auto sameUV = [uv](int a, int b) { return uv[a].x == uv[b].x && uv[a].y == uv[b].y; };
        fan.assign(1, i);
        visited[i] = true;
        g::Vec3f sum{};
        for (size_t j = 0; j < fan.size(); ++j) {
            const int k = fan[j];
            sum += corners[k].tangent;
            for (int edge : {k, mesh.c_prev[k]}) {
                const int opposite = mesh.c_opp[edge];
                if (opposite < 0) continue;
                const int other = edge == k ? mesh.c_next[opposite] : opposite;
                if (visited[other] || corners[other].uv != uv || corners[other].sign != corners[i].sign ||
                    dot(normals[other], normals[i]) < .999999f ||
                    !sameUV(edge, mesh.c_next[opposite]) || !sameUV(mesh.c_next[edge], opposite)) continue;
                fan.push_back(other);
                visited[other] = true;
            }
        }
        const float length = sum.norm();
        if (length > 1e-10f) {
            const g::Vec4f frame(sum / length, corners[i].sign);
            for (int k : fan) frames[k] = frame;
        }
    }
    mesh.corners.addProperty("tangent", frames);
}

// Blender's generated coordinates map the mesh's texture space onto the unit cube. The automatic
// texture space is the bounding box of the undeformed mesh.
static void addGeneratedCoordinates(const BlenderObject& mesh, h::DynamicAttributeSet& vertices) {
    const size_t count = vertices.size();
    constexpr int automatic = 1; // ME_TEXSPACE_FLAG_AUTO
    const bool modern = mesh.hasAttr("texspace_flag"); // Blender 3.6 renamed the texture space fields
    const char* flagField = modern ? "texspace_flag" : "texflag";
    const int flag = mesh.hasAttr(flagField) ? int(mesh[flagField]) : automatic;
    g::Vec3f location, size;
    if (flag & automatic) {
        constexpr float inf = std::numeric_limits<float>::infinity();
        g::Vec3f low(inf, inf, inf), high(-inf, -inf, -inf);
        const auto* positions = vertices.data<g::Vec3f>("position");
        for (size_t i = 0; i < count; ++i)
            for (int a = 0; a < 3; ++a) {
                low[a] = std::min(low[a], positions[i][a]);
                high[a] = std::max(high[a], positions[i][a]);
            }
        for (int a = 0; a < 3; ++a) {
            location[a] = (low[a] + high[a]) / 2;
            size[a] = (high[a] - low[a]) / 2;
        }
    } else {
        location = mesh[modern ? "texspace_location" : "loc"].asVec3();
        size = mesh[modern ? "texspace_size" : "size"].asVec3();
    }
    for (int a = 0; a < 3; ++a) {
        if (size[a] == 0) size[a] = 1;
        else if (std::abs(size[a]) < 1e-5f) size[a] = std::copysign(1e-5f, size[a]);
    }
    auto* generated = vertices.addProperty<g::Vec3f>("generated").data();
    const auto* positions = vertices.data<g::Vec3f>("position");
    for (size_t i = 0; i < count; ++i)
        for (int a = 0; a < 3; ++a)
            generated[i][a] = (positions[i][a] - location[a]) / size[a] * 0.5f + 0.5f;
}

// Scene meshes draw per-corner attributes, so spread a vertex attribute onto the corners.
static void spreadToCorners(g::PolygonMesh& mesh, const std::string& name) {
    const auto* source = mesh.vertices.data<g::Vec3f>(name);
    if (!source) return;
    const auto vertices = mesh.c2v();
    std::vector<g::Vec3f> values(mesh.corners.size());
    for (size_t corner = 0; corner < values.size(); ++corner) values[corner] = source[vertices[corner]];
    mesh.vertices.deleteProperty(name);
    mesh.corners.addProperty(name, values);
}

// Copy a UV map that a material names to the attribute "uv:<name>", flipped like texcoord. The
// default map has already become texcoord. A missing map reads as zero, as in Blender.
static void addNamedUV(h::DynamicAttributeSet& corners, const std::string& attribute, const std::string& defaultMap) {
    const auto map = attribute.substr(3);
    auto* result = corners.addProperty<g::Vec2f>(attribute).data();
    const auto* source = map == defaultMap ? nullptr : corners.data<g::Vec2f>(map);
    const auto* texcoord = map == defaultMap ? corners.data<g::Vec2f>("texcoord") : nullptr;
    for (size_t i = 0; i < corners.size(); ++i)
        result[i] = texcoord ? texcoord[i] : source ? g::Vec2f(source[i].x, 1 - source[i].y) : g::Vec2f(0, 0);
    if (!texcoord && !source) hf_dbg("blender", "Mesh has no UV map named {0}", map);
}

struct SceneReader {
    struct ImportedClip {
        float first = std::numeric_limits<float>::infinity();
        float last = -std::numeric_limits<float>::infinity();
        std::vector<s::AnimationTrack> tracks;
    };

    struct ImportedSkin {
        std::shared_ptr<s::Skin> skin;
        BlenderObject mesh, armature;
    };

    s::Scene* scene;
    s::MorphMode morphMode;
    TechniqueCache teqCache;
    TextureReader texReader;
    std::unordered_map<const void*, s::Apply*> gobjects;
    std::vector<BlenderObject> objects;
    std::vector<BlenderObject> actions;
    std::unordered_map<const void*, glm::mat4> worldTransforms;
    std::unordered_map<const void*, BlenderArmature> armatures;
    std::unordered_map<const void*, s::Transform*> animationTransforms;
    std::unordered_map<const void*, ImportedClip> animationClips;
    std::vector<ImportedSkin> animationSkins;
    std::unordered_map<const void*, s::Material*> materials;
    std::unordered_map<s::Material*, std::string> tangentMaps;
    s::Apply* curObject;
    s::Material* curMat;
    std::vector<s::Material*> obMats;
    const char* matbits;
    float fps = 24;

    SceneReader(s::Scene* scene, s::resource_resolver_t resolver, s::MorphMode mode)
        : scene(scene), morphMode(mode), teqCache(scene), texReader(scene, std::move(resolver)) {}

    s::Material* readMaterial(const BlenderObject& data) {
        if (data.isNull()) return nullptr;
        auto it = materials.find(data.objPtr());
        if (it != materials.end()) return it->second;
        MaterialReader rdr(teqCache, texReader, [this](const BlenderObject& object) { return worldTransform(object); });
        auto mat = rdr.readMaterial(data);
        if (mat) mat->name = data.obj("id")["name"].str().substr(2);
        if (mat && rdr.tangentMap)
            tangentMaps.emplace(mat, rdr.tangentMap->empty() ? "texcoord" : "uv:" + *rdr.tangentMap);
        materials.emplace(data.objPtr(), mat);
        return mat;
    }

    glm::mat4 worldTransform(const BlenderObject& object) {
        if (object.isNull())
            return glm::mat4(1);
        const auto found = worldTransforms.find(object.objPtr());
        if (found != worldTransforms.end())
            return found->second;
        const auto world = worldTransform(object.obj("parent")) * objectLocalTransform(object);
        worldTransforms.emplace(object.objPtr(), world);
        return world;
    }

    void addAnimationTrack(const BlenderObject& action, float first, float last, s::AnimationTrack track) {
        auto& clip = animationClips[action.objPtr()];
        clip.first = std::min(clip.first, first);
        clip.last = std::max(clip.last, last);
        clip.tracks.push_back(std::move(track));
    }

    std::shared_ptr<s::Skin> readSkin(const BlenderObject& object, const BlenderObject& mesh,
                                      h::DynamicAttributeSet& vertices) {
        const auto target = findArmature(object);
        if (target.isNull())
            return {};
        auto [entry, inserted] = armatures.try_emplace(target.objPtr());
        auto& armature = entry->second;
        const auto armatureWorld = worldTransform(target);
        if (inserted) {
            armature.readBones(target.obj("data")["bonebase"], -1, glm::mat4(1));
            armature.readConstraints(target);
            std::vector<BlenderBoneTrack> tracks;
            if (auto poses = readPoses(actions, target, armature.joints, fps, tracks); !poses.empty()) {
                // Bake the constraints into the poses, posing the armature where it stands in the scene.
                s::Skin skeleton;
                skeleton.joints = armature.joints;
                for (auto& joint : skeleton.joints)
                    if (joint.parent == -1)
                        joint.parentTransform = copyMatrix(armatureWorld);
                skeleton.constraints = armature.constraints;
                for (auto& pose : poses)
                    pose = skeleton.applyConstraints(pose);
                armature.poses = std::make_shared<const std::vector<s::Skin::Pose>>(std::move(poses));
            }
            armature.animationJoints.resize(armature.joints.size());
            for (auto& track : tracks) {
                auto*& joint = armature.animationJoints[track.joint];
                if (!joint) joint = scene->add<s::Transform>();
                addAnimationTrack(track.action, track.first, track.last,
                    {joint, [curves = std::move(track.curves), rest = armature.joints[track.joint].restPose,
                             mode = track.rotationMode](double frame) {
                        return s::samplePose(sampleBone(curves, rest, mode, static_cast<float>(frame)));
                    }});
            }
        }
        if (!readVertexWeights(object, mesh, armature, vertices))
            return {};

        const auto meshWorld = worldTransform(object);
        // Bind from mesh space into each bone's rest space. Posing produces
        // scene-space joints, so skinning must bring the result back to the mesh.
        const auto meshToArmature = glm::inverse(armatureWorld) * meshWorld;
        auto skin = std::make_shared<s::Skin>();
        skin->sceneToMesh = copyMatrix(glm::inverse(meshWorld));
        skin->joints = armature.joints;
        skin->poses = armature.poses;
        skin->constraints = armature.constraints;
        for (size_t i = 0; i < skin->joints.size(); ++i) {
            auto& joint = skin->joints[i];
            if (joint.parent == -1)
                joint.parentTransform = copyMatrix(armatureWorld);
            joint.inverseBind = copyMatrix(armature.inverseRest[i] * meshToArmature);
        }
        if (!actions.empty())
            animationSkins.push_back({skin, object, target});
        return skin;
    }

    void readObjectAnimation(const BlenderObject& object) {
        BlenderTransformValues base;
        std::copy_n(object.array("loc").asArray<float>(), 3, base.location.begin());
        std::copy_n(object.array("rot").asArray<float>(), 3, base.euler.begin());
        std::copy_n(object.array("size").asArray<float>(), 3, base.scale.begin());
        std::copy_n(object.array("quat").asArray<float>(), 4, base.quaternion.begin());
        base.axisAngle[0] = object["rotAngle"].asFloat();
        std::copy_n(object.array("rotAxis").asArray<float>(), 3, base.axisAngle.begin() + 1);
        const int mode = object["rotmode"];
        auto parentInverse = readMatrix(object.array("parentinv"));
        const auto parent = object.obj("parent");
        if (!gobjects.contains(parent.objPtr()))
            parentInverse = worldTransform(parent) * parentInverse;

        for (const auto& action : actions) {
            BlenderTransformCurves channels;
            std::vector<float> frames;
            bool bound = false;
            for (const auto& curve : actionCurves(action, object, bound, false)) {
                constexpr int muted = 1 << 4; // FCURVE_MUTED
                if (!(int(curve["flag"]) & muted))
                    channels.add(curve["rna_path"].str(), int(curve["array_index"]), curve, frames);
            }
            if (frames.empty()) continue;
            const auto [first, last] = std::ranges::minmax(frames);
            addAnimationTrack(action, first, last,
                {animationTransforms.at(object.objPtr()),
                 [channels = std::move(channels), base, parentInverse, mode](double frame) {
                    const auto values = channels.sample(static_cast<float>(frame), base);
                    return s::AnimationSample{parentInverse *
                        glm::translate(glm::mat4(1), glm::make_vec3(values.location.data())) *
                        glm::mat4_cast(values.rotation(mode)) *
                        glm::scale(glm::mat4(1), glm::make_vec3(values.scale.data())), std::nullopt};
                 }});
        }
    }

    std::vector<const s::Transform*> animationPath(BlenderObject object) const {
        std::vector<const s::Transform*> path;
        while (!object.isNull()) {
            path.push_back(animationTransforms.at(object.objPtr()));
            object = object.obj("parent");
            if (!gobjects.contains(object.objPtr()))
                break;
        }
        std::ranges::reverse(path);
        return path;
    }

    void publishAnimations(const s::SceneNode& root) {
        if (actions.empty())
            return;
        for (const auto& object : objects)
            readObjectAnimation(object);
        for (const auto& item : animationSkins) {
            const auto armature = item.armature.objPtr();
            if (!animationTransforms.contains(armature)) {
                auto* transform = scene->add<s::Transform>();
                const auto parent = item.armature.obj("parent");
                transform->set(gobjects.contains(parent.objPtr()) ? objectLocalTransform(item.armature) :
                                                                  worldTransform(item.armature));
                animationTransforms.emplace(armature, transform);
                readObjectAnimation(item.armature);
            }
        }
        if (animationClips.empty())
            return;
        for (const auto& item : animationSkins) {
            auto binding = std::make_shared<s::SkinAnimationBinding>();
            binding->joints = armatures.at(item.armature.objPtr()).animationJoints;
            const auto armature = animationPath(item.armature);
            for (const auto& joint : item.skin->joints)
                binding->parents.push_back(joint.parent == -1 ? armature : std::vector<const s::Transform*>{});
            binding->mesh = animationPath(item.mesh);
            binding->armature = s::SkinAnimationBinding::Armature{
                armature, glm::make_mat4(item.skin->sceneToMesh.data()) * worldTransform(item.armature)};
            item.skin->animationBinding = std::move(binding);
        }
        for (const auto& action : actions) {
            const auto found = animationClips.find(action.objPtr());
            if (found == animationClips.end())
                continue;
            auto& clip = found->second;
            for (auto& track : clip.tracks)
                track.sample = [sample = std::move(track.sample), first = clip.first, rate = fps](double sec) {
                    return sample(first + sec * rate);
                };
            s::AnimationImport::add(*scene, root, action.obj("id")["name"].str().substr(2),
                                    (double(clip.last) - clip.first) / fps, std::move(clip.tracks));
        }
    }

    void readShapeAnimation(const BlenderObject& key, s::Apply* scope, const s::MorphWeights& morph,
                            const std::set<std::string>& muted) {
        for (const auto& action : actions) {
            bool bound = false;
            std::vector<std::pair<size_t, BlenderCurve>> channels;
            float first = std::numeric_limits<float>::infinity(), last = -first;
            for (const auto& curve : actionCurves(action, key, bound, false)) {
                if ((int(curve["flag"]) & (1 << 4)) || int(curve["array_index"]) != 0) continue;
                auto path = keyedPath(curve["rna_path"].str(), "key_blocks[\"");
                if (!path || path->second != "value" || muted.contains(path->first)) continue;
                auto slot = std::ranges::find(morph.names, path->first);
                if (slot == morph.names.end()) continue;
                BlenderCurve parsed(curve);
                if (parsed.keys.empty()) continue;
                for (const auto& point : parsed.keys)
                    if (!std::isfinite(point.point.x)) throw std::runtime_error("nonfinite Blender shape key time");
                if (!std::ranges::is_sorted(parsed.keys, {}, [](const auto& p) { return p.point.x; }))
                    throw std::runtime_error("unsorted Blender shape key times");
                first = std::min(first, parsed.keys.front().point.x);
                last = std::max(last, parsed.keys.back().point.x);
                channels.emplace_back(slot - morph.names.begin(), std::move(parsed));
            }
            if (!channels.empty())
                addAnimationTrack(action, first, last, {scope,
                    [channels = std::move(channels), weights = morph.weights](double frame) {
                        s::AnimationSample sample{.weights = weights};
                        for (const auto& [slot, curve] : channels)
                            sample.weights[slot] = curve.evaluate(static_cast<float>(frame));
                        return sample;
                    }});
        }
    }

    void readMesh(s::Apply* owner, const BlenderObject& object, const BlenderObject& data) {
        auto matarr = data.array("mat");
        std::vector<s::Material*> mats;
        mats.resize(matarr.size());
        std::vector<std::string> tangentUVs;
        bool needGenerated = false;
        bool needTexCoord = false;
        std::set<std::string> uvMaps;
        for (int i = 0; i < matarr.size(); ++ i) {
            auto matdef = matarr.objectAt(i);
            if (i < obMats.size() && (matdef.isNull() || (matbits && matbits[i])))
                mats[i] = obMats[i];
            else if (!matdef.isNull())
                mats[i] = readMaterial(matdef);
            if (mats[i] != nullptr)
                for (auto& vi : mats[i]->technique()->vertexInputs) {
                    if (vi.name == "tangent") {
                        if (tangentUVs.empty()) tangentUVs.resize(mats.size());
                        tangentUVs[i] = tangentMaps.at(mats[i]);
                        if (tangentUVs[i].starts_with("uv:")) uvMaps.insert(tangentUVs[i]);
                    } else if (vi.name == "generated") needGenerated = true;
                    else if (vi.name == "texcoord") needTexCoord = true;
                    else if (vi.name.starts_with("uv:")) uvMaps.insert(vi.name);
                }
        }
        if (!mats.empty() && mats.front()) owner->set(mats.front());
        int totvert = data["totvert"];
        int totedge = data["totedge"];
        int totpoly = data["totpoly"];
        int totloop = data["totloop"];
        if (totvert <= 0 || totedge < 0 || totloop < 0 || totpoly > totloop / 3)
            throw std::runtime_error("Invalid Blender mesh element counts");
        g::PolygonMeshData meshData;
        meshData.vertices = getLayers(data.obj("vdata"), totvert);
        meshData.edges = getLayers(data.obj("edata"), totedge);
        meshData.polygons = getLayers(data.obj("pdata"), totpoly);
        meshData.corners = getLayers(data.obj("ldata"), totloop);
        std::string uvName;
        readStoredAttributes(data, meshData, uvName);

        if (!meshData.vertices.hasProperty("position")) {
            auto vertices = data.array("mvert");
            if (vertices.size() != totvert)
                throw std::runtime_error("Missing Blender mesh vertex positions");
            copyMvert(vertices, "position", meshData.vertices);
        }
        // Generated coordinates follow the mesh before shape keys, and subdivision interpolates them.
        if (needGenerated) addGeneratedCoordinates(data, meshData.vertices);
        if (meshData.corners.hasProperty(".corner_vert")) {
            meshData.corners.renameProperty(".corner_vert", "vertex");
            if (meshData.corners.hasProperty(".corner_edge"))
                meshData.corners.renameProperty(".corner_edge", "edge");
        } else {
            auto corners = data.array("mloop");
            if (corners.size() != totloop)
                throw std::runtime_error("Missing Blender mesh corner indices");
            auto vertex = meshData.corners.addProperty<int32_t>("vertex");
            auto edge = meshData.corners.addProperty<int32_t>("edge");
            for (int i = 0; i < totloop; ++i) {
                const auto corner = corners[i];
                vertex[i] = corner["v"];
                edge[i] = corner["e"];
            }
        }
        const std::span cornerVertices(meshData.corners.property<int32_t>("vertex").data(),
                                       static_cast<size_t>(totloop));
        if (std::ranges::any_of(cornerVertices, [totvert](int index) {
                return index < 0 || index >= totvert;
            }))
            throw std::runtime_error("Blender mesh corner references an invalid vertex");

        meshData.loops.resize(totpoly);
        meshData.p2l_ofs.resize(totpoly + 1);
        meshData.l2c_ofs.resize(totpoly + 1);
        for (int i = 0; i <= totpoly; ++i) meshData.p2l_ofs[i] = i;
        if (data.hasAttr("poly_offset_indices")) {
            const auto offsets = data.obj("poly_offset_indices").bytes();
            const size_t bytesNeeded = meshData.l2c_ofs.size() * sizeof(int32_t);
            if (bytesNeeded > offsets.size())
                throw std::runtime_error("Truncated Blender mesh face offsets");
            std::memcpy(meshData.l2c_ofs.data(), offsets.data(), bytesNeeded);
        } else {
            auto faces = data.array("mpoly");
            if (faces.size() != totpoly)
                throw std::runtime_error("Missing Blender mesh face offsets");
            for (int i = 0; i < totpoly; ++i) {
                const int count = faces[i]["totloop"];
                if (count < 3 || count > totloop - meshData.l2c_ofs[i])
                    throw std::runtime_error("Invalid Blender mesh face size");
                meshData.l2c_ofs[i + 1] = meshData.l2c_ofs[i] + count;
            }
        }
        if (meshData.l2c_ofs.front() != 0 || meshData.l2c_ofs.back() != totloop)
            throw std::runtime_error("Invalid Blender mesh face offsets");
        for (int i = 0; i < totpoly; ++i) {
            const int first = meshData.l2c_ofs[i];
            const int next = meshData.l2c_ofs[i + 1];
            if (next > totloop || next < first || next - first < 3)
                throw std::runtime_error("Invalid Blender mesh face offsets");
        }

        if (uvName.empty()) {
            auto layers = data.obj("ldata").array("layers");
            int renderIndex = 0;
            for (int i = 0; i < layers.size(); ++i) {
                const auto layer = layers[i];
                if (int(layer["type"]) != 49) continue; // CD_PROP_FLOAT2
                if (uvName.empty()) {
                    uvName = layer["name"].str();
                    if (layer.hasAttr("active_rnd")) renderIndex = layer["active_rnd"];
                }
                if (renderIndex-- == 0) {
                    uvName = layer["name"].str();
                    break;
                }
            }
        }
        if (!uvName.empty()) {
            if (uvName != "texcoord") meshData.corners.renameProperty(uvName, "texcoord");
            auto uv = meshData.corners.property<g::Vec2f>("texcoord");
            for (auto& coordinate : uv) coordinate.y = 1 - coordinate.y;
        } else if (needTexCoord) {
            // Blender supplies (0, 0) for an absent render UV. Store it with V flipped.
            auto uv = meshData.corners.addProperty<g::Vec2f>("texcoord");
            std::fill(uv.begin(), uv.end(), g::Vec2f(0, 1));
        }
        for (const auto& attribute : uvMaps) addNamedUV(meshData.corners, attribute, uvName);
        std::set<std::string> mutedKeys;
        auto morph = readShapeKeys(object, data, meshData.vertices, morphMode, mutedKeys);
        auto skin = readSkin(object, data, meshData.vertices);
        if (const auto keep = maskedVertices(object, data, totvert); !keep.empty()) {
            keepVertices(meshData, keep);
            if (meshData.polygons.size() == 0) return;
        }
        auto polymesh = std::make_unique<g::PolygonMesh>(meshData);
        for (const auto& step : subdivisionSteps(object))
            polymesh = std::make_unique<g::PolygonMesh>(subdivideSkinned(std::move(*polymesh), step));
        auto normals = polymesh->calculateCornerNormals();
        polymesh->corners.addProperty("normal", normals);
        const bool needTangents = !tangentUVs.empty();
        if (needTangents) addBlenderTangents(*polymesh, normals, tangentUVs);
        if (needGenerated) spreadToCorners(*polymesh, "generated");
        hf_dbg("blender", "loaded mesh {0}:{1} with {2} polygons", owner->name,
               data.obj("id")["name"].str().substr(2), polymesh->numPolygons());
        if (skin || !morph.weights.empty()) {
            auto* skinnedMesh = scene->add<s::Apply>();
            if (skin) skinnedMesh->setSkin(std::move(skin));
            if (!morph.weights.empty()) {
                skinnedMesh->setMorph(std::make_shared<s::MorphWeights>(morph));
                readShapeAnimation(data.obj("key"), skinnedMesh, morph, mutedKeys);
            }
            owner->then(skinnedMesh);
            owner = skinnedMesh;
        }
        // Evaluate shading directions on the whole object, before splitting it at material boundaries.
        if (!morph.weights.empty()) {
            auto shaped = *polymesh;
            shaped.corners.deleteProperty("normal");
            const auto basis = polymesh->positions();
            auto positions = shaped.positions();
            for (size_t slot = 0; slot < morph.weights.size(); ++slot) {
                const auto name = shapeChannel(slot);
                const auto delta = shaped.vertices.property<g::Vec3f>(name);
                for (size_t v = 0; v < shaped.vertices.size(); ++v) positions[v] = basis[v] + delta[v];
                auto shapedNormals = shaped.calculateCornerNormals();
                if (needTangents) {
                    shaped.corners.deleteProperty("tangent");
                    addBlenderTangents(shaped, shapedNormals, tangentUVs);
                    const auto base = polymesh->corners.property<g::Vec4f>("tangent");
                    const auto target = shaped.corners.property<g::Vec4f>("tangent");
                    auto tangents = polymesh->corners.addProperty<g::Vec3f>(name + "t");
                    for (size_t c = 0; c < normals.size(); ++c)
                        tangents[c] = {target[c].x - base[c].x, target[c].y - base[c].y, target[c].z - base[c].z};
                }
                for (size_t c = 0; c < normals.size(); ++c) shapedNormals[c] -= normals[c];
                polymesh->corners.addProperty(name, shapedNormals);
            }
        }
        auto primitive = [&](std::unique_ptr<g::PolygonMesh> geometry) {
            std::vector<s::MorphTarget> targets;
            auto take = [](auto& domain, const std::string& name) {
                auto values = domain.template property<g::Vec3f>(name);
                std::vector<g::Vec3f> result(values.begin(), values.end());
                domain.deleteProperty(name);
                return result;
            };
            for (size_t slot = 0; slot < morph.weights.size(); ++slot) {
                auto name = shapeChannel(slot);
                auto& target = targets.emplace_back();
                target.positions = take(geometry->vertices, name);
                target.normals = take(geometry->corners, name);
                if (needTangents) target.tangents = take(geometry->corners, name + "t");
            }
            return scene->add<s::Mesh>(std::move(geometry), std::move(targets));
        };
        const auto* slots = polymesh->polygons.data<int32_t>("material_index");
        if (slots && mats.size() > 1) {
            std::map<int, std::vector<int>> groups;
            for (int f = 0; f < polymesh->numPolygons(); ++f)
                groups[slots[f] >= 0 && size_t(slots[f]) < mats.size() ? slots[f] : 0].push_back(f);
            for (const auto& [slot, faces] : groups) {
                auto* part = scene->add<s::Apply>();
                if (mats[slot]) part->set(mats[slot]);
                auto geometry = std::make_unique<g::PolygonMesh>(faceSubset(*polymesh, faces));
                part->then(primitive(std::move(geometry)));
                owner->then(part);
            }
        } else {
            owner->then(primitive(std::move(polymesh)));
        }
#if false
        // legacy code that generates hard triangulated meshes
        auto sumo = g::PolygonMesh(meshData);

        auto [tris_corners, poly_indices] = sumo.triangulate();
        auto vnorms = sumo.calculateVertexNormals();
        auto c2v = sumo.c2v();
        auto varr = sumo.positions();
        std::vector<g::Vec3i> tris;
        tris.reserve(tris_corners.size());
        for (auto& t : tris_corners)
            tris.push_back({ c2v[t.i0], c2v[t.i1], c2v[t.i2] });
        std::vector<float> vertexData;
        std::vector<float> normalData;
        vertexData.resize(3 * totvert);
        normalData.resize(3 * totvert);
        for (int i = 0, j = 0; i < totvert; ++i) {
            normalData[j+0] = vnorms[i].x;
            normalData[j+1] = vnorms[i].y;
            normalData[j+2] = vnorms[i].z;
            vertexData[j+0] = varr[i].x;
            vertexData[j+1] = varr[i].y;
            vertexData[j+2] = varr[i].z;
            j += 3;
        }
        std::vector<s::VertexData> vertexAttrs;
        {
            auto& vb = vertexAttrs.emplace_back();
            vb.type = hotfish::DTypes::vec3;
            vb.name = "position";
            vb.resource = scene->resources.add(vertexData.begin(), vertexData.end());
            vb.byteOffset = 0;
            vb.stride = 3 * 4;
            vb.count = totvert;
        }
        {
            auto& vb = vertexAttrs.emplace_back();
            vb.type = hotfish::DTypes::vec3;
            vb.name = "normal";
            vb.resource = scene->resources.add(normalData.begin(), normalData.end());
            vb.byteOffset = 0;
            vb.stride = 3 * 4;
            vb.count = totvert;
        }
        if (needTangents)
        {
            std::vector<g::Vec3f> tangentData;
            auto& nd = normalData;
            // cheap hack until I implement MikkTSpace in the geometry lib
            for (int i = 0; i < totvert; ++i) {
                auto N = g::Vec3f(nd[3 * i + 0], nd[3 * i + 1], nd[3 * i + 2]);
                auto T = hotfish::linalg::cross(N, g::Vec3f(0, 0, 1)).normalized();
                tangentData.push_back(T);
            }
            auto& vb = vertexAttrs.emplace_back();
            vb.type = hotfish::DTypes::vec3;
            vb.name = "tangent";
            vb.resource = scene->resources.add(tangentData.begin(), tangentData.end());
            vb.byteOffset = 0;
            vb.stride = 3 * 4;
            vb.count = totvert;
        }
        std::vector<int> polyData;
        polyData.resize(3 * tris.size());
        for (int i = 0, j = 0; i < tris.size(); ++i) {
            polyData[j++] = tris[i].i0;
            polyData[j++] = tris[i].i1;
            polyData[j++] = tris[i].i2;
        }
        auto indexData = s::IndexData {
            .dtype = hotfish::DType::int32,
            .resource = scene->resources.add(polyData.begin(), polyData.end()),
            .byteOffset = 0,
            .stride = hotfish::dtype_size(hotfish::DType::int32),
            .count = polyData.size(),
        };
        // TODO: secondary UV maps e.g. for normal mapping
        // A comment here - Blender's handling of wiring UV maps to shaders is
        // flaky, to put it politely, and largely works by accident.
        auto ldl = data.obj("ldata").array("layers");
        for (int i = 0; i < ldl.size(); ++ i) {
            BlenderObject layer = ldl[i];
            int type = layer["type"];
            if (type != 49) continue;
            auto name = layer["name"].str();
            auto uv_data = sumo.corners.property<g::Vec2f>(name).data();
            std::vector<g::Vec2f> uvs;
            uvs.resize(totvert);
            for (int i = 0; i < totvert; ++i) uvs[i] = uv_data[sumo.v2c_any[i]];
            auto& vb = vertexAttrs.emplace_back();
            vb.type = hotfish::DTypes::vec2;
            vb.name = "texcoord";
            vb.resource = scene->resources.add(uvs.begin(), uvs.end());
            vb.byteOffset = 0;
            vb.stride = 2 * 4;
            vb.count = uvs.size();
            break;
        }
        hf_dbg("blender", "loaded mesh {0}:{1} with {2} triangles",
               owner->name, data.obj("id")["name"].str().substr(2), tris.size());
        return scene->add<s::Mesh>(hotfish::PrimitiveTopology::TRIANGLE_LIST,
                                   std::move(vertexAttrs),
                                   std::move(indexData));
#endif
    }

    // Blender lights shine along their object's -Z axis, which is the default light direction. Point
    // and spot powers are radiated over the sphere, and area powers over the front hemisphere of a
    // Lambertian emitter; a sun's strength is its irradiance.
    void readLight(s::Apply* owner, const BlenderObject& object, const BlenderObject& light) {
        constexpr int pointLight = 0, sunLight = 1, spotLight = 2, areaLight = 4; // Light::type
        constexpr int square = 0, rectangle = 1, disk = 4, ellipse = 5;          // Light::area_shape
        constexpr int customDistance = 1 << 20, softFalloff = 1 << 21;           // Light::mode
        constexpr int useTemperature = 1 << 24, unnormalized = 1 << 25;
        constexpr float pi = std::numbers::pi_v<float>;
        const int type = light["type"];
        const int mode = light.hasAttr("mode") ? int(light["mode"]) : 0;
        const auto name = light.obj("id")["name"].str().substr(2);
        // Blender 2.8 replaced the energy field; files keep the current one as energy_new.
        float power = light[light.hasAttr("energy_new") ? "energy_new" : "energy"].asFloat();
        if (light.hasAttr("exposure")) power *= std::exp2(light["exposure"].asFloat());
        if (mode & useTemperature) hf_dbg("blender", "Light {0}: blackbody temperature is ignored", name);

        const auto world = glm::mat3(worldTransform(object));
        const float scaleX = glm::length(world[0]), scaleY = glm::length(world[1]);
        const float scale = std::cbrt(std::abs(glm::determinant(world)));
        s::LightParameters parameters;
        parameters.color = {light["r"].asFloat(), light["g"].asFloat(), light["b"].asFloat()};
        switch (type) {
        case sunLight:
            parameters.type = s::LightType::directional;
            parameters.intensity = power;
            break;
        case pointLight:
        case spotLight:
            parameters.type = type == spotLight ? s::LightType::spot : s::LightType::point;
            parameters.intensity = power / (4 * pi);
            // Soft falloff treats the sphere as a disk facing the shaded point.
            if ((mode & softFalloff) && light.hasAttr("radius")) parameters.radius = light["radius"].asFloat() * scale;
            if (type == spotLight) {
                const float outer = std::clamp(light["spotsize"].asFloat() / 2, 1e-4f, pi / 2);
                const float blend = std::clamp(light["spotblend"].asFloat(), 0.0f, 1.0f);
                const float cosOuter = std::cos(outer);
                parameters.outerAngle = outer;
                parameters.innerAngle = std::acos(std::min(1.0f, cosOuter + (1 - cosOuter) * blend));
            }
            break;
        case areaLight: {
            const int shape = light["area_shape"];
            const float width = light["area_size"].asFloat() * scaleX;
            const float height = (shape == rectangle || shape == ellipse ? light["area_sizey"].asFloat()
                                                                       : light["area_size"].asFloat()) * scaleY;
            const float area = (shape == disk || shape == ellipse ? pi / 4 : 1.0f) * width * height;
            parameters.type = s::LightType::area;
            parameters.intensity = power / pi * ((mode & unnormalized) ? area : 1.0f);
            parameters.radius = std::sqrt(area / pi);
            if (shape != square && shape != rectangle && shape != disk && shape != ellipse)
                hf_dbg("blender", "Light {0}: unknown area shape {1} drawn as a disk", name, shape);
            if (light.hasAttr("area_spread") && light["area_spread"].asFloat() < pi - 1e-3f)
                hf_dbg("blender", "Light {0}: area spread is ignored", name);
            break;
        }
        default:
            hf_dbg("blender", "Light {0}: unsupported light type {1}", name, type);
            return;
        }
        if ((mode & customDistance) && type != sunLight && light.hasAttr("att_dist"))
            parameters.range = light["att_dist"].asFloat();
        if (!std::isfinite(parameters.intensity) || parameters.intensity < 0 ||
            !std::isfinite(parameters.radius) || !std::isfinite(parameters.range)) {
            hf_dbg("blender", "Light {0}: invalid power or size", name);
            return;
        }
        auto* node = scene->add<s::Light>(parameters);
        node->name = name;
        owner->then(node);
    }

    void readObject(const BlenderObject& gobj) {
        const auto ob = gobj.obj("ob");
        if (ob.isNull() || gobjects.contains(ob.objPtr()))
            return;
        auto* apply = scene->add<s::Apply>(ob.obj("id")["name"].str().substr(2));
        const auto custom = ob.obj("id").obj("properties");
        if (!custom.isNull()) {
            BlenderList properties = custom.obj("data")["group"];
            for (const auto& p : properties)
                if (int(p["type"]) == 0 && int(p["subtype"]) == 0) // IDP_STRING, UTF-8
                    apply->properties[p["name"].str()] = blendString(p.obj("data").obj("pointer").bytes());
        }
        for (auto mod = ob.obj("modifiers").obj("first"); !mod.isNull();) {
            const auto header = mod.isType("ModifierData") ? mod : mod.obj("modifier");
            if (mod.isType("CollisionModifierData") && (int(header["mode"]) & 2))
                apply->properties["blender.collision"] = "true";
            mod = header.obj("next");
        }
        if (const auto arm = findArmature(ob); !arm.isNull())
            apply->properties["blender.armature"] = arm.obj("id")["name"].str().substr(2);
        gobjects.emplace(ob.objPtr(), apply);
        objects.push_back(ob);
        // Keep the transform in the hierarchy for visible children of hidden objects.
        if (ob.hasAttr("restrictflag") && (int(ob["restrictflag"]) & 4)) return;
        auto mats = ob.array("mat");
        obMats.clear();
        obMats.resize(mats.size());
        for (int i = 0; i < mats.size(); ++i) {
            const auto mat = mats.objectAt(i);
            if (!mat.isNull())
                obMats[i] = readMaterial(mat);
        }
        matbits = ob.array("matbits").asArray<char>();
        const auto data = ob.obj("data");
        if (!data.isNull() && data.isType("Mesh") && int(data["totpoly"]) > 0)
            readMesh(apply, ob, data);
        else if (!data.isNull() && data.isType("Lamp"))
            readLight(apply, ob, data);
    }

    /// Blender's color management for the scene: its view transform, exposure and gamma.
    void readViewSettings(const BlenderObject& settings) {
        using Transform = s::ViewSettings::Transform;
        s::ViewSettings view{.transform = Transform::standard};
        const auto transform = settings["view_transform"].str();
        if (transform == "AgX")
            view.transform = Transform::agx;
        else if (transform == "Khronos PBR Neutral")
            view.transform = Transform::khronosPbrNeutral;
        else if (transform == "Filmic") {
            // AgX succeeded Filmic as Blender's default, and is closer to it than Standard is.
            view.transform = Transform::agx;
            hf_dbg("blender", "View transform Filmic is drawn with AgX");
        } else if (transform != "Standard")
            hf_dbg("blender", "Unsupported view transform {0}: drawing with Standard", transform);
        if (settings.hasAttr("look")) {
            const auto look = settings["look"].str();
            if (!look.empty() && look != "None")
                hf_dbg("blender", "View look {0} is ignored", look);
        }
        const float exposure = settings["exposure"].asFloat();
        const float gamma = settings["gamma"].asFloat();
        if (std::isfinite(exposure)) view.exposure = exposure;
        if (std::isfinite(gamma) && gamma > 0) view.gamma = gamma;
        if (settings.hasAttr("flag") && (int(settings["flag"]) & 1))
            hf_dbg("blender", "View curve mapping is ignored");
        scene->viewSettings = view;
    }

    void readCollection(const BlenderObject& collection) {
        BlenderList objects = collection["gobject"];
        for (const BlenderObject& gobj : objects)
            readObject(gobj);
        BlenderList children = collection["children"];
        for (const BlenderObject& child : children) {
            if (child.hasAttr("collection"))
                readCollection(child["collection"]);
        }
    }

    s::SceneNode* readFile(std::istream& stream) {
        auto reader = std::make_unique<BlenderFile>(stream);
        //BlenderObject curViewLayer = reader->globals.obj("cur_view_layer");
        BlenderObject curScene = reader->globals.obj("curscene");
        actions = reader->idObjects("AC");
        if (const auto render = curScene.obj("r"); !render.isNull()) {
            const float rate = int(render["frs_sec"]) / render["frs_sec_base"].asFloat();
            if (std::isfinite(rate) && rate > 0) fps = rate;
        }
        if (curScene.hasAttr("view_settings"))
            readViewSettings(curScene.obj("view_settings"));
        BlenderObject vll = curScene["view_layers"];
        BlenderList viewLayers = curScene["view_layers"];
        auto first = curScene.obj("view_layers").attr("first");
        BlenderObject fobj = first;
        for (const BlenderObject& curViewLayer : viewLayers) {
            BlenderList layerCollections = curViewLayer["layer_collections"];
            for (const BlenderObject& co : layerCollections) {
                auto collection = co.obj("collection");
                readCollection(collection);
            }
        }
        auto root = scene->add<s::Parallel>();
        for (const auto& ob : objects) {
            auto* node = gobjects.at(ob.objPtr());
            const auto parent = gobjects.find(ob.obj("parent").objPtr());
            const auto matrix = parent == gobjects.end() ? worldTransform(ob) : objectLocalTransform(ob);
            auto* transform = scene->add<s::Transform>();
            transform->set(matrix);
            animationTransforms.emplace(ob.objPtr(), transform);
            node->set(transform);
            if (parent == gobjects.end())
                root->add(node);
            else
                parent->second->then(node);
        }
        publishAnimations(*root);
        return root;
    }
};

namespace hotfish {
namespace scene {
SceneNode* Scene::loadBlender(std::string_view filename) {
    return loadBlender(filename, MorphMode::bake);
}

SceneNode* Scene::loadBlender(std::string_view filename, MorphMode mode) {
    auto path = std::filesystem::path(filename);
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open Blender file: " + path.string());
    auto resolver = ResourceCollection::fileResolver(path.parent_path().string());
    return loadBlender(file, std::move(resolver), mode);
}

HOTFISH_PUBLIC SceneNode* Scene::loadBlender(std::istream& stream, resource_resolver_t resolver) {
    return loadBlender(stream, std::move(resolver), MorphMode::bake);
}

HOTFISH_PUBLIC SceneNode* Scene::loadBlender(std::istream& stream, resource_resolver_t resolver, MorphMode mode) {
    auto reader = SceneReader(this, resolver, mode);
    return reader.readFile(stream);
}

}
}
