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
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <iomanip>

#include "debug.hpp"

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
    std::vector<int> shape;
    int indirection;
    int totalSize;
};

struct BlenderType {
    const char* name;
    int size;
    int primitiveType;
    std::vector<BlenderField> fields;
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
        g::Vec2 asVec2() const {
            auto p = asArray<float>();
            if (p == nullptr) return g::Vec2();
            return {p[0], p[1]};
        }
        g::Vec3 asVec3() const {
            auto p = asArray<float>();
            if (p == nullptr) return g::Vec3();
            return {p[0], p[1], p[2]};
        }
        g::Vec4 asVec4() const {
            auto p = asArray<float>();
            if (p == nullptr) return g::Vec4();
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
    std::vector<char> data;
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
        for (auto it : idBlocks) decodeBlock(it);
        globals = decodeBlock(globBlock);
        //*descr << "</blender>";
        //descr.reset();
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
    using blkit = std::list<Block>::iterator;
    bool endianSwap;
    bool ptr32bit;
    bool largeBlocks;
    std::list<Block> blocks;
    std::unordered_map<uint64_t, blkit> blocksByAddress;
    std::list<TypedPtr> virtualBlocks;
    std::vector<blkit> idBlocks;
    blkit sdnaBlock;
    blkit globBlock;
    std::vector<TypedPtr*> ptr32Map;
    std::vector<blkit> curLibElem;
    std::vector<std::string> names;
    std::vector<std::string> typeNames;
    std::vector<int> structTypes;
    std::list<std::string> memberNames;
    std::map<const char*, BlenderType> types;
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

    void readBlocks(BlendInput& input) {
        globBlock = blocks.end();
        sdnaBlock = blocks.end();
        std::array<char, 32> header;
        std::array<char, 65536> chunk;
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
            while (blk.data.size() < blk.size) {
                auto length = std::min(chunk.size(), blk.size - blk.data.size());
                input.read(std::span(chunk).first(length), "Truncated Blender block data");
                blk.data.insert(blk.data.end(), chunk.data(), chunk.data() + length);
            }
            blk.decoded.type = nullptr;
            blk.decoded.arraySize = blk.count;
            blk.decoded.data = blk.data.data();
            blk.decoded.byteSize = blk.size;
            if (blk.address != 0) blocksByAddress.try_emplace(blk.address, it);
        }
    }

    const char* parseDecl(const std::string& decl, BlenderField* field) {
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
        if (first != 0 || end != decl.size())
            return memberNames.emplace_back(decl.substr(first, end - first)).data();
        return decl.data();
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
        const auto bytes = std::span<const char>(sdnaBlock->data);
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
        auto readNames = [&](std::vector<std::string>& output) {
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
                    static_cast<int>(primitive - primitiveTypenames.begin())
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
                BlenderField field{};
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
                char* data = blk.data.data();
                decodeObjectPtrs(data, nullptr, count);
                return BlenderObject(this, refField->type, blk.data.data(), count, blk.size);
            }
            // infer type from referring field
            if (refField->type->primitiveType > 0) {
                if (endianSwap) {
                    if (refField->type->size == 8)
                        swapEndianArray<uint64_t>(blk.data.data(), blk.size);
                    else if (refField->type->size == 4)
                        swapEndianArray<uint32_t>(blk.data.data(), blk.size);
                    else if (refField->type->size == 2)
                        swapEndianArray<uint16_t>(blk.data.data(), blk.size);
                }
                blk.decoded.type = refField->type;
                return BlenderObject(this, refField->type, blk.data.data(), blk.count, blk.size);
            } else {
                if (!refField->shape.empty())
                    throw std::runtime_error("pointer to array not implemented");
                type = refField->type;
            }
        } else {
            type = &types[typeNames[structTypes[blk.type]].data()];
        }
        if (type->size != 0 && blk.size != uint64_t(type->size) * blk.count)
            throw std::runtime_error(std::string("Invalid Blender block size for ") + type->name +
                                     " (" + std::to_string(blk.size) + " bytes for " +
                                     std::to_string(blk.count) + " elements of size " +
                                     std::to_string(type->size) + ")");
        if (blk.decoded.type == nullptr) {
            if (blk.code[2] == 0 && blk.code[3] == 0)
                curLibElem.push_back(blkIt);
            blk.decoded.type = type;
            char* data = blk.data.data();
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
            if (blk.code[2] == 0 && blk.code[3] == 0)
                curLibElem.pop_back();
        }
        return BlenderObject(this, type, blk.data.data(), blk.count, blk.size);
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
            if (it->decoded.type == nullptr) decodeBlock(it, refField);
            return &it->decoded;
        };
        // Blender can reuse data block addresses across different IDs.
        if (!curLibElem.empty()) {
            auto it = curLibElem.back();
            do {
                if (oldAddress == it->address) return resolve(it);
                ++it;
            } while (it != blocks.end() && code_is(it->code, "DATA"));
        }
        if (auto it = blocksByAddress.find(oldAddress); it != blocksByAddress.end())
            return resolve(it->second);
        // The wide header uses opaque block IDs. Some legacy files contain interior pointers.
        if (largeBlocks || refField == nullptr) return nullptr;
        for (auto it = blocks.begin(); it != blocks.end(); ++it) {
            if (oldAddress <= it->address || oldAddress >= it->address + it->size) continue;
            resolve(it);
            const auto offset = oldAddress - it->address;
            return &virtualBlocks.emplace_back(TypedPtr{
                .type = refField->type,
                .arraySize = product(refField->shape),
                .data = it->data.data() + offset,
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
    g::Vec3* d = dst.addProperty<g::Vec3>(name).data();
    for (int i = 0; i < src.size(); ++ i) {
        BlenderObject v = src[i];
        BlenderArray co = v["co"];
        for (int j = 0; j < 3; ++ j)
            d[i][j] = co.floatAt({j});
    }
}

static void copyVec3(BlenderArray src, std::string_view name, h::DynamicAttributeSet& dst) {
    g::Vec3* d = dst.addProperty<g::Vec3>(name).data();
    float* s = src.asArray<float>();
    for (int i = 0; i < src.size(); ++i) {
        d[i][0] = s[3*i + 0];
        d[i][1] = s[3*i + 1];
        d[i][2] = s[3*i + 2];
    }
}

static void copyVec2(BlenderArray src, std::string_view name, h::DynamicAttributeSet& dst) {
    g::Vec2* d = dst.addProperty<g::Vec2>(name).data();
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

struct Node {
    std::string idname;
    std::unordered_map<std::string, NodeLink> inputLinks;
    std::unordered_map<std::string, BlenderObject> defaultValues;
    BlenderObject id;
    BlenderObject storage;
    BlenderObject outputValue;
    int space;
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
                .space = source["custom1"]
            });
            BlenderList inputs = source["inputs"];
            for (const auto& input : inputs)
                node.defaultValues.emplace(input["name"].str(), input.obj("default_value"));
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
            to->second->inputLinks.insert_or_assign(
                link.obj("tosock")["name"].str(), NodeLink{from->second, link.obj("fromsock")["name"].str()});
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
            case 6:
                copyStoredAttribute<g::Vec2>(storage, name, single, destination);
                if (domain == 3 && (uvName.empty() || name == activeUV)) uvName = name;
                break;
            case 7: copyStoredAttribute<g::Vec3>(storage, name, single, destination); break;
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

static glm::mat4 objectLocalTransform(const BlenderObject& object) {
    glm::quat rotation(1, 0, 0, 0);
    const int mode = object["rotmode"];
    if (mode == 0) {
        const auto q = object.array("quat").asArray<float>();
        rotation = glm::normalize(glm::quat(q[0], q[1], q[2], q[3]));
    } else if (mode == -1) {
        const auto axis = glm::make_vec3(object.array("rotAxis").asArray<float>());
        if (glm::dot(axis, axis) > 0)
            rotation = glm::angleAxis(object["rotAngle"].asFloat(), glm::normalize(axis));
    } else {
        constexpr std::array<std::array<int, 3>, 6> orders{{
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
        }};
        const auto angles = object.array("rot").asArray<float>();
        for (const auto index : orders.at(mode - 1)) {
            glm::vec3 axis(0);
            axis[index] = 1;
            rotation = glm::angleAxis(angles[index], axis) * rotation;
        }
    }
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
    std::unordered_map<std::string, uint32_t> deformJoints;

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
            if (!(int(bone["flag"]) & noDeform))
                deformJoints.emplace(joint.name, index);
            readBones(bone["childbase"], index, inverse);
        }
    }
};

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

static bool readVertexWeights(const BlenderObject& object, const BlenderObject& mesh,
                              const BlenderArmature& armature, h::DynamicAttributeSet& vertices) {
    auto deform = deformVertices(mesh, vertices.size());
    if (deform.size() == 0)
        return false;
    if (deform.size() != vertices.size())
        throw std::runtime_error("Blender deform vertex count differs from mesh vertex count");
    BlenderList names = mesh.hasAttr("vertex_group_names") ? mesh["vertex_group_names"] : object["defbase"];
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
    bool vertexStage = false;
    bool needTangents = false;

    MaterialReader(TechniqueCache& teqCache, TextureReader& texReader)
        : teqCache(teqCache), texReader(texReader) {}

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
            else if (auto* pin = dynamic_cast<f::Input<g::Vec3>*>(input))
                *pin = g::Vec3(color.x, color.y, color.z);
            else if (auto* pin = dynamic_cast<f::Input<g::Vec4>*>(input))
                *pin = color;
        } else if (socket.isType("bNodeSocketValueVector")) {
            if (auto* pin = dynamic_cast<f::Input<g::Vec2>*>(input)) *pin = value.asVec2();
            else if (auto* pin = dynamic_cast<f::Input<g::Vec3>*>(input)) *pin = value.asVec3();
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
                g::Vec3(0.2126f, 0.7152f, 0.0722f) : g::Vec3(1.0f / 3.0f);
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
        auto* source = output.color.source();
        auto* surface = source ? dynamic_cast<f::PhysicallyBasedMaterial*>(source->node()) : nullptr;
        if (!surface || (!surface->alpha.source() && surface->alpha.defaultValue() >= 1.0f)) return;

        constexpr int deferred = 0; // MA_SURFACE_METHOD_DEFERRED (Dithered in Blender)
        constexpr int clip = 3; // MA_BM_CLIP
        constexpr int hashed = 4; // MA_BM_HASHED
        const auto renderMethod = material["surface_render_method"];
        if (!renderMethod.isNull() && int(renderMethod) != deferred) return;
        const auto blendMethod = material["blend_method"];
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
        auto* color = sg.add<f::FragmentColor>();
        addSource(node, "Surface", &color->color);
        readCoverage(*color, material);
        const auto displacement = node.inputLinks.find("Displacement");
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
            auto* add = sg.add<f::TypedBinaryOperation<g::Vec3>>(f::BinaryOperator::add);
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
        addTarget(node, "BSDF", &pbr->color);
        addSource(node, "Base Color", &pbr->baseColor);
        addSource(node, "Metallic", &pbr->metallic);
        addSource(node, "Roughness", &pbr->roughness);
        addSource(node, "IOR", &pbr->IOR);
        addSource(node, "Alpha", &pbr->alpha);
        addSource(node, "Normal", &pbr->normal, false);
    }

    void readTex(const Node& node) {
        if (node.id.isNull()) return;
        auto* tex = sg.add<f::TextureSample>(vertexStage);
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
        needTangents = true;
        auto* bump = sg.add<f::BumpMap>();
        bump->tangent = worldTangent();
        addTarget(node, "Normal", &bump->bumpedNormal);
        addSource(node, "Height", &bump->height);
        addSource(node, "Normal", &bump->normal, false);
        addSource(node, "Strength", &bump->strength);
        addSource(node, "Distance", &bump->distance);
    }

    void readNormalMap(const Node& node) {
        needTangents = true;
        auto* normal = sg.add<f::NormalMap>();
        normal->tangent = worldTangent();
        addTarget(node, "Normal", &normal->mappedNormal);
        addSource(node, "Color", &normal->rgb);
        addSource(node, "Normal", &normal->normal, false);
        addSource(node, "Strength", &normal->strength);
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
        tangent->xyzw = sg.vertexAttr<g::Vec4>("tangent", true);
        return tangent;
    }

    f::OutputRef<g::Vec3> tangentDirection(f::Vec4Split& tangent) {
        auto* xyz = sg.add<f::MakeVec3>();
        xyz->x = &tangent.x;
        xyz->y = &tangent.y;
        xyz->z = &tangent.z;
        return &xyz->xyz;
    }

    f::OutputRef<g::Vec3> worldTangent() {
        return sg.transformCoordinate(tangentDirection(*readTangent()), f::VectorSpace::Object,
                                      f::VectorSpace::World, f::VectorTransform::Vector);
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

        auto normal = sg.vertexAttr<g::Vec3>("normal", true);
        if (node.space == worldSpace)
            normal = sg.transformCoordinate(normal, f::VectorSpace::Object, f::VectorSpace::World,
                                            f::VectorTransform::Covector);
        auto* unit = sg.add<f::TypedIntrinsic<g::Vec3, 1>>(f::Intrinsic::normalize);
        unit->arguments[0] = normal;
        // Blender Normal links provide a world-space normal.
        if (node.inputLinks.contains("Normal")) {
            auto* linked = sg.add<f::TypedIntrinsic<g::Vec3, 1>>(f::Intrinsic::normalize);
            linked->arguments[0] = node.space == worldSpace ? normal :
                sg.transformCoordinate(normal, f::VectorSpace::Object, f::VectorSpace::World,
                                       f::VectorTransform::Covector);
            addSource(node, "Normal", &linked->arguments[0], false);
            if (node.space == worldSpace) {
                unit->arguments[0] = &linked->result;
            } else {
                unit->arguments[0] = sg.transformCoordinate(f::OutputRef<g::Vec3>(&linked->result),
                    f::VectorSpace::World, f::VectorSpace::Object, f::VectorTransform::Covector);
            }
        }
        auto* scale = sg.add<f::MakeVec3>();
        scale->x = scale->y = scale->z = &amount->out;
        auto offset = f::OutputRef<g::Vec3>(&unit->result) * f::OutputRef<g::Vec3>(&scale->xyz);
        storeDisplacement(node, offset);
    }

    void readVectorDisplacement(const Node& node) {
        auto* midlevel = sg.add<f::MakeVec3>();
        auto* scale = sg.add<f::MakeVec3>();
        scale->x = scale->y = scale->z = 1.0f;
        for (auto* pin : {&midlevel->x, &midlevel->y, &midlevel->z}) addSource(node, "Midlevel", pin);
        for (auto* pin : {&scale->x, &scale->y, &scale->z}) addSource(node, "Scale", pin);
        auto* difference = sg.add<f::TypedBinaryOperation<g::Vec3>>(f::BinaryOperator::subtract);
        difference->in2 = &midlevel->xyz;
        addSource(node, "Vector", &difference->in1);
        auto offset = f::OutputRef<g::Vec3>(&difference->out) * f::OutputRef<g::Vec3>(&scale->xyz);
        if (node.space == tangentSpace) {
            needTangents = true;
            auto* xyz = sg.add<f::Vec3Split>();
            xyz->xyz = offset;
            auto normal = sg.intrinsic<g::Vec3>(f::Intrinsic::normalize, sg.vertexAttr<g::Vec3>("normal", true));
            auto* frame = readTangent();
            auto tangent = sg.intrinsic<g::Vec3>(f::Intrinsic::normalize, tangentDirection(*frame));
            auto bitangent = sg.intrinsic<g::Vec3>(f::Intrinsic::cross, normal, tangent);
            auto* signedZ = sg.add<f::TypedBinaryOperation<float>>(f::BinaryOperator::multiply);
            signedZ->in1 = &xyz->z;
            signedZ->in2 = &frame->w;
            auto splat = [&](f::Output<float>* value) {
                auto* result = sg.add<f::MakeVec3>();
                result->x = result->y = result->z = value;
                return f::OutputRef<g::Vec3>(&result->xyz);
            };
            offset = tangent * splat(&xyz->x) + normal * splat(&xyz->y) + bitangent * splat(&signedZ->out);
        }
        storeDisplacement(node, offset);
    }

    void storeDisplacement(const Node& node, f::OutputRef<g::Vec3> offset) {
        if (node.space == worldSpace)
            offset = sg.transformCoordinate(offset, f::VectorSpace::World, f::VectorSpace::Object,
                                            f::VectorTransform::Vector);
        addTarget(node, "Displacement", offset);
    }

    void readNode(const Node& node) {
        if (!outputs[vertexStage].try_emplace(&node).second) return;
        const auto& name = node.idname;
        if (name == "ShaderNodeTexImage") readTex(node);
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
        else hf_dbg("blender", "Unsupported shader node: {0}", name);
    }

    s::Material* readMaterial(const BlenderObject& material) {
        const auto nodeTree = material.obj("nodetree");
        if (nodeTree.isNull()) throw std::logic_error("Blender material has no shader node tree");
        const NodeTree tree(nodeTree);
        if (tree.materialOutput) readOutput(*tree.materialOutput, material);

        if (needTangents) vertexParams.emplace_back(h::glType<g::Vec4>(), "tangent");
        if (!texBindings.empty()) vertexParams.emplace_back(f::VertexParameter::texCoord());
        try {
            auto* technique = teqCache.get(sg, vertexParams, config);
            auto* result = technique->createMaterial();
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

static void addBlenderTangents(g::PolygonMesh& mesh, const std::vector<g::Vec3>& normals) {
    using h::linalg::cross;
    using h::linalg::dot;
    std::vector<g::Vec3> tangents(normals.size());
    std::vector<g::Vec3> bitangents(normals.size());
    if (mesh.corners.hasProperty("texcoord")) {
        const auto uv = mesh.corners.property<g::Vec2>("texcoord");
        const auto vertices = mesh.c2v();
        const auto positions = mesh.positions();
        const auto [triangles, polygons] = mesh.triangulate();
        for (const auto& face : triangles) {
            const auto e1 = positions[vertices[face.i1]] - positions[vertices[face.i0]];
            const auto e2 = positions[vertices[face.i2]] - positions[vertices[face.i0]];
            const auto uv1 = uv[face.i1] - uv[face.i0];
            const auto uv2 = uv[face.i2] - uv[face.i0];
            const float determinant = uv1.x * uv2.y - uv1.y * uv2.x;
            if (std::abs(determinant) < 1e-12f) continue;
            const auto tangent = (e1 * uv2.y - e2 * uv1.y) / determinant;
            // The imported V coordinate is flipped relative to Blender's tangent space.
            const auto bitangent = (e2 * uv1.x - e1 * uv2.x) / -determinant;
            for (const auto corner : {face.i0, face.i1, face.i2}) {
                tangents[corner] += tangent;
                bitangents[corner] += bitangent;
            }
        }
    }
    std::vector<g::Vec4> frames(normals.size());
    for (size_t i = 0; i < normals.size(); ++i) {
        const auto& normal = normals[i];
        const auto tangent = tangents[i] - normal * dot(tangents[i], normal);
        const auto axis = std::abs(normal.z) < 0.9f ? g::Vec3(0, 0, 1) : g::Vec3(0, 1, 0);
        const auto direction = (tangent.norm() > 1e-10f ? tangent : cross(axis, normal)).normalized();
        const float sign = dot(cross(normal, direction), bitangents[i]) < 0 ? -1.0f : 1.0f;
        frames[i] = g::Vec4(direction, sign);
    }
    mesh.corners.addProperty("tangent", frames);
}

struct SceneReader {
    s::Scene* scene;
    TechniqueCache teqCache;
    TextureReader texReader;
    std::unordered_map<const void*, s::Apply*> gobjects;
    std::vector<BlenderObject> objects;
    std::unordered_map<const void*, glm::mat4> worldTransforms;
    std::unordered_map<const void*, BlenderArmature> armatures;
    std::unordered_map<const void*, s::Material*> materials;
    s::Apply* curObject;
    s::Material* curMat;
    std::vector<s::Material*> obMats;
    const char* matbits;

    SceneReader(s::Scene* scene, s::resource_resolver_t resolver)
        : scene(scene), teqCache(scene), texReader(scene, std::move(resolver)) {}

    s::Material* readMaterial(const BlenderObject& data) {
        if (data.isNull()) return nullptr;
        auto it = materials.find(data.objPtr());
        if (it != materials.end()) return it->second;
        MaterialReader rdr(teqCache, texReader);
        auto mat = rdr.readMaterial(data);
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

    std::shared_ptr<s::Skin> readSkin(const BlenderObject& object, const BlenderObject& mesh,
                                      h::DynamicAttributeSet& vertices) {
        const auto target = findArmature(object);
        if (target.isNull())
            return {};
        auto [entry, inserted] = armatures.try_emplace(target.objPtr());
        auto& armature = entry->second;
        if (inserted)
            armature.readBones(target.obj("data")["bonebase"], -1, glm::mat4(1));
        if (!readVertexWeights(object, mesh, armature, vertices))
            return {};

        const auto meshWorld = worldTransform(object);
        const auto armatureWorld = worldTransform(target);
        // Bind from mesh space into each bone's rest space. Posing produces
        // scene-space joints, so skinning must bring the result back to the mesh.
        const auto meshToArmature = glm::inverse(armatureWorld) * meshWorld;
        auto skin = std::make_shared<s::Skin>();
        skin->sceneToMesh = copyMatrix(glm::inverse(meshWorld));
        skin->joints = armature.joints;
        for (size_t i = 0; i < skin->joints.size(); ++i) {
            auto& joint = skin->joints[i];
            if (joint.parent == -1)
                joint.parentTransform = copyMatrix(armatureWorld);
            joint.inverseBind = copyMatrix(armature.inverseRest[i] * meshToArmature);
        }
        return skin;
    }

    void readMesh(s::Apply* owner, const BlenderObject& object, const BlenderObject& data) {
        auto matarr = data.array("mat");
        std::vector<s::Material*> mats;
        mats.resize(matarr.size());
        bool needTangents = false;
        for (int i = 0; i < matarr.size(); ++ i) {
            auto matdef = matarr.objectAt(i);
            if (i < obMats.size() && (matdef.isNull() || (matbits && matbits[i])))
                mats[i] = obMats[i];
            else if (!matdef.isNull())
                mats[i] = readMaterial(matdef);
            if (mats[i] != nullptr)
                for (auto& vi : mats[i]->technique()->vertexInputs)
                    if (vi.name == "tangent") needTangents = true;
        }
        if (mats.size() > 0 && mats[0] != nullptr)
            owner->set(mats[0]);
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
            for (int i = 0; i < layers.size(); ++i) {
                const auto layer = layers[i];
                if (int(layer["type"]) == 49) { // CD_PROP_FLOAT2
                    uvName = layer["name"].str();
                    break;
                }
            }
        }
        if (!uvName.empty()) {
            if (uvName != "texcoord") meshData.corners.renameProperty(uvName, "texcoord");
            auto uv = meshData.corners.property<g::Vec2>("texcoord");
            for (auto& coordinate : uv) coordinate.y = 1 - coordinate.y;
        }
        auto skin = readSkin(object, data, meshData.vertices);
        auto polymesh = std::make_unique<g::PolygonMesh>(meshData);
        auto normals = polymesh->calculateCornerNormals();
        polymesh->corners.addProperty("normal", normals);
        if (needTangents) addBlenderTangents(*polymesh, normals);
        hf_dbg("blender", "loaded mesh {0}:{1} with {2} polygons", owner->name,
               data.obj("id")["name"].str().substr(2), totpoly);
        if (skin) {
            auto* skinnedMesh = scene->add<s::Apply>();
            skinnedMesh->setSkin(std::move(skin));
            owner->then(skinnedMesh);
            owner = skinnedMesh;
        }
        owner->then(scene->add<s::Mesh>(std::move(polymesh)));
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
            std::vector<g::Vec3> tangentData;
            auto& nd = normalData;
            // cheap hack until I implement MikkTSpace in the geometry lib
            for (int i = 0; i < totvert; ++i) {
                auto N = g::Vec3(nd[3 * i + 0], nd[3 * i + 1], nd[3 * i + 2]);
                auto T = hotfish::linalg::cross(N, g::Vec3(0, 0, 1)).normalized();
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
            auto uv_data = sumo.corners.property<g::Vec2>(name).data();
            std::vector<g::Vec2> uvs;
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

    void readObject(const BlenderObject& gobj) {
        const auto ob = gobj.obj("ob");
        if (ob.isNull() || gobjects.contains(ob.objPtr()))
            return;
        auto* apply = scene->add<s::Apply>(ob.obj("id")["name"].str().substr(2));
        gobjects.emplace(ob.objPtr(), apply);
        objects.push_back(ob);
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
            node->set(transform);
            if (parent == gobjects.end())
                root->add(node);
            else
                parent->second->then(node);
        }
        return root;
    }
};

namespace hotfish {
namespace scene {
SceneNode* Scene::loadBlender(std::string_view filename) {
    auto path = std::filesystem::path(filename);
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open Blender file: " + path.string());
    auto resolver = ResourceCollection::fileResolver(path.parent_path().string());
    return loadBlender(file, std::move(resolver));
}

HOTFISH_PUBLIC SceneNode* Scene::loadBlender(std::istream& stream, resource_resolver_t resolver) {
    auto reader = SceneReader(this, resolver);
    return reader.readFile(stream);
}

}
}
