#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#include <hotfish/shadergraph.hpp>
#include <hotfish/geometry.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iomanip>

#include "debug.hpp"

namespace h = hotfish;
namespace s = hotfish::scene;
namespace g = hotfish::geom;
namespace f = hotfish::shader;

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

static std::array<const char*, 16> primitiveTypenames = {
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

class BlenderObject {
   public:
    class FieldValue {
       public:
        std::string str() const {
            if (m_field == nullptr)
                return std::string();
            if (m_field->indirection > 0) {
                if (m_field->type->primitiveType == bdChar) {
                    if (m_data == nullptr)
                        return std::string();
                    return std::string(reinterpret_cast<const char*>(m_data));
                }
                return std::string("*") + m_field->type->name + "=" + ptrToHex(m_data);
            }
            if (m_field->shape.size() == 1 && m_field->type->primitiveType == bdChar)
                return std::string(reinterpret_cast<const char*>(m_data));
            if (m_field->shape.size() > 0) return arrayStr(m_field, m_data);
            if (m_field->type->primitiveType > 0)
                return primitiveStr(m_field->type, m_data);
            return std::string("<") + m_field->type->name + ">";
        }

        operator std::string() const { return str(); }
        operator BlenderObject();
        operator BlenderArray();
        operator BlenderList();
        operator int() const {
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
            if (m_field->indirection == 0) return nullptr;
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

    BlenderObject(const BlenderFile* file, const BlenderType* type, const char* baseData, int arraySize)
        : m_file(file), m_type(type), m_baseData(baseData), m_arraySize(arraySize) {}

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
        return typeName.compare(m_type->name) == 0;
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
    inline const char* rawData() const { return m_baseData; }

    static const BlenderObject Null;

   private:
    friend class BlenderFile;
    friend class BlenderArray;
    const BlenderFile* m_file;
    const BlenderType* m_type;
    const char* m_baseData;
    int m_arraySize;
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
        return BlenderObject(obj.m_file, field->type, obj.m_baseData + index * field->type->size, 1);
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

struct Header {
    char magic[7];
    char pointerSize;
    char byteOrder;
    char version[3];
};

struct TypedPtr {
    const BlenderType* type;
    int arraySize;
    char* data;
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
        Header header;
        stream.read(reinterpret_cast<char*>(&header), sizeof(Header));
        if (stream.gcount() < sizeof(Header) || std::strncmp(header.magic, "BLENDER", 7) != 0)
            throw std::runtime_error("Not a valid Blender file");
        endianSwap = is_big_endian() != (header.byteOrder == 'V');
        ptr32bit = (header.pointerSize == '_');
        if (ptr32bit)
            ptr32Map.push_back(nullptr);
        //descr = std::make_unique<std::ofstream>("bmap.xml");
        //*descr << "<blender>";
        readBlocks(stream);
        if (globBlock == blocks.end())
            throw std::runtime_error("No globals block in Blender file");
        if (sdnaBlock == blocks.end())
            throw std::runtime_error("No type information in Blender file");
        readTypes();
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
            return BlenderObject(this, asField->type, typed->data, arraySize);
        }
        return BlenderObject(this, typed->type, typed->data, typed->arraySize);
    }

   private:
    using blkit = std::list<Block>::iterator;
    bool endianSwap;
    bool ptr32bit;
    std::list<Block> blocks;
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
            return *reinterpret_cast<const T*>(data);
        }
    }

    void readBlocks(std::istream& stream) {
        globBlock = blocks.end();
        sdnaBlock = blocks.end();
        char scratch[4];
        while (!stream.eof()) {
            auto it = blocks.emplace(blocks.end());
            Block& blk = *it;
            stream.read(blk.code, 4);
            if (descr) { *descr << "<block code='" << blk.code[0] << blk.code[1]; if(blk.code[2]) *descr << blk.code[2] << blk.code[3]; }
            if (code_is(blk.code, "ENDB")) {
                if (descr) *descr << "'/>" << std::endl;
                return;
            }
            read_binary(stream, blk.size);
            if (ptr32bit) {
                uint32_t addressShort;
                read_binary(stream, addressShort);
                if (endianSwap)
                    swapEndian(addressShort);
                blk.address = addressShort;
            } else {
                read_binary(stream, blk.address);
                if (endianSwap)
                    swapEndian(blk.address);
            }
            read_binary(stream, blk.type);
            read_binary(stream, blk.count);
            if (endianSwap) {
                swapEndian(blk.size);
                swapEndian(blk.type);
                swapEndian(blk.count);
            }
            if (descr) {
                *descr << "' size='" << blk.size;
                *descr << "' address='" << std::hex << blk.address << std::dec;
                *descr << "' type='" << blk.type << "' count='" << blk.count << "'/>" << std::endl;
            }
            if (code_is(blk.code, "DNA1"))
                sdnaBlock = it;
            if (code_is(blk.code, "GLOB"))
                globBlock = it;
            if (blk.code[2] == 0 && blk.code[3] == 0)
                idBlocks.push_back(it);
            blk.data.resize(blk.size);
            stream.read(blk.data.data(), blk.size);
            //if ((blk.size & 3) != 0)
            //    stream.read(scratch, 4 - (blk.size & 3));
            blk.decoded.type = nullptr;
            blk.decoded.arraySize = blk.count;
            blk.decoded.data = blk.data.data();
        }
    }

    const char* parseDecl(const std::string& decl, BlenderField* field) {
        if (decl[decl.size() - 1] == ')') {
            // function pointer
            field->indirection = 1;
            return decl.data();
        }
        while (field->indirection < decl.size() &&
               decl[field->indirection] == '*')
            ++field->indirection;
        int r = decl.size() - 1;
        while (r >= 0 && decl[r] == ']') {
            int l;
            for (l = r - 1; l >= 0 && decl[l] != '['; --l);
            int s = 0;
            for (int i = l + 1; i < r; ++ i)
                s = s * 10 + decl[i] - '0';
            field->shape.insert(field->shape.begin(), s);
            r = l - 1;
        }
        if (field->indirection > 0 || field->shape.size() > 0) {
            memberNames.push_back(decl.substr(field->indirection, r - field->indirection + 1));
            return memberNames.back().data();
        }
        return decl.data();
    }

    int fieldSize(BlenderField* field) {
        int size = field->type->size;
        if (field->indirection > 0)
            size = ptr32bit ? 4 : 8;
        for (int i = 0; i < field->shape.size(); ++ i)
            size *= field->shape[i];
        return size;
    }

    void readTypes() {
        Block& block = *sdnaBlock;
        char* ptr = block.data.data() + 8;
        uint32_t namesLen = fetch<uint32_t>(ptr);
        ptr += 4;
        int count = 0;
        names.resize(namesLen);
        for (int i = 0; i < namesLen; ++ i) {
            names[i] = std::string(ptr);
            count += names[i].size() + 1;
            ptr += names[i].size() + 1;
        }
        if ((count & 3) != 0) ptr += 4 - (count & 3);
        count = count & (~3);
        if (!code_is(ptr, "TYPE"))
            throw new std::runtime_error("unexpected data in Blender SDNA record");
        ptr += 4;
        uint32_t typesLen = fetch<uint32_t>(ptr);
        ptr += 4;
        typeNames.resize(typesLen);
        for (int i = 0; i < typesLen; ++i) {
            typeNames[i] = std::string(ptr);
            count += typeNames[i].size() + 1;
            ptr += typeNames[i].size() + 1;
            for (int j = 0; j < primitiveTypenames.size(); ++j)
                if (primitiveTypenames[j] == typeNames[i])
                    primitiveTypenames[j] = typeNames[i].data();
        }
        if ((count & 3) != 0) ptr += 4 - (count & 3);
        count = count & (~3);
        if (!code_is(ptr, "TLEN"))
            throw new std::runtime_error(
                "unexpected data in Blender SDNA record");
        ptr += 4;
        for (int i = 0; i < typesLen; ++ i) {
            auto typeLen = fetch<uint16_t>(ptr);
            types.emplace(typeNames[i].data(), BlenderType {
                .name = typeNames[i].data(),
                .size = typeLen
            });
            ptr += 2;
            count += 2;
        }
        if ((count & 3) != 0) ptr += 4 - (count & 3);
        count = count & (~3);
        if (!code_is(ptr, "STRC"))
            throw new std::runtime_error(
                "unexpected data in Blender SDNA record");
        ptr += 4;
        uint32_t structsLen = fetch<uint32_t>(ptr);
        ptr += 4;
        structTypes.resize(structsLen);
        for (int i = 0; i < structsLen; ++ i) {
            auto typeIdx = fetch<uint16_t>(ptr);
            structTypes[i] = typeIdx;
            const char* typeName = typeNames[typeIdx].data();
            auto nFields = fetch<uint16_t>(ptr+2);
            BlenderType& typeDecl = types[typeName];
            ptr += 4;
            typeDecl.fields.resize(nFields);
            for (int j = 0; j < nFields; ++ j) {
                auto fieldTypeIdx = fetch<uint16_t>(ptr);
                const char* fieldTypeName = typeNames[fieldTypeIdx].data();
                auto fieldNameIdx = fetch<uint16_t>(ptr + 2);
                const std::string& decl = names[fieldNameIdx];
                BlenderField field {};
                field.decl = decl.data();
                field.type = &types[fieldTypeName];
                field.name = parseDecl(decl, &field);
                field.totalSize = fieldSize(&field);
                typeDecl.fields[j] = std::move(field);
                ptr += 4;
            }
        }
        for (auto it = types.begin(); it != types.end(); ++it) {
            for (int i = 0; i < primitiveTypenames.size(); ++i) {
                if (it->first == primitiveTypenames[i])
                    it->second.primitiveType = i;
            }
        }
    }

    BlenderObject decodeBlock(blkit blkIt, const BlenderField* refField = nullptr) {
        Block& blk = *blkIt;
        const BlenderType* type;
        if (blk.type == 0) {
            if (refField == nullptr)
                return BlenderObject::Null;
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
                return BlenderObject(this, refField->type, blk.data.data(), blk.count);
            } else {
                if (refField->indirection < 2 && refField->shape.size() > 0)
                    throw std::runtime_error("pointer to array not implemented");
                if (refField->indirection > 1) {
                    // field is pointer-to-pointer, so block represents a pointer
                    if (blk.size != (ptr32bit ? 4 : 8))
                        throw std::runtime_error("pointer indirection block of unexpected size");
                    if (blk.decoded.type == nullptr) {
                        // todo: should really provide dereferenced type
                        blk.decoded.type = refField->type;
                        char* data = blk.data.data();
                        decodeObjectPtr(data, nullptr);
                    }
                    return BlenderObject(this, refField->type, blk.data.data(), blk.count);
                }
                type = refField->type;
            }
        } else {
            type = &types[typeNames[structTypes[blk.type]].data()];
        }
        if (type->size != 0 && blk.size != type->size * blk.count)
            throw std::runtime_error("block size doesn't match type size");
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
                        decodeObjectPtr(data, field);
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
                        // std::cout << "field decode did not advanced by expected number of bytes: " << field->type->name << " " << field->name << std::endl;
                        // data = oldData;
                        // --i;
                    }
                }
            }
            if (descr) *descr << "</content>" << std::endl;
            if (blk.code[2] == 0 && blk.code[3] == 0)
                curLibElem.pop_back();
        }
        return BlenderObject(this, type, blk.data.data(), blk.count);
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
                    decodeObjectPtr(data, field);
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
        blkit it;
        // look for a local data block belonging to the current library element first
        if (curLibElem.size() > 0) {
            it = curLibElem.back();
            do {
                if (oldAddress >= it->address && oldAddress < it->address + it->size) {
                    if (it->decoded.type == nullptr)
                        decodeBlock(it, refField);
                    if (oldAddress == it->address)
                        return &it->decoded;
                    virtualBlocks.push_back(TypedPtr {
                        .type = refField->type,
                        .arraySize = product(refField->shape),
                        .data = it->data.data() + (oldAddress - it->address)
                    });
                    return &virtualBlocks.back();
                }
                ++it;
            } while (code_is(it->code, "DATA"));
        }
        // global search if we didn't find local data
        for (it = blocks.begin(); it != blocks.end(); ++it) {
            if (oldAddress >= it->address && oldAddress < it->address + it->size) {
                if (it->decoded.type == nullptr) decodeBlock(it, refField);
                if (oldAddress == it->address)
                    return &it->decoded;
                virtualBlocks.push_back(TypedPtr{
                    .type = refField->type,
                    .arraySize = product(refField->shape),
                    .data = it->data.data() + (oldAddress - it->address)
                });
                return &virtualBlocks.back();
            }
        }
        return nullptr;
    }

    TypedPtr* decodeObjectPtr(char*& data, const BlenderField* field) {
        int nelem = 1;
        if (field != nullptr) {
            for (int i = 0; i < field->shape.size(); ++i)
                nelem *= field->shape[i];
        }
        
        TypedPtr* ptr = nullptr;
        if (ptr32bit) {
            for (int i = 0; i < nelem; ++ i) {
                uint32_t addr32 = *reinterpret_cast<uint32_t*>(data);
                if (endianSwap)
                    swapEndian(addr32);
                *reinterpret_cast<uint32_t*>(data) = ptr32Map.size();
                if (descr) *descr << "<pointer addr='" << std::hex << addr32 << std::dec << "'/>";
                ptr = mapPointer(addr32, field);
                ptr32Map.push_back(ptr);
                data += 4;
            }
        } else {
            for (int i = 0; i < nelem; ++ i) {
                uint64_t* addr64 = reinterpret_cast<uint64_t*>(data);
                if (endianSwap)
                    swapEndian(*addr64);
                if (descr) *descr << "<pointer addr='" << std::hex << *addr64 << std::dec << "'/>";
                ptr = mapPointer(*addr64, field);
                *addr64 = reinterpret_cast<uint64_t>(ptr);
                data += 8;
            }
        }
        return ptr;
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
    return obj.m_file->objectFromFilePtr(obj.m_baseData + index * sizeof(void*));
}

BlenderObject::FieldValue::operator BlenderObject() {
    if (m_field == nullptr) return BlenderObject::Null;
    if (m_field->indirection == 0) {
        if (m_field->type->primitiveType > 0 && m_field->shape.size() == 0)
            throw std::bad_cast();
        // inline struct
        int arraySize = product(m_field->shape);
        return BlenderObject(m_object->m_file, m_field->type, m_data, arraySize);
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

static void printType(const BlenderObject& object) {
    std::cout << "TYPE " << object.type()->name << std::endl;
    for (auto [k, v] : object.attributes()) {
        std::cout << "  " << k << "=" << v.str() << std::endl;
    }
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
    std::unordered_map<std::string, NodeLink> outputLinks;
    std::unordered_map<std::string, BlenderObject> defaultValues;
    std::unordered_map<std::string, std::string> defaultAttrNames;
    BlenderObject id;
    BlenderObject storage;
};

struct NodeTree {
    std::list<Node> nodes;
    std::unordered_map<const void*, Node*> m;

    NodeTree(BlenderObject bNodeTree) {
        BlenderList ln = bNodeTree["nodes"];
        for (auto n : ln) {
            auto& node = nodes.emplace_back(Node {
                .idname = n["idname"].str(),
                .id = n.obj("id"),
                .storage = n.obj("storage")
            });
            auto ins = BlenderList(n["inputs"]);
            for (auto& i : ins) {
                auto name = i["name"].str();
                BlenderObject val = i["default_value"];
                auto dan = i["default_attribute_name"].str();
                node.defaultValues.emplace(name, val);
                node.defaultAttrNames.emplace(name, dan);
            }
            m.insert_or_assign(n.objPtr(), &nodes.back());
        }
        BlenderList ll = bNodeTree["links"];
        for (auto l : ll) {
            Node* fn = m[l.obj("fromnode").objPtr()];
            Node* tn = m[l.obj("tonode").objPtr()];
            auto fs = l.obj("fromsock")["name"].str();
            auto ts = l.obj("tosock")["name"].str();
            fn->outputLinks[fs] = NodeLink {
                .node = tn,
                .name = ts
            };
            tn->inputLinks[ts] = NodeLink {
                .node = fn,
                .name = fs
            };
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
        std::cout << tt << " " << name << std::endl;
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
    std::unordered_map<const void*, s::Texture*> textures;

    TextureReader(s::Scene* scene) : scene(scene) {
    }

    s::Texture* getTexture(const BlenderObject& ima, const BlenderObject& iuser) {
        const void* ptr = ima.objPtr();
        auto it = textures.find(ptr);
        if (it != textures.end()) return it->second;
        auto tex = readTexture(ima, iuser);
        textures.emplace(ptr, tex);
        return tex;
    }

    s::Texture* readTexture(const BlenderObject& ima,
                            const BlenderObject& iuser) {
        int source = ima["source"];
        BlenderList tiles = ima["tiles"];
        for (auto& t : tiles) {
            std::cout << t["name"].str() << std::endl;
        }
        BlenderList files = ima["packedfiles"];
        s::Texture* last = nullptr;
        auto pf = ima.obj("packedfile");
        if (!pf.isNull()) {
            const char* data = pf.obj("data").rawData();
            int size = pf["size"];
            int seek = pf["seek"];
            auto rid = scene->resources.add(data + seek, data + seek + size);
            hf_dbg("blender", "texture size {0} named {1}", size,
                   ima["name"].str());
            return scene->add<s::Texture>(rid);
        }
        for (auto& f : files) {
            const char* data = pf.obj("data").rawData();
            int size = f["size"];
            int seek = f["seek"];
            auto rid = scene->resources.add(data + seek, data + seek + size);
            std::cout << "  size = " << size << std::endl;
            last = scene->add<s::Texture>(rid);
        }
        if (last == nullptr) {
            throw std::logic_error("cannot find blender image resource");
        }
        return last;
    }
};

struct TechniqueCache {
    s::Scene* scene;
    std::unordered_map<uint64_t, s::Technique*> existing;
    TechniqueCache(s::Scene* scene) : scene(scene) {}

    s::Technique* get(const f::ShaderGraph& sg,
                      const f::VertexParameters& vertexParams,
                      const f::PipelineConfiguration& config) {
        auto def = sg.compile(vertexParams);
        auto h = def.hash();
        auto it = existing.find(h);
        if (it != existing.end()) return it->second;
        return existing.emplace(h, scene->add<s::Technique>(def, config)).first->second;
    }
};

struct TextureBinding {
    std::string slotName;
    s::Texture* texture;
};

struct MaterialReader {
    struct DeferredLink {
        Node* fromNode;
        Node* toNode;
        std::string fromPin;
        std::string toPin;
        f::AbstractInput* input;
        f::AbstractOutput* output;
    };
    f::ShaderGraph sg;
    s::Scene* scene;
    f::VertexParameters vertexParams;
    f::PipelineConfiguration config;
    TechniqueCache& teqCache;
    TextureReader& texReader;
    std::vector<DeferredLink> dls;
    std::vector<TextureBinding> texBindings;
    bool hasTexture = false;
    bool needTangents = false;

    MaterialReader(s::Scene* scene, TechniqueCache& teqCache,
                   TextureReader& texReader)
        : scene(scene),
          teqCache(teqCache),
          texReader(texReader),
          config(f::PipelineConfiguration::builtIn()),
          sg() {
        vertexParams.emplace_back(f::VertexParameter::position());
        vertexParams.emplace_back(f::VertexParameter::normal());
    }

    void setFloat(f::AbstractInput* in, const BlenderObject& obj) {
        auto fin = dynamic_cast<f::Input<float>*>(in);
        if (fin == nullptr)
            hf_dbg("blender", "\033[91mcan't assign float to {0}\033[0m", demangle(typeid(in).name()));
        else
            *fin = obj["value"].asFloat();
    }

    void setVector(f::AbstractInput* in, const BlenderObject& obj) {
        if (obj["value"].isNull()) return;
        auto v2 = dynamic_cast<f::Input<g::Vec2>*>(in);
        auto v3 = dynamic_cast<f::Input<g::Vec3>*>(in);
        auto v4 = dynamic_cast<f::Input<g::Vec4>*>(in);
        if (v2 != nullptr) *v2 = obj["value"].asVec2();
        else if (v3 != nullptr) *v3 = obj["value"].asVec3();
        else if (v4 != nullptr) *v4 = obj["value"].asVec4();
        else hf_dbg("blender", "\033[91mcan't assign vector to {0}\033[0m", demangle(typeid(in).name()));
    }

    void addSource(Node&n, std::string_view pin, f::AbstractInput* in) {
        auto pinStr = std::string(pin);
        auto it = n.inputLinks.find(pinStr);
        if (it == n.inputLinks.end()) {
            auto dit = n.defaultValues.find(pinStr);
            if (dit != n.defaultValues.end() && !dit->second.isNull()) {
                auto tn = std::string(dit->second.type()->name);
                if (tn == "bNodeSocketValueFloat") setFloat(in, dit->second);
                else if (tn == "bNodeSocketValueVector") setVector(in, dit->second);
                else hf_dbg("blender", "\033[91munrecognized pin type {0}\033[0m", tn);
            }
        } else {
            for (auto& dl : dls) {
                if (dl.toNode == &n && dl.fromNode == it->second.node && dl.toPin == pin && dl.fromPin == it->second.name) {
                    dl.input = in;
                    return;
                }
            }
            dls.emplace_back(
                it->second.node, &n,
                it->second.name, pinStr,
                in, nullptr
            );
        }
    }

    void addTarget(Node&n, std::string_view pin, f::AbstractOutput* out) {
        auto pinStr = std::string(pin);
        auto it = n.outputLinks.find(pinStr);
        if (it == n.outputLinks.end()) return;
        for (auto& dl : dls) {
            if (dl.fromNode == &n && dl.toNode == it->second.node &&
                dl.fromPin == pin && dl.toPin == it->second.name) {
                dl.output = out;
                return;
            }
        }
        dls.emplace_back(
            &n, it->second.node, 
            pinStr, it->second.name, 
            nullptr, out
        );
    }

    void readOutput(Node& n) {
        auto clr = sg.add<f::FragmentColor>();
        addSource(n, "Surface", &clr->color);
    }

    void readPbr(Node& n) {
        auto pbr = sg.add<f::PhysicallyBasedMaterial>();
        addTarget(n, "BSDF", &pbr->color);
        addSource(n, "Base Color", &pbr->baseColor);
        addSource(n, "Metallic", &pbr->metallic);
        addSource(n, "Roughness", &pbr->roughness);
        addSource(n, "IOR", &pbr->IOR);
        addSource(n, "Alpha", &pbr->alpha);
        addSource(n, "Normal", &pbr->normal);
    }

    void readTex(Node& n) {
        hasTexture = true;
        auto tex = sg.add<f::TextureSample>();
        auto spl = sg.split(&tex->rgba);
        auto rgb = sg.makeRGB(&spl->r, &spl->g, &spl->b);
        addTarget(n, "Color", rgb);
        addTarget(n, "Alpha", &spl->a);
        auto tn = texReader.getTexture(n.id, n.storage["iuser"]);
        std::string name = "tex_" + std::to_string(texBindings.size() + 1);
        tex->image = f::binding(name);
        config.parameters.add(hotfish::glType<int32_t>(), name);
        config.textureSlots.emplace_back(name);
        texBindings.emplace_back(name, tn);
    }

    void readBump(Node& n) {
        needTangents = true;
        auto bm = sg.add<f::BumpMap>();
        addTarget(n, "Normal", &bm->bumpedNormal);
        addSource(n, "Height", &bm->height);
        addSource(n, "Normal", &bm->normal);
        addSource(n, "Strength", &bm->strength);
        addSource(n, "Distance", &bm->distance);
    }

    void readNormalMap(Node& n) {
        needTangents = true;
        auto nm = sg.add<f::NormalMap>();
        addTarget(n, "Normal", &nm->mappedNormal);
        addSource(n, "Color", &nm->rgb);
        addSource(n, "Normal", &nm->normal);
        addSource(n, "Strength", &nm->strength);
    }

    void readMixRGB(Node& n) {
        auto m = sg.add<f::MixRGB>();
        addTarget(n, "Color", &m->rgb);
        addSource(n, "Color1", &m->rgb1);
        addSource(n, "Color2", &m->rgb2);
        addSource(n, "Fac", &m->factor);
    }

    void readObjectInfo(Node& n) { 
        //throw std::logic_error("not implemented"); 
    }

    void mapNodes(NodeTree& tree) {
        for (auto& n : tree.nodes) {
            std::string name = n.idname;
            if (name == "ShaderNodeOutputMaterial") readOutput(n);
            else if (name == "ShaderNodeBsdfPrincipled") readPbr(n);
            else if (name == "ShaderNodeTexImage") readTex(n);
            else if (name == "ShaderNodeBump") readBump(n);
            else if (name == "ShaderNodeMixRGB") readMixRGB(n);
            else if (name == "ShaderNodeNormalMap") readNormalMap(n);
            else if (name == "ShaderNodeObjectInfo") readObjectInfo(n);
            else hf_dbg("blender", "\033[91munrecognized node type {0}\033[0m", name);
        }
    }

    void linkNodes() {
        for (auto& dl : dls) {
            if (dl.input == nullptr || dl.output == nullptr)
                hf_dbg("blender", "\033[91munable to link between {0}:{1} and {2}:{3}",
                    dl.fromNode->idname, dl.fromPin, dl.toNode->idname, dl.toPin);
            else
                sg.link(dl.output, dl.input);
        }
    }

    s::Material* buildShader() {
        if (needTangents)
            vertexParams.emplace_back(f::VertexParameter::tangent());
        if (hasTexture)
            vertexParams.emplace_back(f::VertexParameter::texCoord());
        try {
            auto teq = teqCache.get(sg, vertexParams, config);
            auto mat = teq->createMaterial();
            for (auto& tb : texBindings)
                mat->bindTexture(tb.slotName, tb.texture);
            return mat;
        } catch (const f::ShaderDefinitionError& err) {
            hf_dbg("blender",
                   "\033[91mshader definition error:\033[0m\n{0}\n\n"
                   "-------------------------------------------\n\n{1}"
                   "-------------------------------------------\n\n{2}",
                   err.what(), err.dotGraph, err.compileError.code());
            return nullptr;
        }
    }

    s::Material* readMaterial(const BlenderObject& data) {
        auto nt = data.obj("nodetree");
        BlenderList nodes = nt["nodes"];
        if (!nt.isNull()) {
            auto tree = NodeTree(nt);
            mapNodes(tree);
            linkNodes();
            return buildShader();
        } else {
            throw std::logic_error("not implemented");
            // TODO: Blender basic materials (deprecated anyway)
        }
        // curMat->set(props);
        return nullptr;
    }
};

struct SceneReader {
    s::Scene* scene;
    s::resource_resolver_t resolver;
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
        : scene(scene), resolver(resolver), texReader(scene), teqCache(scene) { 
        if (resolver == nullptr)
            resolver = s::ResourceCollection::fileResolver();
    }

    s::Material* readMaterial(const BlenderObject& data) {
        std::cout << "material " << data.objPtr() << std::endl;
        if (data.isNull()) return nullptr;
        std::cout << "read material " << data["name"].str() << std::endl;
        auto it = materials.find(data.objPtr());
        if (it != materials.end()) return it->second;
        MaterialReader rdr(scene, teqCache, texReader);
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
        g::PolygonMeshData meshData;
        if (data.hasAttr("vdata"))
            meshData.vertices = getLayers(data["vdata"], totvert);
        else if (data.hasAttr("mvert"))
            copyMvert(data.array("mvert"), "position", meshData.vertices);
        else
            throw std::runtime_error("no vertex data in mesh");
        if (data.hasAttr("ldata")) {
            auto ld = getLayers(data["ldata"], totloop);
            if (!ld.hasProperty(".corner_vert"))
                throw std::runtime_error("no corner_vert in loop data");
            ld.renameProperty(".corner_vert", "vertex");
            if (ld.hasProperty(".corner_edge"))
                ld.renameProperty(".corner_edge", "edge");
            meshData.corners = ld;
        } else if (data.hasAttr("mloop")) {
            BlenderArray mloop = data.array("mloop");
            h::DynamicAttributeSet cornerData;
            cornerData.resize(totloop);
            int32_t* cornerVert =
                cornerData.addProperty<int32_t>("vertex").data();
            int32_t* cornerEdge =
                cornerData.addProperty<int32_t>("edge").data();
            for (int i = 0; i < totloop; ++i) {
                BlenderObject lp = mloop[i];
                cornerVert[i] = lp["v"];
                cornerEdge[i] = lp["e"];
            }
            meshData.corners = cornerData;
        } else {
            throw std::runtime_error("no loop data in mesh");
        }
        if (data.hasAttr("pdata"))
            meshData.polygons = getLayers(data["pdata"], totpoly);
        else
            meshData.polygons.resize(totpoly);
        if (data.hasAttr("edata"))
            meshData.edges = getLayers(data["edata"], totedge);
        if (data.hasAttr("poly_offset_indices")) {
            auto off = data.array("poly_offset_indices").asArray<int32_t>();
            meshData.loops.resize(totpoly);
            meshData.p2l_ofs.resize(totpoly + 1);
            for (int i = 0; i < totpoly + 1; ++i) meshData.p2l_ofs[i] = i;
            meshData.l2c_ofs.assign(off, off + totpoly + 1);
        } else {
            // compute offsets from totloop in mpoly
            BlenderArray mpoly = data.array("mpoly");
            meshData.loops.resize(totpoly);
            int offset = 0;
            for (int i = 0; i < totpoly; ++i) {
                BlenderObject poly = mpoly[i];
                meshData.p2l_ofs.push_back(i);
                meshData.l2c_ofs.push_back(offset);
                offset += poly["totloop"];
            }
            meshData.p2l_ofs.push_back(totpoly);
            meshData.l2c_ofs.push_back(offset);
        }
        // texture coordinates
        // TODO: secondary UV maps e.g. for normal mapping
        // A comment here - Blender's handling of wiring UV maps to shaders is
        // flaky, to put it politely, and largely works by accident.
        auto looplayers = data.obj("ldata").array("layers");
        for (int i = 0; i < looplayers.size(); ++i) {
            BlenderObject layer = looplayers[i];
            int type = layer["type"];
            if (type != 49) continue;
            auto name = layer["name"].str();
            meshData.corners.renameProperty(name, "texcoord");
            auto data = meshData.corners.property<g::Vec2>("texcoord");
            for (int i = 0; i < totloop; ++ i)
                data[i] = g::Vec2(data[i].x, 1 - data[i].y);
        }
        auto skin = readSkin(object, data, meshData.vertices);
        auto polymesh = std::make_unique<g::PolygonMesh>(meshData);
        // if (needTangents)...
        auto normals = polymesh->calculateCornerNormals();
        polymesh->corners.addProperty("normal", normals);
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
        std::cout << "read object " << apply->name << std::endl;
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
HOTFISH_PUBLIC SceneNode* Scene::loadBlender(std::istream& stream, resource_resolver_t resolver) {
    auto reader = SceneReader(this, resolver);
    return reader.readFile(stream);
}

}
}
