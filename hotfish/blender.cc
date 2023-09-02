#define HOTFISH_SAUCE
#include "common.hpp"
#include <cstring>
#include <fstream>
#include <sstream>
#include <iomanip>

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
                return "null";
            if (m_field->indirection > 0) {
                if (m_field->type->primitiveType == bdChar) {
                    if (m_data == nullptr)
                        return "null";
                    return "\"" + std::string(reinterpret_cast<const char*>(m_data)) + "\"";
                }
                return std::string("*") + m_field->type->name + "=" + ptrToHex(m_data);
            }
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
        BlenderArray asArray(std::string_view type, int size);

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

    operator std::string () const {
        return str();
    }
    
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

    inline int size() const {
        return obj.m_arraySize;
    }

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

struct Block {
    char code[4];
    uint32_t size;
    uint64_t address;
    uint32_t type;
    uint32_t count;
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
        readBlocks(stream);
        if (globAddress < 0)
            throw std::runtime_error("No globals block in Blender file");
        if (sdnaAddress < 0)
            throw std::runtime_error("No type information in Blender file");
        readTypes();
        globals = decodeBlock(globAddress);
        decodeUnreferencedBlocks();
    }

    const BlenderType* getType(std::string_view typeName) const {
        for (int i = 0; i < typeNames.size(); ++ i)
            if (typeName == typeNames[i])
                return &types.find(typeNames[i].data())->second;
        return nullptr;
    }

    BlenderObject objectFromFilePtr(const char* ptrAddress, const BlenderField* asField = nullptr) const {
        uint64_t address;
        if (ptr32bit) {
            uint32_t addr32 = *reinterpret_cast<const uint32_t*>(ptrAddress);
            address = addr32;
        } else {
            address = *reinterpret_cast<const uint64_t*>(ptrAddress);
        }
        auto it = objects.find(address);
        if (it == objects.end())
            return BlenderObject::Null;
        if (asField != nullptr && asField->type != it->second.type()) {
            // TODO: some cast validation here
            int arraySize = 1;
            for (int i = 0; i < asField->shape.size(); ++ i)
                arraySize *= asField->shape[i];
            return BlenderObject(this, asField->type, it->second.m_baseData, arraySize);
        }
        return it->second;
    }

   private:
    bool endianSwap;
    bool ptr32bit;
    uint64_t sdnaAddress;
    uint64_t globAddress;
    std::vector<uint64_t> blockAddresses;
    std::map<uint64_t, Block> blocks;
    std::vector<std::string> names;
    std::vector<std::string> typeNames;
    std::vector<int> structTypes;
    std::list<std::string> memberNames;
    std::map<const char*, BlenderType> types;
    std::map<uint64_t, BlenderObject> objects;
    std::list<BlenderObject> aliasedObjects;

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
        globAddress = -1;
        sdnaAddress = -1;
        char scratch[4];
        while (!stream.eof()) {
            Block blk;
            stream.read(blk.code, 4);
            if (code_is(blk.code, "ENDB"))
                return;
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
            blockAddresses.push_back(blk.address);
            read_binary(stream, blk.type);
            read_binary(stream, blk.count);
            if (endianSwap) {
                swapEndian(blk.size);
                swapEndian(blk.type);
                swapEndian(blk.count);
            }
            if (code_is(blk.code, "DNA1"))
                sdnaAddress = blk.address;
            if (code_is(blk.code, "GLOB"))
                globAddress = blk.address;
            blk.data.resize(blk.size);
            stream.read(blk.data.data(), blk.size);
            if ((blk.size & 3) != 0)
                stream.read(scratch, 4 - (blk.size & 3));
            // if (blocks.find(blk.address) != blocks.end()) {
            //     std::cout << "Address " << blk.address << " duplicated" << std::endl;
            //     auto prev = blocks[blk.address];
            //     std::cout << "  code: " << prev.code[0] << prev.code[1] << prev.code[2] << prev.code[3] << std::endl;
            //     std::cout << "  type: " << prev.type << std::endl;
            //     std::cout << "Overlaps:" << std::endl;
            //     std::cout << "  code: " << blk.code[0] << blk.code[1] << blk.code[2] << blk.code[3] << std::endl;
            //     std::cout << "  type: " << blk.type << std::endl;
            // }
            blocks[blk.address] = std::move(blk);
        }
    }

    const char* parseDecl(const std::string& decl, BlenderField* field) {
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
        if (field->indirection > 0)
            return ptr32bit ? 4 : 8;
        int size = field->type->size;
        for (int i = 0; i < field->shape.size(); ++ i)
            size *= field->shape[i];
        return size;
    }

    void readTypes() {
        Block& block = blocks[sdnaAddress];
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
                name: typeNames[i].data(),
                size: typeLen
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

    BlenderObject decodeBlock(uint64_t blockAddress, const BlenderField* refField = nullptr) {
        auto cur = objects.find(blockAddress);
        if (cur != objects.end())
            return cur->second;
        auto blkIt = blocks.find(blockAddress);
        if (blkIt == blocks.end()) {
            for (auto x : blocks) {
                if (blockAddress > x.first && blockAddress < x.first + x.second.size) {
                    decodeBlock(x.first);
                    cur = objects.find(blockAddress);
                    if (cur != objects.end())
                        return cur->second;
                    char* data = x.second.data.data() + blockAddress - x.first;
                    auto [it, success] = objects.emplace(blockAddress, BlenderObject(this, refField->type, data, 1));
                    return it->second;
                }
            }
            // pointer to invalid memory, treat as null pointer
            auto [it, success] = objects.emplace(blockAddress, BlenderObject(this, refField->type, nullptr, 0));
            return it->second;
        }
        Block& blk = blkIt->second;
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
                auto [it, success] = objects.emplace(blockAddress, BlenderObject(this, refField->type, blk.data.data(), blk.count));
                return it->second;
            }
            // else
            type = refField->type;
        } else {
            type = &types[typeNames[structTypes[blk.type]].data()];
        }
        auto [it, success] = objects.emplace(blockAddress, BlenderObject(this, type, blk.data.data(), blk.count));
        char* data = blk.data.data();
        for (int instanceNumber = 0; instanceNumber < blk.count; ++ instanceNumber) {
            for (int i = 0; i < type->fields.size(); ++i) {
                const BlenderField* field = &type->fields[i];
                if (field->indirection > 0)  // pointer
                    decodeObjectPtr(data, field);
                else if (field->type->primitiveType == 0) // inline struct
                    decodeObjectInline(&blk, data, field);
                else if (field->shape.size() == 0) // simple value
                    decodePrimitive(data, field);
                else // array
                    decodeArray(data, field);
            }
        }
        return it->second;
    }

    void decodeObjectInline(Block* block, char*& data, const BlenderField* structField) {
        const BlenderType* type = structField->type;
        uint64_t subblockAddress = block->address + (data - block->data.data());
        BlenderObject* obj;
        auto [it, success] = objects.emplace(subblockAddress, BlenderObject(this, type, data, 1));
        if (!success) {
            // this happens when the first member is a struct
            aliasedObjects.push_back(BlenderObject(this, type, data, 1));
            obj = &aliasedObjects.back();
        } else {
            obj = &it->second;
        }
        for (int i = 0; i < type->fields.size(); ++i) {
            const BlenderField* field = &type->fields[i];
            if (field->indirection > 0)  // pointer
                decodeObjectPtr(data, field);
            else if (field->type->primitiveType == 0)  // inline struct
                decodeObjectInline(block, data, field);
            else if (field->shape.size() == 0)  // simple value
                decodePrimitive(data, field);
            else  // array
                decodeArray(data, field);
        }
    }

    void decodeObjectPtr(char*& data, const BlenderField* field) {
        uint64_t address;
        if (ptr32bit) {
            uint32_t addr32 = *reinterpret_cast<uint32_t*>(data);
            if (endianSwap) {
                swapEndian(addr32);
                *reinterpret_cast<uint32_t*>(data) = addr32;
            }
            data += 4;
            address = addr32;
        } else {
            address = *reinterpret_cast<uint64_t*>(data);
            if (endianSwap) {
                swapEndian(address);
                *reinterpret_cast<uint64_t*>(data) = address;
            }
            data += 8;
        }
        if (address != 0)
            decodeBlock(address, field);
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
            data += field->type->size;
        }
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

    void decodeUnreferencedBlocks() {
        for (auto address : blockAddresses) {
            if (objects.find(address) != objects.end())
                continue;
            auto obj = decodeBlock(address);
            if (!obj.isNull()) {
                rootObjects.push_back(std::move(obj));
            }
        }
    }
};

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

static BlenderArray getLayer(BlenderObject customData, const CustomDataType& type, int size) {
    BlenderArray layers = customData["layers"];
    for (int i = 0; i < layers.size(); ++ i) {
        BlenderObject layer = layers[i];
        if (layer["type"] == type.typeId)
            return layer["data"].asArray(type.typeName, size);
    }
    return BlenderArray::Null;
}

static hotfish::Mesh* readMesh(hotfish::Container* container, const BlenderObject& ob, const BlenderObject& data) {
    auto mesh = container->scene->add<hotfish::Mesh>();
    mesh->name = ob.obj("id")["name"].str().substr(3);
    std::cout << mesh->name << "| " << (int)ob["type"] << std::endl;
    int totvert = data["totvert"];
    int totedge = data["totedge"];
    int totpoly = data["totpoly"];
    int totloop = data["totloop"];
    //auto mvert = data.array("mvert");
    //auto medge = data.array("medge");
    //auto mpoly = data.array("mpoly");
    //auto mloop = data.array("mloop");
    auto mvert = getLayer(data["vdata"], CD_MVERT, totvert);
    auto mloop = getLayer(data["ldata"], CD_MLOOP, totloop);
    auto mpoly = getLayer(data["pdata"], CD_MPOLY, totpoly);
    std::vector<float> vertexData;
    vertexData.resize(3 * totvert);
    for (int i = 0, j=0; i < totvert; ++ i) {
        auto v = mvert[i];
        auto co = v.array("co");
        for (int k = 0; k < 3; ++ k)
            vertexData[j++] = co.floatAt({k});
    }
    mesh->vertexResource = mesh->scene->addResource(vertexData.begin(), vertexData.end());
    std::vector<int> polyData;
    polyData.reserve(3 * totpoly); // min 3 vertices per poly
    for (int i = 0; i < totpoly; ++ i) {
        auto p = mpoly[i];
        int loopidx = p["loopstart"];
        int ploop = p["totloop"];
        if (loopidx >= totloop) {
            std::cout << loopidx << "/" << totloop << std::endl;
            continue;
        }
        if (ploop > 3) {
            // just assume convex and build a fan for now!
            // we will replace this with proper PolyMesh support
            int j;
            for (j = 0; j < 3; ++j)
                polyData.push_back(mloop[cycle(loopidx+j, totloop)]["v"]);
            for (; j < ploop; ++j) {
                polyData.push_back(mloop[cycle(loopidx, totloop)]["v"]);
                polyData.push_back(mloop[cycle(loopidx + j - 1, totloop)]["v"]);
                polyData.push_back(mloop[cycle(loopidx + j, totloop)]["v"]);
            }
        } else {
            for (int j = 0; j < 3; ++ j)
                polyData.push_back(mloop[loopidx+j]["v"]);
        }
    }
    mesh->indexResource = mesh->scene->addResource(polyData.begin(), polyData.end());
    mesh->vertexAttributes.push_back(hotfish::VertexAttribute { 0, 0, 3, hotfish::float32 });
    return mesh;
}

static void matmul(float L[4][4], float R[4][4], float (&M)[4][4]) {
    M[0][0] = L[0][0]*R[0][0] + L[1][0]*R[0][1] + L[2][0]*R[0][2] + L[3][0]*R[0][3];
    M[0][1] = L[0][1]*R[0][0] + L[1][1]*R[0][1] + L[2][1]*R[0][2] + L[3][1]*R[0][3];
    M[0][2] = L[0][2]*R[0][0] + L[1][2]*R[0][1] + L[2][2]*R[0][2] + L[3][2]*R[0][3];
    M[0][3] = L[0][3]*R[0][0] + L[1][3]*R[0][1] + L[2][3]*R[0][2] + L[3][3]*R[0][3];
    M[1][0] = L[0][0]*R[1][0] + L[1][0]*R[1][1] + L[2][0]*R[1][2] + L[3][0]*R[1][3];
    M[1][1] = L[0][1]*R[1][0] + L[1][1]*R[1][1] + L[2][1]*R[1][2] + L[3][1]*R[1][3];
    M[1][2] = L[0][2]*R[1][0] + L[1][2]*R[1][1] + L[2][2]*R[1][2] + L[3][2]*R[1][3];
    M[1][3] = L[0][3]*R[1][0] + L[1][3]*R[1][1] + L[2][3]*R[1][2] + L[3][3]*R[1][3];
    M[2][0] = L[0][0]*R[2][0] + L[1][0]*R[2][1] + L[2][0]*R[2][2] + L[3][0]*R[2][3];
    M[2][1] = L[0][1]*R[2][0] + L[1][1]*R[2][1] + L[2][1]*R[2][2] + L[3][1]*R[2][3];
    M[2][2] = L[0][2]*R[2][0] + L[1][2]*R[2][1] + L[2][2]*R[2][2] + L[3][2]*R[2][3];
    M[2][3] = L[0][3]*R[2][0] + L[1][3]*R[2][1] + L[2][3]*R[2][2] + L[3][3]*R[2][3];
    M[3][0] = L[0][0]*R[3][0] + L[1][0]*R[3][1] + L[2][0]*R[3][2] + L[3][0]*R[3][3];
    M[3][1] = L[0][1]*R[3][0] + L[1][1]*R[3][1] + L[2][1]*R[3][2] + L[3][1]*R[3][3];
    M[3][2] = L[0][2]*R[3][0] + L[1][2]*R[3][1] + L[2][2]*R[3][2] + L[3][2]*R[3][3];
    M[3][3] = L[0][3]*R[3][0] + L[1][3]*R[3][1] + L[2][3]*R[3][2] + L[3][3]*R[3][3];
}

static void copyMatrix(float (&M)[4][4], const BlenderArray& array) {
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            M[i][j] = array.floatAt({i, j});
}

static void walkCollection(hotfish::Container* container, const BlenderObject& object) {
    BlenderObject collection = object["collection"];
    BlenderList objects = collection["gobject"];
    for (const BlenderObject& gobj : objects) {
        if (gobj.hasAttr("ob")) {
            BlenderObject ob = gobj["ob"];
            if (ob.hasAttr("data")) {
                auto apply = container->scene->add<hotfish::Apply>();
                container->add(apply);
                auto xf = container->scene->add<hotfish::Transform>();
                float obmat[4][4];
                float parentinv[4][4];
                copyMatrix(obmat, ob.array("obmat"));
                copyMatrix(parentinv, ob.array("parentinv"));
                float M[4][4];
                matmul(parentinv, obmat, M);
                xf->set(M);
                apply->state(xf);
                BlenderObject data = ob["data"];
                if (data.isType("Mesh"))
                    apply->then(readMesh(container, ob, data));
            }
        }
    }
    BlenderList children = collection["children"];
    for (const BlenderObject& child : children) {
        if (child.hasAttr("collection")) {
            auto cont = container->scene->add<hotfish::Container>();
            cont->name = child.obj("collection").obj("id")["name"].str().substr(3);
            container->add(cont);
            walkCollection(cont, child);
        }
    }
}

namespace hotfish {
DLL_PUBLIC SceneNode* Scene::loadBlender(std::istream& stream) {
    auto reader = std::make_unique<BlenderFile>(stream);
    BlenderObject view = reader->globals.obj("cur_view_layer");
    BlenderObject coll = view.obj("layer_collections");
    BlenderObject first = coll["first"];
    BlenderList collections = view["layer_collections"];
    Container* root = this->add<Container>();
    int count = 0;
    for (const BlenderObject& obj : collections) {
        auto cont = this->add<Container>();
        cont->name = obj.obj("collection").obj("id")["name"].str().substr(3);
        root->add(cont);
        walkCollection(cont, obj);
    }
    return root;
}

DLL_PUBLIC SceneNode* Scene::loadBlender(std::string_view filename) {
    std::ifstream stream(filename.data());
    return loadBlender(stream);
}
}