// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <list>
#include <sstream>

#define HOTFISH_SAUCE
#define VMA_IMPLEMENTATION
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 15
// GCC 15.2 at -O2 and -O3 leaves rows after the first uninitialized in
// stb's flat RGBE decode loop. See the 4x2 HDR probe in postprocessing.py.
#pragma GCC push_options
#pragma GCC optimize("no-expensive-optimizations")
#endif
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 15
#pragma GCC pop_options
#endif

#if !defined(NDEBUG) && defined(HOTFISH_TRACE)
static thread_local int hf__trace_indent = 0;

FunctionTracer::FunctionTracer(const char* name, const char* id) {
    m_name = name;
    m_id = id;
    std::cout << std::setfill(' ') << std::setw(2*hf__trace_indent + 1) << ' '
              << "->" << name << "[#" << id << ']' << std::endl;
    ++hf__trace_indent;
}

FunctionTracer::~FunctionTracer() {
    --hf__trace_indent;
    std::cout << std::setfill(' ') << std::setw(2*hf__trace_indent + 1) << ' '
              << "<-" << m_name << "[#" << m_id << ']' << std::endl;
}

void ldebug(const char* message) {
    std::cout << message << std::endl;
}

static thread_local std::map<void*, std::string> hf__trace_ids;

const char* hf__trace_getid(void* obj) {
    auto it = hf__trace_ids.find(obj);
    if (it != hf__trace_ids.end())
        return it->second.data();
    int id = std::size(hf__trace_ids);
    auto str = std::to_string(id);
    hf__trace_ids[obj] = str;
    return hf__trace_ids[obj].data();
}

#endif

IResourceOwner::~IResourceOwner() {
#if !defined(NDEBUG) && defined(HOTFISH_TRACE)
    assert(this->isDisposed && "object destructed without being disposed");
#endif
}

void IResourceOwner::dispose()  {
    if (this->isDisposed) return;
    this->isDisposed = true;
    auto childrenToDispose = std::move(children);
    auto parentsToDetach = std::move(parents);
    children.clear();
    parents.clear();
    for (auto child : childrenToDispose)
        child->dispose();
    this->dispose(true);
    for (auto parent : parentsToDetach)
        parent->detach(this);
}

void IResourceOwner::attach(IResourceOwner* child) {
    if (this->isDisposed)
        throw std::runtime_error("cannot attach to a disposed resource owner");
    std::lock_guard lock(childrenMutex);
    auto [it, inserted] = children.insert(child);
    try {
        child->parents.insert(this);
    } catch (...) {
        if (inserted)
            children.erase(it);
        throw;
    }
}

void IResourceOwner::detach(IResourceOwner* child) {
    std::lock_guard lock(childrenMutex);
    if (!child->isDisposed) child->parents.erase(this);
    if (!this->isDisposed)
        this->children.erase(child);
}

std::shared_ptr<ResourceGroupStorage> IResourceOwner::activeGroup() const {
    auto storage = group.lock();
    if (!storage || storage->closed)
        throw std::logic_error("resource group has been closed");
    return storage;
}

void IResourceOwner::dependOn(std::shared_ptr<IResourceOwner> resource) {
    // Keep referenced handles alive and record their groups once, even when a
    // descriptor set contains many textures from the same group.
    auto addGroup = [this](const auto& group) {
        auto sameOwner = [&](const auto& other) {
            return !group.owner_before(other) && !other.owner_before(group);
        };
        if (std::none_of(resourceGroups.begin(), resourceGroups.end(), sameOwner))
            resourceGroups.push_back(group);
    };
    addGroup(resource->group);
    for (const auto& dependency : resource->resourceGroups)
        addGroup(dependency);
    resourceDependencies.push_back(std::move(resource));
}

void IResourceGroup::closeResources() {
    auto closing = std::move(storage);
    if (!closing)
        return;
    closing->closed = true;
    closing->batch.reset();
    for (const auto& resource : closing->resources)
        resource->retire();
}

static int stb_read(void* user, char* data, int size) {
    std::istream* stream = reinterpret_cast<std::istream*>(user);
    stream->read(data, size);
    return stream->gcount();
}

static void stb_skip(void* user, int n) {
    std::istream* stream = reinterpret_cast<std::istream*>(user);
    stream->seekg(n, std::ios_base::cur);
}

static int stb_eof(void* user) {
    std::istream* stream = reinterpret_cast<std::istream*>(user);
    return stream->eof();
}

inline stbi_io_callbacks stb_stream(std::istream& stream) {
    void* user = reinterpret_cast<void*>(&stream);
    return stbi_io_callbacks {
        .read = &stb_read,
        .skip = &stb_skip,
        .eof = &stb_eof
    };
}

ImageReader::ImageReader(std::istream& stream) {
    auto stbs = stb_stream(stream);
    mipLevels = 1;
    arrayLayers = 1;
    format = VK_FORMAT_R8G8B8A8_SRGB;
    bytesPerPixel = STBI_rgb_alpha;
    pixels = reinterpret_cast<char*>(
        stbi_load_from_callbacks(&stbs, &stream, &width, &height, nullptr, STBI_rgb_alpha));
    if (!pixels)
        throw std::runtime_error("failed to decode image");
}

ImageReader::ImageReader(const char* data, size_t size) {
    mipLevels = 1;
    arrayLayers = 1;
    format = VK_FORMAT_R8G8B8A8_SRGB;
    bytesPerPixel = STBI_rgb_alpha;
    pixels = reinterpret_cast<char*>(
                stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(data), size,
                                      &width, &height, nullptr, STBI_rgb_alpha)
             );
    if (!pixels)
        throw std::runtime_error("failed to decode image");
}

ImageReader::~ImageReader() {
    stbi_image_free(const_cast<char*>(pixels));
}

namespace hotfish {

HOTFISH_PUBLIC Image* ResourceGroup::loadImageFromFile(std::string_view filename) {
    std::ifstream stream(filename.data(), std::ios::in | std::ios::binary);
    return loadImage(stream);
}

std::unique_ptr<std::istream> openFile(std::string_view path, std::string_view filename, std::ios_base::openmode mode) {
    std::filesystem::path dir(path);
    std::filesystem::path file(filename);
    auto fullpath = dir / file;
    return std::make_unique<std::ifstream>(fullpath, mode);
}

namespace scene {

HOTFISH_PUBLIC resource_resolver_t ResourceCollection::fileResolver(std::string_view path) {
    return [path = std::string(path)](std::string_view filename, ResourceResolveMode mode) {
        auto fmode = (mode == ResourceResolveMode::binary) ? (std::ios::in | std::ios::binary) : (std::ios::in);
        return openFile(path, filename, fmode);
    };
}

} // namespace scene

std::ostream* diagnostic_output = nullptr;

HOTFISH_PUBLIC void Diagnostics::enable(std::ostream& ostr = std::cerr) {
    diagnostic_output = &ostr;
}

HOTFISH_PUBLIC void Diagnostics::disable() {
    diagnostic_output = nullptr;
}

}  // namespace hotfish


static const char* vulkanErrorCodeFriendly(VkResult result) {
    switch (result) {
        case VK_NOT_READY: return "device not ready (VK_NOT_READY)";
        case VK_TIMEOUT: return "timed out (VK_TIMEOUT)";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "out of main memory (VK_ERROR_OUT_OF_HOST_MEMORY)";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "out of GPU memory (VK_ERROR_OUT_OF_DEVICE_MEMORY)";
        case VK_ERROR_INITIALIZATION_FAILED: return "initialization failed (VK_ERROR_INITIALIZATION_FAILED)";
        case VK_ERROR_DEVICE_LOST: return "device lost (VK_ERROR_DEVICE_LOST)";
        case VK_ERROR_MEMORY_MAP_FAILED: return "memory map failed (VK_ERROR_MEMORY_MAP_FAILED)";
        case VK_ERROR_LAYER_NOT_PRESENT: return "layer not present (VK_ERROR_LAYER_NOT_PRESENT)";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "extension not present (VK_ERROR_EXTENSION_NOT_PRESENT)";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "feature not present (VK_ERROR_FEATURE_NOT_PRESENT)";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "incompatible driver (VK_ERROR_INCOMPATIBLE_DRIVER)";
        case VK_ERROR_TOO_MANY_OBJECTS: return "too many objects (VK_ERROR_TOO_MANY_OBJECTS)";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "format not supported (VK_ERROR_FORMAT_NOT_SUPPORTED)";
        case VK_ERROR_FRAGMENTED_POOL: return "fragmented pool (VK_ERROR_FRAGMENTED_POOL)";
        case VK_ERROR_UNKNOWN: return "unknown (VK_ERROR_UNKNOWN)";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "out of pool memory (VK_ERROR_OUT_OF_POOL_MEMORY)";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "invalid external handle (VK_ERROR_INVALID_EXTERNAL_HANDLE)";
        case VK_ERROR_FRAGMENTATION: return "memory fragmentation (VK_ERROR_FRAGMENTATION)";
        case VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS: return "capture address is invalid (VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS)";
        case VK_PIPELINE_COMPILE_REQUIRED: return "pipeline must be compiled (VK_PIPELINE_COMPILE_REQUIRED)";
        case VK_ERROR_SURFACE_LOST_KHR: return "surface lost (VK_ERROR_SURFACE_LOST_KHR)";
        case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR: return "window is already in use (VK_ERROR_NATIVE_WINDOW_IN_USE_KHR)";
        case VK_SUBOPTIMAL_KHR: return "image format is suboptimal for display (VK_SUBOPTIMAL_KHR)";
        case VK_ERROR_OUT_OF_DATE_KHR: return "frame buffer is out of date (VK_ERROR_OUT_OF_DATE_KHR)";
        case VK_ERROR_INCOMPATIBLE_DISPLAY_KHR: return "display is incompatible with command (VK_ERROR_INCOMPATIBLE_DISPLAY_KHR)";
        case VK_ERROR_VALIDATION_FAILED_EXT: return "validation failed (VK_ERROR_VALIDATION_FAILED_EXT)";
        case VK_ERROR_INVALID_SHADER_NV: return "invalid shader (VK_ERROR_INVALID_SHADER_NV)";
        case VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR: return "unsupported use of image (VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR)";
        case VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT: return "full screen exclusive mode was lost (VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT)";
        default : return nullptr;
    }
}

HOTFISH_LOCAL std::string _formatExceptionMessage(const char* whileDoing,
                                                  VkResult result) {
    auto vulkanError = vulkanErrorCodeFriendly(result);
    std::ostringstream message;
    message << "While " << whileDoing;
    if (vulkanError == nullptr)
        message << ", Vulkan error code " << (int)result << " occurred.";
    else
        message << ", Vulkan error '" << vulkanError << "' occurred.";
    return message.str();
}

template <typename TIn, typename TOut, unsigned long scaleUp = 1, unsigned long scaleDown = 1>
static inline void ct(const char* src, size_t srcStride, char* dst,
               size_t dstStride, int count, int elementCount) {
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < elementCount; ++j) {
            auto x = reinterpret_cast<const TIn*>(src)[j];
            const auto scaled = static_cast<decltype(scaleUp * x)>(scaleUp) * x;
            const auto divisor = static_cast<decltype(TOut{} / scaleDown)>(scaleDown);
            reinterpret_cast<TOut*>(dst)[j] = TOut(scaled) / divisor;
        }
        src += srcStride;
        dst += dstStride;
    }
}

static inline void bad_convert(const char*, size_t, char*, size_t, int, int) {
    throw std::runtime_error("unsupported type conversion");
}

using namespace hotfish;
typedef void (*converter_fn)(const char*, size_t, char*, size_t, int, int);

using enum DType;

constexpr static std::array dtypeList = {
    float32, float64, int8, int16, int32, int64, uint8, uint16, uint32, uint64
};

static inline int dtypeIndex(DType dtype) {
    for (int i = 0; i < dtypeList.size(); ++ i)
        if (dtypeList[i] == dtype)
            return i;
    throw std::runtime_error("unsupported type conversion");
}

constexpr static converter_fn converters[10][10] = {
    { nullptr, &ct<float, double>, &ct<float, int8_t, 127>, &ct<float, int16_t, 32767>, &ct<float, int32_t, 2147483647>, &bad_convert, &ct<float, uint8_t, 255>, &ct<float, uint16_t, 65535>, &ct<float, uint32_t, 4294967295ul>, &bad_convert },
    { &ct<double, float>, nullptr, &ct<double, int8_t, 127>, &ct<double, int16_t, 32767>, &ct<double, int32_t, 2147483647>, &bad_convert, &ct<double, uint8_t, 255>, &ct<double, uint16_t, 65535>, &ct<double, uint32_t, 4294967295ul>, &bad_convert },
    { &ct<int8_t,  float,1,127>, &ct<int8_t,  double,1,127>, &ct<int8_t,  int8_t>, &ct<int8_t,  int16_t>, &ct<int8_t,  int32_t>, &ct<int8_t,  int64_t>, &ct<int8_t,  uint8_t>, &ct<int8_t,  uint16_t>, &ct<int8_t,  uint32_t>, &ct<int8_t,  uint64_t> },
    { &ct<int16_t, float,1,32767>, &ct<int16_t, double,1,32767>, &ct<int16_t, int8_t>, &ct<int16_t, int16_t>, &ct<int16_t, int32_t>, &ct<int16_t, int64_t>, &ct<int16_t, uint8_t>, &ct<int16_t, uint16_t>, &ct<int16_t, uint32_t>, &ct<int16_t, uint64_t> },
    { &ct<int32_t, float,1,2147483647>, &ct<int32_t, double,1,2147483647>, &ct<int32_t, int8_t>, &ct<int32_t, int16_t>, &ct<int32_t, int32_t>, &ct<int32_t, int64_t>, &ct<int32_t, uint8_t>, &ct<int32_t, uint16_t>, &ct<int32_t, uint32_t>, &ct<int32_t, uint64_t> },
    { &bad_convert, &bad_convert, &ct<int64_t, int8_t>, &ct<int64_t, int16_t>, &ct<int64_t, int32_t>, &ct<int64_t, int64_t>, &ct<int64_t, uint8_t>, &ct<int64_t, uint16_t>, &ct<int64_t, uint32_t>, &ct<int64_t, uint64_t> },
    { &ct<uint8_t,  float,1,255>, &ct<uint8_t,  double,1,255>, &ct<uint8_t, int8_t>, &ct<uint8_t,  int16_t>, &ct<uint8_t,  int32_t>, &ct<uint8_t,  int64_t>, &ct<uint8_t,  uint8_t>, &ct<uint8_t,  uint16_t>, &ct<uint8_t,  uint32_t>, &ct<uint8_t,  uint64_t> },
    { &ct<uint16_t, float,1,65535>, &ct<uint16_t, double,1,65535>, &ct<uint16_t, int8_t>, &ct<uint16_t, int16_t>, &ct<uint16_t, int32_t>, &ct<uint16_t, int64_t>, &ct<uint16_t, uint8_t>, &ct<uint16_t, uint16_t>, &ct<uint16_t, uint32_t>, &ct<uint16_t, uint64_t> },
    { &ct<uint32_t, float,1,4294967295ul>, &ct<uint32_t, double,1,4294967295ul>, &ct<uint32_t, int8_t>, &ct<uint32_t, int16_t>, &ct<uint32_t, int32_t>, &ct<uint32_t, int64_t>, &ct<uint32_t, uint8_t>, &ct<uint32_t, uint16_t>, &ct<uint32_t, uint32_t>, &ct<uint32_t, uint64_t> },
    { &bad_convert, &bad_convert, &ct<uint64_t, int8_t>, &ct<uint64_t, int16_t>, &ct<uint64_t, int32_t>, &ct<uint64_t, int64_t>, &ct<uint64_t, uint8_t>, &ct<uint64_t, uint16_t>, &ct<uint64_t, uint32_t>, &ct<uint64_t, uint64_t> },
};

HOTFISH_LOCAL std::vector<char> repack(const char* src, size_t stride, size_t count,
                                       hotfish::DType srcType, size_t srcDim,
                                       hotfish::DType dstType, size_t dstDim) {
    size_t dstElemSize = dtype_size(dstType);
    size_t dstAttrSize = dstElemSize * dstDim;
    size_t outputSize = count * dstAttrSize;
    std::vector<char> bytes;
    if (srcType == dstType && srcDim == dstDim) {
        bytes.reserve(outputSize);
        for (int i = 0; i < count; ++i) {
            bytes.insert(bytes.end(), src,
                         src + dstAttrSize);
            src += stride;
        }
    } else {
        if (srcDim != dstDim)
            throw std::runtime_error("dimension conversion not implemented");
        bytes.resize(outputSize);
        int i = dtypeIndex(srcType);
        int j = dtypeIndex(dstType);
        auto convert = converters[i][j];
        convert(src, stride, bytes.data(), dstAttrSize, count, dstDim);
    }
    return std::move(bytes);
}
