// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/ray.hpp>
#include <hotfish/geometry.hpp>
#include <bit>
#include <cstring>
#include <map>
#include <numeric>
#include <sstream>
#include <unordered_map>

extern "C" uint8_t shaders_ray_glsl_data[];
extern "C" unsigned shaders_ray_glsl_size;

namespace hotfish {
using namespace linalg;
namespace {

Vec3f xyz(Vec4f p) { return {p.x, p.y, p.z}; }

void checkPoint(Vec3f p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
        throw std::invalid_argument("ray geometry requires finite coordinates");
}

// Octahedral unit normals fit in the spare word of each triangle vertex.
// Signed 16-bit components never use -32768, leaving a sentinel for flat shading.
constexpr uint32_t noNormal = 0x80008000u;

uint32_t packNormal(Vec3f n) {
    const auto scale = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    if (!(scale > 0) || !std::isfinite(scale)) return noNormal;
    n = n / scale;
    const auto encode = [](float x) { return uint16_t(std::lround(32767.f * x)); };
    const float x = n.z < 0 ? std::copysign(1.f - std::abs(n.y), n.x) : n.x;
    const float y = n.z < 0 ? std::copysign(1.f - std::abs(n.x), n.y) : n.y;
    return encode(x) | (uint32_t(encode(y)) << 16);
}

Mat3f inverseLinear(const Mat4f& m) {
    for (int i = 0; i < 4; ++i) checkPoint(xyz(m[i]));
    Mat3f inv;
    if (m[0].w != 0 || m[1].w != 0 || m[2].w != 0 || m[3].w != 1 ||
        !inverse(Mat3f(xyz(m[0]), xyz(m[1]), xyz(m[2])), inv))
        throw std::invalid_argument("ray instances require invertible affine transforms");
    for (int i = 0; i < 3; ++i) checkPoint(inv[i]);
    return inv;
}

// The shader reads a single std430 uvec4 array. Word zero contains the
// TLAS address or the software tree range. Five words per instance follow.
using Word = std::array<uint32_t, 4>;
Word pack(Vec3f v, uint32_t w = 0) {
    return {std::bit_cast<uint32_t>(v.x), std::bit_cast<uint32_t>(v.y), std::bit_cast<uint32_t>(v.z), w};
}
struct Bounds {
    Vec3f lo{std::numeric_limits<float>::max()}, hi{std::numeric_limits<float>::lowest()};
    void include(Vec3f p) {
        for (int i = 0; i < 3; ++i) {
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    }
    Bounds transformed(const Mat4f& m) const {
        Bounds result;
        for (int c = 0; c < 8; ++c) {
            auto p = xyz(m * Vec4f(c & 1 ? hi.x : lo.x, c & 2 ? hi.y : lo.y, c & 4 ? hi.z : lo.z, 1));
            checkPoint(p);
            result.include(p);
        }
        return result;
    }
};

// Preorder BVH with an escape index per node. No per-ray traversal stack
// or shader recursion, even for very large meshes.
size_t treeWords(size_t count) { return count ? 2 * (2 * count - 1) : 0; }

void writeTree(std::vector<Word>& data, size_t cursor, const std::vector<Bounds>& boxes) {
    std::vector<uint32_t> order(boxes.size());
    std::iota(order.begin(), order.end(), 0u);
    auto emit = [&](auto&& self, std::span<uint32_t> ids) -> void {
        Bounds bounds;
        for (auto i : ids) {
            bounds.include(boxes[i].lo);
            bounds.include(boxes[i].hi);
        }
        auto root = cursor;
        data[cursor++] = pack(bounds.lo);
        data[cursor++] = pack(bounds.hi, ids.size() == 1 ? ids.front() + 1 : 0);
        if (ids.size() > 1) {
            auto width = bounds.hi - bounds.lo;
            int axis = width.x > width.y ? 0 : 1;
            if (width.z > width[axis]) axis = 2;
            auto center = [&](uint32_t i) { return boxes[i].lo[axis] + boxes[i].hi[axis]; };
            const auto split = ids.size() / 2;
            std::nth_element(ids.begin(), ids.begin() + split, ids.end(),
                             [&](auto a, auto b) { return center(a) < center(b); });
            self(self, ids.first(split));
            self(self, ids.subspan(split));
        }
        data[root][3] = uint32_t(cursor);
    };
    if (!order.empty()) emit(emit, order);
}

struct RayApi {
    IVulkanDevice& gpu;
    PFN_vkCreateAccelerationStructureKHR create;
    PFN_vkDestroyAccelerationStructureKHR destroy;
    PFN_vkGetAccelerationStructureBuildSizesKHR sizes;
    PFN_vkGetAccelerationStructureDeviceAddressKHR address;
    PFN_vkCmdBuildAccelerationStructuresKHR build;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR limits{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};

    explicit RayApi(IVulkanDevice& device) : gpu(device) {
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(gpu.vkDevice, name));
            if (!fn) throw std::runtime_error(std::string("missing Vulkan function ") + name);
        };
        load(create, "vkCreateAccelerationStructureKHR");
        load(destroy, "vkDestroyAccelerationStructureKHR");
        load(sizes, "vkGetAccelerationStructureBuildSizesKHR");
        load(address, "vkGetAccelerationStructureDeviceAddressKHR");
        load(build, "vkCmdBuildAccelerationStructuresKHR");
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
        vkGetPhysicalDeviceProperties2(gpu.vkPhysicalDevice(), &properties);
    }
};

struct AddressBuffer {
    VmaAllocator allocator;
    VkBuffer buffer{};
    VmaAllocation allocation{};
    VkDeviceAddress address{};
    AddressBuffer(IVulkanDevice& device, VkDeviceSize bytes, VkBufferUsageFlags usage, const void* data = nullptr)
        : allocator(device.allocMgr()->allocator) {
        VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
            .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO;
        if (data) alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        guard_config("allocating ray data", vmaCreateBuffer(allocator, &info, &alloc, &buffer, &allocation, nullptr));
        if (data) {
            void* mapped = nullptr;
            auto result = vmaMapMemory(allocator, allocation, &mapped);
            if (result == VK_SUCCESS) {
                std::memcpy(mapped, data, bytes);
                result = vmaFlushAllocation(allocator, allocation, 0, bytes);
                vmaUnmapMemory(allocator, allocation);
            }
            if (result != VK_SUCCESS) {
                vmaDestroyBuffer(allocator, buffer, allocation);
                guard_config("uploading ray data", result);
            }
        }
        VkBufferDeviceAddressInfo query{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer};
        address = vkGetBufferDeviceAddress(device.vkDevice, &query);
    }
    AddressBuffer(const AddressBuffer&) = delete;
    ~AddressBuffer() { vmaDestroyBuffer(allocator, buffer, allocation); }
};

struct Acceleration {
    RayApi& api;
    std::unique_ptr<AddressBuffer> storage;
    VkAccelerationStructureKHR handle{};
    explicit Acceleration(RayApi& api) : api(api) {}
    ~Acceleration() { if (handle) api.destroy(api.gpu.vkDevice, handle, nullptr); }

    VkDeviceAddress build(VkAccelerationStructureGeometryKHR geometry, uint32_t count) {
        auto& gpu = api.gpu;
        bool top = geometry.geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR;
        if (count > (top ? api.limits.maxInstanceCount : api.limits.maxPrimitiveCount))
            throw std::invalid_argument("ray geometry exceeds device limits");
        VkAccelerationStructureBuildGeometryInfoKHR info{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = top ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, .geometryCount = 1, .pGeometries = &geometry};
        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        api.sizes(gpu.vkDevice, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &sizes);
        storage = std::make_unique<AddressBuffer>(gpu, sizes.accelerationStructureSize,
                                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
        VkAccelerationStructureCreateInfoKHR create{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
            .buffer = storage->buffer, .size = sizes.accelerationStructureSize, .type = info.type};
        guard_config("creating acceleration structure", api.create(gpu.vkDevice, &create, nullptr, &handle));
        const auto mask = VkDeviceAddress(api.limits.minAccelerationStructureScratchOffsetAlignment - 1);
        AddressBuffer scratch(gpu, sizes.buildScratchSize + mask + 1, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        info.scratchData.deviceAddress = (scratch.address + mask) & ~mask;
        info.dstAccelerationStructure = handle;
        VkAccelerationStructureBuildRangeInfoKHR range{.primitiveCount = count};
        const auto* ranges = &range;
        auto command = gpu.allocMgr()->beginOnceCommands();
        api.build(command, 1, &info, &ranges);
        VkMemoryBarrier barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR};
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        gpu.allocMgr()->endOnceCommands(command);
        VkAccelerationStructureDeviceAddressInfoKHR query{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = handle};
        return api.address(gpu.vkDevice, &query);
    }
};

// Keep acceleration storage alive through the scene buffer's normal frame
// and submission dependencies, including when its resource group closes.
struct RayStorage final : IResourceOwner {
    std::unique_ptr<RayApi> api;
    std::vector<std::unique_ptr<Acceleration>> meshes;
    std::unique_ptr<Acceleration> top;
    ~RayStorage() override { IResourceOwner::dispose(); }
    void dispose(bool) override { top.reset(); meshes.clear(); }
};

struct Instance {
    std::shared_ptr<RayGeometry> geometry;
    Mat4f transform;
    uint32_t material;
    uint8_t mask;
};
struct MeshData {
    Bounds bounds;
    uint32_t base, kind, root, end;
    uint64_t revision;
    VkDeviceAddress address{};
};

} // namespace

struct RayScene::Impl {
    ResourceGroup& resources;
    std::weak_ptr<RayStorage> storage;
    std::vector<Instance> instances;
    std::unordered_map<const RayGeometry*, MeshData> meshes;
    Buffer* buffer = nullptr;
    std::string functions;

    auto lock() const {
        auto gpu = storage.lock();
        if (!gpu) throw std::logic_error("ray scene resource group has been released");
        gpu->activeGroup();
        return gpu;
    }
};

RayGeometry::RayGeometry(const geom::TriangleMesh& mesh) { update(mesh); }

void RayGeometry::update(const geom::TriangleMesh& mesh) {
    if (!intersection.empty() || mesh.numTriangles() <= 0 || mesh.numTriangles() > 0x1000000 ||
        (!vertices.empty() && vertices.size() / 3 != size_t(mesh.numTriangles())))
        throw std::invalid_argument("expected a nonempty mesh with unchanged triangle count and 24-bit triangle IDs");
    std::vector<Vec3f> next;
    next.reserve(3 * mesh.numTriangles());
    const auto* normals = mesh.vertices.data<Vec3f>("normal");
    std::vector<uint32_t> packed;
    if (normals) packed.reserve(3 * mesh.numTriangles());
    for (int i = 0; i < mesh.numTriangles(); ++i)
        for (int k = 0; k < 3; ++k) {
            auto j = mesh.indices()[i][k];
            if (j < 0 || j >= mesh.numVertices()) throw std::invalid_argument("invalid ray mesh index");
            auto p = mesh.positions()[j];
            checkPoint(p);
            next.push_back(p);
            if (normals) packed.push_back(packNormal(normals[j]));
        }
    vertices.swap(next);
    packedNormals.swap(packed);
    ++revision;
}

std::shared_ptr<RayGeometry> RayGeometry::procedural(Vec3f lower, Vec3f upper, std::string body) {
    checkPoint(lower);
    checkPoint(upper);
    if (lower.x >= upper.x || lower.y >= upper.y || lower.z >= upper.z || body.empty())
        throw std::invalid_argument("expected ordered bounds and an intersection function body");
    auto result = std::shared_ptr<RayGeometry>(new RayGeometry);
    result->vertices = {lower, upper};
    result->intersection = std::move(body);
    return result;
}

std::shared_ptr<RayGeometry> RayGeometry::sphere(Vec3f center, float radius) {
    if (!(radius > 0)) throw std::invalid_argument("sphere radius must be positive");
    return procedural(center - Vec3f(radius), center + Vec3f(radius), R"(
        vec3 c = (lower + upper) * .5, v = o - c;
        float r = (upper.x - lower.x) * .5;
        // Measure the chord at closest approach to avoid cancellation
        // when the radius is small compared with the eye distance.
        float a = dot(d,d), middle = -dot(v,d)/a;
        vec3 closest = v + d*middle;
        float chord2 = r*r - dot(closest,closest);
        if (chord2 < 0.) return -1.;
        float halfChord = sqrt(chord2/a);
        float offset = middle-halfChord < tMin ? halfChord : -halfChord;
        float t = middle + offset;
        normal = closest + d*offset;
        return t;
    )");
}

std::shared_ptr<RayGeometry> RayGeometry::box(Vec3f lower, Vec3f upper) {
    return procedural(lower, upper, R"(
        vec2 span = hfSlab(o, d, lower, upper);
        float t = span.x >= tMin ? span.x : span.y;
        vec3 v = (2.*(o + d*t) - (lower + upper)) / (upper - lower);
        vec3 a = abs(v);
        int axis = a.x > a.y ? 0 : 1;
        if (a.z > a[axis]) axis = 2;
        normal = vec3(0.);
        normal[axis] = sign(v[axis]);
        return t;
    )");
}

RayScene::RayScene(ResourceGroup& resources, bool software) : impl(new Impl{resources}) {
    auto& group = dynamic_cast<IResourceGroup&>(resources);
    auto storage = std::make_unique<RayStorage>();
    if (!software && group.device->features.rayQuery && group.device->supportsCompute())
        storage->api = std::make_unique<RayApi>(*group.device);
    impl->storage = std::static_pointer_cast<RayStorage>(group.own(std::move(storage))->shared_from_this());
}

RayScene::~RayScene() = default;

uint32_t RayScene::addInstance(std::shared_ptr<RayGeometry> geometry, Mat4f transform, uint32_t material, uint8_t mask) {
    if (impl->buffer) throw std::logic_error("add all instances before building the ray scene");
    if (!geometry || material > 0xffffff || impl->instances.size() >= 0x1000000)
        throw std::invalid_argument("expected ray geometry and 24-bit instance and material IDs");
    inverseLinear(transform);
    impl->instances.push_back({std::move(geometry), transform, material, mask});
    return uint32_t(impl->instances.size() - 1);
}

void RayScene::setTransform(uint32_t instance, Mat4f transform) {
    inverseLinear(transform);
    impl->instances.at(instance).transform = transform;
}

bool RayScene::native() const { return bool(impl->lock()->api); }

Buffer& RayScene::buffer() const {
    impl->lock();
    if (!impl->buffer) throw std::logic_error("build the ray scene before using it");
    return *impl->buffer;
}

void RayScene::build() {
    auto storage = impl->lock();
    auto& gpu = *storage->activeGroup()->device;
    gpu.requireNoActiveFrame();
    auto* api = storage->api.get();
    // Keep the instance records and top-level tree in a contiguous prefix.
    // Moving instances then needs only a prefix upload and a new TLAS.
    const bool reuse = impl->buffer && std::ranges::all_of(impl->meshes, [](const auto& item) {
        return item.first->revision == item.second.revision;
    });
    std::vector<std::unique_ptr<Acceleration>> structures;
    std::unique_ptr<Acceleration> top;
    std::unordered_map<const RayGeometry*, MeshData> updated;
    auto& meshes = reuse ? impl->meshes : updated;
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    std::vector<Bounds> bounds;
    const auto root = 1 + 5 * impl->instances.size();
    std::vector<Word> data(root + (api ? 0 : treeWords(impl->instances.size())));
    std::map<std::string, uint32_t> functions;

    // One BLAS per distinct mesh. The shader also needs triangle positions
    // for geometric normals and bounds for procedural intersections.
    auto prepare = [&](const RayGeometry& shape) {
        MeshData mesh{};
        mesh.base = uint32_t(data.size());
        mesh.revision = shape.revision;
        const bool triangles = shape.intersection.empty();
        if (!triangles)
            mesh.kind = functions.try_emplace(shape.intersection, uint32_t(functions.size()+1)).first->second;
        std::vector<Bounds> primitives;
        if (!api && triangles) primitives.resize(shape.vertices.size()/3);
        for (size_t k = 0; k < shape.vertices.size(); ++k) {
            auto p = shape.vertices[k];
            mesh.bounds.include(p);
            data.push_back(pack(p, shape.packedNormals.empty() ? noNormal : shape.packedNormals[k]));
            if (!primitives.empty()) primitives[k/3].include(p);
        }
        if (!api) {
            mesh.root = uint32_t(data.size());
            data.resize(data.size() + treeWords(primitives.size()));
            writeTree(data, mesh.root, primitives);
            mesh.end = uint32_t(data.size());
        } else {
            auto lo = mesh.bounds.lo, hi = mesh.bounds.hi;
            VkAabbPositionsKHR box{lo.x,lo.y,lo.z,hi.x,hi.y,hi.z};
            AddressBuffer input(gpu, triangles ? sizeof(Word)*shape.vertices.size() : sizeof(box),
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                triangles ? static_cast<const void*>(&data[mesh.base]) : &box);
            VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
            if (triangles) {
                geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                geometry.geometry.triangles = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                    .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexData = {.deviceAddress = input.address},
                    .vertexStride = sizeof(Word), .maxVertex = uint32_t(shape.vertices.size()-1),
                    .indexType = VK_INDEX_TYPE_NONE_KHR};
            } else {
                geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
                geometry.geometry.aabbs = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                    .data = {.deviceAddress = input.address}, .stride = sizeof(box)};
            }
            structures.push_back(std::make_unique<Acceleration>(*api));
            mesh.address = structures.back()->build(geometry, triangles ? uint32_t(shape.vertices.size()/3) : 1u);
        }
        return mesh;
    };
    for (uint32_t i = 0; i < impl->instances.size(); ++i) {
        const auto& instance = impl->instances[i];
        auto [it, first] = meshes.try_emplace(instance.geometry.get());
        if (first) it->second = prepare(*instance.geometry);
        const auto& mesh = it->second;
        const auto& m = instance.transform;
        auto inv = inverseLinear(m);
        auto offset = -(inv * xyz(m[3]));
        checkPoint(offset);
        const auto start = 1 + i*5;
        for (int r = 0; r < 3; ++r)
            data[start+r] = pack({inv[0][r], inv[1][r], inv[2][r]}, std::bit_cast<uint32_t>(offset[r]));
        data[start+3] = {mesh.base, mesh.kind, instance.material, instance.mask};
        data[start+4] = {mesh.root, mesh.end, uint32_t(det(inv) < 0), 0};
        if (api) {
            VkAccelerationStructureInstanceKHR item{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 4; ++c)
                    item.transform.matrix[r][c] = m[c][r];
            item.instanceCustomIndex = i;
            item.mask = instance.mask;
            item.accelerationStructureReference = mesh.address;
            instances.push_back(item);
        } else {
            bounds.push_back(mesh.bounds.transformed(m));
        }
    }

    if (api && !instances.empty()) {
        AddressBuffer input(gpu, instances.size()*sizeof(instances.front()),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, instances.data());
        VkAccelerationStructureGeometryKHR geometry{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
            .geometry = {.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                                       .data = {.deviceAddress = input.address}}}};
        top = std::make_unique<Acceleration>(*api);
        auto address = top->build(geometry, uint32_t(instances.size()));
        data[0] = {uint32_t(address), uint32_t(address >> 32), 0, 0};
    } else {
        data[0][2] = uint32_t(root);
        writeTree(data, root, bounds);
        data[0][3] = uint32_t(root + treeWords(bounds.size()));
    }

    std::ostringstream source;
    for (const auto& [body, id] : functions)
        source << "case " << id << "u: {\n" << body << "\n}\n";
    auto bytes = data.size() * sizeof(Word);
    if (bytes > gpu.vkDeviceProperties()->limits.maxStorageBufferRange)
        throw std::length_error("ray scene exceeds storage buffer range");
    if (!impl->buffer) {
        impl->buffer = impl->resources.allocateBuffer(bytes, BufferUsageFlag::Storage | BufferUsageFlag::Writable);
        dynamic_cast<IBuffer*>(impl->buffer)->dependOn(storage);
    } else {
        // The same binding may be referenced by an earlier submission.
        impl->resources.ownerDevice()->waitIdle();
    }
    impl->buffer->setData(0, reinterpret_cast<const char*>(data.data()), bytes);
    storage->top = std::move(top);
    if (!reuse) {
        storage->meshes.swap(structures);
        impl->meshes.swap(updated);
        impl->functions = source.str();
    }
}

std::string RayScene::glsl(uint32_t set, uint32_t binding) const {
    buffer();
    std::ostringstream source;
    if (native()) source << "#extension GL_EXT_ray_query : require\n#define HF_RAY_QUERY\n";
    source << "layout(std430, set=" << set << ", binding=" << binding
           << ") readonly buffer HfRayScene { uvec4 hfData[]; };\n";
    std::string code(reinterpret_cast<const char*>(shaders_ray_glsl_data), shaders_ray_glsl_size);
    const std::string marker = "// HF_INTERSECTIONS";
    code.replace(code.find(marker), marker.size(), impl->functions);
    return source.str() + code + "\n";
}
} // namespace hotfish
