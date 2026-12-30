// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/linalg.hpp>
#include "common.hpp"

extern "C" {
extern uint8_t visibility_scan_comp_spv_data[], visibility_scatter_comp_spv_data[];
extern unsigned visibility_scan_comp_spv_size, visibility_scatter_comp_spv_size;
}

namespace hotfish {
namespace {

constexpr uint32_t blockSize = 128;
uint32_t blocks(uint32_t n) { return n ? 1 + (n - 1) / blockSize : 1; }

struct Scan {
    std::array<linalg::Vec4f, 6> planes;
    uint32_t count, base, boundsOffset, boundsStride;
    uint32_t elements, first;
    int32_t vertexOffset;
};
static_assert(offsetof(Scan, count) == 96 && sizeof(Scan) == 124);

struct Scatter {
    uint32_t count, offset, stride;
};

auto frustum(const linalg::Mat4f& matrix) {
    const auto x = matrix.row(0), y = matrix.row(1), z = matrix.row(2), w = matrix.row(3);
    // Vulkan clips X and Y to [-w,w], but Z to [0,w].
    std::array<linalg::Vec4f, 6> planes{w+x, w-x, w+y, w-y, z, w-z};
    for (auto& p : planes) {
        const double length = std::hypot(double(p.x), double(p.y), double(p.z));
        // An infinite far plane has a constant, nonnegative half-space.
        if (length > 0)
            p = {float(p.x / length), float(p.y / length), float(p.z / length), float(p.w / length)};
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || !std::isfinite(p.w))
            throw std::invalid_argument("visibility requires finite frustum planes");
    }
    return planes;
}

ComputeBinding whole(Buffer* buffer, ComputeAccess access) {
    return {{buffer, 0, buffer->size()}, access};
}

} // namespace

struct InstanceCuller::Impl {
    std::unique_ptr<ResourceGroup> group;
    ComputePipeline *scan, *scatter;
    Buffer *scratch, *records, *indices, *command;
    uint32_t capacity, stride;

    // A four-byte-aligned slice may begin between legal storage descriptor offsets.
    // Bind the aligned prefix and pass the remaining offset to the shader in words.
    uint32_t input(BufferRegion& region, uint64_t bytes) const {
        auto* buffer = dynamic_cast<IBuffer*>(region.buffer);
        if (!buffer || buffer->activeGroup()->device->publicDevice() != group->ownerDevice() ||
            !buffer->usage().has(BufferUsageFlag::Storage))
            throw std::invalid_argument("visibility requires storage buffers from the same device");
        if (buffer == records || buffer == indices || buffer == command)
            throw std::invalid_argument("visibility inputs cannot alias the culler's outputs");
        if (region.byteOffset % 4 || region.byteOffset > buffer->size() ||
            region.byteSize > buffer->size() - region.byteOffset || bytes > region.byteSize)
            throw std::invalid_argument("invalid visibility input range or alignment");
        const auto& limits = dynamic_cast<IVulkanDevice&>(*group->ownerDevice()).vkDeviceProperties()->limits;
        const auto prefix = region.byteOffset % limits.minStorageBufferOffsetAlignment;
        if (bytes + prefix > limits.maxStorageBufferRange)
            throw std::invalid_argument("visibility input exceeds the device storage range");
        region.byteOffset -= prefix;
        region.byteSize = size_t(bytes) + prefix;
        return uint32_t(prefix / 4);
    }

    void record(DrawContext& frame, const linalg::Mat4f& matrix, BufferRegion bounds, BufferRegion instances,
                DrawIndexedIndirectCommand draw, uint32_t boundsStride) const {
        if (frame.ownerDevice() != group->ownerDevice() || !frame.isActive())
            throw std::invalid_argument("visibility requires an active frame from the same device");
        if (draw.instanceCount > capacity || draw.firstInstance)
            throw std::invalid_argument("visibility requires instanceCount within capacity and zero firstInstance");
        if (boundsStride < 16 || boundsStride % 4)
            throw std::invalid_argument("bounds stride must be at least 16 bytes and a multiple of four");

        const auto n = draw.instanceCount;
        const auto dataOffset = input(instances, uint64_t(n) * stride);
        const auto sphereOffset = input(bounds, n ? uint64_t(n - 1) * boundsStride + 16 : 0);
        // Even an empty batch must replace the previous draw count. Bind a valid
        // descriptor for the unused input without reading any candidate data.
        if (!n) bounds = {records, 0, sizeof(float)};
        Scan push{frustum(matrix), n, 0, sphereOffset, boundsStride / 4,
                  draw.indexCount, draw.firstIndex, draw.vertexOffset};
        const std::array scanBindings{ComputeBinding{bounds, ComputeAccess::read},
                                      whole(scratch, ComputeAccess::readWrite), whole(command, ComputeAccess::write)};
        for (;;) {
            const auto groups = blocks(push.count);
            frame.dispatch({scan, scanBindings, std::as_bytes(std::span(&push, 1)), {groups, 1, 1}});
            if (groups == 1) break;
            push.base += push.count;
            push.count = groups;
        }
        if (!n) return;

        const Scatter copy{n, dataOffset, stride / 4};
        const std::array copyBindings{whole(scratch, ComputeAccess::read),
                                      ComputeBinding{instances, ComputeAccess::read},
                                      whole(records, ComputeAccess::write), whole(indices, ComputeAccess::write)};
        frame.dispatch({scatter, copyBindings, std::as_bytes(std::span(&copy, 1)), {blocks(n), 1, 1}});
    }
};

InstanceCuller::InstanceCuller(ResourceGroup& group, uint32_t capacity, uint32_t instanceStride, bool hostVisible)
    : impl(std::make_unique<Impl>()) {
    if (!capacity || !instanceStride || instanceStride % 4)
        throw std::invalid_argument("visibility requires positive capacity and a positive four-byte aligned stride");
    auto* device = dynamic_cast<IVulkanDevice*>(group.ownerDevice());
    if (!device) throw std::invalid_argument("visibility requires a Vulkan device");
    const auto& limits = device->vkDeviceProperties()->limits;
    uint64_t words = capacity;
    for (uint32_t level = capacity; level > blockSize; ) {
        level = blocks(level);
        words += level;
    }
    const uint64_t bytes = uint64_t(capacity) * instanceStride;
    if (blocks(capacity) > limits.maxComputeWorkGroupCount[0] || bytes > limits.maxStorageBufferRange ||
        words * 4 > limits.maxStorageBufferRange)
        throw std::invalid_argument("visibility capacity exceeds device limits");

    auto& state = *impl;
    state.capacity = capacity;
    state.stride = instanceStride;
    state.group = group.addResourceGroup();
    auto& resources = *state.group;
    state.scan = resources.addComputePipeline(Shader(visibility_scan_comp_spv_data, visibility_scan_comp_spv_size),
                                               3, sizeof(Scan));
    state.scatter = resources.addComputePipeline(Shader(visibility_scatter_comp_spv_data, visibility_scatter_comp_spv_size),
                                                  4, sizeof(Scatter));
    static_cast<IComputePipeline&>(*state.scan).profileLabel = "visibility scan";
    static_cast<IComputePipeline&>(*state.scatter).profileLabel = "visibility scatter";
    using F = BufferUsageFlag;
    const auto storage = F::Storage | F::Writable;
    const auto output = hostVisible ? storage | F::Shared : storage;
    state.scratch = resources.allocateBuffer(size_t(words * 4), storage);
    state.records = resources.allocateBuffer(size_t(bytes), output | F::Vertices);
    state.indices = resources.allocateBuffer(size_t(capacity) * 4, output | F::Vertices);
    state.command = resources.allocateBuffer(sizeof(DrawIndexedIndirectCommand), output | F::Indirect);
}

InstanceCuller::~InstanceCuller() = default;
Buffer& InstanceCuller::instances() const { return *impl->records; }
Buffer& InstanceCuller::sourceIndices() const { return *impl->indices; }
Buffer& InstanceCuller::arguments() const { return *impl->command; }

void InstanceCuller::record(DrawContext& frame, const linalg::Mat4f& matrix, BufferRegion bounds,
                            BufferRegion instances, DrawIndirectCommand draw, uint32_t boundsStride) {
    impl->record(frame, matrix, bounds, instances,
                 {draw.vertexCount, draw.instanceCount, draw.firstVertex, 0, draw.firstInstance}, boundsStride);
}

void InstanceCuller::recordIndexed(DrawContext& frame, const linalg::Mat4f& matrix, BufferRegion bounds,
                                   BufferRegion instances, DrawIndexedIndirectCommand draw, uint32_t boundsStride) {
    impl->record(frame, matrix, bounds, instances, draw, boundsStride);
}

} // namespace hotfish
