// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "upload.hpp"

#include <cstring>

UploadContext::UploadContext(IVulkanDevice& gpu, VmaAllocator allocator) : device(gpu), allocator(allocator) {
    const VkCommandPoolCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = gpu.vkGraphicsQueueFamily(),
    };
    guard_config("creating upload pool", vkCreateCommandPool(gpu.vkDevice, &info, nullptr, &pool));
    try {
        const VkCommandBufferAllocateInfo alloc{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        guard_config("allocating upload commands", vkAllocateCommandBuffers(gpu.vkDevice, &alloc, &commands));
        const VkFenceCreateInfo fenceInfo{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        guard_config("creating upload fence", vkCreateFence(gpu.vkDevice, &fenceInfo, nullptr, &fence));
    } catch (...) {
        vkDestroyCommandPool(gpu.vkDevice, pool, nullptr);
        throw;
    }
}

UploadContext::~UploadContext() {
    vkDestroyFence(device.vkDevice, fence, nullptr);
    vkDestroyCommandPool(device.vkDevice, pool, nullptr);
    if (staging) vmaDestroyBuffer(allocator, staging, allocation);
}

void UploadContext::clear() {
    targets.clear();
    tracker = {};
    external = false;
    used = 0;
    // Do not permanently cache a page sized for an unusually large texture.
    if (capacity > pageSize) {
        vmaDestroyBuffer(allocator, staging, allocation);
        staging = VK_NULL_HANDLE;
        capacity = 0;
    }
}

void UploadContext::begin(size_t bytes) {
    if (capacity < bytes) {
        if (staging) vmaDestroyBuffer(allocator, staging, allocation);
        staging = VK_NULL_HANDLE;
        capacity = 0;
        const VkBufferCreateInfo bufferInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = std::max(bytes, pageSize),
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        const VmaAllocationCreateInfo allocInfo{
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };
        VmaAllocationInfo info;
        guard_config("allocating upload staging memory",
                     vmaCreateBuffer(allocator, &bufferInfo, &allocInfo, &staging, &allocation, &info));
        capacity = bufferInfo.size;
        mapped = static_cast<char*>(info.pMappedData);
    }
    guard_config("resetting upload pool", vkResetCommandPool(device.vkDevice, pool, 0));
    guard_config("resetting upload fence", vkResetFences(device.vkDevice, 1, &fence));
    const VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    guard_config("beginning upload", vkBeginCommandBuffer(commands, &beginInfo));
}

UploadManager::UploadManager(IVulkanDevice& gpu, VmaAllocator allocator) : device(gpu), allocator(allocator) {
    const VkSemaphoreTypeCreateInfo type{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
    };
    const VkSemaphoreCreateInfo info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
    guard_config("creating upload timeline", vkCreateSemaphore(device.vkDevice, &info, nullptr, &timeline));
}

UploadManager::~UploadManager() {
    // Device teardown waits for both queues before releasing the allocation manager.
    contexts.clear();
    vkDestroySemaphore(device.vkDevice, timeline, nullptr);
}

UploadContext* UploadManager::acquire(size_t bytes) {
    UploadContext* page = nullptr;
    {
        std::lock_guard lock(mutex);
        for (auto& slot : contexts) {
            if (slot->leased) continue;
            if (!slot->pending || vkGetFenceStatus(device.vkDevice, slot->fence) == VK_SUCCESS) {
                page = slot.get();
                break;
            }
            if (!page && contexts.size() >= cachedPages) page = slot.get();
        }
        // Never wait for a recording owned by another loader. It may be nested
        // on this very thread. Only submitted work can cause back pressure.
        if (!page) page = contexts.emplace_back(std::make_unique<UploadContext>(device, allocator)).get();
        page->leased = true;
    }
    try {
        if (page->pending) {
            guard_config("waiting for a staging page",
                         vkWaitForFences(device.vkDevice, 1, &page->fence, VK_TRUE, UINT64_MAX));
            page->pending = false;
            page->clear();
        }
        page->begin(bytes);
        return page;
    } catch (...) {
        release(*page);
        throw;
    }
}

void UploadManager::release(UploadContext& page) {
    if (!page.pending) page.clear();
    std::lock_guard lock(mutex);
    page.leased = false;
}

// Acceleration builds borrow scratch buffers from their caller. Wait only for
// this build and keep its recording independent of the frame command pool.
void UploadManager::immediate(const std::function<void(VkCommandBuffer)>& record) {
    auto* page = acquire(0);
    try {
        record(page->commands);
        guard_config("ending acceleration build", vkEndCommandBuffer(page->commands));
        const VkSubmitInfo info{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &page->commands,
        };
        {
            std::lock_guard lock(device.queueMutex);
            guard_config("submitting acceleration build",
                         vkQueueSubmit(device.vkGraphicsQueue(), 1, &info, page->fence));
        }
        page->pending = true;
        guard_config("waiting for acceleration build",
                     vkWaitForFences(device.vkDevice, 1, &page->fence, VK_TRUE, UINT64_MAX));
        page->pending = false;
    } catch (...) {
        release(*page);
        throw;
    }
    release(*page);
}

void UploadManager::collect() {
    std::lock_guard lock(mutex);
    for (auto& page : contexts) {
        if (!page->leased && page->pending && vkGetFenceStatus(device.vkDevice, page->fence) == VK_SUCCESS) {
            page->pending = false;
            page->clear();
        }
    }
    if (contexts.size() > cachedPages) {
        auto extra = contexts.size() - cachedPages;
        std::erase_if(contexts, [&](const auto& page) {
            if (!extra || page->leased || page->pending) return false;
            --extra;
            return true;
        });
    }
}

uint64_t UploadManager::dependency(std::span<const std::shared_ptr<ResourceGroupStorage>> groups) {
    // All initial uploads signal the same timeline in submission order.
    uint64_t value = 0;
    for (const auto& group : groups) {
        if (group->batch) throw std::logic_error("submit the upload batch before using its resources");
        group->graphicsUse = true;
        value = std::max(value, group->uploadValue);
    }
    return value;
}

void UploadManager::submit(UploadContext& page, ResourceGroupStorage& group) {
    guard_config("flushing upload memory", vmaFlushAllocation(allocator, page.allocation, 0, page.used));
    guard_config("ending upload commands", vkEndCommandBuffer(page.commands));
    // Initial uploads may run on queue 1 of the same family. Updates following
    // graphics/compute access stay on queue 0 with their buffer access history.
    const bool initial = !group.graphicsUse;
    const auto queue = initial && device.uploadQueue ? device.uploadQueue : device.vkGraphicsQueue();
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const uint32_t waits = !initial && group.uploadValue ? 1 : 0;
    const uint32_t signals = initial ? 1 : 0;
    {
        std::lock_guard lock(device.queueMutex);
        const uint64_t value = nextValue + 1;
        const VkTimelineSemaphoreSubmitInfo values{
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = waits,
            .pWaitSemaphoreValues = &group.uploadValue,
            .signalSemaphoreValueCount = signals,
            .pSignalSemaphoreValues = &value,
        };
        const VkSubmitInfo info{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &values,
            .waitSemaphoreCount = waits,
            .pWaitSemaphores = &timeline,
            .pWaitDstStageMask = &stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &page.commands,
            .signalSemaphoreCount = signals,
            .pSignalSemaphores = &timeline,
        };
        guard_config("submitting uploads", vkQueueSubmit(queue, 1, &info, page.fence));
        if (initial) group.uploadValue = nextValue = value;
        ++submissions;
        submittedBytes += page.used;
    }
    page.pending = true;
    page.tracker.publish();
    if (page.external) {
        // CUDA handoff command buffers belong to the primary command pool.
        // Never leave their final reference on a page recycled by a worker.
        guard_config("completing external buffer transfer",
                     vkWaitForFences(device.vkDevice, 1, &page.fence, VK_TRUE, UINT64_MAX));
        page.pending = false;
    }
}

UploadRecording::UploadRecording(ResourceGroupStorage& group)
    : manager(*group.device->allocMgr()->uploads), group(group) {}

UploadRecording::~UploadRecording() {
    if (current) {
        for (const auto& target : current->targets)
            if (auto* image = dynamic_cast<IVulkanImage*>(target.get())) image->uploadCancelled = true;
        manager.release(*current);
    }
}

UploadContext& UploadRecording::reserve(IResourceOwner& target, size_t bytes) {
    // 16-byte alignment also accommodates all supported image texel sizes.
    if (current) {
        size_t offset = (current->used + 15) & ~size_t(15);
        if (offset > current->capacity || bytes > current->capacity - offset)
            submit();
        else
            current->used = offset;
    }
    if (!current) current = manager.acquire(bytes);
    current->targets.push_back(target.shared_from_this());
    return *current;
}

void UploadRecording::submit() {
    if (!current) return;
    if (current->used) manager.submit(*current, group);
    manager.release(*current);
    current = nullptr;
}

size_t UploadManager::buffer(IBuffer& target, size_t offset, const char* data, hotfish::DataStream* stream,
                             size_t bytes) {
    auto group = target.activeGroup();
    // External handoffs are submitted directly on the primary queue.
    const bool external = target.usage().has(hotfish::BufferUsageFlag::CudaShared);
    if (external) group->graphicsUse = true;
    UploadRecording single(*group);
    auto& recording = group->batch ? *group->batch : single;
    auto& page = recording.reserve(target, bytes);
    page.external |= external;
    auto* dest = page.mapped + page.used;
    if (stream)
        bytes = stream->fetchChunk(dest, bytes);
    else
        std::memcpy(dest, data, bytes);
    if (bytes) {
        const BufferAccess write{
            &target, offset, bytes, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT};
        page.tracker.record(page.commands, std::span(&write, 1));
        const VkBufferCopy region{page.used, offset, bytes};
        vkCmdCopyBuffer(page.commands, page.staging, target.vkBuffer, 1, &region);
        page.used += bytes;
    }
    single.submit();
    return bytes;
}

hotfish::UploadStats UploadManager::stats() {
    std::scoped_lock lock(mutex, device.queueMutex);
    uint64_t bytes = 0;
    for (const auto& page : contexts) bytes += page->capacity.load();
    return {submissions, submittedBytes, bytes, device.uploadQueue != VK_NULL_HANDLE};
}

namespace hotfish {

UploadStats Device::uploadStats() const {
    auto* allocator = dynamic_cast<const IVulkanDevice&>(*this).allocMgr();
    if (!allocator) throw std::logic_error("device has been closed");
    return allocator->uploads->stats();
}

struct UploadBatch::Impl {
    std::weak_ptr<ResourceGroupStorage> storage;
};

UploadBatch::UploadBatch(std::unique_ptr<Impl> state) : impl(std::move(state)) {}
UploadBatch::UploadBatch(UploadBatch&&) noexcept = default;
UploadBatch::~UploadBatch() { cancel(); }

UploadBatch ResourceGroup::uploadBatch() {
    auto storage = dynamic_cast<IResourceGroup&>(*this).groupStorage();
    if (storage->batch) throw std::logic_error("this resource group already has an upload batch");
    auto state = std::make_unique<UploadBatch::Impl>();
    state->storage = storage;
    storage->batch = std::make_shared<UploadRecording>(*storage);
    return UploadBatch(std::move(state));
}

void UploadBatch::submit() {
    if (!impl) return;
    auto group = impl->storage.lock();
    if (!group || group->closed) throw std::logic_error("resource group has been closed");
    auto recording = std::move(group->batch);
    impl.reset();
    recording->submit();
}

void UploadBatch::cancel() noexcept {
    if (!impl) return;
    if (auto group = impl->storage.lock()) group->batch.reset();
    impl.reset();
}

}  // namespace hotfish
