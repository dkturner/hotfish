// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common.hpp"

// A context is exclusively leased to one recording,
// then owned by the device until its fence signals.
struct HOTFISH_LOCAL UploadContext {
    UploadContext(IVulkanDevice& device, VmaAllocator allocator);
    ~UploadContext();
    void begin(size_t bytes);
    void clear();

    static constexpr size_t pageSize = 4 * 1024 * 1024;
    IVulkanDevice& device;
    VmaAllocator allocator;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    char* mapped = nullptr;
    std::atomic<size_t> capacity{0};
    size_t used = 0;
    bool leased = false;
    bool pending = false;
    bool external = false;
    ResourceAccessTracker tracker;
    std::vector<std::shared_ptr<IResourceOwner>> targets;
};

class HOTFISH_LOCAL UploadManager {
public:
    UploadManager(IVulkanDevice& device, VmaAllocator allocator);
    ~UploadManager();
    size_t buffer(IBuffer& target, size_t offset, const char* data, hotfish::DataStream* stream, size_t bytes);
    void image(IVulkanImage& target, const ImageData& image);
    void immediate(const std::function<void(VkCommandBuffer)>& record);
    void collect();
    hotfish::UploadStats stats();
    static uint64_t dependency(std::span<const std::shared_ptr<ResourceGroupStorage>> groups);
    VkSemaphore timeline = VK_NULL_HANDLE;

private:
    friend class UploadRecording;
    UploadContext* acquire(size_t size);
    void submit(UploadContext& context, ResourceGroupStorage& group);
    void release(UploadContext& context);

    IVulkanDevice& device;
    VmaAllocator allocator;
    std::mutex mutex;
    static constexpr size_t cachedPages = 8;
    std::vector<std::unique_ptr<UploadContext>> contexts;
    uint64_t nextValue = 0;
    uint64_t submissions = 0;
    uint64_t submittedBytes = 0;
};

// Also used as an implicit one-operation batch outside an explicit scope.
class HOTFISH_LOCAL UploadRecording {
public:
    explicit UploadRecording(ResourceGroupStorage& group);
    ~UploadRecording();
    UploadContext& reserve(IResourceOwner& target, size_t bytes);
    void submit();
    UploadRecording(const UploadRecording&) = delete;

private:
    UploadManager& manager;
    ResourceGroupStorage& group;
    UploadContext* current = nullptr;
};
