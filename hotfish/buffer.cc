// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include <atomic>
#include <cstring>

#include "debug.hpp"

AllocationManager::AllocationManager(VkInstance instance, VkDevice device,
                                     VkPhysicalDevice physicalDevice,
                                     VkQueue graphicsQueue,
                                     VkCommandPool commandPool, bool deviceAddress) {
    ltrace();
    VmaAllocatorCreateInfo createInfo{
        .flags = deviceAddress ? VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT : VmaAllocatorCreateFlags{},
        .physicalDevice = physicalDevice,
        .device = device,
        .instance = instance,
        .vulkanApiVersion = VK_API_VERSION_1_3,
    };
    // VMA allocations are not exportable. CUDA-shared buffers use dedicated
    // exportable allocations instead (see cuda_buffer.cc).
    vmaCreateAllocator(&createInfo, &this->allocator);
    this->device = device;
    this->graphicsQueue = graphicsQueue;
    this->commandPool = commandPool;
    this->transferBuffer = nullptr;
    this->transferBufferSize = 0;
}

AllocationManager::~AllocationManager() {
    ltrace();
    if (this->transferBuffer != nullptr)
        vmaDestroyBuffer(allocator, transferBuffer, transferAllocation);
    vmaDestroyAllocator(this->allocator);
}

VkCommandBuffer AllocationManager::beginOnceCommands() {
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandPool = commandPool;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer commandBuffer;
    guard_config("allocating upload command buffer", vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer));
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const auto status = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    if (status != VK_SUCCESS) {
        vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
        guard_config("starting upload command buffer", status);
    }
    return commandBuffer;
}

void AllocationManager::endOnceCommands(VkCommandBuffer commandBuffer) {
    DisposalGuard cleanup;
    cleanup.guard([&] { vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer); });
    guard_config("ending upload command buffer", vkEndCommandBuffer(commandBuffer));
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    guard_config("submitting an upload", vkQueueSubmit(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE));
    guard_config("waiting for an upload", vkQueueWaitIdle(graphicsQueue));
}

void AllocationManager::ensureStagingCapacity(size_t size) {
    if (this->transferBufferSize < size) {
        if (this->transferBuffer != nullptr)
            vmaDestroyBuffer(allocator, transferBuffer, transferAllocation);
        this->transferBufferSize = 0;
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo resultInfo;
        if (vmaCreateBuffer(allocator, &bufferInfo, &allocInfo, &transferBuffer,
                            &transferAllocation, &resultInfo) < 0)
            throw std::runtime_error("failed to allocate device memory");
        this->transferBufferSize = size;
        this->transferData = resultInfo.pMappedData;
    }
}

static void handoffHostBuffer(IVulkanDevice& device, VkBuffer buffer) {
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo allocation{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = device.vkCommandPool(),
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    guard_config("allocating a buffer handoff command", vkAllocateCommandBuffers(device.vkDevice, &allocation, &command));
    DisposalGuard cleanup;
    cleanup.guard([&] { vkFreeCommandBuffers(device.vkDevice, device.vkCommandPool(), 1, &command); });
    _recordBufferHandoff(device, command, buffer, true, false, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    _submitBufferHandoff(device, command, true)->wait();
}

void _recordBufferHandoff(IVulkanDevice& device, VkCommandBuffer command, VkBuffer buffer,
                          bool toExternal, bool cuda, VkCommandBufferUsageFlags flags,
                          size_t offset, VkDeviceSize size) {
    VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = flags,
    };
    guard_config("beginning a buffer handoff", vkBeginCommandBuffer(command, &begin));
    const auto deviceFamily = cuda ? device.vkGraphicsQueueFamily() : VK_QUEUE_FAMILY_IGNORED;
    const uint32_t externalFamily = cuda ? VK_QUEUE_FAMILY_EXTERNAL : VK_QUEUE_FAMILY_IGNORED;
    const VkAccessFlags gpuAccess = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    const VkAccessFlags externalAccess = cuda ? 0 : VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
    const VkPipelineStageFlags gpuStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const VkPipelineStageFlags externalStage = !cuda ? VK_PIPELINE_STAGE_HOST_BIT
        : toExternal ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkBufferMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = toExternal ? gpuAccess : externalAccess,
        .dstAccessMask = toExternal ? externalAccess : gpuAccess,
        .srcQueueFamilyIndex = toExternal ? deviceFamily : externalFamily,
        .dstQueueFamilyIndex = toExternal ? externalFamily : deviceFamily,
        .buffer = buffer, .offset = offset, .size = size,
    };
    vkCmdPipelineBarrier(command, toExternal ? gpuStage : externalStage, toExternal ? externalStage : gpuStage,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
    guard_config("ending a buffer handoff", vkEndCommandBuffer(command));
}

std::shared_ptr<hotfish::ComputeSubmission> _submitBufferHandoff(IVulkanDevice& device, VkCommandBuffer command,
                                                                 bool toExternal, VkSemaphore semaphore) {
    const bool wait = semaphore && !toExternal;
    const bool signal = semaphore && toExternal;
    const VkPipelineStageFlags gpuStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo submission{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = wait ? 1u : 0u, .pWaitSemaphores = wait ? &semaphore : nullptr,
        .pWaitDstStageMask = wait ? &gpuStage : nullptr,
        .commandBufferCount = 1, .pCommandBuffers = &command,
        .signalSemaphoreCount = signal ? 1u : 0u, .pSignalSemaphores = signal ? &semaphore : nullptr,
    };
    return _submitFrame(device, submission);
}

void AllocationManager::copyStagedData(IBuffer& target, size_t offset, size_t size) {
    if (!size)
        return;
    guard_config("flushing buffer upload staging memory", vmaFlushAllocation(allocator, transferAllocation, 0, size));
    auto commandBuffer = beginOnceCommands();
    BufferAccessTracker tracker;
    const BufferAccess write{&target, offset, size, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT};
    try {
        tracker.record(commandBuffer, std::span(&write, 1));
    } catch (...) {
        vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
        throw;
    }
    const VkBufferCopy copyRegion{0, offset, size};
    vkCmdCopyBuffer(commandBuffer, transferBuffer, target.vkBuffer, 1, &copyRegion);
    endOnceCommands(commandBuffer);
    tracker.publish();
}

void AllocationManager::stageData(IBuffer& target, size_t offset, const void* source, size_t size) {
    ensureStagingCapacity(size);
    std::memcpy(transferData, source, size);
    copyStagedData(target, offset, size);
}

size_t AllocationManager::stageData(IBuffer& target, size_t offset, hotfish::DataStream* stream, size_t maxSize) {
    ensureStagingCapacity(maxSize);
    size_t size = stream->fetchChunk(reinterpret_cast<char*>(transferData), maxSize);
    copyStagedData(target, offset, size);
    return size;
}

class VulkanBuffer : public IBuffer {
public:
    VulkanBuffer(IVulkanDevice* device, size_t size, hotfish::BufferUsage usage)
        : IBuffer(size), bufferUsage(usage), device(device) {
        ltrace();
        this->bufferSize = size;
        this->allocMgr = device->allocMgr();
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = _vkBufferUsage(usage);
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (usage.has(hotfish::BufferUsageFlag::CudaShared)) {
            if (usage.shared())
                throw std::invalid_argument("select either host-shared or CUDA-shared memory");
            cuda = _allocateCudaSharedBuffer(*device, bufferInfo);
            vkBuffer = cuda->buffer;
            return;
        }
        VmaAllocationCreateInfo allocInfo {};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        if (usage.shared()) {
            allocInfo.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                VMA_ALLOCATION_CREATE_MAPPED_BIT;
            allocInfo.preferredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        }
        if ((bufferInfo.usage & ~VK_BUFFER_USAGE_TRANSFER_DST_BIT) == VK_BUFFER_USAGE_INDEX_BUFFER_BIT) {
            VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            VkPhysicalDeviceProperties2 properties{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &driver,
            };
            vkGetPhysicalDeviceProperties2(device->vkPhysicalDevice(), &properties);
            // MoltenVK can drop indexed draws when the index buffer is suballocated.
            if (driver.driverID == VK_DRIVER_ID_MOLTENVK)
                allocInfo.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        }
        VmaAllocationInfo resultInfo;
        // CPU tensor consumers can require SIMD-aligned host storage.
        const VkDeviceSize minimumAlignment = usage.shared() ? 64 : 1;
        if (vmaCreateBufferWithAlignment(allocMgr->allocator, &bufferInfo, &allocInfo, minimumAlignment,
                                         &vkBuffer, &allocation, &resultInfo) < 0)
            throw std::runtime_error("failed to allocate device memory");
        this->pData = reinterpret_cast<uint8_t*>(resultInfo.pMappedData);
        VkMemoryPropertyFlags properties;
        vmaGetMemoryTypeProperties(allocMgr->allocator, resultInfo.memoryType, &properties);
        coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    }

    // Wrap memory imported from another API. Reads and writes go through Vulkan transfers.
    VulkanBuffer(IVulkanDevice* device, size_t size, hotfish::BufferUsage usage,
                 std::unique_ptr<CudaSharedAllocation> imported)
        : IBuffer(size), bufferUsage(usage), device(device), allocMgr(device->allocMgr()),
          cuda(std::move(imported)), bufferSize(size) {
        vkBuffer = cuda->buffer;
    }

    virtual ~VulkanBuffer() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    VkDeviceMemory deviceMemory() override {
        if (cuda)
            return cuda->memory;
        VmaAllocationInfo info;
        vmaGetAllocationInfo(allocMgr->allocator, allocation, &info);
        return info.deviceMemory;
    }

    hotfish::BufferUsage usage() const override { return bufferUsage; }

    ExternalMemory beginExternalAccess(std::optional<std::uintptr_t> cudaStream, size_t offset, size_t bytes) override {
        checkAccess();
        device->requireNoActiveFrame();
        if (cudaStream && !cuda)
            throw std::invalid_argument("a CUDA stream requires CUDA-shared tensor storage");
        if (!cuda && (!pData || !coherent))
            throw std::logic_error("external access requires host-coherent or CUDA-shared storage");
        if (external.exchange(true))
            throw std::logic_error("buffer is currently held for external tensor access");
        try {
            if (cuda)
                return cuda->acquire(cudaStream, offset, bytes);
            handoffHostBuffer(*device, vkBuffer);
            return {pData, -1};
        } catch (...) {
            if (!cuda || !cuda->externallyOwned())
                external = false;
            throw;
        }
    }

    void endExternalAccess() override {
        if (!external)
            throw std::logic_error("buffer has no active external access");
        device->requireNoActiveFrame();
        // A view can cover only part of the buffer. Keep the Vulkan access
        // history so later uses still order against earlier reads and writes.
        if (cuda)
            cuda->release();
        // Coherent host writes made before submission are made available by queue submission.
        external = false;
    }

    void getData(size_t offset, char* bytes, size_t byteCount) override {
        checkAccess();
        if (!pData)
            throw std::logic_error("buffer is not host-visible");
        if (offset > bufferSize || byteCount > bufferSize - offset)
            throw std::out_of_range("buffer read exceeds its size");
        if (!byteCount)
            return;
        guard_config("invalidating a host-visible buffer",
                     vmaInvalidateAllocation(allocMgr->allocator, allocation, offset, byteCount));
        std::memcpy(bytes, pData + offset, byteCount);
    }

protected:
    void validateAccess() const override {
        if (external)
            throw std::logic_error("buffer is currently held for external tensor access");
    }

    void dispose(bool disposing) override {
        ltrace();
        if (cuda)
            cuda.reset();
        else
            vmaDestroyBuffer(allocMgr->allocator, vkBuffer, allocation);
    }

    void setData(size_t offset, const char* bytes, size_t byteCount) override {
        checkAccess();
        if (offset > bufferSize || byteCount > bufferSize - offset)
            throw std::out_of_range("buffer write exceeds its size");
        if (!byteCount)
            return;
        if (pData != nullptr) {
            std::memcpy(pData + offset, bytes, byteCount);
            guard_config("flushing host writes",
                         vmaFlushAllocation(allocMgr->allocator, allocation, offset, byteCount));
        } else
            allocMgr->stageData(*this, offset, bytes, byteCount);
    }

    size_t setData(size_t offset, hotfish::DataStream* stream) override {
        checkAccess();
        if (offset >= bufferSize) {
            hf_dbg("buffer", "Attempt to write past the end of a buffer");
            return 0;
        }
        size_t maxSize = bufferSize - offset;
        if (!pData)
            return allocMgr->stageData(*this, offset, stream, maxSize);
        auto written = stream->fetchChunk(reinterpret_cast<char*>(pData + offset), maxSize);
        guard_config("flushing host writes",
                     vmaFlushAllocation(allocMgr->allocator, allocation, offset, written));
        return written;
    }

    void* beginStream(std::size_t offset) override {
        return &streams.emplace_back(offset);
    }

    void enstream(void* token, const char* data, size_t byteCount) override {
        auto& ofs = *reinterpret_cast<size_t*>(token);
        // TODO: optimization of streaming
        setData(ofs, data, byteCount);
        ofs += byteCount;
    }

    void enstream(void* token, hotfish::DataStream* stream) override {
        auto& ofs = *reinterpret_cast<size_t*>(token);
        auto bw = setData(ofs, stream);
        ofs += bw;
    }

    void endStream(void* token) override {
        for (auto it = streams.begin(); it != streams.end(); ++ it) {
            if (&*it == token) { streams.erase(it); return; }
        }
    }

    char* hostPointer() override {
        checkAccess();
        return (char*)pData;
    }

private:
    hotfish::BufferUsage bufferUsage;
    IVulkanDevice* device;
    AllocationManager* allocMgr;
    VmaAllocation allocation = nullptr;
    uint8_t* pData = nullptr;
    std::unique_ptr<CudaSharedAllocation> cuda;
    bool coherent = false;
    std::atomic<bool> external = false;
    size_t bufferSize;
    std::list<size_t> streams;
};


IBuffer* _newBuffer(IVulkanDevice* window, IResourceGroup* resourceGroup,
                    size_t size, hotfish::BufferUsage usage) {
    return new VulkanBuffer(window, size, usage);
}

std::unique_ptr<IBuffer> _newImportedBuffer(IVulkanDevice& device, size_t size, hotfish::BufferUsage usage,
                                            std::unique_ptr<CudaSharedAllocation> imported) {
    return std::make_unique<VulkanBuffer>(&device, size, usage, std::move(imported));
}
