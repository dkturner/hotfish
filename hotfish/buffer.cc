#define HOTFISH_SAUCE
#include "common.hpp"
#include <cstring>
#ifdef _WIN64
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <versionhelpers.h>
#endif

#include "debug.hpp"

AllocationManager::AllocationManager(VkInstance instance, VkDevice device,
                                     VkPhysicalDevice physicalDevice,
                                     VkQueue graphicsQueue,
                                     VkCommandPool commandPool) {
    ltrace();
    VmaAllocatorCreateInfo createInfo{
        .physicalDevice = physicalDevice,
        .device = device,
        .instance = instance,
        .vulkanApiVersion = VK_API_VERSION_1_3,
    };
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    VkExternalMemoryHandleTypeFlagsKHR exportable = 0;
#ifdef _WIN64
    if (IsWindows8Point1OrGreater())
        exportable = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    else
        exportable = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
#else
    exportable = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT_KHR;
#endif
    std::vector<VkExternalMemoryHandleTypeFlagsKHR> exportFlags(memProps.memoryTypeCount);
    for (int i = 0; i < memProps.memoryTypeCount; ++ i)
        exportFlags.push_back(
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 ?
                exportable : 0
        );
    createInfo.pTypeExternalMemoryHandleTypes = exportFlags.data();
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
    vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(commandBuffer, &beginInfo);
    return commandBuffer;
}

void AllocationManager::endOnceCommands(VkCommandBuffer commandBuffer) {
    vkEndCommandBuffer(commandBuffer);
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    vkQueueSubmit(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(graphicsQueue);  // TODO: multi-transfer
    vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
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

void AllocationManager::stageData(VkBuffer target, size_t offset, const void* source, size_t size) {
    ensureStagingCapacity(size);
    std::memcpy(transferData, source, size);
    auto commandBuffer = beginOnceCommands();
    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = offset;
    copyRegion.size = size;
    vkCmdCopyBuffer(commandBuffer, transferBuffer, target, 1, &copyRegion);
    endOnceCommands(commandBuffer);
}

size_t AllocationManager::stageData(VkBuffer target, size_t offset, hotfish::DataStream* stream, size_t maxSize) {
    ensureStagingCapacity(maxSize);
    size_t size = stream->fetchChunk(reinterpret_cast<char*>(transferData), maxSize);
    auto commandBuffer = beginOnceCommands();
    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = offset;
    copyRegion.size = size;
    vkCmdCopyBuffer(commandBuffer, transferBuffer, target, 1, &copyRegion);
    endOnceCommands(commandBuffer);
    return size;
}

class VulkanBuffer : public IBuffer {
public:
    VulkanBuffer(IVulkanDevice* device, size_t size, hotfish::BufferUsage usage)
        : IBuffer(size), bufferUsage(usage) {
        ltrace();
        this->bufferSize = size;
        this->allocMgr = device->allocMgr();
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = uint32_t(usage) & 0xffff;
        if (usage.writable())
            bufferInfo.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;                           
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo allocInfo {};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        if (usage.shared())
            allocInfo.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo resultInfo;
        if (vmaCreateBuffer(allocMgr->allocator, &bufferInfo,
                            &allocInfo, &vkBuffer, &allocation, &resultInfo) < 0)
            throw std::runtime_error("failed to allocate device memory");
        this->pData = reinterpret_cast<uint8_t*>(resultInfo.pMappedData);
    }

    virtual ~VulkanBuffer() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    VkDeviceMemory deviceMemory() override {
        VmaAllocationInfo info;
        vmaGetAllocationInfo(allocMgr->allocator, allocation, &info);
        return info.deviceMemory;
    }

    hotfish::BufferUsage usage() const override { return bufferUsage; }

    void getData(size_t offset, char* bytes, size_t byteCount) override {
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
    void dispose(bool disposing) override {
        ltrace();
        vmaDestroyBuffer(allocMgr->allocator, vkBuffer, allocation);
    }

    void setData(size_t offset, const char* bytes, size_t byteCount) override {
        if (pData != nullptr) {
            std::memcpy(pData + offset, bytes, byteCount);
            guard_config("flushing host writes",
                         vmaFlushAllocation(allocMgr->allocator, allocation, offset, byteCount));
        } else
            allocMgr->stageData(vkBuffer, offset, bytes, byteCount);
    }

    size_t setData(size_t offset, hotfish::DataStream* stream) override {
        if (offset >= bufferSize) {
            hf_dbg("buffer", "Attempt to write past the end of a buffer");
            return 0;
        }
        size_t maxSize = bufferSize - offset;
        if (!pData)
            return allocMgr->stageData(vkBuffer, offset, stream, maxSize);
        auto written = stream->fetchChunk(reinterpret_cast<char*>(pData + offset), maxSize);
        guard_config("flushing host writes",
                     vmaFlushAllocation(allocMgr->allocator, allocation, offset, written));
        return written;
    }

    void* beginStream(std::size_t offset) override {
        return &streams.emplace_back(offset);
    }

    void enstream(void* token, const char* data, size_t byteCount) {
        auto& ofs = *reinterpret_cast<size_t*>(token);
        // TODO: optimization of streaming
        setData(ofs, data, byteCount);
        ofs += byteCount;
    }

    void enstream(void* token, hotfish::DataStream* stream) {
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
        return (char*)pData;
    }

private:
    hotfish::BufferUsage bufferUsage;
    AllocationManager* allocMgr;
    VmaAllocation allocation;
    uint8_t* pData;
    size_t bufferSize;
    std::list<size_t> streams;
};


IBuffer* _newBuffer(IVulkanDevice* window, IResourceGroup* resourceGroup,
                    size_t size, hotfish::BufferUsage usage) {
    return new VulkanBuffer(window, size, usage);
}
