#define HOTFISH_SAUCE
#include "common.hpp"
#include <cstring>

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

void AllocationManager::stageData(VkBuffer target, size_t offset, std::istream& stream, size_t maxSize) {
    ensureStagingCapacity(maxSize);
    stream.read(reinterpret_cast<char*>(transferData), maxSize);
    size_t size = stream.gcount();
    auto commandBuffer = beginOnceCommands();
    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = offset;
    copyRegion.size = size;
    vkCmdCopyBuffer(commandBuffer, transferBuffer, target, 1, &copyRegion);
    endOnceCommands(commandBuffer);
}

class VulkanBuffer : public IBuffer {
public:
    VulkanBuffer(IVulkanWindow* window, size_t size, bool shared) : IBuffer(size) {
        ltrace();
        this->window = window;
        this->bufferSize = size;
        this->allocMgr = window->allocMgr();
        this->vkDescriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (shared) {
            bufferInfo.usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            this->vkDescriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        }
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo allocInfo {};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        if (shared)
            allocInfo.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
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

protected:
    void dispose(bool disposing) override {
        ltrace();
        vmaDestroyBuffer(allocMgr->allocator, vkBuffer, allocation);
    }

    void setData(const char* bytes, size_t byteCount, size_t offset) override {
        if (pData != nullptr)
            std::memcpy(pData + offset, bytes, byteCount);
        else
            allocMgr->stageData(vkBuffer, offset, bytes, byteCount);
    }

    void setData(std::istream& stream, size_t offset) override {
        if (offset >= bufferSize)
            return; // TODO: log warning
        size_t maxSize = bufferSize - offset;
        if (pData != nullptr)
            stream.read(reinterpret_cast<char*>(pData + offset), maxSize);
        else
            allocMgr->stageData(vkBuffer, offset, stream, maxSize);
    }

private:
    IVulkanWindow* window;
    AllocationManager* allocMgr;
    VmaAllocation allocation;
    uint8_t* pData;
    size_t bufferSize;
};


IBuffer* _newBuffer(IVulkanWindow* window, IResourceGroup* resourceGroup,
                    size_t size, bool shared) {
    return new VulkanBuffer(window, size, shared);
}
