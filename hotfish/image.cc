#define HOTFISH_SAUCE
#include "common.hpp"
#include <cstring>

void AllocationManager::transitionImageLayout(VkImage image, uint32_t mipLevels, uint32_t arrayLayers,
                                              VkImageLayout oldLayout, VkImageLayout newLayout) {
    auto commandBuffer = beginOnceCommands();
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = mipLevels;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = arrayLayers;
    VkPipelineStageFlags sourceStage;
    VkPipelineStageFlags destinationStage;

    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
        newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

        sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        destinationStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
               newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        sourceStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        destinationStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    } else {
        throw std::invalid_argument("unsupported layout transition!");
    }

    vkCmdPipelineBarrier(commandBuffer, sourceStage, destinationStage, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);
    endOnceCommands(commandBuffer);
}

void AllocationManager::stageImage(VkImage target, const ImageData* image) {
    size_t size = image->width * image->height * image->bytesPerPixel * image->arrayLayers;
    ensureStagingCapacity(size);
    std::memcpy(transferData, image->pixels, size);

    transitionImageLayout(target, image->mipLevels, image->arrayLayers,
                          VK_IMAGE_LAYOUT_UNDEFINED,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    auto commandBuffer = beginOnceCommands();
    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = image->arrayLayers;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = { 
        static_cast<uint32_t>(image->width),
        static_cast<uint32_t>(image->height),
        1
    };
    vkCmdCopyBufferToImage(commandBuffer, transferBuffer, target,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    endOnceCommands(commandBuffer);
    transitionImageLayout(target, image->mipLevels, image->arrayLayers,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

class VulkanImage : public IVulkanImage {
   public:
    VulkanImage(IVulkanWindow* window, IResourceGroup* resourceGroup, const ImageData* image) {
        ltrace();
        this->window = window;
        this->allocMgr = window->allocMgr();
        this->imgWidth = image->width;
        this->imgHeight = image->height;
        this->imgDepth = 1;
        this->isCubemap = false;
        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.extent.width = image->width;
        imageInfo.extent.height = image->height;
        imageInfo.extent.depth = 1;
        imageInfo.mipLevels = this->mipLevelCount = 1;
        imageInfo.arrayLayers = this->arrayLayerCount = 1;
        imageInfo.format = this->vkFormat = VK_FORMAT_R8G8B8A8_SRGB;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        imageInfo.usage =
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.flags = 0;  // Optional
        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        if (vmaCreateImage(allocMgr->allocator, &imageInfo, &allocInfo, &vkImage, &vmaAllocation, nullptr) < 0)
            throw std::runtime_error("failed to allocate image memory");
        allocMgr->stageImage(vkImage, image);
    }

    VulkanImage(IVulkanWindow* window, IResourceGroup* resourceGroup, const hotfish::ImageDescriptor* desc, const char* data) {
        ltrace();
        this->window = window;
        this->allocMgr = window->allocMgr();
        this->imgWidth = desc->width;
        this->imgHeight = desc->height;
        this->imgDepth = desc->depth;
        this->isCubemap = desc->cubemap;
        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.extent.width = desc->width;
        imageInfo.extent.height = desc->height;
        imageInfo.extent.depth = desc->depth;
        imageInfo.mipLevels = this->mipLevelCount = desc->mipLevels;
        imageInfo.arrayLayers = this->arrayLayerCount = desc->arrayLayers;
        imageInfo.format = this->vkFormat = static_cast<VkFormat>(desc->format);
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.flags = desc->cubemap ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        if (vmaCreateImage(allocMgr->allocator, &imageInfo, &allocInfo, &vkImage, &vmaAllocation, nullptr) < 0)
            throw std::runtime_error("failed to allocate image memory");
        ImageData image {
            static_cast<int>(desc->width),
            static_cast<int>(desc->height),
            static_cast<int>(hotfish::imageFormatBytesPerPixel(desc->format)),
            static_cast<int>(desc->mipLevels),
            static_cast<int>(desc->arrayLayers),
            this->vkFormat,
            data
        };
        allocMgr->stageImage(vkImage, &image);
    }

    virtual ~VulkanImage() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    VkFormat format() override { return vkFormat; }
    VkImageViewType viewType() override {
        return isCubemap ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
    }
    uint32_t levelCount() override { return mipLevelCount; }
    uint32_t layerCount() override { return arrayLayerCount; }

protected:
    void dispose(bool disposing) {
        ltrace();
        vmaDestroyImage(allocMgr->allocator, vkImage, vmaAllocation);
    }

private:
    IVulkanWindow* window;
    AllocationManager* allocMgr;
    VmaAllocation vmaAllocation;
    VkFormat vkFormat;
    bool isCubemap;
    uint32_t mipLevelCount;
    uint32_t arrayLayerCount;
};

IVulkanImage* _newImage(IVulkanWindow* window, IResourceGroup* resourceGroup,
                        const ImageData* image) {
    return new VulkanImage(window, resourceGroup, image);
}

IVulkanImage* _newImage(IVulkanWindow* window, IResourceGroup* resourceGroup, const hotfish::ImageDescriptor* descriptor, const char* data) {
    return new VulkanImage(window, resourceGroup, descriptor, data);
}
