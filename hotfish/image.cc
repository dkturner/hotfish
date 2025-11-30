#define HOTFISH_SAUCE
#include "common.hpp"
#include <cstring>

void AllocationManager::transitionImageLayout(VkImage image, VkFormat format,
                                              VkImageLayout oldLayout,
                                              VkImageLayout newLayout) {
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
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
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
    size_t size = image->width * image->height * 4; // ImageReader forces RGBA
    ensureStagingCapacity(size);
    std::memcpy(transferData, image->pixels, size);

    transitionImageLayout(target, VK_FORMAT_R8G8B8A8_SRGB,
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
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = { 
        static_cast<uint32_t>(image->width),
        static_cast<uint32_t>(image->height),
        1
    };
    vkCmdCopyBufferToImage(commandBuffer, transferBuffer, target,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    endOnceCommands(commandBuffer);
    transitionImageLayout(target, VK_FORMAT_R8G8B8A8_SRGB,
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
        this->imgChannels = image->channels;
        this->imgDepth = 1;
        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.extent.width = image->width;
        imageInfo.extent.height = image->height;
        imageInfo.extent.depth = 1;
        imageInfo.mipLevels = 1;
        imageInfo.arrayLayers = 1;
        imageInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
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

    virtual ~VulkanImage() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

   protected:
    void dispose(bool disposing) {
        ltrace();
        vmaDestroyImage(allocMgr->allocator, vkImage, vmaAllocation);
    }

   private:
    IVulkanWindow* window;
    AllocationManager* allocMgr;
    VmaAllocation vmaAllocation;
};

IVulkanImage* _newImage(IVulkanWindow* window, IResourceGroup* resourceGroup,
                        const ImageData* image) {
    return new VulkanImage(window, resourceGroup, image);
}
