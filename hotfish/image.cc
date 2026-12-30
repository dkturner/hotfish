// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "upload.hpp"
#include <cstring>
#include <bit>
#include "mipmap.hpp"

static void transitionImageLayout(VkCommandBuffer commandBuffer, VkImage image, uint32_t mipLevels, uint32_t arrayLayers,
                                              VkImageLayout oldLayout, VkImageLayout newLayout) {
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
        destinationStage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    } else {
        throw std::invalid_argument("unsupported layout transition!");
    }

    vkCmdPipelineBarrier(commandBuffer, sourceStage, destinationStage, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);
}

void UploadManager::image(IVulkanImage& target, const ImageData& source) {
    const auto* image = &source;
    const auto layers = uint32_t(image->arrayLayers), channels = uint32_t(image->bytesPerPixel);
    const bool srgb = image->format == VK_FORMAT_R8G8B8A8_SRGB || image->format == VK_FORMAT_B8G8R8A8_SRGB ||
                      image->format == VK_FORMAT_R8_SRGB;
    std::vector<VkBufferImageCopy> regions(image->mipLevels);
    size_t size = 0;
    for (uint32_t i = 0; i < regions.size(); ++i) {
        auto& region = regions[i];
        region.bufferOffset = (size + 3) & ~size_t(3);
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, layers};
        region.imageExtent = {std::max(1u, uint32_t(image->width) >> i),
                              std::max(1u, uint32_t(image->height) >> i), 1};
        size = region.bufferOffset + size_t(region.imageExtent.width)*region.imageExtent.height*channels*layers;
    }
    auto group = target.activeGroup();
    UploadRecording single(*group);
    auto& recording = group->batch ? *group->batch : single;
    auto& page = recording.reserve(target, size);
    auto* data = reinterpret_cast<uint8_t*>(page.mapped + page.used);
    std::memcpy(data, image->pixels, image->suppliedMips ? size : size_t(image->width)*image->height*channels*layers);
    for (size_t i = 1; !image->suppliedMips && i < regions.size(); ++i) {
        const auto src = regions[i-1].imageExtent, dst = regions[i].imageExtent;
        for (size_t layer = 0; layer < layers; ++layer)
            hotfish::detail::downsample(data + regions[i-1].bufferOffset + layer*src.width*src.height*channels,
                                        data + regions[i].bufferOffset + layer*dst.width*dst.height*channels,
                                        src.width, src.height, channels, srgb);
    }

    transitionImageLayout(page.commands, target.vkImage, image->mipLevels, image->arrayLayers,
                          VK_IMAGE_LAYOUT_UNDEFINED,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    for (auto& region : regions)
        region.bufferOffset += page.used;
    vkCmdCopyBufferToImage(page.commands, page.staging, target.vkImage,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(regions.size()), regions.data());
    transitionImageLayout(page.commands, target.vkImage, image->mipLevels, image->arrayLayers,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    page.used += size;
    single.submit();
}

static VkImageUsageFlags renderTargetUsage(VkFormat format, bool cubemap) {
    if (format == VK_FORMAT_D32_SFLOAT)
        return VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    auto usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (!cubemap && (format == VK_FORMAT_R32_SFLOAT || format == VK_FORMAT_R32_SINT ||
        format == VK_FORMAT_R32G32B32A32_SFLOAT ||
        format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R8G8B8A8_SRGB ||
        format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB))
        usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    return usage;
}

static void checkImageUploadFormat(IVulkanDevice* device, const VkImageCreateInfo& image) {
    VkImageFormatProperties limits{};
    guard_config("checking image upload format",
        vkGetPhysicalDeviceImageFormatProperties(device->vkPhysicalDevice(), image.format, image.imageType,
                                                 image.tiling, image.usage, image.flags, &limits));
}

class VulkanImage : public IVulkanImage {
   public:
    VulkanImage(IVulkanDevice* window, const hotfish::ImageDescriptor* desc, bool target = false, bool storage = false) {
        ltrace();
        this->window = window;
        this->allocMgr = window->allocMgr();
        this->imgWidth = desc->width;
        this->imgHeight = desc->height;
        this->imgDepth = desc->depth;
        this->isCubemap = desc->cubemap;
        this->renderTarget = target;
        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.extent.width = desc->width;
        imageInfo.extent.height = desc->height;
        imageInfo.extent.depth = desc->depth;
        const auto full = std::bit_width(std::max(desc->width, desc->height));
        mipLevelCount = desc->mipLevels ? desc->mipLevels : full;
        using enum hotfish::ImageFormat;
        if (!desc->width || !desc->height || !desc->arrayLayers || desc->depth != 1 || mipLevelCount > full ||
            (!desc->suppliedMips && mipLevelCount > 1 && desc->format != RGBA32 && desc->format != RGBA32_sRGB &&
             desc->format != BGRA32 && desc->format != BGRA32_sRGB && desc->format != R8 && desc->format != R8_sRGB))
            throw std::invalid_argument("invalid texture size or unsupported mipmap format");
        if (target) submittedLayouts.resize(size_t(desc->arrayLayers) * mipLevelCount);
        imageInfo.mipLevels = mipLevelCount;
        imageInfo.arrayLayers = this->arrayLayerCount = desc->arrayLayers;
        imageInfo.format = this->vkFormat = static_cast<VkFormat>(desc->format);
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imageInfo.usage = target ? renderTargetUsage(vkFormat, desc->cubemap)
                                 : VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (storage) imageInfo.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.flags = desc->cubemap ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        if (!target)
            checkImageUploadFormat(window, imageInfo);
        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        if (vmaCreateImage(allocMgr->allocator, &imageInfo, &allocInfo, &vkImage, &vmaAllocation, nullptr) < 0)
            throw std::runtime_error("failed to allocate image memory");
    }

    void upload(const hotfish::ImageDescriptor* desc, const char* data) {
        ImageData image {
            static_cast<int>(desc->width),
            static_cast<int>(desc->height),
            static_cast<int>(hotfish::imageFormatBytesPerPixel(desc->format)),
            static_cast<int>(mipLevelCount),
            static_cast<int>(desc->arrayLayers),
            this->vkFormat,
            data, desc->suppliedMips
        };
        allocMgr->uploads->image(*this, image);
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
    void dispose(bool disposing) override {
        ltrace();
        if (storageView) vkDestroyImageView(window->vkDevice, storageView, nullptr);
        vmaDestroyImage(allocMgr->allocator, vkImage, vmaAllocation);
    }

private:
    IVulkanDevice* window;
    AllocationManager* allocMgr;
    VmaAllocation vmaAllocation;
    VkFormat vkFormat;
    bool isCubemap;
    uint32_t arrayLayerCount;
};

IVulkanImage* _newImage(IVulkanDevice* window, IResourceGroup* resourceGroup,
                        const ImageData* image) {
    const hotfish::ImageDescriptor desc{hotfish::ImageFormat::RGBA32_sRGB, uint32_t(image->width),
                                        uint32_t(image->height), 1, 1, 0, false};
    return _newImage(window, resourceGroup, &desc, image->pixels);
}

IVulkanImage* _newImage(IVulkanDevice* window, IResourceGroup* resourceGroup, const hotfish::ImageDescriptor* descriptor, const char* data) {
    if (!data)
        throw std::invalid_argument("image upload requires source data");
    auto* result = resourceGroup->own(std::make_unique<VulkanImage>(window, descriptor));
    try {
        result->upload(descriptor, data);
    } catch (...) {
        // The handle has not escaped to the caller. Undo the ownership entry.
        resourceGroup->groupStorage()->resources.pop_back();
        throw;
    }
    return result;
}

IVulkanImage* _allocateImage(IVulkanDevice* device, uint32_t width, uint32_t height,
                             hotfish::ImageFormat format, bool cubemap, bool storage) {
    if (!width || !height || (cubemap && width != height))
        throw std::invalid_argument("render target dimensions must be positive and cubemap faces must be square");
    VkImageFormatProperties limits{};
    auto usage = renderTargetUsage(static_cast<VkFormat>(format), cubemap);
    if (storage) {
        using enum hotfish::ImageFormat;
        if (cubemap || (format != RGBA32 && format != RGBA_Float16 && format != RGBA_Float32 &&
                        format != R32_Float && format != R32_SInt))
            throw std::invalid_argument("storage images require a supported linear 2D color format");
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    const auto flags = cubemap ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    const uint32_t layers = cubemap ? 6 : 1;
    const auto& deviceLimits = device->vkDeviceProperties()->limits;
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(device->vkPhysicalDevice(), static_cast<VkFormat>(format), &properties);
    const bool depth = format == hotfish::ImageFormat::D32_Float;
    const bool nearest = depth || format == hotfish::ImageFormat::R32_SInt || format == hotfish::ImageFormat::R32_Float;
    const auto sampling = nearest ? VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT : VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if (!(properties.optimalTilingFeatures & sampling) || (depth && cubemap) ||
        vkGetPhysicalDeviceImageFormatProperties(device->vkPhysicalDevice(), static_cast<VkFormat>(format),
            VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, flags, &limits) != VK_SUCCESS ||
        width > limits.maxExtent.width || height > limits.maxExtent.height || layers > limits.maxArrayLayers ||
        width > deviceLimits.maxFramebufferWidth || height > deviceLimits.maxFramebufferHeight ||
        width > deviceLimits.maxViewportDimensions[0] || height > deviceLimits.maxViewportDimensions[1])
        throw std::invalid_argument("unsupported render target format or size");
    const hotfish::ImageDescriptor description{format, width, height, 1, layers, 1, cubemap};
    auto image = std::make_unique<VulkanImage>(device, &description, true, storage);
    if (storage) {
        VkImageViewCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image->vkImage,
            .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = image->format(),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        guard_config("creating storage image view", vkCreateImageView(device->vkDevice, &info, nullptr, &image->storageView));
    }
    return image.release();
}
