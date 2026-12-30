// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"


static std::atomic_int32_t nextSwapchainId = 0;

class VulkanSwapchain : public ISwapchain {
public:
    VulkanSwapchain(IVulkanWindow* window, int width, int height,
                    ISwapchain* retiredSwapchain) {
        ltrace();
        this->id = ++nextSwapchainId;
        this->window = window;
        this->swapChainExtent.width = width;
        this->swapChainExtent.height = height;
        try {
            createSwapchain(retiredSwapchain);
        } catch (...) {
            IResourceOwner::dispose();
            throw;
        }
    }

    virtual ~VulkanSwapchain() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    VkFormat vkImageFormat() const override {
        return swapChainImageFormat;
    }
    
    const VkExtent2D& vkExtent() const override {
        return swapChainExtent;
    }
    
    VkSwapchainKHR vkSwapchain() override {
        return swapChain;
    }

    size_t size() const override {
        return swapChainImages.size();
    }

    VkImage vkImage(int index) override {
        return swapChainImages[index];
    }

    VkImageView vkImageView(int index) override {
        return swapChainImageViews[index];
    }

    VkSemaphore renderFinished(int index) override {
        return renderFinishedSemaphores[index];
    }

    bool wasPresented(int index) const override {
        return presentedImages[index];
    }

    void markPresented(int index) override {
        presentedImages[index] = true;
    }

   protected:
    void dispose(bool disposing) override {
        ltrace();
        auto device = window->vkDevice;
        for (auto semaphore : renderFinishedSemaphores)
            vkDestroySemaphore(device, semaphore, nullptr);
        for (auto imageView : swapChainImageViews)
            vkDestroyImageView(device, imageView, nullptr);
        swapChainImageViews.clear();
        vkDestroySwapchainKHR(device, swapChain, nullptr);
    }

private:
    // not owned
    IVulkanWindow* window;

    // owned
    VkSwapchainKHR swapChain = VK_NULL_HANDLE;
    std::vector<VkImage> swapChainImages;
    std::vector<VkImageView> swapChainImageViews;
    std::vector<VkSemaphore> renderFinishedSemaphores;
    std::vector<bool> presentedImages;
    VkFormat swapChainImageFormat;
    VkExtent2D swapChainExtent;

    void createSwapchain(ISwapchain* retiredSwapchain) {
        ltrace();
        auto surface = window->vkSurface();
        const SwapchainSupportDetails& swapChainSupport = window->vkSwapchainSupport();
        VkSurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(swapChainSupport.formats);
        VkPresentModeKHR presentMode = chooseSwapPresentMode(swapChainSupport.presentModes);
        VkExtent2D extent = chooseSwapExtent(swapChainSupport.capabilities);
        uint32_t imageCount = swapChainSupport.capabilities.minImageCount + 1;
        if (swapChainSupport.capabilities.maxImageCount > 0 && imageCount > swapChainSupport.capabilities.maxImageCount)
            imageCount = swapChainSupport.capabilities.maxImageCount;
        VkSwapchainCreateInfoKHR createSwapchainInfo{};
        createSwapchainInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        createSwapchainInfo.surface = surface;
        createSwapchainInfo.minImageCount = imageCount;
        createSwapchainInfo.imageFormat = surfaceFormat.format;
        createSwapchainInfo.imageColorSpace = surfaceFormat.colorSpace;
        createSwapchainInfo.imageExtent = extent;
        createSwapchainInfo.imageArrayLayers = 1;
        createSwapchainInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            (swapChainSupport.capabilities.supportedUsageFlags & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
        transferable = createSwapchainInfo.imageUsage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        const auto& queueIndices = window->vkQueueIndices();
        const uint32_t queueFamilyIndices[] = {queueIndices.graphicsFamily.value(), queueIndices.presentFamily.value()};
        if (queueIndices.graphicsFamily != queueIndices.presentFamily) {
            createSwapchainInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            createSwapchainInfo.queueFamilyIndexCount = 2;
            createSwapchainInfo.pQueueFamilyIndices = queueFamilyIndices;
        } else {
            createSwapchainInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
            createSwapchainInfo.queueFamilyIndexCount = 0; // Optional
            createSwapchainInfo.pQueueFamilyIndices = nullptr; // Optional
        }
        createSwapchainInfo.preTransform = swapChainSupport.capabilities.currentTransform;
        constexpr VkCompositeAlphaFlagBitsKHR alphaModes[] = {
            VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        };
        for (auto mode : alphaModes) {
            if (swapChainSupport.capabilities.supportedCompositeAlpha & mode) {
                createSwapchainInfo.compositeAlpha = mode;
                break;
            }
        }
        createSwapchainInfo.presentMode = presentMode;
        createSwapchainInfo.clipped = VK_TRUE;
        if (retiredSwapchain == nullptr)
            createSwapchainInfo.oldSwapchain = VK_NULL_HANDLE;
        else
            createSwapchainInfo.oldSwapchain = retiredSwapchain->vkSwapchain();
        auto device = window->vkDevice;
        guard_config("creating swapchain", vkCreateSwapchainKHR(device, &createSwapchainInfo, nullptr, &swapChain));
        VkResult imageResult;
        do {
            guard_config("counting swapchain images",
                         vkGetSwapchainImagesKHR(device, swapChain, &imageCount, nullptr));
            swapChainImages.resize(imageCount);
            imageResult = vkGetSwapchainImagesKHR(device, swapChain, &imageCount, swapChainImages.data());
            guard_config("retrieving swapchain images", imageResult);
        } while (imageResult == VK_INCOMPLETE);
        swapChainImages.resize(imageCount);
        this->swapChainImageFormat = surfaceFormat.format;
        this->swapChainExtent = extent;
        this->swapChainImageViews.resize(swapChainImages.size());
        renderFinishedSemaphores.resize(imageCount);
        presentedImages.resize(imageCount);
        VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (size_t i = 0; i < swapChainImages.size(); i++) {
            VkImageViewCreateInfo createInfo{};
            createInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            createInfo.image = swapChainImages[i];
            createInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            createInfo.format = swapChainImageFormat;
            createInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            createInfo.subresourceRange.baseMipLevel = 0;
            createInfo.subresourceRange.levelCount = 1;
            createInfo.subresourceRange.baseArrayLayer = 0;
            createInfo.subresourceRange.layerCount = 1;
            if (vkCreateImageView(device, &createInfo, nullptr, &this->swapChainImageViews[i]) != VK_SUCCESS)
               throw std::runtime_error("failed to create image views!");
            guard_config("creating swapchain image semaphore",
                         vkCreateSemaphore(device, &semaphoreInfo, nullptr, &renderFinishedSemaphores[i]));
        }
    }

    VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& availableFormats) {
        for (const auto& availableFormat : availableFormats) {
            if (availableFormat.format == VK_FORMAT_B8G8R8A8_SRGB && availableFormat.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                return availableFormat;
            }
        }
        return availableFormats[0];
    }

    VkPresentModeKHR chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& availablePresentModes) {
        for (const auto& availablePresentMode : availablePresentModes) {
            if (availablePresentMode == VK_PRESENT_MODE_MAILBOX_KHR) {
                return availablePresentMode;
            }
        }
        return VK_PRESENT_MODE_FIFO_KHR;
    }

    VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities) {
        if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        } else {
            VkExtent2D actualExtent = this->swapChainExtent;

            actualExtent.width = std::clamp(actualExtent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
            actualExtent.height = std::clamp(actualExtent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);

            return actualExtent;
        }
    }
};

ISwapchain* _newSwapchain(IVulkanWindow* window, int width, int height,
                          ISwapchain* retiredSwapchain) {
    return new VulkanSwapchain(window, width, height, retiredSwapchain);
}
