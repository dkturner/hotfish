#define HOTFISH_SAUCE
#include "common.hpp"

static VkSampleCountFlagBits getMultisampleBits(int multisampleLevel) {
    switch (multisampleLevel) {
        case 0: return VK_SAMPLE_COUNT_1_BIT;
        case 1: return VK_SAMPLE_COUNT_2_BIT;
        case 2: return VK_SAMPLE_COUNT_4_BIT;
        case 3: return VK_SAMPLE_COUNT_8_BIT;
        case 4: return VK_SAMPLE_COUNT_16_BIT;
        case 5: return VK_SAMPLE_COUNT_32_BIT;
        default:
        case 6: return VK_SAMPLE_COUNT_64_BIT;
    }
}

class HOTFISH_LOCAL VulkanSubpass : public ISubpass {
   public:
    VulkanSubpass(IRenderPass* renderPass, int subpassIndex) {
        this->renderPass = renderPass;
        this->subpassIndex = subpassIndex;
    }
};

class HOTFISH_LOCAL VulkanRenderPass : public IRenderPass {
   public:
    VulkanRenderPass(IVulkanWindow* window, IResourceGroup* resourceGroup,
                     int multisampleLevel) {
        ltrace();
        this->resourceGroup = resourceGroup;
        this->window = window;
        this->multisampleLevel =
            std::clamp(multisampleLevel, 0, window->maxMultisampleLevel());
        createRenderPass();
    }

    hotfish::Subpass* addSubpass() override {
        int index = subpasses.size();
        subpasses.push_back(VulkanSubpass(this, index));
        return &subpasses.back();
    }

    hotfish::Subpass* getSubpass(int i) override {
        for (auto it = subpasses.begin(); it != subpasses.end(); ++ it)
            if (i == it->subpassIndex)
                return hotfish::future::to_address(it);
        return nullptr;
    }

    int subpassCount() override { 
        return subpasses.size();
    }

    VkRenderPass vkRenderPass() override { return renderPass; }

    VkFramebuffer vkFramebuffer(int imageIndex) override {
        if (framebuffers == nullptr || framebufferDisposed) {
            framebuffers.reset(new FramebufferArray(this));
            framebufferDisposed = false;
        }
        return framebuffers->get(imageIndex);
    }

    VkSampleCountFlagBits multisampleBits() override {
        return getMultisampleBits(multisampleLevel);
    }

    virtual ~VulkanRenderPass() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

   protected:
    void dispose(bool disposing) override {
        ltrace();
        vkDestroyRenderPass(window->vkDevice(), renderPass, nullptr);
    }

   private:
    class FramebufferArray : public IResourceOwner {
       public:
        VulkanRenderPass* owner;
        std::vector<VkFramebuffer> framebuffers;

        FramebufferArray(VulkanRenderPass* owner) {
            ltrace();
            this->owner = owner;
            auto swapchain = owner->window->acquireSwapchain();
            swapchain->attach(this);
            this->owner->attach(this);
            this->extents = swapchain->vkExtent();
            this->imageFormat = swapchain->vkImageFormat();
            this->multisampleBits = getMultisampleBits(owner->multisampleLevel);
            createMultisampleImage();
            createDepthImage();
            auto extent = swapchain->vkExtent();
            framebuffers.resize(swapchain->size());
            for (size_t i = 0; i < swapchain->size(); i++) {
                std::vector<VkImageView> attachments;
                if (owner->multisampleLevel > 0) {
                    attachments.push_back(multisampleImageView);
                    attachments.push_back(depthImageView);
                    attachments.push_back(swapchain->vkImageView(i));
                } else {
                    attachments.push_back(swapchain->vkImageView(i));
                    attachments.push_back(depthImageView);
                }

                VkFramebufferCreateInfo framebufferInfo{};
                framebufferInfo.sType =
                    VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                framebufferInfo.renderPass = owner->renderPass;
                framebufferInfo.attachmentCount = attachments.size();
                framebufferInfo.pAttachments = attachments.data();
                framebufferInfo.width = extent.width;
                framebufferInfo.height = extent.height;
                framebufferInfo.layers = 1;

                if (vkCreateFramebuffer(owner->window->vkDevice(),
                                        &framebufferInfo, nullptr,
                                        &framebuffers[i]) != VK_SUCCESS)
                    throw std::runtime_error("failed to create framebuffer");
            }
        }

        inline VkFramebuffer get(int index) { return framebuffers[index]; }

        virtual ~FramebufferArray() {
            ltrace();
            static_cast<IResourceOwner*>(this)->dispose();
        }

       protected:
        void dispose(bool disposing) override {
            ltrace();
            if (multisampleImage != nullptr) {
                vkDestroyImageView(owner->window->vkDevice(), 
                                   multisampleImageView, nullptr);
                vmaDestroyImage(owner->window->allocMgr()->allocator,
                                multisampleImage, multisampleAllocation);
            }
            vkDestroyImageView(owner->window->vkDevice(), depthImageView,
                               nullptr);
            vmaDestroyImage(owner->window->allocMgr()->allocator, depthImage,
                            depthImageAllocation);
            for (auto fb : framebuffers)
                vkDestroyFramebuffer(owner->window->vkDevice(), fb, nullptr);
            owner->framebufferDisposed = true;
        }

       private:
        VkImage depthImage;
        VmaAllocation depthImageAllocation;
        VkImageView depthImageView;
        VkImage multisampleImage;
        VmaAllocation multisampleAllocation;
        VkImageView multisampleImageView;
        VkSampleCountFlagBits multisampleBits;
        VkExtent2D extents;
        VkFormat imageFormat;

        void createMultisampleImage() {
            ltrace();
            if (owner->multisampleLevel == 0) {
                multisampleImage = nullptr;
                return;
            }
            VkImageCreateInfo imageInfo{};
            imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            imageInfo.imageType = VK_IMAGE_TYPE_2D;
            imageInfo.extent.width = extents.width;
            imageInfo.extent.height = extents.height;
            imageInfo.extent.depth = 1;
            imageInfo.mipLevels = 1;
            imageInfo.arrayLayers = 1;
            imageInfo.format = imageFormat;
            imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
            imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            imageInfo.usage = VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            imageInfo.samples = multisampleBits;
            imageInfo.flags = 0;
            VmaAllocationCreateInfo allocInfo{};
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
            if (vmaCreateImage(owner->window->allocMgr()->allocator, &imageInfo,
                               &allocInfo, &multisampleImage, &multisampleAllocation,
                               nullptr) < 0)
                throw std::runtime_error("failed to allocate image memory");
            VkImageViewCreateInfo viewInfo{};
            viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            viewInfo.image = multisampleImage;
            viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            viewInfo.format = imageInfo.format;
            viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            viewInfo.subresourceRange.baseMipLevel = 0;
            viewInfo.subresourceRange.levelCount = 1;
            viewInfo.subresourceRange.baseArrayLayer = 0;
            viewInfo.subresourceRange.layerCount = 1;
            if (vkCreateImageView(owner->window->vkDevice(), &viewInfo, nullptr,
                                  &multisampleImageView) != VK_SUCCESS)
                throw std::runtime_error("failed to create image view");
        }

        void createDepthImage() {
            ltrace();
            VkImageCreateInfo imageInfo{};
            imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            imageInfo.imageType = VK_IMAGE_TYPE_2D;
            imageInfo.extent.width = extents.width;
            imageInfo.extent.height = extents.height;
            imageInfo.extent.depth = 1;
            imageInfo.mipLevels = 1;
            imageInfo.arrayLayers = 1;
            imageInfo.format = owner->window->preferredDepthFormat();
            imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
            imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            imageInfo.samples = multisampleBits;
            imageInfo.flags = 0;
            VmaAllocationCreateInfo allocInfo{};
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
            if (vmaCreateImage(owner->window->allocMgr()->allocator, &imageInfo,
                               &allocInfo, &depthImage, &depthImageAllocation,
                               nullptr) < 0)
                throw std::runtime_error("failed to allocate image memory");
            VkImageViewCreateInfo viewInfo{};
            viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            viewInfo.image = depthImage;
            viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            viewInfo.format = imageInfo.format;
            viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            viewInfo.subresourceRange.baseMipLevel = 0;
            viewInfo.subresourceRange.levelCount = 1;
            viewInfo.subresourceRange.baseArrayLayer = 0;
            viewInfo.subresourceRange.layerCount = 1;
            if (vkCreateImageView(owner->window->vkDevice(), &viewInfo, nullptr, &depthImageView) != VK_SUCCESS)
                throw std::runtime_error("failed to create image view");
        }
    };

    IVulkanWindow* window;
    VkRenderPass renderPass;
    std::list<VulkanSubpass> subpasses;
    std::unique_ptr<FramebufferArray> framebuffers;
    bool framebufferDisposed;
    int multisampleLevel;

    void createRenderPass() {
        ltrace();
        auto swapchain = window->swapchain();
        auto msaaSamples = getMultisampleBits(multisampleLevel);
        VkAttachmentDescription colorAttachment{};
        colorAttachment.format = swapchain->vkImageFormat();
        colorAttachment.samples = msaaSamples;
        colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        colorAttachment.finalLayout =
            multisampleLevel > 0 ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                 : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        VkAttachmentReference colorAttachmentRef{};
        colorAttachmentRef.attachment = 0;
        colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentDescription depthAttachment{};
        depthAttachment.format = window->preferredDepthFormat();
        depthAttachment.samples = msaaSamples;
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference depthAttachmentRef{};
        depthAttachmentRef.attachment = 1;
        depthAttachmentRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentDescription colorAttachmentResolve{};
        colorAttachmentResolve.format = swapchain->vkImageFormat();
        colorAttachmentResolve.samples = VK_SAMPLE_COUNT_1_BIT;
        colorAttachmentResolve.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachmentResolve.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachmentResolve.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachmentResolve.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachmentResolve.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        colorAttachmentResolve.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        VkAttachmentReference colorAttachmentResolveRef{};
        colorAttachmentResolveRef.attachment = 2;
        colorAttachmentResolveRef.layout =
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorAttachmentRef;
        subpass.pDepthStencilAttachment = &depthAttachmentRef;
        subpass.pResolveAttachments = multisampleLevel > 0 ? &colorAttachmentResolveRef : nullptr;
        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask =
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dependency.srcAccessMask = 0;
        dependency.dstStageMask =
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        VkAttachmentDescription attachments[] = {
            colorAttachment, depthAttachment, colorAttachmentResolve};
        VkRenderPassCreateInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        renderPassInfo.attachmentCount = multisampleLevel > 0 ? 3 : 2;
        renderPassInfo.pAttachments = attachments;
        renderPassInfo.subpassCount = 1;
        renderPassInfo.pSubpasses = &subpass;
        renderPassInfo.dependencyCount = 1;
        renderPassInfo.pDependencies = &dependency;
        if (vkCreateRenderPass(window->vkDevice(), &renderPassInfo, nullptr,
                               &this->renderPass) != VK_SUCCESS)
            throw std::runtime_error("failed to create render pass");
    }
};

IRenderPass* _newRenderPass(IVulkanWindow* window,
                            IResourceGroup* resourceGroup,
                            int multisampleLevel) {
    return new VulkanRenderPass(window, resourceGroup, multisampleLevel);
}
