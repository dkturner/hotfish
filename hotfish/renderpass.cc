#define HOTFISH_SAUCE
#include "common.hpp"

class VulkanSubpass : public ISubpass {
   public:
    VulkanSubpass(IRenderPass* renderPass, int subpassIndex) {
        this->renderPass = renderPass;
        this->subpassIndex = subpassIndex;
    }
};

class VulkanRenderPass : public IRenderPass {
   public:
    VulkanRenderPass(IVulkanWindow* window, IResourceGroup* resourceGroup) {
        this->resourceGroup = resourceGroup;
        this->window = window;
        createRenderPass();
    }

    hotfish::Subpass* addSubpass() override {
        int index = subpasses.size();
        subpasses.push_back(VulkanSubpass(this, index));
        return &subpasses.back();
    }

    VkRenderPass vkRenderPass() override { return renderPass; }

    VkFramebuffer vkFramebuffer(int imageIndex) override {
        if (framebuffers == nullptr)
            framebuffers.reset(new FramebufferArray(this));
        return framebuffers->get(imageIndex);
    }

    virtual ~VulkanRenderPass() {
        static_cast<IResourceOwner*>(this)->dispose();
    }

   protected:
    void dispose(bool disposing) override {
        vkDestroyRenderPass(window->vkDevice(), renderPass, nullptr);
    }

   private:
    class FramebufferArray : public IResourceOwner {
       public:
        VulkanRenderPass* owner;
        ISwapchain* swapchain;
        std::vector<VkFramebuffer> framebuffers;

        FramebufferArray(VulkanRenderPass* owner) {
            this->owner = owner;
            this->swapchain = owner->window->swapchain();
            this->owner->attach(this);
            this->swapchain->attach(this);
            createDepthImage();
            auto extent = swapchain->vkExtent();
            framebuffers.resize(swapchain->size());
            for (size_t i = 0; i < swapchain->size(); i++) {
                std::array<VkImageView, 2> attachments = {
                    swapchain->vkImageView(i), depthImageView};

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
            static_cast<IResourceOwner*>(this)->dispose();
        }

       protected:
        void dispose(bool disposing) override {
            vkDestroyImageView(owner->window->vkDevice(), depthImageView,
                               nullptr);
            vmaDestroyImage(owner->window->allocMgr()->allocator, depthImage,
                            depthImageAllocation);
            for (auto fb : framebuffers)
                vkDestroyFramebuffer(owner->window->vkDevice(), fb, nullptr);
            owner->framebuffers = nullptr;
        }

       private:
        VkImage depthImage;
        VmaAllocation depthImageAllocation;
        VkImageView depthImageView;

        void createDepthImage() {
            auto extents = swapchain->vkExtent();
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
            imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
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

    void createRenderPass() {
        auto swapchain = window->swapchain();
        VkAttachmentDescription colorAttachment{};
        colorAttachment.format = swapchain->vkImageFormat();
        colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        colorAttachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        VkAttachmentReference colorAttachmentRef{};
        colorAttachmentRef.attachment = 0;
        colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentDescription depthAttachment{};
        depthAttachment.format = window->preferredDepthFormat();
        depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference depthAttachmentRef{};
        depthAttachmentRef.attachment = 1;
        depthAttachmentRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorAttachmentRef;
        subpass.pDepthStencilAttachment = &depthAttachmentRef;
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
        VkAttachmentDescription attachments[] = {colorAttachment, depthAttachment};
        VkRenderPassCreateInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        renderPassInfo.attachmentCount = 2;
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
                            IResourceGroup* resourceGroup) {
    return new VulkanRenderPass(window, resourceGroup);
}
