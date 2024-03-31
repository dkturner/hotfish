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

class VulkanSubpass;

struct SubpassDependency {
    VulkanSubpass* sourcePass;
    VkPipelineStageFlags sourceStage;
    VulkanSubpass* destPass;
    VkPipelineStageFlags destStage;
};

class HOTFISH_LOCAL VulkanSubpass : public ISubpass {
   public:
    VulkanSubpass(IRenderPass* renderPass, int subpassIndex) {
        this->internalRenderPass = renderPass;
        this->subpassIndex = subpassIndex;
    }

    hotfish::RenderPass* renderPass() override {
        return this->internalRenderPass;
    }

    int index() const override {
        return this->subpassIndex;
    }

    void stageDependency(
        hotfish::SubpassDependencyStage stageToWait,
        hotfish::Subpass* predecessor,
        hotfish::SubpassDependencyStage predecessorStageToComplete) override {
        auto prev = static_cast<VulkanSubpass*>(predecessor);
        dependencies.push_back(SubpassDependency{
            .sourcePass = static_cast<VulkanSubpass*>(predecessor),
            .sourceStage = (VkPipelineStageFlags)predecessorStageToComplete,
            .destPass = this,
            .destStage = (VkPipelineStageFlags)stageToWait
        });
    }

    std::vector<SubpassDependency> dependencies;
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
        this->renderPass = VK_NULL_HANDLE;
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

    int subpassCount() const override { 
        return subpasses.size();
    }

    bool finalized() const override {
        return this->renderPass != VK_NULL_HANDLE;
    }

    void finalize() override {
        if (this->renderPass != VK_NULL_HANDLE)
            return;
        createRenderPass();
        createPipelines();
    }

    void ensureFinalized() override {
        if (this->renderPass == VK_NULL_HANDLE)
            finalize();
    }

    VkRenderPass vkRenderPass() override { return renderPass; }

    void ensureFramebuffer() {
        if (framebuffers == nullptr || framebufferDisposed) {
            framebuffers.reset(new FramebufferArray(this));
            for (auto p : pipelines) p->swapchainRecreated();
            framebufferDisposed = false;
        }
    }

    VkFramebuffer vkFramebuffer(int imageIndex) override {
        ensureFramebuffer();
        return framebuffers->get(imageIndex);
    }

    VkImageView swapchainColorAttachment(int imageIndex) override {
        ensureFramebuffer();
        return framebuffers->getColorAttachment(imageIndex);
    }

    VkImageView swapchainDepthAttachment(int imageIndex) override {
        ensureFramebuffer();
        return framebuffers->getDepthAttachment(imageIndex);
    }

    VkSampleCountFlagBits multisampleBits() override {
        return getMultisampleBits(multisampleLevel);
    }

    virtual ~VulkanRenderPass() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    void addPipeline(IVulkanPipeline* pipeline) override {
        this->pipelines.push_back(pipeline);
    }

   protected:
    void dispose(bool disposing) override {
        ltrace();
        vkDestroyRenderPass(window->vkDevice, renderPass, nullptr);
    }

   private:
    class FramebufferArray : public IResourceOwner {
       public:
        VulkanRenderPass* owner;
        std::vector<VkFramebuffer> framebuffers;
        std::vector<VkImageView> colorAttachments;
        std::vector<VkImageView> depthAttachments;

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
                auto color = swapchain->vkImageView(i);
                auto depth = depthImageView;  // ?? shouldn't we have multiple??
                if (owner->multisampleLevel > 0) {
                    attachments.push_back(multisampleImageView);
                    attachments.push_back(depth);
                    attachments.push_back(color);
                    colorAttachments.push_back(color);
                    depthAttachments.push_back(depth);
                } else {
                    attachments.push_back(color);
                    attachments.push_back(depth);
                    colorAttachments.push_back(color);
                    depthAttachments.push_back(depth);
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

                guard_config("creating framebuffer (vkCreateFramebuffer)",
                    vkCreateFramebuffer(owner->window->vkDevice,
                                        &framebufferInfo, nullptr,
                                        &framebuffers[i]));
            }
        }

        inline VkFramebuffer get(int index) { return framebuffers[index]; }
        inline VkImageView getColorAttachment(int index) {return colorAttachments[index]; }
        inline VkImageView getDepthAttachment(int index) {return depthAttachments[index]; }

        virtual ~FramebufferArray() {
            ltrace();
            static_cast<IResourceOwner*>(this)->dispose();
        }

       protected:
        void dispose(bool disposing) override {
            ltrace();
            if (multisampleImage != nullptr) {
                vkDestroyImageView(owner->window->vkDevice, 
                                   multisampleImageView, nullptr);
                vmaDestroyImage(owner->window->allocMgr()->allocator,
                                multisampleImage, multisampleAllocation);
            }
            vkDestroyImageView(owner->window->vkDevice, depthImageView,
                               nullptr);
            vmaDestroyImage(owner->window->allocMgr()->allocator, depthImage,
                            depthImageAllocation);
            for (auto fb : framebuffers)
                vkDestroyFramebuffer(owner->window->vkDevice, fb, nullptr);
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
            if (vkCreateImageView(owner->window->vkDevice, &viewInfo, nullptr,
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
            imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                            | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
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
            if (vkCreateImageView(owner->window->vkDevice, &viewInfo, nullptr, &depthImageView) != VK_SUCCESS)
                throw std::runtime_error("failed to create image view");
        }
    };

    IVulkanWindow* window;
    VkRenderPass renderPass;
    std::list<VulkanSubpass> subpasses;
    std::vector<IVulkanPipeline*> pipelines;
    std::unique_ptr<FramebufferArray> framebuffers;
    bool framebufferDisposed;
    bool requireSelfInput = false;
    int multisampleLevel;

    void createRenderPass() {
        ltrace();
        auto swapchain = window->swapchain();
        auto msaaSamples = getMultisampleBits(multisampleLevel);
        std::vector<VkAttachmentDescription> attachments;
        auto& colorAttachment = attachments.emplace_back(VkAttachmentDescription {
            .format = swapchain->vkImageFormat(),
            .samples = msaaSamples,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout =
                multisampleLevel > 0 ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                    : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        });
        auto& depthAttachment = attachments.emplace_back(VkAttachmentDescription {
            .format = window->preferredDepthFormat(),
            .samples = msaaSamples,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        });
        if (msaaSamples > 1) {
            attachments.emplace_back(VkAttachmentDescription {
                .format = swapchain->vkImageFormat(),
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            });
        }
        // TODO: check if we have subpasses that read from the attachment
        VkAttachmentReference colorAttachmentRef{
            .attachment = 0,
            .layout = VK_IMAGE_LAYOUT_GENERAL //VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        VkAttachmentReference depthAttachmentRef {
            .attachment = 1,
            .layout = VK_IMAGE_LAYOUT_GENERAL // VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        VkAttachmentReference colorAttachmentResolveRef {
            .attachment = 2,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        std::array<VkAttachmentReference, 2> inputRefs = {
            msaaSamples > 1 ? colorAttachmentResolveRef : colorAttachmentRef, depthAttachmentRef};
        std::vector<VkSubpassDescription> spdesc;
        std::vector<VkSubpassDependency> spdeps;
        spdesc.reserve(subpassCount());
        spdeps.reserve(subpassCount());
        std::vector<bool> hasdeps(subpasses.size());
        for (auto sp : subpasses) {
            auto& d = spdesc.emplace_back(VkSubpassDescription{
                .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                .colorAttachmentCount = 1,
                .pColorAttachments = &colorAttachmentRef,
                .pResolveAttachments =
                    multisampleLevel > 0 ? &colorAttachmentResolveRef : nullptr,
                .pDepthStencilAttachment = &depthAttachmentRef,
            });
            if (sp.dependencies.size() > 0) {
                hasdeps[sp.subpassIndex] = true;
                for (auto& spd : sp.dependencies) {
                    spdeps.emplace_back(VkSubpassDependency{
                        .srcSubpass = spd.sourcePass->subpassIndex,
                        .dstSubpass = spd.destPass->subpassIndex,
                        .srcStageMask = spd.sourceStage,
                        .dstStageMask = spd.destStage,
                        .srcAccessMask =  // TODO: better than a default here
                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                        .dstAccessMask =
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT});
                }
                d.inputAttachmentCount = 2;
                d.pInputAttachments = inputRefs.data();
                requireSelfInput = true;
            }
        }
        // completed missing dependencies in subpass dependency chain
        uint32_t prev = VK_SUBPASS_EXTERNAL;
        for (uint32_t i = 0; i < hasdeps.size(); ++ i) {
            if (!hasdeps[i]) {
                spdeps.emplace_back(VkSubpassDependency{
                    .srcSubpass = prev,
                    .dstSubpass = i,
                    .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    .dstStageMask =
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                    .srcAccessMask = 0,
                    .dstAccessMask =
                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                });
            }
            prev = i;
        }

        VkRenderPassCreateInfo renderPassInfo{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = (uint32_t)attachments.size(),
            .pAttachments = attachments.data(),
            .subpassCount = (uint32_t)spdesc.size(),
            .pSubpasses = spdesc.data(),
            .dependencyCount = (uint32_t)spdeps.size(),
            .pDependencies = spdeps.data(),
        };
        if (vkCreateRenderPass(window->vkDevice, &renderPassInfo, nullptr,
                               &this->renderPass) != VK_SUCCESS)
            throw std::runtime_error("failed to create render pass");
    }

    void createPipelines() {
        for (auto it : pipelines)
            it->construct();
    }
};

IRenderPass* _newRenderPass(IVulkanWindow* window,
                            IResourceGroup* resourceGroup,
                            int multisampleLevel) {
    return new VulkanRenderPass(window, resourceGroup, multisampleLevel);
}
