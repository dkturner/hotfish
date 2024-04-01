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
        this->outputShaderAttachments = false;
    }

    hotfish::RenderPass* renderPass() override {
        return this->internalRenderPass;
    }

    int index() const override {
        return this->subpassIndex;
    }

    void stageDependency(
        hotfish::ShaderType stageToWait,
        hotfish::Subpass* predecessor,
        hotfish::SubpassDependencyInput predecessorStageToComplete) override {
        auto prev = static_cast<VulkanSubpass*>(predecessor);
        dependencies.push_back(SubpassDependency{
            .sourcePass = static_cast<VulkanSubpass*>(predecessor),
            .sourceStage = (VkPipelineStageFlags)predecessorStageToComplete,
            .destPass = this,
            .destStage = (VkPipelineStageFlags)stageToWait
        });
        // TODO: replace this with a proper spec of stage outputs
        prev->outputShaderAttachments = true;
    }

    std::vector<SubpassDependency> dependencies;
    std::vector<int> inputAttachmentRefs;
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

    VkImageView swapchainInputAttachment(ISubpass* subpass,
                                         hotfish::PipelineAttachmentType type,
                                         int swapchainIndex) override {
        ensureFramebuffer();
        auto& inputAttachments = subpassInputAttachments[subpass->subpassIndex];
        VkImageLayout expectedLayout =
            type == hotfish::colorAttachment
                ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        for (int attachmentIndex : inputAttachments) {
            //if (attachments[attachmentIndex].finalLayout == expectedLayout)
            // TODO: THIS IS WRONG
                return framebuffers->swapchainInputAttachment(subpass, attachmentIndex,
                                                              swapchainIndex);
        }
        return VK_NULL_HANDLE;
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
        struct ImageAlloc {
            VkImage image;
            VkFormat format;
            VkImageView view;
            VmaAllocation allocation;
        };
        std::list<ImageAlloc> images;
        VkExtent2D extents;
        VkFormat imageFormat;

       public:
        VulkanRenderPass* owner;
        std::vector<VkFramebuffer> framebuffers;
        std::vector<VkImageView> attachments;
        std::map<VkAttachmentDescription*, ImageAlloc*> attMap;

        FramebufferArray(VulkanRenderPass* owner) {
            ltrace();
            this->owner = owner;
            auto swapchain = owner->window->acquireSwapchain();
            swapchain->attach(this);
            this->owner->attach(this);
            this->extents = swapchain->vkExtent();
            this->imageFormat = swapchain->vkImageFormat();
            auto extent = swapchain->vkExtent();
            for (auto& att : owner->attachments) {
                if (att.finalLayout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
                    attMap[&att] = createTransientImage(&att);
            }
            framebuffers.resize(swapchain->size());
            for (size_t i = 0; i < swapchain->size(); i++) {
                std::vector<VkImageView> attachments;
                for (auto& att : owner->attachments) {
                    VkImageView view;
                    if (att.finalLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                        view = swapchain->vkImageView(i);
                    } else {
                        auto it = attMap.find(&att);
                        view = it->second->view;
                    }
                    attachments.push_back(view);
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
        inline VkImageView swapchainInputAttachment(
            ISubpass* subpass, int attachmentIndex,
            int swapchainIndex) {
            auto attPtr = &owner->attachments[attachmentIndex];
            auto it = attMap.find(attPtr);
            if (it != attMap.end())
                return it->second->view;
            auto swapchain = owner->window->acquireSwapchain();
            return swapchain->vkImageView(swapchainIndex);
        }

        virtual ~FramebufferArray() {
            ltrace();
            static_cast<IResourceOwner*>(this)->dispose();
        }

       protected:
        void dispose(bool disposing) override {
            ltrace();
            for (auto& alloc : images) {
                if (alloc.image != nullptr) {
                    vkDestroyImageView(owner->window->vkDevice, 
                                    alloc.view, nullptr);
                    vmaDestroyImage(owner->window->allocMgr()->allocator,
                                    alloc.image, alloc.allocation);
                }
            }
            for (auto fb : framebuffers)
                vkDestroyFramebuffer(owner->window->vkDevice, fb, nullptr);
            owner->framebufferDisposed = true;
        }

       private:
        ImageAlloc* createTransientImage(VkAttachmentDescription* attachment) {
            ltrace();
            int index = attachment - owner->attachments.data();
            VkImageUsageFlags usage = owner->attachmentUsage[index];
            VkImageAspectFlags aspectFlags =
                usage == VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                    ? VK_IMAGE_ASPECT_COLOR_BIT
                    : VK_IMAGE_ASPECT_DEPTH_BIT;
            usage = usage | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
            VkImageCreateInfo imageInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .flags = 0,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = attachment->format,
                .extent{
                    .width = extents.width,
                    .height = extents.height,
                    .depth = 1,
                },
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = attachment->samples,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = attachment->initialLayout,
            };
            ImageAlloc& alloc = images.emplace_back();
            alloc.format = imageInfo.format;
            VmaAllocationCreateInfo allocInfo{};
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
            guard_config("creating transient image for render pass (vmaCreateImage)",
                vmaCreateImage(owner->resourceGroup->window->allocMgr()->allocator, &imageInfo,
                               &allocInfo, &alloc.image, &alloc.allocation,
                               nullptr));
            VkImageViewCreateInfo viewInfo{};
            viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            viewInfo.image = alloc.image;
            viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            viewInfo.format = imageInfo.format;
            viewInfo.subresourceRange.aspectMask = aspectFlags;
            viewInfo.subresourceRange.baseMipLevel = 0;
            viewInfo.subresourceRange.levelCount = 1;
            viewInfo.subresourceRange.baseArrayLayer = 0;
            viewInfo.subresourceRange.layerCount = 1;
            guard_config("creating view for transient image for render pass (vkCreateImageView)",
                vkCreateImageView(owner->resourceGroup->window->vkDevice, &viewInfo, nullptr,
                                  &alloc.view));
            return &alloc;
        }
    };

    IVulkanWindow* window;
    VkRenderPass renderPass;
    std::list<VulkanSubpass> subpasses;
    std::vector<IVulkanPipeline*> pipelines;
    std::unique_ptr<FramebufferArray> framebuffers;
    std::vector<VkAttachmentDescription> attachments;
    std::vector<VkImageUsageFlags> attachmentUsage;
    std::map<int, std::vector<int>> subpassInputAttachments;
    bool framebufferDisposed;
    bool requireSelfInput = false;
    int multisampleLevel;

    void createRenderPass() {
        ltrace();
        auto swapchain = window->swapchain();
        auto msaaSamples = getMultisampleBits(multisampleLevel);
        std::vector<VkSubpassDescription> descriptions;
        std::vector<VkSubpassDependency> dependencies;
        std::vector<VkAttachmentReference> references;
        int depCount = this->subpasses.size();
        int refCount = 2 * depCount;
        int attCount = 2;
        // first pass to count deps and refs so that we can pre-allocated the arrays
        for (auto& sp : this->subpasses) {
            for (auto& dep : sp.dependencies) {
                ++depCount;
                ++refCount;
            }
            if (sp.outputShaderAttachments)
                attCount += 2;
        }
        ++attCount;  // +1 in case we need a resolve attachment
        ++refCount;  // ditto
        attachments.reserve(attCount); 
        descriptions.reserve(this->subpasses.size());
        dependencies.reserve(depCount);
        references.reserve(refCount);
        // second pass fills out the structures
        auto colorAttachment = &attachments.emplace_back(VkAttachmentDescription{
            .format = swapchain->vkImageFormat(),
            .samples = msaaSamples,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        });
        attachmentUsage.push_back(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        auto depthAttachment = &attachments.emplace_back(VkAttachmentDescription {
            .format = window->preferredDepthFormat(),
            .samples = msaaSamples,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        });
        attachmentUsage.push_back(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
        uint32_t caIdx = 0, daIdx = 1, prevSubpass = VK_SUBPASS_EXTERNAL;
        for (auto& sp : this->subpasses) {
            auto caRef = &references.emplace_back(VkAttachmentReference {
                .attachment = caIdx,
                .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            });
            auto daRef = &references.emplace_back(VkAttachmentReference {
                .attachment = daIdx,
                .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            });
            auto& descr = descriptions.emplace_back(VkSubpassDescription {
                .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                .colorAttachmentCount = 1,
                .pColorAttachments = caRef,
                .pDepthStencilAttachment = daRef,
            });
            dependencies.emplace_back(VkSubpassDependency {
                .srcSubpass = prevSubpass,
                .dstSubpass = sp.subpassIndex,
                .srcStageMask =
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                .dstStageMask =
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                .srcAccessMask = 0,
                .dstAccessMask =
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            });
            prevSubpass = sp.subpassIndex;
            int firstInputIdx = references.size();
            for (auto& dep : sp.dependencies) {
                dependencies.emplace_back(VkSubpassDependency {
                    .srcSubpass = dep.sourcePass->subpassIndex,
                    .dstSubpass = dep.destPass->subpassIndex,
                    .srcStageMask = dep.sourceStage,
                    .dstStageMask = dep.destStage,
                    .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
                });
                int inputRefIdx = references.size();
                auto pInputs = descriptions[dep.sourcePass->subpassIndex].pColorAttachments;
                int inputCount = descriptions[dep.sourcePass->subpassIndex].colorAttachmentCount;
                int refNum = pInputs->attachment; // TODO: THIS IS WRONG
                dep.destPass->inputAttachmentRefs.push_back(refNum);
                auto inputRef = &references.emplace_back(VkAttachmentReference {
                    .attachment = (uint32_t)refNum,
                    .layout = VK_IMAGE_LAYOUT_GENERAL//SHADER_READ_ONLY_OPTIMAL,
                });
                subpassInputAttachments[sp.subpassIndex].push_back(refNum);
            }
            int inputCount = references.size() - firstInputIdx;
            if (inputCount > 0) {
                descr.pInputAttachments = &references[firstInputIdx];
                descr.inputAttachmentCount = inputCount;
            }
            if (sp.outputShaderAttachments) {
                colorAttachment->finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;//SHADER_READ_ONLY_OPTIMAL;
                colorAttachment->storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                depthAttachment->finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;//SHADER_READ_ONLY_OPTIMAL;
                depthAttachment->storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                colorAttachment = &attachments.emplace_back(VkAttachmentDescription{
                    .format = swapchain->vkImageFormat(),
                    .samples = msaaSamples,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                    .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                });
                attachmentUsage.push_back(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
                // depthAttachment = &attachments.emplace_back(VkAttachmentDescription {
                //     .format = window->preferredDepthFormat(),
                //     .samples = msaaSamples,
                //     .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                //     .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                //     .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                //     .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                //     .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                //     .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                // });
                // attachmentUsage.push_back(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
                // caIdx += 2; // TODO
                // daIdx += 2;
                caIdx = attachmentUsage.size() - 1;
            }
        }
        if (colorAttachment->samples > 1) {
            colorAttachment->finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            auto raRef = &references.emplace_back(VkAttachmentReference {
                .attachment = (uint32_t)attachments.size(),
                .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            });
            auto resolveAttachment = &attachments.emplace_back(VkAttachmentDescription {
                .format = swapchain->vkImageFormat(),
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
            });
            descriptions.back().pResolveAttachments = raRef;
        }

        VkRenderPassCreateInfo renderPassInfo {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = (uint32_t)attachments.size(),
            .pAttachments = attachments.data(),
            .subpassCount = (uint32_t)descriptions.size(),
            .pSubpasses = descriptions.data(),
            .dependencyCount = (uint32_t)dependencies.size(),
            .pDependencies = dependencies.data(),
        };
        guard_config("creating render pass (vkCreateRenderPass)",
            vkCreateRenderPass(window->vkDevice, &renderPassInfo, nullptr,
                               &this->renderPass));
    }

/*
    void createRenderPassOld() {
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
        VkAttachmentReference colorAttachmentRef{
            .attachment = 0,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        VkAttachmentReference depthAttachmentRef {
            .attachment = 1,
            .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        VkAttachmentReference colorAttachmentResolveRef {
            .attachment = 2,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        VkAttachmentReference inputColorRef {
            .attachment = msaaSamples > 1 ? 2 : 0,
            .layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        VkAttachmentReference inputDepthRef {
            .attachment = 1,
            .layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        std::array<VkAttachmentReference, 2> inputRefs = {
            inputColorRef, inputDepthRef };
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
                        .srcStageMask = //spd.sourceStage,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,

                        .dstStageMask = //spd.destStage,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                        .srcAccessMask =  // TODO: better than a default here
                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                        .dstAccessMask =
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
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
                    .srcStageMask =
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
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
*/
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
