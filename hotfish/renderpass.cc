// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include <optional>
#include <map>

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

    void clearColor(const std::array<float, 4>& color) override {
        if (renderPass()->finalized())
            throw std::logic_error("cannot change the clear color of a finalized render pass");
        colorClear = color;
    }

    void stageDependency(
        hotfish::ShaderType stageToWait,
        hotfish::Subpass* predecessor,
        hotfish::SubpassDependencyInput predecessorStageToComplete) override {
        auto* prev = dynamic_cast<VulkanSubpass*>(predecessor);
        if (!prev || prev->internalRenderPass != internalRenderPass || prev->subpassIndex >= subpassIndex)
            throw std::invalid_argument("a subpass dependency requires an earlier subpass in the same render pass");
        if (renderPass()->finalized())
            throw std::logic_error("cannot change dependencies of a finalized render pass");
        dependencies.push_back(SubpassDependency{
            .sourcePass = prev,
            .sourceStage = (VkPipelineStageFlags)predecessorStageToComplete,
            .destPass = this,
            .destStage = (VkPipelineStageFlags)stageToWait
        });
        // TODO: replace this with a proper spec of stage outputs
        prev->outputShaderAttachments = true;
    }

    std::vector<SubpassDependency> dependencies;
    std::vector<int> inputAttachmentRefs;
    std::optional<std::array<float, 4>> colorClear;
};

class HOTFISH_LOCAL VulkanRenderPass : public IRenderPass {
   public:
    VulkanRenderPass(IVulkanDevice* device, int multisampleLevel, IVulkanImage* target)
        : target(target) {
        ltrace();
        this->device = device;
        this->multisampleLevel =
            std::clamp(multisampleLevel, 0, 6);
        const auto& limits = device->vkDeviceProperties()->limits;
        const auto counts = limits.framebufferColorSampleCounts & limits.framebufferDepthSampleCounts;
        while (this->multisampleLevel > 0 && !(counts & getMultisampleBits(this->multisampleLevel)))
            --this->multisampleLevel;
        this->renderPass = VK_NULL_HANDLE;
        if (target)
            dependOn(target->shared_from_this());
    }

    hotfish::Subpass* addSubpass() override {
        activeGroup();
        if (finalized())
            throw std::logic_error("cannot add a subpass to a finalized render pass");
        int index = subpasses.size();
        subpasses.push_back(VulkanSubpass(this, index));
        return &subpasses.back();
    }

    hotfish::Subpass* getSubpass(int i) override {
        if (i < 0)
            i += subpasses.size();
        if (i < 0 || i >= subpasses.size())
            return nullptr;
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
        activeGroup();
        if (target) {
            ensureFormat(target->format());
        } else {
            auto* window = dynamic_cast<IVulkanWindow*>(device);
            ensureFinalized(window ? window->swapchain() : nullptr);
        }
        for (auto pipeline : pipelines)
            pipeline->construct();
    }

    void ensureFinalized(ISwapchain* swapchain) override {
        if (!target && !swapchain)
            throw std::logic_error("rendering without presentation requires an image-backed pass");
        ensureFormat(target ? target->format() : swapchain->vkImageFormat());
    }

    void ensureFormat(VkFormat format) {
        if (renderPass != VK_NULL_HANDLE && imageFormat == format)
            return;
        // The window finishes old graphics work before starting a new generation.
        if (renderPass != VK_NULL_HANDLE) {
            for (auto pipeline : pipelines)
                pipeline->invalidate();
            framebuffers.reset();
            vkDestroyRenderPass(device->vkDevice, renderPass, nullptr);
            renderPass = VK_NULL_HANDLE;
        }
        createRenderPass(format);
        imageFormat = format;
    }

    VkRenderPass vkRenderPass() override { return renderPass; }
    IVulkanImage* targetImage() const override { return target; }

    VkFramebuffer vkFramebuffer(ISwapchain* swapchain, int imageIndex) override {
        return framebufferArray(swapchain).framebuffers.at(imageIndex);
    }

    VkImageView inputAttachmentView(ISwapchain* swapchain, int subpassIndex,
                                    hotfish::PipelineAttachmentType type,
                                    unsigned index, int imageIndex) override {
        auto it = subpassInputAttachments.find(subpassIndex);
        if (it != subpassInputAttachments.end()) {
            auto usage = type == hotfish::colorAttachment
                ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            for (int attachmentIndex : it->second) {
                if ((attachmentUsage[attachmentIndex] & usage) && index-- == 0)
                    return framebufferArray(swapchain).views.at(imageIndex).at(attachmentIndex);
            }
        }
        throw std::logic_error("render subpass does not provide the requested input attachment");
    }

    VkSampleCountFlagBits multisampleBits() override {
        return getMultisampleBits(multisampleLevel);
    }

    int sampleCount() const override {
        return static_cast<int>(getMultisampleBits(multisampleLevel));
    }

    const std::vector<VkClearValue>& attachmentClearValues() const override {
        return clearValues;
    }

    virtual ~VulkanRenderPass() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    void addPipeline(IVulkanPipeline* pipeline) override {
        pipelines.push_back(pipeline);
    }

    void removePipeline(IVulkanPipeline* pipeline) override {
        std::erase(pipelines, pipeline);
    }

protected:
    void dispose(bool disposing) override {
        ltrace();
        framebuffers.reset();
        vkDestroyRenderPass(device->vkDevice, renderPass, nullptr);
    }

private:
    class FramebufferArray : public IResourceOwner {
        struct ImageAlloc {
            VkImage image = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            VmaAllocation allocation = nullptr;
        };
        std::list<ImageAlloc> images;
        VulkanRenderPass* owner;
        VkExtent2D extent;

    public:
        const int generation;
        std::vector<VkFramebuffer> framebuffers;
        std::vector<std::vector<VkImageView>> views;

        FramebufferArray(VulkanRenderPass* owner, ISwapchain* swapchain)
            : owner(owner), extent(swapchain ? swapchain->vkExtent() : VkExtent2D{
                static_cast<uint32_t>(owner->target->width()), static_cast<uint32_t>(owner->target->height())}),
              generation(swapchain ? swapchain->id : 0) {
            try {
                const auto layers = owner->target ? owner->target->layerCount() : 0;
                const auto count = swapchain ? swapchain->size() : layers * owner->device->publicDevice()->frameSlotCount();
                framebuffers.resize(count);
                views.resize(count);
                for (uint32_t i = 0; i < count; ++i) {
                    auto& attachments = views[i];
                    for (size_t j = 0; j < owner->attachments.size(); ++j) {
                        const auto& attachment = owner->attachments[j];
                        VkImageView view;
                        if (swapchain && attachment.finalLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
                            view = swapchain->vkImageView(i);
                        else if (!swapchain && j == owner->targetAttachment)
                            view = createTargetView(i % layers);
                        else
                            view = createTransientImage(attachment);
                        attachments.push_back(view);
                    }
                    VkFramebufferCreateInfo info{
                        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                        .renderPass = owner->renderPass,
                        .attachmentCount = static_cast<uint32_t>(attachments.size()),
                        .pAttachments = attachments.data(),
                        .width = extent.width,
                        .height = extent.height,
                        .layers = 1,
                    };
                    guard_config("creating a framebuffer",
                                 vkCreateFramebuffer(owner->device->vkDevice, &info, nullptr, &framebuffers[i]));
                }
                if (swapchain)
                    swapchain->attach(this);
            } catch (...) {
                IResourceOwner::dispose();
                throw;
            }
        }

        ~FramebufferArray() override { IResourceOwner::dispose(); }

    protected:
        void dispose(bool disposing) override {
            auto* device = owner->device;
            for (auto framebuffer : framebuffers)
                vkDestroyFramebuffer(device->vkDevice, framebuffer, nullptr);
            for (const auto& allocation : images) {
                vkDestroyImageView(device->vkDevice, allocation.view, nullptr);
                if (allocation.image != VK_NULL_HANDLE)
                    vmaDestroyImage(device->allocMgr()->allocator, allocation.image, allocation.allocation);
            }
        }

       private:
        VkImageView createTargetView(uint32_t layer) {
            auto& view = images.emplace_back().view;
            VkImageViewCreateInfo info{
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = owner->target->vkImage,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = owner->target->format(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, layer, 1},
            };
            guard_config("creating a render target view",
                vkCreateImageView(owner->device->vkDevice, &info, nullptr, &view));
            return view;
        }

        VkImageView createTransientImage(const VkAttachmentDescription& attachment) {
            ltrace();
            int index = &attachment - owner->attachments.data();
            VkImageUsageFlags usage = owner->attachmentUsage[index];
            VkImageAspectFlags aspectFlags =
                (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
                    ? VK_IMAGE_ASPECT_COLOR_BIT
                    : VK_IMAGE_ASPECT_DEPTH_BIT;
            usage = usage | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
            VkImageCreateInfo imageInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .flags = 0,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = attachment.format,
                .extent{
                    .width = extent.width,
                    .height = extent.height,
                    .depth = 1,
                },
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = attachment.samples,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = attachment.initialLayout,
            };
            ImageAlloc& alloc = images.emplace_back();
            VmaAllocationCreateInfo allocInfo{};
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
            guard_config("creating transient image for render pass (vmaCreateImage)",
                vmaCreateImage(owner->device->allocMgr()->allocator, &imageInfo,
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
                vkCreateImageView(owner->device->vkDevice, &viewInfo, nullptr,
                                  &alloc.view));
            return alloc.view;
        }
    };

    IVulkanDevice* device;
    VkRenderPass renderPass;
    std::list<VulkanSubpass> subpasses;
    std::vector<IVulkanPipeline*> pipelines;
    std::unique_ptr<FramebufferArray> framebuffers;
    std::vector<VkAttachmentDescription> attachments;
    std::vector<VkImageUsageFlags> attachmentUsage;
    std::vector<VkClearValue> clearValues;
    std::map<int, std::vector<int>> subpassInputAttachments;
    VkFormat imageFormat = VK_FORMAT_UNDEFINED;
    IVulkanImage* const target;
    uint32_t targetAttachment = 0;
    bool requireSelfInput = false;
    int multisampleLevel;

    FramebufferArray& framebufferArray(ISwapchain* swapchain) {
        if (!framebuffers || (!target && framebuffers->generation != swapchain->id)) {
            framebuffers.reset();
            framebuffers = std::make_unique<FramebufferArray>(this, target ? nullptr : swapchain);
        }
        return *framebuffers;
    }

    void createRenderPass(VkFormat format) {
        ltrace();
        if (subpasses.empty())
            throw std::logic_error("a render pass requires at least one subpass");
        attachments.clear();
        attachmentUsage.clear();
        clearValues = {{.color = {{0, 0, 0, 1}}}, {.depthStencil = {1, 0}}};
        subpassInputAttachments.clear();
        for (auto& subpass : subpasses)
            subpass.inputAttachmentRefs.clear();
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
            .format = format,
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
            .format = device->preferredDepthFormat(),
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
        bool firstUseOfColor = true;
        for (auto& sp : this->subpasses) {
            if (sp.colorClear) {
                if (!firstUseOfColor)
                    throw std::logic_error("a subpass can only clear a new color attachment");
                colorAttachment->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                if (caIdx >= clearValues.size())
                    clearValues.resize(caIdx + 1);
                std::copy(sp.colorClear->begin(), sp.colorClear->end(), clearValues[caIdx].color.float32);
            }
            firstUseOfColor = sp.outputShaderAttachments;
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
                    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                .dstStageMask =
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                .srcAccessMask =
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstAccessMask =
                    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                // Framebuffer reuse must wait for earlier writes before transitioning attachments.
                .dependencyFlags = prevSubpass == VK_SUBPASS_EXTERNAL ? 0u : VK_DEPENDENCY_BY_REGION_BIT,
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
                    .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
                });
                auto refNum = descriptions.at(dep.sourcePass->subpassIndex).pColorAttachments[0].attachment;
                dep.destPass->inputAttachmentRefs.push_back(refNum);
                references.emplace_back(VkAttachmentReference {
                    .attachment = refNum,
                    .layout = VK_IMAGE_LAYOUT_GENERAL,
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
                    .format = format,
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
                .format = format,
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
        if (target) {
            targetAttachment = caIdx;
            colorAttachment->initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorAttachment->finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }

        // An attachment referenced again after an intervening subpass must be
        // preserved across that subpass. The Canvas layer and scene use this.
        std::vector<std::vector<uint32_t>> preserve(descriptions.size());
        std::vector<int> lastUse(attachments.size(), -1);
        for (int i = 0; i < static_cast<int>(descriptions.size()); ++i) {
            auto use = [&](uint32_t index) {
                auto& last = lastUse[index];
                if (last >= 0)
                    for (int gap = last + 1; gap < i; ++gap)
                        preserve[gap].push_back(index);
                last = i;
            };
            const auto& sp = descriptions[i];
            use(sp.pColorAttachments[0].attachment);
            use(sp.pDepthStencilAttachment->attachment);
            for (unsigned input = 0; input < sp.inputAttachmentCount; ++input)
                use(sp.pInputAttachments[input].attachment);
        }
        for (size_t i = 0; i < descriptions.size(); ++i) {
            descriptions[i].preserveAttachmentCount = preserve[i].size();
            descriptions[i].pPreserveAttachments = preserve[i].data();
        }

        // A later subpass can be the first to touch the presentation image.
        // Its initial layout transition must wait for the acquire semaphore.
        for (uint32_t i = 0; i < descriptions.size(); ++i) {
            auto& subpass = descriptions[i];
            auto* color = subpass.pColorAttachments;
            auto* resolve = subpass.pResolveAttachments;
            if (attachments[color->attachment].finalLayout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR &&
                (!resolve || attachments[resolve->attachment].finalLayout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR))
                continue;
            dependencies.push_back({
                .srcSubpass = VK_SUBPASS_EXTERNAL,
                .dstSubpass = i,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            });
            break;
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
            vkCreateRenderPass(device->vkDevice, &renderPassInfo, nullptr,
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
};

IRenderPass* _newRenderPass(IVulkanDevice* device, int multisampleLevel, IVulkanImage* target) {
    return new VulkanRenderPass(device, multisampleLevel, target);
}
