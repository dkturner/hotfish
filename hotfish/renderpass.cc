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
        this->renderPass = createRenderPass();
    }

    hotfish::Subpass* addSubpass() override {
        int index = subpasses.size();
        subpasses.push_back(VulkanSubpass(this, index));
        return &subpasses.back();
    }

    VkRenderPass vkRenderPass() override {
        return renderPass;
    }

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
                auto extent = swapchain->vkExtent();
                framebuffers.resize(swapchain->size());
                for (size_t i = 0; i < swapchain->size(); i++) {
                  VkImageView attachments[] = {swapchain->vkImageView(i)};

                  VkFramebufferCreateInfo framebufferInfo{};
                  framebufferInfo.sType =
                      VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                  framebufferInfo.renderPass = owner->renderPass;
                  framebufferInfo.attachmentCount = 1;
                  framebufferInfo.pAttachments = attachments;
                  framebufferInfo.width = extent.width;
                  framebufferInfo.height = extent.height;
                  framebufferInfo.layers = 1;

                  if (vkCreateFramebuffer(owner->window->vkDevice(),
                                          &framebufferInfo, nullptr,
                                          &framebuffers[i]) != VK_SUCCESS)
                    throw std::runtime_error("failed to create framebuffer");
                }
            }

            inline VkFramebuffer get(int index) {
                return framebuffers[index];
            }

            virtual ~FramebufferArray() {
                static_cast<IResourceOwner*>(this)->dispose();
            }

        protected:
            void dispose(bool disposing) override {
                for (auto fb : framebuffers)
                    vkDestroyFramebuffer(owner->window->vkDevice(), fb, nullptr);
                owner->framebuffers = nullptr;
            }
    };

    IVulkanWindow* window;
    VkRenderPass renderPass;
    std::list<VulkanSubpass> subpasses;
    std::unique_ptr<FramebufferArray> framebuffers;

    VkRenderPass createRenderPass()
    {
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
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorAttachmentRef;
        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.srcAccessMask = 0;
        dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        renderPassInfo.attachmentCount = 1;
        renderPassInfo.pAttachments = &colorAttachment;
        renderPassInfo.subpassCount = 1;
        renderPassInfo.pSubpasses = &subpass;
        renderPassInfo.dependencyCount = 1;
        renderPassInfo.pDependencies = &dependency;
        VkRenderPass renderPass;
        if (vkCreateRenderPass(window->vkDevice(), &renderPassInfo, nullptr, &renderPass) != VK_SUCCESS)
            throw std::runtime_error("failed to create render pass");
        return renderPass;
    }
};

IRenderPass* _newRenderPass(IVulkanWindow* window, IResourceGroup* resourceGroup) {
    return new VulkanRenderPass(window, resourceGroup);
}
