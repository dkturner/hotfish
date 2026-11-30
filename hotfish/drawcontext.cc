#define HOTFISH_SAUCE
#include "common.hpp"


class VulkanDrawContext : public IDrawContext {
public:
    VulkanDrawContext(IVulkanWindow* window, VkCommandPool gfxCmdPool) {
        ftrace();
        this->window = window;
        this->recording = false;
        this->gfxCmdPool = gfxCmdPool;
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = gfxCmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        guard_config("allocating command buffers (vkAllocateCommandBuffers)",
            vkAllocateCommandBuffers(window->vkDevice, &allocInfo, &this->renderCmdBuf));
        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        guard_config("creating semaphore (vkCreateSemaphore)",
            vkCreateSemaphore(window->vkDevice, &semaphoreInfo, nullptr,
                              &imageAvailableSemaphore));
        guard_config("creating semaphore (vkCreateSemaphore)",
            vkCreateSemaphore(window->vkDevice, &semaphoreInfo, nullptr,
                              &renderFinishedSemaphore));
        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        guard_config("creating fence (vkCreateFence)",
            vkCreateFence(window->vkDevice, &fenceInfo, nullptr, &inFlightFence));
    }

    virtual ~VulkanDrawContext() {
        static_cast<IResourceOwner*>(this)->dispose();
    }

    int swapchainIndex() const override {
        return imageIndex;
    }

    std::chrono::high_resolution_clock::time_point timestamp() const override {
        return t_frame;
    }

    bool beginRecording() override {
        ftrace();
        this->t_frame = std::chrono::high_resolution_clock::now();
        this->currentPass = nullptr;
        vkWaitForFences(window->vkDevice, 1, &inFlightFence, VK_TRUE, UINT64_MAX);
        this->renderSwapchain = window->acquireSwapchain();
        this->extent = renderSwapchain->vkExtent();
        auto result = vkAcquireNextImageKHR(
            window->vkDevice, renderSwapchain->vkSwapchain(), UINT64_MAX,
            imageAvailableSemaphore, VK_NULL_HANDLE, &imageIndex);
        //if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
        if (result != VK_SUCCESS)
            return false;
        vkResetFences(window->vkDevice, 1, &inFlightFence);
        vkResetCommandBuffer(renderCmdBuf, 0);
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = 0;                   // Optional
        beginInfo.pInheritanceInfo = nullptr;  // Optional

        guard_config("starting command buffer (vkBeginCommandBuffer)",
            vkBeginCommandBuffer(this->renderCmdBuf, &beginInfo));
        flushSecondaryBuffers();
        
        // set some default state
        vkCmdSetPrimitiveTopology(renderCmdBuf, VkPrimitiveTopology::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        currentSubpass = 0;

        this->recording = true;
        waitSemaphores.clear();
        waitSemaphores.push_back(imageAvailableSemaphore);
        waitValues.clear();
        waitValues.push_back(1);
        waitStages.push_back(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        signalSemaphores.clear();
        signalSemaphores.push_back(renderFinishedSemaphore);
        signalValues.clear();
        signalValues.push_back(1);
        return true;
    }

    void finalizeRenderPass() {
        auto& passBufs = secondaryBuffers[currentPass];
        for (int i = 0; i < passBufs.size(); ++ i) {
            if (!passBufs[i].initialized) {
                auto buf = subpassBuffer();
            }
            vkEndCommandBuffer(passBufs[i].buffer);
            vkCmdExecuteCommands(renderCmdBuf, 1, &passBufs[i].buffer);
            if (i != passBufs.size() - 1)
                vkCmdNextSubpass(renderCmdBuf, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        }
        vkCmdEndRenderPass(renderCmdBuf);
    }

    void present() override {
        ftrace();
        guardRecordMode();
        if (this->currentPass != nullptr) 
            finalizeRenderPass();
        this->recording = false;
        guard_config("ending command buffer (vkEndCommandBuffer)",
            vkEndCommandBuffer(renderCmdBuf));

        VkTimelineSemaphoreSubmitInfo timelineInfo{
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .waitSemaphoreValueCount = (uint32_t)waitValues.size(),
            .pWaitSemaphoreValues = waitValues.data(),
            .signalSemaphoreValueCount = (uint32_t)signalValues.size(),
            .pSignalSemaphoreValues = signalValues.data(),
        };
        VkSubmitInfo submitInfo{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &timelineInfo,
            .waitSemaphoreCount = (uint32_t)waitSemaphores.size(),
            .pWaitSemaphores = waitSemaphores.data(),
            .pWaitDstStageMask = waitStages.data(),
            .commandBufferCount = 1,
            .pCommandBuffers = &renderCmdBuf,
            .signalSemaphoreCount = (uint32_t)signalSemaphores.size(),
            .pSignalSemaphores = signalSemaphores.data(),
        };
        if (vkQueueSubmit(window->vkGraphicsQueue(), 1, &submitInfo,
                          inFlightFence) != VK_SUCCESS)
            throw std::runtime_error("failed to submit draw command buffer");

        if (renderSwapchain->valid) {
            VkPresentInfoKHR presentInfo{};
            presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            presentInfo.waitSemaphoreCount = 1;
            presentInfo.pWaitSemaphores = signalSemaphores.data();
            VkSwapchainKHR swapChains[] = { renderSwapchain->vkSwapchain() };
            presentInfo.swapchainCount = 1;
            presentInfo.pSwapchains = swapChains;
            presentInfo.pImageIndices = &imageIndex;
            presentInfo.pResults = nullptr;  // Optional
            auto result = vkQueuePresentKHR(window->vkPresentQueue(), &presentInfo);
            if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
                window->invalidateSwapchain();
        }
        this->renderSwapchain.reset();
    }

    void renderPass(hotfish::RenderPass* renderPass) override {
        ftrace();
        guardRecordMode();
        if (this->currentPass == renderPass)
            return;
        if (this->currentPass != nullptr)
            finalizeRenderPass();
        this->currentPass = static_cast<IRenderPass*>(renderPass);
        this->currentPass->ensureFinalized();
        VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = currentPass->vkRenderPass();
        renderPassInfo.framebuffer = currentPass->vkFramebuffer(imageIndex);
        renderPassInfo.renderArea.offset = {0, 0};
        renderPassInfo.renderArea.extent = extent;

        std::array<VkClearValue, 2> clearValues;
        clearValues[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        clearValues[1].depthStencil = {1.0f, 0};
        renderPassInfo.clearValueCount = clearValues.size();
        renderPassInfo.pClearValues = clearValues.data();
        vkCmdBeginRenderPass(renderCmdBuf, &renderPassInfo,
                             VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    }

    void pipeline(hotfish::Pipeline* pipeline) override {
        ftrace();
        guardRecordMode();
        auto pl = static_cast<IVulkanPipeline*>(pipeline);
        if (currentPass != pl->internalRenderPass)
            renderPass(pl->internalRenderPass);
        currentPipeline = pl;
        currentSubpass = pl->subpassIndex;
        auto cmdBuf = subpassBuffer();  //!
        // TODO: optimization possible here, we may have switched
        // subpass, and the pipeline we're binding may already be
        // bound on that subpass. In fact this is very likely.
        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pl->vkPipeline);
        vkCmdSetPrimitiveTopology(cmdBuf, pl->topology);
        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(extent.width);
        viewport.height = static_cast<float>(extent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(cmdBuf, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = extent;
        vkCmdSetScissor(cmdBuf, 0, 1, &scissor);
    }
    
    void descriptorSet(hotfish::set_t set, hotfish::DescriptorSet* descriptorSet) override {
        if (currentPipeline == nullptr)
            return; // TODO: error tracing
        auto ds = static_cast<IDescriptorSet*>(descriptorSet);
        auto vkDs = ds->descriptorSet(imageIndex);
        auto& offsets = ds->getDynamicOffsets(this->imageIndex);
        vkCmdBindDescriptorSets(subpassBuffer(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                currentPipeline->vkPipelineLayout, set, 1, &vkDs,
                                offsets.size(), offsets.data());
    }

    void pushConstants(const char* data, size_t size, size_t offset) override {
        if (currentPipeline == nullptr)
            return; // TODO: error tracing
        vkCmdPushConstants(subpassBuffer(), currentPipeline->vkPipelineLayout,
                           VK_SHADER_STAGE_ALL, offset, size, data);
    }

    void vertexBuffer(hotfish::binding_t binding, hotfish::Buffer* buffer, size_t offset) override {
        guardRecordMode();
        VkDeviceSize deviceOffset = offset;
        if (buffer == nullptr) {
            VkBuffer nullbuf = VK_NULL_HANDLE;
            vkCmdBindVertexBuffers(subpassBuffer(), binding, 1, &nullbuf, &deviceOffset);
        } else {
            auto vb = static_cast<IBuffer*>(buffer);
            vkCmdBindVertexBuffers(subpassBuffer(), binding, 1, &vb->vkBuffer, &deviceOffset);
        }
    }

    void vertexBuffers(hotfish::binding_t binding, const hotfish::BufferRegion* buffers, size_t count) override {
        guardRecordMode();
        std::vector<VkBuffer> bufs;
        std::vector<VkDeviceSize> offsets;
        bufs.reserve(count);
        offsets.reserve(count);
        for (int i = 0; i < count; ++ i) {
            if (buffers[i].buffer == nullptr) {
                bufs.push_back(VK_NULL_HANDLE);
                offsets.push_back(0);
            } else {
                auto vb = static_cast<IBuffer*>(buffers[i].buffer);
                bufs.push_back(vb->vkBuffer);
                offsets.push_back(buffers[i].byteOffset);
            }
        }
        vkCmdBindVertexBuffers(subpassBuffer(), binding, count, bufs.data(), offsets.data());
    }

    const VkIndexType indexTypes[3] = { VK_INDEX_TYPE_UINT8_EXT, VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32 };

    void indexBuffer(hotfish::Buffer* buffer, size_t offset, hotfish::DType dtype) override {
        guardRecordMode();
        auto vb = static_cast<IBuffer*>(buffer);
        if (dtype_is_float(dtype))
            throw std::runtime_error("floating point indices are not supported");
        if ((int(dtype) & 0x0f) > 2)
            throw std::runtime_error("64-bit indices are not supported");
        auto indexType = indexTypes[int(dtype) & 0x0f];
        vkCmdBindIndexBuffer(subpassBuffer(), vb->vkBuffer, offset, indexType);
    }

    void primitiveTopology(hotfish::PrimitiveTopology topology) override {
        vkCmdSetPrimitiveTopology(subpassBuffer(), (VkPrimitiveTopology)topology);
    }

    void drawVertices(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) override {
        guardRecordMode();
        vkCmdDraw(subpassBuffer(), vertexCount, instanceCount, firstVertex, firstInstance);
    }

    void drawIndices(uint32_t indexCount) override {
        guardRecordMode();
        vkCmdDrawIndexed(subpassBuffer(), indexCount, 1, 0, 0, 0);
    }

    void wait(hotfish::Semaphore* semaphore, uint64_t value) override {
        waitStages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        waitSemaphores.push_back(static_cast<ISemaphore*>(semaphore)->vkSemaphore);
        waitValues.push_back(value);
    }

    void signal(hotfish::Semaphore* semaphore, uint64_t value) override {
        signalSemaphores.push_back(static_cast<ISemaphore*>(semaphore)->vkSemaphore);
        signalValues.push_back(value);
    }

   protected:
    void dispose(bool disposing) override {
        vkDestroySemaphore(window->vkDevice, imageAvailableSemaphore, nullptr);
        vkDestroySemaphore(window->vkDevice, renderFinishedSemaphore, nullptr);
        vkDestroyFence(window->vkDevice, inFlightFence, nullptr);
    }

private:
    struct SecondaryBuffer {
        VkCommandBuffer buffer;
        bool initialized;
    };

    IVulkanWindow* window;
    VkCommandBuffer renderCmdBuf;
    bool recording;
    VkExtent2D extent;
    VkSemaphore imageAvailableSemaphore;
    VkSemaphore renderFinishedSemaphore;
    VkFence inFlightFence;
    std::shared_ptr<ISwapchain> renderSwapchain;
    std::vector<VkSemaphore> waitSemaphores;
    std::vector<VkSemaphore> signalSemaphores;
    std::vector<uint64_t> waitValues;
    std::vector<uint64_t> signalValues;
    std::vector<VkPipelineStageFlags> waitStages;
    std::map<IRenderPass*, std::vector<SecondaryBuffer>> secondaryBuffers;
    VkCommandPool gfxCmdPool;
    int currentSubpass;
    std::chrono::high_resolution_clock::time_point t_frame;

    inline VkCommandBuffer subpassBuffer() {
        return getSubpassBuffer(currentSubpass);
    }

    inline void flushSecondaryBuffers() {
        for (auto& it : secondaryBuffers) {
            for (int i = 0; i < it.second.size(); ++ i) {
                vkResetCommandBuffer(it.second[i].buffer, 0);
                it.second[i].initialized = false;
            }
        }
    }

    inline VkCommandBuffer getSubpassBuffer(int subpassIndex) {
        guardRecordMode();
        auto& buffers = secondaryBuffers[currentPass];
        while (subpassIndex + 1 > buffers.size()) {
            size_t i = buffers.size();
            VkCommandBufferAllocateInfo allocInfo {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = gfxCmdPool,
                .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                .commandBufferCount = 1,
            };
            VkCommandBuffer newBuf;
            guard_config(
                "allocating command buffers (vkAllocateCommandBuffers)",
                vkAllocateCommandBuffers(window->vkDevice, &allocInfo,
                                         &newBuf));
            buffers.emplace_back(SecondaryBuffer {
                .buffer = newBuf,
                .initialized = false
            });
        }
        auto& buf = buffers[subpassIndex];
        if (!buf.initialized) {
            auto inheritance = VkCommandBufferInheritanceInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
                .renderPass = currentPass->vkRenderPass(),
                .subpass = (uint32_t)subpassIndex,
                .framebuffer = VK_NULL_HANDLE,  // TODO: should be able to fill
                                                // this, improve performance
            };
            auto beginInfo = VkCommandBufferBeginInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                .pInheritanceInfo = &inheritance,
            };
            vkBeginCommandBuffer(buf.buffer, &beginInfo);
            buf.initialized = true;
        }
        return buf.buffer;
    }

    inline void guardRecordMode() {
        if (!recording)
            throw std::runtime_error("DrawContext used after being presented");
    }
};

IDrawContext *_newDrawContext(IVulkanWindow *window, VkCommandPool gfxCmdPool) {
    return new VulkanDrawContext(window, gfxCmdPool);
}