#define HOTFISH_SAUCE
#include "common.hpp"


class VulkanDrawContext : public IDrawContext {
public:
    VulkanDrawContext(IVulkanWindow* window, VkCommandPool gfxCmdPool) {
        ftrace();
        this->window = window;
        this->recording = false;
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = gfxCmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(window->vkDevice, &allocInfo, &this->renderCmdBuf) != VK_SUCCESS)
            throw std::runtime_error("failed to allocate command buffers");
        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        if (vkCreateSemaphore(window->vkDevice, &semaphoreInfo, nullptr,
                              &imageAvailableSemaphore) != VK_SUCCESS ||
            vkCreateSemaphore(window->vkDevice, &semaphoreInfo, nullptr,
                              &renderFinishedSemaphore) != VK_SUCCESS)
            throw std::runtime_error("failed to create semaphores");
        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vkCreateFence(window->vkDevice, &fenceInfo, nullptr, &inFlightFence) !=
            VK_SUCCESS)
            throw std::runtime_error("failed to create semaphores!");
    }

    virtual ~VulkanDrawContext() {
        static_cast<IResourceOwner*>(this)->dispose();
    }

    bool beginRecording() override {
        ftrace();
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

        if (vkBeginCommandBuffer(this->renderCmdBuf, &beginInfo) != VK_SUCCESS)
            throw std::runtime_error(
                "failed to begin recording command buffer");
        
        // set some default state
        vkCmdSetPrimitiveTopology(renderCmdBuf, VkPrimitiveTopology::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);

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

    void present() override {
        ftrace();
        guardRecordMode();
        this->recording = false;
        if (this->currentPass != nullptr) 
            vkCmdEndRenderPass(renderCmdBuf);
        if (vkEndCommandBuffer(renderCmdBuf) != VK_SUCCESS)
            throw std::runtime_error("failed to record command buffer");

        VkTimelineSemaphoreSubmitInfo timelineInfo {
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
        if (vkQueueSubmit(window->vkGraphicsQueue(), 1, &submitInfo, inFlightFence) != VK_SUCCESS)
            throw std::runtime_error("failed to submit draw command buffer");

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
        this->renderSwapchain.reset();
    }

    void renderPass(hotfish::RenderPass* renderPass) override {
        ftrace();
        guardRecordMode();
        if (this->currentPass == renderPass)
            return;
        if (this->currentPass != nullptr)
            vkCmdEndRenderPass(renderCmdBuf);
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
                             VK_SUBPASS_CONTENTS_INLINE);
    }

    void pipeline(hotfish::Pipeline* pipeline) override {
        ftrace();
        guardRecordMode();
        auto pl = static_cast<IVulkanPipeline*>(pipeline);
        if (currentPass != pl->internalRenderPass)
            renderPass(pl->internalRenderPass);
        currentPipeline = pl;
        vkCmdBindPipeline(renderCmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pl->vkPipeline);
        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(extent.width);
        viewport.height = static_cast<float>(extent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(renderCmdBuf, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = extent;
        vkCmdSetScissor(renderCmdBuf, 0, 1, &scissor);
    }
    
    void descriptorSet(hotfish::set_t set, hotfish::DescriptorSet* descriptorSet) override {
        if (currentPipeline == nullptr)
            return; // TODO: error tracing
        auto ds = static_cast<IDescriptorSet*>(descriptorSet);
        auto vkDs = ds->descriptorSet(imageIndex);
        auto offsets = ds->getDynamicOffsets();
        vkCmdBindDescriptorSets(renderCmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                currentPipeline->vkPipelineLayout, 0, 1, &vkDs,
                                offsets.size(), offsets.data());
    }

    void pushConstants(const char* data, size_t size, size_t offset) override {
        if (currentPipeline == nullptr)
            return; // TODO: error tracing
        vkCmdPushConstants(renderCmdBuf, currentPipeline->vkPipelineLayout,
                           VK_SHADER_STAGE_ALL, offset, size, data);
    }

    void vertexBuffer(hotfish::binding_t binding, hotfish::Buffer* buffer, size_t offset) override {
        guardRecordMode();
        VkDeviceSize deviceOffset = offset;
        if (buffer == nullptr) {
            VkBuffer nullbuf = VK_NULL_HANDLE;
            vkCmdBindVertexBuffers(renderCmdBuf, binding, 1, &nullbuf, &deviceOffset);
        } else {
            auto vb = static_cast<IBuffer*>(buffer);
            vkCmdBindVertexBuffers(renderCmdBuf, binding, 1, &vb->vkBuffer, &deviceOffset);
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
        vkCmdBindVertexBuffers(renderCmdBuf, binding, count, bufs.data(), offsets.data());
    }

    const VkIndexType indexTypes[3] = { VK_INDEX_TYPE_UINT8_EXT, VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32 };

    void indexBuffer(hotfish::Buffer* buffer, size_t offset, hotfish::DType dtype) override {
        guardRecordMode();
        auto vb = static_cast<IBuffer*>(buffer);
        if (dtype_is_float(dtype))
            throw std::runtime_error("floating point indices are not supported");
        if ((dtype & 0x0f) > 2)
            throw std::runtime_error("64-bit indices are not supported");
        auto indexType = indexTypes[dtype & 0x0f];
        vkCmdBindIndexBuffer(renderCmdBuf, vb->vkBuffer, offset, indexType);
    }

    void primitiveTopology(hotfish::PrimitiveTopology topology) override {
        vkCmdSetPrimitiveTopology(renderCmdBuf, (VkPrimitiveTopology)topology);
    }

    void drawVertices(int vertexCount) override {
        guardRecordMode();
        vkCmdDraw(renderCmdBuf, vertexCount, 1, 0, 0);
    }

    void drawIndices(int indexCount) override {
        guardRecordMode();
        vkCmdDrawIndexed(renderCmdBuf, indexCount, 1, 0, 0, 0);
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

    inline void guardRecordMode() {
        if (!recording)
            throw std::runtime_error("DrawContext used after being presented");
    }
};

IDrawContext *_newDrawContext(IVulkanWindow *window, VkCommandPool gfxCmdPool) {
    return new VulkanDrawContext(window, gfxCmdPool);
}