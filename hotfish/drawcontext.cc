// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "upload.hpp"
#include <hotfish/tensor.hpp>
#include <map>
#include <tuple>


class VulkanDrawContext : public IDrawContext {
public:
    VulkanDrawContext(IVulkanDevice* device, VkCommandPool gfxCmdPool) {
        ftrace();
        this->device = device;
        this->window = dynamic_cast<IVulkanWindow*>(device);
        this->recording = false;
        this->gfxCmdPool = gfxCmdPool;
        DisposalGuard cleanup;
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = gfxCmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        guard_config("allocating command buffers (vkAllocateCommandBuffers)",
            vkAllocateCommandBuffers(device->vkDevice, &allocInfo, &this->renderCmdBuf));
        cleanup.guard([=, this] { vkFreeCommandBuffers(device->vkDevice, gfxCmdPool, 1, &renderCmdBuf); });
        if (window) {
            const VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            guard_config("creating a presentation semaphore",
                         vkCreateSemaphore(device->vkDevice, &semaphoreInfo, nullptr, &imageAvailableSemaphore));
        }
        cleanup.reset();
    }

    virtual ~VulkanDrawContext() {
        static_cast<IResourceOwner*>(this)->dispose();
    }

    int swapchainIndex() const override {
        return renderSwapchain ? static_cast<int>(imageIndex) : -1;
    }

    int frameSlot() const override { return slotIndex; }
    hotfish::Device* ownerDevice() const override { return device->publicDevice(); }

    hotfish::Size2D framebufferSize() const override {
        const auto size = window ? extent : lastPassExtent;
        return {static_cast<int>(size.width), static_cast<int>(size.height)};
    }

    hotfish::Size2D renderTargetSize(const hotfish::RenderPass& pass) const override {
        const auto* internal = dynamic_cast<const IRenderPass*>(&pass);
        if (!internal || internal->activeGroup()->device != device)
            throw std::invalid_argument("render pass belongs to another device");
        if (const auto* target = internal->targetImage())
            return {target->width(), target->height()};
        if (!renderSwapchain)
            throw std::logic_error("a presentation pass requires a window frame");
        return {static_cast<int>(extent.width), static_cast<int>(extent.height)};
    }

    std::chrono::high_resolution_clock::time_point timestamp() const override {
        return t_frame;
    }

    bool beginRecording(std::shared_ptr<ISwapchain> swapchain) override {
        ftrace();
        if (recording || imageAcquired)
            throw std::logic_error("draw context still owns an acquired image");
        if (submission) {
            submission->wait();
            releaseFrame();
        }
        this->t_frame = std::chrono::high_resolution_clock::now();
        this->currentPass = nullptr;
        this->currentPipeline = nullptr;
        lastPassExtent = {};
        recordedPasses.clear();
        commands.clear();
        if (swapchain) {
            auto result = vkAcquireNextImageKHR(
                device->vkDevice, swapchain->vkSwapchain(), UINT64_MAX,
                imageAvailableSemaphore, VK_NULL_HANDLE, &imageIndex);
            if (result == VK_ERROR_OUT_OF_DATE_KHR)
                return false;
            if (result == VK_SUBOPTIMAL_KHR)
                window->invalidateSwapchain(result);
            else
                guard_config("acquiring a swapchain image", result);
            imageAcquired = true;
            renderSwapchain = std::move(swapchain);
            extent = renderSwapchain->vkExtent();
            acquiredPresentedImage = renderSwapchain->wasPresented(imageIndex);
        }
        guard_config("resetting a frame command buffer", vkResetCommandBuffer(renderCmdBuf, 0));
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = 0;                   // Optional
        beginInfo.pInheritanceInfo = nullptr;  // Optional

        guard_config("starting command buffer (vkBeginCommandBuffer)",
            vkBeginCommandBuffer(this->renderCmdBuf, &beginInfo));
        secondaryUsed = 0;
        
        // set some default state
        vkCmdSetPrimitiveTopology(renderCmdBuf, VkPrimitiveTopology::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        currentSubpass = 0;

        this->recording = true;
        waitSemaphores.clear();
        waitValues.clear();
        waitStages.clear();
        signalSemaphores.clear();
        signalValues.clear();
        if (renderSwapchain) {
            waitSemaphores.push_back(imageAvailableSemaphore);
            waitValues.push_back(0);
            waitStages.push_back(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            signalSemaphores.push_back(renderSwapchain->renderFinished(imageIndex));
            signalValues.push_back(0);
        }
        return true;
    }

    bool enableProfiling() override {
        guardRecordMode();
        if (!queries) queries = std::make_unique<FrameQueries>(*device);
        return queries->bits != 0;
    }

    void present() override { submit(); }

    std::shared_ptr<hotfish::ComputeSubmission> submit() override {
        ftrace();
        guardRecordMode();
        if (queries) queries->submitStart = std::chrono::steady_clock::now();
        endActivePass();
        const bool drewToWindow = std::ranges::any_of(recordedPasses, [](const auto& pass) { return !pass.target; });
        // A recording failure must still release the acquired presentation image.
        std::exception_ptr videoError;
        if (renderSwapchain && drewToWindow) {
            if (auto capture = device->windowCapture.lock()) {
                try { capture->captureWindow(*this, *renderSwapchain); }
                catch (...) { videoError = std::current_exception(); }
            }
        }
        if (queries) {
            // Shadow preparations may have inserted and reordered passes.
            size_t intervals = commands.size() - recordedPasses.size();
            for (const auto& pass : recordedPasses) intervals += pass.buffers.size();
            queries->begin(renderCmdBuf, intervals);
        }
        // Resolve dependencies in submission order, including work submitted while this frame was open.
        BufferAccessTracker tracker;
        for (const auto& command : commands)
            std::visit([&](const auto& operation) { write(operation, tracker); }, command);
        tracker.finishHostReads(renderCmdBuf);
        if (renderSwapchain && !drewToWindow && !acquiredPresentedImage) {
            // Frames that only render offscreen still have an acquired image to present.
            VkImageMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = renderSwapchain->vkImage(imageIndex),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            vkCmdPipelineBarrier(renderCmdBuf, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &barrier);
        }
        this->recording = false;
        guard_config("ending command buffer (vkEndCommandBuffer)",
            vkEndCommandBuffer(renderCmdBuf));

        if (auto value = UploadManager::dependency(groups)) {
            waitSemaphores.push_back(device->allocMgr()->uploads->timeline);
            waitValues.push_back(value);
            waitStages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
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
        submission = _submitFrame(*device, submitInfo, std::move(queries));
        tracker.publish();
        for (auto& commit : submittedCallbacks) commit();
        submittedCallbacks.clear();
        for (const auto& [image, layouts] : imageStates)
            image->submittedLayouts = layouts;
        imageAcquired = false;
        if (!renderSwapchain)
            return submission;

        VkSwapchainKHR swapchains[] = {renderSwapchain->vkSwapchain()};
        VkPresentInfoKHR presentInfo{
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = signalSemaphores.data(),
            .swapchainCount = 1,
            .pSwapchains = swapchains,
            .pImageIndices = &imageIndex,
        };
        VkResult result;
        {
            std::lock_guard lock(device->queueMutex);
            result = vkQueuePresentKHR(window->vkPresentQueue(), &presentInfo);
        }
        if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR)
            renderSwapchain->markPresented(imageIndex);
        if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
            window->invalidateSwapchain(result);
        else
            guard_config("presenting a swapchain image", result);
        if (videoError) std::rethrow_exception(videoError);
        return submission;
    }

    bool isRecording() const override { return recording || imageAcquired; }

    ISwapchain* swapchain() const override { return renderSwapchain.get(); }
    uint32_t framebufferIndex() const override { return recordedPasses.back().index; }

    void collectCompleted() override {
        if (submission && submission->ready())
            releaseFrame();
    }

    void retain(IResourceOwner& resource) override {
        guardRecordMode();
        // Deferred draws retained their resources when queued. Their groups may have since closed.
        if (flushingDraws)
            return;
        resource.checkAccess();
        retainGroup(resource.activeGroup());
        for (const auto& dependency : resource.dependencyGroups())
            retainGroup(dependency.lock());
    }

    RecordedCompute prepareCompute(const hotfish::ComputeDispatch& command) {
        return _prepareCompute(*device, command, descriptorPools,
                               [this](IResourceOwner& resource) { retain(resource); });
    }

    void dispatch(const hotfish::ComputeDispatch& command) override {
        guardRecordMode();
        auto compute = prepareCompute(command);
        endActivePass();
        commands.emplace_back(std::move(compute));
    }

    void recordComputeBatch(ComputeBatch batch) override {
        if (batch.commands.size() == 1 && batch.repetitions == 1) {
            dispatch(batch.commands.front());
            return;
        }
        guardRecordMode();
        auto prepared = _prepareComputeBatch(*device, batch, descriptorPools,
                                              [this](IResourceOwner& resource) { retain(resource); });
        endActivePass();
        commands.emplace_back(std::move(prepared));
    }

    void copyVideo(hotfish::Image* image, hotfish::Buffer& target, VkExtent2D size) override {
        guardRecordMode();
        finishEffects();
        auto* source = dynamic_cast<IVulkanImage*>(image);
        if (!std::ranges::any_of(recordedPasses, [source](const auto& pass) { return pass.pass->writes(source); }))
            throw std::invalid_argument("render the source in this frame before capturing video");
        auto& buffer = dynamic_cast<IBuffer&>(target);
        retain(buffer);
        endActivePass();
        commands.emplace_back(RecordedCopy{source, {size.width, size.height, 1},
            {&buffer, 0, target.size(), VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT}});
    }

    void copyToTensor(hotfish::Image& image, const hotfish::tensor::TensorView& destination) override {
        guardRecordMode();
        auto* source = dynamic_cast<IVulkanImage*>(&image);
        if (!source || !source->renderTarget || source->viewType() != VK_IMAGE_VIEW_TYPE_2D ||
            (source->format() != VK_FORMAT_R32G32B32A32_SFLOAT && source->format() != VK_FORMAT_R32_SFLOAT &&
             source->format() != VK_FORMAT_R32_SINT))
            throw std::invalid_argument("render-to-tensor requires a 2D RGBA_FLOAT32, R32_FLOAT or R32_SINT render target");
        finishEffects();
        if (!std::ranges::any_of(recordedPasses, [source](const auto& pass) { return pass.pass->writes(source); }))
            throw std::invalid_argument("render the source image in this frame before copying it to a tensor");

        destination.requireFrame(this);
        const auto width = static_cast<uint32_t>(source->width());
        const auto height = static_cast<uint32_t>(source->height());
        const bool rgba = source->format() == VK_FORMAT_R32G32B32A32_SFLOAT;
        const auto type = source->format() == VK_FORMAT_R32_SINT ? hotfish::DType::int32 : hotfish::DType::float32;
        hotfish::tensor::Shape shape{height, width};
        if (rgba) shape.push_back(4);
        if (destination.dtype() != type || !destination.isPacked() || destination.shape() != shape)
            throw std::invalid_argument(rgba ? "render-to-tensor requires a packed float32 view of shape (height, width, 4)"
                                             : "render-to-tensor requires a packed (height, width) view matching the image dtype");
        const auto region = destination.region();
        auto* buffer = dynamic_cast<IBuffer*>(region.buffer);
        if (!buffer || !buffer->usage().writable() || region.byteOffset % (rgba ? 16 : 4))
            throw std::invalid_argument(rgba ? "render-to-tensor requires a writable buffer with a 16-byte-aligned offset"
                                             : "render-to-tensor requires a writable buffer with a 4-byte-aligned offset");
        retain(*buffer);

        endActivePass();
        commands.emplace_back(RecordedCopy{source, {width, height, 1},
            {buffer, region.byteOffset, region.byteSize, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT}});
    }

    VkDescriptorSet attachmentDescriptors(
        IDescriptorSet* set, IVulkanPipeline& pipeline, std::span<const VkDescriptorPoolSize> sizes,
        const std::function<void(VkDescriptorSet)>& write) override {
        auto key = std::tuple{set, pipeline.internalRenderPass, framebufferIndex(), pipeline.subpassIndex};
        auto [it, inserted] = frameDescriptors.try_emplace(key);
        if (inserted) {
            try {
                it->second = device->transientDescriptors.allocate(
                    device->vkDevice, descriptorPools, set->layout->handle, sizes);
                write(it->second);
            } catch (...) {
                frameDescriptors.erase(it);
                throw;
            }
        }
        return it->second;
    }

    void renderPass(hotfish::RenderPass* renderPass) override {
        selectPass(renderPass, std::nullopt);
    }

    void renderPass(hotfish::RenderPass* renderPass, hotfish::CubeFace face) override {
        selectPass(renderPass, face);
    }

    void selectPass(hotfish::RenderPass* renderPass, std::optional<hotfish::CubeFace> face) {
        ftrace();
        guardRecordMode();
        auto* pass = dynamic_cast<IRenderPass*>(renderPass);
        if (!pass)
            throw std::invalid_argument("expected a render pass");
        retain(*pass);
        auto* target = pass->targetImage();
        const bool cubemap = target && target->viewType() == VK_IMAGE_VIEW_TYPE_CUBE;
        if (cubemap != face.has_value())
            throw std::invalid_argument("a cubemap pass requires a face and a 2D pass takes no face");
        const auto layer = face ? static_cast<uint32_t>(*face) : 0;
        if (target && layer >= target->layerCount())
            throw std::invalid_argument("invalid cubemap face");
        // Depth and intermediate attachments are private to each in-flight slot.
        const auto index = target ? slotIndex * target->layerCount() + layer : imageIndex;
        if (this->currentPass == pass && framebufferIndex() == index)
            return;
        finishEffects();
        if (currentPass == pass && framebufferIndex() == index) return;
        pass->ensureFinalized(swapchain());
        auto framebuffer = pass->vkFramebuffer(swapchain(), index);
        const VkExtent2D passExtent = target ? VkExtent2D{static_cast<uint32_t>(target->width()),
                                                         static_cast<uint32_t>(target->height())} : extent;
        endActivePass();
        recordedPasses.push_back({pass, target, index, layer, framebuffer, passExtent,
                                  std::vector<VkCommandBuffer>(pass->subpassCount(), VK_NULL_HANDLE), {}, {}});
        commands.emplace_back(recordedPasses.size() - 1);
        this->currentPass = pass;
        lastPassExtent = passExtent;
        currentSubpass = 0;
        graphicsBindings.clear();
        graphicsBindings.resize(pass->subpassCount());
    }

    bool subpassRecorded(hotfish::Subpass& subpass) override {
        return currentPass && static_cast<hotfish::RenderPass*>(currentPass) == subpass.renderPass() &&
               recordedPasses.back().buffers.at(subpass.index()) != VK_NULL_HANDLE;
    }

    void deferDraw(hotfish::Subpass& subpass, float priority,
                   std::function<void(hotfish::DrawContext&)> draw) override {
        guardRecordMode();
        if (currentPass != subpass.renderPass())
            renderPass(subpass.renderPass());
        graphicsBindings.at(subpass.index()).deferredDraws.push_back({priority, std::move(draw)});
    }

    void afterPass(std::function<void(hotfish::DrawContext&)> finish) override {
        if (!currentPass || passFinish) throw std::logic_error("expected one final composite per scene pass");
        passFinish = std::move(finish);
    }

    void onSubmitted(std::function<void()> commit) override {
        submittedCallbacks.push_back(std::move(commit));
    }

    void beforePass(std::function<void(hotfish::DrawContext&)> prepare) override {
        guardRecordMode();
        if (!currentPass)
            throw std::logic_error("a pass preparation requires an active render pass");
        passPreparations.push_back(std::move(prepare));
    }

    void pipeline(hotfish::Pipeline* pipeline) override {
        ftrace();
        guardRecordMode();
        auto pl = static_cast<IVulkanPipeline*>(pipeline);
        retain(*pl);
        if (currentPass != pl->internalRenderPass)
            renderPass(pl->internalRenderPass);
        if (!flushingDraws)
            flushDeferredDraws(graphicsBindings.at(pl->subpassIndex));
        pl->construct();
        currentPipeline = pl;
        currentSubpass = pl->subpassIndex;
        auto cmdBuf = subpassBuffer();  //!
        const auto passExtent = recordedPasses.back().extent;
        // TODO: optimization possible here, we may have switched
        // subpass, and the pipeline we're binding may already be
        // bound on that subpass. In fact this is very likely.
        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pl->vkPipeline);
        vkCmdSetPrimitiveTopology(cmdBuf, pl->topology);
        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(passExtent.width);
        viewport.height = static_cast<float>(passExtent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(cmdBuf, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = passExtent;
        vkCmdSetScissor(cmdBuf, 0, 1, &scissor);
    }
    
    void descriptorSet(hotfish::set_t set, hotfish::DescriptorSet* descriptorSet) override {
        guardRecordMode();
        if (currentPipeline == nullptr)
            return; // TODO: error tracing
        auto ds = static_cast<IDescriptorSet*>(descriptorSet);
        retain(*ds);
        BoundSet bound{ds, {}};
        ds->bufferReads(slotIndex, bound.reads);
        auto vkDs = ds->descriptorSet(*this, *currentPipeline);
        auto& offsets = ds->getDynamicOffsets(slotIndex);
        vkCmdBindDescriptorSets(subpassBuffer(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                currentPipeline->vkPipelineLayout, set, 1, &vkDs,
                                offsets.size(), offsets.data());
        graphicsBindings.at(currentSubpass).sets.insert_or_assign(set, std::move(bound));
    }

    void pushConstants(const char* data, size_t size, size_t offset) override {
        if (currentPipeline == nullptr)
            return; // TODO: error tracing
        vkCmdPushConstants(subpassBuffer(), currentPipeline->vkPipelineLayout,
                           VK_SHADER_STAGE_ALL, offset, size, data);
    }

    void vertexBuffer(hotfish::binding_t binding, hotfish::Buffer* buffer, size_t offset) override {
        if (buffer && offset > buffer->size())
            throw std::out_of_range("vertex buffer offset exceeds its storage");
        const hotfish::BufferRegion region{buffer, offset, buffer ? buffer->size() - offset : 0};
        vertexBuffers(binding, &region, 1);
    }

    void vertexBuffers(hotfish::binding_t binding, const hotfish::BufferRegion* buffers, size_t count) override {
        const auto command = subpassBuffer();
        std::vector<VkBuffer> bufs;
        std::vector<VkDeviceSize> offsets, sizes;
        bufs.reserve(count);
        offsets.reserve(count);
        sizes.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto& region = buffers[i];
            if (region.buffer == nullptr) {
                bufs.push_back(VK_NULL_HANDLE);
                offsets.push_back(0);
                sizes.push_back(0);
            } else {
                auto vb = static_cast<IBuffer*>(region.buffer);
                if (!vb->usage().has(hotfish::BufferUsageFlag::Vertices))
                    throw std::invalid_argument("buffer was not allocated for vertex input");
                if (region.byteOffset > vb->size() || region.byteSize > vb->size() - region.byteOffset)
                    throw std::out_of_range("vertex buffer region exceeds its storage");
                retain(*vb);
                bufs.push_back(vb->vkBuffer);
                offsets.push_back(region.byteOffset);
                sizes.push_back(region.byteSize);
            }
        }
        auto& vertices = graphicsBindings.at(currentSubpass).vertices;
        for (size_t i = 0; i < count; ++i) {
            const auto& region = buffers[i];
            if (region.buffer)
                vertices.insert_or_assign(binding + i, BufferAccess{static_cast<IBuffer*>(region.buffer),
                    region.byteOffset, region.byteSize, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT});
            else
                vertices.erase(binding + i);
        }
        // Bind the same ranges that the buffer access tracker synchronizes.
        vkCmdBindVertexBuffers2(command, binding, count, bufs.data(), offsets.data(), sizes.data(), nullptr);
    }

    const VkIndexType indexTypes[3] = { VK_INDEX_TYPE_UINT8_EXT, VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32 };

    void indexBuffer(hotfish::Buffer* buffer, size_t offset, hotfish::DType dtype) override {
        guardRecordMode();
        auto vb = static_cast<IBuffer*>(buffer);
        retain(*vb);
        if (dtype_is_float(dtype))
            throw std::runtime_error("floating point indices are not supported");
        if ((int(dtype) & 0x0f) > 2)
            throw std::runtime_error("64-bit indices are not supported");
        const auto width = int(dtype) & 0x0f;
        if (!vb->usage().has(hotfish::BufferUsageFlag::Indices))
            throw std::invalid_argument("buffer was not allocated for index input");
        if (offset % (size_t{1} << width))
            throw std::invalid_argument("index buffer offset must be aligned to its element size");
        if (offset >= vb->size())
            throw std::out_of_range("index buffer offset exceeds its storage");
        auto indexType = indexTypes[width];
        vkCmdBindIndexBuffer(subpassBuffer(), vb->vkBuffer, offset, indexType);
        graphicsBindings.at(currentSubpass).index = {vb, offset, size_t{1} << width};
    }

    void primitiveTopology(hotfish::PrimitiveTopology topology) override {
        vkCmdSetPrimitiveTopology(subpassBuffer(), (VkPrimitiveTopology)topology);
    }

    void drawVertices(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) override {
        guardRecordMode();
        trackGraphicsReads();
        vkCmdDraw(subpassBuffer(), vertexCount, instanceCount, firstVertex, firstInstance);
    }

    void drawIndices(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                     int32_t vertexOffset, uint32_t firstInstance) override {
        guardRecordMode();
        auto read = indexRead();
        const auto width = graphicsBindings.at(currentSubpass).index.elementSize;
        const auto capacity = read.size / width;
        if (firstIndex > capacity || indexCount > capacity - firstIndex)
            throw std::out_of_range("indexed draw exceeds the bound index buffer");
        if (!indexCount || !instanceCount) return;
        read.offset += firstIndex * width;
        read.size = indexCount * width;
        trackGraphicsReads();
        recordedPasses.back().reads.push_back(read);
        vkCmdDrawIndexed(subpassBuffer(), indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
    }

    void drawVerticesIndirect(hotfish::BufferRegion arguments, uint32_t drawCount, uint32_t stride,
                              hotfish::BufferRegion countBuffer) override {
        drawIndirect(false, arguments, drawCount, stride, countBuffer);
    }

    void drawIndicesIndirect(hotfish::BufferRegion arguments, uint32_t drawCount, uint32_t stride,
                             hotfish::BufferRegion countBuffer) override {
        drawIndirect(true, arguments, drawCount, stride, countBuffer);
    }

    void wait(hotfish::Semaphore* semaphore, uint64_t value) override {
        auto sem = static_cast<ISemaphore*>(semaphore);
        retain(*sem);
        waitStages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        waitSemaphores.push_back(sem->vkSemaphore);
        waitValues.push_back(value);
    }

    void signal(hotfish::Semaphore* semaphore, uint64_t value) override {
        auto sem = static_cast<ISemaphore*>(semaphore);
        retain(*sem);
        signalSemaphores.push_back(sem->vkSemaphore);
        signalValues.push_back(value);
    }

   protected:
    void dispose(bool disposing) override {
        if (imageAcquired) {
            VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo consumeAcquire{
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &imageAvailableSemaphore,
                .pWaitDstStageMask = &stage,
            };
            std::lock_guard lock(device->queueMutex);
            if (vkQueueSubmit(device->vkGraphicsQueue(), 1, &consumeAcquire, VK_NULL_HANDLE) == VK_SUCCESS)
                vkQueueWaitIdle(device->vkGraphicsQueue());
        }
        // releaseFrame() hands this frame's descriptor pools to other contexts for reuse, so the GPU
        // must be done with them. A lost device runs nothing, so a failed wait is safe to ignore.
        if (submission) {
            try {
                submission->wait();
            } catch (const std::exception&) {
            }
        }
        releaseFrame();
        vkDestroySemaphore(device->vkDevice, imageAvailableSemaphore, nullptr);
        vkFreeCommandBuffers(device->vkDevice, gfxCmdPool, 1, &renderCmdBuf);
        if (!secondaryBuffers.empty())
            vkFreeCommandBuffers(device->vkDevice, gfxCmdPool, secondaryBuffers.size(), secondaryBuffers.data());
    }

private:
    struct RecordedPass {
        IRenderPass* pass;
        IVulkanImage* target;
        uint32_t index, layer;
        VkFramebuffer framebuffer;
        VkExtent2D extent;
        std::vector<VkCommandBuffer> buffers;
        std::set<IVulkanImage*> sampledImages;
        std::vector<BufferAccess> reads;
    };

    struct RecordedCopy {
        IVulkanImage* source;
        VkExtent3D extent;
        BufferAccess destination;
    };

    struct BoundSet {
        IDescriptorSet* set;
        std::vector<BufferAccess> reads;
    };

    struct DeferredDraw {
        float priority;
        std::function<void(hotfish::DrawContext&)> draw;
    };

    struct GraphicsBindings {
        struct Index {
            IBuffer* buffer = nullptr;
            size_t offset = 0, elementSize = 0;
        } index;
        std::map<hotfish::binding_t, BufferAccess> vertices;
        std::map<hotfish::set_t, BoundSet> sets;
        std::vector<DeferredDraw> deferredDraws;
    };

    IVulkanDevice* device;
    IVulkanWindow* window;
    VkCommandBuffer renderCmdBuf;
    bool recording = false;
    bool flushingDraws = false;
    bool imageAcquired = false;
    bool acquiredPresentedImage = false;
    VkExtent2D extent{};
    VkExtent2D lastPassExtent{};
    VkSemaphore imageAvailableSemaphore = VK_NULL_HANDLE;
    std::shared_ptr<hotfish::ComputeSubmission> submission;
    std::shared_ptr<ISwapchain> renderSwapchain;
    std::vector<VkSemaphore> waitSemaphores;
    std::vector<VkSemaphore> signalSemaphores;
    std::vector<uint64_t> waitValues;
    std::vector<uint64_t> signalValues;
    std::vector<VkPipelineStageFlags> waitStages;
    std::vector<std::shared_ptr<ResourceGroupStorage>> groups;
    TransientDescriptorPools::Batch descriptorPools;
    std::map<std::tuple<IDescriptorSet*, IRenderPass*, uint32_t, uint32_t>, VkDescriptorSet> frameDescriptors;
    std::vector<VkCommandBuffer> secondaryBuffers;
    std::unique_ptr<FrameQueries> queries;
    std::vector<RecordedPass> recordedPasses;
    std::vector<std::variant<size_t, RecordedCompute, RecordedComputeBatch, RecordedCopy>> commands;
    std::map<IVulkanImage*, IVulkanImage::Layouts> imageStates;
    std::function<void(hotfish::DrawContext&)> passFinish;
    std::vector<std::function<void()>> submittedCallbacks;
    std::vector<GraphicsBindings> graphicsBindings;
    std::vector<std::function<void(hotfish::DrawContext&)>> passPreparations;
    size_t secondaryUsed = 0;
    VkCommandPool gfxCmdPool;
    int currentSubpass;
    std::chrono::high_resolution_clock::time_point t_frame;

    inline VkCommandBuffer subpassBuffer() {
        return getSubpassBuffer(currentSubpass);
    }

    BufferAccess indexRead() const {
        if (!currentPipeline)
            throw std::logic_error("bind a pipeline before drawing");
        const auto& index = graphicsBindings.at(currentSubpass).index;
        if (!index.buffer)
            throw std::logic_error("bind an index buffer before an indexed draw");
        return {index.buffer, index.offset, index.buffer->size() - index.offset,
                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_ACCESS_INDEX_READ_BIT};
    }

    BufferAccess indirectRead(hotfish::BufferRegion region, uint64_t bytes) {
        auto* buffer = dynamic_cast<IBuffer*>(region.buffer);
        if (!buffer || !buffer->usage().has(hotfish::BufferUsageFlag::Indirect))
            throw std::invalid_argument("indirect draw arguments and counts require Indirect buffer usage");
        if (region.byteOffset % 4 || region.byteOffset > buffer->size() ||
            region.byteSize > buffer->size() - region.byteOffset || bytes > region.byteSize)
            throw std::invalid_argument("invalid indirect draw buffer range or alignment");
        retain(*buffer);
        return {buffer, region.byteOffset, size_t(bytes), VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    }

    void drawIndirect(bool indexed, hotfish::BufferRegion arguments, uint32_t drawCount, uint32_t stride,
                      hotfish::BufferRegion countBuffer) {
        static_assert(sizeof(hotfish::DrawIndirectCommand) == sizeof(VkDrawIndirectCommand));
        static_assert(sizeof(hotfish::DrawIndexedIndirectCommand) == sizeof(VkDrawIndexedIndirectCommand));
        guardRecordMode();
        if (!currentPipeline)
            throw std::logic_error("bind a pipeline before drawing");
        if (!drawCount) return;
        const auto limit = device->features.multiDrawIndirect ? device->vkDeviceProperties()->limits.maxDrawIndirectCount : 1u;
        if (drawCount > limit)
            throw std::invalid_argument("draw count exceeds this adapter's indirect draw limit");
        if (countBuffer.buffer && !device->features.drawIndirectCount)
            throw std::runtime_error("GPU indirect draw counts are unsupported on this adapter");
        const auto record = indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
        if (stride % 4 || stride < record)
            throw std::invalid_argument("indirect draw stride must fit a complete record and be a multiple of four");
        const auto args = indirectRead(arguments, uint64_t(drawCount - 1) * stride + record);
        const auto count = countBuffer.buffer ? indirectRead(countBuffer, sizeof(uint32_t)) : BufferAccess{};
        // The GPU chooses the index range, so synchronize the whole bound suffix.
        const auto indices = indexed ? indexRead() : BufferAccess{};
        trackGraphicsReads();
        auto& reads = recordedPasses.back().reads;
        reads.push_back(args);
        if (indexed) reads.push_back(indices);
        if (count.buffer) {
            reads.push_back(count);
            auto draw = indexed ? vkCmdDrawIndexedIndirectCount : vkCmdDrawIndirectCount;
            draw(subpassBuffer(), args.buffer->vkBuffer, args.offset, count.buffer->vkBuffer, count.offset,
                 drawCount, stride);
        } else {
            auto draw = indexed ? vkCmdDrawIndexedIndirect : vkCmdDrawIndirect;
            draw(subpassBuffer(), args.buffer->vkBuffer, args.offset, drawCount, stride);
        }
    }

    void trackGraphicsReads() {
        if (!currentPipeline)
            throw std::logic_error("bind a pipeline before drawing");
        auto& pass = recordedPasses.back();
        const auto& bindings = graphicsBindings.at(currentSubpass);
        for (const auto& [index, binding] : bindings.sets) {
            if (index >= currentPipeline->descriptorSetCount())
                break;
            for (auto* image : binding.set->sampledTargets()) {
                if (pass.pass->writes(image))
                    throw std::logic_error("a pass cannot sample its own render target");
                pass.sampledImages.insert(image);
            }
            pass.reads.insert(pass.reads.end(), binding.reads.begin(), binding.reads.end());
        }
        for (const auto& [binding, read] : bindings.vertices)
            pass.reads.push_back(read);
    }

    void finishPass(const RecordedPass& pass) {
        for (auto buffer : pass.buffers)
            if (buffer != VK_NULL_HANDLE)
                guard_config("ending a subpass command buffer", vkEndCommandBuffer(buffer));
    }

    void flushDeferredDraws(GraphicsBindings& bindings) {
        if (bindings.deferredDraws.empty())
            return;
        auto draws = std::exchange(bindings.deferredDraws, {});
        std::ranges::stable_sort(draws, std::ranges::greater{}, &DeferredDraw::priority);
        DisposalGuard reset;
        reset.guard([this] { flushingDraws = false; });
        flushingDraws = true;
        for (const auto& draw : draws)
            draw.draw(*this);
    }

    void finishEffects() {
        if (auto finish = std::exchange(passFinish, {})) {
            endActivePass();
            finish(*this);
        }
    }

    void endActivePass() {
        finishEffects();
        if (currentPass) {
            for (auto& bindings : graphicsBindings)
                flushDeferredDraws(bindings);
            finishPass(recordedPasses.back());
            currentPass = nullptr;
            currentPipeline = nullptr;
            auto preparations = std::exchange(passPreparations, {});
            if (!preparations.empty()) {
                const auto sceneCommand = commands.size() - 1;
                const auto sceneExtent = lastPassExtent;
                DisposalGuard reset;
                reset.guard([this] { flushingDraws = false; });
                flushingDraws = true;
                for (const auto& prepare : preparations)
                    prepare(*this);
                endActivePass();
                std::rotate(commands.begin() + sceneCommand, commands.begin() + sceneCommand + 1, commands.end());
                lastPassExtent = sceneExtent;
            }
        }
    }

    struct ImageAccess {
        VkPipelineStageFlags stage;
        VkAccessFlags flags;
    };

    static ImageAccess imageAccess(VkImageLayout layout) {
        switch (layout) {
            case VK_IMAGE_LAYOUT_UNDEFINED:
                return {VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0};
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
                return {VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
            case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
                return {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT};
            case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
                return {VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT};
            case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
                return {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT};
            default:
                throw std::logic_error("unexpected render target layout");
        }
    }

    void transitionImage(IVulkanImage& image, uint32_t layer, VkImageLayout next, uint32_t mip = 0) {
        auto& layouts = imageStates.try_emplace(&image, image.submittedLayouts).first->second;
        auto& prior = layouts[layer * image.levelCount() + mip];
        if (prior == next && next != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
            next != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            return;
        const auto source = imageAccess(prior);
        const auto destination = imageAccess(next);
        const VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = source.flags, .dstAccessMask = destination.flags,
            .oldLayout = prior, .newLayout = next,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image.vkImage,
            .subresourceRange = {image.format() == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
                                 mip, 1, layer, 1},
        };
        vkCmdPipelineBarrier(renderCmdBuf, source.stage, destination.stage,
            0, 0, nullptr, 0, nullptr, 1, &barrier);
        prior = next;
    }

    void write(size_t passIndex, BufferAccessTracker& tracker) {
        const auto& pass = recordedPasses[passIndex];
        tracker.record(renderCmdBuf, pass.reads);
        for (auto* image : pass.sampledImages)
            for (uint32_t layer = 0; layer < image->layerCount(); ++layer)
                for (uint32_t mip = 0; mip < image->levelCount(); ++mip)
                    transitionImage(*image, layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip);
        if (pass.target)
            transitionImage(*pass.target, pass.layer, pass.target->format() == VK_FORMAT_D32_SFLOAT
                ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        for (auto* target : pass.pass->extraTargets)
            transitionImage(*target, 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        const auto& clear = pass.pass->attachmentClearValues();
        const VkRenderPassBeginInfo begin{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = pass.pass->vkRenderPass(), .framebuffer = pass.framebuffer,
            .renderArea = {{0, 0}, pass.extent},
            .clearValueCount = static_cast<uint32_t>(clear.size()), .pClearValues = clear.data(),
        };
        vkCmdBeginRenderPass(renderCmdBuf, &begin, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        for (size_t i = 0; i < pass.buffers.size(); ++i) {
            if (i != 0)
                vkCmdNextSubpass(renderCmdBuf, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
            if (pass.buffers[i] != VK_NULL_HANDLE)
                vkCmdExecuteCommands(renderCmdBuf, 1, &pass.buffers[i]);
            if (queries && queries->pool && i + 1 < pass.buffers.size()) {
                // Inline commands are forbidden inside a secondary-only subpass.
                auto marker = beginSecondary(*pass.pass, i);
                markSubpass(marker, pass, i);
                guard_config("ending a subpass timestamp", vkEndCommandBuffer(marker));
                vkCmdExecuteCommands(renderCmdBuf, 1, &marker);
            }
        }
        vkCmdEndRenderPass(renderCmdBuf);
        if (queries && queries->pool) markSubpass(renderCmdBuf, pass, pass.buffers.size() - 1);
    }

    void markSubpass(VkCommandBuffer command, const RecordedPass& pass, size_t index) {
        const auto& label = pass.pass->getSubpass(index)->profileLabel;
        queries->mark(command, label.empty() ? std::string_view("render") : std::string_view(label));
    }

    void write(const RecordedCompute& compute, BufferAccessTracker& tracker) {
        compute.record(renderCmdBuf, tracker);
        if (queries) queries->mark(renderCmdBuf, compute.pipeline->profileLabel);
    }

    void write(const RecordedComputeBatch& batch, BufferAccessTracker& tracker) {
        batch.record(renderCmdBuf, tracker);
        if (queries) queries->mark(renderCmdBuf, "compute batch");
    }

    void write(const RecordedCopy& copy, BufferAccessTracker& tracker) {
        const auto image = copy.source ? copy.source->vkImage : renderSwapchain->vkImage(imageIndex);
        VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        if (copy.source)
            transitionImage(*copy.source, 0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        else
            vkCmdPipelineBarrier(renderCmdBuf, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        tracker.record(renderCmdBuf, std::span(&copy.destination, 1));
        const VkBufferImageCopy region{
            .bufferOffset = copy.destination.offset,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = copy.extent,
        };
        vkCmdCopyImageToBuffer(renderCmdBuf, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               copy.destination.buffer->vkBuffer, 1, &region);
        if (!copy.source) {
            std::swap(barrier.oldLayout, barrier.newLayout);
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barrier.dstAccessMask = 0;
            vkCmdPipelineBarrier(renderCmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        }
        if (queries) queries->mark(renderCmdBuf, "image copy");
    }

    void retainGroup(std::shared_ptr<ResourceGroupStorage> group) {
        if (group && group->batch)
            throw std::logic_error("submit the upload batch before drawing");
        if (!group || group->closed)
            throw std::logic_error("resource group has been closed");
        if (group->device != device)
            throw std::logic_error("cannot use resources from another device");
        if (std::find(groups.begin(), groups.end(), group) == groups.end())
            groups.push_back(std::move(group));
    }

    void releaseFrame() {
        int completedGeneration = submission && renderSwapchain && acquiredPresentedImage ? renderSwapchain->id : 0;
        submission.reset();
        queries.reset();
        imageAcquired = false;
        recording = false;
        currentPass = nullptr;
        currentPipeline = nullptr;
        lastPassExtent = {};
        frameDescriptors.clear();
        device->transientDescriptors.recycle(descriptorPools);
        recordedPasses.clear();
        commands.clear();
        imageStates.clear();
        graphicsBindings.clear();
        passPreparations.clear();
        passFinish = {};
        submittedCallbacks.clear();
        auto finishedGroups = std::move(groups);
        renderSwapchain.reset();
        if (completedGeneration)
            window->presentationCompleted(completedGeneration);
    }

    inline VkCommandBuffer getSubpassBuffer(int subpassIndex) {
        guardRecordMode();
        if (!currentPass)
            throw std::logic_error("select a render pass before recording graphics commands");
        auto& buffer = recordedPasses.back().buffers.at(subpassIndex);
        if (buffer == VK_NULL_HANDLE)
            buffer = beginSecondary(*currentPass, subpassIndex);
        return buffer;
    }

    VkCommandBuffer beginSecondary(IRenderPass& pass, uint32_t subpassIndex) {
        if (secondaryUsed == secondaryBuffers.size()) {
            VkCommandBufferAllocateInfo allocInfo {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = gfxCmdPool,
                .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                .commandBufferCount = 1,
            };
            VkCommandBuffer newBuf;
            guard_config(
                "allocating command buffers (vkAllocateCommandBuffers)",
                vkAllocateCommandBuffers(device->vkDevice, &allocInfo,
                                         &newBuf));
            secondaryBuffers.push_back(newBuf);
        }
        auto next = secondaryBuffers[secondaryUsed];
        guard_config("resetting a subpass command buffer", vkResetCommandBuffer(next, 0));
        {
            auto inheritance = VkCommandBufferInheritanceInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
                .renderPass = pass.vkRenderPass(),
                .subpass = subpassIndex,
                .framebuffer = VK_NULL_HANDLE,  // TODO: should be able to fill
                                                // this, improve performance
            };
            auto beginInfo = VkCommandBufferBeginInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                .pInheritanceInfo = &inheritance,
            };
            guard_config("starting a subpass command buffer", vkBeginCommandBuffer(next, &beginInfo));
        }
        ++secondaryUsed;
        return next;
    }

    inline void guardRecordMode() {
        if (!recording)
            throw std::runtime_error("DrawContext used after being presented");
    }
};

bool hotfish::DrawContext::isActive() const noexcept {
    auto* context = dynamic_cast<const IDrawContext*>(this);
    return context && context->isRecording();
}

IDrawContext *_newDrawContext(IVulkanDevice* device, VkCommandPool gfxCmdPool) {
    return new VulkanDrawContext(device, gfxCmdPool);
}
