#define HOTFISH_SAUCE
#include "common.hpp"

struct UniformBuffer {
    hotfish::binding_t binding;
    size_t size;
    IBuffer* buffer;
    VkDescriptorType descriptorType;
    std::vector<size_t> swapchainOffsets;

    bool isDynamic() const { return swapchainOffsets.size() == 0; }
};

struct TextureBuffer {
    hotfish::binding_t binding;
    VkImageViewCreateInfo imageViewCreateInfo;
    VkSamplerCreateInfo samplerCreateInfo;
    VkImageView imageView;
    VkSampler sampler;
};

struct AttachmentBuffer {
    hotfish::binding_t binding;
    hotfish::PipelineAttachmentType type;
};

struct CreationData {
    std::vector<UniformBuffer> ubos;
    std::vector<TextureBuffer> textures;
    std::vector<AttachmentBuffer> attachments;
};

class VulkanDescriptorSet : public IDescriptorSet {
   public:
    VulkanDescriptorSet(IVulkanWindow* window,
                        VkDescriptorPool pool,
                        VkDescriptorSetLayout layout,
                        std::unique_ptr<CreationData> cData,
                        std::list<std::function<void(hotfish::DescriptorSet*)>>&& disposeCallbacks) :
        creationData(std::move(cData)),
        disposeCallbacks(std::move(disposeCallbacks)) {
        ltrace();
        this->window = window;
        this->pipeline = nullptr;
        this->vkDescriptorPool = pool;
        this->vkDescriptorSetLayout = layout;
        for (int j = 0; j < creationData->textures.size(); ++j) {
            samplers.push_back(creationData->textures[j].sampler);
            imageViews.push_back(creationData->textures[j].imageView);
        }
        int swapchainSize = window->swapchain()->size();
        std::vector<VkDescriptorSetLayout> layouts(swapchainSize,
                                                   vkDescriptorSetLayout);
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = vkDescriptorPool;
        allocInfo.descriptorSetCount = swapchainSize;
        allocInfo.pSetLayouts = layouts.data();
        descriptorSets.resize(swapchainSize);
        guard_config("creating descriptor sets (VkAllocateDescriptorSets)",
                     vkAllocateDescriptorSets(window->vkDevice, &allocInfo,
                                              descriptorSets.data()));
        updateDescriptors();
    }

    void swapchainRecreated() override {
        updateDescriptors();
    }

    void bindToPipeline(IVulkanPipeline* pipeline) override {
        this->pipeline = pipeline;
        updateDescriptors();
    }

    void updateDescriptors() {
        if (pipeline == nullptr || pipeline->internalRenderPass == nullptr)
            return;  // can't write descriptors until we have a render pass
        // TODO: we could use partial binding if it seems beneficial
        int swapchainSize = window->swapchain()->size();
        dynamicOffsets.resize(swapchainSize);
        auto& ubos = creationData->ubos;
        for (int i = 0; i < swapchainSize; ++ i) {
            std::vector<VkWriteDescriptorSet> descriptorWrites;
            std::vector<VkDescriptorBufferInfo> bufferInfos;
            bufferInfos.reserve(ubos.size());
            for (int j = 0; j < ubos.size(); ++j) {
                VkDescriptorBufferInfo bufferInfo {};
                auto descrType = ubos[j].descriptorType;
                if (ubos[j].buffer != nullptr) {
                    bufferInfo.buffer = ubos[j].buffer->vkBuffer;
                    if (ubos[j].isDynamic()) {
                        if (descrType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                            descrType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
                        else
                            descrType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                        if (std::find(dynamicBindings.begin(), dynamicBindings.end(), ubos[j].binding) ==
                            dynamicBindings.end()) {
                            dynamicBindings.push_back(ubos[j].binding);
                            for (int i = 0; i < swapchainSize; ++i) dynamicOffsets[i].push_back(0);
                        }
                        bufferInfo.offset = 0;
                    } else {
                        bufferInfo.offset = ubos[j].swapchainOffsets[i];
                    }
                    bufferInfo.range = ubos[j].size;
                } else {
                    bufferInfo.range = VK_WHOLE_SIZE;
                }
                bufferInfos.push_back(std::move(bufferInfo));
                descriptorWrites.push_back(VkWriteDescriptorSet{
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = descriptorSets[i],
                    .dstBinding = ubos[j].binding,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = descrType,
                    .pImageInfo = nullptr,
                    .pBufferInfo = &bufferInfos.back(),
                    .pTexelBufferView = nullptr
                });
            }
            std::vector<VkDescriptorImageInfo> imageInfos;
            imageInfos.reserve(creationData->textures.size() +
                               creationData->attachments.size());
            for (int j = 0; j < creationData->textures.size(); ++j) {
                VkDescriptorImageInfo imageInfo;
                imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                imageInfo.imageView = creationData->textures[j].imageView;
                imageInfo.sampler = creationData->textures[j].sampler;
                imageInfos.push_back(std::move(imageInfo));
                if (j > 0 && descriptorWrites.back().dstBinding ==
                                 creationData->textures[j].binding) {
                    ++descriptorWrites.back().descriptorCount;
                } else {
                    descriptorWrites.push_back(VkWriteDescriptorSet{
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstSet = descriptorSets[i],
                        .dstBinding = creationData->textures[j].binding,
                        .dstArrayElement = 0,
                        .descriptorCount = 1,
                        .descriptorType =
                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .pImageInfo = &imageInfos.back(),
                        .pBufferInfo = nullptr,
                        .pTexelBufferView = nullptr});
                }
            }
            for (int j = 0; j < creationData->attachments.size(); ++j) {
                auto subpass = static_cast<ISubpass*>(pipeline->internalRenderPass->getSubpass(pipeline->subpassIndex));
                auto type = creationData->attachments[j].type;
                auto& imageInfo = imageInfos.emplace_back(VkDescriptorImageInfo{
                    .imageView =
                        pipeline->internalRenderPass->swapchainInputAttachment(
                            subpass, type, i),
                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                });
                descriptorWrites.push_back(VkWriteDescriptorSet{
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = descriptorSets[i],
                    .dstBinding = creationData->attachments[j].binding,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
                    .pImageInfo = &imageInfo,
                    .pBufferInfo = nullptr,
                    .pTexelBufferView = nullptr});
                        }
            vkUpdateDescriptorSets(window->vkDevice, descriptorWrites.size(),
                                   descriptorWrites.data(), 0, nullptr);
        }
    }

    virtual ~VulkanDescriptorSet() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    void setUniform(hotfish::DrawContext* dc, hotfish::binding_t binding,
                    const char* data, size_t byteCount) override {
        auto idc = static_cast<IDrawContext*>(dc);
        auto& ubos = creationData->ubos;
        for (int i = 0; i < std::size(ubos); ++ i) {
            if (ubos[i].binding != binding)
                continue;
            size_t offset = ubos[i].swapchainOffsets[idc->imageIndex];
            ubos[i].buffer->setData(offset, data, byteCount);
            return;
        }
        throw std::logic_error("attempt to set a uniform at a binding that doesn't exist");
    }

    void setUniform(hotfish::DrawContext* dc, hotfish::binding_t binding, std::istream& stream) override {
        auto idc = static_cast<IDrawContext*>(dc);
        auto& ubos = creationData->ubos;
        for (int i = 0; i < std::size(ubos); ++i) {
            if (ubos[i].binding != binding) continue;
            size_t offset = ubos[i].swapchainOffsets[idc->imageIndex];
            ubos[i].buffer->setData(offset, stream);
            return;
        }
        throw std::logic_error(
            "attempt to set a uniform at a binding that doesn't exist");
    }

    void setPerFrameData(hotfish::DrawContext* dc, hotfish::binding_t binding,
                         const char* data, size_t byteCount) override {
        auto idc = static_cast<IDrawContext*>(dc);
        auto& ubos = creationData->ubos;
        for (int i = 0; i < std::size(ubos); ++i) {
            if (ubos[i].binding != binding) continue;
            size_t offset = ubos[i].swapchainOffsets[idc->imageIndex];
            ubos[i].buffer->setData(offset, data, byteCount);
            return;
        }
        throw std::logic_error(
            "attempt to set data at a binding that doesn't exist");
    }
    
    char* getPerFrameDataPointer(hotfish::DrawContext* dc, hotfish::binding_t binding) override {
        auto idc = static_cast<IDrawContext*>(dc);
        auto& ubos = creationData->ubos;
        for (int i = 0; i < std::size(ubos); ++i) {
            if (ubos[i].binding != binding) continue;
            size_t offset = ubos[i].swapchainOffsets[idc->imageIndex];
            if (ubos[i].buffer == nullptr)
                return 0;
            return ubos[i].buffer->hostPointer() + offset;
        }
        throw std::logic_error(
            "attempt to get mapped data at a binding that doesn't exist");
    }

    void setOffset(hotfish::DrawContext* dc, hotfish::dynamic_binding_t binding, std::size_t offset) override {
        for (int i = 0; i < dynamicBindings.size(); ++ i) {
            if (dynamicBindings[i] == binding) {
                dynamicOffsets[dc->swapchainIndex()][i] = uint32_t(offset);
                return;
            }
        }
        throw std::out_of_range("dynamic binding does not exist in descriptor set");
    }

    VkDescriptorSet descriptorSet(int imageIndex) override {
        return descriptorSets[imageIndex];
    }

protected:
    void dispose(bool disposing) override {
        ltrace();
        for (auto cb : disposeCallbacks)
            cb(this);
        for (int i = 0; i < samplers.size(); ++i)
            vkDestroySampler(this->window->vkDevice, samplers[i], nullptr);
        for (int i = 0; i < imageViews.size(); ++i)
            vkDestroyImageView(this->window->vkDevice, imageViews[i], nullptr);
        vkDestroyDescriptorSetLayout(this->window->vkDevice,
                                     this->vkDescriptorSetLayout, nullptr);
        vkDestroyDescriptorPool(this->window->vkDevice,
                                this->vkDescriptorPool, nullptr);
    }

    const std::vector<uint32_t>& getDynamicOffsets(int swapchainIndex) override {
        return dynamicOffsets[swapchainIndex];
    }

private:
    IVulkanWindow* window;
    IVulkanPipeline* pipeline;
    std::vector<VkImageView> imageViews;
    std::vector<VkSampler> samplers;
    std::vector<VkDescriptorSet> descriptorSets;
    std::unique_ptr<CreationData> creationData;
    std::vector<hotfish::dynamic_binding_t> dynamicBindings;
    std::vector<std::vector<uint32_t>> dynamicOffsets;
    std::list<std::function<void(hotfish::DescriptorSet*)>> disposeCallbacks;
};

class VulkanDescriptorSetBuilder : public hotfish::DescriptorSetBuilder {
   public:
    VulkanDescriptorSetBuilder(IVulkanWindow* window, IResourceOwner* owner,
                               hotfish::ResourceGroup* resourceGroup) {
        this->window = window;
        this->owner = owner;
        this->resourceGroup = resourceGroup;
        this->creationData = std::make_unique<CreationData>();
    }

    hotfish::binding_t addUniform(size_t size) override {
        // todo - should get minUniformAlignment from device limits
        if ((size & 0x3f) != 0)
            size = (size & ~0x3f) + 0x40;
        hotfish::binding_t binding = std::size(layoutBindings);
        VkDescriptorSetLayoutBinding layoutBinding{};
        layoutBinding.binding = binding;
        layoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        layoutBinding.descriptorCount = 1;
        layoutBinding.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
        layoutBinding.pImmutableSamplers = nullptr;
        layoutBindings.push_back(layoutBinding);
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSize.descriptorCount = window->swapchain()->size();
        poolSizes.push_back(poolSize);
        int swapchainSize = window->swapchain()->size();
        UniformBuffer ubo;
        ubo.binding = binding;
        ubo.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        ubo.size = size;
        using Flag = hotfish::BufferUsageFlag;
        ubo.buffer = static_cast<IBuffer*>(
            resourceGroup->allocateBuffer(size * swapchainSize, Flag::Uniform | Flag::Shared));
        for (int i = 0; i < swapchainSize; ++i)
            ubo.swapchainOffsets.push_back(i * size);
        creationData->ubos.push_back(std::move(ubo));
        return binding;
    }

    hotfish::binding_t addUniform(hotfish::Buffer* buffer, size_t byteCount,
                                  size_t offset) override {
        hotfish::binding_t binding = std::size(layoutBindings);
        VkDescriptorSetLayoutBinding layoutBinding{};
        layoutBinding.binding = binding;
        layoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        layoutBinding.descriptorCount = 1;
        layoutBinding.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
        layoutBinding.pImmutableSamplers = nullptr;
        layoutBindings.push_back(layoutBinding);
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSize.descriptorCount = 1;
        poolSizes.push_back(poolSize);
        int swapchainSize = window->swapchain()->size();
        UniformBuffer ubo;
        ubo.binding = binding;
        ubo.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        ubo.size = byteCount;
        ubo.buffer = static_cast<IBuffer*>(buffer);
        for (int i = 0; i < swapchainSize; ++i)
            ubo.swapchainOffsets.push_back(offset);
        creationData->ubos.push_back(std::move(ubo));
        return binding;
    }

    hotfish::binding_t addData(hotfish::Buffer* buffer, size_t byteCount,
                               size_t offset) override {
        hotfish::binding_t binding = std::size(layoutBindings);
        VkDescriptorSetLayoutBinding layoutBinding{};
        layoutBinding.binding = binding;
        layoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        layoutBinding.descriptorCount = 1;
        layoutBinding.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
        layoutBinding.pImmutableSamplers = nullptr;
        layoutBindings.push_back(layoutBinding);
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 1;
        poolSizes.push_back(poolSize);
        int swapchainSize = window->swapchain()->size();
        UniformBuffer ubo;
        ubo.binding = binding;
        ubo.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ubo.size = byteCount;
        ubo.buffer = static_cast<IBuffer*>(buffer);
        for (int i = 0; i < swapchainSize; ++i)
            ubo.swapchainOffsets.push_back(offset);
        creationData->ubos.push_back(std::move(ubo));
        return binding;
    }

    hotfish::binding_t addPerFrameData(size_t byteCount, hotfish::BufferUsage usage) override {
        hotfish::binding_t binding = std::size(layoutBindings);
        VkDescriptorSetLayoutBinding layoutBinding{};
        layoutBinding.binding = binding;
        layoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        layoutBinding.descriptorCount = 1;
        layoutBinding.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
        layoutBinding.pImmutableSamplers = nullptr;
        layoutBindings.push_back(layoutBinding);
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 1;
        poolSizes.push_back(poolSize);
        int swapchainSize = window->swapchain()->size();
        UniformBuffer ubo;
        ubo.binding = binding;
        ubo.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ubo.size = byteCount;
        if (byteCount == 0)
            ubo.buffer = nullptr;
        else
            ubo.buffer = static_cast<IBuffer*>(
                resourceGroup->allocateBuffer(byteCount * swapchainSize, usage));
        for (int i = 0; i < swapchainSize; ++i)
            ubo.swapchainOffsets.push_back(i * byteCount);
        creationData->ubos.push_back(std::move(ubo));
        return binding;
    }

    hotfish::dynamic_binding_t addDynamicBuffer(hotfish::Buffer* buffer, size_t byteCount) override {
        hotfish::dynamic_binding_t binding = std::size(layoutBindings);
        VkDescriptorSetLayoutBinding layoutBinding{};
        layoutBinding.binding = binding;
        layoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        layoutBinding.descriptorCount = 1;
        layoutBinding.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
        layoutBinding.pImmutableSamplers = nullptr;
        layoutBindings.push_back(layoutBinding);
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        poolSize.descriptorCount = 1;
        poolSizes.push_back(poolSize);
        int swapchainSize = window->swapchain()->size();
        UniformBuffer ubo;
        ubo.binding = binding;
        ubo.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        ubo.size = byteCount;
        ubo.buffer = static_cast<IBuffer*>(buffer);
        creationData->ubos.push_back(std::move(ubo));
        return binding;
    }

    hotfish::binding_t addTexture(hotfish::Image* image) override {
        auto vimg = static_cast<IVulkanImage*>(image);
        hotfish::binding_t binding = std::size(layoutBindings);
        addTextureViewAndSampler(vimg, binding);
        VkDescriptorSetLayoutBinding samplerLayoutBinding{};
        samplerLayoutBinding.binding = binding;
        samplerLayoutBinding.descriptorCount = 1;
        samplerLayoutBinding.descriptorType =
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        samplerLayoutBinding.pImmutableSamplers = nullptr;
        samplerLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        layoutBindings.push_back(samplerLayoutBinding);
        return binding;
    }

    hotfish::binding_t addTextureArray(const std::vector<hotfish::Image*>& images) override {
        hotfish::binding_t binding = std::size(layoutBindings);
        for (auto im : images)
            addTextureViewAndSampler(static_cast<IVulkanImage*>(im), binding);
        VkDescriptorSetLayoutBinding samplerLayoutBinding{};
        samplerLayoutBinding.binding = binding;
        samplerLayoutBinding.descriptorCount = images.size();
        samplerLayoutBinding.descriptorType =
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        samplerLayoutBinding.pImmutableSamplers = nullptr;
        samplerLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        layoutBindings.push_back(samplerLayoutBinding);
        return binding;
    }

    hotfish::binding_t addInputAttachment(hotfish::PipelineAttachmentType type) override {
        hotfish::binding_t binding = std::size(layoutBindings);
        layoutBindings.push_back(VkDescriptorSetLayoutBinding{
            .binding = binding,
            .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT});
        creationData->attachments.push_back(AttachmentBuffer {
            .binding = binding,
            .type = type
        });
        return binding;
    }

    void addDisposalCallback(std::function<void (hotfish::DescriptorSet*)> callback) override {
        disposeCallbacks.push_back(callback);
    }

    void disposeTextureResources() {
        if (creationData == nullptr)
            return;
        for (int i = 0; i < creationData->textures.size(); ++ i) {
            if (creationData->textures[i].imageView != nullptr)
                vkDestroyImageView(window->vkDevice, creationData->textures[i].imageView, nullptr);
            if (creationData->textures[i].sampler != nullptr)
                vkDestroySampler(window->vkDevice, creationData->textures[i].sampler, nullptr);
        }
    }

    hotfish::DescriptorSet* create() override {
        DisposalGuard disposer;
        disposer.guard(std::bind(&VulkanDescriptorSetBuilder::disposeTextureResources, this));
        for (int i = 0; i < creationData->textures.size(); ++ i) {
            if (vkCreateImageView(window->vkDevice, &creationData->textures[i].imageViewCreateInfo, nullptr,
                                  &creationData->textures[i].imageView) != VK_SUCCESS)
                throw std::runtime_error("failed to create texture image view!");
            if (vkCreateSampler(window->vkDevice, &creationData->textures[i].samplerCreateInfo, nullptr,
                                &creationData->textures[i].sampler) != VK_SUCCESS)
                throw std::runtime_error("failed to create texture sampler!");
        }
        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = std::size(layoutBindings);
        layoutInfo.pBindings = layoutBindings.data();
        VkDescriptorSetLayout descriptorSetLayout;
        if (vkCreateDescriptorSetLayout(window->vkDevice, &layoutInfo, nullptr,
                                        &descriptorSetLayout) != VK_SUCCESS)
            throw std::runtime_error("failed to create descriptor set layout!");
        disposer.guard([this, descriptorSetLayout]() {
            vkDestroyDescriptorSetLayout(window->vkDevice,
                                         descriptorSetLayout, nullptr);
        });
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = std::size(poolSizes);
        poolInfo.pPoolSizes = poolSizes.data();
        poolInfo.maxSets = window->swapchain()->size();
        VkDescriptorPool descriptorPool;
        if (vkCreateDescriptorPool(window->vkDevice, &poolInfo, nullptr,
                                   &descriptorPool) != VK_SUCCESS)
            throw std::runtime_error("failed to create descriptor pool");
        auto ds = new VulkanDescriptorSet(
            window, descriptorPool, descriptorSetLayout,
            std::move(creationData), std::move(disposeCallbacks));
        owner->attach(ds);
        disposer.reset();
        return ds;
    }

   private:
    IVulkanWindow* window;
    IResourceOwner* owner;
    hotfish::ResourceGroup* resourceGroup;
    std::vector<VkDescriptorSetLayoutBinding> layoutBindings;
    std::vector<VkDescriptorPoolSize> poolSizes;
    std::unique_ptr<CreationData> creationData;
    std::list<std::function<void (hotfish::DescriptorSet*)>> disposeCallbacks;

    void addTextureViewAndSampler(IVulkanImage* vimg,
                                  hotfish::binding_t binding) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = vimg->vkImage;
        viewInfo.viewType = vimg->viewType();  // VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = vimg->format();      // VK_FORMAT_R8G8B8A8_SRGB;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel = 0;
        viewInfo.subresourceRange.levelCount = vimg->levelCount();
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = vimg->layerCount();
        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.anisotropyEnable = VK_TRUE;
        samplerInfo.maxAnisotropy =
            window->vkDeviceProperties()->limits.maxSamplerAnisotropy;
        samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        samplerInfo.unnormalizedCoordinates = VK_FALSE;
        samplerInfo.compareEnable = VK_FALSE;
        samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        samplerInfo.mipLodBias = 0.0f;
        samplerInfo.minLod = 0.0f;
        samplerInfo.maxLod = 0.0f;
        creationData->textures.push_back(
            TextureBuffer{.binding = binding,
                          .imageViewCreateInfo = viewInfo,
                          .samplerCreateInfo = samplerInfo});
    }
};

hotfish::DescriptorSetBuilder* _newDescriptorSetBuilder(
    IVulkanWindow* window, IResourceOwner* owner,
    hotfish::ResourceGroup* resourceGroup) {
    return new VulkanDescriptorSetBuilder(window, owner, resourceGroup);
}
