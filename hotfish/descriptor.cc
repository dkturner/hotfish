#define HOTFISH_SAUCE
#include "common.hpp"

struct UniformBuffer {
    hotfish::binding_t binding;
    size_t size;
    IBuffer* buffer;
    std::vector<size_t> swapchainOffsets;
};

class VulkanDescriptorSet : public IDescriptorSet {
   public:
    VulkanDescriptorSet(IVulkanWindow* window, VkDescriptorPool pool,
                        VkDescriptorSetLayout layout,
                        std::vector<UniformBuffer>&& ubos)
        : ubos(ubos) {
        this->window = window;
        this->vkDescriptorPool = pool;
        this->vkDescriptorSetLayout = layout;
        int swapchainSize = window->swapchain()->size();
        std::vector<VkDescriptorSetLayout> layouts(swapchainSize, layout);
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = pool;
        allocInfo.descriptorSetCount = swapchainSize;
        allocInfo.pSetLayouts = layouts.data();
        descriptorSets.resize(swapchainSize);
        if (vkAllocateDescriptorSets(window->vkDevice(), &allocInfo,
                                     descriptorSets.data()) != VK_SUCCESS)
            throw std::runtime_error("failed to allocate descriptor sets");
        for (int i = 0; i < swapchainSize; ++ i) {
            std::vector<VkDescriptorBufferInfo> bufferInfos;
            for (int j = 0; j < ubos.size(); ++j) {
                VkDescriptorBufferInfo bufferInfo;
                bufferInfo.buffer = ubos[j].buffer->vkBuffer;
                bufferInfo.offset = ubos[j].swapchainOffsets[i];
                bufferInfo.range = ubos[j].size;
                bufferInfos.push_back(std::move(bufferInfo));
            }
            VkWriteDescriptorSet descriptorWrite{};
            descriptorWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            descriptorWrite.dstSet = descriptorSets[i];
            descriptorWrite.dstBinding = 0;
            descriptorWrite.dstArrayElement = 0;
            descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            descriptorWrite.descriptorCount = bufferInfos.size();
            descriptorWrite.pBufferInfo = bufferInfos.data();
            descriptorWrite.pImageInfo = nullptr;        // Optional
            descriptorWrite.pTexelBufferView = nullptr;  // Optional
            vkUpdateDescriptorSets(window->vkDevice(), 1, &descriptorWrite, 0, nullptr);
        }
    }

    virtual ~VulkanDescriptorSet() {
        static_cast<IResourceOwner*>(this)->dispose();
    }

    void setUniform(hotfish::DrawContext* dc, hotfish::binding_t binding, const uint8_t* data,
                    size_t byteCount) override {
        auto idc = static_cast<IDrawContext*>(dc);
        for (int i = 0; i < std::size(ubos); ++ i) {
            if (ubos[i].binding != binding)
                continue;
            size_t offset = ubos[i].swapchainOffsets[idc->imageIndex];
            ubos[i].buffer->setData(offset, data, byteCount);
            return;
        }
        throw std::logic_error("attempt to set a uniform at a binding that doesn't exist");
    }

    VkDescriptorSet descriptorSet(int imageIndex) override {
        return descriptorSets[imageIndex];
    }

   protected:
    void dispose(bool disposing) override {
        vkDestroyDescriptorSetLayout(this->window->vkDevice(),
                                     this->vkDescriptorSetLayout, nullptr);
        vkDestroyDescriptorPool(this->window->vkDevice(),
                                this->vkDescriptorPool, nullptr);
    }

   private:
    IVulkanWindow* window;
    std::vector<UniformBuffer> ubos;
    std::vector<VkDescriptorSet> descriptorSets;
};

class VulkanDescriptorSetBuilder : public hotfish::DescriptorSetBuilder {
   public:
    VulkanDescriptorSetBuilder(IVulkanWindow* window, IResourceOwner* owner,
                               hotfish::ResourceGroup* resourceGroup) {
        this->window = window;
        this->owner = owner;
        this->resourceGroup = resourceGroup;
    }

    hotfish::binding_t addUniform(size_t size) override {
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
        ubo.size = size;
        ubo.buffer = static_cast<IBuffer*>(
            resourceGroup->allocateBuffer(size * swapchainSize, true));
        for (int i = 0; i < swapchainSize; ++i)
            ubo.swapchainOffsets.push_back(i * size);
        ubos.push_back(std::move(ubo));
        return binding;
    }

    hotfish::binding_t addData(hotfish::Buffer* buffer, size_t offset,
                               size_t byteCount) override {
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
        ubo.size = byteCount;
        ubo.buffer = static_cast<IBuffer*>(buffer);
        for (int i = 0; i < swapchainSize; ++i)
            ubo.swapchainOffsets.push_back(offset);
        ubos.push_back(std::move(ubo));
        return binding;
    }

    hotfish::binding_t addTexture(hotfish::Image* image) override {
        auto vimg = static_cast<IVulkanImage*>(image);
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = vimg->vkImage;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel = 0;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = 1;
        VkImageView imageView;
        if (vkCreateImageView(window->vkDevice(), &viewInfo, nullptr, &imageView) !=
            VK_SUCCESS) {
            throw std::runtime_error("failed to create texture image view!");
        }
        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.anisotropyEnable = VK_TRUE;
        samplerInfo.maxAnisotropy = window->vkDeviceProperties()->limits.maxSamplerAnisotropy;
        samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        samplerInfo.unnormalizedCoordinates = VK_FALSE;
        samplerInfo.compareEnable = VK_FALSE;
        samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        samplerInfo.mipLodBias = 0.0f;
        samplerInfo.minLod = 0.0f;
        samplerInfo.maxLod = 0.0f;
        VkSampler textureSampler;
        // move the creation stuff to create()
        if (vkCreateSampler(window->vkDevice(), &samplerInfo, nullptr,
                            &textureSampler) != VK_SUCCESS)
            throw std::runtime_error("failed to create texture sampler!");
    }

    hotfish::DescriptorSet* create() override {
        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = std::size(layoutBindings);
        layoutInfo.pBindings = layoutBindings.data();
        VkDescriptorSetLayout descriptorSetLayout;
        if (vkCreateDescriptorSetLayout(window->vkDevice(), &layoutInfo, nullptr,
                                        &descriptorSetLayout) != VK_SUCCESS)
            throw std::runtime_error("failed to create descriptor set layout!");
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = std::size(poolSizes);
        poolInfo.pPoolSizes = poolSizes.data();
        poolInfo.maxSets = window->swapchain()->size();
        VkDescriptorPool descriptorPool;
        if (vkCreateDescriptorPool(window->vkDevice(), &poolInfo, nullptr,
                                   &descriptorPool) != VK_SUCCESS) {
            vkDestroyDescriptorSetLayout(window->vkDevice(), descriptorSetLayout, nullptr);
            throw std::runtime_error("failed to create descriptor pool!");
        }
        auto ds = new VulkanDescriptorSet(window, descriptorPool, descriptorSetLayout, std::move(ubos));
        owner->attach(ds);
        return ds;
    }

   private:
    IVulkanWindow* window;
    IResourceOwner* owner;
    hotfish::ResourceGroup* resourceGroup;
    std::vector<VkDescriptorSetLayoutBinding> layoutBindings;
    std::vector<VkDescriptorPoolSize> poolSizes;
    std::vector<UniformBuffer> ubos;
};

hotfish::DescriptorSetBuilder* _newDescriptorSetBuilder(
    IVulkanWindow* window, IResourceOwner* owner,
    hotfish::ResourceGroup* resourceGroup) {
    return new VulkanDescriptorSetBuilder(window, owner, resourceGroup);
}
