// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"

namespace {

constexpr uint32_t setsPerPool = 32;
constexpr uint32_t descriptorsPerType = 128;
constexpr size_t maxIdlePools = 32;

}  // namespace

TransientDescriptorPools::Pool::Pool(VkDevice device, std::span<const VkDescriptorPoolSize> sizes)
    : device(device), remainingSets(setsPerPool), capacity(sizes.begin(), sizes.end()) {
    for (auto& size : capacity)
        size.descriptorCount = std::max(size.descriptorCount, descriptorsPerType);
    remaining = capacity;
    const VkDescriptorPoolCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = setsPerPool,
        .poolSizeCount = static_cast<uint32_t>(capacity.size()),
        .pPoolSizes = capacity.data(),
    };
    guard_config("creating a transient descriptor pool", vkCreateDescriptorPool(device, &info, nullptr, &handle));
}

TransientDescriptorPools::Pool::~Pool() { vkDestroyDescriptorPool(device, handle, nullptr); }

bool TransientDescriptorPools::Pool::fits(std::span<const VkDescriptorPoolSize> sizes) const {
    return remainingSets && std::ranges::all_of(sizes, [this](const auto& size) {
        const auto it = std::ranges::find(remaining, size.type, &VkDescriptorPoolSize::type);
        return it != remaining.end() && it->descriptorCount >= size.descriptorCount;
    });
}

VkDescriptorSet TransientDescriptorPools::Pool::allocate(
    VkDescriptorSetLayout layout, std::span<const VkDescriptorPoolSize> sizes) {
    const VkDescriptorSetAllocateInfo info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = handle,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout,
    };
    VkDescriptorSet set;
    guard_config("allocating a transient descriptor set", vkAllocateDescriptorSets(device, &info, &set));
    --remainingSets;
    for (const auto& size : sizes) {
        auto it = std::ranges::find(remaining, size.type, &VkDescriptorPoolSize::type);
        it->descriptorCount -= size.descriptorCount;
    }
    return set;
}

bool TransientDescriptorPools::Pool::reset() noexcept {
    if (vkResetDescriptorPool(device, handle, 0) != VK_SUCCESS)
        return false;
    remainingSets = setsPerPool;
    std::ranges::copy(capacity, remaining.begin());
    return true;
}

VkDescriptorSet TransientDescriptorPools::allocate(
    VkDevice device, Batch& batch, VkDescriptorSetLayout layout, std::span<const VkDescriptorPoolSize> sizes) {
    const auto fits = [&](const Pool& pool) { return pool.fits(sizes); };
    if (auto pool = std::ranges::find_if(batch, fits); pool != batch.end())
        return pool->allocate(layout, sizes);

    bool reused;
    {
        std::lock_guard lock(mutex);
        auto pool = std::ranges::find_if(available, fits);
        reused = pool != available.end();
        if (reused)
            batch.splice(batch.begin(), available, pool);
    }
    if (!reused)
        batch.emplace_front(device, sizes);
    return batch.front().allocate(layout, sizes);
}

void TransientDescriptorPools::recycle(Batch& batch) noexcept {
    if (batch.empty())
        return;
    for (auto it = batch.begin(); it != batch.end();) {
        if (it->reset())
            ++it;
        else
            it = batch.erase(it);
    }
    std::lock_guard lock(mutex);
    available.splice(available.begin(), batch);
    while (available.size() > maxIdlePools)
        available.pop_back();
}

void TransientDescriptorPools::clear() noexcept {
    std::lock_guard lock(mutex);
    available.clear();
}

namespace {

struct BufferBinding {
    hotfish::binding_t binding;
    VkDescriptorType type;
    IBuffer* buffer;
    size_t size;
    size_t offset = 0;
    size_t stride = 0;

    size_t offsetForSlot(int slot) const { return offset + stride * slot; }
};

struct TextureBinding {
    hotfish::binding_t binding;
    VkImageViewCreateInfo viewInfo;
    VkSamplerCreateInfo samplerInfo;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
};

struct AttachmentBinding {
    hotfish::binding_t binding;
    hotfish::PipelineAttachmentType type;
    unsigned index;
};

struct DescriptorBindings {
    std::vector<BufferBinding> buffers;
    std::vector<TextureBinding> textures;
    std::vector<AttachmentBinding> attachments;
    std::vector<IVulkanImage*> sampledTargets;
    IBuffer* emptyBuffer = nullptr;
};

using DisposalCallbacks = std::list<std::function<void(hotfish::DescriptorSet*)>>;

class VulkanDescriptorSet : public IDescriptorSet {
public:
    VulkanDescriptorSet(IVulkanDevice* device, DescriptorBindings bindings,
                        std::vector<VkDescriptorPoolSize> poolSizes)
        : device(device), bindings(std::move(bindings)), poolSizes(std::move(poolSizes)),
          dynamicOffsets(device->publicDevice()->frameSlotCount()) {}

    ~VulkanDescriptorSet() override { IResourceOwner::dispose(); }

    void initialize() {
        for (auto& texture : bindings.textures) {
            guard_config("creating a texture view",
                vkCreateImageView(device->vkDevice, &texture.viewInfo, nullptr, &texture.view));
            guard_config("creating a texture sampler",
                vkCreateSampler(device->vkDevice, &texture.samplerInfo, nullptr, &texture.sampler));
        }

        for (const auto& binding : bindings.buffers) {
            if (binding.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
                dynamicBindings.push_back(binding.binding);
        }
        for (auto& offsets : dynamicOffsets)
            offsets.resize(dynamicBindings.size());

        if (bindings.attachments.empty()) {
            sets.resize(device->publicDevice()->frameSlotCount());
            allocateSets();
            for (int slot = 0; slot < sets.size(); ++slot)
                writeDescriptors(sets[slot], slot, nullptr, nullptr);
        }
    }

    VkDescriptorSet descriptorSet(IDrawContext& frame, IVulkanPipeline& pipeline) override {
        if (bindings.attachments.empty())
            return sets.at(frame.slotIndex);
        // Input attachments depend on both the acquired image and the subpass.
        return frame.attachmentDescriptors(this, pipeline, poolSizes, [&](VkDescriptorSet set) {
            writeDescriptors(set, frame.slotIndex, &frame, &pipeline);
        });
    }

    const std::vector<uint32_t>& getDynamicOffsets(int slotIndex) override {
        return dynamicOffsets.at(slotIndex);
    }

    std::span<IVulkanImage* const> sampledTargets() const override { return bindings.sampledTargets; }

    void bufferReads(int slot, std::vector<BufferAccess>& reads) const override {
        const auto& offsets = dynamicOffsets.at(slot);
        size_t dynamic = 0;
        for (const auto& binding : bindings.buffers) {
            auto offset = binding.offsetForSlot(slot);
            if (binding.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
                offset += offsets.at(dynamic++);
            auto* buffer = binding.buffer ? binding.buffer : bindings.emptyBuffer;
            if (!buffer)
                continue;
            const auto size = binding.buffer ? binding.size : buffer->size();
            if (offset > buffer->size() || size > buffer->size() - offset)
                throw std::out_of_range("descriptor buffer range exceeds its storage");
            const auto access = binding.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                ? VK_ACCESS_UNIFORM_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
            reads.push_back({buffer, offset, size, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, access});
        }
    }

    void setUniform(hotfish::DrawContext* context, hotfish::binding_t binding,
                    const char* data, size_t byteCount) override {
        const auto& storage = bufferBinding(binding);
        auto& frame = retainFor(context);
        if (!storage.buffer || byteCount > storage.size)
            throw std::out_of_range("descriptor write exceeds the buffer binding");
        if (byteCount != 0)
            storage.buffer->setData(storage.offsetForSlot(frame.slotIndex), data, byteCount);
    }

    void setUniform(hotfish::DrawContext* context, hotfish::binding_t binding,
                    std::istream& stream) override {
        const auto& storage = bufferBinding(binding);
        std::vector<char> data(storage.size);
        stream.read(data.data(), data.size());
        setUniform(context, binding, data.data(), stream.gcount());
    }

    void setPerFrameData(hotfish::DrawContext* context, hotfish::binding_t binding,
                         const char* data, size_t byteCount) override {
        setUniform(context, binding, data, byteCount);
    }

    char* getPerFrameDataPointer(hotfish::DrawContext* context, hotfish::binding_t binding) override {
        const auto& storage = bufferBinding(binding);
        auto& frame = retainFor(context);
        auto pointer = storage.buffer ? storage.buffer->hostPointer() : nullptr;
        return pointer ? pointer + storage.offsetForSlot(frame.slotIndex) : nullptr;
    }

    void setOffset(hotfish::DrawContext* context, hotfish::dynamic_binding_t binding, size_t offset) override {
        auto it = std::find(dynamicBindings.begin(), dynamicBindings.end(), binding);
        if (it == dynamicBindings.end())
            throw std::out_of_range("dynamic binding does not exist in descriptor set");
        auto& frame = retainFor(context);
        dynamicOffsets.at(frame.slotIndex)[it - dynamicBindings.begin()] = offset;
    }

    DisposalCallbacks callbacks;

protected:
    void dispose(bool disposing) override {
        for (const auto& callback : callbacks)
            callback(this);
        vkDestroyDescriptorPool(device->vkDevice, pool, nullptr);
        for (const auto& texture : bindings.textures) {
            vkDestroySampler(device->vkDevice, texture.sampler, nullptr);
            vkDestroyImageView(device->vkDevice, texture.view, nullptr);
        }
    }

private:
    IVulkanDevice* device;
    DescriptorBindings bindings;
    std::vector<VkDescriptorPoolSize> poolSizes;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
    std::vector<hotfish::dynamic_binding_t> dynamicBindings;
    std::vector<std::vector<uint32_t>> dynamicOffsets;

    IDrawContext& retainFor(hotfish::DrawContext* context) {
        auto& frame = *static_cast<IDrawContext*>(context);
        frame.retain(*this);
        return frame;
    }

    const BufferBinding& bufferBinding(hotfish::binding_t binding) const {
        auto it = std::find_if(bindings.buffers.begin(), bindings.buffers.end(),
                               [binding](const auto& buffer) { return buffer.binding == binding; });
        if (it == bindings.buffers.end())
            throw std::out_of_range("buffer binding does not exist in descriptor set");
        return *it;
    }

    void allocateSets() {
        const auto count = static_cast<uint32_t>(sets.size());
        auto sizes = poolSizes;
        for (auto& size : sizes)
            size.descriptorCount *= count;
        std::vector<VkDescriptorSetLayout> layouts(count, layout->handle);
        VkDescriptorPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = count,
            .poolSizeCount = static_cast<uint32_t>(sizes.size()),
            .pPoolSizes = sizes.data(),
        };
        guard_config("creating a descriptor pool",
                     vkCreateDescriptorPool(device->vkDevice, &poolInfo, nullptr, &pool));
        VkDescriptorSetAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = pool,
            .descriptorSetCount = count,
            .pSetLayouts = layouts.data(),
        };
        guard_config("allocating descriptor sets", vkAllocateDescriptorSets(device->vkDevice, &allocInfo, sets.data()));
    }

    void writeDescriptors(VkDescriptorSet set, int slot, IDrawContext* frame, IVulkanPipeline* pipeline) {
        std::vector<VkWriteDescriptorSet> writes;
        std::vector<VkDescriptorBufferInfo> bufferInfos;
        std::vector<VkDescriptorImageInfo> imageInfos;
        bufferInfos.reserve(bindings.buffers.size());
        imageInfos.reserve(bindings.textures.size() + bindings.attachments.size());

        for (const auto& binding : bindings.buffers) {
            auto* buffer = binding.buffer ? binding.buffer : bindings.emptyBuffer;
            bufferInfos.push_back({
                .buffer = buffer ? buffer->vkBuffer : VK_NULL_HANDLE,
                .offset = binding.offsetForSlot(slot),
                .range = binding.buffer ? binding.size : buffer ? buffer->size() : VK_WHOLE_SIZE,
            });
            writes.push_back({
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = set,
                .dstBinding = binding.binding,
                .descriptorCount = 1,
                .descriptorType = binding.type,
                .pBufferInfo = &bufferInfos.back(),
            });
        }
        for (const auto& texture : bindings.textures) {
            imageInfos.push_back({
                .sampler = texture.sampler,
                .imageView = texture.view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            });
            if (!writes.empty() && writes.back().dstBinding == texture.binding)
                ++writes.back().descriptorCount;
            else
                writes.push_back({
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = set,
                    .dstBinding = texture.binding,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    .pImageInfo = &imageInfos.back(),
                });
        }
        for (const auto& attachment : bindings.attachments) {
            auto view = pipeline->internalRenderPass->inputAttachmentView(
                frame->swapchain(), pipeline->subpassIndex, attachment.type,
                attachment.index, frame->framebufferIndex());
            imageInfos.push_back({.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL});
            writes.push_back({
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = set,
                .dstBinding = attachment.binding,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
                .pImageInfo = &imageInfos.back(),
            });
        }
        vkUpdateDescriptorSets(device->vkDevice, writes.size(), writes.data(), 0, nullptr);
    }
};

class VulkanDescriptorSetBuilder : public IVulkanDescriptorSetBuilder {
public:
    VulkanDescriptorSetBuilder(IVulkanDevice* device, IResourceGroup* owner,
                               hotfish::ResourceGroup* resourceGroup)
        : device(device), owner(owner), resourceGroup(resourceGroup) {}

    ~VulkanDescriptorSetBuilder() override { IResourceOwner::dispose(); }

    hotfish::binding_t addUniform(size_t size) override {
        checkOpen();
        using Flag = hotfish::BufferUsageFlag;
        auto alignment = device->vkDeviceProperties()->limits.minUniformBufferOffsetAlignment;
        return addFrameBuffer(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, size, alignment, Flag::Uniform | Flag::Shared);
    }

    hotfish::binding_t addUniform(hotfish::Buffer* buffer, size_t size, size_t offset) override {
        return addBuffer(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, buffer, size, offset);
    }

    hotfish::binding_t addData(hotfish::Buffer* buffer, size_t size, size_t offset) override {
        return addBuffer(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffer, size, offset);
    }

    hotfish::binding_t addPerFrameData(size_t size, hotfish::BufferUsage usage) override {
        checkOpen();
        auto alignment = device->vkDeviceProperties()->limits.minStorageBufferOffsetAlignment;
        return addFrameBuffer(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, size, alignment, usage);
    }

    hotfish::dynamic_binding_t addDynamicBuffer(hotfish::Buffer* buffer, size_t size) override {
        return addBuffer(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, buffer, size, 0);
    }

    hotfish::binding_t addTexture(hotfish::Image* image) override {
        return addTextureArray({image});
    }

    hotfish::binding_t addTextureArray(const std::vector<hotfish::Image*>& images) override {
        checkOpen();
        for (auto image : images)
            track(*static_cast<IVulkanImage*>(image));
        auto binding = addLayoutBinding(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, images.size(),
                                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
        for (auto image : images)
            addTextureViewAndSampler(*static_cast<IVulkanImage*>(image), binding);
        return binding;
    }

    hotfish::binding_t addInputAttachment(hotfish::PipelineAttachmentType type, unsigned index) override {
        auto binding = addLayoutBinding(VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT);
        bindings.attachments.push_back({binding, type, index});
        return binding;
    }

    void addDisposalCallback(std::function<void(hotfish::DescriptorSet*)> callback) override {
        checkOpen();
        callbacks.push_back(std::move(callback));
    }

    hotfish::DescriptorSet* create() override {
        checkOpen();
        auto descriptor = std::make_unique<VulkanDescriptorSet>(device, bindings, poolSizes);
        for (const auto& dependency : dependencies) {
            auto resource = dependency.lock();
            if (!resource)
                throw std::logic_error("descriptor resource group has been closed");
            resource->activeGroup();
            descriptor->dependOn(std::move(resource));
        }
        descriptor->layout = std::make_shared<DescriptorSetLayout>(device->vkDevice);
        VkDescriptorSetLayoutCreateInfo layoutInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = static_cast<uint32_t>(layoutBindings.size()),
            .pBindings = layoutBindings.data(),
        };
        guard_config("creating a descriptor set layout",
            vkCreateDescriptorSetLayout(device->vkDevice, &layoutInfo, nullptr, &descriptor->layout->handle));
        descriptor->initialize();
        auto result = owner->own(std::move(descriptor));
        result->callbacks = std::move(callbacks);
        IResourceOwner::dispose();
        return result;
    }

protected:
    void dispose(bool disposing) override {
        bindings = {};
        layoutBindings.clear();
        poolSizes.clear();
        dependencies.clear();
        callbacks.clear();
    }

private:
    IVulkanDevice* device;
    IResourceGroup* owner;
    hotfish::ResourceGroup* resourceGroup;
    DescriptorBindings bindings;
    std::vector<VkDescriptorSetLayoutBinding> layoutBindings;
    std::vector<VkDescriptorPoolSize> poolSizes;
    std::vector<std::weak_ptr<IResourceOwner>> dependencies;
    DisposalCallbacks callbacks;

    void checkOpen() const {
        if (disposed())
            throw std::logic_error("descriptor builder is closed or has already created a descriptor set");
    }

    void track(IResourceOwner& resource) {
        if (resource.activeGroup()->device != device)
            throw std::logic_error("cannot bind a resource from another device");
        dependencies.push_back(resource.weak_from_this());
    }

    hotfish::binding_t addLayoutBinding(VkDescriptorType type, uint32_t count,
                                        VkShaderStageFlags stages = VK_SHADER_STAGE_ALL_GRAPHICS) {
        checkOpen();
        auto binding = static_cast<hotfish::binding_t>(layoutBindings.size());
        layoutBindings.push_back({binding, type, count, stages, nullptr});
        if (count != 0) {
            auto it = std::find_if(poolSizes.begin(), poolSizes.end(),
                                   [type](const auto& size) { return size.type == type; });
            if (it != poolSizes.end())
                it->descriptorCount += count;
            else
                poolSizes.push_back({type, count});
        }
        return binding;
    }

    hotfish::binding_t addBuffer(VkDescriptorType type, hotfish::Buffer* buffer,
                                  size_t size, size_t offset, size_t stride = 0) {
        checkOpen();
        auto* internal = static_cast<IBuffer*>(buffer);
        if (internal)
            track(*internal);
        else if (!device->features.nullDescriptor && !bindings.emptyBuffer) {
            // A short range keeps empty arrays, such as the scene's light list, empty.
            constexpr char zero[sizeof(uint32_t)]{};
            using Flag = hotfish::BufferUsageFlag;
            auto* empty = resourceGroup->allocateBuffer(sizeof(zero), Flag::Uniform | Flag::Storage | Flag::Shared);
            empty->setData(0, zero, sizeof(zero));
            bindings.emptyBuffer = static_cast<IBuffer*>(empty);
            track(*bindings.emptyBuffer);
        }
        auto binding = addLayoutBinding(type, 1);
        bindings.buffers.push_back({binding, type, internal, size, offset, stride});
        return binding;
    }

    hotfish::binding_t addFrameBuffer(VkDescriptorType type, size_t size, size_t alignment,
                                       hotfish::BufferUsage usage) {
        checkOpen();
        auto stride = (size + alignment - 1) / alignment * alignment;
        auto* buffer = size == 0 ? nullptr : resourceGroup->allocateBuffer(stride * device->publicDevice()->frameSlotCount(), usage);
        return addBuffer(type, buffer, size, 0, stride);
    }

    void addTextureViewAndSampler(IVulkanImage& image, hotfish::binding_t binding) {
        const bool depth = image.format() == VK_FORMAT_D32_SFLOAT;
        const bool nearest = depth || image.format() == VK_FORMAT_R32_SINT || image.format() == VK_FORMAT_R32_SFLOAT;
        VkImageViewCreateInfo viewInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = image.vkImage,
            .viewType = image.viewType(),
            .format = image.format(),
            .subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, image.levelCount(), 0, image.layerCount()},
        };
        VkSamplerCreateInfo samplerInfo{
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR,
            .minFilter = nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR,
            .mipmapMode = nearest ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
            .anisotropyEnable = !nearest && device->features.samplerAnisotropy,
            .maxAnisotropy = device->features.samplerAnisotropy ?
                device->vkDeviceProperties()->limits.maxSamplerAnisotropy : 1.0f,
            .compareOp = VK_COMPARE_OP_ALWAYS,
            .maxLod = float(image.levelCount() - 1),
            .borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
        };
        bindings.textures.push_back({binding, viewInfo, samplerInfo});
        if (image.renderTarget)
            bindings.sampledTargets.push_back(&image);
    }
};

}  // namespace

IVulkanDescriptorSetBuilder* _newDescriptorSetBuilder(
    IVulkanDevice* device, IResourceGroup* owner, hotfish::ResourceGroup* resourceGroup) {
    return new VulkanDescriptorSetBuilder(device, owner, resourceGroup);
}
