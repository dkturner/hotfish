// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "upload.hpp"
#include <shared_mutex>

using namespace hotfish;

IComputePipeline::~IComputePipeline() { IResourceOwner::dispose(); }

void IComputePipeline::dispose(bool) {
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
}

std::unique_ptr<IComputePipeline> _newComputePipeline(
    IVulkanDevice& device, const Shader& shader, uint32_t bindingCount, uint32_t pushConstantBytes,
    uint32_t storageImageCount) {
    if (!device.supportsCompute())
        throw feature_not_available("the device queue does not support compute", VK_ERROR_FEATURE_NOT_PRESENT);
    const auto& limits = device.vkDeviceProperties()->limits;
    if (storageImageCount > bindingCount || bindingCount > limits.maxPerStageResources ||
        storageImageCount > std::min(limits.maxDescriptorSetStorageImages, limits.maxPerStageDescriptorStorageImages) ||
        bindingCount - storageImageCount > std::min(limits.maxDescriptorSetStorageBuffers, limits.maxPerStageDescriptorStorageBuffers))
        throw std::invalid_argument("too many compute storage bindings for this device");
    if (pushConstantBytes % 4 || pushConstantBytes > limits.maxPushConstantsSize)
        throw std::invalid_argument("invalid compute push constant size");
    auto result = std::make_unique<IComputePipeline>(device.vkDevice);
    result->bindingCount = bindingCount;
    result->storageImageCount = storageImageCount;
    result->pushConstantBytes = pushConstantBytes;
    std::vector<VkDescriptorSetLayoutBinding> bindings(bindingCount);
    for (uint32_t i = 0; i < bindingCount; ++i)
        bindings[i] = {i, i < bindingCount - storageImageCount ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                                              : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                       1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo descriptorInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindingCount, .pBindings = bindings.data(),
    };
    guard_config("creating compute descriptor layout",
        vkCreateDescriptorSetLayout(device.vkDevice, &descriptorInfo, nullptr, &result->descriptors));
    const VkPushConstantRange pushRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstantBytes};
    VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &result->descriptors,
        .pushConstantRangeCount = pushConstantBytes ? 1u : 0u, .pPushConstantRanges = &pushRange,
    };
    guard_config("creating compute pipeline layout",
                 vkCreatePipelineLayout(device.vkDevice, &layoutInfo, nullptr, &result->layout));
    VkShaderModuleCreateInfo moduleInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = shader.sizeBytes(), .pCode = shader.data(),
    };
    VkShaderModule module = VK_NULL_HANDLE;
    guard_config("creating compute shader module", vkCreateShaderModule(device.vkDevice, &moduleInfo, nullptr, &module));
    VkComputePipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
        },
        .layout = result->layout,
    };
    auto status = vkCreateComputePipelines(device.vkDevice, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &result->pipeline);
    vkDestroyShaderModule(device.vkDevice, module, nullptr);
    guard_config("creating compute pipeline", status);
    return result;
}

RecordedCompute _prepareCompute(IVulkanDevice& device, const ComputeDispatch& command,
                                TransientDescriptorPools::Batch& descriptorPools,
                                const std::function<void(IResourceOwner&)>& retain, VkDescriptorSet descriptorsToReuse) {
    auto* pipeline = dynamic_cast<IComputePipeline*>(command.pipeline);
    if (!pipeline || pipeline->device != device.vkDevice)
        throw std::invalid_argument("compute pipeline belongs to another device");
    if (command.bindings.size() != pipeline->bindingCount ||
        command.pushConstants.size() != pipeline->pushConstantBytes)
        throw std::invalid_argument("dispatch bindings or push constants do not match the pipeline");
    const auto& limits = device.vkDeviceProperties()->limits;
    for (size_t i = 0; i < command.groups.size(); ++i)
        if (!command.groups[i] || command.groups[i] > limits.maxComputeWorkGroupCount[i])
            throw std::invalid_argument("dispatch group count exceeds device limits");

    retain(*pipeline);
    std::vector<VkDescriptorBufferInfo> buffers;
    std::vector<BufferAccess> accesses;
    VkBuffer indirect = VK_NULL_HANDLE;
    if (command.indirect.buffer) {
        constexpr size_t argumentBytes = 3 * sizeof(uint32_t);
        const auto& region = command.indirect;
        auto* buffer = dynamic_cast<IBuffer*>(region.buffer);
        if (!buffer || !buffer->usage().has(BufferUsageFlag::Indirect))
            throw std::invalid_argument("indirect dispatch arguments require an Indirect buffer");
        if (region.byteOffset % sizeof(uint32_t) || region.byteSize < argumentBytes ||
            region.byteOffset > buffer->size() || buffer->size() - region.byteOffset < argumentBytes)
            throw std::invalid_argument("invalid indirect dispatch argument range or alignment");
        retain(*buffer);
        indirect = buffer->vkBuffer;
        accesses.push_back({buffer, region.byteOffset, argumentBytes, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT});
    }
    const uint32_t bufferCount = pipeline->bindingCount - pipeline->storageImageCount;
    std::vector<std::pair<IVulkanImage*, VkAccessFlags>> images;
    std::vector<VkDescriptorImageInfo> views;
    for (uint32_t slot = 0; slot < pipeline->bindingCount; ++slot) {
        const auto& [region, access, image] = command.bindings[slot];
        if (slot >= bufferCount) {
            auto* storage = dynamic_cast<IVulkanImage*>(image);
            if (!storage || !storage->storageView || region.buffer || region.byteOffset || region.byteSize)
                throw std::invalid_argument("compute binding requires a storage-enabled 2D image");
            retain(*storage);
            const VkAccessFlags flags = (access == ComputeAccess::write ? 0u : VkAccessFlags{VK_ACCESS_SHADER_READ_BIT}) |
                                        (access == ComputeAccess::read ? 0u : VkAccessFlags{VK_ACCESS_SHADER_WRITE_BIT});
            auto previous = std::ranges::find_if(images, [storage](auto entry) { return entry.first == storage; });
            if (previous == images.end())
                images.emplace_back(storage, flags);
            else
                previous->second |= flags;
            if (!descriptorsToReuse)
                views.push_back({VK_NULL_HANDLE, storage->storageView, VK_IMAGE_LAYOUT_GENERAL});
            continue;
        }
        if (image) throw std::invalid_argument("expected a storage buffer at this binding");
        auto* buffer = dynamic_cast<IBuffer*>(region.buffer);
        if (!buffer || !buffer->usage().has(BufferUsageFlag::Storage))
            throw std::invalid_argument("compute bindings require storage buffers");
        if (!region.byteSize || region.byteOffset > buffer->size() ||
            region.byteSize > buffer->size() - region.byteOffset ||
            region.byteSize > limits.maxStorageBufferRange ||
            region.byteOffset % limits.minStorageBufferOffsetAlignment)
            throw std::invalid_argument("invalid compute storage buffer range or alignment");
        retain(*buffer);
        if (!descriptorsToReuse)
            buffers.push_back({buffer->vkBuffer, region.byteOffset, region.byteSize});
        accesses.push_back({
            buffer, region.byteOffset, region.byteSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            access == ComputeAccess::write ? 0u : VkAccessFlags{VK_ACCESS_SHADER_READ_BIT},
            access == ComputeAccess::read ? 0u : VkAccessFlags{VK_ACCESS_SHADER_WRITE_BIT},
        });
    }

    auto set = descriptorsToReuse;
    if (!set) {
        std::array<VkDescriptorPoolSize, 2> poolSizes{};
        size_t count = 0;
        if (bufferCount) poolSizes[count++] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bufferCount};
        if (!images.empty()) poolSizes[count++] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, pipeline->storageImageCount};
        const auto sizes = std::span(poolSizes.data(), count);
        set = device.transientDescriptors.allocate(device.vkDevice, descriptorPools, pipeline->descriptors, sizes);
        std::vector<VkWriteDescriptorSet> writes;
        for (uint32_t i = 0; i < bufferCount; ++i)
            writes.push_back({
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = set, .dstBinding = i, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffers[i],
            });
        for (uint32_t i = 0; i < views.size(); ++i)
            writes.push_back({
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = set, .dstBinding = bufferCount + i, .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &views[i],
            });
        vkUpdateDescriptorSets(device.vkDevice, writes.size(), writes.data(), 0, nullptr);
    }
    return {pipeline, set, command.groups, {command.pushConstants.begin(), command.pushConstants.end()},
            std::move(accesses), indirect, command.indirect.byteOffset, std::move(images)};
}

RecordedComputeBatch _prepareComputeBatch(IVulkanDevice& device, ComputeBatch batch,
                                          TransientDescriptorPools::Batch& descriptorPools,
                                          const std::function<void(IResourceOwner&)>& retain) {
    RecordedComputeBatch result{{}, batch.repetitions};
    result.commands.reserve(batch.commands.size());
    for (size_t i = 0; i < batch.commands.size(); ++i) {
        VkDescriptorSet reuse = VK_NULL_HANDLE;
        if (!batch.descriptorSources.empty() && batch.descriptorSources[i] != i)
            reuse = result.commands.at(batch.descriptorSources[i]).descriptors;
        result.commands.push_back(_prepareCompute(device, batch.commands[i], descriptorPools, retain, reuse));
    }
    return result;
}

void RecordedComputeBatch::record(VkCommandBuffer command, ResourceAccessTracker& tracker) const {
    for (uint32_t pass = 0; pass < repetitions; ++pass)
        for (const auto& dispatch : commands)
            dispatch.record(command, tracker);
}

void RecordedCompute::record(VkCommandBuffer command, ResourceAccessTracker& tracker) const {
    tracker.record(command, accesses);
    for (const auto& [image, flags] : images)
        tracker.transitionImage(command, *image, 0, VK_IMAGE_LAYOUT_GENERAL, 0, flags);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0, 1, &descriptors, 0, nullptr);
    if (!pushConstants.empty())
        vkCmdPushConstants(command, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           pushConstants.size(), pushConstants.data());
    if (indirect)
        vkCmdDispatchIndirect(command, indirect, indirectOffset);
    else
        vkCmdDispatch(command, groups[0], groups[1], groups[2]);
}

FrameQueries::FrameQueries(IVulkanDevice& owner) : device(owner.vkDevice) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(owner.vkPhysicalDevice(), &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(owner.vkPhysicalDevice(), &count, families.data());
    bits = families.at(owner.vkGraphicsQueueFamily()).timestampValidBits;
    millisecondsPerTick = owner.vkDeviceProperties()->limits.timestampPeriod * 1e-6;
}

FrameQueries::~FrameQueries() {
    if (pool) vkDestroyQueryPool(device, pool, nullptr);
}

void FrameQueries::begin(VkCommandBuffer command, size_t intervals) {
    if (!bits) return;
    profile.gpuMilliseconds = 0;
    if (!intervals) return;
    if (intervals >= UINT32_MAX) throw std::length_error("too many GPU profiling intervals");
    ticks.resize(intervals + 1);
    profile.passes.reserve(intervals);
    const VkQueryPoolCreateInfo info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = uint32_t(ticks.size())};
    guard_config("creating frame timestamp queries", vkCreateQueryPool(device, &info, nullptr, &pool));
    vkCmdResetQueryPool(command, pool, 0, info.queryCount);
    vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
}

void FrameQueries::mark(VkCommandBuffer command, std::string_view label) {
    if (!pool) return;
    profile.passes.push_back({std::string(label), 0});
    vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, uint32_t(profile.passes.size()));
}

// Called only after completion, under the submission lock. No allocations or
// driver waits during retirement, even when nobody ever reads the profile.
void FrameQueries::collect() noexcept {
    if (!pool) return;
    result = vkGetQueryPoolResults(device, pool, 0, uint32_t(ticks.size()), ticks.size() * sizeof(uint64_t),
                                   ticks.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    vkDestroyQueryPool(device, std::exchange(pool, VK_NULL_HANDLE), nullptr);
    if (result != VK_SUCCESS) return;
    const uint64_t mask = UINT64_MAX >> (64 - bits);
    for (size_t i = 0; i < profile.passes.size(); ++i) {
        const double ms = ((ticks[i + 1] - ticks[i]) & mask) * millisecondsPerTick;
        profile.passes[i].gpuMilliseconds = ms;
        *profile.gpuMilliseconds += ms;
    }
}

class PendingSubmission final : public ComputeSubmission {
public:
    explicit PendingSubmission(IVulkanDevice& device) : device(device.vkDevice), pool(device.vkCommandPool()) {}
    ~PendingSubmission() override { retire(); }

    bool ready() const override {
        std::shared_lock lock(mutex);
        if (!fence)
            return true;
        const auto status = vkGetFenceStatus(device, fence);
        if (status == VK_NOT_READY)
            return false;
        guard_config("checking submitted GPU work", status);
        return true;
    }

    void wait() override {
        std::shared_lock lock(mutex);
        if (fence)
            guard_config("waiting for submitted GPU work", vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    std::optional<FrameProfile> profile() override {
        if (!queries) return std::nullopt;
        wait();
        std::lock_guard lock(mutex);
        queries->collect();
        guard_config("reading frame timestamps", queries->result);
        return queries->profile;
    }

    void retire(TransientDescriptorPools* poolCache = nullptr) noexcept {
        std::lock_guard lock(mutex);
        if (queries && submitted) queries->collect();
        if (fence)
            vkDestroyFence(device, std::exchange(fence, VK_NULL_HANDLE), nullptr);
        if (buffer)
            vkFreeCommandBuffers(device, pool, 1, &buffer);
        buffer = VK_NULL_HANDLE;
        if (poolCache)
            poolCache->recycle(descriptors);
        else
            descriptors.clear();
        groups.clear();
    }

    std::unique_ptr<FrameQueries> queries;
    bool submitted = false;
    VkDevice device;
    VkCommandPool pool;
    VkCommandBuffer buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<std::shared_ptr<ResourceGroupStorage>> groups;
    TransientDescriptorPools::Batch descriptors;

private:
    mutable std::shared_mutex mutex;
};

void _collectSubmissions(IVulkanDevice& device) {
    device.allocMgr()->uploads->collect();
    std::erase_if(device.pendingSubmissions, [&device](const auto& job) {
        if (!job->ready())
            return false;
        job->retire(&device.transientDescriptors);
        return true;
    });
}

void _retireSubmissions(IVulkanDevice& device) noexcept {
    if (auto* allocator = device.allocMgr())
        allocator->uploads->collect();
    for (const auto& job : device.pendingSubmissions)
        job->retire(&device.transientDescriptors);
    device.pendingSubmissions.clear();
}

static void enqueue(IVulkanDevice& device, const VkSubmitInfo& submission,
                    const std::shared_ptr<PendingSubmission>& job) {
    const VkFenceCreateInfo fenceInfo{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    guard_config("creating a submission fence", vkCreateFence(device.vkDevice, &fenceInfo, nullptr, &job->fence));
    device.pendingSubmissions.reserve(device.pendingSubmissions.size() + 1);
    std::lock_guard lock(device.queueMutex);
    guard_config("submitting GPU work", vkQueueSubmit(device.vkGraphicsQueue(), 1, &submission, job->fence));
    job->submitted = true;
    if (job->queries) {
        const auto elapsed = std::chrono::steady_clock::now() - job->queries->submitStart;
        job->queries->profile.cpuSubmitMilliseconds = std::chrono::duration<double, std::milli>(elapsed).count();
    }
    device.pendingSubmissions.push_back(job);
}

std::shared_ptr<ComputeSubmission> _submitFrame(IVulkanDevice& device, const VkSubmitInfo& submission,
                                                 std::unique_ptr<FrameQueries> queries) {
    _collectSubmissions(device);
    auto job = std::make_shared<PendingSubmission>(device);
    job->queries = std::move(queries);
    enqueue(device, submission, job);
    return job;
}

std::shared_ptr<ComputeSubmission> _submitCompute(IVulkanDevice& device, ComputeBatch batch) {
    _collectSubmissions(device);
    auto job = std::make_shared<PendingSubmission>(device);
    if (batch.commands.empty() || !batch.repetitions)
        return job;
    VkCommandBufferAllocateInfo allocation{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = job->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    guard_config("allocating compute command buffer", vkAllocateCommandBuffers(device.vkDevice, &allocation, &job->buffer));
    VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    guard_config("starting compute command buffer", vkBeginCommandBuffer(job->buffer, &begin));
    auto retainGroup = [&](std::shared_ptr<ResourceGroupStorage> group) {
        if (!group || group->closed || group->device != &device)
            throw std::invalid_argument("compute resource belongs to another device");
        if (std::ranges::find(job->groups, group) == job->groups.end())
            job->groups.emplace_back(std::move(group));
    };
    auto retain = [&](IResourceOwner& resource) {
        resource.checkAccess();
        retainGroup(resource.activeGroup());
        for (const auto& dependency : resource.dependencyGroups())
            retainGroup(dependency.lock());
    };
    ResourceAccessTracker tracker;
    if (batch.repetitions == 1 && batch.descriptorSources.empty()) {
        for (const auto& command : batch.commands)
            _prepareCompute(device, command, job->descriptors, retain).record(job->buffer, tracker);
    } else {
        _prepareComputeBatch(device, batch, job->descriptors, retain).record(job->buffer, tracker);
    }
    tracker.finishHostReads(job->buffer);
    guard_config("ending compute command buffer", vkEndCommandBuffer(job->buffer));
    const auto value = UploadManager::dependency(job->groups);
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const VkTimelineSemaphoreSubmitInfo timeline{
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &value,
    };
    VkSubmitInfo submission{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = value ? &timeline : nullptr,
        .waitSemaphoreCount = value ? 1u : 0u, .pWaitSemaphores = &device.allocMgr()->uploads->timeline,
        .pWaitDstStageMask = &stage, .commandBufferCount = 1, .pCommandBuffers = &job->buffer,
    };
    enqueue(device, submission, job);
    tracker.publish();
    return job;
}
