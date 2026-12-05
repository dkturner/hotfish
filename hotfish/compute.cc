// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"

using namespace hotfish;

IComputePipeline::~IComputePipeline() { IResourceOwner::dispose(); }

void IComputePipeline::dispose(bool) {
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
}

ComputeDescriptors::~ComputeDescriptors() { vkDestroyDescriptorPool(device, pool, nullptr); }

std::unique_ptr<IComputePipeline> _newComputePipeline(
    IVulkanDevice& device, const Shader& shader, uint32_t bindingCount, uint32_t pushConstantBytes) {
    if (!device.supportsCompute())
        throw feature_not_available("the device queue does not support compute", VK_ERROR_FEATURE_NOT_PRESENT);
    const auto& limits = device.vkDeviceProperties()->limits;
    if (bindingCount > std::min(limits.maxDescriptorSetStorageBuffers, limits.maxPerStageDescriptorStorageBuffers))
        throw std::invalid_argument("too many compute storage bindings for this device");
    if (pushConstantBytes % 4 || pushConstantBytes > limits.maxPushConstantsSize)
        throw std::invalid_argument("invalid compute push constant size");
    auto result = std::make_unique<IComputePipeline>(device.vkDevice);
    result->bindingCount = bindingCount;
    result->pushConstantBytes = pushConstantBytes;
    std::vector<VkDescriptorSetLayoutBinding> bindings(bindingCount);
    for (uint32_t i = 0; i < bindingCount; ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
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

void _recordCompute(IVulkanDevice& device, VkCommandBuffer commands, const ComputeDispatch& command,
                    std::vector<std::unique_ptr<ComputeDescriptors>>& descriptorPools,
                    const std::function<void(IResourceOwner&)>& retain) {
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
    std::vector<VkBufferMemoryBarrier> before, after;
    for (const auto& [region, access] : command.bindings) {
        auto* buffer = dynamic_cast<IBuffer*>(region.buffer);
        if (!buffer || !buffer->usage().has(BufferUsageFlag::Storage))
            throw std::invalid_argument("compute bindings require storage buffers");
        if (!region.byteSize || region.byteOffset > buffer->size() ||
            region.byteSize > buffer->size() - region.byteOffset ||
            region.byteSize > limits.maxStorageBufferRange ||
            region.byteOffset % limits.minStorageBufferOffsetAlignment)
            throw std::invalid_argument("invalid compute storage buffer range or alignment");
        retain(*buffer);
        buffers.push_back({buffer->vkBuffer, region.byteOffset, region.byteSize});
        VkAccessFlags shaderAccess = 0;
        if (access != ComputeAccess::write)
            shaderAccess |= VK_ACCESS_SHADER_READ_BIT;
        if (access != ComputeAccess::read)
            shaderAccess |= VK_ACCESS_SHADER_WRITE_BIT;
        before.push_back({
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
            .dstAccessMask = shaderAccess,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buffer->vkBuffer, .offset = region.byteOffset, .size = region.byteSize,
        });
        if (shaderAccess & VK_ACCESS_SHADER_WRITE_BIT) {
            auto barrier = before.back();
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
            after.push_back(barrier);
        }
    }

    auto descriptors = std::make_unique<ComputeDescriptors>(device.vkDevice);
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pipeline->bindingCount};
    VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = pipeline->bindingCount ? 1u : 0u, .pPoolSizes = &poolSize,
    };
    guard_config("creating compute descriptor pool",
                 vkCreateDescriptorPool(device.vkDevice, &poolInfo, nullptr, &descriptors->pool));
    VkDescriptorSetAllocateInfo allocation{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptors->pool, .descriptorSetCount = 1,
        .pSetLayouts = &pipeline->descriptors,
    };
    VkDescriptorSet set;
    guard_config("allocating compute descriptors", vkAllocateDescriptorSets(device.vkDevice, &allocation, &set));
    std::vector<VkWriteDescriptorSet> writes;
    for (uint32_t i = 0; i < pipeline->bindingCount; ++i)
        writes.push_back({
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffers[i],
        });
    vkUpdateDescriptorSets(device.vkDevice, writes.size(), writes.data(), 0, nullptr);
    descriptorPools.push_back(std::move(descriptors));

    // The first implementation orders declared ranges on a single queue.
    constexpr auto queueAndHost = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT;
    if (!before.empty())
        vkCmdPipelineBarrier(commands, queueAndHost, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, nullptr, before.size(), before.data(), 0, nullptr);
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0, 1, &set, 0, nullptr);
    if (!command.pushConstants.empty())
        vkCmdPushConstants(commands, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, command.pushConstants.size(), command.pushConstants.data());
    vkCmdDispatch(commands, command.groups[0], command.groups[1], command.groups[2]);
    if (!after.empty())
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queueAndHost, 0,
                             0, nullptr, after.size(), after.data(), 0, nullptr);
}

void _submitCompute(IVulkanDevice& device, std::span<const ComputeDispatch> commands) {
    if (commands.empty())
        return;
    VkCommandBuffer buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<std::shared_ptr<ResourceGroupStorage>> groups;
    std::vector<std::unique_ptr<ComputeDescriptors>> descriptors;
    DisposalGuard cleanup;
    cleanup.guard([&] {
        if (fence)
            vkDestroyFence(device.vkDevice, fence, nullptr);
        if (buffer)
            vkFreeCommandBuffers(device.vkDevice, device.vkCommandPool(), 1, &buffer);
    });
    VkCommandBufferAllocateInfo allocation{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = device.vkCommandPool(),
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    guard_config("allocating compute command buffer", vkAllocateCommandBuffers(device.vkDevice, &allocation, &buffer));
    VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    guard_config("starting compute command buffer", vkBeginCommandBuffer(buffer, &begin));
    auto retain = [&](IResourceOwner& resource) {
        resource.checkAccess();
        auto group = resource.activeGroup();
        if (!group || group->device != &device)
            throw std::invalid_argument("compute resource belongs to another device");
        if (std::ranges::find(groups, group) == groups.end())
            groups.emplace_back(std::move(group));
    };
    for (const auto& command : commands)
        _recordCompute(device, buffer, command, descriptors, retain);
    guard_config("ending compute command buffer", vkEndCommandBuffer(buffer));
    VkFenceCreateInfo fenceInfo{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    guard_config("creating compute fence", vkCreateFence(device.vkDevice, &fenceInfo, nullptr, &fence));
    VkSubmitInfo submission{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &buffer,
    };
    guard_config("submitting compute work", vkQueueSubmit(device.vkGraphicsQueue(), 1, &submission, fence));
    guard_config("waiting for compute work", vkWaitForFences(device.vkDevice, 1, &fence, VK_TRUE, UINT64_MAX));
}
