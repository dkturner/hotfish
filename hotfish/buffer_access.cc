// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"

namespace {

struct Access {
    VkPipelineStageFlags stages = 0;
    VkAccessFlags reads = 0, writes = 0;
};

template<class State>
auto split(std::map<size_t, State>& ranges, size_t offset) {
    auto next = ranges.lower_bound(offset);
    if (next != ranges.end() && next->first == offset)
        return next;
    return ranges.emplace_hint(next, offset, next == ranges.begin() ? State{} : std::prev(next)->second);
}

class Barriers {
public:
    void add(IBuffer& buffer, size_t offset, size_t size, BufferScope source, BufferScope destination) {
        VkBufferMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = source.access, .dstAccessMask = destination.access,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buffer.vkBuffer, .offset = offset, .size = size,
        };
        // The usual compute-to-compute dependency fits entirely on the stack.
        if (source.stages == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT &&
            destination.stages == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT && count < compute.size()) {
            compute[count++] = barrier;
        } else {
            groups[{source.stages, destination.stages}].push_back(barrier);
        }
    }

    void record(VkCommandBuffer command) const {
        if (count)
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, count, compute.data(), 0, nullptr);
        for (const auto& [stages, barriers] : groups)
            vkCmdPipelineBarrier(command, stages.first, stages.second, 0,
                                 0, nullptr, barriers.size(), barriers.data(), 0, nullptr);
    }

private:
    std::array<VkBufferMemoryBarrier, 8> compute;
    uint32_t count = 0;
    std::map<std::pair<VkPipelineStageFlags, VkPipelineStageFlags>, std::vector<VkBufferMemoryBarrier>> groups;
};

bool covers(BufferScope available, BufferScope required) {
    return (available.stages & required.stages) == required.stages &&
           (available.access & required.access) == required.access;
}

void applyAccess(Barriers& barriers, IBuffer& buffer, size_t offset, size_t size,
                 BufferAccessState& state, Access access) {
    if (access.writes) {
        auto source = state.writer;
        for (const auto& reader : state.readers)
            source.stages |= reader.stages;
        if (source.stages) {
            // Waiting for a prior read only needs an execution dependency.
            const auto visibility = source.access ? access.reads | access.writes : 0;
            barriers.add(buffer, offset, size, source, {access.stages, visibility});
        }
        state.writer = {access.stages, access.writes};
        state.readers.clear();
        state.hostVisible = false;
        return;
    }

    const BufferScope reader{access.stages, access.reads};
    if (std::ranges::any_of(state.readers, [&](auto previous) { return covers(previous, reader); }))
        return;
    if (state.writer.stages)
        barriers.add(buffer, offset, size, state.writer, reader);
    std::erase_if(state.readers, [&](auto previous) { return covers(reader, previous); });
    state.readers.push_back(reader);
}

void mergeRanges(BufferAccessRanges& ranges) {
    for (auto it = ranges.begin(); it != ranges.end();) {
        auto next = std::next(it);
        if (next != ranges.end() && next->second == it->second)
            ranges.erase(next);
        else
            it = next;
    }
}

} // namespace

void ResourceAccessTracker::record(VkCommandBuffer command, std::span<const BufferAccess> accesses) {
    // Most tensor kernels bind a handful of disjoint ranges. Avoid allocating
    // a second interval map for them. Overlapping aliases must still be combined
    // into a single access before consulting submission history.
    bool disjoint = accesses.size() <= 16;
    for (size_t i = 0; disjoint && i < accesses.size(); ++i) {
        const auto& a = accesses[i];
        for (const auto& b : accesses.first(i)) {
            if (a.buffer == b.buffer && a.offset < b.offset + b.size && b.offset < a.offset + a.size) {
                disjoint = false;
                break;
            }
        }
    }
    // Keep speculative changes local until the queue accepts the submission.
    Barriers barriers;
    auto apply = [&](IBuffer* buffer, size_t offset, size_t end, Access access) {
        auto& history = buffers.try_emplace(buffer, buffer->submittedAccess).first->second;
        const auto stop = split(history, end);
        for (auto span = split(history, offset); span != stop; ++span)
            applyAccess(barriers, *buffer, span->first, std::next(span)->first - span->first,
                        span->second, access);
        mergeRanges(history);
    };
    if (disjoint) {
        for (const auto& a : accesses)
            if (a.size) apply(a.buffer, a.offset, a.offset + a.size, {a.stages, a.reads, a.writes});
        barriers.record(command);
        return;
    }

    std::map<IBuffer*, std::map<size_t, Access>> operation;
    for (const auto& access : accesses) {
        if (!access.size)
            continue;
        auto& ranges = operation[access.buffer];
        const auto end = split(ranges, access.offset + access.size);
        for (auto it = split(ranges, access.offset); it != end; ++it) {
            it->second.stages |= access.stages;
            it->second.reads |= access.reads;
            it->second.writes |= access.writes;
        }
    }

    for (const auto& [buffer, ranges] : operation) {
        for (auto it = ranges.begin(); it != ranges.end(); ++it) {
            const auto& [offset, access] = *it;
            if (access.stages) apply(buffer, offset, std::next(it)->first, access);
        }
    }
    barriers.record(command);
}

void ResourceAccessTracker::finishHostReads(VkCommandBuffer command) {
    Barriers barriers;
    for (auto& [buffer, ranges] : buffers) {
        if (!buffer->usage().shared())
            continue;
        for (auto it = ranges.begin(); it != ranges.end(); ++it) {
            auto& [offset, state] = *it;
            if (!state.writer.stages || state.hostVisible)
                continue;
            auto next = std::next(it);
            const auto end = next == ranges.end() ? buffer->size() : next->first;
            barriers.add(*buffer, offset, end - offset, state.writer,
                         {VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT});
            state.hostVisible = true;
        }
    }
    barriers.record(command);
}

void ResourceAccessTracker::publish() noexcept {
    for (auto& [buffer, history] : buffers)
        buffer->submittedAccess.swap(history);
    buffers.clear();
    for (auto& [image, states] : images)
        image->submittedLayouts.swap(states);
    images.clear();
}

namespace {

struct ImageAccess {
    VkPipelineStageFlags stage;
    VkAccessFlags flags;
};

static ImageAccess imageAccess(VkImageLayout layout, VkAccessFlags storage) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_GENERAL:
            return {VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, storage};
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

} // namespace

void ResourceAccessTracker::transitionImage(VkCommandBuffer command, IVulkanImage& image, uint32_t layer,
                                            VkImageLayout next, uint32_t mip, VkAccessFlags storageAccess) {
    auto& layouts = images.try_emplace(&image, image.submittedLayouts).first->second;
    auto& prior = layouts[layer * image.levelCount() + mip];
    // GENERAL can stay unchanged across dependent dispatches. Only consecutive
    // reads can safely share a layout without ordering the shader accesses.
    if (prior.layout == next && next != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
        next != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
        !((prior.storageAccess | storageAccess) & VK_ACCESS_SHADER_WRITE_BIT))
        return;
    const auto source = imageAccess(prior.layout, prior.storageAccess);
    const auto destination = imageAccess(next, storageAccess);
    const VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = source.flags, .dstAccessMask = destination.flags,
        .oldLayout = prior.layout, .newLayout = next,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image.vkImage,
        .subresourceRange = {image.format() == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
                             mip, 1, layer, 1},
    };
    vkCmdPipelineBarrier(command, source.stage, destination.stage,
        0, 0, nullptr, 0, nullptr, 1, &barrier);
    prior = {next, storageAccess, prior.written || (storageAccess & VK_ACCESS_SHADER_WRITE_BIT) ||
                                  next == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
}
