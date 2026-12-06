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
        groups[{source.stages, destination.stages}].push_back({
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = source.access, .dstAccessMask = destination.access,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buffer.vkBuffer, .offset = offset, .size = size,
        });
    }

    void record(VkCommandBuffer command) const {
        for (const auto& [stages, barriers] : groups)
            vkCmdPipelineBarrier(command, stages.first, stages.second, 0,
                                 0, nullptr, barriers.size(), barriers.data(), 0, nullptr);
    }

private:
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
        state = {.writer = {access.stages, access.writes}};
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

void BufferAccessTracker::record(VkCommandBuffer command, std::span<const BufferAccess> accesses) {
    // Combine aliases within one operation before comparing them to earlier operations.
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

    Barriers barriers;
    for (const auto& [buffer, ranges] : operation) {
        // Keep speculative changes local until the queue accepts the submission.
        auto& history = buffers.try_emplace(buffer, buffer->submittedAccess).first->second;
        for (auto it = ranges.begin(); it != ranges.end(); ++it) {
            const auto& [offset, access] = *it;
            if (!access.stages)
                continue;
            const auto stop = split(history, std::next(it)->first);
            for (auto span = split(history, offset); span != stop; ++span)
                applyAccess(barriers, *buffer, span->first, std::next(span)->first - span->first,
                            span->second, access);
        }
        mergeRanges(history);
    }
    barriers.record(command);
}

void BufferAccessTracker::finishHostReads(VkCommandBuffer command) {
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

void BufferAccessTracker::publish() noexcept {
    for (auto& [buffer, history] : buffers)
        buffer->submittedAccess.swap(history);
    buffers.clear();
}
