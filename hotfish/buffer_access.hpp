// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

class IBuffer;
class IVulkanImage;

struct ImageState {
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkAccessFlags storageAccess = 0;
    bool written = false;
};

struct BufferAccess {
    IBuffer* buffer;
    size_t offset, size;
    VkPipelineStageFlags stages;
    VkAccessFlags reads, writes = 0;
};

struct BufferScope {
    VkPipelineStageFlags stages = 0;
    VkAccessFlags access = 0;
    bool operator==(const BufferScope&) const = default;
};

struct BufferAccessState {
    BufferScope writer;
    std::vector<BufferScope> readers;
    bool hostVisible = false;
    bool operator==(const BufferAccessState&) const = default;
};

// Each entry describes the bytes from its offset to the next entry or the buffer end.
using BufferAccessRanges = std::map<size_t, BufferAccessState>;

class HOTFISH_LOCAL ResourceAccessTracker {
public:
    void record(VkCommandBuffer command, std::span<const BufferAccess> accesses);
    void transitionImage(VkCommandBuffer command, IVulkanImage& image, uint32_t layer, VkImageLayout next,
                         uint32_t mip = 0, VkAccessFlags storageAccess = 0);
    void finishHostReads(VkCommandBuffer command);
    void publish() noexcept;

private:
    std::map<IBuffer*, BufferAccessRanges> buffers;
    std::map<IVulkanImage*, std::vector<ImageState>> images;
};
