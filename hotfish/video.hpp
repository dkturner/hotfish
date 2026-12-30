// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "common.hpp"

namespace hotfish::video {

// Each invocation consumes a completed frame, returning one Annex B access unit.
// GPU encoders consume NV12 directly. CPU encoders receive planar I420.
struct Encoder {
    virtual ~Encoder() = default;
    virtual void prepare(IBuffer&) {}
    virtual std::vector<uint8_t> encode(IBuffer& buffer, ISemaphore& ready, uint64_t sequence) = 0;
};

std::unique_ptr<Encoder> vulkan(IVulkanDevice& device, VkExtent2D size, VideoSettings settings);
}
