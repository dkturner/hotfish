// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/scenegraph.hpp>
#include <hotfish/tensor.hpp>
#include "common.hpp"

namespace hotfish::scene {

struct SensorTarget::Impl {
    struct Output {
        IVulkanImage* image;
        std::unique_ptr<tensor::Tensor> pixels;
    };
    std::unique_ptr<ResourceGroup> group;
    IRenderPass* pass;
    uint32_t batch;
    std::vector<Output> outputs;

    const Output& output(SensorChannel channel) const {
        const auto& channels = pass->sensorChannels;
        auto it = std::ranges::find(channels, channel);
        if (it == channels.end())
            throw std::invalid_argument("sensor channel was not requested");
        return outputs[it - channels.begin()];
    }

    void checkFrame(DrawContext& frame) const {
        if (frame.ownerDevice() != group->ownerDevice() || !frame.isActive())
            throw std::invalid_argument("sensor requires an active frame from the same device");
    }
};

SensorTarget::SensorTarget(ResourceGroup& group, uint32_t width, uint32_t height, uint32_t batch,
                           std::vector<SensorChannel> channels, BufferUsage usage)
    : impl(std::make_unique<Impl>()) {
    if (!width || !height || !batch || tensor::isDynamic(batch) || channels.empty())
        throw std::invalid_argument("sensor requires positive dimensions, a batch and at least one channel");
    auto& state = *impl;
    state.group = group.addResourceGroup();
    state.batch = batch;
    std::set<SensorChannel> seen;
    for (auto channel : channels) {
        if (!seen.insert(channel).second)
            throw std::invalid_argument("duplicate sensor channel");
        tensor::Shape shape{batch, height, width};
        ImageFormat format;
        auto type = DType::float32;
        switch (channel) {
            case SensorChannel::color:
            case SensorChannel::normals:
                shape.push_back(4);
                format = ImageFormat::RGBA_Float32;
                break;
            case SensorChannel::depth:
                format = ImageFormat::R32_Float;
                break;
            case SensorChannel::objectId:
                format = ImageFormat::R32_SInt;
                type = DType::int32;
                break;
            default:
                throw std::invalid_argument("unknown sensor channel");
        }
        auto& image = dynamic_cast<IVulkanImage&>(*state.group->allocateImage(width, height, format));
        state.outputs.push_back({&image, std::make_unique<tensor::Tensor>(*state.group, shape,
                                 usage | BufferUsageFlag::Writable, type)});
    }
    auto& pass = dynamic_cast<IRenderPass&>(*state.group->addRenderPass(state.outputs.front().image));
    state.pass = &pass;
    auto& sub = dynamic_cast<ISubpass&>(*pass.addSubpass());
    sub.clearColor({0, 0, 0, 0});
    sub.profileLabel = "sensor";
    pass.sensorChannels = std::move(channels);
    for (size_t i = 1; i < state.outputs.size(); ++i) {
        auto* image = state.outputs[i].image;
        pass.dependOn(image->shared_from_this());
        pass.extraTargets.push_back(image);
        sub.extraColorFormats.push_back(image->format());
    }
}

SensorTarget::~SensorTarget() = default;
Subpass& SensorTarget::subpass() const { return *impl->pass->getSubpass(0); }
const std::vector<SensorChannel>& SensorTarget::channels() const { return impl->pass->sensorChannels; }
Image& SensorTarget::image(SensorChannel channel) const { return *impl->output(channel).image; }
tensor::Tensor& SensorTarget::tensor(SensorChannel channel) const { return *impl->output(channel).pixels; }

void SensorTarget::begin(DrawContext& frame) {
    impl->checkFrame(frame);
    frame.renderPass(impl->pass);
}

void SensorTarget::record(DrawContext& frame, uint32_t index) {
    impl->checkFrame(frame);
    if (index >= impl->batch)
        throw std::out_of_range("sensor batch index out of range");
    if (dynamic_cast<IDrawContext&>(frame).currentPass != impl->pass)
        throw std::logic_error("begin or draw into the sensor target before recording");
    for (const auto& output : impl->outputs) {
        const auto& view = output.pixels->view();
        auto region = view.region();
        region.byteSize /= impl->batch;
        region.byteOffset += index * region.byteSize;
        tensor::Shape shape(view.shape().begin() + 1, view.shape().end());
        frame.copyToTensor(*output.image, tensor::TensorView(region, std::move(shape), {}, view.dtype()));
    }
}

} // namespace hotfish::scene
