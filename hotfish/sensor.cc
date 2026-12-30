// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <hotfish/scenegraph.hpp>
#include <hotfish/tensor.hpp>
#include "common.hpp"

extern "C" uint8_t canvas_composite_vert_spv_data[];
extern "C" unsigned canvas_composite_vert_spv_size;

namespace hotfish::scene {
namespace {

// A sensor can request any subset in any order. Select by hardware Z even
// when the caller did not request the linear depth channel.
Shader resolveShader(const std::vector<SensorChannel>& channels, int samples) {
    std::string glsl = "#version 450\n";
    auto input = [&](size_t slot, bool integer) {
        const auto i = std::to_string(slot);
        glsl += "layout(input_attachment_index=" + i + ",set=0,binding=" + i + ") uniform " +
                (integer ? "i" : "") + "subpassInputMS src" + i + ";\n";
    };
    const auto n = std::to_string(samples);
    const auto z = std::to_string(channels.size());
    input(channels.size(), false);
    std::string body = "void main() { int closest = 0; float nearest = 1.0; vec4 sum = vec4(0);\n"
                       "for (int i=0; i<" + n + "; ++i) { float depth = subpassLoad(src" + z + ", i).r;\n"
                       "if (depth < nearest) { nearest = depth; closest = i; }\n";
    std::string outputs;
    for (size_t slot = 0; slot < channels.size(); ++slot) {
        const auto i = std::to_string(slot);
        const auto channel = channels[slot];
        input(slot, channel == SensorChannel::objectId);
        const bool scalar = channel == SensorChannel::depth || channel == SensorChannel::objectId;
        const char* type = channel == SensorChannel::objectId ? "int" : scalar ? "float" : "vec4";
        glsl += "layout(location=" + i + ") out " + type + " dst" + i + ";\n";
        if (channel == SensorChannel::color) {
            body += "sum += subpassLoad(src" + i + ", i);\n";
            outputs += "dst" + i + " = sum / " + n + ".0;\n";
        } else {
            outputs += "dst" + i + " = subpassLoad(src" + i + ", closest)" + (scalar ? ".r" : "") + ";\n";
        }
    }
    return Shader::compile(glsl + body + "}\n" + outputs + "}\n", ShaderType::fragment);
}

} // namespace

struct SensorTarget::Impl {
    struct Output {
        IVulkanImage* image;
        std::unique_ptr<tensor::Tensor> pixels;
    };
    std::unique_ptr<ResourceGroup> group;
    IRenderPass* pass;
    Pipeline* resolve = nullptr;
    DescriptorSet* inputs = nullptr;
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
                           std::vector<SensorChannel> channels, BufferUsage usage, MultisampleLevel level, bool storage)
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
        auto& image = dynamic_cast<IVulkanImage&>(*state.group->allocateImage(width, height, format, false, storage));
        state.outputs.push_back({&image, std::make_unique<tensor::Tensor>(*state.group, shape,
                                 usage | BufferUsageFlag::Writable, type)});
    }
    if (level < MSAA_NONE || level > MSAA_64X)
        throw std::invalid_argument("invalid sensor multisample level");
    if (level != MSAA_NONE) {
        auto& device = dynamic_cast<IVulkanDevice&>(*group.ownerDevice());
        const auto& limits = device.vkDeviceProperties()->limits;
        std::vector<VkFormat> formats;
        for (const auto& output : state.outputs) formats.push_back(output.image->format());
        auto supported = _offscreenSampleCounts(device, formats);
        // The resolve reads all requested channels and the hardware depth.
        if (channels.size()+1 > std::min(limits.maxPerStageDescriptorInputAttachments,
                                         limits.maxDescriptorSetInputAttachments))
            supported = VK_SAMPLE_COUNT_1_BIT;
        while (level != MSAA_NONE && !(supported & (1u << level)))
            level = MultisampleLevel(int(level)-1);
    }
    auto& pass = dynamic_cast<IRenderPass&>(*state.group->addRenderPass(state.outputs.front().image, level));
    state.pass = &pass;
    auto& sub = dynamic_cast<ISubpass&>(*pass.addSubpass());
    sub.clearColor({0, 0, 0, 0});
    sub.profileLabel = "sensor";
    for (size_t i = 1; i < state.outputs.size(); ++i) {
        auto* image = state.outputs[i].image;
        pass.dependOn(image->shared_from_this());
        pass.extraTargets.push_back(image);
        sub.extraColorFormats.push_back(image->format());
    }
    if (pass.sampleCount() > 1) {
        auto& resolve = dynamic_cast<ISubpass&>(*pass.addSubpass());
        resolve.profileLabel = "sensor resolve";
        resolve.waitFor(&sub);
        resolve.readDepth = true;
        resolve.extraColorFormats = sub.extraColorFormats;
        auto inputs = state.group->addDescriptorSet();
        for (unsigned i = 0; i < channels.size(); ++i)
            inputs->addInputAttachment(colorAttachment, i);
        inputs->addInputAttachment(depthAttachment, 0);
        state.inputs = inputs->create();
        auto pipeline = state.group->addPipeline();
        pipeline->vertexShader(Shader(canvas_composite_vert_spv_data, canvas_composite_vert_spv_size));
        pipeline->fragmentShader(resolveShader(channels, pass.sampleCount()));
        pipeline->depthTest(false);
        pipeline->backfaceCull(false);
        pipeline->addDescriptorSet(state.inputs);
        state.resolve = pipeline->attach(&resolve);
    }
    pass.sensorChannels = std::move(channels);
}

SensorTarget::~SensorTarget() = default;
int SensorTarget::sampleCount() const { return impl->pass->sampleCount(); }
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
    if (impl->resolve) {
        frame.pipeline(impl->resolve);
        frame.descriptorSet(0, impl->inputs);
        frame.drawVertices(3);
    }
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
