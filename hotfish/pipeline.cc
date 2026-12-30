// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include <cstdint>
#include <stdexcept>

#include "common.hpp"
#include "debug.hpp"

// Newer glslang installs the scoped-enum header in place of spirv.hpp.
#if __has_include(<glslang/SPIRV/spirv.hpp11>)
#include <glslang/SPIRV/spirv.hpp11>
static constexpr auto fragmentBarycentricCapability = static_cast<uint32_t>(spv::Capability::FragmentBarycentricKHR);
static constexpr auto runtimeDescriptorArrayCapability = static_cast<uint32_t>(spv::Capability::RuntimeDescriptorArray);
static constexpr auto sampledImageArrayDynamicIndexingCapability =
    static_cast<uint32_t>(spv::Capability::SampledImageArrayDynamicIndexing);
#else
#include <glslang/SPIRV/spirv.hpp>
static constexpr uint32_t fragmentBarycentricCapability = spv::CapabilityFragmentBarycentricKHR;
static constexpr uint32_t runtimeDescriptorArrayCapability = spv::CapabilityRuntimeDescriptorArray;
static constexpr uint32_t sampledImageArrayDynamicIndexingCapability = spv::CapabilitySampledImageArrayDynamicIndexing;
#endif

struct DeferredCreation {
    explicit DeferredCreation(VkDevice device) : device(device) {}
    ~DeferredCreation() {
        for (auto shader : shaders)
            vkDestroyShaderModule(device, shader, nullptr);
    }

    VkDevice device;
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    std::vector<VkShaderModule> shaders;
    std::vector<VkVertexInputBindingDescription> vertexBindings;
    std::vector<VkVertexInputAttributeDescription> vertexAttributes;
    std::vector<std::shared_ptr<DescriptorSetLayout>> descriptorSets;
    int pushConstantSize = 0;
    std::vector<VkPushConstantRange> pushConstants;
    VkPipelineInputAssemblyStateCreateInfo inputAssembly;
    VkPipelineViewportStateCreateInfo viewportState;
    VkPipelineRasterizationStateCreateInfo rasterizer;
    VkPipelineDepthStencilStateCreateInfo depthStencil;
    VkPipelineMultisampleStateCreateInfo multisampling;
    VkPipelineColorBlendAttachmentState colorBlendAttachment;
    VkPipelineColorBlendStateCreateInfo colorBlending;

    std::tuple<VkPipeline, VkPipelineLayout> create(IVulkanDevice* device, ISubpass* subpass) {
        auto renderPass = subpass->internalRenderPass;
        std::vector<VkDynamicState> dynamicStates = {
            VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY};
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount =
            static_cast<uint32_t>(dynamicStates.size());
        dynamicState.pDynamicStates = dynamicStates.data();
        VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
        vertexInputInfo.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInputInfo.vertexBindingDescriptionCount =
            std::size(vertexBindings);
        vertexInputInfo.pVertexBindingDescriptions = vertexBindings.data();
        vertexInputInfo.vertexAttributeDescriptionCount =
            std::size(vertexAttributes);
        vertexInputInfo.pVertexAttributeDescriptions = vertexAttributes.data();

        multisampling.rasterizationSamples = !renderPass->sensorChannels.empty() && subpass->readDepth
            ? VK_SAMPLE_COUNT_1_BIT : renderPass->multisampleBits();

        VkPipelineLayout pipelineLayout;
        std::vector<VkDescriptorSetLayout> layouts;
        for (const auto& set : descriptorSets)
            layouts.push_back(set->handle);
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType =
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = layouts.size();
        pipelineLayoutInfo.pSetLayouts = layouts.data();
        pipelineLayoutInfo.pushConstantRangeCount = pushConstants.size();
        pipelineLayoutInfo.pPushConstantRanges = pushConstants.data();
        guard_config("creating graphics pipeline (deferred pipeline create -> vkCreatePipelineLayout)",
            vkCreatePipelineLayout(device->vkDevice, &pipelineLayoutInfo,
                                   nullptr, &pipelineLayout)
        );
        DisposalGuard cleanup;
        cleanup.guard([&] { vkDestroyPipelineLayout(device->vkDevice, pipelineLayout, nullptr); });
        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.stageCount = this->stages.size();
        pipelineInfo.pStages = this->stages.data();
        pipelineInfo.pVertexInputState = &vertexInputInfo;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pDepthStencilState = &depthStencil;
        const std::vector colorAttachments(subpass->colorAttachmentCount(), colorBlendAttachment);
        auto blending = colorBlending;
        blending.attachmentCount = colorAttachments.size();
        blending.pAttachments = colorAttachments.data();
        pipelineInfo.pColorBlendState = &blending;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = pipelineLayout;
        pipelineInfo.renderPass = renderPass->vkRenderPass();
        pipelineInfo.subpass = subpass->subpassIndex;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;  // Optional
        pipelineInfo.basePipelineIndex = -1;               // Optional
        VkPipeline pipeline;
        guard_config("creating graphics pipeline (deferred pipeline create -> vkCreateGraphicsPipelines)",
            vkCreateGraphicsPipelines(device->vkDevice, VK_NULL_HANDLE, 1,
                                      &pipelineInfo, nullptr,
                                      &pipeline)
        );

        cleanup.reset();
        return std::make_tuple(pipeline, pipelineLayout);
    }
};

using dispose_callback_list = std::list<std::function<void (hotfish::Pipeline*)>>;

class VulkanPipeline : public IVulkanPipeline {
   public:
    VulkanPipeline(IVulkanDevice* device, ISubpass* subpass,
                   std::unique_ptr<DeferredCreation> constructor,
                   dispose_callback_list&& disposeCallbacks) :
        device(device), constructor(std::move(constructor)), subpass(subpass),
        disposeCallbacks(std::move(disposeCallbacks)) {

        ltrace();
        this->vkPipeline = VK_NULL_HANDLE;
        this->vkPipelineLayout = VK_NULL_HANDLE;
        this->subpassIndex = subpass->subpassIndex;
        this->topology = this->constructor->inputAssembly.topology;
        this->internalRenderPass = subpass->internalRenderPass;
        dependOn(internalRenderPass->shared_from_this());
    }

    ~VulkanPipeline() override {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    hotfish::RenderPass* renderPass() override {
        return this->internalRenderPass;
    }

    void construct() override {
        if (this->vkPipeline != VK_NULL_HANDLE)
            return;
        auto [pipeline, layout] = constructor->create(device, subpass);
        hf_dbg("pipeline", "\033[97mCreated pipeline {0}", this);
        this->vkPipeline = pipeline;
        this->vkPipelineLayout = layout;
    }

    void retire() override {
        internalRenderPass->removePipeline(this);
    }

    size_t descriptorSetCount() const override { return constructor->descriptorSets.size(); }

    void invalidate() override {
        vkDestroyPipeline(device->vkDevice, vkPipeline, nullptr);
        vkDestroyPipelineLayout(device->vkDevice, vkPipelineLayout, nullptr);
        vkPipeline = VK_NULL_HANDLE;
        vkPipelineLayout = VK_NULL_HANDLE;
    }

    void dispose(bool disposing) override {
        ltrace();
        for (auto cb : disposeCallbacks)
            cb(this);
        invalidate();
    }

   private:
    IVulkanDevice* device;
    std::unique_ptr<DeferredCreation> constructor;
    ISubpass* subpass;
    std::list<std::function<void(hotfish::Pipeline*)>> disposeCallbacks;
};

static VkFormat float32Formats[] = {
    VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT,
    VK_FORMAT_R32G32B32A32_SFLOAT};
static VkFormat float64Formats[] = {
    VK_FORMAT_R64_SFLOAT, VK_FORMAT_R64G64_SFLOAT, VK_FORMAT_R64G64B64_SFLOAT,
    VK_FORMAT_R64G64B64A64_SFLOAT};
static VkFormat int8Formats[] = {
    VK_FORMAT_R8_SINT, VK_FORMAT_R8G8_SINT, VK_FORMAT_R8G8B8_SINT,
    VK_FORMAT_R8G8B8A8_SINT};
static VkFormat int16Formats[] = {
    VK_FORMAT_R16_SINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R16G16B16_SINT,
    VK_FORMAT_R16G16B16A16_SINT};
static VkFormat int32Formats[] = {
    VK_FORMAT_R32_SINT, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32B32_SINT,
    VK_FORMAT_R32G32B32A32_SINT};
static VkFormat int64Formats[] = {
    VK_FORMAT_R64_SINT, VK_FORMAT_R64G64_SINT, VK_FORMAT_R64G64B64_SINT,
    VK_FORMAT_R64G64B64A64_SINT};
static VkFormat uint8Formats[] = {
    VK_FORMAT_R8_UINT, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8B8_UINT,
    VK_FORMAT_R8G8B8A8_UINT};
static VkFormat uint16Formats[] = {
    VK_FORMAT_R16_UINT, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16B16_UINT,
    VK_FORMAT_R16G16B16A16_UINT};
static VkFormat uint32Formats[] = {
    VK_FORMAT_R32_UINT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32B32_UINT,
    VK_FORMAT_R32G32B32A32_UINT};
static VkFormat uint64Formats[] = {
    VK_FORMAT_R64_UINT, VK_FORMAT_R64G64_UINT, VK_FORMAT_R64G64B64_UINT,
    VK_FORMAT_R64G64B64A64_UINT};

class VulkanPipelineBuilder : public IVulkanPipelineBuilder {
   public:
    VulkanPipelineBuilder(IVulkanDevice* device, IResourceGroup* owner) {
        ltrace();
        this->device = device;
        this->owner = owner;
        this->def = std::make_unique<DeferredCreation>(device->vkDevice);
        initDefaults();
    }

    ~VulkanPipelineBuilder() override {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    void vertexShader(const hotfish::Shader& shader) override {
        createStage(shader, VK_SHADER_STAGE_VERTEX_BIT);
    }

    hotfish::binding_t addVertexBinding(
        int stride, int numAttributes,
        const hotfish::VertexLayout* attributes, hotfish::VertexInputRate rate) override {
        if (numAttributes <= 0 || !attributes || stride < 0)
            throw std::invalid_argument("expected vertex attributes and a nonnegative byte stride");
        int bindingNumber = std::size(definition().vertexBindings);
        VkVertexInputBindingDescription binding {};
        binding.binding = bindingNumber;
        binding.stride = stride;
        binding.inputRate = rate == hotfish::VertexInputRate::instance
            ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
        definition().vertexBindings.push_back(binding);
        for (int i = 0; i < numAttributes; ++i) {
            VkVertexInputAttributeDescription attr {};
            attr.binding = bindingNumber;
            attr.location = attributes[i].location;
            attr.offset = attributes[i].byteOffset;
            attr.format = getVulkanFormat(attributes[i].dtype, attributes[i].elementCount);
            definition().vertexAttributes.push_back(std::move(attr));
        }
        hf_dbg("pipeline", "{0}: Added vertex binding {1}, dtype {2}, {3} elements",
            this, bindingNumber, std::size_t(attributes[0].dtype), attributes[0].elementCount);
        return bindingNumber;
    }

    void fragmentShader(const hotfish::Shader& shader) override {
        createStage(shader, VK_SHADER_STAGE_FRAGMENT_BIT);
    }

    hotfish::set_t addDescriptorSet(const hotfish::DescriptorSet* descriptorSet) override {
        hotfish::set_t set = std::size(definition().descriptorSets);
        auto ds = static_cast<const IDescriptorSet*>(descriptorSet);
        if (ds->activeGroup()->device != device)
            throw std::logic_error("cannot use a descriptor layout from another device");
        definition().descriptorSets.push_back(ds->layout);
        return set;
    }

    hotfish::offset_t addPushConstants(size_t size) override {
        int offset = definition().pushConstantSize;
        definition().pushConstantSize += size;
        VkPushConstantRange range;
        range.offset = offset;
        range.size = size;
        range.stageFlags = VK_SHADER_STAGE_ALL;
        definition().pushConstants.push_back(range);
        return offset;
    }

    void depthTest(bool enabled) override {
        auto& state = definition().depthStencil;
        state.depthTestEnable = enabled;
        state.depthWriteEnable = enabled;
    }

    void depthWrite(bool enabled) override {
        definition().depthStencil.depthWriteEnable = enabled;
    }

    void backfaceCull(bool enabled, bool clockwise) override {
        definition().rasterizer.cullMode = enabled ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
        definition().rasterizer.frontFace = clockwise ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    }

    void addDisposalCallback(std::function<void (hotfish::Pipeline*)> callback) override {
        definition();
        disposeCallbacks.push_back(callback);
    }

    void colorBlend(
        hotfish::BlendOp colorOp, hotfish::BlendFactor colorSrcFactor, hotfish::BlendFactor colorDstFactor,
        hotfish::BlendOp alphaOp, hotfish::BlendFactor alphaSrcFactor, hotfish::BlendFactor alphaDstFactor) override {
        definition().colorBlendAttachment.blendEnable = VK_TRUE;
        // note relying on our enumerations using Vulkan constants
        definition().colorBlendAttachment.colorBlendOp = colorOp.as<VkBlendOp>();
        definition().colorBlendAttachment.srcColorBlendFactor = colorSrcFactor.as<VkBlendFactor>();
        definition().colorBlendAttachment.dstColorBlendFactor = colorDstFactor.as<VkBlendFactor>();
        definition().colorBlendAttachment.alphaBlendOp = alphaOp.as<VkBlendOp>();
        definition().colorBlendAttachment.srcAlphaBlendFactor = alphaSrcFactor.as<VkBlendFactor>();
        definition().colorBlendAttachment.dstAlphaBlendFactor = alphaDstFactor.as<VkBlendFactor>();
    }
    
    void topology(hotfish::PrimitiveTopology topology) override {
        definition().inputAssembly.topology = (VkPrimitiveTopology)topology;
    }

    hotfish::Pipeline* attach(hotfish::Subpass* subpass) override {
        definition();
        auto vsubpass = dynamic_cast<ISubpass*>(subpass);
        if (!vsubpass || vsubpass->internalRenderPass->activeGroup()->device != device)
            throw std::logic_error("pipeline requires a subpass from the same device");
        auto* pass = vsubpass->internalRenderPass;
        if (definition().colorBlendAttachment.blendEnable &&
            (!pass->sensorChannels.empty() || (pass->targetImage() && pass->targetImage()->format() == VK_FORMAT_R32_SINT)))
            throw std::invalid_argument("sensor and integer attachments require unblended outputs");
        auto pipeline = build(vsubpass);
        vsubpass->internalRenderPass->addPipeline(pipeline);
        return pipeline;
    }

    hotfish::Pipeline* attach(hotfish::RenderPass* renderPass) override {
        definition();
        auto pass = dynamic_cast<IRenderPass*>(renderPass);
        if (!pass || pass->activeGroup()->device != device)
            throw std::logic_error("pipeline requires a render pass from the same device");
        hotfish::Subpass* subpass;
        if (renderPass->subpassCount() == 0)
            subpass = renderPass->addSubpass();
        else
            subpass = renderPass->getSubpass(0);
        return attach(subpass);
    }

    hotfish::Pipeline* attach(hotfish::Window* window) override {
        definition();
        if (!window || window != this->device->publicDevice())
            throw std::logic_error("pipeline requires a render pass from the same device");
        return attach(dynamic_cast<hotfish::ResourceGroup*>(owner)->addRenderPass());
    }

    VulkanPipeline* build(ISubpass* subpass) {
        ltrace();
        auto pp = owner->own(std::make_unique<VulkanPipeline>(
            device, subpass, std::move(def), std::move(disposeCallbacks)));
        hf_dbg("pipeline", "{0}: Constructed pipeline {1}", this, pp);
        return pp;
    }

   protected:
    void dispose(bool disposing) override {
        ltrace();
        def.reset();
    }

   private:
    IVulkanDevice* device;
    IResourceGroup* owner;
    std::unique_ptr<DeferredCreation> def;
    std::list<std::function<void(hotfish::Pipeline*)>> disposeCallbacks;

    DeferredCreation& definition() const {
        if (!def)
            throw std::logic_error("pipeline builder is closed or has already attached a pipeline");
        return *def;
    }

    VkShaderModule createStage(const hotfish::Shader& shader,
                               VkShaderStageFlagBits flags) {
        // SPIR-V capabilities precede the shader's other instructions.
        constexpr auto capabilityInstruction = (2u << 16) | static_cast<uint32_t>(spv::Op::OpCapability);
        const auto words = std::span(shader.data(), shader.sizeBytes() / sizeof(uint32_t));
        const auto& features = device->features;
        for (size_t i = 5; i + 1 < words.size() && words[i] == capabilityInstruction; i += 2) {
            const char* missing = nullptr;
            switch (words[i + 1]) {
                case fragmentBarycentricCapability:
                    if (!features.fragmentShaderBarycentric)
                        missing = "shader requires fragment shader barycentrics";
                    break;
                case runtimeDescriptorArrayCapability:
                    if (!features.runtimeDescriptorArray)
                        missing = "shader requires runtime descriptor arrays";
                    break;
                case sampledImageArrayDynamicIndexingCapability:
                    if (!features.sampledImageArrayDynamicIndexing)
                        missing = "shader requires dynamic indexing of sampled image arrays";
                    break;
            }
            if (missing)
                throw hotfish::feature_not_available(missing, VK_ERROR_FEATURE_NOT_PRESENT);
        }
        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = shader.sizeBytes();
        createInfo.pCode = shader.data();
        VkShaderModule shaderModule;
        if (vkCreateShaderModule(device->vkDevice, &createInfo, nullptr,
                                 &shaderModule) != VK_SUCCESS)
            throw std::runtime_error("failed to create shader module");
        definition().shaders.push_back(shaderModule);
        VkPipelineShaderStageCreateInfo stageInfo{};
        stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stageInfo.stage = flags;
        stageInfo.module = shaderModule;
        stageInfo.pName = "main";
        definition().stages.push_back(stageInfo);
        return shaderModule;
    }

    VkFormat getVulkanFormat(hotfish::DType dtype, int size) {
        if (size < 1 || size > 4)
            throw std::runtime_error(
                "invalid attribute dtype and size combination");
        switch (dtype) {
            default:
            case hotfish::DType::float32:
                return float32Formats[size - 1];
            case hotfish::DType::float64:
                return float64Formats[size - 1];
            case hotfish::DType::int8:
                return int8Formats[size - 1];
            case hotfish::DType::int16:
                return int16Formats[size - 1];
            case hotfish::DType::int32:
                return int32Formats[size - 1];
            case hotfish::DType::int64:
                return int64Formats[size - 1];
            case hotfish::DType::uint8:
                return uint8Formats[size - 1];
            case hotfish::DType::uint16:
                return uint16Formats[size - 1];
            case hotfish::DType::uint32:
                return uint32Formats[size - 1];
            case hotfish::DType::uint64:
                return uint64Formats[size - 1];
        }
        throw std::runtime_error("unrecognized dtype in attribute format");
    }

    void initDefaults() {
        definition().inputAssembly = VkPipelineInputAssemblyStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .primitiveRestartEnable = VK_FALSE,
        };
        definition().viewportState = VkPipelineViewportStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };
        definition().rasterizer = VkPipelineRasterizationStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .depthClampEnable = VK_FALSE,
            .rasterizerDiscardEnable = VK_FALSE,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_BACK_BIT,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthBiasEnable = VK_FALSE,
            .depthBiasConstantFactor = 0.0f,
            .depthBiasClamp = 0.0f,
            .depthBiasSlopeFactor = 0.0f,
            .lineWidth = 1.0f,
        };
        definition().depthStencil = VkPipelineDepthStencilStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS,
            .depthBoundsTestEnable = VK_FALSE,
            .stencilTestEnable = VK_FALSE,
            .front = {},
            .back = {},
            .minDepthBounds = 0.0f,
            .maxDepthBounds = 1.0f,
        };
        definition().multisampling = VkPipelineMultisampleStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .sampleShadingEnable = VK_FALSE,
            .minSampleShading = 1.0f,
            .pSampleMask = nullptr,
            .alphaToCoverageEnable = VK_FALSE,
            .alphaToOneEnable = VK_FALSE,
        };
        definition().colorBlendAttachment = VkPipelineColorBlendAttachmentState{
            .blendEnable = VK_FALSE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask =
                VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        definition().colorBlending = VkPipelineColorBlendStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .logicOpEnable = VK_FALSE,
            .logicOp = VK_LOGIC_OP_COPY,
            .attachmentCount = 1,
            .pAttachments = &definition().colorBlendAttachment,
            .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f},
        };
    }
};

IVulkanPipelineBuilder* _newPipelineBuilder(IVulkanDevice* device,
                                      IResourceGroup* owner) {
    return new VulkanPipelineBuilder(device, owner);
}
