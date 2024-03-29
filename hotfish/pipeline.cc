#define HOTFISH_SAUCE
#include <stdexcept>

#include "common.hpp"

class VulkanPipeline : public IVulkanPipeline {
   public:
    VulkanPipeline(VkDevice device, VkPipeline pipeline,
                   VkPipelineLayout layout, IRenderPass* renderPass,
                   std::list<std::function<void (hotfish::Pipeline*)>>&& disposeCallbacks)
        : disposeCallbacks(disposeCallbacks) {
        ltrace();
        this->device = device;
        this->vkPipeline = pipeline;
        this->vkPipelineLayout = layout;
        this->renderPass = renderPass;
        this->vkRenderPass = renderPass->vkRenderPass();
    }

    ~VulkanPipeline() override {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    void dispose(bool disposing) override {
        ltrace();
        for (auto cb : disposeCallbacks)
            cb(this);
        vkDestroyPipeline(device, vkPipeline, nullptr);
        vkDestroyPipelineLayout(device, vkPipelineLayout, nullptr);
    }

   private:
    VkDevice device;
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
    VulkanPipelineBuilder(IVulkanWindow* window, IResourceOwner* owner) {
        ltrace();
        this->window = window;
        this->owner = owner;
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
        const hotfish::VertexAttribute* attributes) override {
        int bindingNumber = std::size(vertexBindings);
        VkVertexInputBindingDescription binding {};
        binding.binding = bindingNumber;
        binding.stride = stride;
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        vertexBindings.push_back(binding);
        for (int i = 0; i < numAttributes; ++i) {
            VkVertexInputAttributeDescription attr {};
            attr.binding = bindingNumber;
            attr.location = attributes[i].location;
            attr.offset = attributes[i].byteOffset;
            attr.format = getVulkanFormat(attributes[i].dtype, attributes[i].elementCount);
            vertexAttributes.push_back(std::move(attr));
        }
        return bindingNumber;
    }

    void fragmentShader(const hotfish::Shader& shader) override {
        createStage(shader, VK_SHADER_STAGE_FRAGMENT_BIT);
    }

    hotfish::set_t addDescriptorSet(const hotfish::DescriptorSet* descriptorSet) override {
        hotfish::set_t set = std::size(descriptorSets);
        auto ds = static_cast<const IDescriptorSet*>(descriptorSet);
        descriptorSets.push_back(ds->vkDescriptorSetLayout);
        return set;

    }

    hotfish::offset_t addPushConstants(size_t size) override {
        int offset = pushConstantSize;
        pushConstantSize += size;
        VkPushConstantRange range;
        range.offset = offset;
        range.size = size;
        range.stageFlags = VK_SHADER_STAGE_ALL;
        pushConstants.push_back(range);
        return offset;
    }

    void depthTest(bool enabled) override {
        this->depthTesting = enabled;
    }

    void backfaceCull(bool enabled, bool clockwise) override {
        rasterizer.cullMode = enabled ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
        rasterizer.frontFace = clockwise ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    }

    void addDisposalCallback(std::function<void (hotfish::Pipeline*)> callback) override {
        disposeCallbacks.push_back(callback);
    }

    void colorBlend(
        hotfish::BlendOp colorOp, hotfish::BlendFactor colorSrcFactor, hotfish::BlendFactor colorDstFactor,
        hotfish::BlendOp alphaOp, hotfish::BlendFactor alphaSrcFactor, hotfish::BlendFactor alphaDstFactor) override {
        colorBlendAttachment.blendEnable = VK_TRUE;
        // note relying on our enumerations using Vulkan constants
        colorBlendAttachment.colorBlendOp = colorOp.as<VkBlendOp>();
        colorBlendAttachment.srcColorBlendFactor = colorSrcFactor.as<VkBlendFactor>();
        colorBlendAttachment.dstColorBlendFactor = colorDstFactor.as<VkBlendFactor>();
        colorBlendAttachment.alphaBlendOp = alphaOp.as<VkBlendOp>();
        colorBlendAttachment.srcAlphaBlendFactor = alphaSrcFactor.as<VkBlendFactor>();
        colorBlendAttachment.dstAlphaBlendFactor = alphaDstFactor.as<VkBlendFactor>();
    }

    hotfish::Pipeline* attach(hotfish::Subpass* subpass) override {
        auto vsubpass = dynamic_cast<ISubpass*>(subpass);
        auto pipeline = build(vsubpass->renderPass, vsubpass->subpassIndex);
        vsubpass->renderPass->attach(pipeline);
        vsubpass->renderPass->resourceGroup->deleteWithGroup(pipeline);
        return pipeline;
    }

    hotfish::Pipeline* attach(hotfish::RenderPass* renderPass) override {
        hotfish::Subpass* subpass;
        if (renderPass->subpassCount() == 0)
            subpass = renderPass->addSubpass();
        else
            subpass = renderPass->getSubpass(0);
        return attach(subpass);
    }

    hotfish::Pipeline* attach(hotfish::Window* window) override {
        return attach(window->addRenderPass());
    }

    VulkanPipeline* build(IRenderPass* renderPass, int subpassIndex) {
        ltrace();
        std::vector<VkDynamicState> dynamicStates = {VK_DYNAMIC_STATE_VIEWPORT,
                                                     VK_DYNAMIC_STATE_SCISSOR,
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
        vertexInputInfo.vertexBindingDescriptionCount = std::size(vertexBindings);
        vertexInputInfo.pVertexBindingDescriptions = vertexBindings.data();
        vertexInputInfo.vertexAttributeDescriptionCount = std::size(vertexAttributes);
        vertexInputInfo.pVertexAttributeDescriptions = vertexAttributes.data();

        multisampling.rasterizationSamples = renderPass->multisampleBits();

        VkPipelineLayout pipelineLayout;
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType =
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = std::size(descriptorSets);
        pipelineLayoutInfo.pSetLayouts = descriptorSets.data();
        pipelineLayoutInfo.pushConstantRangeCount = pushConstants.size();
        pipelineLayoutInfo.pPushConstantRanges = pushConstants.data();
        if (vkCreatePipelineLayout(window->vkDevice(), &pipelineLayoutInfo,
                                   nullptr, &pipelineLayout) != VK_SUCCESS)
            throw std::runtime_error("failed to create pipeline layout");
        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.stageCount = this->stages.size();
        pipelineInfo.pStages = this->stages.data();
        pipelineInfo.pVertexInputState = &vertexInputInfo;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pDepthStencilState = depthTesting ? &depthStencil : nullptr;
        pipelineInfo.pColorBlendState = &colorBlending;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = pipelineLayout;
        pipelineInfo.renderPass = renderPass->vkRenderPass();
        pipelineInfo.subpass = subpassIndex;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;  // Optional
        pipelineInfo.basePipelineIndex = -1;               // Optional
        VkPipeline pipeline;
        if (vkCreateGraphicsPipelines(window->vkDevice(), VK_NULL_HANDLE, 1,
                                      &pipelineInfo, nullptr,
                                      &pipeline) != VK_SUCCESS)
            throw std::runtime_error("failed to create graphics pipeline");
        return new VulkanPipeline(window->vkDevice(), pipeline, pipelineLayout,
                                  renderPass, std::move(disposeCallbacks));
    }

   protected:
    void dispose(bool disposing) override {
        ltrace();
        for (auto shader : shaders)
            vkDestroyShaderModule(window->vkDevice(), shader, nullptr);
    }

   private:
    IVulkanWindow* window;
    IResourceOwner* owner;
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    std::vector<VkShaderModule> shaders;
    std::vector<VkVertexInputBindingDescription> vertexBindings;
    std::vector<VkVertexInputAttributeDescription> vertexAttributes;
    std::vector<VkDescriptorSetLayout> descriptorSets;
    bool depthTesting = true;
    int pushConstantSize = 0;
    std::vector<VkPushConstantRange> pushConstants;
    std::list<std::function<void (hotfish::Pipeline*)>> disposeCallbacks;
    VkPipelineInputAssemblyStateCreateInfo inputAssembly;
    VkPipelineViewportStateCreateInfo viewportState;
    VkPipelineRasterizationStateCreateInfo rasterizer;
    VkPipelineDepthStencilStateCreateInfo depthStencil;
    VkPipelineMultisampleStateCreateInfo multisampling;
    VkPipelineColorBlendAttachmentState colorBlendAttachment;
    VkPipelineColorBlendStateCreateInfo colorBlending;

    VkShaderModule createStage(const hotfish::Shader& shader,
                               VkShaderStageFlagBits flags) {
        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = shader.sizeBytes();
        createInfo.pCode = shader.data();
        VkShaderModule shaderModule;
        if (vkCreateShaderModule(window->vkDevice(), &createInfo, nullptr,
                                 &shaderModule) != VK_SUCCESS)
            throw std::runtime_error("failed to create shader module");
        shaders.push_back(shaderModule);
        VkPipelineShaderStageCreateInfo stageInfo{};
        stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stageInfo.stage = flags;
        stageInfo.module = shaderModule;
        stageInfo.pName = "main";
        stages.push_back(stageInfo);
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
        inputAssembly = VkPipelineInputAssemblyStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .primitiveRestartEnable = VK_FALSE,
        };
        viewportState = VkPipelineViewportStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };
        rasterizer = VkPipelineRasterizationStateCreateInfo {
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
        depthStencil = VkPipelineDepthStencilStateCreateInfo {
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
        multisampling = VkPipelineMultisampleStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .sampleShadingEnable = VK_FALSE,
            .minSampleShading = 1.0f,
            .pSampleMask = nullptr,
            .alphaToCoverageEnable = VK_FALSE,
            .alphaToOneEnable = VK_FALSE,
        };
        colorBlendAttachment = VkPipelineColorBlendAttachmentState{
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
        colorBlending = VkPipelineColorBlendStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .logicOpEnable = VK_FALSE,
            .logicOp = VK_LOGIC_OP_COPY,
            .attachmentCount = 1,
            .pAttachments = &colorBlendAttachment,
            .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f},
        };
    }
};

IVulkanPipelineBuilder* _newPipelineBuilder(IVulkanWindow* window,
                                      IResourceOwner* owner) {
    return new VulkanPipelineBuilder(window, owner);
}
