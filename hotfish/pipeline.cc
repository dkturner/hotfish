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
static VkFormat int32Formats[] = {
    VK_FORMAT_R32_SINT, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32B32_SINT,
    VK_FORMAT_R32G32B32A32_SINT};
static VkFormat int64Formats[] = {
    VK_FORMAT_R64_SINT, VK_FORMAT_R64G64_SINT, VK_FORMAT_R64G64B64_SINT,
    VK_FORMAT_R64G64B64A64_SINT};

class VulkanPipelineBuilder : public IVulkanPipelineBuilder {
   public:
    VulkanPipelineBuilder(IVulkanWindow* window, IResourceOwner* owner) {
        ltrace();
        this->window = window;
        this->owner = owner;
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
        const hotfish::VertexAttribute* attributes) {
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
            attr.offset = attributes[i].offset;
            attr.format = getVulkanFormat(attributes[i].dtype, attributes[i].size);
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

    void addDisposalCallback(std::function<void (hotfish::Pipeline*)> callback) override {
        disposeCallbacks.push_back(callback);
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
                                                     VK_DYNAMIC_STATE_SCISSOR};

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
        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        inputAssembly.primitiveRestartEnable = VK_FALSE;
        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.depthClampEnable = VK_FALSE;
        rasterizer.rasterizerDiscardEnable = VK_FALSE;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_BACK_BIT;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterizer.depthBiasEnable = VK_FALSE;
        rasterizer.depthBiasConstantFactor = 0.0f;  // Optional
        rasterizer.depthBiasClamp = 0.0f;           // Optional
        rasterizer.depthBiasSlopeFactor = 0.0f;     // Optional
        VkPipelineDepthStencilStateCreateInfo depthStencil{};
        depthStencil.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depthStencil.depthTestEnable = VK_TRUE;
        depthStencil.depthWriteEnable = VK_TRUE;
        depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;
        depthStencil.depthBoundsTestEnable = VK_FALSE;
        depthStencil.minDepthBounds = 0.0f;  // Optional
        depthStencil.maxDepthBounds = 1.0f;  // Optional
        depthStencil.stencilTestEnable = VK_FALSE;
        depthStencil.front = {};  // Optional
        depthStencil.back = {};   // Optional
        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.sampleShadingEnable = VK_FALSE;
        multisampling.rasterizationSamples = renderPass->multisampleBits();
        multisampling.minSampleShading = 1.0f;           // Optional
        multisampling.pSampleMask = nullptr;             // Optional
        multisampling.alphaToCoverageEnable = VK_FALSE;  // Optional
        multisampling.alphaToOneEnable = VK_FALSE;       // Optional
        VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        colorBlendAttachment.blendEnable = VK_FALSE;
        colorBlendAttachment.srcColorBlendFactor =
            VK_BLEND_FACTOR_ONE;  // Optional
        colorBlendAttachment.dstColorBlendFactor =
            VK_BLEND_FACTOR_ZERO;                             // Optional
        colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;  // Optional
        colorBlendAttachment.srcAlphaBlendFactor =
            VK_BLEND_FACTOR_ONE;  // Optional
        colorBlendAttachment.dstAlphaBlendFactor =
            VK_BLEND_FACTOR_ZERO;                             // Optional
        colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;  // Optional
        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.logicOpEnable = VK_FALSE;
        colorBlending.logicOp = VK_LOGIC_OP_COPY;  // Optional
        colorBlending.attachmentCount = 1;
        colorBlending.pAttachments = &colorBlendAttachment;
        colorBlending.blendConstants[0] = 0.0f;  // Optional
        colorBlending.blendConstants[1] = 0.0f;  // Optional
        colorBlending.blendConstants[2] = 0.0f;  // Optional
        colorBlending.blendConstants[3] = 0.0f;  // Optional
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
    void dispose(bool disposing) {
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
            case hotfish::DType::int32:
                return int32Formats[size - 1];
            case hotfish::DType::int64:
                return int64Formats[size - 1];
        }
        throw std::runtime_error("unrecognized dtype in attribute format");
    }
};

IVulkanPipelineBuilder* _newPipelineBuilder(IVulkanWindow* window,
                                      IResourceOwner* owner) {
    return new VulkanPipelineBuilder(window, owner);
}
