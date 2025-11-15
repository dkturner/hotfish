#define HOTFISH_SAUCE
#include <stdexcept>

#include "common.hpp"
#include "debug.hpp"

struct DeferredCreation {
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    std::vector<VkShaderModule> shaders;
    std::vector<VkVertexInputBindingDescription> vertexBindings;
    std::vector<VkVertexInputAttributeDescription> vertexAttributes;
    std::vector<VkDescriptorSetLayout> descriptorSets;
    bool depthTesting = true;
    int pushConstantSize = 0;
    std::vector<VkPushConstantRange> pushConstants;
    VkPipelineInputAssemblyStateCreateInfo inputAssembly;
    VkPipelineViewportStateCreateInfo viewportState;
    VkPipelineRasterizationStateCreateInfo rasterizer;
    VkPipelineDepthStencilStateCreateInfo depthStencil;
    VkPipelineMultisampleStateCreateInfo multisampling;
    VkPipelineColorBlendAttachmentState colorBlendAttachment;
    VkPipelineColorBlendStateCreateInfo colorBlending;

    std::tuple<VkPipeline, VkPipelineLayout> create(IVulkanWindow* window, ISubpass* subpass) {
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

        multisampling.rasterizationSamples = renderPass->multisampleBits();

        VkPipelineLayout pipelineLayout;
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType =
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = std::size(descriptorSets);
        pipelineLayoutInfo.pSetLayouts = descriptorSets.data();
        pipelineLayoutInfo.pushConstantRangeCount = pushConstants.size();
        pipelineLayoutInfo.pPushConstantRanges = pushConstants.data();
        guard_config("creating graphics pipeline (deferred pipeline create -> vkCreatePipelineLayout)",
            vkCreatePipelineLayout(window->vkDevice, &pipelineLayoutInfo,
                                   nullptr, &pipelineLayout)
        );
        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.stageCount = this->stages.size();
        pipelineInfo.pStages = this->stages.data();
        pipelineInfo.pVertexInputState = &vertexInputInfo;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pDepthStencilState =
            depthTesting ? &depthStencil : nullptr;
        pipelineInfo.pColorBlendState = &colorBlending;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = pipelineLayout;
        pipelineInfo.renderPass = renderPass->vkRenderPass();
        pipelineInfo.subpass = subpass->subpassIndex;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;  // Optional
        pipelineInfo.basePipelineIndex = -1;               // Optional
        VkPipeline pipeline;
        guard_config("creating graphics pipeline (deferred pipeline create -> vkCreateGraphicsPipelines)",
            vkCreateGraphicsPipelines(window->vkDevice, VK_NULL_HANDLE, 1,
                                      &pipelineInfo, nullptr,
                                      &pipeline)
        );

        return std::make_tuple(pipeline, pipelineLayout);
    }
};

using dispose_callback_list = std::list<std::function<void (hotfish::Pipeline*)>>;

class VulkanPipeline : public IVulkanPipeline {
   public:
    VulkanPipeline(ISubpass* subpass,
                   std::vector<IDescriptorSet*>&& descriptorSets,
                   std::unique_ptr<DeferredCreation> constructor,
                   dispose_callback_list&& disposeCallbacks) :
        descriptorSets(std::move(descriptorSets)),
        disposeCallbacks(disposeCallbacks),
        constructor(constructor.release()),
        subpass(subpass) {

        ltrace();
        this->vkPipeline = VK_NULL_HANDLE;
        this->vkPipelineLayout = VK_NULL_HANDLE;
        this->subpassIndex = subpass->subpassIndex;
        this->topology = this->constructor->inputAssembly.topology;
        this->internalRenderPass = subpass->internalRenderPass;
        this->internalRenderPass->addPipeline(this);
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
        auto window = internalRenderPass->resourceGroup->window;
        auto [pipeline, layout] = constructor->create(window, subpass);
        hf_dbg("pipeline", "\033[97mCreated pipeline {0}", this);
        this->vkPipeline = pipeline;
        this->vkPipelineLayout = layout;
        for (auto shader : constructor->shaders)
            vkDestroyShaderModule(window->vkDevice, shader, nullptr);
        constructor.reset();
        for (auto ds : this->descriptorSets) ds->bindToPipeline(this);
    }

    void swapchainRecreated() override {
        for (auto descriptorSet : descriptorSets)
            descriptorSet->swapchainRecreated();
    }

    void dispose(bool disposing) override {
        ltrace();
        for (auto cb : disposeCallbacks)
            cb(this);
        auto device = internalRenderPass->resourceGroup->window->vkDevice;
        vkDestroyPipeline(device, vkPipeline, nullptr);
        vkDestroyPipelineLayout(device, vkPipelineLayout, nullptr);
    }

   private:
    std::unique_ptr<DeferredCreation> constructor;
    std::vector<IDescriptorSet*> descriptorSets;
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
    VulkanPipelineBuilder(IVulkanWindow* window, IResourceOwner* owner) {
        ltrace();
        this->window = window;
        this->owner = owner;
        this->def = std::make_unique<DeferredCreation>();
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
        int bindingNumber = std::size(def->vertexBindings);
        VkVertexInputBindingDescription binding {};
        binding.binding = bindingNumber;
        binding.stride = stride;
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        def->vertexBindings.push_back(binding);
        for (int i = 0; i < numAttributes; ++i) {
            VkVertexInputAttributeDescription attr {};
            attr.binding = bindingNumber;
            attr.location = attributes[i].location;
            attr.offset = attributes[i].byteOffset;
            attr.format = getVulkanFormat(attributes[i].dtype, attributes[i].elementCount);
            def->vertexAttributes.push_back(std::move(attr));
        }
        hf_dbg("pipeline", "{0}: Added vertex binding {1}, dtype {2}, {3} elements",
            this, bindingNumber, std::size_t(attributes[0].dtype), attributes[0].elementCount);
        return bindingNumber;
    }

    void fragmentShader(const hotfish::Shader& shader) override {
        createStage(shader, VK_SHADER_STAGE_FRAGMENT_BIT);
    }

    hotfish::set_t addDescriptorSet(const hotfish::DescriptorSet* descriptorSet) override {
        hotfish::set_t set = std::size(def->descriptorSets);
        auto ds = const_cast<IDescriptorSet*>(static_cast<const IDescriptorSet*>(descriptorSet));
        def->descriptorSets.push_back(ds->vkDescriptorSetLayout);
        descriptorSets.push_back(ds);
        return set;
    }

    hotfish::offset_t addPushConstants(size_t size) override {
        int offset = def->pushConstantSize;
        def->pushConstantSize += size;
        VkPushConstantRange range;
        range.offset = offset;
        range.size = size;
        range.stageFlags = VK_SHADER_STAGE_ALL;
        def->pushConstants.push_back(range);
        return offset;
    }

    void depthTest(bool enabled) override {
        def->depthTesting = enabled;
    }

    void backfaceCull(bool enabled, bool clockwise) override {
        def->rasterizer.cullMode = enabled ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
        def->rasterizer.frontFace = clockwise ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    }

    void addDisposalCallback(std::function<void (hotfish::Pipeline*)> callback) override {
        disposeCallbacks.push_back(callback);
    }

    void colorBlend(
        hotfish::BlendOp colorOp, hotfish::BlendFactor colorSrcFactor, hotfish::BlendFactor colorDstFactor,
        hotfish::BlendOp alphaOp, hotfish::BlendFactor alphaSrcFactor, hotfish::BlendFactor alphaDstFactor) override {
        def->colorBlendAttachment.blendEnable = VK_TRUE;
        // note relying on our enumerations using Vulkan constants
        def->colorBlendAttachment.colorBlendOp = colorOp.as<VkBlendOp>();
        def->colorBlendAttachment.srcColorBlendFactor = colorSrcFactor.as<VkBlendFactor>();
        def->colorBlendAttachment.dstColorBlendFactor = colorDstFactor.as<VkBlendFactor>();
        def->colorBlendAttachment.alphaBlendOp = alphaOp.as<VkBlendOp>();
        def->colorBlendAttachment.srcAlphaBlendFactor = alphaSrcFactor.as<VkBlendFactor>();
        def->colorBlendAttachment.dstAlphaBlendFactor = alphaDstFactor.as<VkBlendFactor>();
    }
    
    void topology(hotfish::PrimitiveTopology topology) override {
        def->inputAssembly.topology = (VkPrimitiveTopology)topology;
    }

    hotfish::Pipeline* attach(hotfish::Subpass* subpass) override {
        auto vsubpass = dynamic_cast<ISubpass*>(subpass);
        auto pipeline = build(vsubpass);
        vsubpass->internalRenderPass->attach(pipeline);
        vsubpass->internalRenderPass->addPipeline(pipeline);
        vsubpass->internalRenderPass->resourceGroup->deleteWithGroup(pipeline);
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

    VulkanPipeline* build(ISubpass* subpass) {
        ltrace();
        auto pp = new VulkanPipeline(subpass, std::move(descriptorSets),
                                     std::move(def), std::move(disposeCallbacks));
        hf_dbg("pipeline", "{0}: Constructed pipeline {1}", this, pp);
        return pp;
    }

   protected:
    void dispose(bool disposing) override {
        ltrace();
    }

   private:
    IVulkanWindow* window;
    IResourceOwner* owner;
    std::vector<IDescriptorSet*> descriptorSets;
    std::unique_ptr<DeferredCreation> def;
    std::list<std::function<void(hotfish::Pipeline*)>> disposeCallbacks;

    VkShaderModule createStage(const hotfish::Shader& shader,
                               VkShaderStageFlagBits flags) {
        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = shader.sizeBytes();
        createInfo.pCode = shader.data();
        VkShaderModule shaderModule;
        if (vkCreateShaderModule(window->vkDevice, &createInfo, nullptr,
                                 &shaderModule) != VK_SUCCESS)
            throw std::runtime_error("failed to create shader module");
        def->shaders.push_back(shaderModule);
        VkPipelineShaderStageCreateInfo stageInfo{};
        stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stageInfo.stage = flags;
        stageInfo.module = shaderModule;
        stageInfo.pName = "main";
        def->stages.push_back(stageInfo);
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
        def->inputAssembly = VkPipelineInputAssemblyStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .primitiveRestartEnable = VK_FALSE,
        };
        def->viewportState = VkPipelineViewportStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };
        def->rasterizer = VkPipelineRasterizationStateCreateInfo {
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
        def->depthStencil = VkPipelineDepthStencilStateCreateInfo {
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
        def->multisampling = VkPipelineMultisampleStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .sampleShadingEnable = VK_FALSE,
            .minSampleShading = 1.0f,
            .pSampleMask = nullptr,
            .alphaToCoverageEnable = VK_FALSE,
            .alphaToOneEnable = VK_FALSE,
        };
        def->colorBlendAttachment = VkPipelineColorBlendAttachmentState{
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
        def->colorBlending = VkPipelineColorBlendStateCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .logicOpEnable = VK_FALSE,
            .logicOp = VK_LOGIC_OP_COPY,
            .attachmentCount = 1,
            .pAttachments = &def->colorBlendAttachment,
            .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f},
        };
    }
};

IVulkanPipelineBuilder* _newPipelineBuilder(IVulkanWindow* window,
                                      IResourceOwner* owner) {
    return new VulkanPipelineBuilder(window, owner);
}
