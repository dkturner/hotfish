// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <cstring>
#include <deque>
#include <limits>
#include "rendergraph_build.hpp"
#include "fragment.hpp"
#include <hotfish/tensor.hpp>
#include <hotfish/ray.hpp>
#include "debug.hpp"

extern "C" uint8_t motion_frag_spv_data[];
extern "C" unsigned motion_frag_spv_size;
extern "C" uint8_t  checker_png_data[];
extern "C" unsigned checker_png_size;
extern "C" uint8_t  canvas_composite_vert_spv_data[];
extern "C" unsigned canvas_composite_vert_spv_size;
extern "C" uint8_t  view_frag_spv_data[];
extern "C" unsigned view_frag_spv_size;
extern "C" uint8_t  view_msaa_frag_spv_data[];
extern "C" unsigned view_msaa_frag_spv_size;
extern "C" uint8_t shaders_preamble_frag_data[];
extern "C" unsigned shaders_preamble_frag_size;
extern "C" uint8_t deferred_lighting_frag_data[];
extern "C" unsigned deferred_lighting_frag_size;
extern "C" uint8_t shadow_visibility_frag_data[];
extern "C" unsigned shadow_visibility_frag_size;
extern "C" uint8_t shadow_bounds_comp_spv_data[];
extern "C" unsigned shadow_bounds_comp_spv_size;
extern "C" uint8_t shadow_fit_comp_spv_data[];
extern "C" unsigned shadow_fit_comp_spv_size;
extern "C" uint8_t shadow_vert_spv_data[];
extern "C" unsigned shadow_vert_spv_size;
extern "C" uint8_t shadow_frag_spv_data[];
extern "C" unsigned shadow_frag_spv_size;

// Each element of a GLSL vertex input array occupies its own location.
// Mesh streams such as texcoord[0] and texcoord[1] stay independent.
static int bindingCount(const shader::VertexInput& input) {
    int count = 1;
    for (auto dim : input.type.arrayDims) count *= dim;
    return count;
}

static bool supportsGbuffer(IVulkanDevice& device) {
    const auto& limits = device.vkDeviceProperties()->limits;
    if (limits.maxColorAttachments < 4 || limits.maxPerStageDescriptorInputAttachments < 4)
        return false;
    for (const auto format : {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT}) {
        VkImageFormatProperties properties{};
        const auto usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        if (vkGetPhysicalDeviceImageFormatProperties(device.vkPhysicalDevice(), format, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_OPTIMAL, usage, 0, &properties) != VK_SUCCESS)
            return false;
    }
    return true;
}

Shader _compileSceneShader(std::string_view source, const IVulkanDevice& device, size_t textureCount,
                          ShaderType stage, SceneShaderOptions options) {
    const bool descriptorFallback = !device.features.runtimeDescriptorArray ||
                                    !device.features.sampledImageArrayDynamicIndexing;
    if (options.sensors.empty() && !descriptorFallback && !options.gbuffer && !options.shadowBase &&
        !options.environment && !options.caster)
        return Shader::compile(source, stage);

    auto preamble = source.find('\n') + 1;
    std::string text(source.substr(0, preamble));
    if (!options.sensors.empty()) {
        text += "#define HOTFISH_SENSOR\n";
        size_t location = 0;
        for (auto channel : options.sensors) {
            text += "#define HOTFISH_SENSOR_";
            switch (channel) {
                case SensorChannel::color: text += "COLOR"; break;
                case SensorChannel::depth: text += "DEPTH"; break;
                case SensorChannel::normals: text += "NORMALS"; break;
                case SensorChannel::objectId: text += "ID"; break;
            }
            text += " " + std::to_string(location++) + "\n";
        }
    }
    if (options.caster) text += "#define HOTFISH_CASTER\n";
    if (options.environment) text += "#define HOTFISH_ENVIRONMENT\n";
    if (options.gbuffer)
        text += "#define HOTFISH_GBUFFER\n";
    if (options.shadowBase)
        text += "#define HOTFISH_SHADOW_BASE " + std::to_string(*options.shadowBase) + "\n";
    if (options.cameraDepth)
        text += "#define HOTFISH_CAMERA_DEPTH " + std::to_string(*options.cameraDepth) + "\n";
    if (descriptorFallback)
        text += "#define HOTFISH_TEXTURE_COUNT " + std::to_string(textureCount) + "\n";
    if (!device.features.sampledImageArrayDynamicIndexing) {
        // Constant indices also work on devices without dynamically indexed sampler arrays.
        text += "#define HOTFISH_STATIC_TEXTURE_ACCESS switch (index) { ";
        for (size_t i = 0; i < textureCount; ++i) {
            const auto index = std::to_string(i);
            text += "case " + index + ": return ";
            if (stage == ShaderType::vertex)
                text += "textureLod(samplers[" + index + "], uv, 0.0); ";
            else
                text += "texture(samplers[" + index + "], uv); ";
        }
        text += "default: return vec4(1.0); }\n";
    }
    // Adjacent fragments can select different cascades. Constant sampler indices
    // work even without Vulkan's non-uniform descriptor indexing feature.
    if (options.shadowBase) {
        text += "#define HOTFISH_STATIC_SHADOW_ACCESS switch (index) { ";
        for (size_t i = *options.shadowBase; i < textureCount; ++i) {
            const auto index = std::to_string(i);
            text += "case " + index + ": return texelFetch(samplers[" + index + "], pixel, 0).r; ";
        }
        text += "default: return 1.0; }\n";
    }
    text += source.substr(preamble);
    if (options.shadowBase) {
        constexpr std::string_view marker = "// HOTFISH_SHADOW_VISIBILITY";
        text.replace(text.find(marker), marker.size(), reinterpret_cast<const char*>(shadow_visibility_frag_data),
                     shadow_visibility_frag_size);
    }
    return Shader::compile(text, stage);
}

RenderGraphBuildData::RenderGraphBuildData(Scene* scene) {
    this->scene = scene;
}

static std::optional<std::array<glm::vec3, 2>> meshBounds(const Mesh& mesh) {
    const auto attributes = mesh.vertexAttributes();
    const auto position = std::ranges::find(attributes, std::string("position"), &VertexAttribute::name);
    if (position == attributes.end() || position->type.type != DType::float32 || position->type.nelems != 3)
        return std::nullopt;
    auto stream = mesh.getVertexStream("position");
    std::vector<char> bytes(stream->bytesRemaining());
    size_t size = 0;
    while (size < bytes.size()) {
        const auto read = stream->fetchChunk(bytes.data() + size, bytes.size() - size);
        if (read == 0)
            break;
        size += read;
    }
    glm::vec3 low(std::numeric_limits<float>::infinity()), high(-std::numeric_limits<float>::infinity());
    for (size_t offset = 0; offset + sizeof(glm::vec3) <= size; offset += sizeof(glm::vec3)) {
        glm::vec3 point;
        std::memcpy(&point, bytes.data() + offset, sizeof(point));
        low = glm::min(low, point);
        high = glm::max(high, point);
    }
    if (low.x > high.x)
        return std::nullopt;
    return std::array{low, high};
}

/// Creates the resources for the scene nodes a drawable draws, sharing those that other draws already use.
struct BuildResolver final : public DrawResolver {
    RenderGraphBuildData& build;
    std::vector<RigUse> rigUses;

    explicit BuildResolver(RenderGraphBuildData& build) : build(build) {}

    MaterialSlot material(Material* material) override {
        if (const auto found = build.materialSlots.find(material); found != build.materialSlots.end()) {
            if (found->second.second != material->technique())
                throw std::invalid_argument("a material's technique changed while adding drawables");
            return found->second.first;
        }
        const auto index = build.materialIndex(material);
        const MaterialSlot slot{build.techniqueSlot(material->technique()), index};
        build.materialSlots.try_emplace(material, slot, material->technique());
        return slot;
    }

    MaterialSlot defaultMaterial() override {
        build.materialArray(nullptr);
        return {build.techniqueSlot(nullptr), 0};
    }

    int rig(Apply* scope) override {
        const auto index = build.rigs.size();
        build.rigs.push_back({scope->skin(), scope->morph(), {}});
        rigUses.push_back({scope, scope->skin().get(), scope->morph().get(), index});
        return int(index);
    }

    int32_t mesh(Mesh* mesh, Technique* technique, int rig) override {
        const MeshKey key{mesh, technique, rig};
        if (const auto found = build.meshSlots.find(key); found != build.meshSlots.end())
            return found->second;
        hf_dbg("rendergraph", "Constructing render data for mesh '{0}'", mesh->name);
        const auto& vins = resolveTechnique(technique).vertexInputs;
        const bool strictInputs = technique && technique->requiresVertexInputs();
        int maxLoc = -1;
        for (auto& vi : vins) maxLoc = std::max(maxLoc, vi.location + bindingCount(vi) - 1);
        std::vector<build_buffer_id> vertexBuffers;
        auto& namedBuffers = build.vabufs[mesh];
        auto* skinned = rig < 0 ? nullptr : &build.rigs[rig].primitives.emplace_back(
            RenderGraphBuildData::SkinPrimitive{mesh});
        constexpr std::array<std::string_view, 3> attributes{"position", "normal", "tangent"};
        constexpr auto missing = static_cast<build_buffer_id>(-1);
        vertexBuffers.resize(maxLoc + 1, strictInputs ? missing : 0);
        int boundCount = 0;
        int positionBinding = -1;
        for (auto vb : mesh->vertexAttributes()) {
            std::string name = vb.name;
            std::size_t arrayOffset = 0;
            auto it = name.find('[');
            if (it != std::string::npos) {
                auto idxstr = name.substr(it + 1, name.size() - it - 2);
                arrayOffset = std::stoi(idxstr);
                name = name.substr(0, it);
            }
            auto vi = std::find_if(vins.begin(), vins.end(), [&name](auto& vi) {
                return vi.name == name;
            });
            if (vi == vins.end()) {
                if (skinned && (name == "joints" || name == "weights"))
                    continue;
                hf_dbg("rendergraph", "\033[91mVertex data '{0}' not supported by technique\033[0m", vb.name);
                continue;
            }
            if (arrayOffset >= bindingCount(*vi)) {
                hf_dbg("rendergraph", "\033[91mVertex '{0}' exceeds input array dimension {1}\033[0m", vb.name, bindingCount(*vi));
                continue;
            }
            ++boundCount;
            const auto location = vi->location + arrayOffset;
            auto dt = dtype({vi->type.baseType, {}});
            if (name == "position" && vb.type.type == DType::float32 && vb.type.nelems == 3)
                positionBinding = vi->location;
            if (strictInputs && (vb.type.type != dt.type || vb.type.nelems != dt.nelems))
                throw std::invalid_argument("mesh vertex attribute has the wrong type for this technique: " + name);
            auto attribute = std::ranges::find(attributes, name);
            if (skinned && attribute != attributes.end()) {
                auto output = build.addSkinBuffer(mesh->getVertexStream(vb.name));
                skinned->outputs[attribute - attributes.begin()] = output;
                vertexBuffers[location] = output;
            } else {
                vertexBuffers[location] = build.addBuffer(BufferUsageFlag::Vertices, mesh->getVertexStream(vb.name));
            }
            namedBuffers.push_back({vb.name, vertexBuffers[location], vb.type, dt});
        }
        if (strictInputs) {
            for (const auto& input : vins)
                for (int i = 0; i < bindingCount(input); ++i)
                    if (vertexBuffers[input.location + i] == missing)
                        throw std::invalid_argument("mesh is missing required vertex attribute: " + input.name);
        }
        if (boundCount < vins.size())
            hf_dbg("rendergraph", "\033[91mVertex data matched {0}/{1} vertex inputs\033[0m", boundCount, vins.size());
        if (mesh->indexCount() == 0)
            throw std::runtime_error("not implemented - unindexed meshes");
        const auto index = int32_t(build.meshes.size());
        build.meshes.push_back({
            .vertexBuffers = std::move(vertexBuffers),
            .indexBuffer = build.addBuffer(BufferUsageFlag::Indices, mesh->getIndexStream()),
            .indexDType = mesh->indexType(),
            .indexCount = uint32_t(mesh->indexCount()),
            .topology = mesh->topology(),
            .positionBinding = positionBinding,
            .bounds = technique && technique->blended() ? meshBounds(*mesh) : std::nullopt,
        });
        build.meshSlots.emplace(key, index);
        return index;
    }

    void light(Light* light, const glm::mat4& model) override {
        build.lights.emplace_back(*light, model);
    }
};

struct AsyncAnimation : public Animation {
    AsyncAnimation(RenderResources* g, const BufferRegionRef& buf) {}

    BufferRegion acquireWriteBuffer(DrawContext* dc) override {
        throw std::logic_error("not implemented");
    }

    void releaseWriteBuffer(const BufferRegion& region) override {
        throw std::logic_error("not implemented");
    }
};

struct RenderGraphBuilder::impl {
    RenderGraphBuildData build;

    impl(Scene* scene) : build(scene) {}

    struct PendingPipeline {
        std::unique_ptr<PipelineBuilder> builder;
        bool deferred;
        std::unique_ptr<PipelineBuilder> motion;
    };
    struct Prepared {
        std::unique_ptr<RenderGraph::impl> graph;
        std::vector<PendingPipeline> pipelines;
        std::vector<BufferRegionRef> buffers;
        uint64_t revision;
        ShadowMode mode;
    };
    std::unique_ptr<Prepared> prepared;
    bool streamsConsumed = false;

    void requireConfigurable() const {
        if (streamsConsumed)
            throw std::logic_error("render graph builder already prepared or consumed");
    }

    /// Every solid technique draws into one subpass: draws within a subpass follow their recorded order,
    /// so techniques need no dependencies between them. Blended techniques draw into a translucent
    /// subpass after it, so that they composite over every solid draw, whatever order drawables draw in.
    void buildTechniques(RenderResources* g, Prepared& state, RenderPass* attachToPass, Subpass* targetSubpass,
                         Subpass* translucentSubpass) {
        const bool sensor = !g->sensorChannels.empty();
        g->effects = sensor ? PostProcessing{} : build.scene->postProcessing;
        g->environmentSettings = build.scene->environmentSettings;
        checkEnvironment(g->environmentSettings);
        const auto& effects = g->effects;
        const bool optical = effects.bloom > 0 || effects.lensFlare > 0;
        const bool deferred = g->shadowMode == ShadowMode::deferred;
        const int samples = effects.samples ? effects.samples :
            attachToPass ? attachToPass->sampleCount() : deferred ? 1 : 4;
        const auto level = MultisampleLevel(std::countr_zero(unsigned(samples)));
        const bool usePost = effects.temporalAA || effects.dynamicOptics || optical ||
            (attachToPass && effects.samples && samples != attachToPass->sampleCount());
        auto* pass = attachToPass ? attachToPass : g->rg->addRenderPass(usePost ? MSAA_NONE : level);
        if (usePost) {
            auto* target = dynamic_cast<IRenderPass&>(*pass).targetImage();
            if (targetSubpass || translucentSubpass || pass->subpassCount() || (target && target->layerCount() != 1))
                throw std::invalid_argument("postprocessing requires a fresh window or 2D image pass");
            g->destination = pass;
            // The final extent is available when a window frame is acquired.
            auto* placeholder = g->rg->allocateImage(1, 1, ImageFormat::RGBA_Float16);
            pass = g->rg->addRenderPass(placeholder, level);
        }
        g->outputPass.renderPass = pass;
        g->view.settings = sensor ? ViewSettings{} : build.scene->viewSettings;
        _checkViewSettings(g->view.settings);
        if (build.techniqueOrder.empty() && !g->environment[0])
            return;
        if (g->shadowMode == ShadowMode::deferred)
            buildDeferredLighting(g, *pass);
        else
            g->outputPass.subpass = targetSubpass ? targetSubpass : pass->addSubpass();
        if (!sensor && std::ranges::any_of(build.techniqueOrder, [](const Technique* t) { return t && t->blended(); })) {
            if (translucentSubpass)
                g->outputPass.translucent = translucentSubpass;
            else if (pass->getSubpass(pass->subpassCount() - 1) == g->outputPass.subpass)
                g->outputPass.translucent = pass->addSubpass();
            else
                throw std::logic_error("blended materials draw in a subpass after the scene subpass: give the "
                                       "render graph the last subpass of its pass, or a translucent subpass too");
        }
        if (!sensor && g->environment[0]) {
            auto pb = g->rg->addPipeline();
            pb->vertexShader(Shader(canvas_composite_vert_spv_data, canvas_composite_vert_spv_size));
            std::string source(reinterpret_cast<const char*>(shaders_preamble_frag_data), shaders_preamble_frag_size);
            source += R"(
void main() {
    vec2 xy = 2.0*gl_FragCoord.xy*ubo.inverseExtent - 1.0;
    vec4 p = ubo.projInv * vec4(xy, 1, 1);
    vec3 ray = ubo.proj[3][3] == 0.0 ? p.xyz : vec3(0,0,-1);
    vec3 d = environmentDirection(mat3(ubo.viewInv)*ray);
    outColor = vec4(textureLod(prefiltered, d, 0.0).rgb * ubo.intensity, 1);
})";
            auto& device = dynamic_cast<IVulkanDevice&>(*g->rg->ownerDevice());
            pb->fragmentShader(_compileSceneShader(source, device, g->images.size(), ShaderType::fragment,
                                                   {.environment = true}));
            pb->addDescriptorSet(g->baseDescriptorSet);
            pb->depthTest(false);
            pb->backfaceCull(false);
            g->sky = pb->attach(g->outputPass.subpass);
        }
        if (usePost)
            g->buildPost();
        else if (g->view.settings.transform != ViewSettings::Transform::none)
            buildView(g, *pass);
        const auto& output = g->outputPass;
        if (output.gbuffer) output.gbuffer->profileLabel = "gbuffer";
        if (output.subpass->profileLabel.empty())
            output.subpass->profileLabel = output.gbuffer ? "deferred lighting" : "forward";
        if (output.translucent && output.translucent->profileLabel.empty())
            output.translucent->profileLabel = "transparency";
        if (output.view) output.view->profileLabel = usePost ? "postprocessing" : "view transform";
        if (state.pipelines.empty())
            prepareTechniques(g, state);
        for (size_t i = 0; i < state.pipelines.size(); ++i) {
            auto& config = g->techniques[i];
            auto& pipeline = state.pipelines[i];
            if (sensor && config.blended) continue;
            auto* subpass = pipeline.deferred ? g->outputPass.gbuffer : g->outputPass.subpass;
            config.pipeline = pipeline.builder->attach(config.blended ? g->outputPass.translucent : subpass);
            if (g->motionPass && pipeline.motion)
                config.motion = pipeline.motion->attach(g->motionPass);
        }
    }

    void prepareTechniques(RenderResources* g, Prepared& state) {
        for (auto* technique : build.techniqueOrder) {
            auto& pending = state.pipelines.emplace_back();
            g->techniques.push_back(buildTechnique(g, resolveTechnique(technique), build.mas.at(technique), pending));
        }
        g->techniqueSlots = build.techniqueSlots;
        g->materials = build.materialSlots;
    }

    void buildDeferredLighting(RenderResources* g, RenderPass& pass) {
        auto& output = g->outputPass;
        output.gbuffer = pass.addSubpass();
        output.gbuffer->colorFormat(ImageFormat::RGBA_Float16);
        output.gbuffer->clearColor({0, 0, 0, 0});
        static_cast<ISubpass*>(output.gbuffer)->extraColorFormats = {
            VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT};
        output.subpass = pass.addSubpass();
        output.subpass->waitFor(output.gbuffer);
        output.subpass->clearColor({0, 0, 0, 1});

        auto descriptors = g->rg->addDescriptorSet();
        for (unsigned binding = 0; binding < 4; ++binding)
            descriptors->addInputAttachment(colorAttachment, binding);
        g->gbufferInputs = descriptors->create();
        std::string glsl(reinterpret_cast<const char*>(shaders_preamble_frag_data), shaders_preamble_frag_size);
        glsl.append(reinterpret_cast<const char*>(deferred_lighting_frag_data), deferred_lighting_frag_size);
        glsl += shader::deferredLightingBody();
        auto pb = g->rg->addPipeline();
        pb->vertexShader(Shader(canvas_composite_vert_spv_data, canvas_composite_vert_spv_size));
        auto& device = dynamic_cast<IVulkanDevice&>(*g->rg->ownerDevice());
        pb->fragmentShader(_compileSceneShader(glsl, device, g->images.size(), ShaderType::fragment,
                                               {.shadowBase = g->shadowBase, .cameraDepth = g->cameraDepth,
                                                .environment = bool(g->environment[0])}));
        pb->addDescriptorSet(g->baseDescriptorSet);
        pb->addDescriptorSet(g->gbufferInputs);
        if (g->shadowBase)
            pb->addDescriptorSet(g->shadowMatrices);
        pb->depthTest(false);
        pb->backfaceCull(false);
        g->deferredLighting = pb->attach(output.subpass);
    }

    /// The scene subpasses draw into a float attachment, and a view subpass after them maps it to
    /// display colors in the next attachment, which is the pass's target unless more subpasses follow.
    void buildView(RenderResources* g, RenderPass& pass) {
        auto& output = g->outputPass;
        auto* scene = output.translucent ? output.translucent : output.subpass;
        if (pass.getSubpass(pass.subpassCount() - 1) != scene)
            throw std::logic_error("a view transform draws in a subpass after the scene subpasses: give the "
                                   "render graph the last subpass of its pass");
        output.subpass->colorFormat(ImageFormat::RGBA_Float16);
        if (output.translucent)
            output.translucent->colorFormat(ImageFormat::RGBA_Float16);
        output.view = pass.addSubpass();
        output.view->waitFor(scene);
        // A frame that records no scene draws shows black, not the attachment's old contents.
        output.view->clearColor({0, 0, 0, 1});
        auto descriptors = g->rg->addDescriptorSet();
        descriptors->addInputAttachment(colorAttachment, 0);
        g->view.inputs = descriptors->create();
        g->view.samples = pass.sampleCount();
        auto pb = g->rg->addPipeline();
        pb->vertexShader(Shader(canvas_composite_vert_spv_data, canvas_composite_vert_spv_size));
        pb->fragmentShader(g->view.samples > 1 ? Shader(view_msaa_frag_spv_data, view_msaa_frag_spv_size)
                                               : Shader(view_frag_spv_data, view_frag_spv_size));
        pb->addDescriptorSet(g->view.inputs);
        pb->addPushConstants<ViewPushConstants>();
        pb->depthTest(false);
        pb->backfaceCull(false);
        g->view.pipeline = pb->attach(output.view);
        hf_dbg("rendergraph", "View subpass {0}, {1} samples", output.view->index(), g->view.samples);
    }

    TechniqueConfig buildTechnique(RenderResources* g, const Technique& teq, const DynamicGLSLStructArray& ma,
                                   PendingPipeline& pending) {
        TechniqueConfig config{};
        auto* device = dynamic_cast<IVulkanDevice*>(g->rg->ownerDevice());
        auto pb = g->rg->addPipeline();
        auto vertex = device ? _fallbackSceneShader(teq, *device, g->images.size(), ShaderType::vertex)
                             : std::nullopt;
        const bool deferred = g->shadowMode == ShadowMode::deferred && _supportsDeferredLighting(teq);
        auto fragment = device ? _fallbackSceneShader(teq, *device, g->images.size(), ShaderType::fragment,
                                                       {.gbuffer = deferred, .shadowBase = g->shadowBase,
                                                        .cameraDepth = teq.blended() ? std::nullopt : g->cameraDepth,
                                                        .environment = bool(g->environment[0]), .sensors = g->sensorChannels})
                               : std::nullopt;
        if (!g->sensorChannels.empty() && (!fragment || !_exportsWorldPosition(teq)))
            throw std::invalid_argument("sensor scene draws require generated scene shaders");
        pb->vertexShader(vertex ? *vertex : teq.shader(ShaderType::vertex));
        pb->fragmentShader(fragment ? *fragment : teq.shader(ShaderType::fragment));
        auto dsb = g->rg->addDescriptorSet();
        size_t materialsBytes = ma.byteSize();
        config.materialsBuffer = g->rg->allocateBuffer(std::max(size_t(16), materialsBytes));
        config.materialsBuffer->setData(0, ma.data(), ma.byteSize());
        config.materialsBinding = dsb->addData(config.materialsBuffer, config.materialsBuffer->size(), 0);
        if (const auto& rays = teq.configuration.rayScene) {
            auto& buffer = dynamic_cast<IBuffer&>(rays->buffer());
            if (buffer.activeGroup()->device != device)
                throw std::invalid_argument("ray scene belongs to another device");
            dsb->addData(&buffer, buffer.size(), 0);
        }
        for (const auto& binding : teq.configuration.storage) {
            auto buffer = binding.buffer.lock();
            if (!buffer) throw std::logic_error("shader storage has been released");
            if (dynamic_cast<IBuffer&>(*buffer).activeGroup()->device != device)
                throw std::invalid_argument("shader storage belongs to another device");
            dsb->addData(buffer.get(), buffer->size(), 0);
        }
        config.descriptorSet = dsb->create();
        auto bindAttributes = [&](PipelineBuilder& builder) {
            for (const auto& vi : teq.vertexInputs) {
                const auto dt = dtype({vi.type.baseType, {}});
                for (int i = 0; i < bindingCount(vi); ++i)
                    builder.addVertexBinding(vi.location + i, dt.type, {dt.nelems});
            }
        };
        bindAttributes(*pb);
        pb->addDescriptorSet(g->baseDescriptorSet);
        pb->addDescriptorSet(config.descriptorSet);
        if (g->shadowBase)
            pb->addDescriptorSet(g->shadowMatrices);
        pb->addPushConstants<BuiltinPushConstants>();
        pb->backfaceCull(false);
        config.blended = teq.blended();
        config.castsShadows = !config.blended;
        if (config.castsShadows && g->shadowBase && _alphaTests(teq)) {
            // Run the same material graph, including selected UVs, vertex alpha and cutoff.
            // The caster texture set excludes the maps currently being written.
            auto vs = _fallbackSceneShader(teq, *device, *g->shadowBase, ShaderType::vertex, {.caster = true});
            auto fs = _fallbackSceneShader(teq, *device, *g->shadowBase, ShaderType::fragment, {.caster = true});
            config.castsShadows = vs && fs;
            if (config.castsShadows) {
                for (const auto& map : g->shadowMaps) {
                    auto caster = g->rg->addPipeline();
                    caster->vertexShader(*vs);
                    caster->fragmentShader(*fs);
                    bindAttributes(*caster);
                    caster->addDescriptorSet(g->casterInputs);
                    caster->addDescriptorSet(config.descriptorSet);
                    caster->addDescriptorSet(g->shadowMatrices);
                    caster->addPushConstants<RenderResources::CasterPush>();
                    caster->backfaceCull(false);
                    config.maskedCasters.push_back(caster->attach(map.subpass));
                }
            }
        }
        if (config.blended) {
            // Straight alpha over what is behind, keeping the target's alpha a coverage value too.
            pb->colorBlend(BlendOp::add, BlendFactor::sourceAlpha, BlendFactor::oneMinusSourceAlpha,
                           BlendOp::add, BlendFactor::one, BlendFactor::oneMinusSourceAlpha);
            pb->depthWrite(false);
        }
        pending = {std::move(pb), deferred, {}};
        if (g->sensorChannels.empty() && build.scene->postProcessing.temporalAA &&
            !config.blended && _exportsWorldPosition(teq)) {
            // Reuse this technique's vertex processing, including GPU-driven attributes.
            auto& motion = pending.motion = g->rg->addPipeline();
            motion->vertexShader(vertex ? *vertex : teq.shader(ShaderType::vertex));
            motion->fragmentShader(Shader(motion_frag_spv_data, motion_frag_spv_size));
            bindAttributes(*motion);
            motion->addDescriptorSet(g->baseDescriptorSet);
            motion->addDescriptorSet(config.descriptorSet);
            motion->addPushConstants<BuiltinPushConstants>();
            motion->backfaceCull(false);
        }
        hf_dbg("rendergraph", "Technique pipeline: {0} material instances, {1} vertex bindings{2}",
               ma.size(), teq.vertexInputs.size(), config.blended ? ", blended" : "");
        return config;
    }

    struct BufLayout {
        std::vector<std::size_t> offsets = {0};
        std::vector<StreamPtr> streams = {};
        uint32_t n = 0;
    };

    std::vector<BufferRegionRef> buildBuffers(RenderResources* g) {
        std::vector<BufferRegionRef> refs;
        refs.reserve(build.buffers.size());
        std::vector<BufLayout> layouts(build.bufgroups.size());
        g->bufgroups.reserve(build.bufgroups.size());
        for (auto& grp : build.bufgroups)
            g->bufgroups.emplace_back(grp.model, grp.usage, 0);
        for (auto& b : build.buffers) {
            if (b.external.buffer) {
                refs.emplace_back(BufferRegionRef::external, g->externalBuffers.size());
                g->externalBuffers.push_back(b.external);
                continue;
            }
            auto size = b.stream->bytesRemaining();
            g->bufgroups[b.group].size += size;
            refs.emplace_back(b.group, layouts[b.group].n);
            layouts[b.group].offsets.push_back(g->bufgroups[b.group].size);
            layouts[b.group].streams.emplace_back(std::move(b.stream));
            layouts[b.group].n += 1;
        }
        for (int i = 0; i < build.bufgroups.size(); ++ i) {
            if (!layouts[i].n)
                continue;
            g->createBufferGroup(i, layouts[i].n, layouts[i].offsets);
            g->initBufferGroup(i, layouts[i].streams);
        }
        return refs;
    }

    void buildShadowMaps(RenderResources* g) {
        const auto& settings = g->shadowSettings;
        if (g->shadowMode != ShadowMode::none) {
            for (size_t i = 0; i < g->lights.size(); ++i) {
                const auto& light = *g->lights[i].data;
                if (!light.castsShadows) continue;
                const auto layers = light.type == LightType::directional ? settings.cascadeCount : 1u;
                for (uint32_t layer = 0; layer < layers; ++layer)
                    g->shadowMaps.push_back({i, layer, nullptr, nullptr});
            }
        }
        if (settings.ssaoStrength > 0) {
            g->cameraDepth = g->images.size() + g->shadowMaps.size();
            g->shadowMaps.push_back({std::nullopt, 0, nullptr, nullptr});
        }
        const size_t count = g->shadowMaps.size();
        if (!count) return;
        g->shadowBase = g->images.size();
        auto& group = *g->rg;
        const auto storage = BufferUsageFlag::Storage | BufferUsageFlag::Writable;
        g->shadowTransforms = group.allocateBuffer(count * sizeof(glm::mat4), storage);
        g->shadowBounds = group.allocateBuffer(6 * sizeof(uint32_t), storage);
        auto matrices = group.addDescriptorSet();
        matrices->addData(g->shadowTransforms, g->shadowTransforms->size(), 0);
        g->shadowMatrices = matrices->create();
        g->reduceBounds = group.addComputePipeline(Shader(shadow_bounds_comp_spv_data, shadow_bounds_comp_spv_size),
                                                   2, sizeof(RenderResources::BoundsPush));
        g->fitShadow = group.addComputePipeline(Shader(shadow_fit_comp_spv_data, shadow_fit_comp_spv_size),
                                                2, sizeof(RenderResources::FitPush));
        static_cast<IComputePipeline&>(*g->reduceBounds).profileLabel = "shadow bounds";
        static_cast<IComputePipeline&>(*g->fitShadow).profileLabel = "shadow fit";
        if (std::ranges::any_of(build.techniqueOrder, [](auto* t) { return t && _alphaTests(*t); })) {
            auto inputs = group.addDescriptorSet();
            inputs->addUniform<Uniforms>();
            inputs->addPerFrameData(0, BufferUsageFlag::Storage | BufferUsageFlag::Shared);
            inputs->addTextureArray(g->images);
            g->casterInputs = inputs->create();
        }
        const auto size = g->shadowSettings.resolution;
        for (auto& map : g->shadowMaps) {
            auto* image = group.allocateImage(size, size, ImageFormat::D32_Float);
            auto* subpass = group.addRenderPass(image)->addSubpass();
            subpass->profileLabel = map.light ? "shadow " + std::to_string(*map.light) : "SSAO depth";
            if (map.cascade) subpass->profileLabel += " cascade " + std::to_string(map.cascade + 1);
            auto pb = group.addPipeline();
            pb->vertexShader(Shader(shadow_vert_spv_data, shadow_vert_spv_size));
            pb->fragmentShader(Shader(shadow_frag_spv_data, shadow_frag_spv_size));
            pb->addVertexBinding(0, DType::float32, {3});
            pb->addDescriptorSet(g->shadowMatrices);
            pb->addPushConstants<RenderResources::CasterPush>();
            pb->backfaceCull(false);
            g->images.push_back(image);
            map.subpass = subpass;
            map.pipeline = pb->attach(subpass);
        }
    }

    void buildBaseDescriptorSet(RenderResources* g) {
        g->packedLights.resize(g->lights.size());
        if (!g->lights.empty())
            g->lightFrameTimes.resize(g->rg->ownerDevice()->frameSlotCount());
        g->baseDescriptorSet = g->createBaseDescriptorSet();
    }

    void buildMeshes(RenderResources* g, const std::vector<BufferRegionRef>& bufs) {
        g->meshes.reserve(build.meshes.size());
        for (const auto& mesh : build.meshes) {
            auto& out = g->meshes.emplace_back();
            out.vertexBuffers.reserve(mesh.vertexBuffers.size());
            for (auto id : mesh.vertexBuffers)
                out.vertexBuffers.push_back(bufs[id]);
            out.indexBuffer = bufs[mesh.indexBuffer];
            out.indexDType = mesh.indexDType;
            out.indexCount = mesh.indexCount;
            out.topology = mesh.topology;
            out.positionBinding = mesh.positionBinding;
            out.bounds = mesh.bounds;
            if (out.bounds)
                out.center = ((*out.bounds)[0] + (*out.bounds)[1]) * 0.5f;
        }
        std::unordered_map<const Mesh*, std::optional<std::array<glm::vec3, 2>>> bounds;
        for (const auto& [key, index] : build.meshSlots) {
            auto& mesh = g->meshes[index];
            if (auto it = build.meshBoundsOverrides.find(key.mesh); it != build.meshBoundsOverrides.end()) {
                mesh.bounds = it->second;
                mesh.center = (it->second[0] + it->second[1]) * .5f;
                continue;
            }
            if (g->shadowMaps.empty() || !g->shadowMaps.front().light || mesh.positionBinding < 0) continue;
            const auto ref = mesh.vertexBuffers[mesh.positionBinding];
            mesh.dynamicBounds = ref.bufgrp == BufferRegionRef::external ||
                                 g->bufgroups[ref.bufgrp].model != BufferUpdateModel::Static;
            if (mesh.dynamicBounds) {
                const auto& vertices = g->region(ref, 0);
                auto* buffer = dynamic_cast<IBuffer*>(vertices.buffer);
                if (!buffer || !buffer->usage().has(BufferUsageFlag::Storage) || vertices.byteOffset % sizeof(float))
                    throw std::invalid_argument("shadow bounds need storage-readable float positions or setMeshBounds");
            } else if (!mesh.bounds) {
                auto [it, inserted] = bounds.try_emplace(key.mesh);
                if (inserted) it->second = meshBounds(*key.mesh);
                mesh.bounds = it->second;
            }
        }
        g->meshSlots = build.meshSlots;
    }

    void buildDrawables(RenderResources* g) {
        for (size_t id = 0; id < build.drawables.size(); ++id) {
            const auto& source = build.drawables[id];
            auto drawable = std::make_unique<DrawableImpl>();
            drawable->rr = g;
            drawable->objectId = int32_t(id + 1);
            drawable->root = source.root;
            drawable->items = source.list.items;
            drawable->dependencies = source.list.dependencies;
            drawable->revision = source.revision;
            drawable->rigs = source.rigs;
            drawable->firstLight = source.firstLight;
            drawable->lightCount = source.lightCount;
            g->drawables.insert_or_assign(drawable_id(id), drawable.get());
            g->drawableStore.emplace_back(std::move(drawable));
        }
    }

    void buildAnimations(RenderResources* g, const std::vector<BufferRegionRef>& bufs) {
        for (auto a : build.bufanims) {
            Animation* anim;
            if (a.async)
                anim = g->animationStore.emplace_back(std::make_unique<AsyncAnimation>(g, bufs[a.bufidx])).get();
            else {
                const auto ref = bufs[a.bufidx];
                std::vector<BufferRegion> slots;
                for (auto* slot : g->bufgroups[ref.bufgrp].sets)
                    slots.push_back(slot[ref.bufidx]);
                anim = g->animationStore.emplace_back(std::make_unique<FrameAnimation>(g->rg->ownerDevice(), std::move(slots))).get();
            }
            g->animations.insert_or_assign(a.animid, anim);
        }
    }

    void prepareGeometry(RenderResources* g, Prepared& state) {
        streamsConsumed = true;
        state.buffers = buildBuffers(g);
        buildMeshes(g, state.buffers);
        buildDrawables(g);
        buildAnimations(g, state.buffers);
    }

    std::unique_ptr<Prepared> prepareGraph(ResourceGroup* parentResourceGroup,
            std::shared_ptr<const SceneRevision> revision, ShadowMode mode, bool background) {
        requireConfigurable();
        auto state = std::make_unique<Prepared>();
        state->revision = revision->value;
        state->mode = mode;
        state->graph = std::make_unique<RenderGraph::impl>(parentResourceGroup);
        auto* g = state->graph->resources.get();
        auto batch = g->rg->uploadBatch();
        g->shadowMode = mode;
        g->setShadowSettings(build.scene->shadowSettings);
        g->sceneRevision = std::move(revision);
        g->images.push_back(
            g->rg->loadImage((char*)checker_png_data, checker_png_size));
        for (const auto& img : build.images) {
            if (img.image) {
                auto* image = dynamic_cast<IVulkanImage*>(img.image);
                if (image && image->viewType() != VK_IMAGE_VIEW_TYPE_2D)
                    throw std::invalid_argument("a scene texture's GPU image must be two-dimensional");
                g->images.push_back(img.image);
            } else if (img.srgb) {
                g->images.push_back(g->rg->loadImage(img.data, img.size));
            } else {
                const ImageReader decoded(img.data, img.size);
                const ImageDescriptor info{ImageFormat::RGBA32, uint32_t(decoded.width), uint32_t(decoded.height),
                                           1, 1, 0, false};
                g->images.push_back(g->rg->loadImage(info, decoded.pixels));
            }
        }
        if (build.scene->environment) {
            g->environment = build.scene->environment->upload(*g->rg);
            g->uniforms.maxLod = float(g->environment[1]->mipLevels() - 1);
        }
        g->lights = build.lights;
        buildShadowMaps(g);
        buildBaseDescriptorSet(g);
        // Synchronous builds select shaders once the output layout is known.
        // Background preparation can precompile the usual display shaders.
        if (background && (mode != ShadowMode::automatic || build.lights.size() < 10))
            prepareTechniques(g, *state);
        if (background)
            prepareGeometry(g, *state);
        batch.submit();
        return state;
    }

    std::unique_ptr<RenderGraph> createRenderGraph(
        ResourceGroup* parentResourceGroup, std::shared_ptr<const SceneRevision> revision, ShadowMode mode,
        RenderPass* renderPass, Subpass* targetSubpass = nullptr, Subpass* translucentSubpass = nullptr) {
        if (prepared && (prepared->graph->resources->rg->parent() != parentResourceGroup ||
                         prepared->revision != revision->value || prepared->mode != mode))
            throw std::logic_error("prepared graph requires the same resource group, scene revision and shadow mode");
        auto* device = dynamic_cast<IVulkanDevice*>(parentResourceGroup->ownerDevice());
        auto* pass = dynamic_cast<IRenderPass*>(renderPass);
        const bool sensor = pass && !pass->sensorChannels.empty();
        if (sensor) {
            targetSubpass = pass->getSubpass(0);
            if (mode != ShadowMode::none) mode = ShadowMode::perLight;
        }
        const auto& effects = build.scene->postProcessing;
        auto intensity = [](float x) { return std::isfinite(x) && x >= 0; };
        if ((effects.samples && (!std::has_single_bit(unsigned(effects.samples)) || effects.samples > 64)) ||
            effects.samples < 0 || !intensity(effects.bloom) || !intensity(effects.lensFlare) || !intensity(effects.threshold))
            throw std::invalid_argument("expected 0 or power-of-two samples up to 64 and finite, nonnegative effect settings");
        if (mode == ShadowMode::deferred || (mode == ShadowMode::automatic && build.lights.size() >= 10)) {
            const bool compatible = device && !targetSubpass && effects.samples <= 1 &&
                (!renderPass || (renderPass->sampleCount() == 1 && renderPass->subpassCount() == 0)) &&
                supportsGbuffer(*device);
            if (mode == ShadowMode::deferred && !compatible)
                throw std::invalid_argument("deferred lighting requires G-buffer support and a fresh single-sampled render pass");
            mode = compatible ? ShadowMode::deferred : ShadowMode::perLight;
        } else if (mode == ShadowMode::automatic) {
            mode = ShadowMode::perLight;
        }
        if (mode != ShadowMode::deferred && mode != ShadowMode::perLight && mode != ShadowMode::none)
            throw std::invalid_argument("unknown shadow mode");
        auto state = prepared ? std::move(prepared)
                              : prepareGraph(parentResourceGroup, std::move(revision), mode, false);
        auto* g = state->graph->resources.get();
        g->shadowMode = mode;
        if (sensor) {
            g->sensorChannels = pass->sensorChannels;
            // A background preparation did not yet know the attachment layout.
            state->pipelines.clear();
            g->techniques.clear();
        }
        if (pass && std::ranges::any_of(g->images, [pass](Image* image) {
                auto* target = dynamic_cast<IVulkanImage*>(image);
                return target && pass->writes(target);
            }))
            throw std::invalid_argument("a scene texture samples the target that the render graph draws into");
        auto batch = g->rg->uploadBatch();
        buildTechniques(g, *state, renderPass, targetSubpass, translucentSubpass);
        // Keep the synchronous builder reusable after invalid pass arguments.
        if (!streamsConsumed)
            prepareGeometry(g, *state);
        batch.submit();
        // Rig construction dispatches compute on the rendering context.
        MeshRestBuffers restBuffers;
        for (const auto& rig : build.rigs)
            g->rigStore.push_back(createRig(*g, rig, state->buffers, restBuffers));
        if (g->motionPass && !build.rigs.empty()) g->prepareDeformedMotion();
        state->graph->t0 = Clock::now();
        return std::unique_ptr<RenderGraph>(new RenderGraph(std::move(state->graph)));
    }
};

HOTFISH_PUBLIC RenderGraphBuilder::RenderGraphBuilder(Scene* scene)
    : shadowMode(scene->shadowMode), pImpl(std::make_unique<impl>(scene)) {
}

HOTFISH_PUBLIC RenderGraphBuilder::~RenderGraphBuilder() {}

HOTFISH_PUBLIC void RenderGraphBuilder::prepare(ResourceGroup* group) {
    if (!group)
        throw std::invalid_argument("preparation requires a resource group");
    pImpl->prepared = pImpl->prepareGraph(group, pImpl->build.scene->m_revision, shadowMode, true);
}

HOTFISH_PUBLIC drawable_id RenderGraphBuilder::addDrawable(SceneNode* node) {
    pImpl->requireConfigurable();
    auto& build = pImpl->build;
    if (!node)
        throw std::invalid_argument("a drawable requires a scene node");
    if (node->scene != build.scene)
        throw std::invalid_argument("the node belongs to another scene than the render graph builder");
    const auto id = drawable_id(build.drawables.size());
    const auto firstLight = build.lights.size();
    const auto revision = build.scene->revision();
    BuildResolver resolver(build);
    auto list = flattenScene(node, resolver);
    build.drawables.push_back({node, std::move(list), revision, std::move(resolver.rigUses), firstLight,
                               build.lights.size() - firstLight});
    return id;
}

static const RenderGraphBuildData::VertexAttrBufIndices& vertexBufferIndices(
    const RenderGraphBuildData& build, Mesh* mesh) {
    auto it = build.vabufs.find(mesh);
    if (it == build.vabufs.end())
        throw std::out_of_range("mesh not found");
    return it->second;
}

HOTFISH_PUBLIC animation_id RenderGraphBuilder::animateVertexAttribute(Mesh* mesh, std::string_view attribute, bool async) {
    pImpl->requireConfigurable();
    const auto& indices = vertexBufferIndices(pImpl->build, mesh);
    auto found = std::find_if(indices.rbegin(), indices.rend(),
        [attribute](const auto& candidate) { return candidate.name == attribute; });
    if (found == indices.rend())
        throw std::out_of_range("vertex attribute not found");
    auto bufidx = found->buffer;
    if (pImpl->build.buffers[bufidx].external.buffer)
        throw std::invalid_argument("external vertex buffers are updated by their caller");
    if (pImpl->build.bufgroups[pImpl->build.buffers[bufidx].group].usage.has(BufferUsageFlag::Storage))
        throw std::invalid_argument("a skinned or morphed vertex attribute is updated by its deformation scope");
    auto id = pImpl->build.nextanimid++;
    pImpl->build.bufanims.emplace_back(id, bufidx, async);
    auto model = async ? BufferUpdateModel::Async : BufferUpdateModel::FrameSync;
    auto usage = BufferUsageFlag::Vertices;
    if (attribute == "position") usage = usage | BufferUsageFlag::Storage;
    pImpl->build.buffers[bufidx].group = pImpl->build.getBufGroup(model, usage);
    return id;
}

void RenderGraphBuilder::setMeshBounds(Mesh* mesh, std::array<float, 3> minimum, std::array<float, 3> maximum) {
    pImpl->requireConfigurable();
    vertexBufferIndices(pImpl->build, mesh);
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(minimum[i]) || !std::isfinite(maximum[i]) || minimum[i] > maximum[i])
            throw std::invalid_argument("mesh bounds must have finite, ordered corners");
    pImpl->build.meshBoundsOverrides[mesh] = {glm::make_vec3(minimum.data()), glm::make_vec3(maximum.data())};
}

void RenderGraphBuilder::bindVertexBuffer(Mesh* mesh, std::string_view attribute, BufferRegion region) {
    pImpl->requireConfigurable();
    auto& build = pImpl->build;
    if (!region.buffer || region.byteOffset > region.buffer->size() ||
        !region.byteSize || region.byteSize > region.buffer->size() - region.byteOffset)
        throw std::invalid_argument("invalid external vertex buffer range");
    std::vector<build_buffer_id> matches;
    for (const auto& input : vertexBufferIndices(build, mesh)) {
        if (input.name != attribute)
            continue;
        const auto index = input.buffer;
        auto& buffer = build.buffers[index];
        if (build.bufgroups[buffer.group].usage.has(BufferUsageFlag::Storage))
            throw std::invalid_argument("a skinned or morphed vertex attribute is updated by its deformation scope");
        if (!buffer.stream)
            throw std::logic_error("bind a vertex buffer before creating the render graph");
        if (std::ranges::any_of(build.bufanims, [index](const auto& animation) { return animation.bufidx == index; }))
            throw std::invalid_argument("cannot replace an animated vertex buffer");
        if (region.byteSize != buffer.stream->bytesRemaining())
            throw std::invalid_argument("external vertex buffer range does not match the attribute layout");
        matches.push_back(index);
    }
    if (matches.empty())
        throw std::out_of_range("vertex attribute not found");
    for (auto index : matches)
        build.buffers[index].external = region;
}

void RenderGraphBuilder::bindVertexTensor(Mesh* mesh, std::string_view attribute, const tensor::TensorView& view) {
    view.requireFrame(nullptr);
    const auto& shape = view.shape();
    if (!view.isPacked() || shape.empty() || shape.size() > 2)
        throw std::invalid_argument("a mesh attribute requires a packed vertex tensor");
    const auto region = view.region();
    const auto* buffer = dynamic_cast<const IBuffer*>(region.buffer);
    if (!buffer || !buffer->usage().has(BufferUsageFlag::Vertices))
        throw std::invalid_argument("the tensor buffer must be allocated for vertex input");
    const auto components = shape.size() == 2 ? shape[1] : 1;
    for (const auto& input : vertexBufferIndices(pImpl->build, mesh)) {
        if (input.name != attribute)
            continue;
        if (view.dtype() != input.attributeType.type || view.dtype() != input.shaderType.type)
            throw std::invalid_argument("vertex tensor dtype does not match the mesh attribute and shader input");
        if (components != input.attributeType.nelems || components != input.shaderType.nelems)
            throw std::invalid_argument("vertex tensor component count does not match the mesh attribute and shader input");
    }
    bindVertexBuffer(mesh, attribute, region);
}

HOTFISH_PUBLIC std::unique_ptr<RenderGraph> RenderGraphBuilder::create(
    ResourceGroup* parentResourceGroup, RenderPass* renderPass) {
    return pImpl->createRenderGraph(parentResourceGroup, pImpl->build.scene->m_revision, shadowMode, renderPass);
}

HOTFISH_PUBLIC std::unique_ptr<RenderGraph> RenderGraphBuilder::create(
    ResourceGroup* parentResourceGroup, Subpass& subpass) {
    return pImpl->createRenderGraph(parentResourceGroup, pImpl->build.scene->m_revision, shadowMode, subpass.renderPass(),
                                    &subpass);
}

HOTFISH_PUBLIC std::unique_ptr<RenderGraph> RenderGraphBuilder::create(
    ResourceGroup* parentResourceGroup, Subpass& subpass, Subpass& translucent) {
    if (translucent.renderPass() != subpass.renderPass() || translucent.index() <= subpass.index())
        throw std::invalid_argument("the translucent subpass must follow the scene subpass in its render pass");
    return pImpl->createRenderGraph(parentResourceGroup, pImpl->build.scene->m_revision, shadowMode, subpass.renderPass(),
                                    &subpass, &translucent);
}
