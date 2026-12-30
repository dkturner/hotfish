// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "rendergraph.hpp"

extern "C" {
extern uint8_t deformed_motion_vert_spv_data[], motion_frag_spv_data[], remember_positions_comp_spv_data[];
extern unsigned deformed_motion_vert_spv_size, motion_frag_spv_size, remember_positions_comp_spv_size;
extern uint8_t canvas_composite_vert_spv_data[], post_frag_spv_data[], highlights_frag_spv_data[], temporal_frag_spv_data[];
extern unsigned canvas_composite_vert_spv_size, post_frag_spv_size, highlights_frag_spv_size, temporal_frag_spv_size;
}

namespace {
static_assert(offsetof(Uniforms, inverseExtent) == 272); // motion.frag

enum class Motion : int { camera, vectors, scene };

struct Temporal {
    glm::mat4 previousFromCurrent;
    glm::vec2 jitter;
    float weight;
    int packedDepth;
    Motion motionMode;
};

struct Filter {
    glm::vec2 inverseSize, step;
    float threshold;
};

struct Composite {
    ViewPushConstants view;
    float bloom, flare;
    int temporal;
};

Pipeline* fullscreen(ResourceGroup& group, Subpass* output, DescriptorSet* inputs, Shader fragment, size_t constants) {
    auto builder = group.addPipeline();
    builder->vertexShader(Shader(canvas_composite_vert_spv_data, canvas_composite_vert_spv_size));
    builder->fragmentShader(fragment);
    builder->addDescriptorSet(inputs);
    if (constants) builder->addPushConstants(constants);
    builder->depthTest(false);
    builder->backfaceCull(false);
    return builder->attach(output);
}

DescriptorSet* textures(ResourceGroup& group, Image* a, Image* b = nullptr) {
    auto builder = group.addDescriptorSet();
    builder->addTexture(a);
    if (b) builder->addTexture(b);
    return builder->create();
}

Subpass* targetPass(ResourceGroup& group, Image* target, const char* label) {
    auto* pass = group.addRenderPass(target)->addSubpass();
    pass->profileLabel = label;
    return pass;
}

// Resolve colour and nearest depth together. The temporal filter consumes a
// full-resolution neighbourhood, so it needs a sampled image after this pass.
Shader depthResolve(int samples) {
    std::string source = "#version 450\n#define SAMPLES " + std::to_string(samples) + R"(
#if SAMPLES > 1
#define INPUT subpassInputMS
#define LOAD(t) subpassLoad(t, i)
#else
#define INPUT subpassInput
#define LOAD(t) subpassLoad(t)
#endif
layout(input_attachment_index=0,set=0,binding=0) uniform INPUT colorInput;
layout(input_attachment_index=1,set=0,binding=1) uniform INPUT depthInput;
layout(location=0) out vec4 result;
void main() {
    vec3 color = vec3(0);
    float z = 1.0;
    for (int i=0; i<SAMPLES; ++i) {
        color += LOAD(colorInput).rgb;
        z = min(z, LOAD(depthInput).r);
    }
    result = vec4(color / float(SAMPLES), 1.0-z);
})";
    return Shader::compile(source, ShaderType::fragment);
}

float halton(unsigned i, unsigned base) {
    float value = 0, scale = 1;
    for (; i; i /= base) {
        scale /= base;
        value += scale * (i % base);
    }
    return value - .5f;
}

PostProcessing optics(PostProcessing settings, std::optional<float> bloom, std::optional<float> flare,
                      std::optional<float> threshold) {
    settings.bloom = bloom.value_or(settings.bloom);
    settings.lensFlare = flare.value_or(settings.lensFlare);
    settings.threshold = threshold.value_or(settings.threshold);
    for (float value : {settings.bloom, settings.lensFlare, settings.threshold})
        if (!std::isfinite(value) || value < 0)
            throw std::invalid_argument("optical strengths and threshold must be finite and nonnegative");
    return settings;
}

bool finiteMatrix(const glm::mat4& matrix) {
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (!std::isfinite(matrix[i][j])) return false;
    return true;
}

struct History {
    uint32_t next = 0;
    uint64_t age = 0, generation = 0;
    glm::mat4 previous{1};
    std::weak_ptr<int> pending;

    void reset() {
        age = 0;
        ++generation;
    }

    glm::vec2 jitter() const {
        const unsigned index = 1 + age % 16;
        return {halton(index, 2), halton(index, 3)};
    }
};

// Direct and scene rendering differ only in how they produce resolved inputs.
// Both run this same sequence of full-screen passes.
struct PostChain {
    std::unique_ptr<ResourceGroup> storage;
    Pipeline* composite;
    Size2D extent;
    bool packedDepth;
    std::shared_ptr<History> history;
    struct Frame {
        Image* source = nullptr;
        Pipeline* temporal = nullptr;
        DescriptorSet* inputs = nullptr;
        DescriptorSet* highlights = nullptr;
        DescriptorSet* composite = nullptr;
    } frames[2];
    Pipeline* extract = nullptr;
    Pipeline* horizontal = nullptr;
    Pipeline* vertical = nullptr;
    DescriptorSet* unblurred = nullptr;
    DescriptorSet* intermediate = nullptr;
    glm::vec2 step{};

    PostChain(std::unique_ptr<ResourceGroup> group, Pipeline* output, Image& color, Image* depth,
              Image* motion, bool packed)
        : storage(std::move(group)), composite(output), extent{color.width(), color.height()}, packedDepth(packed) {
        for (auto& frame : frames)
            frame.source = depth ? storage->allocateImage(extent.width, extent.height, ImageFormat::RGBA_Float16) : &color;
        if (depth) {
            history = std::make_shared<History>();
            for (int i = 0; i < 2; ++i) {
                auto& frame = frames[i];
                auto inputs = storage->addDescriptorSet();
                inputs->addTexture(&color);
                inputs->addTexture(frames[1-i].source);
                inputs->addTexture(depth);
                inputs->addTexture(motion ? motion : &color);
                frame.inputs = inputs->create();
                frame.temporal = fullscreen(*storage, targetPass(*storage, frame.source, "temporal AA"), frame.inputs,
                    Shader(temporal_frag_spv_data, temporal_frag_spv_size), sizeof(Temporal));
            }
        }
        for (auto& frame : frames)
            frame.composite = textures(*storage, frame.source, frame.source);
    }

    // Allocate the quarter-resolution targets only on first use. Once made,
    // they survive a zero strength so animation never rebuilds pipelines.
    void prepareGlow() {
        Size2D low{(extent.width+3)/4, (extent.height+3)/4};
        step = {1.f/low.width, 1.f/low.height};
        auto allocate = [&] { return storage->allocateImage(low.width, low.height, ImageFormat::RGBA_Float16); };
        auto* bright = allocate();
        auto* temp = allocate();
        auto* glow = allocate();
        auto filter = [&](Image* output, DescriptorSet* inputs, const char* name) {
            return fullscreen(*storage, targetPass(*storage, output, name), inputs,
                Shader(highlights_frag_spv_data, highlights_frag_spv_size), sizeof(Filter));
        };
        for (auto& frame : frames) {
            frame.highlights = textures(*storage, frame.source);
            frame.composite = textures(*storage, frame.source, glow);
        }
        unblurred = textures(*storage, bright);
        horizontal = filter(temp, unblurred, "bloom horizontal");
        intermediate = textures(*storage, temp);
        vertical = filter(glow, intermediate, "bloom vertical");
        extract = filter(bright, frames[0].highlights, "highlights");
    }

    void draw(IDrawContext& dc, PostProcessing effects, ViewSettings view, const glm::mat4& current,
              const glm::mat4& previous, glm::vec2 jitter, Motion motionMode) {
        auto& frame = frames[history ? history->next : 0];
        const bool active = dc.currentPass == static_cast<IVulkanPipeline*>(composite)->internalRenderPass;
        auto render = [&](Pipeline* pass, DescriptorSet* inputs, auto constants) {
            auto record = [pass, inputs, constants](DrawContext& context) {
                context.pipeline(pass);
                context.descriptorSet(0, inputs);
                context.pushConstants(constants);
                context.drawVertices(3);
            };
            if (active && pass != composite) {
                // Preserve subpasses already recorded for the destination.
                // As with shadow preparation, retain before deferring the draw.
                dc.retain(static_cast<IVulkanPipeline&>(*pass));
                dc.retain(static_cast<IDescriptorSet&>(*inputs));
                dc.beforePass(record);
            } else {
                record(dc);
            }
        };
        bool glow = effects.bloom > 0 || effects.lensFlare > 0;
        if (glow && !extract) prepareGlow();
        if (history) {
            if (!history->pending.expired())
                throw std::logic_error("submit the previous temporal frame before drawing again");
            const auto inverse = glm::inverse(current);
            if (!finiteMatrix(inverse) || !finiteMatrix(current) || !finiteMatrix(previous) ||
                !std::isfinite(jitter.x) || !std::isfinite(jitter.y))
                throw std::invalid_argument("expected finite camera matrices and jitter and an invertible current camera");
            const auto age = history->age;
            Temporal temporal{previous * inverse, jitter, std::min(.9f, float(age) / (age+1)), packedDepth, motionMode};
            render(frame.temporal, frame.inputs, temporal);
            auto token = std::make_shared<int>();
            history->pending = token;
            dc.onSubmitted([state = history, current, generation = history->generation, token] {
                state->pending.reset();
                if (generation != state->generation) return;
                state->previous = current;
                ++state->age;
                state->next ^= 1;
            });
        }
        if (glow) {
            render(extract, frame.highlights, Filter{step, {}, effects.threshold});
            render(horizontal, unblurred, Filter{step, {step.x, 0}, -1});
            render(vertical, intermediate, Filter{step, {0, step.y}, -1});
        }
        Composite settings{{int(view.transform), std::exp2(view.exposure), 1.f/view.gamma, 1},
                           effects.bloom, effects.lensFlare, int(bool(history))};
        render(composite, frame.composite, settings);
    }
};

Pipeline* compositePipeline(ResourceGroup& group, Subpass& output, Image& placeholder) {
    // Compatible descriptor layout across history slots and window resizes.
    return fullscreen(group, &output, textures(group, &placeholder, &placeholder),
                      Shader(post_frag_spv_data, post_frag_spv_size), sizeof(Composite));
}
} // namespace

struct PostProcessor::Impl {
    std::unique_ptr<ResourceGroup> resources;
    RenderPass* destination;
    PostProcessing effects;
    ViewSettings view;
    bool motion;
    std::unique_ptr<PostChain> chain;
};

PostProcessor::PostProcessor(ResourceGroup& group, Subpass& output, Image& color, Image* depth,
                             Image* motion, ViewSettings view) : impl(std::make_unique<Impl>()) {
    _checkViewSettings(view);
    if (motion && !depth) throw std::invalid_argument("motion vectors require temporal depth");
    auto& destination = dynamic_cast<IRenderPass&>(*output.renderPass());
    auto* device = dynamic_cast<IVulkanDevice*>(group.ownerDevice());
    if (destination.activeGroup()->device != device)
        throw std::invalid_argument("postprocessing output belongs to another device");
    auto* target = destination.targetImage();
    if (target && (target->layerCount() != 1 || target->format() == VK_FORMAT_D32_SFLOAT ||
                   target->width() != color.width() || target->height() != color.height()))
        throw std::invalid_argument("expected a matching 2D colour destination");
    auto validate = [&](Image& image, bool allowDepth) {
        auto& input = dynamic_cast<IVulkanImage&>(image);
        const auto format = input.format();
        if (&input == target || input.activeGroup()->device != device || input.viewType() != VK_IMAGE_VIEW_TYPE_2D ||
            image.width() != color.width() || image.height() != color.height() ||
            (format != VK_FORMAT_R16G16B16A16_SFLOAT && format != VK_FORMAT_R32G32B32A32_SFLOAT &&
             !(allowDepth && format == VK_FORMAT_D32_SFLOAT)))
            throw std::invalid_argument("postprocessing requires distinct output and matching 2D floating-point inputs");
    };
    validate(color, false);
    if (depth) validate(*depth, true);
    if (motion) validate(*motion, false);
    impl->resources = group.addResourceGroup();
    impl->destination = &destination;
    impl->effects.temporalAA = depth != nullptr;
    impl->effects.dynamicOptics = true;
    impl->view = view;
    impl->motion = motion != nullptr;
    auto* pipeline = compositePipeline(*impl->resources, output, color);
    impl->chain = std::make_unique<PostChain>(impl->resources->addResourceGroup(), pipeline, color, depth, motion, false);
}

PostProcessor::~PostProcessor() = default;

std::array<float, 2> PostProcessor::jitter() const {
    auto& state = impl->chain->history;
    auto value = state ? state->jitter() : glm::vec2(0);
    return {value.x, value.y};
}

void PostProcessor::resetHistory() {
    if (auto& state = impl->chain->history) state->reset();
}

PostProcessing PostProcessor::postProcessing() const { return impl->effects; }

void PostProcessor::setOptics(std::optional<float> bloom, std::optional<float> flare, std::optional<float> threshold) {
    impl->effects = optics(impl->effects, bloom, flare, threshold);
}

void PostProcessor::draw(DrawContext& frame, const Mat4f& current, std::optional<Mat4f> previous,
                         std::array<float, 2> jitter) {
    auto& dc = dynamic_cast<IDrawContext&>(frame);
    auto& chain = *impl->chain;
    if (dc.renderTargetSize(*impl->destination) != chain.extent)
        throw std::invalid_argument("postprocessing output size changed, recreate the inputs and processor");
    auto camera = glm::make_mat4(&current[0].x);
    auto prior = previous ? glm::make_mat4(&(*previous)[0].x) : chain.history ? chain.history->previous : camera;
    chain.draw(dc, impl->effects, impl->view, camera, prior, {jitter[0], jitter[1]}, impl->motion ? Motion::vectors : Motion::camera);
}

PostProcessing RenderGraph::postProcessing() const { return pImpl->resources->effects; }

void RenderGraph::setOptics(std::optional<float> bloom, std::optional<float> flare, std::optional<float> threshold) {
    auto& resources = *pImpl->resources;
    auto next = optics(resources.effects, bloom, flare, threshold);
    if (!resources.post && (next.bloom || next.lensFlare))
        throw std::logic_error("enable dynamic optics when building a graph without postprocessing");
    resources.effects = next;
}

struct RenderResources::PostPass {
    Pipeline* composite = nullptr;
    Pipeline* resolve = nullptr;
    DescriptorSet* resolveInputs = nullptr;
    std::unique_ptr<PostChain> chain;

    // Keep separate instance sequences for each drawable. Reordering distinct
    // drawables must not associate their transforms with one another.
    using Models = std::unordered_map<const DrawableImpl*, std::vector<DrawItem>>;
    Models previous, current;
    struct Moving {
        DrawItem item;
        glm::mat4 previousFromPoint;
    };
    Pipeline* deformedMotion = nullptr;
    ComputePipeline* remember = nullptr;
    std::unordered_map<int32_t, Buffer*> positions;
    std::set<int32_t> drawnMeshes;
    std::vector<Moving> moving;

    void resize(RenderResources& scene, Size2D size) {
        auto group = scene.rg->addResourceGroup();
        auto allocate = [&] { return group->allocateImage(size.width, size.height, ImageFormat::RGBA_Float16); };
        auto* color = allocate();
        auto* motion = resolve ? allocate() : nullptr;
        auto replacement = std::make_unique<PostChain>(std::move(group), composite, *color,
                                                       resolve ? color : nullptr, motion, true);
        dynamic_cast<IRenderPass&>(*scene.outputPass.renderPass).retarget(dynamic_cast<IVulkanImage&>(*color));
        if (motion)
            dynamic_cast<IRenderPass&>(*scene.motionPass->renderPass()).retarget(dynamic_cast<IVulkanImage&>(*motion));
        chain = std::move(replacement);
        previous.clear();
    }
};

void RenderResources::prepareDeformedMotion() {
    // History belongs to the last submitted view, independent of which frame
    // slot the rig writes next. All instances of one primitive share a snapshot.
    for (const auto& [key, index] : meshSlots) {
        const auto& mesh = meshes[index];
        if (key.rig < 0 || mesh.positionBinding < 0) continue;
        auto bytes = region(mesh.vertexBuffers[mesh.positionBinding], 0).byteSize;
        using F = BufferUsageFlag;
        post->positions[index] = rg->allocateBuffer(bytes, F::Storage | F::Vertices | F::Writable);
    }
    if (post->positions.empty()) return;
    auto builder = rg->addPipeline();
    builder->vertexShader(Shader(deformed_motion_vert_spv_data, deformed_motion_vert_spv_size));
    builder->fragmentShader(Shader(motion_frag_spv_data, motion_frag_spv_size));
    builder->addVertexBinding(0, DType::float32, {3});
    builder->addVertexBinding(1, DType::float32, {3});
    builder->addDescriptorSet(baseDescriptorSet);
    builder->addPushConstants<std::array<glm::mat4, 2>>();
    builder->backfaceCull(false);
    post->deformedMotion = builder->attach(motionPass);
    post->remember = rg->addComputePipeline(Shader(remember_positions_comp_spv_data, remember_positions_comp_spv_size), 2);
    static_cast<IComputePipeline&>(*post->remember).profileLabel = "vertex history";
}

void RenderResources::trackMotion(const DrawableImpl& drawable, const glm::mat4& root) {
    auto& items = post->current[&drawable];
    auto previous = post->previous.find(&drawable);
    for (const auto& item : drawable.items) {
        if (item.mesh == DrawItem::horizon || !techniques[item.technique].motion) continue;
        const bool deformed = post->positions.contains(item.mesh);
        if (deformed) post->drawnMeshes.insert(item.mesh);
        auto& placed = items.emplace_back(item);
        placed.model = root * item.model;
        if (previous == post->previous.end() || previous->second.size() < items.size()) continue;
        const auto& prior = previous->second[items.size()-1];
        if (placed.mesh != prior.mesh || placed.technique != prior.technique ||
            placed.materialIndex != prior.materialIndex || (!deformed && placed.model == prior.model)) continue;
        auto transform = post->chain->history->previous * prior.model;
        if (!deformed) transform *= glm::inverse(placed.model);
        if (finiteMatrix(transform)) post->moving.push_back({placed, transform});
    }
}

void RenderResources::buildPost() {
    post = std::make_shared<PostPass>();
    auto* pass = outputPass.renderPass;
    if (effects.temporalAA) {
        motionPass = targetPass(*rg, rg->allocateImage(1, 1, ImageFormat::RGBA_Float16), "object motion");
        motionPass->clearColor({0, 0, 0, 0});
        auto* source = outputPass.translucent ? outputPass.translucent : outputPass.subpass;
        auto* resolve = pass->addSubpass();
        resolve->profileLabel = "temporal inputs";
        resolve->waitFor(source);
        static_cast<ISubpass*>(resolve)->readDepth = true;
        auto inputs = rg->addDescriptorSet();
        inputs->addInputAttachment(colorAttachment, 0);
        inputs->addInputAttachment(depthAttachment, 0);
        post->resolveInputs = inputs->create();
        post->resolve = fullscreen(*rg, resolve, post->resolveInputs, depthResolve(pass->sampleCount()), 0);
    }
    outputPass.view = destination->addSubpass();
    // A compatible descriptor layout lets us resize without modifying the destination pass.
    auto* placeholder = dynamic_cast<IRenderPass&>(*pass).targetImage();
    post->composite = compositePipeline(*rg, *outputPass.view, *placeholder);
}

void RenderResources::resetHistory() {
    if (post && post->chain && post->chain->history) {
        post->chain->history->reset();
        post->previous.clear();
    }
}

Uniforms RenderResources::jitteredCamera() const {
    // Keep picking, user offsets and camera reprojection on the unjittered grid.
    auto camera = uniforms;
    const auto jitter = post->chain->history->jitter();
    const float x = 2*jitter.x/lastTargetSize.width;
    const float y = 2*jitter.y/lastTargetSize.height;
    for (int i=0; i<4; ++i) {
        camera.proj[i][0] += x * camera.proj[i][3];
        camera.proj[i][1] += y * camera.proj[i][3];
    }
    camera.projInv = glm::inverse(camera.proj);
    return camera;
}

void RenderResources::beginPost(IDrawContext& frame) {
    if (frame.currentPass == outputPass.renderPass) return;
    const auto size = frame.renderTargetSize(*destination);
    if (!post->chain || size != post->chain->extent) post->resize(*this, size);
    frame.renderPass(outputPass.renderPass);
    updateProjection(frame, projectionOffset);
    if (post->resolve) {
        post->current.clear();
        post->moving.clear();
        post->drawnMeshes.clear();
        frame.pipeline(post->resolve);
        frame.descriptorSet(0, post->resolveInputs);
        frame.drawVertices(3);
    }
    frame.afterPass([self = shared_from_this(), current = uniforms.proj * uniforms.view,
                     settings = effects, view = view.settings](DrawContext& dc) {
        auto& context = dynamic_cast<IDrawContext&>(dc);
        auto& state = *self->post;
        auto history = state.chain->history;
        if (history) {
            const auto slot = dc.frameSlot();
            for (const auto& draw : state.moving) {
                const auto id = draw.item.mesh;
                const auto old = state.positions.find(id);
                if (old == state.positions.end()) {
                    self->drawMotion(dc, draw.item, draw.previousFromPoint);
                    continue;
                }
                const auto& mesh = self->meshes[id];
                dc.pipeline(state.deformedMotion);
                dc.descriptorSet(0, self->baseDescriptorSet);
                dc.primitiveTopology(mesh.topology);
                dc.vertexBuffer(self->region(mesh.vertexBuffers[mesh.positionBinding], slot));
                dc.vertexBuffer(1, old->second);
                dc.indexBuffer(self->region(mesh.indexBuffer, slot), mesh.indexDType);
                dc.pushConstants(std::array{draw.item.model, draw.previousFromPoint});
                dc.drawIndices(mesh.indexCount);
            }
            // Snapshot only after all instances have read their previous vertices.
            for (auto id : state.drawnMeshes) {
                const auto& mesh = self->meshes[id];
                const auto positions = self->region(mesh.vertexBuffers[mesh.positionBinding], slot);
                const std::array bindings{
                    ComputeBinding{positions, ComputeAccess::read},
                    ComputeBinding{{state.positions.at(id), 0, positions.byteSize}, ComputeAccess::write}};
                const auto groups = std::min(65535u, uint32_t((positions.byteSize/sizeof(float)+127)/128));
                dc.dispatch({state.remember, bindings, {}, {groups, 1, 1}});
            }
            context.onSubmitted([post = self->post, history, generation = history->generation] {
                if (generation == history->generation && post->chain->history == history)
                    post->previous.swap(post->current);
            });
        }
        state.chain->draw(context, settings, view, current, history ? history->previous : current,
                          history ? history->jitter() : glm::vec2(0), state.moving.empty() ? Motion::camera : Motion::scene);
    });
}
