// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "rendergraph.hpp"

extern "C" {
extern uint8_t canvas_composite_vert_spv_data[], post_frag_spv_data[], highlights_frag_spv_data[], temporal_frag_spv_data[];
extern unsigned canvas_composite_vert_spv_size, post_frag_spv_size, highlights_frag_spv_size, temporal_frag_spv_size;
}

namespace {
struct Temporal {
    glm::mat4 previousFromCurrent;
    float weight;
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
} // namespace

struct RenderResources::PostPass {
    Pipeline* composite = nullptr;
    Pipeline* resolve = nullptr;
    DescriptorSet* resolveInputs = nullptr;
    std::unique_ptr<ResourceGroup> storage;
    Size2D extent{};
    struct Frame {
        Pipeline* temporal = nullptr;
        DescriptorSet* history = nullptr;
        DescriptorSet* highlights = nullptr;
        DescriptorSet* composite = nullptr;
    } frames[2];
    Pipeline* extract = nullptr;
    Pipeline* horizontal = nullptr;
    Pipeline* vertical = nullptr;
    DescriptorSet* unblurred = nullptr;
    DescriptorSet* intermediate = nullptr;
    glm::vec2 step{};
    unsigned next = 0;
    unsigned age = 0;
    uint64_t generation = 0;
    glm::mat4 previous{1};

    void resize(RenderResources& scene, Size2D size) {
        auto group = scene.rg->addResourceGroup();
        auto image = [&](Size2D s) {
            return group->allocateImage(s.width, s.height, ImageFormat::RGBA_Float16);
        };
        auto* color = image(size);
        Image* sources[2] = {color, color};
        if (resolve) {
            for (auto& source : sources) source = image(size);
            for (int i = 0; i < 2; ++i) {
                auto& frame = frames[i];
                frame.history = textures(*group, color, sources[1-i]);
                frame.temporal = fullscreen(*group, targetPass(*group, sources[i], "temporal AA"), frame.history,
                    Shader(temporal_frag_spv_data, temporal_frag_spv_size), sizeof(Temporal));
            }
        }
        Image* glow = nullptr;
        if (scene.effects.bloom > 0 || scene.effects.lensFlare > 0) {
            Size2D low{(size.width+3)/4, (size.height+3)/4};
            step = {1.f/low.width, 1.f/low.height};
            auto* bright = image(low);
            auto* temp = image(low);
            glow = image(low);
            auto filter = [&](Image* output, DescriptorSet* inputs, const char* name) {
                return fullscreen(*group, targetPass(*group, output, name), inputs,
                    Shader(highlights_frag_spv_data, highlights_frag_spv_size), sizeof(Filter));
            };
            for (int i=0; i<2; ++i) frames[i].highlights = textures(*group, sources[i]);
            extract = filter(bright, frames[0].highlights, "highlights");
            unblurred = textures(*group, bright);
            horizontal = filter(temp, unblurred, "bloom horizontal");
            intermediate = textures(*group, temp);
            vertical = filter(glow, intermediate, "bloom vertical");
        }
        for (int i=0; i<2; ++i)
            frames[i].composite = textures(*group, sources[i], glow ? glow : sources[i]);

        dynamic_cast<IRenderPass&>(*scene.outputPass.renderPass).retarget(dynamic_cast<IVulkanImage&>(*color));
        storage = std::move(group);
        extent = size;
        ++generation;
        next = age = 0;
    }

    void finish(DrawContext& dc, const PostProcessing& effects, Composite settings, Temporal temporal) {
        auto& frame = frames[next];
        auto draw = [&](Pipeline* pass, DescriptorSet* inputs, const auto& constants) {
            dc.pipeline(pass);
            dc.descriptorSet(0, inputs);
            dc.pushConstants(constants);
            dc.drawVertices(3);
        };
        if (resolve) draw(frame.temporal, frame.history, temporal);
        if (extract) {
            draw(extract, frame.highlights, Filter{step, {}, effects.threshold});
            draw(horizontal, unblurred, Filter{step, {step.x, 0}, -1});
            draw(vertical, intermediate, Filter{step, {0, step.y}, -1});
        }
        draw(composite, frame.composite, settings);
    }
};

void RenderResources::buildPost() {
    post = std::make_shared<PostPass>();
    auto* pass = outputPass.renderPass;
    if (effects.temporalAA) {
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
    post->composite = fullscreen(*rg, outputPass.view, textures(*rg, placeholder, placeholder),
                                Shader(post_frag_spv_data, post_frag_spv_size), sizeof(Composite));
}

void RenderResources::resetHistory() {
    if (post) {
        ++post->generation;
        post->age = 0;
    }
}

Uniforms RenderResources::jitteredCamera() const {
    // Keep picking, user offsets and camera reprojection on the unjittered grid.
    auto camera = uniforms;
    const unsigned index = 1 + post->age % 16;
    const float x = 2*halton(index,2)/lastTargetSize.width;
    const float y = 2*halton(index,3)/lastTargetSize.height;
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
    if (size != post->extent) post->resize(*this, size);
    frame.renderPass(outputPass.renderPass);
    updateProjection(frame, projectionOffset);
    Temporal temporal{glm::mat4(1), 0};
    if (post->resolve) {
        const auto current = uniforms.proj * uniforms.view;
        if (post->age) {
            temporal.previousFromCurrent = post->previous * glm::inverse(current);
            temporal.weight = std::min(.9f, float(post->age) / (post->age+1));
        }
        frame.onSubmitted([state = post, current, generation = post->generation] {
            if (generation != state->generation) return;
            state->previous = current;
            ++state->age;
            state->next ^= 1;
        });
        frame.pipeline(post->resolve);
        frame.descriptorSet(0, post->resolveInputs);
        frame.drawVertices(3);
    }
    Composite settings{{int(view.settings.transform), std::exp2(view.settings.exposure),
                        1.f/view.settings.gamma, 1}, effects.bloom, effects.lensFlare, int(effects.temporalAA)};
    frame.afterPass([self = shared_from_this(), settings, temporal](DrawContext& dc) {
        self->post->finish(dc, self->effects, settings, temporal);
    });
}
