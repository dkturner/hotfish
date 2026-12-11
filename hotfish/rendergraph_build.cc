// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <deque>
#include "rendergraph_build.hpp"
#include <hotfish/tensor.hpp>
#include "debug.hpp"

extern "C" uint8_t  default_frag_spv_data[];
extern "C" unsigned default_frag_spv_size;
extern "C" uint8_t  default_frag_data[];
extern "C" unsigned default_frag_size;
extern "C" uint8_t  default_vert_spv_data[];
extern "C" unsigned default_vert_spv_size;
extern "C" uint8_t  checker_png_data[];
extern "C" unsigned checker_png_size;

static std::vector<hotfish::shader::VertexInput> defaultVertexInputs = {
    {glType<Vec3f>(), "position", 0},
    {glType<Vec3f>(), "normal",   1},
    {glType<Vec2f>(), "texcoord", 2},
};

Shader _compileSceneShader(std::string_view source, const IVulkanDevice& device, size_t textureCount,
                          ShaderType stage) {
    if (device.features.runtimeDescriptorArray && device.features.sampledImageArrayDynamicIndexing)
        return Shader::compile(source, stage);

    auto preamble = source.find('\n') + 1;
    std::string text(source.substr(0, preamble));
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
    text += source.substr(preamble);
    return Shader::compile(text, stage);
}

RenderGraphBuildData::RenderGraphBuildData(Scene* scene) {
    this->scene = scene;
}

struct BuildGeometry {
    static constexpr BakedCommandId nodraw = -1;
    RenderGraphBuildData& build;

    struct BuildState {
        int subpassId;
        Technique* technique;
        Material* material;
        int rig = -1;
        glm::mat4 model{1.0f};
    };

    BuildGeometry(RenderGraphBuildData& build)
        : build(build) {}

    BakedCommandId scan(SceneNode* node) {
        BuildState buildData {};
        return node->accept<BakedCommandId>(*this, buildData);
    }

    BakedCommandId visit(SceneNode* unknown, BuildState& pcs) {
        return nodraw;
    }

    BakedCommandId visit(Container* container, BuildState& pcs) {
        std::vector<BakedCommandId> kids;
        BuildState childState(pcs);
        for (auto it : container->children) {
            auto draw = it->accept<BakedCommandId>(*this, childState);
            if (draw != nodraw) kids.push_back(draw);
        }
        uint32_t start = build.childLists.size();
        build.childLists.insert(build.childLists.end(), kids.begin(), kids.end());
        uint32_t n = build.childLists.size() - start;
        if (n == 0) return nodraw;
        return build.bakeCommand(DrawSharedStateList::BakedState{{start, n}});
    }

    BakedCommandId visit(Parallel* container, BuildState& pcs) {
        std::vector<BakedCommandId> kids;
        for (auto it : container->children) {
            BuildState childState(pcs);
            auto draw = it->accept<BakedCommandId>(*this, childState);
            if (draw != nodraw) kids.push_back(draw);
        }
        uint32_t start = build.childLists.size();
        build.childLists.insert(build.childLists.end(), kids.begin(), kids.end());
        uint32_t n = build.childLists.size() - start;
        if (n == 0) return nodraw;
        return build.bakeCommand(DrawList::BakedState{{start, n}});
    }

    BakedCommandId visit(Apply* container, BuildState& pcs) {
        if (container->children.size() == 0) return nodraw;
        std::vector<BakedCommandId> stateKids;
        BuildState applied(pcs);
        if (container->skin()) {
            applied.rig = build.rigs.size();
            build.rigs.push_back({container->skin(), {}});
        }
        for (auto it : container->state()) {
            auto draw = it->accept<BakedCommandId>(*this, applied);
            if (draw != nodraw) stateKids.push_back(draw);
        }
        std::vector<BakedCommandId> actionKids;
        for (auto it : container->actions()) {
            BuildState childState(applied);
            auto draw = it->accept<BakedCommandId>(*this, childState);
            if (draw != nodraw) actionKids.push_back(draw);
        }
        if (!actionKids.empty()) {
            const auto actionStart = uint32_t(build.childLists.size());
            build.childLists.insert(build.childLists.end(), actionKids.begin(), actionKids.end());
            stateKids.push_back(build.bakeCommand(DrawList::BakedState{{actionStart, uint32_t(actionKids.size())}}));
        }
        if (stateKids.empty())
            return nodraw;
        const auto stateStart = uint32_t(build.childLists.size());
        build.childLists.insert(build.childLists.end(), stateKids.begin(), stateKids.end());
        return build.bakeCommand(DrawSharedStateList::BakedState{{stateStart, uint32_t(stateKids.size())}});
    }

    BakedCommandId visit(Transform* transform, BuildState& pcs) {
        const auto local = transform->get<glm::mat4>();
        pcs.model *= local;
        return build.bakeCommand(DrawTransform::BakedState{local});
    }

    BakedCommandId visit(Texture* texture, BuildState& pcs) {
        return nodraw;
    }

    BakedCommandId visit(Material* material, BuildState& pcs) {
        int materialIndex = build.materialIndex(material);
        pcs.subpassId = build.subpassId(material->technique());
        pcs.material = material;
        pcs.technique = material->technique();
        return build.bakeCommand(DrawSetMaterialIndex::BakedState{
            uint32_t(pcs.subpassId), uint32_t(materialIndex)});
    }

    BakedCommandId visit(Mesh* mesh, BuildState& pcs) {
        hf_dbg("rendergraph", "Constructing render data for mesh '{0}'", mesh->name);
        auto draw = DrawMesh::BakedState {};
        auto& vins = pcs.technique ? pcs.technique->vertexInputs : defaultVertexInputs;
        const bool strictInputs = pcs.technique && pcs.technique->requiresVertexInputs();
        if (pcs.technique == nullptr)
            build.materialArray(nullptr);
        // auto& vertexBindings = pcs.layout->vertexBindings;
        int maxLoc = -1;
        for (auto& vi : vins) maxLoc = std::max(maxLoc, vi.location);
        std::vector<build_buffer_id> vertexBuffers;
        auto& namedBuffers = build.vabufs[mesh];
        auto* skinned = pcs.rig < 0 ? nullptr : &build.rigs[pcs.rig].primitives.emplace_back(
            RenderGraphBuildData::SkinPrimitive{mesh});
        constexpr std::array<std::string_view, 3> attributes{"position", "normal", "tangent"};
        constexpr auto missing = static_cast<build_buffer_id>(-1);
        vertexBuffers.resize(maxLoc + 1, strictInputs ? missing : 0);
        int boundCount = 0;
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
            int arrayDim = 1;
            for (auto d : vi->type.arrayDims) arrayDim *= d;
            if (arrayOffset >= arrayDim) {
                hf_dbg("rendergraph", "\033[91mVertex '{0}' exceeds input array dimension {1}\033[0m", vb.name, arrayDim);
                continue;
            }
            ++boundCount;
            auto dt = dtype(vi->type);
            if (strictInputs && (vb.type.type != dt.type || vb.type.nelems != dt.nelems))
                throw std::invalid_argument("mesh vertex attribute has the wrong type for this technique: " + name);
            if (arrayDim > 1) {
                // single buffer but we have to interlace the data from multiple
                // vertex data entries
                throw std::logic_error("vertex attribute data interlacing not implemented");
            } else {
                auto attribute = std::ranges::find(attributes, name);
                if (skinned && attribute != attributes.end()) {
                    auto output = build.addSkinBuffer(mesh->getVertexStream(vb.name));
                    skinned->outputs[attribute - attributes.begin()] = output;
                    vertexBuffers[vi->location] = output;
                } else {
                    vertexBuffers[vi->location] = build.addBuffer(BufferUsageFlag::Vertices, mesh->getVertexStream(vb.name));
                }
                namedBuffers.push_back({vb.name, vertexBuffers[vi->location], vb.type, dt});
            }
        }
        if (strictInputs) {
            for (const auto& input : vins)
                if (vertexBuffers[input.location] == missing)
                    throw std::invalid_argument("mesh is missing required vertex attribute: " + input.name);
        }
        if (boundCount < vins.size())
            hf_dbg("rendergraph", "\033[91mVertex data matched {0}/{1} vertex inputs\033[0m", boundCount, vins.size());
        if (mesh->indexCount() == 0)
            throw std::runtime_error("not implemented - unindexed meshes");
        draw.vertexBuffers = build.bakeDataArray(vertexBuffers);
        draw.indexDType = mesh->indexType();
        draw.topology = mesh->topology();
        draw.indexCount = mesh->indexCount();
        draw.indexBuffer = build.addBuffer(BufferUsageFlag::Indices, mesh->getIndexStream());
        return build.bakeCommand(draw);
    }

    BakedCommandId visit(Horizon* horz, BuildState& pcs) {
        auto mat = horz->material();
        if (mat == nullptr) return nodraw;
        int mi = build.materialIndex(mat);
        int subpassId = build.subpassId(mat->technique());
        return build.bakeCommand(DrawHorizon::BakedState{subpassId});
    }

    BakedCommandId visit(Light* light, BuildState& pcs) {
        build.lights.emplace_back(*light, pcs.model);
        return nodraw;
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

    void buildRenderPasses(RenderResources* g, RenderPass* attachToPass, Subpass* targetSubpass) {
        if (attachToPass)
            g->outputPass.renderPass = attachToPass;
        else
            g->outputPass.renderPass = g->rg->addRenderPass(MSAA_4X);
        hf_dbg("rendergraph", "Generating {0} technique subpasses", build.techniques.size());
        // TODO: technique feature dependency sorting, attachments, etc.
        auto renderPass = g->outputPass.renderPass;
        auto* device = dynamic_cast<IVulkanDevice*>(g->rg->ownerDevice());
        for (auto teq : build.techniques) {
            auto& subpass = g->outputPass.subpasses.emplace_back();
            subpass.subpassId = build.teqSubpassIds[teq];
            subpass.subpass = targetSubpass ? targetSubpass : renderPass->addSubpass();
            auto pb = g->rg->addPipeline();
            auto vertex = device ? _fallbackSceneShader(*teq, *device, g->images.size(), ShaderType::vertex)
                                 : std::nullopt;
            auto fragment = device ? _fallbackSceneShader(*teq, *device, g->images.size(), ShaderType::fragment)
                                   : std::nullopt;
            pb->vertexShader(vertex ? *vertex : teq->shader(ShaderType::vertex));
            pb->fragmentShader(fragment ? *fragment : teq->shader(ShaderType::fragment));
            auto dsb = g->rg->addDescriptorSet();
            const auto& ma = build.mas[teq];
            size_t materialsBytes = ma.byteSize();
            subpass.materialsBuffer = g->rg->allocateBuffer(std::max(size_t(16), materialsBytes));
            subpass.materialsBuffer->setData(0, ma.data(), ma.byteSize());
            subpass.materialsBinding = dsb->addData(subpass.materialsBuffer, subpass.materialsBuffer->size(), 0);
            // g->jointsMatrixBinding = dsb->addPerFrameData(
            //     pImpl->build.jointMatrices.size() * sizeof(glm::mat4));
            // g->jointsLutBinding =
            //     dsb->addData(g->rg.get(), pImpl->build.jointLut.data(),
            //                  pImpl->build.jointLut.size());
            // g->jointsIbBinding =
            //     dsb->addData(g->rg.get(), pImpl->build.inverseBinds.data(),
            //                  pImpl->build.inverseBinds.size());
            subpass.descriptorSet = dsb->create();
            for (auto& vi : teq->vertexInputs) {
                auto dt = dtype(vi.type);
                pb->addVertexBinding(vi.location, dt.type, {dt.nelems});
            }
            pb->addDescriptorSet(g->baseDescriptorSet);
            pb->addDescriptorSet(subpass.descriptorSet);
            pb->addPushConstants<DefaultPushConstants>();
            pb->backfaceCull(false);
            subpass.pipeline = pb->attach(subpass.subpass);
            hf_dbg("rendergraph",
                   "Subpass #{0}: {1} material instances, {2} vertex bindings",
                   subpass.subpassId, ma.size(), teq->vertexInputs.size());
        }
    }

    void buildDefaultTechnique(RenderResources* g, Subpass* targetSubpass) {
        hf_dbg("rendergraph", "Generating default technique");
        auto& subpass = g->outputPass.subpasses.emplace_back();
        subpass.subpass = targetSubpass ? targetSubpass : g->outputPass.renderPass->addSubpass();
        auto pb = g->rg->addPipeline();
        pb->vertexShader(Shader(default_vert_spv_data, default_vert_spv_size));
        auto* device = dynamic_cast<IVulkanDevice*>(g->rg->ownerDevice());
        if (device && (!device->features.runtimeDescriptorArray || !device->features.sampledImageArrayDynamicIndexing)) {
            std::string_view source(reinterpret_cast<const char*>(default_frag_data), default_frag_size);
            pb->fragmentShader(_compileSceneShader(source, *device, g->images.size(), ShaderType::fragment));
        } else {
            pb->fragmentShader(Shader(default_frag_spv_data, default_frag_spv_size));
        }

        for (auto& vi : defaultVertexInputs) {
            auto dt = dtype(vi.type);
            pb->addVertexBinding(vi.location, dt.type, {dt.nelems});
        }
        pb->addDescriptorSet(g->baseDescriptorSet);
        auto dsb = g->rg->addDescriptorSet();
        const auto& ma = build.mas[nullptr];
        size_t materialsBytes = ma.byteSize();
        subpass.materialsBuffer = g->rg->allocateBuffer(materialsBytes);
        subpass.materialsBuffer->setData(0, ma.data(), ma.byteSize());
        subpass.materialsBinding = dsb->addData(subpass.materialsBuffer, ma.byteSize(), 0);
        subpass.descriptorSet = dsb->create();
        pb->addDescriptorSet(subpass.descriptorSet);
        pb->addPushConstants<DefaultPushConstants>();
        pb->backfaceCull(false);
        subpass.pipeline = pb->attach(subpass.subpass);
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

    void buildBaseDescriptorSet(RenderResources* g) {
        auto dsb = g->rg->addDescriptorSet();
        g->uniformBinding = dsb->addUniform<Uniforms>();
        g->lights = build.lights;
        g->packedLights.resize(g->lights.size());
        if (!g->lights.empty())
            g->lightFrameTimes.resize(g->rg->ownerDevice()->frameSlotCount());
        g->lightsBinding = dsb->addPerFrameData(g->lights.size() * sizeof(LightData),
                                               BufferUsageFlag::Storage | BufferUsageFlag::Shared);
        dsb->addTextureArray(g->images);
        g->baseDescriptorSet = dsb->create();
    }

    struct InMemHydrate : public Hydrator {
        RenderGraphBuildData* build;
        const std::vector<BufferRegionRef>& bufs;
        RenderResources* g;
        std::vector<DrawCommandPtr> drawCommands;

        InMemHydrate(RenderGraphBuildData* build,
                     const std::vector<BufferRegionRef>& bufs,
                     RenderResources* g)
            : Hydrator(g), build(build), bufs(bufs), g(g) {
            drawCommands.reserve(build->drawCons.size());
            for (auto& f : build->drawCons) 
                drawCommands.push_back(f(this));
        }

        BufferRegionRef getBufferRef(build_buffer_id id) override {
            return bufs[id];
        }
        std::vector<DrawCommandPtr> getChildList(const BakedIdList& list) override {
            std::vector<DrawCommandPtr> out(list.count);
            for (int i = 0; i < list.count; ++ i) {
                int childIdx = build->childLists[list.offset + i];
                assert(drawCommands[childIdx] && "Null child");
                out[i] = std::move(drawCommands[childIdx]);
            }
            return out;
        }
        const char* getStructData(const BakedStructList& list) override {
            return build->drawBakes.data() + list.offset;
        }
    };

    void buildDrawables(RenderResources* g, const std::vector<BufferRegionRef>& bufs) {
        auto h = InMemHydrate(&build, bufs, g);
        for (auto d : build.drawables) {
            auto drawable = std::make_unique<DrawableImpl>();
            drawable->commands = std::move(h.drawCommands[d]);
            drawable->rr = g;
            g->drawables.insert_or_assign(d, drawable.get());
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

    std::unique_ptr<RenderGraph> createRenderGraph(
        ResourceGroup* parentResourceGroup, RenderPass* renderPass, Subpass* targetSubpass = nullptr) {
        auto rgImpl = std::make_unique<RenderGraph::impl>(parentResourceGroup);
        auto g = &rgImpl->resources;
        g->images.push_back(
            g->rg->loadImage((char*)checker_png_data, checker_png_size));
        for (const auto& img : build.images) {
            if (img.srgb) {
                g->images.push_back(g->rg->loadImage(img.data, img.size));
            } else {
                const ImageReader decoded(img.data, img.size);
                const ImageDescriptor info{ImageFormat::RGBA32, uint32_t(decoded.width), uint32_t(decoded.height),
                                           1, 1, 1, false};
                g->images.push_back(g->rg->loadImage(info, decoded.pixels));
            }
        }
        buildBaseDescriptorSet(g);
        buildRenderPasses(g, renderPass, targetSubpass);
        if (build.requireDefaultTechnique)
            buildDefaultTechnique(g, targetSubpass);
        auto bufs = buildBuffers(g);
        g->rigRanges = build.rigRanges;
        for (const auto& rig : build.rigs)
            g->rigStore.push_back(createRig(*g, rig, bufs));
        buildDrawables(g, bufs);
        buildAnimations(g, bufs);
        return std::unique_ptr<RenderGraph>(new RenderGraph(std::move(rgImpl)));
    }
};

HOTFISH_PUBLIC RenderGraphBuilder::RenderGraphBuilder(Scene* scene)
    : pImpl(std::make_unique<impl>(scene)) {
}

HOTFISH_PUBLIC RenderGraphBuilder::~RenderGraphBuilder() {}

HOTFISH_PUBLIC drawable_id RenderGraphBuilder::addDrawable(SceneNode* node) {
    auto& build = pImpl->build;
    const auto firstRig = build.rigs.size();
    auto id = BuildGeometry(build).scan(node);
    if (id == BuildGeometry::nodraw) {
        id = build.drawCons.size();
        build.drawCons.emplace_back([](Hydrator*) -> DrawCommandPtr { return {}; });
    }
    build.drawables.push_back(id);
    build.rigRanges.emplace(id, std::pair{firstRig, build.rigs.size() - firstRig});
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
    const auto& indices = vertexBufferIndices(pImpl->build, mesh);
    auto found = std::find_if(indices.rbegin(), indices.rend(),
        [attribute](const auto& candidate) { return candidate.name == attribute; });
    if (found == indices.rend())
        throw std::out_of_range("vertex attribute not found");
    auto bufidx = found->buffer;
    if (pImpl->build.buffers[bufidx].external.buffer)
        throw std::invalid_argument("external vertex buffers are updated by their caller");
    if (pImpl->build.bufgroups[pImpl->build.buffers[bufidx].group].usage.has(BufferUsageFlag::Storage))
        throw std::invalid_argument("a skinned vertex attribute is updated by its rig");
    auto id = pImpl->build.nextanimid++;
    pImpl->build.bufanims.emplace_back(id, bufidx, async);
    auto model = async ? BufferUpdateModel::Async : BufferUpdateModel::FrameSync;
    pImpl->build.buffers[bufidx].group = pImpl->build.getBufGroup(model, BufferUsageFlag::Vertices);
    return id;
}

void RenderGraphBuilder::bindVertexBuffer(Mesh* mesh, std::string_view attribute, BufferRegion region) {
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
            throw std::invalid_argument("a skinned vertex attribute is updated by its rig");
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
    return pImpl->createRenderGraph(parentResourceGroup, renderPass);
}

HOTFISH_PUBLIC std::unique_ptr<RenderGraph> RenderGraphBuilder::create(
    ResourceGroup* parentResourceGroup, Subpass& subpass) {
    return pImpl->createRenderGraph(parentResourceGroup, subpass.renderPass(), &subpass);
}
