#include <deque>
#include "rendergraph_build.hpp"
#include "debug.hpp"

extern "C" uint8_t  default_frag_spv_data[];
extern "C" unsigned default_frag_spv_size;
extern "C" uint8_t  default_vert_spv_data[];
extern "C" unsigned default_vert_spv_size;
extern "C" uint8_t  checker_png_data[];
extern "C" unsigned checker_png_size;

static std::vector<hotfish::shader::VertexInput> defaultVertexInputs = {
    {glType<Vec3f>(), "position", 0},
    {glType<Vec3f>(), "normal",   1},
    {glType<Vec2f>(), "texcoord", 2},
};

RenderGraphBuildData::RenderGraphBuildData(Scene* scene) {
    this->scene = scene;
}

struct BuildJoints {
    RenderGraphBuildData& build;
    DrawableBuildData& drawable;
    std::deque<SceneNode*> stack;

    BuildJoints(RenderGraphBuildData& build, DrawableBuildData& drawable)
        : build(build), drawable(drawable) {}

    void scan(SceneNode* node) {
        auto skins = node->find<Skin>();
        for (auto skin : skins) build.skinLutIndex(skin);
        RigNode* parent = nullptr;
        glm::mat4 xf(1);
        node->accept<RigNode*>(*this, xf, parent);
    }

    RigNode* current(SceneNode* self, const glm::mat4& transform, RigNode* parent) {
        auto it = build.jointIndices.find(self);
        if (it == build.jointIndices.end()) return parent;
        RigNode cur{.parent = parent,
                    .jointMatrixIndex = it->second,
                    .MinvMjoint = transform,
                    .animation = glm::mat4(1)};
        std::string name = self->name;
        if (name.length() == 0) {
            for (auto s : stack) {
                if (s->name.length() > 0) {
                    name = s->name;
                    break;
                }
            }
        }
        // if (parent == nullptr)
        //     std::cout << "root: " << name << " " << it->second << std::endl;
        // else
        //     std::cout << name << " " << it->second << " child of " << parent->jointMatrixIndex << std::endl;
        build.jointNames[name] = it->second;
        if (parent != nullptr)
            cur.MinvMjoint =
                glm::inverse(build.jointMatrices[parent->jointMatrixIndex]) *
                transform;
        build.jointMatrices[it->second] = transform;
        RigNode* node;
        if (parent == nullptr) {
            node = &drawable.rigRoots.emplace_back(std::move(cur));
        } else {
            node = &parent->children.emplace_back(std::move(cur));
            build.jointParents[node->jointMatrixIndex] = parent->jointMatrixIndex;
        }
        return node;
    }

    RigNode* visit(SceneNode* node, glm::mat4& transform, RigNode* parent) {
        return current(node, transform, parent);
    }
    RigNode* visit(Skin* skin, glm::mat4& transform, RigNode* parent) { return nullptr; }
    RigNode* visit(Container* container, glm::mat4& transform, RigNode* parent) {
        stack.push_front(container);
        auto cur = current(container, transform, parent);
        glm::mat4 xf = transform;
        for (auto child : container->children) cur = child->accept<RigNode*>(*this, xf, cur);
        stack.pop_front();
        return cur;
    }
    RigNode* visit(Parallel* container, glm::mat4& transform, RigNode* parent) {
        stack.push_front(container);
        auto cur = current(container, transform, parent);
        for (auto child : container->children) {
            glm::mat4 xf = transform;
            child->accept<RigNode*>(*this, xf, cur);
        }
        stack.pop_front();
        return cur;
    }
    RigNode* visit(Apply* container, glm::mat4& transform, RigNode* parent) {
        stack.push_front(container);
        auto cur = current(container, transform, parent);
        glm::mat4 xf = transform;
        for (auto child : container->state()) cur = child->accept<RigNode*>(*this, xf, cur);
        for (auto child : container->actions()) {
            glm::mat4 childCopy = xf;
            child->accept(*this, childCopy, cur);
        }
        stack.pop_front();
        return cur;
    }
    RigNode* visit(Transform* xf, glm::mat4& transform, RigNode* parent) {
        transform = transform * xf->get<glm::mat4>();
        return current(xf, transform, parent);
    }
};

struct BuildGeometry {
    RenderGraphBuildData& build;
    DrawableBuildData& drawable;

    struct BuildState {
        int subpassId;
        Technique* technique;
        Material* material;
        bool requireDefaultTechnique;
    };

    BuildGeometry(RenderGraphBuildData& build, DrawableBuildData& drawable)
        : build(build), drawable(drawable) {}

    void scan(SceneNode* node) {
        BuildState buildData {};
        drawable.drawCommands = node->accept<DrawCommandPtr>(*this, buildData);
        if (buildData.requireDefaultTechnique)
            build.requireDefaultTechnique = true;
    }

    DrawCommandPtr visit(SceneNode* unknown, BuildState& pcs) {
        return nullptr;
    }

    DrawCommandPtr visit(Container* container, BuildState& pcs) {
        auto drawlist = std::make_unique<DrawSharedStateList>();
        BuildState childState(pcs);
        for (auto it : container->children) {
            auto draw = it->accept<DrawCommandPtr>(*this, childState);
            if (draw != nullptr) drawlist->add(std::move(draw));
        }
        if (drawlist->size() == 0) return nullptr;
        return std::move(drawlist);
    }

    DrawCommandPtr visit(Parallel* container, BuildState& pcs) {
        auto drawlist = std::make_unique<DrawList>();
        for (auto it : container->children) {
            BuildState childState(pcs);
            auto draw = it->accept<DrawCommandPtr>(*this, childState);
            if (draw != nullptr) drawlist->add(std::move(draw));
        }
        if (drawlist->size() == 0) return nullptr;
        return std::move(drawlist);
    }

    DrawCommandPtr visit(Apply* container, BuildState& pcs) {
        auto statelist = std::make_unique<DrawSharedStateList>();
        auto drawlist = std::make_unique<DrawList>();
        BuildState applied(pcs);
        for (auto it : container->state()) {
            DrawCommandPtr state = it->accept<DrawCommandPtr>(*this, applied);
            if (state != nullptr) statelist->add(std::move(state));
        }
        for (auto it : container->actions()) {
            BuildState child(applied);
            DrawCommandPtr draw = it->accept<DrawCommandPtr>(*this, child);
            if (draw != nullptr) drawlist->add(std::move(draw));
        }
        if (statelist->size() == 0 && drawlist->size() == 0) return nullptr;
        if (statelist->size() == 0) return std::move(drawlist);
        if (drawlist->size() == 0) return std::move(statelist);
        statelist->add(std::move(drawlist));
        return std::move(statelist);
    }

    DrawCommandPtr visit(Skin* skin, BuildState& pcs) {
        int jointTableIndex = build.skinJointListBegin[skin];
        return std::make_unique<DrawSetSkin>(jointTableIndex);
    }

    DrawCommandPtr visit(Transform* transform, BuildState& pcs) {
        return std::make_unique<DrawTransform>(transform);
    }

    DrawCommandPtr visit(Texture* texture, BuildState& pcs) {
        int textureIndex = build.textureIndex(texture);
        return std::make_unique<DrawSetTextureIndex>(textureIndex);
    }

    DrawCommandPtr visit(Material* material, BuildState& pcs) {
        int materialIndex = build.materialIndex(material);
        pcs.subpassId = build.subpassId(material->technique());
        pcs.material = material;
        pcs.technique = material->technique();
        return std::make_unique<DrawSetMaterialIndex>(pcs.subpassId, materialIndex);
    }

    DrawCommandPtr visit(Mesh* mesh, BuildState& pcs) {
        hf_dbg("rendergraph", "Constructing render data for mesh '{0}'", mesh->name);
        auto draw = std::make_unique<DrawMeshPlaceholder>();
        auto& vins = pcs.technique ? pcs.technique->vertexInputs : defaultVertexInputs;
        if (pcs.technique == nullptr) pcs.requireDefaultTechnique = true;
        // auto& vertexBindings = pcs.layout->vertexBindings;
        int maxLoc = 0;
        for (auto& vi : vins) maxLoc = std::max(maxLoc, vi.location);
        draw->vertexBuffers.resize(maxLoc + 1);
        draw->vertexBufferIndices.resize(maxLoc + 1);
        int boundCount = 0;
        for (auto& vb : mesh->vertexData) {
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
            int buf = 0;
            if (arrayDim > 1) {
                throw std::logic_error("not implemented");
                // single buffer but we have to interlace the data from multiple vertex data entries
            } else if (vb.stride != dtype_size(dt) || vb.type.type != dt.type || vb.type.nelems != dt.nelems) {
                buf = build.bufferIndex(
                    vb.resource, vb.byteOffset,
                    vb.stride, vb.stride * vb.count, vb.type.type,
                    vb.type.nelems, dt.type, dt.nelems);
                draw->vertexBuffers[vi->location] = {nullptr, 0, vb.count * dtype_size(dt)};
            } else {
                buf = build.bufferIndex(vb.resource);
                draw->vertexBuffers[vi->location] = {nullptr, vb.byteOffset, vb.count * vb.stride};
            }
            draw->vertexBufferIndices[vi->location] = buf;
        }
        if (boundCount < vins.size())
            hf_dbg("rendergraph", "\033[91mVertex data matched {0}/{1} vertex inputs\033[0m", boundCount, vins.size());
        if (mesh->indexData.count == 0)
            throw std::runtime_error("not implemented - unindexed meshes");
        draw->indexDType = mesh->indexData.dtype;
        draw->topology = mesh->topology;
        draw->indexCount = mesh->indexData.count;
        draw->indexBufferIndex = build.bufferIndex(mesh->indexData.resource);
        draw->indexBuffer = {
            .buffer = nullptr,
            .byteOffset = mesh->indexData.byteOffset,
            .byteSize = draw->indexCount * dtype_size(draw->indexDType)};
        return std::move(draw);
    }

    DrawCommandPtr visit(Horizon* horz, BuildState& pcs) {
        auto mat = horz->material();
        if (mat == nullptr) return nullptr;
        int mi = build.materialIndex(mat);
        int subpassId = build.subpassId(mat->technique());
        return std::make_unique<DrawHorizon>(subpassId);
    }
};

DrawableBuildData::ReplacementData DrawableBuildData::compile(DrawCommand* cmd, std::vector<Buffer*>& bufs) {
    auto sslist = dynamic_cast<DrawSharedStateList*>(cmd);
    if (sslist != nullptr) return compileList(sslist, bufs);
    auto nslist = dynamic_cast<DrawList*>(cmd);
    if (nslist != nullptr) return compileList(nslist, bufs);
    auto meshph = dynamic_cast<DrawMeshPlaceholder*>(cmd);
    if (meshph != nullptr) return compileMesh(meshph, bufs);
    auto jxf = dynamic_cast<DrawJointTransform*>(cmd);
    if (jxf != nullptr) return compileJointTransform(jxf, bufs);
    return ReplacementData{};
}

template <typename List>
DrawableBuildData::ReplacementData DrawableBuildData::compileList(List* list, std::vector<Buffer*>& bufs) {
    ReplacementData selfRp{};
    for (auto it = list->children.begin(); it != list->children.end(); ++it) {
        auto rd = compile(it->get(), bufs);
        if (rd.replacement) *it = std::move(rd.replacement);
        selfRp.anyGeometry = selfRp.anyGeometry || rd.anyGeometry;
    }
    // TODO: combine transforms (small optimisation)
    return selfRp;
}

DrawableBuildData::ReplacementData DrawableBuildData::compileJointTransform(
    DrawJointTransform* xf, std::vector<Buffer*>& bufs) {
    auto childRp = compile(xf->next.get(), bufs);
    if (childRp.replacement) xf->next = std::move(childRp.replacement);
    return ReplacementData{.anyGeometry = childRp.anyGeometry};
}

DrawableBuildData::ReplacementData DrawableBuildData::compileMesh(
    DrawMeshPlaceholder* mesh, std::vector<Buffer*>& bufs) {
    return DrawableBuildData::ReplacementData{
        .replacement = std::make_unique<DrawMesh>(mesh, bufs),
        .anyGeometry = true};
}

struct RenderGraphBuilder::impl {
    RenderGraphBuildData build;
    std::vector<DrawableBuildData> drawables;

    impl(Scene* scene) : build(scene) {}

    void buildRenderPasses(RenderResources* g, RenderPass* attachToPass) {
        if (attachToPass)
            g->outputPass.renderPass = attachToPass;
        else
            g->outputPass.renderPass = g->rg->addRenderPass(MSAA_4X);
        hf_dbg("rendergraph", "Generating {0} technique subpasses", build.techniques.size());
        // TODO: technique feature dependency sorting, attachments, etc.
        auto renderPass = g->outputPass.renderPass;
        for (auto teq : build.techniques) {
            auto& subpass = g->outputPass.subpasses.emplace_back();
            subpass.subpassId = build.teqSubpassIds[teq];
            subpass.subpass = renderPass->addSubpass();
            auto pb = g->rg->addPipeline();
            pb->vertexShader(teq->shader(ShaderType::vertex));
            pb->fragmentShader(teq->shader(ShaderType::fragment));
            auto dsb = g->rg->addDescriptorSet();
            const auto& ma = build.mas[teq];
            size_t materialsBytes = ma.byteSize();
            subpass.materialsBuffer = g->rg->allocateBuffer(std::max(size_t(16), materialsBytes));
            subpass.materialsBuffer->setData(ma.data(), ma.byteSize(), 0);
            subpass.materialsBinding = dsb->addData(subpass.materialsBuffer, ma.byteSize(), 0);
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

    void buildDefaultTechnique(RenderResources* g) {
        hf_dbg("rendergraph", "Generating default technique");
        auto& subpass = g->outputPass.subpasses.emplace_back();
        subpass.subpass = g->outputPass.renderPass->addSubpass();
        auto pb = g->rg->addPipeline();
        pb->vertexShader(Shader(default_vert_spv_data, default_vert_spv_size));
        pb->fragmentShader(Shader(default_frag_spv_data, default_frag_spv_size));

        for (auto& vi : defaultVertexInputs) {
            auto dt = dtype(vi.type);
            pb->addVertexBinding(vi.location, dt.type, {dt.nelems});
        }
        pb->addDescriptorSet(g->baseDescriptorSet);
        auto dsb = g->rg->addDescriptorSet();
        const auto& ma = build.mas[nullptr];
        size_t materialsBytes = ma.byteSize();
        subpass.materialsBuffer = g->rg->allocateBuffer(materialsBytes);
        subpass.materialsBuffer->setData(ma.data(), ma.byteSize(), 0);
        subpass.materialsBinding = dsb->addData(subpass.materialsBuffer, ma.byteSize(), 0);
        subpass.descriptorSet = dsb->create();
        pb->addDescriptorSet(subpass.descriptorSet);
        pb->addPushConstants<DefaultPushConstants>();
        pb->backfaceCull(false);
        subpass.pipeline = pb->attach(subpass.subpass);
    }
};

HOTFISH_PUBLIC RenderGraphBuilder::RenderGraphBuilder(Scene* scene)
    : pImpl(std::make_unique<impl>(scene)) {
}

HOTFISH_PUBLIC RenderGraphBuilder::~RenderGraphBuilder() {}

HOTFISH_PUBLIC drawable_id RenderGraphBuilder::addDrawable(SceneNode* node) {
    DrawableBuildData drawable{};
    BuildJoints(pImpl->build, drawable).scan(node);
    BuildGeometry(pImpl->build, drawable).scan(node);
    int index = pImpl->drawables.size();
    pImpl->drawables.emplace_back(std::move(drawable));
    return index;
}

HOTFISH_PUBLIC std::vector<joint_id> RenderGraphBuilder::rootJoints(drawable_id drawable) {
    std::vector<joint_id> result;
    for (auto& rn : pImpl->drawables[drawable].rigRoots)
        result.push_back(rn.jointMatrixIndex);
    return std::move(result);
}

HOTFISH_PUBLIC std::vector<joint_id> RenderGraphBuilder::childJoints(joint_id parentId) {
    std::vector<joint_id> result;
    for (int i = 0; i < pImpl->build.jointParents.size(); ++ i) {
        if (pImpl->build.jointParents[i] == parentId)
            result.push_back(i);
    }
    return std::move(result);
}

HOTFISH_PUBLIC void RenderGraphBuilder::jointTransform(joint_id joint, float m[4][4]) {
    auto& t = pImpl->build.jointMatrices[joint];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            m[i][j] = t[i][j];
}

HOTFISH_PUBLIC std::string RenderGraphBuilder::jointName(joint_id joint) {
    for (auto kv : pImpl->build.jointNames) {
        if (kv.second == joint)
            return kv.first;
    }
    return std::string();
}

HOTFISH_PUBLIC std::map<std::string, joint_id> RenderGraphBuilder::jointNames() {
    return pImpl->build.jointNames;
}

HOTFISH_PUBLIC joint_id RenderGraphBuilder::findJoint(SceneNode* node, std::string_view name) {
    auto it = pImpl->build.jointNames.find(name.data());
    if (it == pImpl->build.jointNames.end())
        return invalidJoint;
    return it->second;
}

HOTFISH_PUBLIC std::unique_ptr<RenderGraph> RenderGraphBuilder::create(
    ResourceGroup* parentResourceGroup, RenderPass* renderPass) {
    auto rgImpl =
        std::make_unique<RenderGraph::impl>(parentResourceGroup);
    auto g = &rgImpl->resources;
    g->images.push_back(
        g->rg->loadImage((char*)checker_png_data, checker_png_size));
    for (auto img : pImpl->build.images)
        g->images.push_back(g->rg->loadImage(img.data, img.size));
    auto dsb = g->rg->addDescriptorSet();
    g->uniformBinding = dsb->addUniform<Uniforms>();
    dsb->addData(g->rg.get(), pImpl->build.lights.data(), pImpl->build.lights.size() * sizeof(Light));
    dsb->addTextureArray(g->images);
    g->baseDescriptorSet = dsb->create();
    pImpl->buildRenderPasses(g, renderPass);
    if (pImpl->build.requireDefaultTechnique)
            pImpl->buildDefaultTechnique(g);
    std::vector<Buffer*> bufs;
    for (auto& b : pImpl->build.buffers) {
        if (b.stride == 0)
            bufs.push_back(g->createBuffer(pImpl->build.scene, b.resource));
        else
            bufs.push_back(g->createStridedBuffer(
                pImpl->build.scene, b.resource, b.byteOffset, b.stride,
                b.byteLength, b.sourceDType, b.sourceDim, b.destDType,
                b.destDim));
    }
    for (auto& d : pImpl->drawables) {
        d.compile(bufs);
        auto drawable = new Drawable();
        drawable->pImpl->commands = std::move(d.drawCommands);
        drawable->pImpl->rr = g;
        drawable->pImpl->rigRoots = d.rigRoots;
        drawable->pImpl->initBones();
        g->drawables.emplace_back(drawable);
    }
    // private constructor, so we can't use make_unique
    return std::unique_ptr<RenderGraph>(new RenderGraph(std::move(rgImpl)));
}
