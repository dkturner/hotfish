#include <deque>
#include "rendergraph_build.hpp"

static const PbrMaterial defaultMaterial {
    .baseColor { 0.5765, 0.3804, 0.1059, 1.0},
    .diffuse { 0.4, 0.4, 0.4, 1.0 },
    .specular { 1.0f, 1.0f, 1.0f },
    .roughness = 0.4f,
    .emissive { 0, 0, 0 },
    .glossiness = 0.2f,
    .metallic = 0.2f,
};

static ShaderLayout defaultShaderLayout = {
    .vertexBindings { VERTEX_POSITION, VERTEX_NORMAL, VERTEX_TEXCOORD_0, VERTEX_JOINTS_0, VERTEX_WEIGHTS_0 },
    .vertexTypes { DType::float32, DType::float32, DType::float32, DType::uint8, DType::float32 },
    .vertexElementCounts {   3,             3,               2,             4,              4 },
};

extern "C" uint8_t  default_frag_spv_data[];
extern "C" unsigned default_frag_spv_size;
extern "C" uint8_t  default_vert_spv_data[];
extern "C" unsigned default_vert_spv_size;
extern "C" uint8_t  checker_png_data[];
extern "C" unsigned checker_png_size;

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
        ShaderLayout* layout;
        Material* material;
    };

    BuildGeometry(RenderGraphBuildData& build, DrawableBuildData& drawable)
        : build(build), drawable(drawable) {}

    void scan(SceneNode* node) {
        BuildState buildData{.layout = &defaultShaderLayout};
        drawable.transparentsStart = build.transparents.size();
        drawable.drawCommands = node->accept<DrawCommandPtr>(*this, buildData);
        drawable.transparentsCount =
            build.transparents.size() - drawable.transparentsCount;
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
        pcs.material = material;
        return std::make_unique<DrawSetMaterialIndex>(materialIndex);
    }

    DrawCommandPtr visit(Mesh* mesh, BuildState& pcs) {
        auto draw = std::make_unique<DrawMeshPlaceholder>();
        bool isTransparent =
            false; // TODO: transparency from technique features
            // pcs.material != nullptr &&
            // pcs.material->get<TransmissiveMaterial>() != nullptr;
        if (isTransparent) {
            auto bboxMin = glm::vec4(mesh->bbox[0][0], mesh->bbox[0][1],
                                     mesh->bbox[0][2], 1);
            auto bboxMax = glm::vec4(mesh->bbox[1][0], mesh->bbox[1][1],
                                     mesh->bbox[1][2], 1);
            int index = build.setTransparency(draw.get(), bboxMin, bboxMax);
            draw->transparent = TransparentObject{
                .index = index, .bboxMin = bboxMin, .bboxMax = bboxMax};
        }
        auto& vertexBindings = pcs.layout->vertexBindings;
        draw->vertexBuffers = std::vector<BufferRegion>(vertexBindings.size());
        draw->vertexBufferIndices = std::vector<int>(vertexBindings.size());
        for (auto vb : mesh->vertexBindings) {
            for (auto va : vb.attributes) {
                int binding = indexOf(vertexBindings, va.name);
                if (binding >= 0) {
                    int buf;
                    DType shaderType = pcs.layout->vertexTypes[binding];
                    int shaderDim = pcs.layout->vertexElementCounts[binding];
                    int shaderStride = shaderDim * dtype_size(shaderType);
                    if (vb.stride != shaderStride ||
                        va.attribute.dtype != shaderType ||
                        va.attribute.elementCount != shaderDim) {
                        buf = build.bufferIndex(
                            vb.resource,
                            vb.byteOffset + va.attribute.byteOffset, vb.stride,
                            vb.byteLength, va.attribute.dtype,
                            va.attribute.elementCount, shaderType, shaderDim);
                        draw->vertexBuffers[binding] = {
                            .buffer = nullptr,
                            .byteOffset = 0,
                            .byteSize =
                                (vb.byteLength / vb.stride) * shaderStride,
                        };
                    } else {
                        buf = build.bufferIndex(vb.resource);
                        draw->vertexBuffers[binding] = {
                            .buffer = nullptr,
                            .byteOffset =
                                vb.byteOffset + va.attribute.byteOffset,
                            .byteSize = vb.byteLength,
                        };
                    }
                    draw->vertexBufferIndices[binding] = buf;
                }
            }
        }
        if (mesh->indexBinding.indexCount == 0)
            throw std::runtime_error("not implemented - unindexed meshes");
        draw->indexDType = mesh->indexBinding.dtype;
        draw->topology = mesh->topology;
        draw->indexCount = mesh->indexBinding.indexCount;
        draw->indexBufferIndex = build.bufferIndex(mesh->indexBinding.resource);
        draw->indexBuffer = {
            .buffer = nullptr,
            .byteOffset = mesh->indexBinding.byteOffset,
            .byteSize = draw->indexCount * dtype_size(draw->indexDType)};
        return std::move(draw);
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
};

HOTFISH_PUBLIC RenderGraphBuilder::RenderGraphBuilder(Scene* scene)
    : pImpl(std::make_unique<impl>(scene)) {
    for (auto horizon : scene->nodesOfType<Horizon>()) {
        pImpl->build.horizons.emplace_back(
            HorizonUniforms{
                .floorAltitude = horizon->floorAltitude,
                .fog = horizon->fog,
                .humidity = horizon->humidity,
                .timeOfDay = horizon->timeOfDay,
                .scale = horizon->scale,
                .floorPattern = horizon->floorPattern,
        });
    }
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
        std::make_unique<RenderGraph::impl>(parentResourceGroup, renderPass);
    auto g = &rgImpl->resources;
    for (auto img : pImpl->build.images)
        g->images.push_back(g->rg->loadImage(img.data, img.size));
    if (g->images.size() == 0)
        g->images.push_back(
            g->rg->loadImage((char*)checker_png_data, checker_png_size));
    // TODO: techniques and subpasses
    if (pImpl->build.mas.size() != 1)
        throw std::logic_error("not implemented - only supporting one pass");
    const auto& ma = pImpl->build.mas.begin()->second;
    size_t materialsBytes = ma.byteSize();
    g->materialsBuffer = g->rg->allocateBuffer(materialsBytes);
    g->materialsBuffer->setData(ma.data(), ma.byteSize(), 0);
    auto dsb = g->rg->addDescriptorSet();
    g->uniformBinding = dsb->addUniform<Uniforms>();
    dsb->addTextureArray(g->images);
    g->materialsBinding = dsb->addUniform(g->materialsBuffer);
    g->jointsMatrixBinding = dsb->addPerFrameData(
        pImpl->build.jointMatrices.size() * sizeof(glm::mat4));
    g->jointsLutBinding =
        dsb->addData(g->rg.get(), pImpl->build.jointLut.data(),
                     pImpl->build.jointLut.size());
    g->jointsIbBinding =
        dsb->addData(g->rg.get(), pImpl->build.inverseBinds.data(),
                     pImpl->build.inverseBinds.size());
    g->baseDescriptorSet = dsb->create();
    g->geometrySubpass = g->renderPass->addSubpass();
    auto pb = g->rg->addPipeline();
    pb->vertexShader(Shader(default_vert_spv_data, default_vert_spv_size));
    pb->fragmentShader(Shader(default_frag_spv_data, default_frag_spv_size));
    pb->addVertexBinding(0, DType::float32, {3});
    pb->addVertexBinding(1, DType::float32, {3});
    pb->addVertexBinding(2, DType::float32, {2});
    pb->addVertexBinding(3, DType::uint8, {4});
    pb->addVertexBinding(4, DType::float32, {4});
    pb->addDescriptorSet(g->baseDescriptorSet);
    pb->addPushConstants<DefaultPushConstants>();
    pb->backfaceCull(false);
    g->defaultPipeline = pb->attach(g->geometrySubpass);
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
    if (pImpl->build.horizons.size() > 0) {
        g->horizonUniforms = pImpl->build.horizons;
        g->buildHorizonPipeline();
    }
    if (pImpl->build.transparents.size() > 0)
        g->addTransparentPasses(pImpl->build.transparents.size());
    for (auto& d : pImpl->drawables) {
        d.compile(bufs);
        auto drawable = new Drawable();
        drawable->pImpl->commands = std::move(d.drawCommands);
        drawable->pImpl->rr = g;
        drawable->pImpl->rigRoots = d.rigRoots;
        drawable->pImpl->initBones();
        g->drawables.emplace_back(drawable);
    }
    std::unique_ptr<RenderGraph> result;
    result.reset(new RenderGraph(std::move(rgImpl)));
    return std::move(result);
}
