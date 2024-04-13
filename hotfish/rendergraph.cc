#include <functional>
#include <mutex>
#include <utility>

#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/scenegraph.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

extern "C" uint8_t  default_frag_spv_data[];
extern "C" unsigned default_frag_spv_size;
extern "C" uint8_t  default_vert_spv_data[];
extern "C" unsigned default_vert_spv_size;
extern "C" uint8_t  horizon_frag_spv_data[];
extern "C" unsigned horizon_frag_spv_size;
extern "C" uint8_t  horizon_vert_spv_data[];
extern "C" unsigned horizon_vert_spv_size;
extern "C" uint8_t  transparent_frag_spv_data[];
extern "C" unsigned transparent_frag_spv_size;
extern "C" uint8_t  transparent_vert_spv_data[];
extern "C" unsigned transparent_vert_spv_size;
extern "C" uint8_t  interpass_frag_spv_data[];
extern "C" unsigned interpass_frag_spv_size;
extern "C" uint8_t  interpass_vert_spv_data[];
extern "C" unsigned interpass_vert_spv_size;
extern "C" uint8_t  checker_png_data[];
extern "C" unsigned checker_png_size;

namespace hotfish {

/**
 * Uniform structs. LAYOUT MATTERS - don't alter without recalculating alignments.
 */
struct Uniforms {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewInv;
    glm::mat4 projInv;
    float time;
};

struct HorizonUniforms {
    float floorAltitude;
    float fog;
    float humidity;
    float timeOfDay;
};

struct PbrMaterial {
  glm::vec4 baseColor;
  glm::vec4 diffuse;
  glm::vec3 specular;
  float roughness;
  glm::vec3 emissive;
  float glossiness;
  float metallic;
  float normalTextureScale;
  int baseColorTexture;
  int metallicRoughnessTexture;
  int normalTexture;
  int _pad1[3];
};

inline glm::vec4 rgba(const RGBA& clr) {
    return glm::vec4(clr.r, clr.g, clr.b, clr.a);
}

inline glm::vec4 rgba(const RGB& clr, float alpha) {
    return glm::vec4(clr.r, clr.g, clr.b, alpha);
}

inline glm::vec3 rgb(const RGB& clr) {
    return glm::vec3(clr.r, clr.g, clr.b);
}

static const PbrMaterial defaultMaterial {
    .baseColor { 0.5765, 0.3804, 0.1059, 1.0},
    .diffuse { 0.4, 0.4, 0.4, 1.0 },
    .specular { 1.0f, 1.0f, 1.0f },
    .roughness = 0.4f,
    .emissive { 0, 0, 0 },
    .glossiness = 0.2f,
    .metallic = 0.2f,
};

struct DefaultPushConstants {
    glm::mat4 model;
    int textureIndex;
    int materialIndex;
    int jointTableIndex;
    int inverseBindIndex;
    int pad[1];
};

// Helpful coordinate transforms. Note column-major format per GLSL.
// The Python matrix library implementation does things the Vulkan way.
static const glm::mat4 OpenGLToVulkan(1.0f,  0.0f, 0.0f, 0.0f,
                                      0.0f, -1.0f, 0.0f, 0.0f,
                                      0.0f,  0.0f, 1.0f, 0.0f,
                                      0.0f,  0.0f, 0.0f, 1.0f);

template <typename Item, typename Comparator>
inline int indexOf(const std::vector<Item>& vec, const Comparator& value) {
    for (int i = 0; i < vec.size(); ++ i)
        if (vec[i] == value) return i;
    return -1;
}

struct TransparentObject {
    int index;
    glm::vec4 bboxMin;
    glm::vec4 bboxMax;
    Mesh* mesh;
};

struct TransparentObjectPassInfo {
    glm::vec3 bboxProjMin;
    glm::vec3 bboxProjMax;
    bool drawing;
};

struct DrawState {
    DefaultPushConstants pcs;
    PrimitiveTopology topology;
    bool geometryPass;
    bool pcsDirty;
    std::vector<TransparentObjectPassInfo>* topi;
};

struct Drawable::impl {
    DrawState state{
        .pcs{
            .model = glm::mat4(1.0f),
            .textureIndex = -1,
            .materialIndex = 0,
        },
        .topology = TRIANGLE_LIST,
        .geometryPass = true,
        .pcsDirty = true,
    };
    std::function<void(DrawContext*, const DrawState&)> invoke;
};

HOTFISH_PUBLIC Drawable::Drawable() : pImpl(std::make_unique<impl>()) {}
HOTFISH_PUBLIC Drawable::~Drawable() {}

HOTFISH_PUBLIC void Drawable::draw(DrawContext* dc) {
    if (pImpl->invoke != nullptr)
        pImpl->invoke(dc, pImpl->state);
}

HOTFISH_PUBLIC void Drawable::draw(DrawContext* dc, const float transform[16]) {
    if (pImpl->invoke != nullptr) {
        DrawState state(pImpl->state);
        state.pcs.model = glm::make_mat4(transform);
        pImpl->invoke(dc, state);
    }
}

struct ShaderLayout {
    std::vector<std::string_view> vertexBindings;
    std::vector<int> vertexSizes;
};

static ShaderLayout defaultShaderLayout = {
    .vertexBindings { VERTEX_POSITION, VERTEX_NORMAL, VERTEX_TEXCOORD_0 },
    .vertexSizes { sizeof(float)*3, sizeof(float)*3, sizeof(float)*2 },
};

struct BuildState {
    ShaderLayout* layout;
    Material* material;
    std::vector<SceneNode*> dependencies;
};

template <typename Data>
class DrawCache {
    std::mutex lock;
    std::list<Data> cache;

   public:
    bool acquire(Data& result) {
        std::lock_guard guard(lock);
        if (cache.size() == 0)
            return false;
        result = std::move(cache.front());
        cache.pop_front();
        return true;
    }

    void release(Data&& result) {
        std::lock_guard guard(lock);
        cache.emplace_front(std::move(result));
    }
};

struct RenderGraph::impl {
    struct TransparencyPass {
        RenderGraph::impl* graph;
        Subpass* subpass;
        DescriptorSet* descriptorSet;
        binding_t uniformBinding;
        binding_t inputColorBinding;
        Pipeline* pipeline;
        TransparencyPass* m_next;

        TransparencyPass(RenderGraph::impl* graph) : graph(graph) {
            m_next = nullptr;
            build();
        }

        ~TransparencyPass() {
            if (m_next != nullptr)
                delete m_next;
        }

        void build() {
            subpass = graph->renderPass->addSubpass();
            subpass->waitFor(graph->geometrySubpass);
            auto dsb = graph->rg->addDescriptorSet();
            uniformBinding = dsb->addUniform<Uniforms>();
            dsb->addTextureArray(graph->images);
            dsb->addUniform(graph->materialsBuffer);
            inputColorBinding = dsb->addInputAttachment(colorAttachment);
            descriptorSet = dsb->create();
            auto pb = graph->rg->addPipeline();
            pb->vertexShader(
                Shader(transparent_vert_spv_data, transparent_vert_spv_size));
            pb->fragmentShader(
                Shader(transparent_frag_spv_data, transparent_frag_spv_size));
            pb->addVertexBinding(0, DType::float32, {3});
            pb->addVertexBinding(1, DType::float32, {3});
            pb->addVertexBinding(2, DType::float32, {2});
            pb->addDescriptorSet(descriptorSet);
            pb->addPushConstants<DefaultPushConstants>();
            pipeline = pb->attach(subpass);
        }

        void initPipeline(DrawContext* dc) {
            dc->primitiveTopology(TRIANGLE_LIST);
            dc->pipeline(pipeline);
            dc->descriptorSet(0, descriptorSet);
            dc->setUniform(descriptorSet, uniformBinding, graph->uniforms);
        }

        TransparencyPass* next() { return nullptr; }

        void append(TransparencyPass* pass) {
            if (m_next == nullptr) {
                m_next = pass;
                m_next->subpass->waitFor(this->subpass);
            } else
                m_next->append(pass);
        }
    };

    using drawfn_t = std::function<void (DrawState&, DrawContext*)>;
    // build data
    Scene* scene;
    std::unordered_map<Texture*, int> texIndices;
    std::unordered_map<Material*, int> matIndices;
    std::unordered_map<resource_t, Buffer*> buffers;
    std::unordered_map<SceneNode*, int> jointIndices;
    std::vector<uint16_t> jointTable;
    std::vector<Image*> images;
    std::unordered_map<SceneNode*, Drawable*> drawables;
    std::list<TransparentObject> transparents;
    // render data
    std::unique_ptr<ResourceGroup> rg;
    RenderPass* renderPass = nullptr;
    Subpass* geometrySubpass;
    Uniforms uniforms;
    HorizonUniforms horizonUniforms;
    DefaultPushConstants pushConstants;
    Size2D lastWindowSize;
    Pipeline* defaultPipeline;
    DescriptorSet* baseDescriptorSet;
    Pipeline* horizonPipeline = nullptr;
    DescriptorSet* horizonDescriptorSet;
    binding_t uniformBinding;
    binding_t horizonBinding;
    binding_t materialsBinding;
    Buffer* materialsBuffer;
    TransparencyPass* transparencyPasses;
    DrawCache<std::vector<TransparentObjectPassInfo>> topiCache;
    Pipeline* copyPixels;
    DescriptorSet* copyPixelsDs;

    impl(ResourceGroup* rg) : rg(rg->addResourceGroup()) {
        lastWindowSize = {};
        transparencyPasses = nullptr;
    }

    ~impl() {
        for (auto d : drawables)
            delete d.second;
    }

    void buildPipelines(Scene* scene) {
        this->scene = scene;
        if (renderPass == nullptr)
            renderPass = rg->addRenderPass(MSAA_4X);
        buildDescriptorSets();
        buildDefaultPipeline();
        buildHorizonPipeline();
        uniforms.view = glm::lookAt(glm::vec3(0.0f, -40.0f, 25.0f),
                                    glm::vec3(0.0f, 0.0f, 5.0f),
                                    glm::vec3(0.0f, 0.0f, 1.0f));
        uniforms.viewInv = glm::inverse(uniforms.view);
        DefaultPushConstants pcs{
            .model = glm::mat4(1.0f), 
            .textureIndex = -1
        };
    }

    void buildDescriptorSets() {
        auto dsb = rg->addDescriptorSet();
        uniformBinding = dsb->addUniform<Uniforms>();
        buildTextures(scene, dsb.get());
        buildMaterials(scene, dsb.get());
        baseDescriptorSet = dsb->create();
    }

    void buildDefaultPipeline() {
        geometrySubpass = renderPass->addSubpass();
        auto pb = rg->addPipeline();
        pb->vertexShader(Shader(default_vert_spv_data, default_vert_spv_size));
        pb->fragmentShader(
            Shader(default_frag_spv_data, default_frag_spv_size));
        pb->addVertexBinding(0, DType::float32, {3});
        pb->addVertexBinding(1, DType::float32, {3});
        pb->addVertexBinding(2, DType::float32, {2});
        pb->addDescriptorSet(baseDescriptorSet);
        pb->addPushConstants<DefaultPushConstants>();
        defaultPipeline = pb->attach(geometrySubpass);
    }

    void buildHorizonPipeline() {
        Horizon* horizon = nullptr;
        for (auto it : scene->nodesOfType<Horizon>()) {
            if (horizon == nullptr)
                horizon = it;
        }
        if (horizon == nullptr) {
            horizonPipeline = nullptr;
            return; // no need for this pipeline
        }
        horizonUniforms = {
            .floorAltitude = horizon->floorAltitude,
            .fog = horizon->fog,
            .humidity = horizon->humidity,
            .timeOfDay = horizon->timeOfDay
        };
        auto dsb = rg->addDescriptorSet();
        dsb->addUniform<Uniforms>();
        horizonBinding = dsb->addUniform<HorizonUniforms>();
        horizonDescriptorSet = dsb->create();
        auto pb = rg->addPipeline();
        pb->vertexShader(Shader(horizon_vert_spv_data, horizon_vert_spv_size));
        pb->fragmentShader(Shader(horizon_frag_spv_data, horizon_frag_spv_size));
        pb->addDescriptorSet(horizonDescriptorSet);
        horizonPipeline = pb->attach(renderPass);
    }

    void buildTextures(hotfish::Scene* scene, DescriptorSetBuilder* dsb) {
        for (auto node : scene->all) {
            auto tex = dynamic_cast<Texture*>(node);
            if (tex != nullptr) {
                texIndices[tex] = images.size();
                auto view = scene->resources[tex->imageResource];
                images.push_back(
                    rg->loadImage(view.data + tex->offset, tex->size));
            }
        }
        if (images.size() == 0)
            images.push_back(
                rg->loadImage((char*)checker_png_data, checker_png_size));
        dsb->addTextureArray(images);
    }

    int materialTextureIndex(hotfish::Material* material, const char* name) {
        auto tex = material->getTexture(name);
        if (tex == nullptr)
            return -1;
        return texIndices[tex];
    }

    void buildMaterials(hotfish::Scene* scene, DescriptorSetBuilder* dsb) {
        std::vector<PbrMaterial> pbrMaterials;
        pbrMaterials.push_back(defaultMaterial);
        for (auto node : scene->all) {
            auto mat = dynamic_cast<Material*>(node);
            if (mat != nullptr) {
                matIndices[mat] = pbrMaterials.size();
                PbrMaterial cfg{
                    .baseColorTexture = materialTextureIndex(mat, TextureName::baseColor),
                    .metallicRoughnessTexture = materialTextureIndex(mat, TextureName::metallicRoughness),
                    .normalTexture = materialTextureIndex(mat, TextureName::normal),
                };
                auto pbr = mat->get<PhysicallyBasedMaterial>();
                if (pbr != nullptr) {
                    cfg.baseColor = rgba(pbr->baseColor);
                    cfg.roughness = pbr->roughness;
                    cfg.metallic = pbr->metallic;
                    if (pbr->metallicRoughnessTexture.size() > 0) {
                        auto tex =
                            mat->getTexture(pbr->metallicRoughnessTexture);
                        if (tex != nullptr)
                            cfg.metallicRoughnessTexture = texIndices[tex];
                    }
                    if (pbr->baseColorTexture.size() > 0) {
                        auto tex =
                            mat->getTexture(pbr->metallicRoughnessTexture);
                        if (tex != nullptr)
                            cfg.baseColorTexture = texIndices[tex];
                    }
                }
                pbrMaterials.push_back(cfg);
            }
        }
        size_t materialsBytes = sizeof(PbrMaterial) * pbrMaterials.size();
        materialsBuffer = rg->allocateBuffer(materialsBytes);
        materialsBuffer->setData(pbrMaterials.begin(), pbrMaterials.end());
        materialsBinding = dsb->addUniform(materialsBuffer);
    }

    Buffer* getBuffer(resource_t resource) {
        auto it = buffers.find(resource);
        if (it != buffers.end())
            return it->second;
        auto view = scene->resources[resource];
        auto buf = rg->allocateBuffer(view.size);
        buf->setData(view.data, view.size, 0);
        buffers[resource] = buf;
        return buf;
    }

    Buffer* getStridedBuffer(resource_t resource, size_t offset, size_t stride, size_t byteLength, size_t attributeSize) {
        size_t count = (byteLength / stride);
        size_t outputSize = count * attributeSize;
        std::vector<char> bytes;
        bytes.reserve(outputSize);
        auto view = scene->resources[resource];
        for (int i = 0; i < count; ++ i) {
            bytes.insert(bytes.end(), view.data + offset, view.data + offset + attributeSize);
            offset += stride;
        }
        auto buf = rg->allocateBuffer(outputSize);
        buf->setData(bytes.data(), bytes.size(), 0);
        return buf;

    }

    void drawBackground(DrawContext* dc) {
        if (horizonPipeline == nullptr)
            return;
        dc->pipeline(horizonPipeline);
        dc->descriptorSet(0, horizonDescriptorSet);
        dc->setUniform(horizonDescriptorSet, uniformBinding, uniforms);
        dc->setUniform(horizonDescriptorSet, horizonBinding, horizonUniforms);
        dc->primitiveTopology(TRIANGLE_FAN);
        dc->drawVertices(4);
    }

    void setDefaultPipeline(DrawContext* dc) {
        auto windowSize = rg->window()->windowSize();
        if (windowSize != lastWindowSize) {
            uniforms.proj =
                OpenGLToVulkan *
                glm::perspective(glm::radians(45.0f),
                                 windowSize.width / (float)windowSize.height,
                                 0.1f, 1000.0f);
            uniforms.projInv = glm::inverse(uniforms.proj);
            lastWindowSize = windowSize;
        }
        dc->pipeline(defaultPipeline);
        dc->descriptorSet(0, baseDescriptorSet);
        dc->setUniform(baseDescriptorSet, uniformBinding, uniforms);
        // not needed since we have frozen the materials at pipeline build time
        // dc->setUniform(baseDescriptorSet, materialsBinding, materialsBuffer);
    }

    TransparencyPass* addTransparentPasses(int first, int count) {
        // TODO: some kind of space partitioning scheme to draw them in the correct order.
        // For now we just draw all the transparent objects in a Drawable in a single pass
        // and don't create dependencies between passes.
        if (transparencyPasses == nullptr) {
            auto copySubpass = renderPass->addSubpass();
            copySubpass->shader(fragmentShader).dependsOn(geometrySubpass, colorAttachmentOutput);
            auto dsb = rg->addDescriptorSet();
            dsb->addInputAttachment(colorAttachment);
            copyPixelsDs = dsb->create();
            auto pb = rg->addPipeline();
            pb->vertexShader(Shader(interpass_vert_spv_data, interpass_vert_spv_size));
            pb->fragmentShader(Shader(interpass_frag_spv_data, interpass_frag_spv_size));
            pb->addDescriptorSet(copyPixelsDs);
            pb->depthTest(false);
            pb->topology(TRIANGLE_FAN);
            copyPixels = pb->attach(copySubpass);
            transparencyPasses = new TransparencyPass(this);
            transparencyPasses->subpass->waitFor(geometrySubpass);
        }
        return transparencyPasses;
    }

    Drawable* createDrawable(SceneNode* node) {
        auto it = drawables.find(node);
        if (it != drawables.end())
            return it->second;
        BuildState buildData {
            .layout = &defaultShaderLayout
        };
        int firstTransparent = transparents.size();
        auto fn = node->accept<drawfn_t>(*this, buildData);
        int lastTransparent = transparents.size();
        TransparencyPass* transparency = nullptr;
        if (lastTransparent - firstTransparent > 0)
            transparency = addTransparentPasses(firstTransparent, lastTransparent - firstTransparent);
        auto draw = new Drawable();
        if (fn != nullptr) {
            draw->pImpl->invoke = [this, fn](DrawContext* dc, const DrawState& initialState) {
                setDefaultPipeline(dc);
                dc->primitiveTopology(TRIANGLE_LIST);
                DrawState state(initialState);
                state.pcsDirty = true;
                std::vector<TransparentObjectPassInfo> topi;
                if (transparencyPasses != nullptr) {
                    if (!topiCache.acquire(topi))
                        topi.resize(transparents.size(), TransparentObjectPassInfo{});
                    state.topi = &topi;
                    for (auto& tp : topi) tp.drawing = false;
                }
                fn(state, dc);
                if (transparencyPasses != nullptr) {
                    // todo - depth sorting etc.
                    dc->pipeline(copyPixels);
                    dc->descriptorSet(0, copyPixelsDs);
                    dc->drawVertices(4);
                    for (auto& tp : topi)
                        tp.drawing = true;
                    for (auto tp = transparencyPasses; tp != nullptr; tp = tp->m_next) {
                        tp->initPipeline(dc);
                        state = initialState;
                        state.geometryPass = false;
                        state.pcsDirty = true;
                        state.topi = &topi;
                        fn(state, dc);
                    }
                    topiCache.release(std::move(topi));
                }
            };
        }
        drawables[node] = draw;
        return draw;
    }

    drawfn_t visit(SceneNode* unknown, BuildState& pcs) {
        return nullptr;
    }

    drawfn_t visit(Container* container, BuildState& pcs) {
        std::vector<drawfn_t> drawlist;
        BuildState childState(pcs);
        for (auto it : container->children) {
            drawfn_t draw = it->accept<drawfn_t>(*this, childState);
            if (draw != nullptr)
                drawlist.push_back(draw);
        }
        if (drawlist.size() == 0)
            return nullptr;
        return [drawlist](DrawState& state, DrawContext* dc) {
            DrawState childState(state);
            for (auto d : drawlist) {
                d(childState, dc);
            }
        };
    }

    drawfn_t visit(Parallel* container, BuildState& pcs) {
        std::vector<drawfn_t> drawlist;
        for (auto it : container->children) {
            BuildState childState(pcs);
            drawfn_t draw = it->accept<drawfn_t>(*this, childState);
            if (draw != nullptr) drawlist.push_back(draw);
        }
        if (drawlist.size() == 0) return nullptr;
        return [drawlist](DrawState& state, DrawContext* dc) {
            for (auto d : drawlist) {
                DrawState childState(state);
                d(childState, dc);
            }
        };
    }

    drawfn_t visit(Apply* container, BuildState& pcs) {
        std::vector<drawfn_t> statelist;
        std::vector<drawfn_t> drawlist;
        BuildState applied(pcs);
        for (auto it : container->state()) {
            drawfn_t state = it->accept<drawfn_t>(*this, applied);
            if (state != nullptr) statelist.push_back(state);
        } 
        for (auto it : container->actions()) {
            BuildState child(applied);
            drawfn_t draw = it->accept<drawfn_t>(*this, child);
            if (draw != nullptr) drawlist.push_back(draw);
        }
        if (statelist.size() == 0 && drawlist.size() == 0) return nullptr;
        return [statelist, drawlist](DrawState& state, DrawContext* dc) {
            DrawState appliedState(state);
            for (auto d : statelist)
                d(appliedState, dc);
            if (state.pcsDirty) {
                dc->pushConstants(state.pcs);
                state.pcsDirty = false;
            }
            for (auto d : drawlist) {
                DrawState childState(appliedState);
                d(childState, dc);
            }
        };
    }

    drawfn_t visit(Skin* skin, BuildState& pcs) {
        return [](DrawState& state, DrawContext* dc) {};
        // int jointTableIdx = jointTable.size();
        // for (int i = 0; i < skin->jointCount(); ++ i) {
        //     int j = addJoint(skin->joint(i), skin->inverseBind(i));
        //     jointTable.push_back(j);
        //     //pcs.dependencies.push_back(skin->joint(i));
        // }
        // return [jointTableIdx](DrawState& state, DrawContext* dc) {
        //     state.pcs.jointTableIndex = jointTableIdx;
        //     state.pcsDirty = true;
        // };
    }

    drawfn_t visit(Transform* transform, BuildState& pcs) { 
        // TODO: precompute transforms at build time where possible
        glm::mat4 M = transform->asGL<glm::mat4>();
        return [M](DrawState& state, DrawContext* dc) {
            state.pcs.model = state.pcs.model * M;
            state.pcsDirty = true;
        };
    }

    drawfn_t visit(Texture* texture, BuildState& pcs) {
        int textureIndex = texIndices[texture];
        return [textureIndex](DrawState& state, DrawContext* dc) {
            state.pcs.textureIndex = textureIndex;
            state.pcsDirty = true;
        };
    }

    drawfn_t visit(Material* material, BuildState& pcs) {
        int materialIndex = matIndices[material];
        pcs.material = material;
        return [materialIndex](DrawState& state, DrawContext* dc) {
            state.pcs.materialIndex = materialIndex;
            state.pcsDirty = true;
        };
    }

    drawfn_t visit(Mesh* mesh, BuildState& pcs) {
        bool isTransparent = pcs.material != nullptr && pcs.material->get<TransmissiveMaterial>() != nullptr;
        TransparentObject* tpo = nullptr;
        if (isTransparent) {
            int index = transparents.size();
            tpo = &transparents.emplace_back(TransparentObject {
                .index = index,
                .bboxMin = glm::vec4(mesh->bbox[0][0], mesh->bbox[0][1], mesh->bbox[0][2], 1),
                .bboxMax = glm::vec4(mesh->bbox[1][0], mesh->bbox[1][1], mesh->bbox[1][2], 1),
                .mesh = mesh,
            });
        }
        auto& vertexBindings = pcs.layout->vertexBindings;
        std::vector<BufferRegion> vertexBuffers(vertexBindings.size());
        for (auto vb : mesh->vertexBindings) {
            for (auto va : vb.attributes) {
                int binding = indexOf(vertexBindings, va.name);
                if (binding >= 0) {
                    size_t offset = vb.byteOffset;
                    Buffer* buf;
                    if (vb.stride != pcs.layout->vertexSizes[binding]) {
                        buf = getStridedBuffer(
                            vb.resource, vb.byteOffset, vb.stride, vb.byteLength,
                            pcs.layout->vertexSizes[binding]);
                    } else {
                        buf = getBuffer(vb.resource);
                    }
                    vertexBuffers[binding] = {
                        .buffer = buf,
                        .byteOffset = vb.byteOffset,
                        .byteSize = vb.byteLength,
                    };
                }
            }
        }
        if (mesh->indexBinding.indexCount == 0)
            throw std::runtime_error("not implemented - unindexed meshes");
        auto dtype = mesh->indexBinding.dtype;
        auto topo = mesh->topology;
        int indexCount = mesh->indexBinding.indexCount;
        BufferRegion indexBuf = {
            .buffer = getBuffer(mesh->indexBinding.resource),
            .byteOffset = mesh->indexBinding.byteOffset,
            .byteSize = indexCount * dtype_size(dtype)
        };
        Uniforms* uni = &uniforms;
        return [uni, vertexBuffers, indexBuf, indexCount, topo, dtype, tpo](DrawState& state, DrawContext* dc) {
            if (tpo != nullptr) {
                auto& topi = (*state.topi)[tpo->index];
                if (!topi.drawing) {
                    if (state.geometryPass) {
                        auto xf = uni->proj * uni->view * state.pcs.model;
                        auto bbmin = xf * tpo->bboxMin;
                        auto bbmax = xf * tpo->bboxMax;
                        bbmin /= bbmin.w;
                        bbmax /= bbmax.w;
                        topi.bboxProjMin = bbmin;
                        topi.bboxProjMax = bbmax;
                    }
                    return; 
                }
            } else if (!state.geometryPass)
                return;
            if (state.topology != topo) {
                dc->primitiveTopology(topo);
                state.topology = topo;
            }
            if (true || state.pcsDirty) {
                dc->pushConstants(state.pcs);
                state.pcsDirty = false;
            }
            dc->vertexBuffers(0, vertexBuffers.data(), vertexBuffers.size());
            dc->indexBuffer(indexBuf, dtype);
            dc->drawIndices(indexCount);
        };
    }
};

HOTFISH_PUBLIC RenderGraph::RenderGraph(ResourceGroup* rg, RenderPass* renderPass, Scene* scene) :
    pImpl(std::make_unique<impl>(rg)) {
    pImpl->renderPass = renderPass;
    pImpl->buildPipelines(scene);
}

HOTFISH_PUBLIC RenderGraph::~RenderGraph() {}

HOTFISH_PUBLIC Drawable* RenderGraph::drawable(SceneNode* node) {
    return pImpl->createDrawable(node);
}

HOTFISH_PUBLIC void RenderGraph::drawBackground(DrawContext* dc) {
    pImpl->drawBackground(dc);
}

HOTFISH_PUBLIC Window* RenderGraph::window() const {
    return pImpl->rg->window();
}

HOTFISH_PUBLIC void RenderGraph::worldRay(WindowCoordinate coord, float result[2][3]) {
    auto ws = pImpl->rg->window()->windowSize();
    glm::vec4 ndc = glm::vec4(
        glm::clamp<float>(coord.x / ws.width * 2 - 1, -1, 1),
        glm::clamp<float>(2 * coord.y / ws.height - 1, -1, 1),
        0,
        1);
    glm::vec4 pixel_w = pImpl->uniforms.viewInv * (pImpl->uniforms.projInv * ndc);
    pixel_w /= pixel_w.w;
    glm::vec4 ndc_far = glm::vec4(ndc.x, ndc.y, 1, 1);
    glm::vec4 far_w = pImpl->uniforms.viewInv * (pImpl->uniforms.projInv * ndc_far);
    far_w /= far_w.w;
    glm::vec4 ray = glm::normalize(far_w - pixel_w);
    result[0][0] = pixel_w.x;
    result[0][1] = pixel_w.y;
    result[0][2] = pixel_w.z;
    result[1][0] = ray.x;
    result[1][1] = ray.y;
    result[1][2] = ray.z;
}

HOTFISH_PUBLIC WindowCoordinate RenderGraph::screenCoordinate(float x, float y, float z) {
    auto xyz = glm::vec4(x, y, z, 1);
    xyz = pImpl->uniforms.proj * (pImpl->uniforms.view * xyz);
    xyz /= xyz.w;
    auto ws = pImpl->rg->window()->windowSize();
    return WindowCoordinate {
        .x = (xyz.x+1)/2 * ws.width,
        .y = (xyz.y+1)/2 * ws.height
    };
}

HOTFISH_PUBLIC void RenderGraph::slerpCamera(float cpos[3], float fp[3], float up[3], float transitionTime) {
    // TODO
    pImpl->uniforms.view = glm::lookAt(
        glm::vec3(cpos[0], cpos[1], cpos[2]),
        glm::vec3(fp[0], fp[1], fp[2]),
        glm::vec3(up[0], up[1], up[2])
    );
    pImpl->uniforms.viewInv = glm::inverse(pImpl->uniforms.view);
}

HOTFISH_PUBLIC void RenderGraph::PVptrs(float*& view, float*& viewInv, float*& proj, float*& projInv) const {
    view = glm::value_ptr(pImpl->uniforms.view);
    viewInv = glm::value_ptr(pImpl->uniforms.viewInv);
    proj = glm::value_ptr(pImpl->uniforms.proj);
    projInv = glm::value_ptr(pImpl->uniforms.projInv);
}

} // namespace hotfish
