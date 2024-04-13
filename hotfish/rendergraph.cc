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
};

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
};

struct TransparentObjectPassInfo {
    Uniforms* uniforms;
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

struct ShaderLayout {
    std::vector<std::string_view> vertexBindings;
    std::vector<int> vertexSizes;
};

static ShaderLayout defaultShaderLayout = {
    .vertexBindings { VERTEX_POSITION, VERTEX_NORMAL, VERTEX_TEXCOORD_0 },
    .vertexSizes { sizeof(float)*3, sizeof(float)*3, sizeof(float)*2 },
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

// this is awkward, needs to be refactored
static struct TransparencyPass* createTransparencyPass(struct RenderResources* rr);

struct RenderResources {
    std::unique_ptr<ResourceGroup> rg;
    RenderPass* renderPass;
    Subpass* geometrySubpass;
    std::vector<Drawable*> drawables;
    std::vector<Image*> images;
    Uniforms uniforms;
    std::vector<HorizonUniforms> horizonUniforms;
    DefaultPushConstants pushConstants;
    Size2D lastWindowSize;
    Pipeline* defaultPipeline;
    DescriptorSet* baseDescriptorSet;
    Pipeline* horizonPipeline;
    DescriptorSet* horizonDescriptorSet;
    binding_t uniformBinding;
    binding_t horizonBinding;
    binding_t materialsBinding;
    Buffer* materialsBuffer;
    struct TransparencyPass* transparencyPasses;
    DrawCache<std::vector<TransparentObjectPassInfo>> topiCache;
    int transparentCount;
    Pipeline* copyPixels;
    DescriptorSet* copyPixelsDs;

    RenderResources(ResourceGroup* prg, RenderPass* rp) {
        rg = prg->addResourceGroup();
        if (rp == nullptr)
            renderPass = this->rg->addRenderPass(MSAA_4X);
        else
            renderPass = rp;
        lastWindowSize = {};
        defaultPipeline = nullptr;
        horizonPipeline = nullptr;
        transparencyPasses = nullptr;
        uniforms.view = glm::lookAt(glm::vec3(0.0f, -40.0f, 25.0f),
                                    glm::vec3(0.0f, 0.0f, 5.0f),
                                    glm::vec3(0.0f, 0.0f, 1.0f));
        uniforms.viewInv = glm::inverse(uniforms.view);
        pushConstants =
            DefaultPushConstants{.model = glm::mat4(1.0f), .textureIndex = -1};
    }

    ~RenderResources() {
        for (auto d : drawables) delete d;
    }

    Buffer* createBuffer(Scene* scene, resource_t resource) {
        auto view = scene->resources[resource];
        auto buf = rg->allocateBuffer(view.size);
        buf->setData(view.data, view.size, 0);
        return buf;
    }

    Buffer* createStridedBuffer(Scene* scene, resource_t resource,
                                size_t offset, size_t stride, size_t byteLength,
                                size_t attributeSize) {
        size_t count = (byteLength / stride);
        size_t outputSize = count * attributeSize;
        std::vector<char> bytes;
        bytes.reserve(outputSize);
        auto view = scene->resources[resource];
        for (int i = 0; i < count; ++i) {
            bytes.insert(bytes.end(), view.data + offset,
                         view.data + offset + attributeSize);
            offset += stride;
        }
        auto buf = rg->allocateBuffer(outputSize);
        buf->setData(bytes.data(), bytes.size(), 0);
        return buf;
    }

    void drawBackground(int horizonIdx, DrawContext* dc) {
        if (horizonPipeline == nullptr) return;
        dc->pipeline(horizonPipeline);
        dc->descriptorSet(0, horizonDescriptorSet);
        dc->setUniform(horizonDescriptorSet, uniformBinding, uniforms);
        dc->setUniform(horizonDescriptorSet, horizonBinding, horizonUniforms[horizonIdx]);
        dc->primitiveTopology(TRIANGLE_FAN);
        dc->drawVertices(4);
    }

    void draw(DrawContext* dc, class DrawCommand* command, DrawState& state);

    TransparencyPass* addTransparentPasses(int objectCount) {
        // TODO: some kind of space partitioning scheme to draw them in the
        // correct order. For now we just draw all the transparent objects in a
        // Drawable in a single pass and don't create dependencies between
        // passes.
        transparentCount = objectCount;
        if (transparencyPasses == nullptr) {
            auto copySubpass = renderPass->addSubpass();
            copySubpass->shader(fragmentShader)
                .dependsOn(geometrySubpass, colorAttachmentOutput);
            auto dsb = rg->addDescriptorSet();
            dsb->addInputAttachment(colorAttachment);
            copyPixelsDs = dsb->create();
            auto pb = rg->addPipeline();
            pb->vertexShader(
                Shader(interpass_vert_spv_data, interpass_vert_spv_size));
            pb->fragmentShader(
                Shader(interpass_frag_spv_data, interpass_frag_spv_size));
            pb->addDescriptorSet(copyPixelsDs);
            pb->depthTest(false);
            pb->topology(TRIANGLE_FAN);
            copyPixels = pb->attach(copySubpass);
            transparencyPasses = createTransparencyPass(this);
        }
        return transparencyPasses;
    }

    void buildHorizonPipeline() {
        auto dsb = rg->addDescriptorSet();
        dsb->addUniform<Uniforms>();
        horizonBinding = dsb->addUniform<HorizonUniforms>();
        horizonDescriptorSet = dsb->create();
        auto pb = rg->addPipeline();
        pb->vertexShader(Shader(horizon_vert_spv_data, horizon_vert_spv_size));
        pb->fragmentShader(
            Shader(horizon_frag_spv_data, horizon_frag_spv_size));
        pb->addDescriptorSet(horizonDescriptorSet);
        horizonPipeline = pb->attach(renderPass);
    }
};

struct TransparencyPass {
    RenderResources* graph;
    Subpass* subpass;
    DescriptorSet* descriptorSet;
    binding_t uniformBinding;
    binding_t inputColorBinding;
    Pipeline* pipeline;
    TransparencyPass* m_next;

    TransparencyPass(RenderResources* graph) : graph(graph) {
        m_next = nullptr;
        build();
    }

    ~TransparencyPass() {
        if (m_next != nullptr) delete m_next;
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

static TransparencyPass* createTransparencyPass(RenderResources* rr) {
    return new TransparencyPass(rr);
}

struct RenderGraph::impl {
    RenderResources resources;

    impl(ResourceGroup* rg, RenderPass* rp) : resources(rg, rp) {}
};

HOTFISH_PUBLIC RenderGraph::RenderGraph(std::unique_ptr<impl> pImpl) : pImpl(std::move(pImpl)) {}
HOTFISH_PUBLIC RenderGraph::~RenderGraph() { }

HOTFISH_PUBLIC Drawable* RenderGraph::drawable(drawable_id id) {
    return pImpl->resources.drawables[id];
}

HOTFISH_PUBLIC void RenderGraph::drawBackground(DrawContext* dc) {
    // TODO: better horizons support
    pImpl->resources.drawBackground(0, dc);
}

HOTFISH_PUBLIC Window* RenderGraph::window() const {
    return pImpl->resources.rg->window();
}

HOTFISH_PUBLIC void RenderGraph::worldRay(WindowCoordinate coord,
                                          float result[2][3]) {
    auto ws = pImpl->resources.rg->window()->windowSize();
    glm::vec4 ndc =
        glm::vec4(glm::clamp<float>(coord.x / ws.width * 2 - 1, -1, 1),
                  glm::clamp<float>(2 * coord.y / ws.height - 1, -1, 1), 0, 1);
    glm::vec4 pixel_w =
        pImpl->resources.uniforms.viewInv * (pImpl->resources.uniforms.projInv * ndc);
    pixel_w /= pixel_w.w;
    glm::vec4 ndc_far = glm::vec4(ndc.x, ndc.y, 1, 1);
    glm::vec4 far_w =
        pImpl->resources.uniforms.viewInv * (pImpl->resources.uniforms.projInv * ndc_far);
    far_w /= far_w.w;
    glm::vec4 ray = glm::normalize(far_w - pixel_w);
    result[0][0] = pixel_w.x;
    result[0][1] = pixel_w.y;
    result[0][2] = pixel_w.z;
    result[1][0] = ray.x;
    result[1][1] = ray.y;
    result[1][2] = ray.z;
}

HOTFISH_PUBLIC WindowCoordinate RenderGraph::screenCoordinate(float x, float y,
                                                              float z) {
    auto xyz = glm::vec4(x, y, z, 1);
    xyz = pImpl->resources.uniforms.proj * (pImpl->resources.uniforms.view * xyz);
    xyz /= xyz.w;
    auto ws = pImpl->resources.rg->window()->windowSize();
    return WindowCoordinate{.x = (xyz.x + 1) / 2 * ws.width,
                            .y = (xyz.y + 1) / 2 * ws.height};
}

HOTFISH_PUBLIC void RenderGraph::slerpCamera(float cpos[3], float fp[3],
                                             float up[3],
                                             float transitionTime) {
    // TODO: slerp
    pImpl->resources.uniforms.view = glm::lookAt(
        glm::vec3(cpos[0], cpos[1], cpos[2]),
        glm::vec3(fp[0], fp[1], fp[2]),
        glm::vec3(up[0], up[1], up[2]));
    pImpl->resources.uniforms.viewInv =
        glm::inverse(pImpl->resources.uniforms.view);
}

HOTFISH_PUBLIC void RenderGraph::PVptrs(float*& view, float*& viewInv,
                                        float*& proj, float*& projInv) const {
    view = glm::value_ptr(pImpl->resources.uniforms.view);
    viewInv = glm::value_ptr(pImpl->resources.uniforms.viewInv);
    proj = glm::value_ptr(pImpl->resources.uniforms.proj);
    projInv = glm::value_ptr(pImpl->resources.uniforms.projInv);
}

class DrawCommand {
   public:
    virtual ~DrawCommand() = default;
    virtual void draw(DrawState& state, DrawContext* dc) = 0;
};

using DrawCommandPtr = std::unique_ptr<DrawCommand>;

class DrawSharedStateList : public DrawCommand {
   public:
    std::vector<DrawCommandPtr> children;

    void add(DrawCommandPtr command) { children.push_back(std::move(command)); }
    size_t size() const { return children.size(); }
    void draw(DrawState& state, DrawContext* dc) override {
        DrawState childState = state;
        for (auto& child : children) child->draw(childState, dc);
    }
};

class DrawList : public DrawCommand {
   public:
    std::vector<DrawCommandPtr> children;

    void add(DrawCommandPtr command) { children.push_back(std::move(command)); }
    size_t size() const { return children.size(); }
    void draw(DrawState& state, DrawContext* dc) override {
        for (auto& child : children) {
            DrawState childState = state;
            child->draw(childState, dc);
        }
    }
};

template <typename MemberType>
class DrawSetPushConstant : public DrawCommand {
   public:
    MemberType DefaultPushConstants::*member;
    MemberType value;

    DrawSetPushConstant(MemberType DefaultPushConstants::*member,
                        MemberType value)
        : member(member), value(value) {}
    void draw(DrawState& state, DrawContext* dc) override {
        state.pcs.*member = value;
        state.pcsDirty = true;
    }
};

class DrawTransform : public DrawCommand {
   public:
    glm::mat4 transform;

    DrawTransform(Transform* transform) {
        this->transform = transform->asGL<glm::mat4>();
    }
    void draw(DrawState& state, DrawContext* dc) override {
        state.pcs.model = state.pcs.model * transform;
        state.pcsDirty = true;
    }
};

class DrawMeshPlaceholder : public DrawCommand {
   public:
    std::vector<BufferRegion> vertexBuffers;
    std::vector<int> vertexBufferIndices;
    PrimitiveTopology topology;
    DType indexDType;
    int indexCount;
    BufferRegion indexBuffer;
    int indexBufferIndex;
    std::optional<TransparentObject> transparent;

    void draw(DrawState& state, DrawContext* dc) override {
        throw std::runtime_error(
            "render graph must be compiled before being executed");
    }
};

class DrawMesh : public DrawCommand {
   public:
    std::vector<BufferRegion> vertexBuffers;
    PrimitiveTopology topology;
    DType indexDType;
    int indexCount;
    BufferRegion indexBuffer;
    std::optional<TransparentObject> transparent;

    DrawMesh(DrawMeshPlaceholder* ph, std::vector<Buffer*>& bufs) {
        for (int i = 0; i < ph->vertexBuffers.size(); ++ i) {
            vertexBuffers.emplace_back(BufferRegion{
                .buffer = bufs[ph->vertexBufferIndices[i]],
                .byteOffset = ph->vertexBuffers[i].byteOffset,
                .byteSize = ph->vertexBuffers[i].byteSize,
            });
        }
        this->topology = ph->topology;
        this->indexDType = ph->indexDType;
        this->indexCount = ph->indexCount;
        this->indexBuffer = ph->indexBuffer;
        this->indexBuffer.buffer = bufs[ph->indexBufferIndex];
        this->transparent = ph->transparent;
    }

    void draw(DrawState& state, DrawContext* dc) override {
        if (transparent.has_value()) {
            auto& topi = (*state.topi)[transparent->index];
            if (!topi.drawing) {
                if (state.geometryPass) {
                    auto xf = topi.uniforms->proj * topi.uniforms->view * state.pcs.model;
                    auto bbmin = xf * transparent->bboxMin;
                    auto bbmax = xf * transparent->bboxMax;
                    bbmin /= bbmin.w;
                    bbmax /= bbmax.w;
                    topi.bboxProjMin = bbmin;
                    topi.bboxProjMax = bbmax;
                }
                return;
            }
        } else if (!state.geometryPass)
            return;
        if (state.topology != topology) {
            dc->primitiveTopology(topology);
            state.topology = topology;
        }
        if (true || state.pcsDirty) {
            dc->pushConstants(state.pcs);
            state.pcsDirty = false;
        }
        dc->vertexBuffers(0, vertexBuffers.data(), vertexBuffers.size());
        dc->indexBuffer(indexBuffer, indexDType);
        dc->drawIndices(indexCount);
    }
};

void RenderResources::draw(DrawContext* dc, class DrawCommand* command, DrawState& state) {
    auto windowSize = rg->window()->windowSize();
    if (windowSize != lastWindowSize) {
        uniforms.proj =
            OpenGLToVulkan *
            glm::perspective(glm::radians(45.0f),
                             windowSize.width / (float)windowSize.height, 0.1f,
                             1000.0f);
        uniforms.projInv = glm::inverse(uniforms.proj);
        lastWindowSize = windowSize;
    }
    dc->pipeline(defaultPipeline);
    dc->descriptorSet(0, baseDescriptorSet);
    dc->setUniform(baseDescriptorSet, uniformBinding, uniforms);
    std::vector<TransparentObjectPassInfo> topi;
    if (transparencyPasses != nullptr) {
        if (!topiCache.acquire(topi))
            topi.resize(transparentCount,
                        TransparentObjectPassInfo{});
        state.topi = &topi;
        for (auto& tp : topi) {
            tp.drawing = false;
            tp.uniforms = &uniforms;
        }
    }
    command->draw(state, dc);
    if (transparencyPasses != nullptr) {
        // todo - depth sorting etc.
        dc->pipeline(copyPixels);
        dc->descriptorSet(0, copyPixelsDs);
        dc->drawVertices(4);
        for (auto& tp : topi) tp.drawing = true;
        for (auto tp = transparencyPasses; tp != nullptr;
                tp = tp->m_next) {
            tp->initPipeline(dc);
            state.geometryPass = false;
            state.pcsDirty = true;
            state.topi = &topi;
            command->draw(state, dc);
        }
        topiCache.release(std::move(topi));
    }
}

struct Drawable::impl {
    DrawState initialState {
        .pcs{
            .model = glm::mat4(1.0f),
            .textureIndex = -1,
            .materialIndex = 0,
        },
        .topology = TRIANGLE_LIST,
        .geometryPass = true,
        .pcsDirty = true,
    };
    DrawCommandPtr commands;
    RenderResources* rr;
};

HOTFISH_PUBLIC Drawable::Drawable() : pImpl(std::make_unique<impl>()) {}
HOTFISH_PUBLIC Drawable::~Drawable() {}

HOTFISH_PUBLIC void Drawable::draw(DrawContext* dc) {
    if (pImpl->commands != nullptr) {
        pImpl->rr->draw(dc, pImpl->commands.get(), pImpl->initialState);
    }
}

HOTFISH_PUBLIC void Drawable::draw(DrawContext* dc, const float transform[16]) {
    if (pImpl->commands != nullptr) {
        DrawState state(pImpl->initialState);
        state.pcs.model = glm::make_mat4(transform);
        pImpl->rr->draw(dc, pImpl->commands.get(), state);
    }
}

struct BufferBuildData {
    resource_t resource;
    size_t byteOffset;
    size_t stride;
    size_t byteLength;
    size_t elementSize;
};

struct ImageDataRef {
    const char* data;
    size_t size;
};

struct DrawableBuildData {
    std::unordered_map<Skin*, int> skinJointListBegin;
    std::unordered_map<SceneNode*, int> jointIndices;
    std::vector<uint16_t> jointLut;
    std::vector<glm::mat4> jointInverseBinds;
    int transparentsStart, transparentsCount;
    DrawCommandPtr drawCommands;

    int jointIndex(SceneNode* joint) {
        auto it = jointIndices.find(joint);
        if (it != jointIndices.end()) return it->second;
        int index = jointIndices.size();
        jointIndices[joint] = index;
        return index;
    }

    void compile(std::vector<Buffer*>& bufs) {
        auto rd = compile(drawCommands.get(), bufs);
        if (rd.replacement)
            drawCommands = std::move(rd.replacement);
    }

   private:
    struct ReplacementData {
        DrawCommandPtr replacement;
        bool anyGeometry;
    };

    ReplacementData compile(DrawCommand* cmd, std::vector<Buffer*>& bufs) {
        auto sslist = dynamic_cast<DrawSharedStateList*>(cmd);
        if (sslist != nullptr) return compileList(sslist, bufs);
        auto nslist = dynamic_cast<DrawList*>(cmd);
        if (nslist != nullptr) return compileList(nslist, bufs);
        auto meshph = dynamic_cast<DrawMeshPlaceholder*>(cmd);
        if (meshph != nullptr) return compileMesh(meshph, bufs);
        return ReplacementData {};
    }

    template <typename List>
    ReplacementData compileList(List* list, std::vector<Buffer*>& bufs) {
        ReplacementData selfRp {};
        for (auto it = list->children.begin(); it != list->children.end(); ++ it) {
            auto rd = compile(it->get(), bufs);
            if (rd.replacement)
                *it = std::move(rd.replacement);
            selfRp.anyGeometry = selfRp.anyGeometry || rd.anyGeometry;
        }
        // TODO: combine transforms (small optimisation)
        return selfRp;
    }

    ReplacementData compileMesh(DrawMeshPlaceholder* mesh, std::vector<Buffer*>& bufs) {
        return ReplacementData {
            .replacement = std::make_unique<DrawMesh>(mesh, bufs),
            .anyGeometry = true
        };
    }
};

struct RenderGraphBuildData {
    Scene* scene;
    std::unordered_map<Texture*, int> texIndices;
    std::unordered_map<Material*, int> matIndices;
    std::unordered_map<resource_t, int> resourceBuffers;
    std::vector<ImageDataRef> images;
    std::vector<PbrMaterial> pbrMaterials;
    std::vector<BufferBuildData> buffers;
    std::unordered_map<DrawMeshPlaceholder*, TransparentObject> transparents;
    std::vector<HorizonUniforms> horizons;

    RenderGraphBuildData(Scene* scene) {
        this->scene = scene;
        pbrMaterials.push_back(defaultMaterial);
    }

    int textureIndex(Texture* tex) {
        auto it = texIndices.find(tex);
        if (it != texIndices.end())
            return it->second;
        int idx = images.size();
        texIndices[tex] = idx;
        auto view = scene->resources[tex->imageResource];
        images.push_back(ImageDataRef { view.data + tex->offset, tex->size });
        return idx;
    }

    int textureIndex(Material* material, std::string_view name) {
        auto tex = material->getTexture(name);
        if (tex == nullptr) return -1;
        return textureIndex(tex);
    }

    int materialIndex(Material* mat) {
        auto it = matIndices.find(mat);
        if (it != matIndices.end())
            return it->second;
        int idx = pbrMaterials.size();
        matIndices[mat] = idx;
        PbrMaterial cfg {
            .baseColorTexture =
                textureIndex(mat, TextureName::baseColor),
            .metallicRoughnessTexture =
                textureIndex(mat, TextureName::metallicRoughness),
            .normalTexture = textureIndex(mat, TextureName::normal),
        };
        auto pbr = mat->get<PhysicallyBasedMaterial>();
        if (pbr != nullptr) {
            cfg.baseColor = rgba(pbr->baseColor);
            cfg.roughness = pbr->roughness;
            cfg.metallic = pbr->metallic;
            if (pbr->metallicRoughnessTexture.size() > 0)
                cfg.metallicRoughnessTexture = textureIndex(mat, pbr->metallicRoughnessTexture);
            if (pbr->baseColorTexture.size() > 0)
                cfg.baseColorTexture = textureIndex(mat, pbr->baseColorTexture);
        }
        pbrMaterials.push_back(cfg);
        matIndices[mat] = idx;
        return idx;
    }

    int bufferIndex(resource_t resource) {
        auto it = resourceBuffers.find(resource);
        if (it != resourceBuffers.end())
            return it->second;
        int index = buffers.size();
        buffers.emplace_back(BufferBuildData {
            .resource = resource,
        });
        resourceBuffers[resource] = index;
        return index;
    }

    int bufferIndex(resource_t resource, size_t byteOffset, size_t stride, size_t byteLength, size_t elementSize) {
        int index = buffers.size();
        buffers.emplace_back(BufferBuildData {
            .resource = resource,
            .byteOffset = byteOffset,
            .stride = stride,
            .byteLength = byteLength,
            .elementSize = elementSize
        });
        return index;
    }

    int setTransparency(DrawMeshPlaceholder* drawCmd, const glm::vec4& bboxMin, const glm::vec4& bboxMax) {
        int index = transparents.size();
        transparents[drawCmd] = TransparentObject {
            .index = index,
            .bboxMin = bboxMin,
            .bboxMax = bboxMax
        };
        return index;
    }
};

struct BuildJoints {
    struct SkeletonNode {
        SkeletonNode* parent;
        SceneNode* node;
        glm::mat4 transform;
        std::list<SkeletonNode> children;
    };

    RenderGraphBuildData& build;
    DrawableBuildData& drawable;
    std::list<SkeletonNode> roots;

    BuildJoints(RenderGraphBuildData& build, DrawableBuildData& drawable)
        : build(build), drawable(drawable) {}

    void scan(SceneNode* node) {
        auto skins = node->find<Skin>();
        for (auto skin : skins) {
            // a skin gets a contiguous set of entries in the joints LUT, which
            // are the indices of the corresponding joint matrices
            drawable.skinJointListBegin[skin] = drawable.jointLut.size();
            for (int i = 0; i < skin->jointCount(); ++ i) {
                int j = drawable.jointIndex(skin->joint(i));
                drawable.jointLut.push_back(j);
                drawable.jointInverseBinds.push_back(
                    skin->inverseBind(j)->asGL<glm::mat4>());
            }
        }
        SkeletonNode* parent = nullptr;
        node->accept(*this, parent);
    }

    SkeletonNode* current(SceneNode* self, SkeletonNode* parent) {
        if (drawable.jointIndices.find(self) == drawable.jointIndices.end())
            return parent;
        SkeletonNode cur { .parent = parent, .node = self, .transform = glm::mat4(1) };
        if (parent == nullptr)
            return &roots.emplace_back(std::move(cur));
        else
            return &parent->children.emplace_back(std::move(cur));
    }

    void visit(SceneNode* node, SkeletonNode* parent) { current(node, parent); }
    void visit(Transform* transform, SkeletonNode* parent) {
        auto cur = current(transform, parent);
        if (cur != nullptr) cur->transform *= transform->asGL<glm::mat4>();
    }
    void visit(ContainerBase* container, SkeletonNode* parent) {
        auto cur = current(container, parent);
        for (auto child : container->children)
            child->accept(*this, cur);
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
        BuildState buildData {.layout = &defaultShaderLayout};
        drawable.transparentsStart = build.transparents.size();
        drawable.drawCommands = node->accept<DrawCommandPtr>(*this, buildData);
        drawable.transparentsCount = build.transparents.size() - drawable.transparentsCount;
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
        int jointTableIndex = drawable.skinJointListBegin[skin];
        return std::make_unique<DrawSetPushConstant<int>>(
            &DefaultPushConstants::jointTableIndex, jointTableIndex);
    }

    DrawCommandPtr visit(Transform* transform, BuildState& pcs) {
        return std::make_unique<DrawTransform>(transform);
    }

    DrawCommandPtr visit(Texture* texture, BuildState& pcs) {
        int textureIndex = build.textureIndex(texture);
        return std::make_unique<DrawSetPushConstant<int>>(
            &DefaultPushConstants::textureIndex, textureIndex);
    }

    DrawCommandPtr visit(Material* material, BuildState& pcs) {
        int materialIndex = build.materialIndex(material);
        pcs.material = material;
        return std::make_unique<DrawSetPushConstant<int>>(
            &DefaultPushConstants::materialIndex, materialIndex);
    }

    DrawCommandPtr visit(Mesh* mesh, BuildState& pcs) {
        auto draw = std::make_unique<DrawMeshPlaceholder>();
        bool isTransparent =
            pcs.material != nullptr &&
            pcs.material->get<TransmissiveMaterial>() != nullptr;
        if (isTransparent) {
            auto bboxMin = glm::vec4(mesh->bbox[0][0], mesh->bbox[0][1],
                                     mesh->bbox[0][2], 1);
            auto bboxMax = glm::vec4(mesh->bbox[1][0], mesh->bbox[1][1],
                                     mesh->bbox[1][2], 1);
            int index = build.setTransparency(draw.get(), bboxMin, bboxMax);
            draw->transparent = TransparentObject {
                .index = index,
                .bboxMin = bboxMin,
                .bboxMax = bboxMax
            };
        }
        auto& vertexBindings = pcs.layout->vertexBindings;
        draw->vertexBuffers = std::vector<BufferRegion>(vertexBindings.size());
        draw->vertexBufferIndices = std::vector<int>(vertexBindings.size());
        for (auto vb : mesh->vertexBindings) {
            for (auto va : vb.attributes) {
                int binding = indexOf(vertexBindings, va.name);
                if (binding >= 0) {
                    int buf;
                    if (vb.stride != pcs.layout->vertexSizes[binding]) {
                        buf = build.bufferIndex(
                            vb.resource, vb.byteOffset, vb.stride,
                            vb.byteLength, pcs.layout->vertexSizes[binding]);
                        draw->vertexBuffers[binding] = {
                            .buffer = nullptr,
                            .byteOffset = 0,
                            .byteSize = (vb.byteLength / vb.stride) *
                                        pcs.layout->vertexSizes[binding],
                        };
                    } else {
                        buf = build.bufferIndex(vb.resource);
                        draw->vertexBuffers[binding] = {
                            .buffer = nullptr,
                            .byteOffset = vb.byteOffset,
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

struct RenderGraphBuilder::impl {
    RenderGraphBuildData build;
    std::vector<DrawableBuildData> drawables;

    impl(Scene* scene): build(scene) {}
};

HOTFISH_PUBLIC RenderGraphBuilder::RenderGraphBuilder(Scene* scene) :
    pImpl(std::make_unique<impl>(scene)) {
    for (auto horizon : scene->nodesOfType<Horizon>()) {
        pImpl->build.horizons.emplace_back(HorizonUniforms {
            .floorAltitude = horizon->floorAltitude,
            .fog = horizon->fog,
            .humidity = horizon->humidity,
            .timeOfDay = horizon->timeOfDay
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

HOTFISH_PUBLIC std::unique_ptr<RenderGraph> RenderGraphBuilder::create(
    ResourceGroup* parentResourceGroup, RenderPass* renderPass) {
    auto rgImpl = std::make_unique<RenderGraph::impl>(
        parentResourceGroup, renderPass);
    auto g = &rgImpl->resources;
    for (auto img : pImpl->build.images)
        g->images.push_back(g->rg->loadImage(img.data, img.size));
    if (g->images.size() == 0)
        g->images.push_back(g->rg->loadImage((char*)checker_png_data, checker_png_size));
    size_t materialsBytes = sizeof(PbrMaterial) * pImpl->build.pbrMaterials.size();
    g->materialsBuffer = g->rg->allocateBuffer(materialsBytes);
    g->materialsBuffer->setData(pImpl->build.pbrMaterials.begin(), pImpl->build.pbrMaterials.end());
    auto dsb = g->rg->addDescriptorSet();
    g->uniformBinding = dsb->addUniform<Uniforms>();
    dsb->addTextureArray(g->images);
    g->materialsBinding = dsb->addUniform(g->materialsBuffer);
    g->baseDescriptorSet = dsb->create();
    g->geometrySubpass = g->renderPass->addSubpass();
    auto pb = g->rg->addPipeline();
    pb->vertexShader(Shader(default_vert_spv_data, default_vert_spv_size));
    pb->fragmentShader(Shader(default_frag_spv_data, default_frag_spv_size));
    pb->addVertexBinding(0, DType::float32, {3});
    pb->addVertexBinding(1, DType::float32, {3});
    pb->addVertexBinding(2, DType::float32, {2});
    pb->addDescriptorSet(g->baseDescriptorSet);
    pb->addPushConstants<DefaultPushConstants>();
    g->defaultPipeline = pb->attach(g->geometrySubpass);
    std::vector<Buffer*> bufs;
    for (auto& b : pImpl->build.buffers) {
        if (b.stride == 0)
            bufs.push_back(g->createBuffer(pImpl->build.scene, b.resource));
        else
            bufs.push_back(g->createStridedBuffer(
                pImpl->build.scene, b.resource, b.byteOffset, b.stride,
                b.byteLength, b.elementSize));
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
        g->drawables.emplace_back(drawable);
    }
    std::unique_ptr<RenderGraph> result;
    result.reset(new RenderGraph(std::move(rgImpl)));
    return std::move(result);
}

} // namespace hotfish
