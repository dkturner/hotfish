#ifndef INC_HOTFISH_RENDERGRAPH_HPP
#define INC_HOTFISH_RENDERGRAPH_HPP

#define HOTFISH_SAUCE
#include <hotfish/scenegraph.hpp>

#include "common.hpp"
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

using namespace hotfish;
using namespace hotfish::scene;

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
    float scale;
    int floorPattern;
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

struct DefaultPushConstants {
    glm::mat4 model;
    int textureIndex;
    int materialIndex;
    int jointTableIndex;
};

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

struct RgDrawState {
    DefaultPushConstants pcs;
    hotfish::PrimitiveTopology topology;
    bool geometryPass;
    bool pcsDirty;
    std::vector<TransparentObjectPassInfo>* topi;
    glm::mat4* jointMatrices;
};

struct ShaderLayout {
    std::vector<std::string_view> vertexBindings;
    std::vector<hotfish::DType> vertexTypes;
    std::vector<int> vertexElementCounts;
};

namespace hotfish {
namespace scene {
struct RigNode {
    RigNode* parent;
    int jointMatrixIndex;
    glm::mat4 MinvMjoint;
    glm::mat4 animation;
    std::list<RigNode> children;
};
}
}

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

class DrawCommand {
   public:
    virtual ~DrawCommand() = default;
    virtual void draw(RgDrawState& state, DrawContext* dc) = 0;
};

using DrawCommandPtr = std::unique_ptr<DrawCommand>;

struct TransparencyPass;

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
    binding_t jointsMatrixBinding;
    binding_t jointsLutBinding;
    binding_t jointsIbBinding;
    Buffer* materialsBuffer;
    TransparencyPass* transparencyPasses;
    DrawCache<std::vector<TransparentObjectPassInfo>> topiCache;
    int transparentCount;
    Pipeline* copyPixels;
    DescriptorSet* copyPixelsDs;

    RenderResources(ResourceGroup* prg, RenderPass* rp);
    ~RenderResources();
    Buffer* createBuffer(Scene* scene, resource_t resource);
    Buffer* createStridedBuffer(Scene* scene, resource_t resource,
                                size_t offset, size_t stride, size_t byteLength,
                                DType sourceDType, size_t sourceDim,
                                DType targetDType, size_t targetDim);
    void drawBackground(int horizonIdx, DrawContext* dc);
    void startDraw(DrawContext* dc, RgDrawState& state);
    void executeDraw(DrawContext* dc, class DrawCommand* command,
                     RgDrawState& state);
    TransparencyPass* addTransparentPasses(int objectCount);
    void buildHorizonPipeline();
};

using Clock = std::chrono::high_resolution_clock;
using Time = std::chrono::time_point<Clock>;

struct RenderGraph::impl {
    RenderResources resources;
    Time t0;

    impl(ResourceGroup* rg, RenderPass* rp) : resources(rg, rp), t0(Clock::now()) {}
};

struct Drawable::impl {
    RgDrawState initialState{
        .pcs{
            .model = glm::mat4(1.0f),
            .textureIndex = -1,
            .materialIndex = 0,
            .jointTableIndex = -1,
        },
        .topology = TRIANGLE_LIST,
        .geometryPass = true,
        .pcsDirty = true,
        .jointMatrices = nullptr,
    };
    DrawCommandPtr commands;
    std::list<RigNode> rigRoots;
    std::unordered_map<joint_id, Joint> joints;
    RenderResources* rr;

    void initBones() {
        for (auto& node : rigRoots)
            initBones(node);
    }

    void initBones(RigNode& node) {
        joints.emplace(node.jointMatrixIndex, Joint(&node));
        for (auto& child : node.children)
            initBones(child);
    }
};

#endif // INC_HOTFISH_RENDERGRAPH_HPP
