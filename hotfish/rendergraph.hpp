#ifndef INC_HOTFISH_RENDERGRAPH_HPP
#define INC_HOTFISH_RENDERGRAPH_HPP

#define HOTFISH_SAUCE
#include <hotfish/scenegraph.hpp>
#include <hotfish/linalg.hpp>
#include "common.hpp"
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::linalg;


/**
 * Ref to a region of a buffer
 */
class BufferRegionRef {
    BufferRegion* m_data;
public:
    BufferRegionRef() : m_data(nullptr) {}
    BufferRegionRef(BufferRegion* region) : m_data(region) {}
    operator const BufferRegion& () const {
        if (m_data == nullptr)
            return BufferRegion::empty();
        return *m_data;
    }
};

typedef std::unique_ptr<BufferRegion> BufferRegionPtr;

/**
 * Uniform structs. LAYOUT MATTERS - don't alter without recalculating alignments.
 * Note this is currently hard-coded in shaders.preamble.frag
 */
struct Uniforms {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewInv;
    glm::mat4 projInv;
    float time;
};

/**
 * Light structure. LAYOUT MATTERS. Currently hard-coded in shaders.preamble.frag
 */
struct LightData {
    // 0: color & intensity
    glm::vec3 color;  // linear RGB
    float intensity;  // luminous intensity scalar (unitless or photometric if you prefer)

    // 1: position or direction (in VIEW space)
    glm::vec3 pv; // for POINT/SPOT: position (view space), for DIRECTIONAL:
                  // direction (view space, normalized)
    float range;  // POINT/SPOT: max radius; DIRECTIONAL: unused (can be 0)

    // 2: spot parameters
    glm::vec3 dv;    // SPOT: direction (view space, normalized); others: unused
    float cosOuter;  // SPOT: cos(outer angle); others: 1

    // 3: precomputed falloff helpers
    float cosInner;       // SPOT
    float invAngleScale;  // SPOT: 1/max(1e-4, cosInner - cosOuter)
    float invRange2;      // POINT/SPOT: 1 / max(1e-6, range*range)
    uint type_flags;      // lower bits: type; higher bits: feature flags

    // 4: shadowing / indexing
    uint shadowIndex;  // index into shadow maps array, or ~0u if none
    uint cookieIndex;  // index into cookie textures, or ~0u if none
    uint _pad0;        // pad to 16B
    uint _pad1;
};

template <typename Item, typename Comparator>
inline int indexOf(const std::vector<Item>& vec, const Comparator& value) {
    for (int i = 0; i < vec.size(); ++ i)
        if (vec[i] == value) return i;
    return -1;
}

struct BuiltinPushConstants {
    glm::mat4 model;
    glm::mat4 modelInv;
    int materialIndex;
};

struct DefaultPushConstants : BuiltinPushConstants {
    int textureIndex;
    int jointTableIndex;
};

inline StructureLayout defaultTechniqueParameters() {
    auto layout = StructureLayout();
    layout.add(glType<RGBA>(), "baseColorFactor");
    layout.add(glType<float>(), "roughnessFactor");
    layout.add(glType<float>(), "metallicFactor");
    layout.add(glType<int>(), "baseColorTexture");
    layout.add(glType<int>(), "metallicRoughnessTexture");
    return layout;
}

class RenderPassConfig;
class SubpassConfig;

struct RgDrawState {
    RenderPassConfig* curPass;
    SubpassConfig* curSubpass;
    BuiltinPushConstants pcs;
    hotfish::PrimitiveTopology topology;
    bool geometryPass;
    bool pcsDirty;
    glm::mat4* jointMatrices;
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

struct SubpassConfig {
    int subpassId;
    Subpass* subpass;
    Pipeline* pipeline;
    DescriptorSet* descriptorSet;
    DynamicStruct pushConstants;
    binding_t materialsBinding;    // always set 1 binding 0
    binding_t jointsMatrixBinding; // will become dynamic
    binding_t jointsLutBinding;    // will become dynamic
    binding_t jointsIbBinding;     // will become dynamic
    Buffer* materialsBuffer;
};

struct RenderPassConfig {
    RenderPass * renderPass;
    std::vector<SubpassConfig> subpasses;
};

struct RenderResources {
    std::unique_ptr<ResourceGroup> rg;
    RenderPassConfig outputPass;
    std::vector<Drawable*> drawables;
    std::vector<Image*> images;
    std::vector<BufferRegionPtr> bufRefs;
    Uniforms uniforms;
    Size2D lastWindowSize;
    binding_t uniformBinding;   // set 0 binding 1
    binding_t lightsBinding;    // set 0 binding 2
    binding_t texturesBinding;  // set 0 binding 3
    DescriptorSet* baseDescriptorSet;

    RenderResources(ResourceGroup* prg);
    ~RenderResources();
    Buffer* createBuffer(std::size_t size);
    void startDraw(DrawContext* dc, RgDrawState& state);
    void executeDraw(DrawContext* dc, class DrawCommand* command,
                     RgDrawState& state);
};

using Clock = std::chrono::high_resolution_clock;
using Time = std::chrono::time_point<Clock>;

struct RenderGraph::impl {
    RenderResources resources;
    Time t0;

    impl(ResourceGroup* rg) : resources(rg), t0(Clock::now()) {}
};

struct Drawable::impl {
    RgDrawState initialState{
        .pcs {
            .model = glm::mat4(1),
            .modelInv = glm::mat4(1),
            .materialIndex = 0,
        },
        .topology = TRIANGLE_LIST,
        .geometryPass = false,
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
