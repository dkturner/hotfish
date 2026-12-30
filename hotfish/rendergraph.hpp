// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_RENDERGRAPH_HPP
#define INC_HOTFISH_RENDERGRAPH_HPP

#define HOTFISH_SAUCE
#include <hotfish/scenegraph.hpp>
#include <hotfish/linalg.hpp>
#include <cstdint>
#include "common.hpp"
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include "scene_animation.hpp"

using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::linalg;

/**
 * Uniform structs. LAYOUT MATTERS - don't alter without recalculating alignments.
 * Note this is currently hard-coded in shaders.preamble.frag
 */
struct Uniforms {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewInv;
    glm::mat4 projInv;
    float time = 0;
    float intensity = 0;
    float rotation = 0;
    float maxLod = 0;
    glm::vec2 inverseExtent{};
    float depthBias = 0;
    float slopeBias = 0;
    int32_t filterRadius = 0;
    float shadowSize = 0;
    float ssaoStrength = 0;
    float ssaoRadius = 0;
    glm::vec4 cascadeEnds{};
    glm::vec4 cascadeBlendStarts{};
    bool operator==(const Uniforms&) const = default;
};
static_assert(offsetof(Uniforms, cascadeEnds) == 304 && sizeof(Uniforms) == 336);

/**
 * Light structure. LAYOUT MATTERS. Currently hard-coded in shaders.preamble.frag
 */
struct alignas(16) LightData {
    // 0: color & intensity
    glm::vec3 color;  // linear RGB
    float intensity;  // luminous intensity scalar (unitless or photometric if you prefer)

    // 1: world-space position or direction
    glm::vec3 pv; // POINT/SPOT/AREA position or normalized DIRECTIONAL direction
    float range;  // POINT/SPOT: max radius; DIRECTIONAL: unused (can be 0)

    // 2: spot parameters
    glm::vec3 dv;    // SPOT/AREA: normalized world-space direction
    float cosOuter;  // SPOT: cos(outer angle); others: 1

    // 3: precomputed falloff helpers
    float cosInner;       // SPOT
    float invAngleScale;  // SPOT: 1 / (cosInner - cosOuter), or 0 for a hard edge
    float invRange2;      // POINT/SPOT/AREA: inverse squared range, or 0 for unbounded
    std::uint32_t type_flags;      // lower bits: type; higher bits: feature flags

    // 4: shadowing / indexing
    std::uint32_t shadowIndex;  // index into shadow maps array, or ~0u if none
    std::uint32_t cookieIndex;  // index into cookie textures, or ~0u if none
    float radius2;              // POINT/SPOT/AREA: squared radius of the emitting surface
    std::uint32_t cascadeCount;
};
static_assert(sizeof(LightData) == 80 && offsetof(LightData, intensity) == 12 &&
              offsetof(LightData, pv) == 16 && offsetof(LightData, dv) == 32 &&
              offsetof(LightData, cosInner) == 48 && offsetof(LightData, shadowIndex) == 64 &&
              offsetof(LightData, radius2) == 72);

namespace hotfish::scene {

struct LightInstance {
    LightInstance(const Light& light, const glm::mat4& model) : data(light.data), model(model), node(&light) {}

    LightData pack() const;

    std::shared_ptr<const LightParameters> data;
    glm::mat4 model;
    const Light* node;
};

} // namespace hotfish::scene

// Matches shader::PipelineConfiguration::builtIn().
struct BuiltinPushConstants {
    glm::mat4 model;
    glm::mat4 modelInv;
    int materialIndex;
    int32_t objectId = 0;
};

template <typename Item, typename Comparator>
inline int indexOf(const std::vector<Item>& vec, const Comparator& value) {
    for (int i = 0; i < vec.size(); ++i)
        if (vec[i] == value) return i;
    return -1;
}

struct RenderResources;

/**
 * Ref to a region of a buffer
 */
struct BufferRegionRef {
    static constexpr uint32_t external = UINT32_MAX;
    uint32_t bufgrp;
    uint32_t bufidx;

    BufferRegionRef() : bufgrp{}, bufidx{} {}
    BufferRegionRef(uint32_t group, uint32_t index) : bufgrp(group), bufidx(index) {}
};

// deprecated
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

typedef uint32_t build_buffer_id;

using AnimationPtr = std::unique_ptr<Animation>;
using StreamPtr = std::unique_ptr<DataStream>;

/// A graphics pipeline for one technique, and its materials. Solid techniques draw into the scene
/// subpass, and blended ones into the translucent subpass.
struct TechniqueConfig {
    Pipeline* pipeline;
    Pipeline* motion = nullptr;
    DescriptorSet* descriptorSet;
    binding_t materialsBinding;    // always set 1 binding 0
    Buffer* materialsBuffer;
    bool blended = false;
    bool castsShadows = true;
    std::vector<Pipeline*> maskedCasters;  // one per light pass
};

struct RenderPassConfig {
    RenderPass* renderPass;
    Subpass* subpass;  // the subpass that every solid technique draws into, once there is one
    Subpass* gbuffer = nullptr;
    Subpass* translucent = nullptr;  // the later subpass for blended techniques, if the graph has any
    Subpass* view = nullptr;  // the last subpass, which applies the view transform, if the graph has one
};

/// The view subpass reads the scene's float color and writes display colors through the view transform.
struct ViewPass {
    ViewSettings settings;
    Pipeline* pipeline = nullptr;  // none without a view transform
    DescriptorSet* inputs = nullptr;
    int samples = 1;
};

void checkEnvironment(EnvironmentSettings settings);
void _checkViewSettings(const ViewSettings& settings);

struct ViewPushConstants {
    int32_t transform;
    float exposure;
    float inverseGamma;
    int32_t samples;
};

/// Where a material's parameters live: its technique's pipeline, and its index in that technique's materials.
struct MaterialSlot {
    uint32_t technique;
    int32_t index;
};

/// Identifies the vertex buffers a mesh needs: their layout depends on the technique, and a skin has its own outputs.
struct MeshKey {
    const Mesh* mesh;
    const Technique* technique;
    int rig;

    bool operator==(const MeshKey&) const = default;
};

struct MeshKeyHash {
    size_t operator()(const MeshKey& key) const noexcept {
        auto hash = std::hash<const void*>{}(key.mesh);
        hash = hash * 31 + std::hash<const void*>{}(key.technique);
        return hash * 31 + std::hash<int>{}(key.rig);
    }
};

/// Buffers and counts to draw one mesh. Every draw item of the same key shares them.
template <typename BufferId>
struct MeshBuffers {
    std::vector<BufferId> vertexBuffers;  // by vertex input location
    BufferId indexBuffer;
    DType indexDType;
    uint32_t indexCount;
    PrimitiveTopology topology;
    glm::vec3 center{0.0f};  // of the mesh's bounding box, to sort translucent draws
    int positionBinding = -1;
    bool dynamicBounds = false;
    std::optional<std::array<glm::vec3, 2>> bounds;
};

/// One draw in a drawable's flattened list.
struct DrawItem {
    static constexpr int32_t horizon = -1;
    glm::mat4 model;         // relative to the drawable's root
    uint32_t technique;      // index into RenderResources::techniques
    int32_t materialIndex;   // index into the technique's materials
    int32_t mesh;            // index into RenderResources::meshes, or `horizon` for a full screen triangle
};

/// Supplies the GPU resources for the scene nodes met while flattening a scene into draw items.
class DrawResolver {
public:
    virtual ~DrawResolver() = default;
    virtual MaterialSlot material(Material* material) = 0;
    /// The default technique and material, for a mesh drawn without a material.
    virtual MaterialSlot defaultMaterial() = 0;
    /// The rig that skins meshes inside a skinned scope, called on each visit of the scope.
    virtual int rig(Apply* scope) = 0;
    virtual int32_t mesh(Mesh* mesh, Technique* technique, int rig) = 0;
    virtual void light(Light* light, const glm::mat4& model) = 0;
};

/// A drawable's draws, sorted by technique so each pipeline is bound once,
/// and the nodes whose changes make the list stale.
struct FlatDrawList {
    std::vector<DrawItem> items;
    std::vector<const SceneNode*> dependencies;
};

/// Walk a scene from `root` once, resolving resources as nodes are met.
FlatDrawList flattenScene(SceneNode* root, DrawResolver& resolver, const AnimationSamples* animation = nullptr);

/// The use of a rig by one visit of a skinned scope, in the order a drawable visits its scopes.
struct RigUse {
    const Apply* scope;
    const Skin* skin;
    const MorphWeights* morph;
    size_t rig;
};

class DrawableImpl;

struct RenderResources;

enum class BufferUpdateModel {
    Static,
    FrameSync,
    Async
};

///
///  Buffering arrangement example:
///
///   Group 0 (Static)       +--->  Set 0 (frame 1)  }
///       Static             +--->  Set 1 (frame 2)  } ---->  [ Region ] [     Region      ] [  Region  ]
///                          +--->  Set 2 (texbuf)   }
///
///   Group 1 (FrameSync)    +--->  Set 0 (frame 1)  -----> [Region] [Region] [Region]
///                          +--->  Set 1 (frame 2)  }
///                          +--->  Set 2 (texbuf)   }----> [Region] [Region] [Region]
///
///   Group 2 (Async)        +--->  Set 0 (frame 1)  -----> [R1][R2][R3]
///                          +--->  Set 1 (frame 2)  -----> [R1][R2][R3]
///                          +--->  Set 2 (texbuf)   -----> [R1][R2][R3]
///
/// Each group will lay out its regions exactly the same, but it may have different copies of this
/// structure for each set depending on what the set is used for.
///

struct BufferGroup {
    BufferUpdateModel model;
    BufferUsage usage;
    std::size_t size;
    std::vector<BufferRegion*> sets;
    std::vector<std::unique_ptr<BufferRegion[]>> rstore;
    // TODO: TimedBuffer carousels
};

using Clock = std::chrono::high_resolution_clock;
using Time = std::chrono::time_point<Clock>;

struct CameraTransition {
    Time start;
    float seconds;
    glm::vec3 fromPosition, toPosition;
    glm::quat fromRotation, toRotation;
    glm::mat4 targetView;
    float progress = 0;
};

struct RenderResources : std::enable_shared_from_this<RenderResources> {
    ShadowSettings shadowSettings;
    struct CasterPush {
        glm::mat4 model;
        uint32_t light;
        int32_t materialIndex;
    };
    struct BoundsPush {
        glm::mat4 model;
        uint32_t offset;
        uint32_t count;
    };
    struct FitPush {
        glm::mat4 view;
        glm::vec4 low;
        glm::vec4 high;
        float cone;
        float range;
        uint32_t index;
        uint32_t dynamic;
        glm::vec4 cascade; // snapped light-space centre, radius and unused padding
    };
    static_assert(sizeof(FitPush) == 128);
    struct ShadowMap {
        std::optional<size_t> light; // Empty for the camera depth pass.
        uint32_t cascade;
        Subpass* subpass;
        Pipeline* pipeline;
    };
    struct ShadowBatch {
        std::vector<DrawItem> draws;
        std::array<glm::vec4, 4> cascadeSpheres{};
        std::optional<glm::mat4> cameraProjection;
    };
    std::unique_ptr<ResourceGroup> rg;
    RenderPassConfig outputPass;
    ShadowMode shadowMode = ShadowMode::perLight;
    Pipeline* deferredLighting = nullptr;
    DescriptorSet* gbufferInputs = nullptr;
    std::optional<size_t> shadowBase;
    std::vector<ShadowMap> shadowMaps;
    std::optional<size_t> cameraDepth;
    void updateCascades(ShadowBatch& batch);
    DescriptorSet* shadowMatrices = nullptr;
    DescriptorSet* casterInputs = nullptr;
    Buffer* shadowBounds = nullptr;
    Buffer* shadowTransforms = nullptr;
    ComputePipeline* reduceBounds = nullptr;
    ComputePipeline* fitShadow = nullptr;
    std::weak_ptr<ShadowBatch> shadowBatch;
    ViewPass view;
    EnvironmentSettings environmentSettings;
    std::array<Image*, 3> environment{};
    Pipeline* sky = nullptr;
    PostProcessing effects;
    struct PostPass;
    std::shared_ptr<PostPass> post;
    RenderPass* destination = nullptr;
    Subpass* motionPass = nullptr;
    void buildPost();
    void prepareDeformedMotion();
    void trackMotion(const DrawableImpl& drawable, const glm::mat4& root);
    void drawMotion(DrawContext& frame, const DrawItem& item, const glm::mat4& previousFromWorld);
    void beginPost(IDrawContext& frame);
    Uniforms jitteredCamera() const;
    void resetHistory();
    std::vector<TechniqueConfig> techniques;
    std::unordered_map<const Technique*, uint32_t> techniqueSlots;  // nullptr is the default technique
    std::unordered_map<const Material*, std::pair<MaterialSlot, const Technique*>> materials;
    std::vector<MeshBuffers<BufferRegionRef>> meshes;
    std::unordered_map<MeshKey, int32_t, MeshKeyHash> meshSlots;
    std::shared_ptr<const SceneRevision> sceneRevision;
    std::unordered_map<drawable_id, Drawable*> drawables;
    std::vector<std::unique_ptr<DrawableImpl>> drawableStore;
    std::unordered_map<animation_id, Animation*> animations;
    std::vector<AnimationPtr> animationStore;
    std::vector<std::unique_ptr<Rig>> rigStore;
    std::vector<Image*> images;
    std::vector<BufferGroup> bufgroups;
    std::vector<BufferRegion> externalBuffers;
    std::vector<SensorChannel> sensorChannels;
    struct SensorView {
        DescriptorSet* descriptors;
        Uniforms camera;
    };
    std::vector<SensorView> sensorViews;
    Time sensorTime{};
    size_t usedViews = 0;
    Uniforms uniforms;
    std::optional<CameraTransition> cameraTransition;
    std::optional<CameraProjection> lens;
    Size2D lastTargetSize;
    std::array<float, 2> projectionOffset{};
    std::vector<LightInstance> lights;
    std::vector<LightData> packedLights;
    std::vector<std::optional<std::chrono::high_resolution_clock::time_point>> lightFrameTimes;
    binding_t uniformBinding;   // set 0 binding 0
    binding_t lightsBinding;    // set 0 binding 1
    DescriptorSet* baseDescriptorSet = nullptr;

    RenderResources(ResourceGroup* prg);
    ~RenderResources();
    void createBufferGroup(int grp, int n, const std::vector<size_t>& offsets);
    void initBufferGroup(int grp, const std::vector<StreamPtr>& streams);
    void setView(const glm::mat4& view);
    void updateCamera(Time timestamp);
    void updateProjection(DrawContext& frame, std::array<float, 2> offset);
    DescriptorSet* createBaseDescriptorSet();
    void selectSensorView(DrawContext& frame);
    void updateLights(DrawContext& frame);
    /// Record the view subpass, once in each instance of the render pass.
    void drawView(DrawContext& frame);
    void setShadowSettings(ShadowSettings settings);
    void startDraw(DrawContext* dc);
    /// Bring a drawable's list up to date with its scene.
    void sync(DrawableImpl& drawable);
    void refresh(DrawableImpl& drawable);
    void draw(DrawContext* dc, const DrawableImpl& drawable, const glm::mat4& root);

    const BufferRegion& region(const BufferRegionRef& ref, int bufset) const {
        if (ref.bufgrp == BufferRegionRef::external)
            return externalBuffers[ref.bufidx];
        return bufgroups[ref.bufgrp].sets[bufset][ref.bufidx];
    }

private:
    struct DrawState;
    void drawItem(DrawContext* dc, DrawState& state, const DrawItem& item, const glm::mat4& model,
                  const glm::mat4* previousFromWorld = nullptr);
    void deferDraw(IDrawContext& dc, float depth, DrawItem item);
    void beginShadows(IDrawContext& frame);
    void recordShadows(DrawContext& frame, const ShadowBatch& batch);
    std::vector<BufferRegion> vertexRegions;  // scratch for binding a mesh's vertex buffers
};

std::vector<BufferRegion> createBufferStorage(ResourceGroup*, size_t, BufferUpdateModel, BufferUsage);

class FrameAnimation final : public Animation {
public:
    FrameAnimation(Device* device, std::vector<BufferRegion> slots)
        : device(device), slots(std::move(slots)) {}

    BufferRegion region(DrawContext& frame) const;

private:
    BufferRegion acquireWriteBuffer(DrawContext* frame) override;
    void releaseWriteBuffer(const BufferRegion&) override {}
    Device* device;
    std::vector<BufferRegion> slots;
};

struct RenderGraph::impl {
    std::shared_ptr<RenderResources> resources;
    Time t0;

    impl(ResourceGroup* rg) : resources(std::make_shared<RenderResources>(rg)), t0(Clock::now()) {}
};

/// A drawable's cached draw list. It is rebuilt from the scene when a node it was built from changes.
class DrawableImpl : public hotfish::scene::Drawable {
public:
    RenderResources* rr = nullptr;
    SceneNode* root = nullptr;
    std::vector<DrawItem> items;
    std::vector<const SceneNode*> dependencies;
    std::uint64_t revision = 0;  // scene revision the list is current with
    std::vector<RigUse> rigs;
    std::shared_ptr<const AnimationSamples> animation;
    std::optional<Time> lastDraw;
    size_t firstLight = 0;  // the drawable's lights in RenderResources::lights
    size_t lightCount = 0;

    void draw(hotfish::DrawContext* context, const float transform[16]) override;
};

#endif // INC_HOTFISH_RENDERGRAPH_HPP
