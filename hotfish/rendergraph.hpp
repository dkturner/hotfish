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
    float time;
};

/**
 * Light structure. LAYOUT MATTERS. Currently hard-coded in shaders.preamble.frag
 */
struct alignas(16) LightData {
    // 0: color & intensity
    glm::vec3 color;  // linear RGB
    float intensity;  // luminous intensity scalar (unitless or photometric if you prefer)

    // 1: world-space position or direction
    glm::vec3 pv; // POINT/SPOT position or normalized DIRECTIONAL direction
    float range;  // POINT/SPOT: max radius; DIRECTIONAL: unused (can be 0)

    // 2: spot parameters
    glm::vec3 dv;    // SPOT: normalized world-space direction
    float cosOuter;  // SPOT: cos(outer angle); others: 1

    // 3: precomputed falloff helpers
    float cosInner;       // SPOT
    float invAngleScale;  // SPOT: 1 / (cosInner - cosOuter), or 0 for a hard edge
    float invRange2;      // POINT/SPOT: inverse squared range, or 0 for unbounded
    std::uint32_t type_flags;      // lower bits: type; higher bits: feature flags

    // 4: shadowing / indexing
    std::uint32_t shadowIndex;  // index into shadow maps array, or ~0u if none
    std::uint32_t cookieIndex;  // index into cookie textures, or ~0u if none
    std::uint32_t _pad0;        // pad to 16B
    std::uint32_t _pad1;
};
static_assert(sizeof(LightData) == 80 && offsetof(LightData, intensity) == 12 &&
              offsetof(LightData, pv) == 16 && offsetof(LightData, dv) == 32 &&
              offsetof(LightData, cosInner) == 48 && offsetof(LightData, shadowIndex) == 64);

namespace hotfish::scene {

struct LightInstance {
    LightInstance(const Light& light, const glm::mat4& model) : data(light.data), model(model) {}

    LightData pack() const;

    std::shared_ptr<const LightParameters> data;
    glm::mat4 model;
};

} // namespace hotfish::scene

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

template <typename Item, typename Comparator>
inline int indexOf(const std::vector<Item>& vec, const Comparator& value) {
    for (int i = 0; i < vec.size(); ++i)
        if (vec[i] == value) return i;
    return -1;
}

enum class StructTypeId : uint32_t {
    uint32               = 0x000001,
    DrawSetMaterialIndex = 0x000011,
    DrawTransform        = 0x000012,
    DrawMesh             = 0x000013,
    DrawHorizon          = 0x000014,
    DrawSharedStateList  = 0x001001,
    DrawList             = 0x001002,
    BufferRegionRef      = 0x010000,
    BakedIdList          = 0x020000,
    BakedStructList      = 0x030000,
};

template <typename T> constexpr StructTypeId structTypeId() { return T::TypeId; }
template <> constexpr StructTypeId structTypeId<uint32_t>() { return StructTypeId::uint32; }

struct RenderResources;
struct RenderPassConfig;
struct SubpassConfig;

/**
 * Ref to a region of a buffer
 */
struct BufferRegionRef {
    static constexpr StructTypeId TypeId = StructTypeId::BufferRegionRef;
    static constexpr uint32_t external = UINT32_MAX;
    uint32_t bufgrp;
    uint32_t bufidx;

    BufferRegionRef() : bufgrp{}, bufidx{} {}
    BufferRegionRef(uint32_t group, uint32_t index) : bufgrp(group), bufidx(index) {}
};

/// @brief Render state
struct RgDrawState {
    int frameId;    ///< Frame-level
    float deltaT;   ///< Frame-level
    int bufset;  ///< Frame-level
    RenderPassConfig* curPass;  ///< Pass-level
    SubpassConfig* curSubpass;  ///< Pass-level
    BuiltinPushConstants pcs;             ///< Command-level
    hotfish::PrimitiveTopology topology;  ///< Command-level
    bool geometryPass;                    ///< Command-level
    bool pcsDirty;                        ///< Command-level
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

struct BakedIdList {
    static constexpr StructTypeId TypeId = StructTypeId::BakedIdList;
    uint32_t offset;
    uint32_t count;
};

struct BakedStructList {
    static constexpr StructTypeId TypeId = StructTypeId::BakedStructList;
    uint32_t type;
    uint32_t stride;
    uint32_t offset;
    uint32_t count;
};

class DrawCommand {
public:
    RenderResources* resources;
    DrawCommand(RenderResources* res) : resources(res) {}
    virtual ~DrawCommand() = default;
    virtual void draw(RgDrawState& state, DrawContext* dc) = 0;
    inline const BufferRegion& getBuffer(RgDrawState& state, const BufferRegionRef& ref) const;
};

using DrawCommandPtr = std::unique_ptr<DrawCommand>;
using DrawablePtr = std::unique_ptr<Drawable>;
using AnimationPtr = std::unique_ptr<Animation>;
using StreamPtr = std::unique_ptr<DataStream>;

class Hydrator {
public:
    RenderResources* resources;

    Hydrator(RenderResources* res) : resources(res) {}
    virtual ~Hydrator() = default;
    virtual BufferRegionRef getBufferRef(build_buffer_id id) = 0;
    virtual std::vector<DrawCommandPtr> getChildList(const BakedIdList& list) = 0;
    virtual const char* getStructData(const BakedStructList& list) = 0;
    template <typename T>
    const std::vector<T> getStructVector(const BakedStructList& list) {
        const char* ptr = getStructData(list);
        const T* typed = reinterpret_cast<T*>(ptr);
        return std::vector<T>(typed, typed + list.count);
    }
};

struct SubpassConfig {
    int subpassId;
    Subpass* subpass;
    Pipeline* pipeline;
    DescriptorSet* descriptorSet;
    DynamicGLSLStruct pushConstants;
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

struct RenderResources {
    std::unique_ptr<ResourceGroup> rg;
    RenderPassConfig outputPass;
    std::unordered_map<drawable_id, Drawable*> drawables;
    std::vector<DrawablePtr> drawableStore;
    std::unordered_map<animation_id, Animation*> animations;
    std::vector<AnimationPtr> animationStore;
    std::vector<std::unique_ptr<Rig>> rigStore;
    std::unordered_map<drawable_id, std::pair<size_t, size_t>> rigRanges;
    std::vector<Image*> images;
    std::vector<BufferGroup> bufgroups;
    std::vector<BufferRegion> externalBuffers;
    Uniforms uniforms;
    Size2D lastTargetSize;
    std::array<float, 2> projectionOffset{};
    std::vector<LightInstance> lights;
    std::vector<LightData> packedLights;
    std::vector<std::optional<std::chrono::high_resolution_clock::time_point>> lightFrameTimes;
    binding_t uniformBinding;   // set 0 binding 0
    binding_t lightsBinding;    // set 0 binding 1
    DescriptorSet* baseDescriptorSet;

    RenderResources(ResourceGroup* prg);
    ~RenderResources();
    void createBufferGroup(int grp, int n, const std::vector<size_t>& offsets);
    void initBufferGroup(int grp, const std::vector<StreamPtr>& streams);
    void updateProjection(DrawContext& frame, std::array<float, 2> offset);
    void updateLights(DrawContext& frame);
    void startDraw(DrawContext* dc, RgDrawState& state);
    void executeDraw(DrawContext* dc, class DrawCommand* command,
                     RgDrawState& state);
    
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

const BufferRegion& DrawCommand::getBuffer(RgDrawState& state, const BufferRegionRef& ref) const {
    if (ref.bufgrp == BufferRegionRef::external)
        return resources->externalBuffers[ref.bufidx];
    return resources->bufgroups[ref.bufgrp].sets[state.bufset][ref.bufidx];
}

using Clock = std::chrono::high_resolution_clock;
using Time = std::chrono::time_point<Clock>;

struct RenderGraph::impl {
    RenderResources resources;
    Time t0;

    impl(ResourceGroup* rg) : resources(rg), t0(Clock::now()) {}
};

class DrawableImpl : public hotfish::scene::Drawable {
public:
    RgDrawState initialState = {
        .pcs {
            .model = glm::mat4(1),
            .modelInv = glm::mat4(1),
            .materialIndex = 0,
        },
        .topology = PrimitiveTopology::TRIANGLE_LIST,
        .geometryPass = false,
        .pcsDirty = true,
        //.jointMatrices = nullptr,
    };
    DrawCommandPtr commands;
    RenderResources* rr;

    void draw(hotfish::DrawContext* context, const float transform[16]) override;
};

#endif // INC_HOTFISH_RENDERGRAPH_HPP
