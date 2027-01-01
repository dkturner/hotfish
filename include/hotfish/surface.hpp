// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <hotfish/vertex.hpp>

namespace hotfish::physics {
using Edge = std::array<uint32_t, 2>;
using Face = std::array<uint32_t, 3>;
using Triangles = std::vector<Face>;
using Segments = std::vector<Edge>;
class SurfaceIndex;
/// GPU topology shared by triangle surfaces and rod strands.
struct SurfaceTopology {
    ResourceGroup& resources;
    Face counts{};
    Edge offsets{};
    std::unique_ptr<tensor::Tensor> topology;

protected:
    explicit SurfaceTopology(ResourceGroup& r) : resources(r) {}
};

class Surface : public SurfaceTopology {
public:
    HOTFISH_PUBLIC Surface(ResourceGroup&, const std::vector<Vec3>& rest, Triangles faces, Segments segments = {});
    /// A scalar radius specifies the separation at which contact begins.
    HOTFISH_PUBLIC SurfaceIndex index(tensor::Tensor& state, float radius, uint32_t cacheCapacity = 64,
                                      float floor = -INFINITY, std::optional<float> queryRadius = {});
    /// Interpolate each side's vertex radii at the closest points and add them.
    HOTFISH_PUBLIC SurfaceIndex index(tensor::Tensor& state, const std::vector<float>& radii,
                                      uint32_t cacheCapacity = 64, float floor = -INFINITY,
                                      std::optional<float> queryRadius = {});
};

/// Divide and Truncate for initially disjoint surfaces.
struct DAT {
    enum Mode { planar, isotropic };
    Mode mode;
    float relaxation;
    HOTFISH_PUBLIC DAT(Mode mode = planar, float relaxation = .9f);
};

struct Features {
    tensor::Expr vertices, weights, delta, mollifier;
    HOTFISH_PUBLIC tensor::Expr relative(tensor::Expr displacement) const;
    HOTFISH_PUBLIC VertexBlock accumulate(VertexBlock, uint32_t size) const;
};

struct ContactPairs {
    tensor::TensorView count, vertices, geometry;
    uint32_t capacity() const { return vertices.shape().at(0); }
    HOTFISH_PUBLIC Features read(tensor::StreamGraph&) const;
};

/// Keep the topology and state alive for the index and all its bound sequences.
class SurfaceIndex {
public:
    SurfaceTopology& surface;
    tensor::Tensor& state;
    float radius, queryRadius, floor;
    uint32_t capacity;
    Edge leaves;
    Buffer *hierarchy, *cache;
    std::unique_ptr<tensor::Tensor> blocks, reference, squaredDistances;
    HOTFISH_PUBLIC SurfaceIndex(SurfaceTopology&, tensor::Tensor& state, float radius, uint32_t cacheCapacity = 64,
                                float floor = -INFINITY, std::optional<float> queryRadius = {});
    HOTFISH_PUBLIC SurfaceIndex(SurfaceTopology&, tensor::Tensor& state, const std::vector<float>& radii,
                                uint32_t cacheCapacity = 64, float floor = -INFINITY,
                                std::optional<float> queryRadius = {});
    /// Contact separation for each pair. A uniform index returns a scalar.
    HOTFISH_PUBLIC tensor::Expr contactDistance(tensor::StreamGraph&, const Features&) const;
    HOTFISH_PUBLIC tensor::Sequence contacts(tensor::Tensor& previous, float dt, NormalBarrier,
                                             std::optional<Coulomb> friction = {});
    HOTFISH_PUBLIC ContactPairs contactBlocks(tensor::StreamGraph&, tensor::Tensor& previous, float dt, NormalBarrier,
                                              std::optional<Coulomb> friction, uint32_t capacity);
    HOTFISH_PUBLIC ContactPairs pairs(tensor::StreamGraph&, uint32_t capacity, bool vertexFace = true,
                                      bool edgeEdge = true, bool ogc = false, bool differentiable = false);
    HOTFISH_PUBLIC tensor::Sequence bounds(tensor::Tensor* updates = nullptr);
    HOTFISH_PUBLIC tensor::Sequence commit(tensor::Tensor& candidate);
    HOTFISH_PUBLIC tensor::Sequence truncate(tensor::Tensor& candidate, DAT dat = {});

private:
    // Shared scratch is overwritten by each query, like the hierarchy and cache.
    std::unique_ptr<tensor::Tensor> vertexRadii;
    Buffer* contactSums = nullptr;
    Buffer *fractions = nullptr, *isolatedDistances = nullptr, *isolatedReference = nullptr;
    ComputePipeline *proximity = nullptr, *emitPairs = nullptr, *truncatePipeline = nullptr, *adjoint = nullptr;
    // Values shared with the proximity and DAT shaders.
    enum Mode : uint32_t {
        contactsMode,
        boundsMode,
        partialBounds,
        pairsMode,
        ogcMode,
        planarDAT,
        isotropicDAT,
        commitOnly,
        orderedContacts
    };
    tensor::Sequence query(Mode mode, tensor::Tensor* updates = nullptr, tensor::Tensor* previous = nullptr,
                           std::array<float, 4> law = {}, ContactPairs* pairs = nullptr, bool vf = true, bool ee = true,
                           bool isolated = false, std::optional<DAT> dat = {});
};

/// A fused forward sequence and its graph reverse rule. Use appendTo()
/// to register both with a graph, or run() for a forward-only update.
struct Sweep : tensor::Sequence {
    tensor::StageRule rule;
    void appendTo(tensor::StreamGraph& graph, uint32_t count = 1) const { graph.stageWithVJP(*this, rule, count); }
};

HOTFISH_PUBLIC Sweep springSweep(ResourceGroup&, tensor::Tensor& state, tensor::Tensor& previous,
                                 tensor::Tensor& inertia, tensor::Tensor& neighbors, tensor::Tensor& material,
                                 const tensor::Coloring&, tensor::Tensor& blocks, float dt,
                                 tensor::Tensor* reference = nullptr, tensor::Tensor* squaredDistances = nullptr,
                                 float floor = -INFINITY, float floorFriction = 0);
/// Extensible Cosserat strands. Frames are transported along consecutive edges.
class Rods : public SurfaceTopology {
    std::unique_ptr<tensor::Tensor> links, measures;
    std::vector<Edge> vertices, segments;
    ComputePipeline *forwardPipeline = nullptr, *backwardPipeline = nullptr;
    Sweep sweep(tensor::Tensor&, tensor::Tensor&, float, tensor::Tensor*, bool, uint32_t);

public:
    Segments edges;
    std::unique_ptr<tensor::Tensor> positions, orientations, restOrientations, material;
    HOTFISH_PUBLIC Rods(ResourceGroup&, const std::vector<Vec3>& rest, std::optional<Segments> edges = {},
                        float stretch = 100, float bend = .001f, float density = .1f, std::vector<uint32_t> pinned = {},
                        std::vector<uint32_t> fixedFrames = {});
    HOTFISH_PUBLIC void setPose(const std::vector<Vec3>&);
    HOTFISH_PUBLIC float stretch() const;
    HOTFISH_PUBLIC void setStretch(float);
    HOTFISH_PUBLIC float bend() const;
    HOTFISH_PUBLIC void setBend(float);
    HOTFISH_PUBLIC SurfaceIndex index(float radius, uint32_t cacheCapacity = 64, float floor = -INFINITY,
                                      std::optional<float> queryRadius = {});
    HOTFISH_PUBLIC Sweep positionSweep(tensor::Tensor& target, float dt, tensor::Tensor* trial = nullptr,
                                       tensor::Tensor* blocks = nullptr);
    HOTFISH_PUBLIC Sweep orientationSweep(uint32_t refinements = 0);
};

struct DistanceField {
    uint32_t joint;
    geom::SignedDistanceField grid;
    HOTFISH_PUBLIC std::pair<Vec3, Vec3> bounds() const;
};

using Poses = std::vector<std::vector<linalg::Mat4f>>;
class SDFCollection {
    friend class SurfaceProjection;
    struct Slot {
        Buffer *poses, *candidates;
        size_t steps = 0;
        uint32_t count = 0;
        bool floorOnly = false;
    };
    std::vector<Slot> slots;
    Buffer *grids, *samples;

public:
    Device& window;
    std::vector<DistanceField> fields;
    uint32_t maxSubsteps;
    std::optional<std::array<Vec3, 2>> region;
    HOTFISH_PUBLIC SDFCollection(Device&, std::vector<DistanceField>, uint32_t maxSubsteps,
                                 std::optional<std::array<Vec3, 2>> region = {});
    HOTFISH_PUBLIC void prepare(uint32_t slot, const Poses& poses, bool floorOnly = false);
};

class SurfaceProjection {
    tensor::TensorView positions, velocities, predicted;
    Buffer *links, *scratch;
    uint32_t featureCount;
    ComputePipeline* pipeline;

public:
    SDFCollection& collection;
    float clearance, floor, friction;
    /// Coulomb coefficient on the horizontal floor. Zero preserves free sliding.
    float floorFriction = 0;
    /// Horizontal floor velocity in simulation coordinates, in metres per second.
    std::array<float, 2> floorVelocity{};
    HOTFISH_PUBLIC SurfaceProjection(SDFCollection&, const Triangles&, tensor::TensorView positions,
                                     tensor::TensorView velocities, tensor::TensorView predicted, float clearance,
                                     float floor = -INFINITY, float friction = .4f, const Segments& segments = {});
    HOTFISH_PUBLIC tensor::Sequence stage(uint32_t slot, uint32_t step, float dt) const;
    void record(DrawContext& frame, uint32_t step, float dt) const { stage(frame.frameSlot(), step, dt).record(frame); }
};
}  // namespace hotfish::physics
