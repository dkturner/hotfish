// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Physics model declarations and GPU simulation worlds.

#ifndef INC_HOTFISH_PHYSICS_HPP
#define INC_HOTFISH_PHYSICS_HPP

#include <array>
#include <functional>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include <hotfish/geometry.hpp>
#include <hotfish/tensor.hpp>

/// Rigid and deformable body simulation. See [Drop a sphere onto a plane](physics.md).
namespace hotfish::physics {

/// Negative energy gradient and symmetric Hessian in xx,xy,xz,yy,yz,zz order.
struct VertexBlock {
    tensor::Expr force, hessian;
    HOTFISH_PUBLIC VertexBlock operator+(const VertexBlock&) const;
    HOTFISH_PUBLIC tensor::Expr solve() const;
    HOTFISH_PUBLIC VertexBlock scatter(const tensor::Expr& vertices, uint32_t size) const;
    HOTFISH_PUBLIC tensor::Expr packed() const;
    static HOTFISH_PUBLIC VertexBlock unpack(const tensor::Expr& rows);
};

/// Moving field projection with nine bindings and a 64-byte step.
HOTFISH_PUBLIC ComputePipeline* surfaceSdfPipeline(ResourceGroup& resources);

/// Build and cache point neighbourhoods for tensor interaction laws.
HOTFISH_PUBLIC ComputePipeline* candidatePipeline(ResourceGroup& resources);
HOTFISH_PUBLIC ComputePipeline* particlePipeline(ResourceGroup& resources);

/// Refittable surface queries with nine bindings and an 80-byte step.
HOTFISH_PUBLIC ComputePipeline* proximityPipeline(ResourceGroup& resources, bool emitPairs);

/// Reverse the continuous closest-feature data in a packed contact pair list.
HOTFISH_PUBLIC ComputePipeline* pairAdjointPipeline(ResourceGroup& resources);

/// Divide and Truncate surface updates with nine bindings and an 84-byte step.
HOTFISH_PUBLIC ComputePipeline* datPipeline(ResourceGroup& resources);

/// Colored Cosserat position and material frame sweeps.
HOTFISH_PUBLIC ComputePipeline* rodPipeline(ResourceGroup& resources, bool backward = false);

/// Colored spring solve with nine bindings and a 28-byte step.
HOTFISH_PUBLIC ComputePipeline* vertexPipeline(ResourceGroup& resources);

using Vec3 = std::array<float, 3>;
using Quaternion = std::array<float, 4>;
using Tetrahedron = std::array<uint32_t, 4>;

/// Pose in metres with an XYZW quaternion.
struct Pose {
    Vec3 position{};
    Quaternion orientation{0, 0, 0, 1};
};

/// Box collider defined by its full side lengths.
struct Box {
    Vec3 size;
};

/// Sphere collider.
struct Sphere {
    float radius;
};

/// Half space with the solid below its local XY plane.
struct Plane {};

/// Body-local signed distance grid shared between collider instances.
class SDFCollider {
public:
    struct SurfaceSample {
        Vec3 point;
        float weight; ///< Relative area represented by this point.
    };
    /// Sample the zero surface for rigid contact. The default spacing is one voxel.
    HOTFISH_PUBLIC SDFCollider(const geom::SignedDistanceField& field, float margin = 0,
                              std::optional<float> sampleSpacing = {});
    float margin() const { return clearance; }
    float sampleSpacing() const { return spacing; }
    /// Body-local probes built on first use and shared by copies of the collider.
    HOTFISH_PUBLIC std::span<const SurfaceSample> surfaceSamples() const;
    const geom::SignedDistanceField& field() const { return *grid; }

private:
    friend class Model;
    friend class World;
    std::shared_ptr<const geom::SignedDistanceField> grid;
    struct SampleCache;
    std::shared_ptr<SampleCache> cache;
    float clearance, spacing;
};

using Collider = std::variant<Box, Sphere, Plane, SDFCollider>;

/// Mass, centre of mass and symmetric inertia in the collider's local frame.
struct MassProperties {
    float mass;
    Vec3 inertia; ///< Diagonal entries Ixx, Iyy, Izz about the centre of mass.
    Vec3 center{};
    Vec3 inertiaProducts{}; ///< Off-diagonal matrix entries Ixy, Ixz, Iyz.

    /// Integrate a uniform mass distribution over a closed, oriented triangle mesh.
    static HOTFISH_PUBLIC MassProperties fromMesh(const geom::TriangleMesh& mesh, float mass);
    static HOTFISH_PUBLIC MassProperties fromMesh(const geom::PolygonMesh& mesh, float mass);
};

struct ContactMaterial {
    float friction = 0.5f;
};

/// Solid strain energy. Shells use plane stress St. Venant–Kirchhoff.
enum class ElasticLaw { StVK, StableNeoHookean };

/// Isotropic elastic material for shells and solids.
struct ElasticMaterial {
    float density = 1000;
    float youngModulus = 500000;
    float poissonRatio = 0.3f;
    ElasticLaw law = ElasticLaw::StVK;
    float damping = 0; ///< Solid Kelvin–Voigt shear relaxation time in seconds.
};

/// St. Venant–Kirchhoff strain energy density as a differentiable tensor expression.
/// Pack Green strain as (xx, yy, xy) for plane stress or (xx, yy, zz, xy, xz, yz) for a solid.
HOTFISH_PUBLIC tensor::Expr elasticEnergyDensity(const tensor::Expr& strain, const tensor::Expr& youngModulus,
                                                const tensor::Expr& poissonRatio, bool planeStress = false);

/// Membrane moduli in N/m, bending rigidity in N m, areal mass in kg/m².
/// Grain angle in radians from the first tangent. Damping is a relaxation time in seconds.
struct FabricMaterial {
    float areaDensity = .2f, warpStiffness = 1200, weftStiffness = 800, shearStiffness = 150;
    float bendingStiffness = .002f, damping = .002f, grainAngle = 0;
    float coupling = 0;  ///< Cross modulus for isotropic plane stress.
    float bendingDamping = 0;  ///< Curvature relaxation time in seconds.
    /// Unspecified directional rigidities inherit bendingStiffness.
    std::optional<float> warpBendingStiffness, weftBendingStiffness, twistStiffness;
    /// Unspecified compressive moduli inherit the corresponding tensile modulus.
    std::optional<float> warpCompressionStiffness, weftCompressionStiffness;
    /// Resolved coefficients in the order accepted by fabricStep.
    HOTFISH_PUBLIC std::array<float, 12> coefficients() const;
};

struct FabricCoefficients;

/// Per-quadrature-point symbolic area, strain and curvature changes for custom energies.
struct FabricStrain {
    tensor::Expr area, warp, weft, shear, kuu, kuv, kvv;
    HOTFISH_PUBLIC tensor::Expr energy(const FabricCoefficients& material) const;
    HOTFISH_PUBLIC tensor::Expr energy(const tensor::Expr& warpStiffness, const tensor::Expr& weftStiffness,
                                       const tensor::Expr& shearStiffness, const tensor::Expr& bendingStiffness,
                                       const tensor::Expr& coupling) const;
};

/// Material coefficients in the same order as the columns of a fabric field.
struct FabricCoefficients {
    tensor::Expr warp, weft, shear, bending, damping, coupling;
    tensor::Expr bendingDamping = 0, warpBending = bending, weftBending = bending, twist = bending;
    tensor::Expr warpCompression = warp, weftCompression = weft;
};
/// Return energy per unit rest area. The callback builds a scalar tensor graph once.
using FabricLaw = std::function<tensor::Expr(const FabricStrain&, const FabricCoefficients&)>;
enum class FabricTangent { GaussNewton, Exact };

/// Evaluate a pin field at the Greville abscissae in u-fast order.
HOTFISH_PUBLIC std::vector<float> surfaceWeights(const geom::BSplineSurface& panel,
                                                 const std::function<float(double, double)>& field);
/// Bilinearly sample a grayscale image at the control sites, with v=1 at the top.
HOTFISH_PUBLIC std::vector<float> surfaceWeights(const geom::BSplineSurface& panel, std::span<const char> encodedImage);

/// Zero weight releases the anchor and one enforces it exactly. In between,
/// effective stiffness is stiffness * weight / (1 - weight). Damping is in seconds.
struct PinSettings {
    float weight = 1, stiffness = 5000, damping = .02f;
};
enum class Constraint : uint32_t {};
enum class PanelEdge { uMin, uMax, vMin, vMax };
enum class SeamType { stitched, elastic, smooth, creased };
struct SeamSettings {
    SeamType type = SeamType::stitched;
    bool reverse = false;
    std::array<float, 2> rangeA{0, 1}, rangeB{0, 1};
    float stiffness = 5000, angle = 0, bendingStiffness = .01f;
    uint32_t samples = 0;
};

class Model;
enum class DeformableBody : uint32_t;

/// Oriented volume mesh with a boundary, element quality and barycentric render embedding.
class TetrahedralMesh {
public:
    using Point = std::array<double, 3>;
    using Face = std::array<uint32_t, 3>;
    struct Embedding {
        std::vector<Tetrahedron> indices;
        std::vector<std::array<float, 4>> weights;
    };
    struct Surface {
        std::unique_ptr<tensor::Tensor> positions, normals;
        tensor::Sequence update;
    };
    HOTFISH_PUBLIC TetrahedralMesh(std::vector<Point> vertices, std::vector<Tetrahedron> cells,
                                   double minQuality = 1e-4);
    static HOTFISH_PUBLIC TetrahedralMesh box(Point size, std::array<uint32_t, 3> cells = {2, 2, 2}, Point origin = {});
    static HOTFISH_PUBLIC TetrahedralMesh fromMesh(const geom::TriangleMesh&, double cellSize);
    HOTFISH_PUBLIC TetrahedralMesh improveQuality(uint32_t iterations = 3) const;
    HOTFISH_PUBLIC DeformableBody addTo(Model&, ElasticMaterial material = {}, Pose pose = {},
                                        ContactMaterial contact = {}) const;
    HOTFISH_PUBLIC std::vector<double> volumeRatios(std::span<const Point> positions) const;
    HOTFISH_PUBLIC Embedding embed(std::span<const Point> points) const;
    HOTFISH_PUBLIC Surface bindSurface(Device&, const tensor::TensorView&, const geom::TriangleMesh&) const;
    const auto& vertices() const { return nodes; }
    const auto& tetrahedra() const { return elements; }
    const auto& boundary() const { return faces; }
    const auto& volumes() const { return measures; }
    double quality() const { return worst; }

private:
    std::vector<Point> nodes;
    std::vector<Tetrahedron> elements;
    std::vector<Face> faces;
    std::vector<double> measures;
    double worst = 1, width = 0;
};

/// Settings for the block descent solve and augmented-Lagrangian constraints.
struct AVBD {
    uint32_t iterations = 8; ///< Maximum block sweeps per substep.
    uint32_t contactCapacity = 0; ///< Initial contact slots per environment. Zero sizes from the model.
    bool broadPhase = true; ///< Cull collision pairs and SDF probe subtrees.
    bool continuous = false; ///< Sweep rigid probes and deformable features over the substep.
    bool warmStart = false; ///< Reuse matched rigid contact multipliers.
    float softContactDistance = 0; ///< Positive separation enables deformable pair contact (metres).
    bool selfContact = false; ///< Include nonincident features of the same body.
    bool multiWorkgroup = false; ///< Dispatch vertex colors across workgroups for a single world.
    uint32_t fabricLinearIterations = 4; ///< Preconditioned conjugate gradient steps per shell sweep.
};

/// Stable index into a model's rigid bodies.
enum class RigidBody : uint32_t {};
/// Stable index into a model's deformable bodies.
enum class DeformableBody : uint32_t {};

/// One solver contact, with the world-space surface point on each body in metres.
struct ContactPoint {
    std::variant<RigidBody, DeformableBody> bodyA, bodyB;
    Vec3 pointA, pointB;
    /// Fraction of the last substep at first impact for swept contacts.
    std::optional<float> impactFraction;
};

/// Snapshot of the last completed batch, including any contact overflow.
struct CollisionStatus {
    bool rolledBack = false;
    std::vector<uint32_t> overflowingInstances;
};

/// The degrees of freedom left by a rigid-body joint.
enum class JointType : uint32_t { fixed, hinge, slider };
enum class Joint : uint32_t {};

/// Joint compliance and collision behavior. Angular coefficients use radians.
struct JointSettings {
    float stiffness = 4000;
    float damping = 40;
    float angularStiffness = 120;
    float angularDamping = 4;
    bool collideConnected = false;
};

/// Spring stiffness (N/m) and damping (N s/m) of one point attachment in the differentiable rollout.
/// The AVBD world enforces a point constraint.
struct AttachmentSettings {
    float stiffness = 6000;
    float damping = 35;
};

/// Penalty law for differentiable rigid contacts.
struct RigidContactSettings {
    float stiffness = 6000;
    float damping = 35;
    float slipSpeed = 0.04f;
    float normalSmoothing = 0.001f;
};

class World;

/// Named entity-major fields for tensor computations. Each field has shape (entities, batch, components).
struct StateExpressions {
    struct Rigid { tensor::Expr origin, orientation, linearVelocity, angularVelocity; };
    struct Deformable { tensor::Expr position, velocity; };
    std::optional<Rigid> rigid;
    std::optional<Deformable> deformable;

    /// Fields in the order accepted by tensor rollout programs, skipping absent body types.
    HOTFISH_PUBLIC std::vector<tensor::Expr> fields() const;
};

/// Functional spline step inputs. Control fields have shape (controls, batch, 3).
/// Materials have 12 columns in FabricCoefficients order, or the original first six.
/// Constraint weights and targets are (rows,) and (rows, 3) in declaration order.
struct FabricInputs {
    std::optional<tensor::Expr> material, weights, targets, acceleration, positionCorrection, velocityImpulse;
    uint32_t linearIterations = 4;
};

/// Forces on particles and the opposite world-space force and torque about each rigid centre of mass.
struct ParticleLoads {
    tensor::Expr particles, forces, torques;
};

/// Corrected particle state and opposite loads on each rigid body.
struct ParticleResponse {
    tensor::Expr positions, velocities, forces, torques;
};

/// Body-major proximity queries. Compact rows map slots back to particles via particleIndices.
/// Vector fields have a trailing XYZ axis.
struct ParticleContacts {
    tensor::Expr distance, gap, active, normal, point, velocity, arm;
    std::optional<tensor::Expr> particleIndices;
    uint32_t particleCount = 0;

    /// Mask a force on each particle from each body and reduce both sides of the interaction.
    HOTFISH_PUBLIC ParticleLoads couple(const tensor::Expr& force) const;
};

/// Expressions over a live world's buffers. Compile with inputs and bind views in the same order.
/// Use the views as program inputs only. The world must outlive their use.
struct StateBinding {
    StateExpressions state;
    std::vector<tensor::Expr> inputs;
    std::vector<tensor::TensorView> views;
};

/// Builder for collision shapes, rest geometry and constraints.
class Model {
public:
    HOTFISH_PUBLIC explicit Model(Vec3 gravity = {0, 0, -9.81f});
    HOTFISH_PUBLIC ~Model();

    /// Append the bodies, joints and motors of a separate rigid-only model.
    /// Returns the offsets to add to its body, joint and motor indices, respectively.
    HOTFISH_PUBLIC std::array<uint32_t, 3> appendRigidAssembly(const Model& assembly);

    /// Infer mass properties for a dynamic box or sphere.
    HOTFISH_PUBLIC RigidBody addRigid(Collider collider, float mass, Pose pose = {}, ContactMaterial contact = {});
    /// Add a dynamic body with supplied mass properties.
    HOTFISH_PUBLIC RigidBody addRigid(Collider collider, MassProperties mass, Pose pose = {}, ContactMaterial contact = {});
    HOTFISH_PUBLIC RigidBody addStatic(Collider collider, Pose pose = {}, ContactMaterial contact = {});
    HOTFISH_PUBLIC RigidBody addKinematic(Collider collider, Pose pose = {}, ContactMaterial contact = {});

    /// Attach two body-local joint frames defined by a world-space rest anchor and axis.
    /// An empty parent anchors the joint to the world. Limits are radians for hinges and metres for sliders.
    HOTFISH_PUBLIC Joint addJoint(JointType type, std::optional<RigidBody> parent, RigidBody child, Vec3 anchor,
                                 Vec3 axis = {0, 0, 1}, std::optional<std::array<float, 2>> limits = std::nullopt,
                                 JointSettings settings = {});
    /// Add a normalized torque or force actuator to a hinge or slider.
    HOTFISH_PUBLIC uint32_t addMotor(Joint joint, float maxEffort);
    HOTFISH_PUBLIC uint32_t actionCount() const;
    HOTFISH_PUBLIC std::vector<Pose> rigidRestPoses() const;
    /// Rest positions of all deformable vertices in world space, in model declaration order.
    HOTFISH_PUBLIC std::vector<Vec3> deformableRestPositions() const;

    /// Declare named inputs for the bodies in this model, using the functional solver's layout.
    HOTFISH_PUBLIC StateExpressions stateInputs(uint32_t batchSize = 1, std::string_view namePrefix = {}) const;
    /// Build constant expressions for rest poses, rest vertices and zero velocities.
    HOTFISH_PUBLIC StateExpressions initialState(uint32_t batchSize = 1) const;
    /// Resolve proposed particle positions and velocities in the moving boundary frame.
    HOTFISH_PUBLIC ParticleResponse resolveParticles(const StateExpressions& state, const tensor::Expr& positions,
        const tensor::Expr& velocities, float dt, float mass, float radius = 0, float friction = 0,
        float restitution = 0, uint32_t sweepSteps = 1) const;
    /// Query world-space particle centres against each rigid shape. Threshold is measured from the
    /// particle surface, including any SDF margin. Unbatched particles require a single environment.
    HOTFISH_PUBLIC ParticleContacts particleContacts(const StateExpressions& state, const tensor::Expr& positions,
        float threshold = 0, float radius = 0) const;
    /// Bounding sphere (local mass centre, radius) for each rigid collider. Planes have negative radius.
    HOTFISH_PUBLIC std::vector<std::array<float, 4>> particleBounds() const;
    /// Evaluate a packed particle list per body. Entries past the particle count are padding.
    HOTFISH_PUBLIC ParticleContacts indexedParticleContacts(const StateExpressions& state, const tensor::Expr& positions,
        const tensor::Expr& indices, float threshold = 0, float radius = 0) const;
    /// External forces and torques use (bodies, batch, 3), in world axes about the centre of mass.
    /// Build one functional rigid or coupled step using named fields.
    HOTFISH_PUBLIC StateExpressions stepState(const StateExpressions& state,
        const std::optional<tensor::Expr>& actions, float dt, RigidContactSettings contact = {},
        const std::optional<tensor::Expr>& frictionScale = {}, const std::optional<tensor::Expr>& elasticityScale = {},
        const std::optional<tensor::Expr>& forces = {}, const std::optional<tensor::Expr>& torques = {}) const;

    /// Semi-implicit rigid step with differentiable joint forces and rigid contact.
    /// Origins, XYZW rotations, centre velocities, and angular velocities each use (bodies, batch, components).
    HOTFISH_PUBLIC std::array<tensor::Expr, 4> rigidStep(const tensor::Expr& positions, const tensor::Expr& orientations,
        const tensor::Expr& linearVelocity, const tensor::Expr& angularVelocity, const std::optional<tensor::Expr>& actions,
        float dt, RigidContactSettings contact = {}, const std::optional<tensor::Expr>& frictionScale = std::nullopt,
        const std::optional<tensor::Expr>& forces = {}, const std::optional<tensor::Expr>& torques = {}) const;
    /// Semi-implicit step for rigid bodies and elastic shells or solids with two-way penalty contact.
    /// State contains the four rigid tensors of rigidStep, then float32 (vertices, batch, 3) positions and velocities.
    /// Each optional scale is a float32 scalar or a float32 (batch,) tensor.
    HOTFISH_PUBLIC std::array<tensor::Expr, 6> coupledStep(const std::array<tensor::Expr, 6>& state,
        const std::optional<tensor::Expr>& actions, float dt, RigidContactSettings contact = {},
        const std::optional<tensor::Expr>& frictionScale = std::nullopt,
        const std::optional<tensor::Expr>& elasticityScale = std::nullopt,
        const std::optional<tensor::Expr>& forces = {}, const std::optional<tensor::Expr>& torques = {}) const;
    /// Observe the joint angles and linear slides as a (joints, batch) tensor expression.
    HOTFISH_PUBLIC tensor::Expr jointCoordinates(const tensor::Expr& positions, const tensor::Expr& orientations) const;

    /// Add an indexed, oriented rest surface with uniform thickness in metres.
    HOTFISH_PUBLIC DeformableBody addShell(const geom::TriangleMesh& restMesh, ElasticMaterial material = {},
                                           float thickness = 0.001f, Pose pose = {}, ContactMaterial contact = {});
    /// Add a spline shell with independent collision intervals in u and v (zero selects automatic).
    HOTFISH_PUBLIC DeformableBody addShell(const geom::BSplineSurface& panel, FabricMaterial material = {},
                                           float thickness = .001f, Pose pose = {}, ContactMaterial contact = {},
                                           std::array<uint32_t, 2> collisionResolution = {});
    HOTFISH_PUBLIC DeformableBody addShell(const geom::BSplineSurface& panel, ElasticMaterial material,
                                           float thickness = .001f, Pose pose = {}, ContactMaterial contact = {},
                                           std::array<uint32_t, 2> collisionResolution = {});
    /// Replace the constitutive law before compilation. No callbacks run during simulation.
    HOTFISH_PUBLIC void setFabricEnergy(DeformableBody body, const FabricLaw& law,
                                        FabricTangent tangent = FabricTangent::GaussNewton);
    /// One differentiable substep for a collection of spline panels, including ordered pin and seam projections.
    HOTFISH_PUBLIC StateExpressions::Deformable fabricStep(const StateExpressions::Deformable& state, float dt,
                                                           uint32_t iterations = 1, FabricInputs inputs = {}) const;
    /// Lumped control masses in panel order, in kg, before pin constraints.
    HOTFISH_PUBLIC std::vector<float> fabricMasses(DeformableBody body) const;
    /// Panel-local force and diagonal tangent blocks scaled by dt squared.
    /// Both positions are (controls, 3). Use fabricSolve for inter-control coupling.
    HOTFISH_PUBLIC VertexBlock fabricBlocks(DeformableBody body, tensor::Expr positions, tensor::Expr previous,
                                            float dt) const;
    /// Apply the full panel tangent (including inter-control blocks) scaled by dt squared.
    HOTFISH_PUBLIC tensor::Expr fabricTangentProduct(DeformableBody body, tensor::Expr positions, tensor::Expr previous,
                                                    tensor::Expr direction, float dt) const;
    /// Coupled Newton displacement for all spline panels. Supply physical inertia and contact blocks.
    /// Optional mapping gathers panel controls from shared rows of positions and previous.
    /// initial is an optional (controls, 3) displacement estimate. A positive relativeTolerance
    /// stops updates when the preconditioned residual norm reaches that fraction of its initial value.
    HOTFISH_PUBLIC tensor::Expr fabricSolve(tensor::Expr positions, tensor::Expr previous, float dt,
                                           const VertexBlock& external, std::span<const uint32_t> mapping = {},
                                           uint32_t linearIterations = 4, float relativeTolerance = 0,
                                           std::optional<tensor::Expr> initial = {}) const;
    HOTFISH_PUBLIC uint32_t fabricPointCount(DeformableBody body) const;
    HOTFISH_PUBLIC FabricStrain fabricStrain(DeformableBody body, const tensor::Expr& positions) const;
    HOTFISH_PUBLIC tensor::Expr fabricEnergy(DeformableBody body, const tensor::Expr& positions) const;
    HOTFISH_PUBLIC const geom::BSplineSurface& panel(DeformableBody body) const;
    HOTFISH_PUBLIC Constraint pinVertices(DeformableBody body, std::span<const uint32_t> indices,
                                          std::span<const float> weights, PinSettings settings = {});
    /// Attach controls to rest positions. The stiffness per unit area is integrated over each basis function.
    HOTFISH_PUBLIC Constraint pinSurface(DeformableBody body, std::span<const float> weights = {},
                                         PinSettings settings = {});
    /// Supply one world-space target for each control, in u-fast order.
    HOTFISH_PUBLIC Constraint attachSurface(DeformableBody body, std::span<const Vec3> targets,
                                            std::span<const float> weights = {}, PinSettings settings = {});
    HOTFISH_PUBLIC Constraint pinEdge(DeformableBody body, PanelEdge edge, PinSettings settings = {});
    /// Constrain the evaluated surface at a normalized parameter pair.
    HOTFISH_PUBLIC Constraint pinPoint(DeformableBody body, std::array<float, 2> uv, PinSettings settings = {});
    HOTFISH_PUBLIC Constraint attachPoint(DeformableBody body, std::array<float, 2> uv, RigidBody rigid,
                                          Vec3 localPoint, PinSettings settings = {});
    HOTFISH_PUBLIC Constraint addSeam(DeformableBody a, PanelEdge edgeA, DeformableBody b, PanelEdge edgeB,
                                      SeamSettings settings = {});
    /// Add a tetrahedral rest mesh and derive its collision boundary.
    HOTFISH_PUBLIC DeformableBody addSolid(std::span<const Vec3> vertices, std::span<const Tetrahedron> tetrahedra,
                                           ElasticMaterial material = {}, Pose pose = {}, ContactMaterial contact = {});
    /// Fix mesh vertices at their initial world positions.
    HOTFISH_PUBLIC void pinVertices(DeformableBody body, std::span<const uint32_t> vertices);
    /// Constrain a deformable vertex to a point in a body's local frame.
    HOTFISH_PUBLIC void attachVertex(DeformableBody body, uint32_t vertex, RigidBody rigid, Vec3 localPoint);
    /// Constrain a vertex and specify its differentiable spring response.
    HOTFISH_PUBLIC void attachVertexWithSettings(DeformableBody body, uint32_t vertex, RigidBody rigid,
                                                 Vec3 localPoint, AttachmentSettings settings);
    /// Membrane or solid strain energy over the rest elements of a body, given (vertex_count, 3) positions.
    /// This expression includes the body volume or shell thickness and uses scalar elastic coefficients.
    HOTFISH_PUBLIC tensor::Expr elasticEnergy(DeformableBody body, const tensor::Expr& positions,
                                              const tensor::Expr& youngModulus, const tensor::Expr& poissonRatio) const;
    /// Compile a snapshot of this model for one or more independent environments.
    HOTFISH_PUBLIC std::unique_ptr<World> compile(ResourceGroup& resources, AVBD solver = {},
                                                  uint32_t batchSize = 1, bool cudaShared = false) const;
    /// Compile a world that records per-instance collision witnesses.
    HOTFISH_PUBLIC std::unique_ptr<World> compileWithContactReport(ResourceGroup& resources, AVBD solver = {},
                                                                   uint32_t batchSize = 1, bool cudaShared = false) const;

private:
    friend class World;
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/// Prescribed state for the bodies returned by World::kinematicBodies(), in that order.
/// Poses are packed float32 (batch, kinematic bodies, 7), with XYZ followed by XYZW.
/// Velocities are packed float32 (batch, kinematic bodies, 2, 3), linear then angular, in world space.
/// A row with nonfinite values or an invalid quaternion leaves that body's state untouched.
struct KinematicTargets {
    tensor::TensorView poses;
    tensor::TensorView velocities;
};

/// GPU inputs read in submission order. Commands override host commands for this step.
/// Targets set kinematic state before the first substep and persist until updated or reset.
struct StepInputs {
    std::optional<tensor::TensorView> commands;
    std::optional<KinematicTargets> kinematicTargets;
    /// Packed (batch, bodies, 6) world force and torque about the centre of mass.
    std::optional<tensor::TensorView> loads = {};
};

/// A regular GPU render grid bound to one world's control-point storage.
class SampledSurface {
public:
    struct Impl;
    HOTFISH_PUBLIC explicit SampledSurface(std::unique_ptr<Impl> impl);
    HOTFISH_PUBLIC ~SampledSurface();
    HOTFISH_PUBLIC void record(DrawContext& frame) const;
    HOTFISH_PUBLIC void update() const;
    HOTFISH_PUBLIC const tensor::Tensor& positions() const;
    HOTFISH_PUBLIC const tensor::Tensor& normals() const;
    HOTFISH_PUBLIC const tensor::Tensor& tangents() const;
    HOTFISH_PUBLIC const std::vector<Vec3>& restPositions() const;
    HOTFISH_PUBLIC const std::vector<Vec3>& restNormals() const;
    HOTFISH_PUBLIC const std::vector<std::array<float, 2>>& texcoords() const;
    HOTFISH_PUBLIC const std::vector<std::array<uint32_t, 3>>& triangles() const;

private:
    std::unique_ptr<Impl> impl;
};

/// GPU state and solver for a compiled physics model.
class World {
public:
    HOTFISH_PUBLIC ~World();
    /// Advance the world by dt seconds, divided into equally sized substeps.
    HOTFISH_PUBLIC void step(float dt, uint32_t substeps = 1);
    /// Advance using packed float32 (batch, motors) commands for this step.
    HOTFISH_PUBLIC void step(float dt, uint32_t substeps, const tensor::TensorView& commands);
    /// Enqueue a compute step and return a completion handle. Optional commands override the host commands for this step.
    HOTFISH_PUBLIC std::shared_ptr<ComputeSubmission> submit(float dt, uint32_t substeps = 1,
        const std::optional<tensor::TensorView>& commands = std::nullopt);
    /// Enqueue the same computation inside a rendering frame.
    HOTFISH_PUBLIC void record(DrawContext& frame, float dt, uint32_t substeps = 1);
    /// Read packed float32 (batch, motors) commands in GPU execution order for this step.
    HOTFISH_PUBLIC void record(DrawContext& frame, float dt, uint32_t substeps, const tensor::TensorView& commands);
    /// Advance with GPU-produced motor commands and/or kinematic targets.
    HOTFISH_PUBLIC void stepWithInputs(float dt, uint32_t substeps, const StepInputs& inputs);
    /// Submit an asynchronous step with the same inputs as step().
    HOTFISH_PUBLIC std::shared_ptr<ComputeSubmission> submitWithInputs(float dt, uint32_t substeps, const StepInputs& inputs);
    /// Record a step consuming its inputs after earlier work in this frame.
    HOTFISH_PUBLIC void recordWithInputs(DrawContext& frame, float dt, uint32_t substeps, const StepInputs& inputs);
    /// Kinematic body handles in target tensor row order.
    HOTFISH_PUBLIC std::span<const RigidBody> kinematicBodies() const;
    /// Reset all environments to the compiled initial state.
    HOTFISH_PUBLIC void reset();
    /// Reset only the selected environments.
    HOTFISH_PUBLIC void reset(std::span<const uint32_t> instances);
    /// Set a body's pose and world-space linear and angular velocities.
    HOTFISH_PUBLIC void setRigidState(RigidBody body, Pose pose, Vec3 linearVelocity = {},
                                      Vec3 angularVelocity = {}, uint32_t instance = 0);
    /// Prescribe a kinematic pose and world-space velocities for subsequent contacts.
    HOTFISH_PUBLIC void setKinematicPose(RigidBody body, Pose pose, Vec3 linearVelocity = {},
                                        Vec3 angularVelocity = {}, uint32_t instance = 0);
    /// Set one world-space velocity per deformable vertex in m/s. Pinned vertices stay fixed.
    HOTFISH_PUBLIC void setVertexVelocities(DeformableBody body, std::span<const Vec3> velocities,
                                            uint32_t instance = 0);
    /// Update elastic coefficients without changing the rest mesh or mass.
    HOTFISH_PUBLIC void setElasticity(DeformableBody body, float youngModulus, float poissonRatio,
                                      uint32_t instance = 0);
    /// Replace moduli and damping at one or all quadrature points. Mass and grain are rest data.
    HOTFISH_PUBLIC void setFabricMaterial(DeformableBody body, std::span<const FabricMaterial> field);
    /// Set the normalized actuator commands for an environment until the next update or reset.
    HOTFISH_PUBLIC void setMotorCommands(std::span<const float> commands, uint32_t instance = 0);
    /// View the joint coordinate and its rate in radians or metres and seconds.
    HOTFISH_PUBLIC tensor::TensorView jointState(Joint joint, uint32_t instance = 0) const;
    /// Read a packed (vertex_count, 3) view of one deformable.
    HOTFISH_PUBLIC tensor::TensorView positions(DeformableBody body, uint32_t instance = 0) const;
    /// Read a packed (7,) view of a body-frame origin and XYZW orientation.
    HOTFISH_PUBLIC tensor::TensorView pose(RigidBody body, uint32_t instance = 0) const;
    /// Read a strided (2, 3) view of linear and angular velocity in world space.
    HOTFISH_PUBLIC tensor::TensorView rigidVelocity(RigidBody body, uint32_t instance = 0) const;
    /// Sample a regular grid of intervals. Keep the world alive while using the grid.
    HOTFISH_PUBLIC std::unique_ptr<SampledSurface> sampleSurface(DeformableBody body,
                                                                 std::array<uint32_t, 2> resolution,
                                                                 uint32_t instance = 0) const;
    /// Update all instances of this constraint with one value per row.
    HOTFISH_PUBLIC void setConstraintWeights(Constraint constraint, std::span<const float> weights);
    HOTFISH_PUBLIC void setConstraintTargets(Constraint constraint, std::span<const Vec3> targets);
    HOTFISH_PUBLIC void setConstraintWeights(Constraint constraint, const tensor::TensorView& weights);
    HOTFISH_PUBLIC void setConstraintTargets(Constraint constraint, const tensor::TensorView& targets);
    /// Storage for all deformable positions, with a leading batch dimension.
    HOTFISH_PUBLIC const tensor::Tensor& positionTensor() const;
    /// Bind live state in functional layout without a host read. Reuse the binding after each step.
    HOTFISH_PUBLIC StateBinding bindState(std::string_view namePrefix = {}) const;
    /// Read the live buffers directly in an ordered tensor graph.
    HOTFISH_PUBLIC StateExpressions graphState(tensor::StreamGraph& graph) const;
    /// Append a forward solver step with stable buffer bindings. Reserves maximum
    /// contact capacity. Keep this world and all inputs alive while using the sequence.
    HOTFISH_PUBLIC void appendStep(tensor::Sequence& sequence, float dt, uint32_t substeps = 1,
                                   const StepInputs& inputs = {});
    /// Storage for all rigid poses, with a leading batch dimension.
    HOTFISH_PUBLIC const tensor::Tensor& poseTensor() const;
    /// Packed (batch, max(1, joints), 2) coordinates and rates after the last step.
    HOTFISH_PUBLIC const tensor::Tensor& jointTensor() const;
    /// Packed (batch, max(1, rigid bodies), 3) world-space forces in newtons, averaged over the last step.
    /// Includes collision reactions on static and kinematic bodies. Point attachments are excluded.
    HOTFISH_PUBLIC const tensor::Tensor& contactForceTensor() const;
    /// Read the final substep's collision witnesses for one instance. Requires contact reporting at compile time.
    /// Wait for submitted or recorded work to finish before reading. Reset and batch rollback clear the report.
    HOTFISH_PUBLIC std::vector<ContactPoint> contactReport(uint32_t instance = 0) const;
    /// Packed uint32 (batch, 4) peak candidate pairs, peak stored contacts, local overflow, and batch rollback.
    HOTFISH_PUBLIC const tensor::Tensor& collisionStatsTensor() const;
    /// Read after waiting for submitted or recorded work to finish.
    HOTFISH_PUBLIC CollisionStatus collisionStatus() const;
    /// Retry a rolled-back step synchronously with the original inputs. Returns
    /// false without advancing if there was no rollback. Wait for completion first.
    HOTFISH_PUBLIC bool retryOverflow(float dt, uint32_t substeps = 1, const StepInputs& inputs = {});
    /// Packed uint32 (batch, 2) prediction-only substeps and total block sweeps in the last step.
    /// Counters are zero after reset or rollback. The sweep count saturates at UINT32_MAX.
    HOTFISH_PUBLIC const tensor::Tensor& solverStatsTensor() const;
    /// Current contact slot count per environment.
    HOTFISH_PUBLIC uint32_t contactCapacity() const;
    /// Increase contact storage up to the model's worst case without resetting the world.
    HOTFISH_PUBLIC void reserveContacts(uint32_t capacity);
    /// Reserve enough contact slots per environment for every contact the compiled model can generate.
    /// Call before submitting or recording steps. Throws if the required storage cannot be allocated.
    HOTFISH_PUBLIC void reserveMaxContacts();
    HOTFISH_PUBLIC uint32_t batchSize() const;

private:
    friend class Model;
    struct Impl;
    StateBinding bindStateImpl(std::string_view prefix, tensor::StreamGraph* graph) const;
    World(const Model::Impl& model, ResourceGroup& resources, AVBD solver, uint32_t batchSize, bool cudaShared,
          bool contactReport);
    std::unique_ptr<Impl> impl;
};

/// Penalty contact and regularized sliding friction at planar height zero.
struct PlanarGround {
    float stiffness = 6000;
    float damping = 35;
    float friction = 0.9f;
    float slipSpeed = 0.04f;
};

/// Differentiable planar mechanics with lumped masses, axial links, hinges and torque actuators.
class PlanarModel {
public:
    using Point = std::array<float, 2>;

    HOTFISH_PUBLIC explicit PlanarModel(Point gravity = {0, -9.81f}, float drag = 0,
                                        std::optional<PlanarGround> ground = std::nullopt);
    HOTFISH_PUBLIC ~PlanarModel();
    HOTFISH_PUBLIC uint32_t addParticle(Point restPosition, float mass, float radius = 0);
    /// Link two particles with an axial spring and damper. Rest length comes from the initial geometry.
    HOTFISH_PUBLIC void addLink(uint32_t a, uint32_t b, float stiffness, float damping = 0);
    /// Add an angular spring and damper at a pivot. The initial geometry defines its rest angle.
    HOTFISH_PUBLIC uint32_t addHinge(uint32_t a, uint32_t pivot, uint32_t b, float stiffness = 0, float damping = 0);
    /// Drive a hinge with a normalized command. The returned index selects its action row.
    HOTFISH_PUBLIC uint32_t addMotor(uint32_t hinge, float maxTorque);
    HOTFISH_PUBLIC std::vector<Point> restPositions() const;
    HOTFISH_PUBLIC uint32_t actionCount() const;

    /// Build a semi-implicit step returning next positions and velocities as tensor expressions.
    /// States have shape (particles, batch, 2). Actions have shape (actuators, batch), or are omitted for a passive model.
    HOTFISH_PUBLIC std::array<tensor::Expr, 2> step(const tensor::Expr& positions, const tensor::Expr& velocities,
                                                 const std::optional<tensor::Expr>& actions, float dt) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace hotfish::physics

#endif
