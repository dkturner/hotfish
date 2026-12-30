// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Scene assets, materials, graph nodes, and compiled render graphs.

#ifndef INC_HOTFISH_SCENEGRAPH_HPP
#define INC_HOTFISH_SCENEGRAPH_HPP

#include <cmath>
#include <filesystem>
#include <list>
#include <istream>
#include <iterator>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <optional>
#include <type_traits>
#include <typeindex>
#include <hotfish/hotfish.hpp>
#include <hotfish/linalg.hpp>
#include <hotfish/geometry.hpp>
#include <hotfish/dynstruct.hpp>
#include <hotfish/shadergraph.hpp>

namespace hotfish {
namespace canvas { class CanvasRenderer; }
namespace tensor { class TensorView; class Tensor; }
/// Scene assets and their drawable instances. See [rendering a model](scene.md) and [posing a rig](rigs.md).
namespace scene {

/// @brief Get the @ref hotfish::DTypeVec equivalent to a @ref hotfish::GLSLType
inline DTypeVec dtype(const GLSLType& glslType) {
    static std::unordered_map<std::string_view, DTypeVec> map = {
        {"mat4", {DType::float32, 16}}, {"mat3", {DType::float32, 9}},
        {"ivec2", {DType::int32, 2}},   {"ivec3", {DType::int32, 3}},
        {"vec2", {DType::float32, 2}},  {"vec3", {DType::float32, 3}},
        {"vec4", {DType::float32, 4}},  {"float", {DType::float32, 1}},
        {"int", {DType::int32, 1}},     {"uint", {DType::uint32, 1}},
        {"bool", {DType::uint32, 1}}
    };
    auto it = map.find(glslType.baseType);
    if (it == map.end())
        throw std::logic_error(std::string("Unrecognized GLSL type ") +
                               std::string(glslType.baseType));
    DTypeVec t = it->second;
    for (auto d : glslType.arrayDims)
        t.nelems *= d;
    return t;
}

/// Declare the concrete visitor dispatch method on a scene node type.
#define HOTFISH_ACCEPTS_VISITORS(Namespace, ClassName) \
    void acceptImpl(hotfish::scene::helpers::SceneNodeVisitorBase& visitor) override;

namespace helpers {

class SceneNodeVisitorBase;

/// @brief Helper to set dictionary values, returning the old value
template <typename T>
T* dict_set(std::unordered_map<std::string, T*>& dict, std::string_view name,
            T* newValue) {
    auto it = dict.find(name.data());
    if (it != dict.end()) {
        auto old = it->second;
        it->second = newValue;
        return old;
    } else {
        dict.emplace(name.data(), newValue);
        return nullptr;
    }
}

/// @brief Helper to get dictionary values, returning `nullptr` if the key is not found
template <typename T>
T* dict_get(const std::unordered_map<std::string, T*>& dict, std::string_view name) {
    auto it = dict.find(name.data());
    if (it == dict.end()) return nullptr;
    return it->second;
}
}  // namespace helpers

/// @brief A read-only view on a collection (similar to a lightweight C++20 span)
/// @tparam Collection Underlying collection type
template <typename Collection>
struct CollectionView {
    /// @brief Iterator type
    typedef typename Collection::const_iterator iterator;
    /// @brief Const iterator type
    typedef typename Collection::const_iterator const_iterator;
    /// @brief Initialize with a reference to the collection
    CollectionView(const Collection& collection)
        : collection(collection), fullRange(true) {}
    /// @brief Initialize with a reference to the collection and a range to span
    CollectionView(const Collection& collection, iterator begin, iterator end)
        : collection(collection), fullRange(false), m_begin(begin), m_end(end) {}

    /// @brief Gets an iterator to the beginning of the collection
    iterator begin() { if (fullRange) return collection.begin(); return m_begin; }

    /// @brief Gets an iterator to the end of the collection
    iterator end() { if (fullRange) return collection.end(); return m_end; }

    /// @brief Gets a constant iterator to the beginning of the collection
    const_iterator cbegin() const { if (fullRange) return collection.begin(); return m_begin; }

    /// @brief Gets a constant iterator to the end of the collection
    const_iterator cend() const { if (fullRange) return collection.end(); return m_end; }

    /// @brief Return the size of the collection
    size_t size() const { if (fullRange) return collection.size(); return std::distance(m_begin, m_end); }

private:
    const bool fullRange;
    const Collection& collection;
    iterator m_begin;
    iterator m_end;
};

namespace helpers {

/// @brief Copy one 4x4-matrix-like object to another
template <typename Mat4A, typename Mat4B>
inline Mat4A cons(const Mat4B& m) {
    return Mat4A(m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2],
                 m[1][3], m[2][0], m[2][1], m[2][2], m[2][3], m[3][0], m[3][1],
                 m[3][2], m[3][3]);
}

/// @brief Construct a 4x4-matrix-like object from a column-major list of entries
template <typename Mat4A>
inline Mat4A cons(float* m) {
    return Mat4A(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9],
                 m[10], m[11], m[12], m[13], m[14], m[15]);
}

}  // namespace helpers

class Scene;
class SceneNode;
struct AnimationImport;
struct SkinAnimationBinding;
class Mesh;

/// Identifier of a resource in a compiled scene.
typedef int resource_t;
/// Identifier assigned to a drawable registered with a render graph builder.
typedef int drawable_id;
/// Identifier assigned to an animation channel in a render graph.
typedef int animation_id;

/// @brief A drawable collection of objects in a render graph
///
/// A drawable keeps a list of its draws, which it builds from the scene once. When a node it draws
/// changes, the next draw rebuilds the list: transforms, the children of containers, and the
/// material assigned to a mesh or horizon can all change after the graph is created. A drawable
/// draws only the meshes, materials, techniques, skins, and lights that the graph was created with,
/// so a change that needs a new one makes `draw` throw `std::logic_error`; create a new graph for
/// those. Material parameters and textures are read when the graph is created. Once the scene is
/// destroyed, a drawable keeps drawing its last list.
class Drawable {
public:
    virtual ~Drawable() = default;
    /// Positive segmentation label for sensor draws. Defaults to the drawable index plus one.
    int32_t objectId = 1;
    /// @brief Draw to a drawing context, applying an affine transform first
    virtual void draw(DrawContext* context, const float transform[16]) = 0;
    /// @brief Draw to a drawing context, applying an affine transform first
    template <typename GLmat4>
    inline void draw(DrawContext* context, const GLmat4& transform) {
        draw(context, &transform[0].x);
    }
    /// @brief Draw to a drawing context
    inline void draw(DrawContext* context) {
        static const float I[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
        draw(context, I);
    }
};

/// @brief An animated property
class Animation {
public:
    /// @brief RAII guard for an animation write buffer
    struct Buffer {
        Animation* const anim;       ///< The animation
        const BufferRegion region;   ///< The buffer region

        /// Release the active animation write region on scope exit.
        ~Buffer() {
            if (ownsWrite)
                anim->releaseWriteBuffer(region);
        }
        Buffer(const Buffer&) = delete;
        Buffer& operator =(const Buffer&) = delete;
        /// @brief Move constructor
        Buffer(Buffer&& other) noexcept
            : anim(other.anim), region(other.region), ownsWrite(std::exchange(other.ownsWrite, false)) {}

        /// @brief Write data to the buffer
        /// @tparam It Iterator type
        /// @param start Beginning of the range to write
        /// @param end End of the range to write
        template <typename It>
        void write(It start, It end) {
            region.buffer->setData(region.byteOffset, start, end);
        }
    private:
        bool ownsWrite = true;
        friend class Animation;
        Buffer(Animation* anim, BufferRegion region) 
            : anim(anim), region(region) {}
    };

    virtual ~Animation() = default;
    /// @brief Begin writing the animation data
    /// @param dc Drawing context - only required if this is a per-frame animation
    /// @return An `Animation::Buffer` RAII object which will commit the write when destroyed
    Buffer beginWrite(DrawContext* dc = nullptr) {
        return Buffer(this, acquireWriteBuffer(dc));
    }
protected:
    /// @brief Acquite a writable buffer
    virtual BufferRegion acquireWriteBuffer(DrawContext*) = 0;
    /// @brief Release an acquired buffer
    virtual void releaseWriteBuffer(const BufferRegion&) = 0;
};

/// Joint-local translation, quaternion (x, y, z, w), and scale. Packed as ten float32 values.
struct JointPose {
    /// Local translation relative to the parent joint.
    std::array<float, 3> translation{};
    /// Local rotation as a quaternion in x, y, z, w order.
    std::array<float, 4> rotation{0, 0, 0, 1};
    /// Local scale along the three axes.
    std::array<float, 3> scale{1, 1, 1};
};

/// A skeleton and its inverse bind transforms, in vertex influence index order.
struct Skin {
    /// Column-major four-by-four transform.
    using Matrix = std::array<float, 16>;
    /// Identity transform used for unspecified bind or parent transforms.
    static constexpr Matrix identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    /// How inverse kinematics may rotate a joint, about each of its own x, y and z axes.
    struct IkFreedom {
        /// Resistance to rotation about each axis, from 0 for none to 1 for a locked axis. A locked axis
        /// keeps its part of the rotation, measured as for the limits, at the rest pose, unless all three
        /// axes are locked.
        std::array<float, 3> stiffness{};
        /// Lower rotation limits in radians, measured from the rest pose. A rotation is measured as a twist
        /// about the y axis followed by a swing about an axis in the xz plane, whose x and z components
        /// are limited. Infinite limits leave an axis unlimited.
        std::array<float, 3> minimum{-std::numeric_limits<float>::infinity(),
                                     -std::numeric_limits<float>::infinity(),
                                     -std::numeric_limits<float>::infinity()};
        /// Upper rotation limits in radians, measured as for the lower limits.
        std::array<float, 3> maximum{std::numeric_limits<float>::infinity(),
                                     std::numeric_limits<float>::infinity(),
                                     std::numeric_limits<float>::infinity()};
    };
    /// One joint in the skin's hierarchy and vertex influence index space.
    struct Joint {
        /// Name used for pose lookup.
        std::string name;
        /// Index of the parent joint, or -1 for a root.
        int32_t parent = -1;
        /// Local pose in the bind configuration.
        JointPose restPose;
        Matrix parentTransform = identity; ///< Fixed transforms of intermediary scene nodes.
        Matrix inverseBind = identity;     ///< Column-major inverse bind matrix.
        /// How inverse kinematic chains through the joint may rotate it.
        IkFreedom ik;
    };
    /// A named pose of the skeleton: a pose library entry, or one key of an animation.
    struct Pose {
        /// Name of the source pose or animation. The keys of one animation share its name.
        std::string name;
        /// Seconds from the first key of the source animation, or zero for a single pose.
        float time = 0;
        /// Local joint poses in joint order. A joint the source does not animate holds its rest pose.
        std::vector<JointPose> joints;
        /// Whether the source animates each joint, in joint order.
        std::vector<bool> animated;
    };
    /// Rotate chains of joints so that points on them reach target joints. Each chain runs from a goal's
    /// joint up to the root joint, and the goals of one constraint are solved together. A joint's frame
    /// is its posed transform in asset scene coordinates, as in Rig::jointTransforms.
    struct InverseKinematics {
        /// A point on a joint of the chain, and the point on a target joint that it reaches for.
        struct Goal {
            uint32_t joint = 0;              ///< Joint at the end of the goal's chain.
            std::array<float, 3> effector{}; ///< The reaching point in the joint's frame, such as a bone's tail.
            uint32_t target = 0;             ///< Joint that carries the goal point.
            std::array<float, 3> point{};    ///< The goal point in the target's frame.
            float weight = 1;                ///< Importance relative to the other goals.
        };
        /// The topmost joint that the solve rotates. It is each goal's joint or one of its ancestors.
        uint32_t root = 0;
        /// Points to reach, solved together.
        std::vector<Goal> goals;
        /// Most solver iterations. Solving stops sooner when the goals are reached or stop moving.
        uint32_t iterations = 500;
    };
    /// Copy a target joint's rotation onto a joint as Euler angles, blending by influence.
    struct CopyRotation {
        /// The frame in which a joint's rotation is measured.
        enum class Space : uint8_t {
            world, ///< Asset scene coordinates, as the posed joint's frame.
            local, ///< Relative to the joint's rest pose, as its own rotation channel.
        };
        /// How the copied angles combine with the joint's own rotation.
        enum class Mix : uint8_t {
            replace, ///< Copied angles replace the joint's own. Angles that are not copied keep their values.
            add,     ///< Copied angles add to the joint's own.
            before,  ///< The copied rotation applies before the joint's own, as if to its parent.
            after,   ///< The copied rotation applies after the joint's own, as if to a child.
        };
        uint32_t joint = 0;  ///< Joint to rotate.
        uint32_t target = 0; ///< Joint whose rotation is copied.
        Space ownerSpace = Space::world;  ///< Frame of the joint's rotation.
        Space targetSpace = Space::world; ///< Frame of the target's rotation.
        /// Euler axes in the order they rotate, where 0 is x: {0, 1, 2} rotates about x, then y, then z.
        std::array<uint8_t, 3> order{0, 1, 2};
        std::array<bool, 3> axes{true, true, true}; ///< Which of the x, y and z angles to copy.
        std::array<bool, 3> invert{};                ///< Which copied angles to negate.
        Mix mix = Mix::replace; ///< How copied angles combine with the joint's own rotation.
        float influence = 1;    ///< Blend from the joint's own rotation, at 0, to the copied one, at 1.
    };
    /// A rule that adjusts a posed joint.
    using Constraint = std::variant<InverseKinematics, CopyRotation>;

    /// Joints in the order referenced by the vertex influence indices.
    std::vector<Joint> joints;
    Matrix sceneToMesh = identity; ///< Converts the posed skeleton to the drawable's mesh space.
    /// Loaded poses, ordered by source and then by time, and shared by the skins of one skeleton.
    std::shared_ptr<const std::vector<Pose>> poses;
    /// Constraints that adjust posed joints, in evaluation order. A constraint evaluates after those on its
    /// joint's ancestors and on its targets. The constraints of joints in one inverse kinematic chain
    /// evaluate before the chain's solve, and the solves that share joints run in list order.
    std::vector<Constraint> constraints;

    /// Apply the constraints to local joint poses in joint order, returning the adjusted poses.
    /// Throws std::invalid_argument if the constraints are malformed or depend on each other in a cycle.
    HOTFISH_PUBLIC std::vector<JointPose> applyConstraints(std::span<const JointPose> pose) const;
    /// Apply the constraints to a pose. A joint becomes animated when a constraint moves it in response
    /// to an animated joint.
    HOTFISH_PUBLIC Pose applyConstraints(const Pose& pose) const;

    /// Source hierarchy metadata for animation clips loaded by the asset importers.
    std::shared_ptr<const SkinAnimationBinding> animationBinding;
};

/// The pose and deformed vertex buffers for one instance of a skin in a render graph.
class HOTFISH_PUBLIC Rig {
public:
    virtual ~Rig() = default;
    /// Joints in the order used by the pose buffer and vertex influences.
    virtual std::span<const Skin::Joint> joints() const = 0;
    /// Find a joint by name. Throws if the name is missing or ambiguous.
    uint32_t jointIndex(std::string_view name) const;
    /// Read or replace a joint's local CPU pose. Changes persist across frame slots.
    virtual JointPose jointPose(uint32_t joint) const = 0;
    /// Replace a joint's local CPU pose for subsequent skinning uploads.
    virtual void setJointPose(uint32_t joint, const JointPose& pose) = 0;
    /// Poses loaded with the skin, ordered by source and then by time.
    virtual std::span<const Skin::Pose> poses() const = 0;
    /// The skin this rig instances.
    virtual const Skin& skin() const = 0;
    /// Move the joints that `pose` animates toward it by `weight`: 1 sets them, 0 leaves them unchanged.
    void applyPose(const Skin::Pose& pose, float weight = 1);
    /// Interpolate the joints that either pose animates from `start` to `end`, with `t` from 0 to 1.
    /// A joint that only one of them animates moves between that pose and its rest pose.
    void blendPoses(const Skin::Pose& start, const Skin::Pose& end, float t);
    /// Return every joint to its rest pose.
    void resetPose();
    /// Adjust the CPU pose by the skin's constraints, as Skin::applyConstraints does.
    void applyConstraints();
    /// Frame-synchronous pose channel. Its storage is a packed float32 tensor of shape (joints, 10).
    virtual Animation& poseAnimation() = 0;
    /// Record forward kinematics and skinning before rendering. Pass false after recording a GPU pose writer.
    virtual void record(DrawContext& frame, bool uploadPose = true) = 0;
    /// Posed joint transforms in asset scene coordinates, as column-major matrices, for this frame.
    virtual BufferRegion jointTransforms(DrawContext& frame) const = 0;
    /// Read a posed vertex attribute in mesh space for a primitive in traversal order.
    virtual BufferRegion deformedVertices(DrawContext& frame, uint32_t primitive, std::string_view attribute) const = 0;
    /// Get this frame's packed float32 pose input as a tensor of shape (joints, 10).
    /// Write it with a tensor program recorded in the same frame, before skinning.
    tensor::TensorView poseView(DrawContext& frame);
    /// Record skinning from a packed float32 pose tensor of shape (joints, 10), without uploading the CPU pose.
    /// The tensor's storage must be usable as a compute input on the rig's device.
    virtual void record(DrawContext& frame, const tensor::TensorView& pose);
};

/// A reusable linear HDR panorama, baked once into diffuse and GGX-filtered cubemaps.
class Environment {
public:
    /// Decode a Radiance HDR equirectangular file. Face size must be a power of two in [8, 512].
    HOTFISH_PUBLIC explicit Environment(const std::filesystem::path& path, unsigned resolution = 128);
    /// Bake interleaved linear RGB, top row at +Z, image centre facing +X.
    HOTFISH_PUBLIC Environment(unsigned width, unsigned height, std::span<const float> rgb, unsigned resolution = 128);
    /// Upload diffuse, prefiltered specular and split-sum BRDF textures to a resource group.
    HOTFISH_PUBLIC std::array<Image*, 3> upload(ResourceGroup& group) const;
private:
    struct Data;
    std::shared_ptr<const Data> data;
};

/// Controls shared by the environment lighting and visible sky.
struct EnvironmentSettings {
    float intensity = 1;     ///< Nonnegative linear radiance multiplier.
    float rotation = 0;      ///< Rotation about +Z, in radians.
    bool background = true;  ///< Draw the environment behind the scene.
};

/// Graph construction options. Effects run in scene-linear space before the view transform.
struct PostProcessing {
    int samples = 0;         ///< MSAA samples, 0 inherits the pass default, 1 disables MSAA.
    bool temporalAA = false; ///< Accumulate jittered samples over successive frames.
    float bloom = 0;         ///< Strength of the glow around highlights.
    float lensFlare = 0;     ///< Strength of screen-space lens ghosts and halo.
    float threshold = 1;     ///< Linear luminance threshold for both optical effects.
    bool dynamicOptics = false; ///< Prepare the HDR path even if both strengths start at zero.
};

/// How a render graph turns the light it draws into display colors, as Blender's color management does.
///
/// With a view transform, the graph draws its scene into a 16-bit float attachment, so light can be
/// brighter than 1, and a view subpass after the scene subpasses maps it to the render target.
struct ViewSettings {
    /// The mapping from scene light to display colors.
    enum class Transform {
        /// Draw straight into the render target: an 8-bit target clips light above 1, and a float
        /// target keeps it. The graph has no view subpass, so exposure and gamma do nothing.
        none,
        /// Clip light above 1, after exposure. Blender calls this Standard.
        standard,
        /// Compress highlights and fade bright colors to white, as Blender's default AgX does.
        agx,
        /// Khronos PBR Neutral: keep base colors exact, and compress highlights only.
        khronosPbrNeutral,
    };
    /// The mapping from scene light to display colors.
    Transform transform = Transform::none;
    /// Brightness in stops: light is scaled by 2 to this power before the transform.
    float exposure = 0;
    /// Display gamma: sRGB-encoded display values are raised to 1/gamma after the transform.
    float gamma = 1;

    /// Compare all fields.
    bool operator==(const ViewSettings&) const = default;
};

/// A sensor attachment and its corresponding packed tensor, indexed from the top left.
enum class SensorChannel {
    color,    ///< Scene-linear RGBA float32, shape (batch, height, width, 4).
    depth,    ///< Positive camera-axis distance in scene units, float32 (batch, height, width).
    normals,  ///< Camera-facing geometric world normal XYZ and validity, float32 (batch, height, width, 4).
    objectId  ///< Positive drawable label, int32 (batch, height, width).
};

/// Offscreen target shared by Direct pipelines and scene render graphs.
/// MSAA averages linear color. Depth, normals and ID come from the nearest
/// hardware depth sample, breaking ties by sample index.
/// Fragment locations follow the requested channel order. Background pixels are zero.
/// Scene draws capture opaque and masked surfaces before any display effects.
/// Keep the target alive while using its subpass, images or tensors.
class SensorTarget {
public:
    /// Allocate the requested attachments and a persistent output tensor for each.
    /// Enable storage to bind the resolved images to compute shaders.
    HOTFISH_PUBLIC SensorTarget(ResourceGroup& group, uint32_t width, uint32_t height, uint32_t batch = 1,
        std::vector<SensorChannel> channels = {SensorChannel::color, SensorChannel::depth,
                                              SensorChannel::normals, SensorChannel::objectId},
        BufferUsage usage = {}, MultisampleLevel level = MSAA_NONE, bool storage = false);
    HOTFISH_PUBLIC ~SensorTarget();
    /// Actual raster sample count after device and attachment format limits.
    HOTFISH_PUBLIC int sampleCount() const;
    /// Attach a Direct pipeline or create a scene render graph on this subpass.
    HOTFISH_PUBLIC Subpass& subpass() const;
    /// Attachment order, starting at fragment location zero.
    HOTFISH_PUBLIC const std::vector<SensorChannel>& channels() const;
    /// The attachment for the most recently drawn view, reused for every view.
    HOTFISH_PUBLIC Image& image(SensorChannel channel) const;
    /// Packed batch storage. A slice remains valid until the next recording to that index.
    HOTFISH_PUBLIC tensor::Tensor& tensor(SensorChannel channel) const;
    /// Begin a cleared view, including when there are no draws.
    HOTFISH_PUBLIC void begin(DrawContext& frame);
    /// End this target's active pass and copy all channels into one batch slice.
    /// Subsequent tensor operations in this frame can read the slice without a host wait.
    HOTFISH_PUBLIC void record(DrawContext& frame, uint32_t index = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/// Reusable scene-linear postprocessing for Direct render passes. Bind resolved, equally sized
/// 2D inputs. Supplying depth enables temporal AA. The output subpass must have the same extent.
/// Keep the group, attachments and destination alive for the lifetime of the processor.
class PostProcessor {
public:
    /// Colour is RGBA float16/32. Depth is Vulkan [0,1] in D32 or the red channel of a float image.
    /// Motion is optional signed previous UV minus current UV in RG, including camera motion, excluding jitter.
    HOTFISH_PUBLIC PostProcessor(ResourceGroup& group, Subpass& output, Image& color, Image* depth = nullptr,
                                 Image* motion = nullptr, ViewSettings view = {});
    HOTFISH_PUBLIC ~PostProcessor();
    PostProcessor(const PostProcessor&) = delete;
    PostProcessor& operator=(const PostProcessor&) = delete;
    /// Draw once per submitted frame after rendering the inputs. Matrices map world positions to
    /// unjittered Vulkan clip space. Omit previous to use the last submitted camera.
    /// Jitter is the current projected displacement in pixels, positive right and down.
    HOTFISH_PUBLIC void draw(DrawContext& frame, const linalg::Mat4f& current = linalg::Mat4f::I(),
                             std::optional<linalg::Mat4f> previous = {}, std::array<float, 2> jitter = {});
    /// Recommended subpixel projection displacement for the next draw, in pixels.
    HOTFISH_PUBLIC std::array<float, 2> jitter() const;
    /// Discard history and restart the jitter sequence after a camera cut or discontinuity.
    HOTFISH_PUBLIC void resetHistory();
    /// Read the current effect settings.
    HOTFISH_PUBLIC PostProcessing postProcessing() const;
    /// Change any subset of the optical controls without resetting history.
    HOTFISH_PUBLIC void setOptics(std::optional<float> bloom = {}, std::optional<float> lensFlare = {},
                                  std::optional<float> threshold = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/// How an importer handles mesh shape keys.
enum class MorphMode {
    bake,   ///< Fold saved weights into geometry and discard the weight tracks.
    retain, ///< Keep the basis geometry, target deltas, initial weights, and animation tracks.
};

/// Ordered target names and the initial weights of one logical mesh.
struct MorphWeights {
    std::vector<std::string> names;
    std::vector<float> weights;
};

/// Mesh-space displacements, indexed like the primitive's base vertices.
/// Empty attribute arrays contribute zero. Tangents displace XYZ only.
struct MorphTarget {
    std::vector<Vec3f> positions, normals, tangents;
};

/// One drawable's live morph weights. Record before drawing, or record its rig.
class Morph {
public:
    virtual ~Morph() = default;
    /// Current weights and their target names in file order.
    virtual const MorphWeights& morphWeights() const = 0;
    /// Set one finite weight per target for subsequent recordings.
    virtual void setWeights(std::span<const float> values) = 0;
    /// Apply weights and the current CPU joint pose to this frame.
    virtual void record(DrawContext& frame) = 0;
    /// Final mesh-space positions, normals, or tangents of a primitive.
    virtual BufferRegion deformedVertices(DrawContext& frame, uint32_t primitive, std::string_view attribute) const = 0;
};

/// Shadow map quality for directional and spot lights. Bias is subtracted from receiver depth.
struct ShadowSettings {
    uint32_t resolution = 512;  ///< Width and height of each map in pixels.
    float depthBias = .00025f;  ///< Constant bias in normalized depth units.
    float slopeBias = 1.5f;     ///< Additional bias in texels per unit of surface slope.
    uint32_t filterRadius = 1;  ///< Radius in texels of the square PCF kernel, from 0 (hard) to 4.
    uint32_t cascadeCount = 1;  ///< One scene-wide map or two to four camera-fitted maps per directional light.
    float cascadeDistance = 50; ///< Maximum camera depth for cascaded shadows in world units.
    float cascadeLambda = .65f; ///< Split distribution from uniform (0) to logarithmic (1).
    float ssaoStrength = 0;     ///< Screen-space occlusion of indirect diffuse light. Zero disables the depth pass.
    float ssaoRadius = .5f;     ///< Screen-space occlusion sampling radius in world units.
};

/// Strategy for lighting and sampling shadows in a render graph.
enum class ShadowMode {
    automatic, ///< Choose deferred lighting for ten or more scene lights on a compatible pass.
    perLight,  ///< Evaluate lights and shadows in each material's fragment shader.
    deferred,  ///< Light opaque PBR surfaces in a separate fullscreen pass.
    none,      ///< Use per-light shading with shadow maps disabled for the entire graph.
};

/// A named set of imported animation channels sharing a timeline.
class AnimationClip {
public:
    /// The name supplied by the source asset.
    HOTFISH_PUBLIC const std::string& name() const;
    /// Length of the clip in seconds.
    HOTFISH_PUBLIC double duration() const;

private:
    struct Data;
    explicit AnimationClip(std::shared_ptr<const Data> data) : data(std::move(data)) {}
    const std::shared_ptr<const Data> data;
    friend struct ImportedCamera;
    friend struct AnimationImport;
    friend class AnimationLibrary;
    friend class AnimationPlayer;
    friend class RenderGraph;
};

class Transform;

/// Projection parameters in glTF units. An absent far plane gives infinite perspective.
struct CameraProjection {
    bool orthographic = false;
    float znear = .1f;
    std::optional<float> zfar, aspectRatio;
    float yfov = 0, xmag = 0, ymag = 0;
};

/// A glTF camera attached to a node. Sample its ancestor transforms without changing the scene.
struct ImportedCamera : CameraProjection {
    std::string name;
    std::vector<const Transform*> path;
    HOTFISH_PUBLIC linalg::Mat4f view(const AnimationClip* clip = nullptr, double time = 0) const;
};

/// Clips imported into a scene, in load order.
class AnimationLibrary {
public:
    /// Get all imported clips in load order.
    HOTFISH_PUBLIC std::span<const std::shared_ptr<AnimationClip>> clips() const;
    /// Find a unique clip by name, optionally within a particular imported asset root.
    HOTFISH_PUBLIC std::shared_ptr<AnimationClip> find(std::string_view name, const SceneNode* root = nullptr) const;

private:
    friend struct AnimationImport;
    friend class Scene;
    AnimationLibrary() = default;
    AnimationLibrary(const AnimationLibrary&) = delete;
    AnimationLibrary& operator=(const AnimationLibrary&) = delete;
    std::vector<std::shared_ptr<AnimationClip>> imported;
};

/// Playback of an imported clip on a set of render graph drawables.
class AnimationPlayer {
public:
    HOTFISH_PUBLIC ~AnimationPlayer();
    /// Sample the clip at a time in seconds, clamped to its duration.
    HOTFISH_PUBLIC void seek(double timeSeconds);
    /// The sampled position in seconds.
    HOTFISH_PUBLIC double time() const;
    /// Apply the sampled channels before drawing, and queue skinning for this frame.
    /// Passing a time also seeks to that position before applying.
    HOTFISH_PUBLIC void apply(DrawContext& frame, std::optional<double> timeSeconds = std::nullopt);

private:
    struct Impl;
    explicit AnimationPlayer(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl;
    friend class RenderGraph;
};

/// @brief A render graph, which contains a collection of drawable objects/scenes
class RenderGraph {
public:
    /// Release the compiled graph and the resources it owns.
    HOTFISH_PUBLIC ~RenderGraph();

    /// @brief Hotfish window this render graph is associated with
    HOTFISH_PUBLIC Window* window() const;
    /// The device that owns this render graph.
    HOTFISH_PUBLIC Device* ownerDevice() const;
    /// @brief Retrieve a drawable by its ID
    HOTFISH_PUBLIC Drawable* drawable(drawable_id node);
    /// @brief Get an animation by its ID
    HOTFISH_PUBLIC Animation* animation(animation_id id);
    /// Bind a scene clip to the selected drawables, or to all matching drawables when none are supplied.
    HOTFISH_PUBLIC std::unique_ptr<AnimationPlayer> bindAnimation(const AnimationClip& clip,
                                                                  std::span<Drawable* const> drawables = {});
    /// Get a morph instance in traversal order.
    HOTFISH_PUBLIC Morph* morph(drawable_id id, size_t index = 0);
    /// Number of morph instances in this drawable.
    HOTFISH_PUBLIC size_t morphCount(drawable_id id) const;
    /// Get the skin instance at the given index within a drawable.
    HOTFISH_PUBLIC Rig* rig(drawable_id id, size_t index = 0);
    /// Get the number of skin instances within a drawable.
    HOTFISH_PUBLIC size_t rigCount(drawable_id id) const;

    /// @brief Retrieve a set of drawables by their IDs
    template <typename ...Ids>
    auto drawables(Ids ...args) {
        return std::make_tuple(drawable(args)...);
    }

    /// @brief Retrieve a set of drawables by their IDs
    template <typename ...Ids>
    auto drawables(std::tuple<Ids...> ids) {
        return std::apply(
            [this](auto &&... args) { return drawables(args...); },
            ids);
    }

    /// @brief Retrieve the current view matrix
    /// @tparam Mat4 Matrix type to store the result in
    template <typename Mat4>
    Mat4 view() const {
        float *view, *viewInv, *proj, *projInv;
        PVptrs(view, viewInv, proj, projInv);
        return helpers::cons<Mat4>(view);
    }

    /// @brief Retrieve the current projection matrix
    /// @tparam Mat4 Matrix type to store the result in
    template <typename Mat4>
    Mat4 projection() const {
        float *view, *viewInv, *proj, *projInv;
        PVptrs(view, viewInv, proj, projInv);
        return helpers::cons<Mat4>(proj);
    }

    /// Select an imported lens or restore the default projection with nullptr.
    HOTFISH_PUBLIC void setProjection(const CameraProjection* lens);
    /// Update the projection for the frame before drawing or using the coordinate helpers.
    /// The optional offset shifts the projected image in normalized device coordinates.
    HOTFISH_PUBLIC void prepareProjection(DrawContext& frame, std::array<float, 2> offset = {});

    /// @brief Set the camera to look at a focal point
    /// @tparam Vec3 3-vector type
    /// @param cameraPosition The camera's world position
    /// @param focalPoint The focal point to look at
    /// @param upVector The camera's up vector
    /// @param transitionSeconds With a positive duration, move from the current pose in a
    /// straight line and rotate along the shortest arc. Drawing or preparing the projection
    /// advances the pose using the frame timestamp. A nonpositive duration sets it immediately.
    template <typename Vec3>
    void camera(const Vec3& cameraPosition, const Vec3& focalPoint, const Vec3& upVector, float transitionSeconds = 0) {
        float cpos[3] { cameraPosition[0], cameraPosition[1], cameraPosition[2] };
        float fp[3] { focalPoint[0], focalPoint[1], focalPoint[2] };
        float up[3] { upVector[0], upVector[1], upVector[2] };
        slerpCamera(cpos, fp, up, transitionSeconds);
    }

    /// @brief Sets the view transform
    template <typename Mat4>
    void camera(const Mat4& viewtransform) {
        const Mat4& m = viewtransform;
        float mij[4][4] = { 
            { m[0][0], m[0][1], m[0][2], m[0][3] },
            { m[1][0], m[1][1], m[1][2], m[1][3] },
            { m[2][0], m[2][1], m[2][2], m[2][3] },
            { m[3][0], m[3][1], m[3][2], m[3][3] },
        };
        setCamera(mij);
    }

    /// @brief Gets the world ray for a given window position
    /// @tparam Vec3 3-vector type to use
    /// @param coord The window coordinates
    /// @return A pair of (origin, direction) describing the ray from the window position into the scene
    template <typename Vec3>
    std::tuple<Vec3, Vec3> worldRay(WindowCoordinate coord) {
        float ray[2][3];
        worldRay(coord, ray);
        return std::make_tuple<Vec3, Vec3>(
            Vec3 { ray[0][0], ray[0][1], ray[0][2] },
            Vec3 { ray[1][0], ray[1][1], ray[1][2] });
    }

    /// @brief Convert a world-space coordinate to a screen coordinate
    HOTFISH_PUBLIC WindowCoordinate screenCoordinate(float x, float y, float z);

    /// @brief Returns the number of elapsed seconds since the render graph was created for a given frame
    /// @param dc The draw context identifying the frame
    HOTFISH_PUBLIC float elapsedSeconds(DrawContext* dc);

    /// The view transform, exposure and gamma the graph draws with, from its scene's view settings
    /// when it was created.
    HOTFISH_PUBLIC const ViewSettings& viewSettings() const;
    /// The lighting strategy selected when this graph was built.
    HOTFISH_PUBLIC ShadowMode shadowMode() const;
    /// Settings used by this graph's shadow samplers.
    HOTFISH_PUBLIC ShadowSettings shadowSettings() const;
    /// Adjust bias, filtering, cascade splits and occlusion between frames. Rebuild to change
    /// map resolution or cascade count, or to enable SSAO if no depth pass was allocated.
    HOTFISH_PUBLIC void setShadowSettings(ShadowSettings settings);
    /// Change the view settings from the next frame drawn. A graph created without a view transform
    /// has no view subpass, and one created with a view transform keeps it, so neither can change
    /// between ViewSettings::Transform::none and another transform.
    HOTFISH_PUBLIC void setViewSettings(const ViewSettings& settings);
    /// Current environment controls.
    HOTFISH_PUBLIC EnvironmentSettings environmentSettings() const;
    /// Change the environment without rebaking its maps.
    HOTFISH_PUBLIC void setEnvironmentSettings(EnvironmentSettings settings);
    /// Read the current postprocessing settings.
    HOTFISH_PUBLIC PostProcessing postProcessing() const;
    /// Adjust optical effects between frames. Enable dynamicOptics when starting without postprocessing.
    HOTFISH_PUBLIC void setOptics(std::optional<float> bloom = {}, std::optional<float> lensFlare = {},
                                  std::optional<float> threshold = {});
    /// Forget accumulated temporal samples after a cut or discontinuous scene change.
    HOTFISH_PUBLIC void resetHistory();
    /// Actual number of scene samples per pixel, after device limits.
    HOTFISH_PUBLIC int sampleCount() const;

private:
    friend class RenderGraphBuilder;
    friend class Drawable;
    friend class hotfish::canvas::CanvasRenderer;

    ResourceGroup& resourceGroup() const;
    Subpass& lastSceneSubpass() const;

    struct impl;
    std::unique_ptr<impl> pImpl;

    HOTFISH_PUBLIC RenderGraph(std::unique_ptr<impl>&& pImpl);
    void HOTFISH_PUBLIC worldRay(WindowCoordinate coord, float result[2][3]);
    void HOTFISH_PUBLIC slerpCamera(float cpos[3], float fp[3], float up[3], float transitionTime);
    void HOTFISH_PUBLIC setCamera(float m[4][4]);
    void HOTFISH_PUBLIC PVptrs(float*& view, float*& viewInv, float*& proj, float*& projInv) const;
};

/// @brief Factory for a render graph, to allow fine-grained control over what 
/// parts of a scene graph are rendered
class RenderGraphBuilder {
public:
    /// @brief Construct a builder for a given scene
    HOTFISH_PUBLIC RenderGraphBuilder(Scene* scene);
    /// Destroy the builder and discard its stored build configuration.
    HOTFISH_PUBLIC ~RenderGraphBuilder();
    /// Lighting strategy to use when creating a graph.
    ShadowMode shadowMode = ShadowMode::automatic;
    RenderGraphBuilder(const RenderGraphBuilder& that) = delete;
    RenderGraphBuilder& operator =(const RenderGraphBuilder& that) = delete;
    /// @brief Move constructor
    RenderGraphBuilder(RenderGraphBuilder&& that) noexcept = default;
    /// @brief Move assignment
    RenderGraphBuilder& operator =(RenderGraphBuilder&& that) noexcept = default;
    /// Prepare textures, geometry and independent pipeline state on a loading thread.
    /// Call once after configuring this builder, then hand it to the render thread
    /// and call create with the same resource group. Keep the scene and group
    /// alive and unchanged between these calls. Calling create directly is still supported.
    HOTFISH_PUBLIC void prepare(ResourceGroup* resourceGroup);
    /// @brief Create a render graph attached to a specific resource group and (optionally) render pass
    ///
    /// The graph adds a scene subpass, preceded by a G-buffer subpass in deferred mode. Blended
    /// techniques draw in a translucent subpass after the scene (see Technique::blended).
    /// If the scene's view settings have a view transform, the graph adds a view subpass last.
    std::unique_ptr<RenderGraph> HOTFISH_PUBLIC create(
        ResourceGroup* resourceGroup, RenderPass* renderPass = nullptr);
    /// @brief Create a render graph whose solid pipelines draw into the given subpass.
    ///
    /// If any technique is blended, the graph adds a translucent subpass after the given one, and if the
    /// scene's view settings have a view transform, a view subpass after those. The given subpass must
    /// then be the last subpass of its unfinalized pass.
    std::unique_ptr<RenderGraph> HOTFISH_PUBLIC create(ResourceGroup* resourceGroup, Subpass& subpass);
    /// Create a render graph whose solid pipelines draw into `subpass`, and whose blended pipelines draw
    /// into `translucent`, a later subpass of the same render pass. With a view transform, the graph adds
    /// a view subpass after `translucent`, which must then be the last subpass of its unfinalized pass.
    std::unique_ptr<RenderGraph> HOTFISH_PUBLIC create(ResourceGroup* resourceGroup, Subpass& subpass,
                                                      Subpass& translucent);
    /// @brief Create a drawable from a scene node and its descendants.
    /// The node must belong to the builder's scene.
    /// Light nodes in this subtree illuminate all drawables in the compiled graph.
    drawable_id HOTFISH_PUBLIC addDrawable(SceneNode* node);
    /// @brief Add a collection of drawables from scene nodes, returning their IDs
    template <typename ...Nodes>
    auto addDrawables(Nodes ...args) {
        return std::make_tuple(addDrawable(args)...);
    }

    /// @brief Indicates that a mesh vertex attribute will be animated, and returns a handle
    /// @param mesh The mesh that owns the attribute
    /// @param attribute The attribute name
    /// @param async If `true`, the animation will be asynchronous with rendering
    /// @return An `animation_id` which can later be used to drive the animation on the render graph
    HOTFISH_PUBLIC animation_id animateVertexAttribute(Mesh* mesh, std::string_view attribute, bool async = false);

    /// Specify a conservative local-space box for fitting shadow maps and culling shadow casters.
    /// Call after adding the drawable. The box must enclose every pose and displacement.
    /// By default, animated and storage-backed positions are reduced on the GPU each frame.
    HOTFISH_PUBLIC void setMeshBounds(Mesh* mesh, std::array<float, 3> minimum, std::array<float, 3> maximum);

    /// Read an already registered mesh attribute from a caller-owned GPU buffer.
    /// The region needs vertex-buffer usage and the attribute's packed layout.
    /// Its resource group must remain alive while recording draws that use it.
    HOTFISH_PUBLIC void bindVertexBuffer(Mesh* mesh, std::string_view attribute, BufferRegion region);
    /// Read a vertex attribute directly from packed tensor storage of matching scalar type and shape.
    /// Use shape (vertices, components), or (vertices,) for scalar attributes. Keep the storage alive for drawing.
    HOTFISH_PUBLIC void bindVertexTensor(Mesh* mesh, std::string_view attribute, const tensor::TensorView& view);

private:
    struct impl;
    std::unique_ptr<impl> pImpl;
};

/// @brief Change counter shared by a scene and the render graphs built from it
struct SceneRevision {
    /// Number of the scene's latest change that can alter how it draws.
    std::uint64_t value = 0;
    /// `false` once the scene is destroyed.
    bool alive = true;
};

/// @brief Scene node - the abstract base class for all scene graph nodes
class SceneNode {
public:
    /// @brief The name of this node
    std::string name;
    /// Optional imported camera. Scene loading leaves the renderer's camera unchanged.
    std::unique_ptr<ImportedCamera> camera;
    /// @brief A user-defined collection of properties on the node
    std::map<std::string, std::string> properties;
    /// @brief Back-pointer to the scene that owns this node
    Scene* const scene;

    virtual ~SceneNode() = default;
    /// @brief Visitor pattern - accept a visitor of a given type
    template <typename Visitor, typename... Args>
    void accept(Visitor& visitor, Args&& ... args);
    /// @brief Visitor pattern - accept a visitor of a given type
    template <typename RetVal, typename Visitor, typename... Args>
    RetVal accept(Visitor& visitor, Args&& ... args);
    /// @brief Find a node of a specific type by name
    /// @tparam NodeType Type of node to find
    /// @param name Name of the node
    /// @return The node, if found; `nullptr` otherwise
    template <typename NodeType>
    NodeType* find(std::string_view name);
    /// @brief Find a node by name
    inline SceneNode* find(std::string_view name) {
        return find<SceneNode>(name);
    }
    /// @brief Find all nodes of a given type
    template <typename NodeType>
    auto find();
    /// @brief Scene revision of this node's last change that can alter how it draws, or 0 if none
    std::uint64_t revision() const noexcept { return m_revision; }

protected:
    /// @brief Constructor (requires a `Scene` object)
    SceneNode(Scene* scene) : scene(scene) {}
    /// @brief Visitor pattern pure virtual function for derived classes to implement
    virtual void acceptImpl(helpers::SceneNodeVisitorBase& visitor) = 0;
    /// @brief Record a change that can alter how the node draws, so that render graphs update their draw lists
    inline void changed() noexcept;

private:
    std::uint64_t m_revision = 0;
};

/// @brief Mode for retrieving resources from URIs
enum ResourceResolveMode {
    /// @brief Read as a binary resource
    binary,
    /// @brief Read as a text resource
    text
};

/// @brief A function that can retrieve resources given a URI
typedef std::function<
    std::unique_ptr<std::istream> (std::string_view, ResourceResolveMode mode)
> resource_resolver_t;

/// @brief Proxy for an in-memory resource block held by the scene
struct Resource {
    /// @brief Construct from byte data
    Resource(const char* data, size_t size) : data(data), size(size) {}
    /// @brief Pointer to the data
    const char* data;
    /// @brief Size of the data
    const size_t size;
};

/// @brief A collection of in-memory resources
class ResourceCollection {
public:
    /// @brief Iterator type
    using iterator = typename std::vector<Resource>::const_iterator;
    /// @brief Const iterator type
    using const_iterator = typename std::vector<Resource>::const_iterator;
    /// @brief Fetch a resource by index
    Resource operator[](resource_t index) const {
        return m_resourceProxies[index];
    }
    /// @brief Iterator to the beginning of the collection
    iterator begin() const { return m_resourceProxies.cbegin(); }
    /// @brief Iterator to the end of the collection
    iterator end() const { return m_resourceProxies.cend(); }

    /// @brief Add a resource from a contiguously-iterable range
    ///
    /// This respects the underlying type of the collection, so for
    /// example it can be used on a `vector<Vec3>`. Note however that
    /// the iterators must be contiguous. We don't currently enforce
    /// this statically because we don't want to rely on C++20 features yet.
    /// @tparam It Collection iterator
    /// @param start Start of the range
    /// @param end End of the range
    /// @return The resource index
    template <typename It>
    inline resource_t add(It start, It end) {
        resource_t resourceIdx = std::size(m_resourceProxies);
        auto n = std::distance(start, end);
        size_t byteCount =
            sizeof(typename std::iterator_traits<It>::value_type) * n;
        auto ptr = future::to_address(start);
        auto ptrEnd = ptr + n;
        auto base = reinterpret_cast<const char*>(ptr);
        auto charEnd = reinterpret_cast<const char*>(ptrEnd);
        if (charEnd - base != byteCount)
            throw std::invalid_argument("Iterator is not contiguous");
        auto& v = m_storedResources.emplace_back(base, base + byteCount);
        m_resourceProxies.emplace_back(v.data(), v.size());
        return resourceIdx;
    }

    /// @brief Add a resource which is a view into an existing resource
    /// @param resource Existing resource
    /// @param offset Offset into the existing resource
    /// @param size Size of the view
    /// @return The index of the new resource
    inline resource_t addView(resource_t resource, size_t offset, size_t size) {
        resource_t resourceIdx = std::size(m_resourceProxies);
        auto& buf = m_resourceProxies[resource];
        m_resourceProxies.emplace_back(buf.data + offset, size);
        return resourceIdx;
    }

    /// @brief Add a resource from a stream iterator
    template <typename T>
    inline resource_t add(std::istreambuf_iterator<T> start,
                          std::istreambuf_iterator<T> end) {
        resource_t resourceIdx = std::size(m_resourceProxies);
        auto& v = m_storedResources.emplace_back(start, end);
        m_resourceProxies.emplace_back(v.data(), v.size());
        return resourceIdx;
    }

    /// @brief Add a resource from a file
    /// @param filename Name of the file
    /// @param mode File mode (text or binary, default binary)
    /// @return Index to the resource
    inline resource_t addFromFile(std::string_view filename,
                                  ResourceResolveMode mode = binary) {
        auto path = std::filesystem::path(filename);
        auto fileReader = fileResolver(path.parent_path().string());
        auto data = fileReader(filename, mode);
        auto begin = std::istreambuf_iterator<char>(*data);
        auto end = std::istreambuf_iterator<char>();
        return add(begin, end);
    }

    /// @brief Create a file resolver, optionally with a folder path
    static HOTFISH_PUBLIC resource_resolver_t fileResolver(std::string_view path = "");

    /// @brief Release all resources
    inline void releaseAll() {
        m_storedResources.clear();
        m_resourceProxies.clear();
    }

    /// @brief Get a `DataStream` for a resource
    /// @param id Resource ID
    /// @return A unique pointer to a suitable data stream
    inline std::unique_ptr<DataStream> getStream(resource_t id) {
        if (id >= m_resourceProxies.size()) throw std::out_of_range("invalid resource id");
        auto& res = m_resourceProxies[id];
        return std::make_unique<VectorDataStream<char>>(res.data, res.size);
    }

    /// @brief Get a `DataStream` for a resource
    /// @param id Resource ID
    /// @param byteOffset Offset into the resource
    /// @param byteCount Number of bytes to stream
    /// @return A unique pointer to a suitable data stream
    inline std::unique_ptr<DataStream> getStream(resource_t id, std::size_t byteOffset, std::size_t byteCount) {
        if (id >= m_resourceProxies.size()) throw std::out_of_range("invalid resource id");
        auto& res = m_resourceProxies[id];
        if (byteOffset > res.size || byteCount > res.size - byteOffset)
            throw std::out_of_range("request for stream larger than resource");
        return std::make_unique<VectorDataStream<char>>(res.data + byteOffset, byteCount);
    }

    /// @brief Get a `DataStream` for a resource
    /// @param id Resource ID
    /// @param byteOffset Offset into the resource
    /// @param itemSize Size of each item
    /// @param itemCount Number of items
    /// @param stride Stride between items
    /// @return A unique pointer to a suitable data stream
    inline std::unique_ptr<DataStream> getStream(resource_t id,
                                                 std::size_t byteOffset,
                                                 std::size_t itemSize,
                                                 std::size_t itemCount,
                                                 std::size_t stride) {
        if (itemSize == 0 || itemCount == 0)
            return std::make_unique<EmptyDataStream>();
        if (id >= m_resourceProxies.size())
            throw std::out_of_range("invalid resource id");
        auto& res = m_resourceProxies[id];
        stride = std::max(stride, itemSize);
        if (byteOffset > res.size || itemSize > res.size - byteOffset ||
            itemCount - 1 > (res.size - byteOffset - itemSize) / stride)
            throw std::out_of_range("request for stream larger than resource");
        if (stride == itemSize)
            return getStream(id, byteOffset, itemSize * itemCount);
        return std::make_unique<StridedStream>(res.data + byteOffset, itemSize, itemCount, stride);
    }

private:
    std::list<std::vector<char>> m_storedResources;
    std::vector<Resource> m_resourceProxies;

    class StridedStream : public DataStream {
        const char* start;
        std::size_t itemSize;
        std::size_t itemCount;
        std::size_t stride;
    public:
        StridedStream(const char* start, std::size_t itemSize, std::size_t itemCount, std::size_t stride) 
            : start(start), itemSize(itemSize), itemCount(itemCount), stride(stride) {
        }
        std::size_t bytesRemaining() override { return itemCount * itemSize; }
        std::size_t fetchChunk(char* dst, std::size_t maxbytes) override { 
            std::size_t n = std::min(itemCount, maxbytes / itemSize);
            std::size_t copied = 0;
            while (n > 0) {
                std::memcpy(dst, start, itemSize);
                dst += itemSize;
                copied += itemSize;
                --itemCount;
                if (itemCount != 0)
                    start += stride;
                --n;
            }
            return copied;
        }
    };
};

/// @brief Polymorphic type search over a collection
/// @tparam Node Types of nodes to retrieve
/// @tparam Iterator Collection iterator
template <typename Node, typename Iterator>
class polymorphic_type_search {
public:
    /// @brief iterator category
    using iterator_category = std::forward_iterator_tag;
    /// @brief difference type
    using difference_type = std::ptrdiff_t;
    /// @brief value type
    using value_type = Node*;
    /// @brief Pointer type
    using pointer = Node**;
    /// @brief Reference type
    using reference = Node*;

    /// @brief Construct given a collection range
    polymorphic_type_search(Iterator begin, Iterator end): iterator(begin), end(end) {
        if (iterator != end && dynamic_cast<Node*>(*iterator) == nullptr)
            ++ (*this);
    }

    /// @brief Dereference the iterator
    Node* operator*() {
        SceneNode* node = *iterator;
        auto current = dynamic_cast<Node*>(node);
        return current;
    }
    /// @brief Dereference the iterator
    Node* operator->() { return &*iterator; }
    /// @brief Equality comparison
    inline bool operator==(const polymorphic_type_search& b) const {
        return iterator == b.iterator;
    }
    /// @brief Inequality comparison
    inline bool operator!=(const polymorphic_type_search& b) const {
        return !(*this == b);
    }
    /// @brief Move to the next search result
    polymorphic_type_search& operator++() {
        while (++iterator != end) {
            if (dynamic_cast<Node*>(*iterator) != nullptr) {
                break;
            }
        }
        return *this;
    }
    /// @brief Move to the next search result
    polymorphic_type_search operator++(int) {
        polymorphic_type_search tmp = *this;
        ++(*this);
        return tmp;
    }

private:
    Iterator iterator;
    Iterator end;
};

/// @brief Abstract base class for scene metadata objects
class SceneMetadata {
public:
    virtual ~SceneMetadata() = default;
};

class Technique;

/// @brief A scene: contains one or more scene graphs
class Scene {
public:
    /// @brief An index into a collection of scene nodes
    struct Indexer {
        /// @brief Construct from a container and a node name
        Indexer(Scene* container, const char* name)
            : container(container), name(name) {}
        /// @brief Retrieve the indexed node
        inline operator SceneNode*() { return container->rootNodes.at(name); }
        /// @brief Replace the indexed node
        inline SceneNode* operator=(SceneNode* replacement) {
            helpers::dict_set(container->rootNodes, name, replacement);
            return replacement;
        }
        /// @brief Upcase to a concrete node type
        template <typename ConcreteNode>
        ConcreteNode* as() {
            return dynamic_cast<ConcreteNode*>(
                helpers::dict_get(container->rootNodes, name));
        }

    private:
        std::string name;
        Scene* container;
    };

    /// @brief View of the root nodes in this scene
    struct RootNodesView : public CollectionView<std::unordered_map<std::string, SceneNode*>> {
        /// @brief Construct from a scene
        RootNodesView(Scene* scene)
            : scene(scene), CollectionView(scene->rootNodes) {}
        /// @brief Lookup by name
        inline Indexer operator[](std::string_view name) {
            return Indexer(scene, name.data());
        }
        /// @brief Const lookup by name
        inline SceneNode* operator[](std::string_view name) const {
            return scene->rootNodes.at(name.data());
        }

    private:
        Scene* scene;
    };

    /// @brief Scene in-memory resources
    ResourceCollection resources;
    /// Animations loaded with assets in this scene.
    AnimationLibrary animations;
    /// The view settings that render graphs created from the scene start with. loadBlender sets them
    /// from the file's color management.
    ViewSettings viewSettings;
    /// Image-based lighting source. An empty pointer retains the built-in fallback lighting.
    std::shared_ptr<Environment> environment;
    /// Initial lighting and sky controls.
    EnvironmentSettings environmentSettings;
    /// Multisampling and postprocessing options for new graphs.
    PostProcessing postProcessing;
    /// Shadow map settings copied into new graphs.
    ShadowSettings shadowSettings;
    /// Lighting strategy for render graphs created from this scene.
    ShadowMode shadowMode = ShadowMode::automatic;
    /// @brief Scene root nodes (collection of scene graphs).
    RootNodesView nodes;
    /// @brief All nodes in the scene
    CollectionView<std::vector<SceneNode*>> all;

    /// Create an empty scene and its resource collection.
    Scene() : nodes(this), all(allNodes), resources() {}
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;
    /// Release the scene's nodes and resources.
    inline ~Scene() {
        m_revision->alive = false;
        for (auto node : allNodes) delete node;
    }

    /// @brief Number of the latest change to any node that can alter how the scene draws
    std::uint64_t revision() const noexcept { return m_revision->value; }

    /// @brief Typed scene node collection
    /// @tparam Node Type of node to iterate
    template <typename Node>
    class IterateByType {
    public:
        /// @brief Iterator type
        using iterator = polymorphic_type_search<Node, std::vector<SceneNode*>::iterator>;

        /// @brief Construct from a scene
        IterateByType(Scene* scene) : scene(scene) { }
        /// @brief Get an iterator to the first node of type `Node`
        iterator begin() { return iterator(scene->allNodes.begin(), scene->allNodes.end()); }
        /// @brief Get an iterator to the end of the collection
        iterator end() { return iterator(scene->allNodes.end(), scene->allNodes.end()); }

    private:
        Scene* scene;
    };

    /// @brief Get an iterable collection of nodes of a given type
    template <typename Node>
    IterateByType<Node> nodesOfType() {
        return IterateByType<Node>(this);
    }

    /// @brief Add a new node to the scene
    /// @tparam Node Node type
    /// @tparam ...Args Constructor argument types
    /// @param ...args Constructor arguments
    /// @return A pointer to the added node
    template <typename Node, typename... Args>
    inline Node* add(Args&& ... args) {
        SceneNode* node = new Node(this, std::forward<Args>(args)...);
        allNodes.push_back(node);
        return static_cast<Node*>(node);
    }

    /// @brief Create a render graph for this scene
    /// @return A unique pointer to a render graph builder
    inline std::unique_ptr<RenderGraphBuilder> addRenderer() {
        return std::make_unique<RenderGraphBuilder>(this);
    }

    /// @brief Create a render graph and a collection of drawables (convenience method)
    ///
    /// Example usage:
    ///   `auto [rg, draw1, draw2] = scene->createDrawables(window.get(), scene->rootNodes["A"], scene->rootNodes["B"]);`
    /// @tparam ...Nodes Node types of drawable nodes
    /// @param resourceGroup Resource group (or window) that will own the render graph
    /// @param ...nodes Nodes for which to create drawables
    /// @return A tuple with the first element being the render graph, and subsequent elements being the drawables
    template <typename ...Nodes>
    auto createDrawables(ResourceGroup* resourceGroup, Nodes ...nodes) {
        auto rgb = addRenderer();
        auto ids = rgb->addDrawables(nodes...);
        auto rg = rgb->create(resourceGroup, nullptr);
        auto drawables = rg->drawables(ids);
        return std::tuple_cat(std::make_tuple(std::move(rg)), drawables);
    }

    /// @brief Create a render graph and a collection of drawables (convenience method)
    ///
    /// Example usage:
    ///   `auto [rg, draw1, draw2] = scene->createDrawables(window.get(), scene->rootNodes["A"], scene->rootNodes["B"]);`
    /// @tparam ...Nodes Node types of drawable nodes
    /// @param resourceGroup Resource group (or window) that will own the render graph
    /// @param renderPass Render pass to bind the render graph to
    /// @param ...nodes Nodes for which to create drawables
    /// @return A tuple with the first element being the render graph, and subsequent elements being the drawables
    template <typename... Nodes>
    auto createDrawables(ResourceGroup* resourceGroup, RenderPass* renderPass, Nodes... nodes) {
        auto rgb = addRenderer();
        auto ids = rgb->addDrawables(nodes...);
        auto rg = rgb->create(resourceGroup, renderPass);
        auto drawables = rg->drawables(ids);
        return std::tuple_cat(std::make_tuple(std::move(rg)), drawables);
    }

    /// @brief Set scene metadata
    /// @tparam T Type of metadata (derived from @ref SceneMetadata)
    /// @param key Metadata key
    /// @param data Metadata value
    template <typename T>
    void setMetadata(std::string_view key, std::unique_ptr<T>&& data) {
        metadata.insert_or_assign(std::string(key), std::unique_ptr<SceneMetadata>(std::move(data)));
    }

    /// @brief Get scene metadata
    /// @tparam T Type of metadata
    /// @param key Metadata key
    /// @return Metadata value
    template <typename T>
    T* getMetadata(std::string_view key) {
        auto it = metadata.find(std::string(key));
        if (it == metadata.end()) return nullptr;
        return dynamic_cast<T*>(it->second.get());
    }

    /// @brief Get one of the built-in rendering techniques
    ///
    /// Several techniques are built in to the engine, including:
    ///
    ///   | Name      | Description                              |
    ///   | :-------- | :--------------------------------------- |
    ///   | pbr       | Physically-based rendering               |
    ///   | skybox    | Atmospheric background                   |
    ///   | wireframe | Wireframe rendering of triangular meshes |
    ///
    /// A built-in technique will come initialized with default
    /// parameters, which may be overridden by creating a new
    /// @ref Material node for the technique.
    ///
    /// @param name Name of the technique
    /// @return A `Technique` node
    HOTFISH_PUBLIC Technique* builtinTechnique(std::string_view name);
    /// Add a generated shader technique compatible with the scene render graph.
    HOTFISH_PUBLIC Technique* addTechnique(const shader::ShaderDef& definition,
                                           const shader::PipelineConfiguration& configuration);
    /// @brief Load a Wavefront .obj file from a stream
    HOTFISH_PUBLIC SceneNode* loadWavefrontObj(std::istream& stream);
    /// @brief Load a Wavefront .obj file from a file
    SceneNode* loadWavefrontObj(std::string_view filename) {
        auto path = std::filesystem::path(filename);
        auto resolver = ResourceCollection::fileResolver(path.parent_path().string());
        auto file = resolver(filename, text);
        return loadWavefrontObj(*file);
    }
    /// @brief Load a Blender file from a stream, with a resolver for external resources
    /// Supports legacy and Blender 5.x file headers, including Zstandard compression.
    /// The resolver receives external image paths, with Blender's `//` prefix removed
    /// for paths relative to the blend file. Decompress legacy gzip files before importing.
    /// Individual data blocks are limited to 2 GiB minus one byte.
    /// Displacement and Vector Displacement connected to Material Output offset
    /// the imported vertices at render time. The mesh's existing resolution is used.
    /// Imports the rest skeleton and bone vertex-group weights from the first
    /// render-enabled Armature modifier that uses vertex groups on each mesh.
    /// Each weighted mesh has a rig in its own bind space and uses linear blend
    /// skinning. Blender pose animation and the modifier's other deformation
    /// settings are outside the scope of this importer.
    /// Sets the scene's viewSettings from the file's color management: Standard, AgX and Khronos PBR
    /// Neutral are drawn as such, Filmic as AgX, and others as Standard. Looks and curves are ignored.
    HOTFISH_PUBLIC SceneNode* loadBlender(std::istream& stream, resource_resolver_t resolver);
    /// Load using the specified morph target policy.
    HOTFISH_PUBLIC SceneNode* loadBlender(std::istream& stream, resource_resolver_t resolver, MorphMode mode);
    /// @brief Load a Blender file from a stream
    SceneNode* loadBlender(std::istream& stream, MorphMode mode = MorphMode::bake) {
        return loadBlender(stream, ResourceCollection::fileResolver(), mode);
    }
    /// @brief Load a Blender file given a filename
    HOTFISH_PUBLIC SceneNode* loadBlender(std::string_view filename);
    HOTFISH_PUBLIC SceneNode* loadBlender(std::string_view filename, MorphMode mode);
    /// @brief Load a glTF file from a stream, with a resolver for external resources
    HOTFISH_PUBLIC SceneNode* loadglTF(std::istream& stream, resource_resolver_t resolver);
    /// Load using the specified morph target policy.
    HOTFISH_PUBLIC SceneNode* loadglTF(std::istream& stream, resource_resolver_t resolver, MorphMode mode);
    /// @brief Load a glTF file from a stream
    inline SceneNode* loadglTF(std::istream& stream, MorphMode mode = MorphMode::bake) {
        return loadglTF(stream, ResourceCollection::fileResolver(), mode);
    }
    /// @brief Load a glTF file given a filename
    inline SceneNode* loadglTF(std::string_view filename, MorphMode mode = MorphMode::bake) {
        auto path = std::filesystem::path(filename);
        auto resolver = ResourceCollection::fileResolver(path.parent_path().string());
        auto file = resolver(path.filename().string(), binary);
        return loadglTF(*file, resolver, mode);
    }

private:
    friend class SceneNode;
    friend class RenderGraphBuilder;
    friend struct AnimationImport;
    std::unordered_map<std::string, SceneNode*> rootNodes;
    std::unordered_map<std::string, std::unique_ptr<SceneMetadata>> metadata;
    std::vector<SceneNode*> allNodes;
    std::shared_ptr<SceneRevision> m_revision = std::make_shared<SceneRevision>();
};

inline void SceneNode::changed() noexcept {
    m_revision = ++scene->m_revision->value;
}

/// @brief Base class for container-like scene nodes
class ContainerBase : public SceneNode {
public:
    /// @brief Node collection type
    using collection_type = CollectionView<std::vector<SceneNode*>>;
    
    /// @brief View of this node's children
    collection_type children;

    /// @brief Number of children in the collection
    size_t size() const { return m_children.size(); }

    /// @brief Retrieve a child of a specific type by name
    template <typename Node>
    Node* child(std::string_view name) {
        for (auto c : m_children) {
            if (c->name == name) {
                auto typed = dynamic_cast<Node*>(c);
                if (typed != nullptr)
                    return typed;
            }
        }
        return nullptr;
    }

protected:
    /// @brief The child collection
    std::vector<SceneNode*> m_children;
    friend class Scene;
    /// @brief Construct (requires `Scene`)
    ContainerBase(Scene* scene) : SceneNode(scene), children(m_children) {}
    /// @brief Overridable - insert a new child into the collection at `index`
    virtual void insertChild(int index, SceneNode* child) {
        auto it = m_children.begin();
        std::advance(it, index);
        m_children.insert(it, child);
        changed();
    }
    /// @brief Overridable - remove a child from the collection at `index`
    virtual void removeChild(int index) {
        auto it = m_children.begin();
        std::advance(it, index);
        m_children.erase(it);
        changed();
    }
    /// @brief Remove a child by its pointer (calls `removeChild(index)`)
    bool removeChild(SceneNode* node) {
        auto it = m_children.begin();
        for (int i = 0; it != m_children.end(); ++i, ++it) {
            if (*it == node) {
                removeChild(i);
                return true;
            }
        }
        return false;
    }
    /// @brief Return a collection view spanning a range of children
    collection_type childSpan(int begin, int end) {
        return collection_type(m_children,
                               m_children.begin() + begin,
                               m_children.begin() + end);
    }
};

/**
 * \brief Container node
 * 
 * Containers are the 'classic' scene graph nodes, which contain any number of
 * child nodes drawn in sequence. Child nodes can modify the appearance of
 * subsequent nodes (siblings and their descendants). The container restores
 * the original state after all the child nodes are drawn. This means child
 * nodes cannot affect the state of their cousins or more distant relations.
 * 
 * Typically a container will contain a list of transforms or other state
 * mutators, followed by a list of drawables. For example:
 *
 * \code
 * auto texturedMesh = scene->add<Container>();
 * texturedMesh->add(texture);
 * texturedMesh->add(material);
 * texturedMesh->add(mesh);
 * // drawing `texturedMesh` will apply `texture` and `material` before
 * // drawing `mesh`.
 * \endcode
 * 
 * \see Apply, Parallel
 */
class Container : public ContainerBase {
public:
    /// @brief Add a child node
    void add(SceneNode* child) { insertChild(size(), child); }
    /// @brief Remove a child node
    void remove(SceneNode* child) { removeChild(child); }

protected:
    friend class Scene;
    
    /// @brief Construct (requires a scene)
    /// @param scene 
    Container(Scene* scene) : ContainerBase(scene) {}
    
    /// @brief Construct with children
    template <typename ...Node>
    Container(Scene* scene, Node... children) : ContainerBase(scene) {
        (add(children), ...);
    }

    /// @brief Construct with children from an iterable range
    template <typename Iterator>
    Container(Scene* scene, Iterator begin, Iterator end) : ContainerBase(scene) {
        for (auto it = begin; it != end; ++it)
            add(*it);
    }

    /// @brief Construct from a list of children
    template <typename List>
    Container(Scene* scene, const List& list) : ContainerBase(scene) {
        for (SceneNode* it : list)
            add(it);
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Container)
};

/**
 * \brief A container whose children are independent of each other
 * 
 * Parallel containers draw their children in parallel, each with its own
 * state. Unlike classic scene graph `Container` nodes, children of a
 * `Parallel` collection do not have any effect on each other. The rendering
 * back-end may elect to draw the children in any order and/or simultaneously.
 * This makes parallel containers a poor choice when the order of drawing matters.
 * 
 * \see Apply, Container
 */
class Parallel : public ContainerBase {
public:
    /// @brief Add a child to the container
    void add(SceneNode* child) { insertChild(size(), child); }
    /// @brief Remove a child from the container
    void remove(SceneNode* child) { removeChild(child); }

protected:
    friend class Scene;
    /// @brief Construct (requires a `Scene`)
    Parallel(Scene* scene) : ContainerBase(scene) {}

    /// @brief Construct with a set of children
    template <typename... Node>
    Parallel(Scene* scene, Node... children) : ContainerBase(scene) {
        (add(children), ...);
    }

    /// @brief Construct from an iterable range of children
    template <typename Iterator>
    Parallel(Scene* scene, Iterator begin, Iterator end)
        : ContainerBase(scene) {
        for (auto it = begin; it != end; ++it) add(*it);
    }

    /// @brief Construct from a list of children
    template <typename List>
    Parallel(Scene* scene, const List& list) : ContainerBase(scene) {
        for (SceneNode* it : list) add(it);
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Parallel)
};

/**
 * \brief Apply-then-draw container
 * 
 * Apply containers are a hybrid of parallel and serial containers. The list
 * of children is divided into two sections: the state mutators, and the
 * drawing actions. All state mutators will be completed (in sequence) before
 * any of the drawing actions are performed. However, the drawing actions
 * will progress in parallel, without impacting each other's state. Conceptually,
 * each drawable gets an independent copy of the state to work with, and they
 * run on parallel threads.
 */
class Apply : public ContainerBase {
public:
    /// Initial weights shared by the mesh primitives in this scope.
    void setMorph(std::shared_ptr<const MorphWeights> value) {
        appliedMorph = std::move(value);
        changed();
    }
    const std::shared_ptr<const MorphWeights>& morph() const { return appliedMorph; }
    /// Skin the meshes in this scope. Each drawable obtains its own pose and output buffers.
    void setSkin(std::shared_ptr<const Skin> skin) {
        appliedSkin = std::move(skin);
        changed();
    }
    /// Get the skin assigned to this scope, if any.
    const std::shared_ptr<const Skin>& skin() const { return appliedSkin; }
    /// @brief Set state prior to drawing other children
    Apply* set(SceneNode* state) {
        insertChild(stateCount++, state);
        return this;
    }
    /// @brief Set state prior to drawing other children
    template<typename Node, typename... Args>
    Apply* set(Args&&...args) {
        Node* state = scene->add<Node>(std::forward<Args>(args)...);
        insertChild(stateCount++, state);
        return this;
    }
    /// @brief Add a child that is drawn after state is set
    Apply* then(SceneNode* next) {
        insertChild(size(), next);
        return this;
    }
    /// @brief Add children that are drawn after state is set
    template <typename Node, typename... Args>
    Apply* then(Args&&... args) {
        Node* action = scene->add<Node>(std::forward<Args>(args)...);
        insertChild(size(), action);
        return this;
    }
    /// @brief The collection of state setters
    collection_type state() { return childSpan(0, stateCount); }
    /// @brief The collection of actions that happen after state
    collection_type actions() {
        return childSpan(stateCount, size());
    }

protected:
    friend class Scene;
    /// @brief Number of items in the state collection
    int stateCount;
    /// Skin definition applied to the scope's meshes.
    std::shared_ptr<const Skin> appliedSkin;
    std::shared_ptr<const MorphWeights> appliedMorph;
    /// @brief Construct (requires a `Scene`)
    Apply(Scene* scene) : ContainerBase(scene), stateCount(0) {}
    /// @brief Construct with a name
    Apply(Scene* scene, std::string_view name) : ContainerBase(scene), stateCount(0) {
        this->name = name;
    }
    /// @brief Construct with a transform and a target (typical case)
    Apply(Scene* scene, SceneNode* transform, SceneNode* target) : ContainerBase(scene), stateCount(1) {
        insertChild(0, transform);
        insertChild(1, target);
    }

    /// @brief Overridden to ensure `stateCount` is correctly updated
    void removeChild(int index) override {
        if (index < stateCount)
            --stateCount;
        ContainerBase::removeChild(index);
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Apply)
};

namespace helpers {
template <typename T>
static constexpr auto implements_double_index(int) -> std::enable_if_t<
    std::is_same_v<float&,
                   decltype(std::declval<decltype(std::declval<T>()[0])>()[0])>,
    bool> {
    return true;
}

template <typename T>
static constexpr bool implements_double_index(double) {
    return false;
}
};

template <typename T>
static constexpr bool implements_double_index() {
    return helpers::implements_double_index<T>(1);
}

namespace helpers {

/// @brief Helper class to iterate over matrix-like objects
template <typename ArrayLike, typename enable_t = void>
struct MaybeMatrixIterator {
    /// @brief Construct with a matrix-like object
    MaybeMatrixIterator(const ArrayLike& arr) : arr(arr), k(0) {}
    /// @brief Derefeence current element
    float operator*() const { return arr[k]; }
    /// @brief Move to next element
    MaybeMatrixIterator operator++(int) {
        MaybeMatrixIterator result(*this);
        ++k;
        return result;
    }
    /// @brief The matrix-like object
    const ArrayLike& arr;
    /// @brief Current column index
    int k;
};

/// @brief Iterate over a matrix-like object if it implements double-indexing i.e. M[j][i]
/// @tparam MatrixLike 
template <typename MatrixLike>
struct MaybeMatrixIterator
        <MatrixLike, typename std::enable_if<hotfish::scene::implements_double_index<MatrixLike>()>::type>
{
    /// @brief Construct from matrixlike
    MaybeMatrixIterator(const MatrixLike& arr) : arr(arr), i(0), j(0) {}
    /// @brief Dereference current element
    float operator*() const { return arr[j][i]; }
    /// @brief Move to next element
    MaybeMatrixIterator operator++(int) {
        MaybeMatrixIterator result(*this);
        if (++i == 4) {
            i = 0;
            ++j;
        };
        return result;
    }
    /// @brief The matrixlike array
    const MatrixLike& arr;
    /// @brief Row index
    int i;
    /// @brief Column index
    int j;
};
}  // namespace helpers

/**
 * \brief Model-space transform node
 * 
 * Transform nodes alter the current Model matrix with a general affine
 * transformation. For convenience, they can be constructed from and converted
 * to any objects that follow the GLSL conventions for mat4 objects (note that
 * this means data is in column-major order!)
 *
 * A view transform can use the built-in linear algebra types.
 *
 * \code
 * auto view = hotfish::linalg::lookAt({0, -10, 2}, {0, 0, 0}, {0, 0, 1});
 * auto* transformNode = scene->add<Transform>(view);
 * auto viewCopy = transformNode->get<hotfish::linalg::Mat4f>();
 * \endcode
 */
class Transform : public SceneNode {
public:
    /// @brief Transformation affine matrix, as four columns. Change it with the methods below.
    const float (&matrix)[4][4] = m_matrix;

    /// @brief Set the transformation from a matrix-like object
    template <typename T>
    Transform* set(const T& otherMatrix) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) m_matrix[i][j] = otherMatrix[i][j];
        changed();
        return this;
    }

    /// @brief Get the transformation as a specific matrix type
    template <typename T>
    T get() const {
        return T(matrix[0][0], matrix[0][1], matrix[0][2], matrix[0][3],
                 matrix[1][0], matrix[1][1], matrix[1][2], matrix[1][3],
                 matrix[2][0], matrix[2][1], matrix[2][2], matrix[2][3],
                 matrix[3][0], matrix[3][1], matrix[3][2], matrix[3][3]);
    }

    /// @brief In-place multiply the transform with a matrixlike object
    template<typename Matrix>
    Transform* multiply(const Matrix& other) {
        for (int j = 0; j < 4; ++ j) {
            float i0 = other[0][0] * matrix[j][0] + other[1][0] * matrix[j][1] +
                       other[2][0] * matrix[j][2] + other[3][0] * matrix[j][3];
            float i1 = other[0][1] * matrix[j][0] + other[1][1] * matrix[j][1] +
                       other[2][1] * matrix[j][2] + other[3][1] * matrix[j][3];
            float i2 = other[0][2] * matrix[j][0] + other[1][2] * matrix[j][1] +
                       other[2][2] * matrix[j][2] + other[3][2] * matrix[j][3];
            float i3 = other[0][3] * matrix[j][0] + other[1][3] * matrix[j][1] +
                       other[2][3] * matrix[j][2] + other[3][3] * matrix[j][3];
            m_matrix[j][0] = i0;
            m_matrix[j][1] = i1;
            m_matrix[j][2] = i2;
            m_matrix[j][3] = i3;
        }
        changed();
        return this;
    }

    /// @brief Rotate by `angle` radians about the axis `(x, y, z)` through the parent origin.
    ///
    /// Positive angles follow the right-hand rule. The axis is normalized automatically.
    /// A zero angle or zero axis leaves the transform unchanged.
    /// Each call also rotates any existing translation. Returns this transform for chaining.
    Transform* rotate(float x, float y, float z, float angle) {
        return multiply(linalg::rotationFromAxisAngle(x, y, z, angle));
    }

    /// @brief Rotate about the parent origin using a quaternion `(x, y, z, w)`.
    ///
    /// For an angle in radians, multiply the unit rotation axis by
    /// `sin(angle / 2)` to get `(x, y, z)`. The scalar component is `w = cos(angle / 2)`.
    /// `(0, 0, 0, 1)` is the identity. With a nonzero axis, `w = 0` gives a half-turn.
    /// The all-zero quaternion is treated as the identity.
    ///
    /// Each call also rotates any existing translation. Returns this transform for chaining.
    Transform* rotateQuaternion(float x, float y, float z, float w) {
        return multiply(linalg::rotationFromQuaternion(x, y, z, w));
    }

    /// @brief Add the offset `(x, y, z)` along the parent axes.
    ///
    /// Earlier rotations and scales leave this offset unchanged.
    /// Returns this transform for chaining.
    Transform* translate(float x, float y, float z) {
        for (int j = 0; j < 4; ++ j) {
            m_matrix[j][0] += m_matrix[j][3] * x;
            m_matrix[j][1] += m_matrix[j][3] * y;
            m_matrix[j][2] += m_matrix[j][3] * z;
        }
        changed();
        return this;
    }

    /// @brief Scale along the parent axes by factors `(x, y, z)`.
    ///
    /// Each factor also scales the corresponding component of any existing
    /// translation. Returns this transform for chaining.
    Transform* scale(float x, float y, float z) {
        for (int j = 0; j < 4; ++j) {
            m_matrix[j][0] *= x;
            m_matrix[j][1] *= y;
            m_matrix[j][2] *= z;
        }
        changed();
        return this;
    }

    /// @brief Scale uniformly about the parent origin by a factor of `s`.
    ///
    /// This also multiplies any existing translation by `s`.
    /// Returns this transform for chaining.
    inline Transform* scale(float s) { return scale(s, s, s); }

protected:
    friend class Scene;
    /// @brief Matrix storage, as four columns
    float m_matrix[4][4];
    /// @brief Construct (requires a `Scene`)
    Transform(Scene* scene) : SceneNode(scene) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) m_matrix[i][j] = 0.0f;
        for (int i = 0; i < 4; ++i) m_matrix[i][i] = 1.0f;
    }
    /// @brief Construct with column-major matrix data
    Transform(Scene* scene, float data[4][4]) : SceneNode(scene) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) m_matrix[i][j] = data[i][j];
    }
    /// @brief Construct from columns of an affine matrix
    Transform(Scene* scene, float col0[4], float col1[4], float col2[4],
              float col3[4])
        : SceneNode(scene) {
        for (int i = 0; i < 4; ++i) {
            m_matrix[0][i] = col0[i];
            m_matrix[1][i] = col1[i];
            m_matrix[2][i] = col2[i];
            m_matrix[3][i] = col3[i];
        }
    }
    /// @brief Construct from a matrix-like object
    template<typename Array>
    Transform(Scene* scene, const Array& arr) : SceneNode(scene) {
        helpers::MaybeMatrixIterator it(arr);
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                m_matrix[j][i] = *it++;
    }
    /// @brief Construct with explicit matrix entries
    Transform(Scene* scene, float m00, float m01, float m02, float m03,
              float m10, float m11, float m12, float m13, float m20, float m21,
              float m22, float m23, float m30, float m31, float m32, float m33)
        : SceneNode(scene) {
        m_matrix[0][0] = m00;
        m_matrix[0][1] = m01;
        m_matrix[0][2] = m02;
        m_matrix[0][3] = m03;
        m_matrix[1][0] = m10;
        m_matrix[1][1] = m11;
        m_matrix[1][2] = m12;
        m_matrix[1][3] = m13;
        m_matrix[2][0] = m20;
        m_matrix[2][1] = m21;
        m_matrix[2][2] = m22;
        m_matrix[2][3] = m23;
        m_matrix[3][0] = m30;
        m_matrix[3][1] = m31;
        m_matrix[3][2] = m32;
        m_matrix[3][3] = m33;
    }
    HOTFISH_ACCEPTS_VISITORS(hotfish, Transform)
};

/// @brief A texture node
///
/// A texture holds encoded image data in a scene resource, or refers to a GPU image, such as the
/// target of another render pass, that render graphs sample as it is when each frame draws.
class Texture : public SceneNode {
public:
    /// @brief Gets the resource id for this texture (forces load to memory).
    /// @throws `std::logic_error` if the texture samples a GPU image
    resource_t imageResource() const {
        if (m_image)
            throw std::logic_error("the texture samples a GPU image, not a scene resource");
        return resource;
    }
    /// Whether the RGB channels use the sRGB transfer function. The format of a GPU image decides this instead.
    bool usesSRGB() const { return srgb; }
    /// The GPU image the texture samples, or `nullptr` if it samples its scene resource.
    hotfish::Image* image() const { return m_image; }
    /// @brief Sample a GPU image instead of the scene resource, or the resource again for `nullptr`.
    ///
    /// The image must be a two-dimensional image on the device of the render graphs that draw the
    /// texture, and it must outlive them. A render graph reads the texture's source when it is created.
    /// To sample a render target as it is drawn in each frame, record its pass before the graph's draws:
    /// a draw in the same render pass cannot sample the pass's own target.
    /// @return `this`, for setter-chaining
    Texture* setImage(hotfish::Image* image) {
        if (!image && !hasResource)
            throw std::invalid_argument("the texture has no scene resource to sample instead of a GPU image");
        m_image = image;
        return this;
    }
protected:
    friend class Scene;
    /// @brief Load a texture from an image file
    Texture(Scene* scene, std::string_view filename) : SceneNode(scene), hasResource(true) {
        resource = scene->resources.addFromFile(filename);
    }
    /// @brief Load a texture from a resource
    Texture(Scene* scene, resource_t imageResource, bool srgb = true)
        : SceneNode(scene), resource(imageResource), srgb(srgb), hasResource(true) {}
    /// @brief Sample a GPU image (see @ref setImage)
    Texture(Scene* scene, hotfish::Image* image) : SceneNode(scene), resource{}, m_image(image) {
        if (!image)
            throw std::invalid_argument("a texture requires a GPU image");
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Texture)

private:
    resource_t resource;
    bool srgb = true;
    bool hasResource = false;
    hotfish::Image* m_image = nullptr;
};

/// @brief A render buffer (~= Vulkan render pass attachment)
struct RenderBuffer {
    /// @brief Name of the buffer
    std::string name;
    /// @brief Pixel format of the buffer
    hotfish::ImageFormat format;
};

/// @brief A feature of a rendering technique, describing dependencies between passes
struct PipelineFeature {
    /// @brief Feature name
    std::string name;
    /// @brief Render buffers read from
    std::vector<RenderBuffer> reads;
    /// @brief Render buffers written to
    std::vector<RenderBuffer> writes;
    /// @brief Conditions this feature depends upon
    std::vector<std::string> depends;
    /// @brief Conditions this feature satisfies
    std::vector<std::string> satisfies;
};

class Material;

/// @brief A rendering technique / shader pipeline configuration
class Technique : public ContainerBase {
    using ShaderMap = std::unordered_map<hotfish::ShaderType, hotfish::Shader>;

public:
    /// @brief Iterator type
    using iterator = typename ShaderMap::const_iterator;
    /// @brief Pipeline features, used to determine pass dependencies
    std::vector<PipelineFeature> features;
    /// @brief Pipeline configuration - parameters, push constants, etc.
    shader::PipelineConfiguration configuration;
    /// @brief The vertex inputs
    std::vector<shader::VertexInput> vertexInputs;
    /// Whether the render graph checks mesh streams against the technique's vertex inputs.
    bool requiresVertexInputs() const { return strictVertexInputs; }
    /// @brief Whether fragments blend over what is behind them, rather than replacing it
    ///
    /// A render graph draws blended techniques in a translucent subpass after every solid draw, from
    /// back to front within each drawable, testing depth without writing it. Their fragment shaders
    /// output colors with straight (not premultiplied) alpha. A technique compiled from a shader graph
    /// is blended if its fragment color has `Coverage::Blended`. Render graphs read this when created.
    bool blended() const { return m_blended; }
    /// @brief Set whether fragments blend over what is behind them (see @ref blended)
    /// @return `this`, for setter-chaining
    Technique* setBlended(bool blended) {
        m_blended = blended;
        return this;
    }
    /// @brief Default parameter values
    DynamicGLSLStruct defaultParameterValues;
    /// @brief `true` if this pipeline has a shader for the specified stage
    bool hasShader(hotfish::ShaderType type) const {
        return m_shaders.find(type) != m_shaders.end();
    }
    /// @brief Set the shader for a specified stage
    void setShader(hotfish::ShaderType type, const hotfish::Shader& shader) {
        m_shaders.insert_or_assign(type, shader);
    }
    /// @brief Retrieve the shader for the specified stage
    /// @throws `std::out_of_range` if there is no shader for that stage
    const hotfish::Shader& shader(hotfish::ShaderType type) const {
        auto it = m_shaders.find(type);
        if (it == m_shaders.end())
            throw std::out_of_range("no shader of that type");
        return it->second;
    }
    /// @brief Return an iterable collection of the shaders in the pipeline
    CollectionView<ShaderMap> shaders() const {
        return CollectionView<ShaderMap>(m_shaders);
    }

    /// @brief Create a material for this technique using default parameters
    ///
    /// This is equivalent to `scene->add<Material>(technique)` and is provided
    /// for convenience.
    Material* createMaterial();
protected:
    friend class Scene;
    /// @brief Construct (requires a `Scene`)
    Technique(Scene* scene) : ContainerBase(scene) {}

    /// @brief Construct with a shader definition and pipeline configuration
    Technique(Scene* scene, const shader::ShaderDef& def, const shader::PipelineConfiguration& config)
        : ContainerBase(scene) {
        assemble(def, config);
    }

    /// @brief Construct with a shader graph, vertex parameters, and pipeline configuration
    Technique(Scene* scene, const shader::ShaderGraph& graph,
              const shader::VertexParameters& vertexParams,
              const shader::PipelineConfiguration& config)
        : ContainerBase(scene) {
        assemble(graph.compile(vertexParams), config);
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Material)

private:
    ShaderMap m_shaders;
    bool strictVertexInputs = false;
    bool m_blended = false;

    void assemble(const shader::ShaderDef& def,
                  const shader::PipelineConfiguration& config) {
        this->configuration = config;
        this->configuration.rayScene = def.rayScene;
        this->configuration.storage = def.storage;
        this->vertexInputs = def.vertexInputs;
        this->defaultParameterValues = def.defaultValues;
        this->m_blended = def.blended;
        for (auto& stg : def.stages) {
            auto bound = stg.bind(this->configuration);
            try {
                this->setShader(ShaderType(stg.type), bound);
            } catch (const hotfish::ShaderCompileError& err) {
                throw shader::ShaderDefinitionError(err, def, config);
            }
        }
    }
};

/// @brief Material parameters
class Material : public ContainerBase {
public:
    /// @brief Gets the material technique
    Technique* technique() const { return m_technique; }

    /// @brief Sets the material technique
    /// @return `this`, for setter-chaining
    Material* setTechnique(Technique* technique) {
        if (technique != nullptr && technique->scene != this->scene)
            throw std::logic_error("Cannot reference technique from another scene");
        auto old = m_technique;
        auto oldParams = std::move(m_params);
        auto oldTex = std::move(m_texSlots);
        m_technique = technique;
        changed();
        if (m_technique) {
            auto& cfg = m_technique->configuration;
            m_params = cfg.parameters.createStruct();
            m_params.copyFrom(m_technique->defaultParameterValues);
            m_texSlots = std::vector<Texture*>(cfg.textureSlots.size(), nullptr);
            if (old != nullptr) {
                auto& oldCfg = old->configuration;
                m_params.copyFrom(oldParams);
                for (int i = 0; i < oldCfg.textureSlots.size(); ++ i) {
                    for (int j = 0; j < cfg.textureSlots.size(); ++ j) {
                        if (oldCfg.textureSlots[i] == cfg.textureSlots[j]) {
                            m_texSlots[j] = oldTex[i];
                            break;
                        }
                    }
                }
            }
        }
        return this;
    }

    /// @brief Access to the dynamic structure for the shader parameters
    DynamicGLSLStruct& params() { return m_params; }
    /// @brief Access to the dynamic structure for the shader parameters
    const DynamicGLSLStruct& params() const { return m_params; }

    /// @brief Get a reference to a parameter by name
    template <typename T>
    const T& param(std::string_view name) const {
        return m_params.member<T>(name);
    }

    /// @brief Get a reference to a parameter by name
    template <typename T>
    Material* setParam(std::string_view name, const T& value) {
        if (m_technique == nullptr)
            m_params.setOrAdd<T>(name, value);
        else
            m_params.member<T>(name) = value;
        return this;
    }

    /// @brief Gets the texture assigned to a named slot
    Texture* texture(std::string_view slot) const {
        return m_texSlots[texIndex(slot)];
    }

    /// @brief Binds a texture to a named slot
    /// @param slot Slot to bind to
    /// @param tex Texture to bind
    /// @return `this`, for setter-chaining
    Material* bindTexture(std::string_view slot, Texture* tex) {
        m_texSlots[texIndex(slot)] = tex;
        return this;
    }

    /// @brief Bind a texture to a named slot
    /// @param slot Slot to bind to
    /// @param filename Name of the file containing the texture
    /// @return `this`, for setter-chaining
    Material* bindTexture(std::string_view slot, std::string_view filename) {
        auto tex = scene->add<Texture>(filename);
        return bindTexture(slot, tex);
    }

protected:
    friend class Scene;
    /// @brief Construct with a `Scene` but no technique
    /// @param scene 
    Material(Scene* scene) : ContainerBase(scene), m_technique(nullptr), m_params(), m_texSlots() {}

    /// @brief Construct with a technique
    Material(Scene* scene, Technique* technique) : Material(scene) {
        this->setTechnique(technique);
    }

    /// @brief Construct with a technique and parameters
    Material(Scene* scene, Technique* technique, const DynamicGLSLStruct& params) : Material(scene) {
        this->setTechnique(technique);
        if (technique == nullptr)
            this->m_params = params;
        else
            this->m_params.copyFrom(params);
    }

    /// @brief Construct with a technique and a list of parameters
    template <typename... Args>
    Material(Scene* scene, Technique* technique, NameDefValue<Args>&&... args) : Material(scene) {
        this->setTechnique(technique);
        auto argStruct = DynamicGLSLStruct::make(args...);
        this->m_params.copyFrom(argStruct);
    }

    /// @brief Construct with a technique by name
    Material(Scene* scene, std::string_view technique) : Material(scene) {
        this->setTechnique(scene->builtinTechnique(technique));
    }

    /// @brief Construct with a technique and parameters
    Material(Scene* scene, std::string_view technique, const DynamicGLSLStruct& params) : Material(scene) {
        this->setTechnique(scene->builtinTechnique(technique));
        this->m_params.copyFrom(params);
    }

    /// @brief Construct with a technique and a list of parameters
    template <typename... Args>
    Material(Scene* scene, std::string_view technique, NameDefValue<Args>&&... args) : Material(scene) {
        this->setTechnique(scene->builtinTechnique(technique));
        auto argStruct = DynamicGLSLStruct::make(args...);
        this->m_params.copyFrom(argStruct);
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Material)

private:
    Technique* m_technique;
    DynamicGLSLStruct m_params;
    std::vector<Texture*> m_texSlots;

    int paramIndex(std::string_view name) const {
        if (m_technique == nullptr) throw std::out_of_range("No such parameter");
        auto& params = m_technique->configuration.parameters;
        for (int i = 0; i < params.size(); ++i)
            if (params[i].name == name) return i;
        throw std::out_of_range("No such parameter");
    }

    int texIndex(std::string_view slot) const {
        if (m_technique == nullptr) throw std::out_of_range("No such slot");
        auto& slots = m_technique->configuration.textureSlots;
        for (int i = 0; i < slots.size(); ++i)
            if (slots[i] == slot) return i;
        throw std::out_of_range("No such slot");
    }
};

inline Material* Technique::createMaterial() {
    return scene->add<Material>(this);
}

/// @brief A vertex attribute associated with a mesh
///
/// This structure simply declares the type and name; see @ref VertexData for
/// the structure that links to where the vertex data is stored.
struct VertexAttribute {
    DTypeVec type;     ///< The type of the elements in the array
    std::string name;  ///< The name of the vertex data array

    /// Construct an empty vertex attribute description.
    VertexAttribute() = default;
    VertexAttribute(const VertexAttribute&) = default;                 ///< Copy constructor
    VertexAttribute(VertexAttribute&&) noexcept = default;             ///< Move constructor
    VertexAttribute& operator =(const VertexAttribute&) = default;     ///< Copy assignment
    VertexAttribute& operator =(VertexAttribute&&) noexcept = default; ///< Move assignment

    /// @brief Construct with a type and a name
    /// @param type Type of the attribute
    /// @param name Name of the attribute
    VertexAttribute(DTypeVec type, std::string_view name) : type(type), name(name) {}
};

/// @brief Vertex data associated with a mesh
///
/// This represents concrete storage of mesh vertex data in a resource stream.
/// During render graph construction, vertex data will be matched by name and
/// type with the vertex inputs expected by a @ref Technique. This allows data
/// to be streamed to the correct part of the shader pipeline.
struct VertexData : public VertexAttribute {
    resource_t resource;     ///< The resource stream that stores the data
    std::size_t byteOffset;  ///< The byte offset within the stream
    std::size_t stride;      ///< The stride (bytes between each array entry)
    std::size_t count;       ///< The number of elements in the array

    /// Construct empty vertex data with no attribute streams.
    VertexData() = default;
    VertexData(const VertexData&) = default;                 ///< Copy constructor
    VertexData(VertexData&&) noexcept = default;             ///< Move constructor
    VertexData& operator =(const VertexData&) = default;     ///< Copy assignment
    VertexData& operator =(VertexData&&) noexcept = default; ///< Move assignment

    /// @brief Construct with data description
    /// @param type Attribute type
    /// @param name Attribute name
    /// @param resource Resource storage of the attribute
    /// @param byteOffset Offset within the resource
    /// @param stride Stride between attribute values
    /// @param count Number of attribute values
    VertexData(DTypeVec type, std::string_view name, resource_t resource,
               std::size_t byteOffset, std::size_t stride, std::size_t count)
        : VertexAttribute(type, name),
          resource(resource),
          byteOffset(byteOffset),
          stride(stride),
          count(count) {}

    /// @brief Get the size (in bytes) of the data, not counting `byteOffset`
    std::size_t byteSize() const { return stride * count; }
};

/// @brief Index data associated with a mesh
///
/// This represents concrete storage of mesh index data in a resource stream.
struct IndexData {
    DType dtype = DType::uint32; ///< The data type of the indices
    resource_t resource;         ///< The resource stream that stores the data
    std::size_t byteOffset;      ///< The byte offset within the stream
    std::size_t stride;          ///< The stride (bytes between each array entry)
    std::size_t count;           ///< The number of elements in the array
};

/// @brief Mesh data node
///
/// Mesh data is stored as a collection of one of the @ref PrimitiveTopology
/// types. At a minimum it should include indices and vertex positions, but
/// an arbitrary set of vertex data can also be included.
class Mesh : public SceneNode {
public:
    /// Material used only when no material is active in the enclosing scene graph.
    Material* fallbackMaterial() const noexcept { return m_fallback; }
    /// Target deltas in rendered vertex order, relative to the base vertex streams.
    const std::vector<MorphTarget>& morphTargets() const { return targets; }
    /// Original polygon geometry, if this scene mesh was built from polygons.
    const geom::PolygonMesh* polygonGeometry() const noexcept { return polymesh.get(); }
    /// Original triangle geometry, if this scene mesh was built from triangles.
    const geom::TriangleMesh* triangleGeometry() const noexcept { return polymesh ? nullptr : trimesh.get(); }

    /// @brief Get a list of vertex attributes available in this mesh
    /// @return A vector of @ref VertexAttribute
    std::vector<VertexAttribute> vertexAttributes() const {
        if (polymesh || trimesh)
            return geometryVertexAttributes();
        return std::vector<VertexAttribute>(m_vertexData.begin(), m_vertexData.end());
    }

    /// @brief Get the topology the indices represent
    PrimitiveTopology topology() const { return m_topology; }

    /// @brief Get the type of each index element
    DType indexType() const { return m_indexData.dtype; }

    /// @brief Get the number of indices in the index data
    int indexCount() const {
        if (trimesh) return 3 * trimesh->numTriangles();
        if (polymesh) throw std::logic_error("not implemented");
        return m_indexData.count;
    }

    /// @brief Get a stream to read vertex data
    /// @param name Name of the vertex attribute
    /// @return A unique pointer to a `DataStream`
    std::unique_ptr<DataStream> getVertexStream(std::string_view name) const { 
        if (trimesh)
            return trimesh->vertices.attributeStream(name);
        if (polymesh)
            throw std::logic_error("not implemented");
        for (auto& va : m_vertexData) {
            if (va.name == name)
                return scene->resources.getStream(va.resource, va.byteOffset,
                                                  dtype_size(va.type), va.count,
                                                  va.stride);
        }
        return std::make_unique<EmptyDataStream>();
    }  

    /// @brief Get a stream to read index data
    /// @return A unique pointer to a `DataStream`
    std::unique_ptr<DataStream> getIndexStream() const {
        if (trimesh)
            return trimesh->triangles.attributeStream("indices");
        if (polymesh)
            throw std::logic_error("not implemented");
        return scene->resources.getStream(
            m_indexData.resource, m_indexData.byteOffset,
            dtype_size(m_indexData.dtype), m_indexData.count, 
            m_indexData.stride);
    }

protected:
    friend class Scene;

    /// @brief Construct with vertex and index data
    /// @param scene The scene that owns the mesh
    /// @param topology Topology used by the index data
    /// @param vertexData The vertex data
    /// @param indexData The index data
    /// @param morphs Optional deltas in vertex stream order
    /// @param fallback Optional material for a mesh drawn without an enclosing material
    Mesh(Scene* scene, PrimitiveTopology topology,
         std::vector<VertexData>&& vertexData, IndexData&& indexData, std::vector<MorphTarget> morphs = {},
         Material* fallback = nullptr)
        : SceneNode(scene),
          m_topology(topology),
          m_vertexData(std::move(vertexData)),
          m_indexData(std::move(indexData)), targets(std::move(morphs)), m_fallback(fallback) {}

    /// @brief Construct with a polygon mesh
    /// @param scene The scene that owns the mesh
    /// @param mesh The mesh
    /// @param morphs Optional deltas with vertex-domain positions and corner-domain shading directions
    Mesh(Scene* scene, std::unique_ptr<geom::PolygonMesh>&& mesh, std::vector<MorphTarget> morphs = {})
        : SceneNode(scene),
          polymesh(std::move(mesh)),
          m_topology(PrimitiveTopology::TRIANGLE_LIST) {
        polyToTri(std::move(morphs));
    }

    /// @brief Construct with a triangle mesh
    /// @param scene The scene that owns the mesh
    /// @param mesh The mesh
    /// @param morphs Optional deltas in triangle vertex order
    Mesh(Scene* scene, std::unique_ptr<geom::TriangleMesh>&& mesh, std::vector<MorphTarget> morphs = {})
        : SceneNode(scene),
          trimesh(std::move(mesh)), targets(std::move(morphs)),
          m_topology(PrimitiveTopology::TRIANGLE_LIST) {}

    HOTFISH_ACCEPTS_VISITORS(hotfish, Mesh)

private:
    PrimitiveTopology m_topology;
    std::vector<VertexData> m_vertexData;
    IndexData m_indexData;
    std::unique_ptr<geom::TriangleMesh> trimesh;
    std::unique_ptr<geom::PolygonMesh> polymesh;
    std::vector<MorphTarget> targets;
    Material* m_fallback = nullptr;
    geom::VertexSplitMap p2tmap;
    std::vector<int> r2c;
    std::function<void()> copyattrs;

    std::vector<VertexAttribute> geometryVertexAttributes() const {
        std::vector<VertexAttribute> va;
        auto& set = trimesh->vertices;
        for (auto p : set.attributes()) {
            if (set.attributeIsType<Vec3f>(p))
                va.emplace_back(DTypeVec{DType::float32, 3}, p);
            else if (set.attributeIsType<Vec2f>(p))
                va.emplace_back(DTypeVec{DType::float32, 2}, p);
            else if (set.attributeIsType<Vec4f>(p))
                va.emplace_back(DTypeVec{DType::float32, 4}, p);
            else if (set.attributeIsType<float>(p))
                va.emplace_back(DTypeVec{DType::float32, 1}, p);
            else if (set.attributeIsType<std::array<uint32_t, 4>>(p))
                va.emplace_back(DTypeVec{DType::uint32, 4}, p);
        }
        return va;
    }

    template <typename T>
    inline void update_pred(std::string_view va, DynamicAttributeSet& set,
                            std::function<bool(int, int)>& pred) {
        if (set.attributeIsType<T>(va)) {
            auto ref = set.property<T>(va);
            pred = [ref, pred](int c1, int c2) {
                return pred(c1, c2) && geom::fuzzy_equal(ref[c1], ref[c2]);
            };
            auto triref = trimesh->vertices.addProperty<T>(va);
            auto prevCopy = copyattrs;
            copyattrs = [this, prevCopy, ref, triref]() mutable {
                prevCopy();
                for (int i = 0; i < r2c.size(); ++ i)
                    triref[i] = ref[r2c[i]];
            };
        }
    }

    template <typename T>
    void copyVertexAttribute(std::string_view name) {
        auto source = polymesh->vertices.property<T>(name);
        auto target = trimesh->vertices.addProperty<T>(name);
        auto previous = copyattrs;
        copyattrs = [this, previous, source, target]() mutable {
            previous();
            for (size_t i = 0; i < p2tmap.r2t.size(); ++i)
                target[i] = source[p2tmap.r2t[i]];
        };
    }

    void polyToTri(std::vector<MorphTarget> morphs) {
        copyattrs = [this]() mutable {
            auto vp = polymesh->positions();
            auto vt = trimesh->positions();
            for (int i = 0; i < p2tmap.r2t.size(); ++ i)
                vt[i] = vp[p2tmap.r2t[i]];
        };
        trimesh = std::make_unique<geom::TriangleMesh>();
        std::function<bool(int, int)> pred = [](int c1, int c2) { return true; };
        auto& set = polymesh->corners;
        for (auto va : set.attributes()) {
            update_pred<Vec2f>(va, set, pred);
            update_pred<Vec3f>(va, set, pred);
            update_pred<Vec4f>(va, set, pred);
            update_pred<float>(va, set, pred);
        }
        for (auto name : polymesh->vertices.attributes()) {
            if (polymesh->vertices.attributeIsType<float>(name) && !set.hasProperty(name))
                copyVertexAttribute<float>(name);
            else if (name.starts_with("joints[") && polymesh->vertices.attributeIsType<std::array<uint32_t, 4>>(name))
                copyVertexAttribute<std::array<uint32_t, 4>>(name);
            else if (name.starts_with("weights[") && polymesh->vertices.attributeIsType<Vec4f>(name))
                copyVertexAttribute<Vec4f>(name);
        }
        for (const auto& target : morphs) {
            if ((!target.positions.empty() && target.positions.size() != polymesh->vertices.size()) ||
                (!target.normals.empty() && target.normals.size() != set.size()) ||
                (!target.tangents.empty() && target.tangents.size() != set.size()))
                throw std::invalid_argument("polygon morph target has the wrong size");
        }
        p2tmap = polymesh->vertexSplit([&](int a, int b) {
            if (!pred(a, b)) return false;
            for (const auto& target : morphs)
                if ((!target.normals.empty() && !geom::fuzzy_equal(target.normals[a], target.normals[b])) ||
                    (!target.tangents.empty() && !geom::fuzzy_equal(target.tangents[a], target.tangents[b])))
                    return false;
            return true;
        });
        auto& c2r = p2tmap.c2r;
        r2c.resize(p2tmap.n_c.size());
        for (int i = 0; i < p2tmap.c2r.size(); ++ i) r2c[c2r[i]] = i;
        auto remap = [](const auto& values, const auto& indices) {
            std::vector<Vec3f> result;
            if (!values.empty()) {
                result.reserve(indices.size());
                for (int i : indices) result.push_back(values[i]);
            }
            return result;
        };
        for (const auto& target : morphs)
            targets.push_back({remap(target.positions, p2tmap.r2t), remap(target.normals, r2c),
                               remap(target.tangents, r2c)});
        auto [tris, pis] = polymesh->triangulate();
        trimesh->triangles.resize(tris.size());
        trimesh->vertices.resize(p2tmap.r2t.size());
        auto indices = trimesh->indices();
        for (int i = 0; i < tris.size(); ++ i)
            indices[i] = { c2r[tris[i].i0], c2r[tris[i].i1], c2r[tris[i].i2] };
        copyattrs();
    }
};

/// @brief Node that renders a far horizon
class Horizon : public SceneNode {
public:
    /// @brief Get the @ref Material used to render the horizon
    Material* material() const { return mat; }
    /// @brief Set the `Technique` used torender the horizon
    void setMaterial(Material* m) {
        mat = m;
        changed();
    }
protected:
    friend class Scene;
    /// @brief Construct with a material
    /// @param scene Scene graph
    /// @param material Material to use
    Horizon(Scene* scene, Material* material) : SceneNode(scene), mat(material) {
    }
    /// @brief Construct with a technique
    /// @param scene Scene graph
    /// @param technique Technique to use
    Horizon(Scene* scene, Technique* technique)
        : SceneNode(scene), mat(technique->createMaterial()) {}

    HOTFISH_ACCEPTS_VISITORS(hotfish, Horizon)

private:
    Material* mat;
};

/// @brief Types of direct light supported by the scene renderer.
enum class LightType : std::uint32_t {
    directional = 0, ///< A parallel beam defined by its direction.
    point = 1,       ///< A source that radiates in all directions.
    spot = 2,        ///< A source that radiates within a cone.
    area = 3         ///< A one-sided Lambertian disk that faces along its direction.
};

/// @brief Properties of a scene light.
struct LightParameters {
    LightType type = LightType::directional; ///< Shape of the emitted light.
    std::array<float, 3> color{1, 1, 1}; ///< Linear RGB.
    /// Nonnegative light strength: irradiance for a directional light, radiant intensity for a point or
    /// spot light, and for an area light its intensity along its direction, which falls off with the
    /// cosine of the angle from it.
    float intensity = 1;
    std::array<float, 3> position{}; ///< Local position of a point, spot, or area light.
    std::array<float, 3> direction{0, 0, -1}; ///< Local direction in which light travels.
    float range = 0; ///< Point, spot, or area cutoff distance in world units. Zero is unbounded.
    float innerAngle = std::numbers::pi_v<float> / 8; ///< Spot inner half-angle in radians.
    float outerAngle = std::numbers::pi_v<float> / 4; ///< Spot outer half-angle in radians, up to pi/2.
    /// Radius of the emitting surface in world units: a point or spot light's sphere, which softens the
    /// inverse-square falloff to 1 / (d² + radius²), or an area light's disk.
    float radius = 0;
    /// Enable a shadow map for this directional or spot light. Rebuild the graph to allocate a new map.
    bool castsShadows = false;
};

/// @brief A directional, point, or spot light included through the render graph's scene roots.
class Light : public SceneNode {
public:
    /// Current light parameters in the node's local coordinate system.
    const LightParameters& parameters() const { return *data; }

    /// Set the light parameters. Changes are picked up when recording the next frame.
    HOTFISH_PUBLIC void setParameters(LightParameters parameters);

protected:
    friend class Scene;
    /// Construct a light of the specified type, with default parameters.
    Light(Scene* scene, LightType type = LightType::directional)
        : Light(scene, LightParameters{.type = type}) {}
    /// Construct a light with the given parameters.
    Light(Scene* scene, const LightParameters& parameters)
        : SceneNode(scene), data(std::make_shared<LightParameters>()) {
        setParameters(parameters);
    }

    HOTFISH_ACCEPTS_VISITORS(hotfish, Light)

private:
    friend struct LightInstance;
    std::shared_ptr<LightParameters> data;
};

namespace helpers {

/// Implement the visitor dispatch slot for a concrete node type.
#define HOTFISH_VISITS(Type)                                                    \
    void visit##Type() override {                                               \
        this->invoke = [](Visitor& visitor, SceneNode* node, Args&& ... args) { \
            return visitor.visit(static_cast<Type*>(node),                      \
                std::forward<Args>(args)...);                                   \
        };                                                                      \
    }

/// @brief Abstract base class for a scene node visitor
class SceneNodeVisitorBase {
   public:
    virtual void visitContainer() = 0;  ///< Visit a `Container`
    virtual void visitParallel() = 0;   ///< Visit a `Parallel`
    virtual void visitApply() = 0;      ///< Visit an `Apply`
    virtual void visitTexture() = 0;    ///< Visit a `Texture`
    virtual void visitTransform() = 0;  ///< Visit a `Transform`
    virtual void visitTechnique() = 0;  ///< Visit a `Technique`
    virtual void visitMaterial() = 0;   ///< Visit a `Material`
    virtual void visitMesh() = 0;       ///< Visit a `Mesh`
    virtual void visitHorizon() = 0;    ///< Visit a `Horizon`
    virtual void visitLight() = 0;      ///< Visit a `Light`
};

/// @brief Concrete visitor class that generates wrappers for a given visitor signature
/// @tparam RetVal Return value of the visitor
/// @tparam Visitor Visitor type
/// @tparam ...Args Additional arguments to the `visit` method
template <typename RetVal, typename Visitor, typename... Args>
class SceneNodeVisitor : public SceneNodeVisitorBase {
   public:
    HOTFISH_VISITS(Container)
    HOTFISH_VISITS(Parallel)
    HOTFISH_VISITS(Apply)
    HOTFISH_VISITS(Transform)
    HOTFISH_VISITS(Texture)
    HOTFISH_VISITS(Technique)
    HOTFISH_VISITS(Material)
    HOTFISH_VISITS(Mesh)
    HOTFISH_VISITS(Horizon)
    HOTFISH_VISITS(Light)
    /// @brief Invoke `accept` on the visitor, passing additional arguments
    ///        and wrapping the return value
    std::function<RetVal(Visitor&, SceneNode*, Args...)> invoke;
};

#undef HOTFISH_VISITS
} // namespace helpers
} // namespace scene
} // namespace hotfish

/// Define a scene node's dispatch method in terms of the corresponding visitor slot.
#define HOTFISH_ACCEPT_IMPL(Namespace, ClassName)          \
    inline void Namespace::ClassName::acceptImpl(          \
        hotfish::scene::helpers::SceneNodeVisitorBase& visitor) { \
        visitor.visit##ClassName();                        \
    }

HOTFISH_ACCEPT_IMPL(hotfish::scene, Container)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Parallel)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Apply)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Transform)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Texture)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Technique)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Material)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Mesh)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Horizon)
HOTFISH_ACCEPT_IMPL(hotfish::scene, Light)

namespace hotfish {
namespace scene {

template <typename Visitor, typename... Args>
inline void SceneNode::accept(Visitor& visitor, Args&& ... args) {
    helpers::SceneNodeVisitor<void, Visitor, Args...> wrapper;
    acceptImpl(wrapper);
    wrapper.invoke(visitor, this, std::forward<Args>(args)...);
}
template <typename RetVal, typename Visitor, typename... Args>
inline RetVal SceneNode::accept(Visitor& visitor, Args&& ... args) {
    helpers::SceneNodeVisitor<RetVal, Visitor, Args...> wrapper;
    acceptImpl(wrapper);
    return wrapper.invoke(visitor, this, std::forward<Args>(args)...);
}

/// @brief Find scene nodes by name
/// @tparam NodeType Types of nodes to find
template <typename NodeType>
struct FindByName {
    /// Initialize the search with no matching node.
    FindByName() : found(nullptr) {}
    /// @brief Construct the finder with a name parameter
    /// @param node Starting point of the search
    /// @param name Name to match
    FindByName(SceneNode* node, std::string_view name) {
        found = node->accept<NodeType*>(*this, name);
    }
    /// @brief Get the currently indexed node
    operator NodeType* () { return found; }
    /// @brief Get the currently indexed node
    operator const NodeType*() const { return found; }
    /// @brief Visit a node
    NodeType* visit(SceneNode* node, const std::string_view& name) {
        if (name.compare(node->name) == 0) {
            auto typed = dynamic_cast<NodeType*>(node);
            if (typed != nullptr) return typed;
        }
        return nullptr;
    }
    /// @brief Visit a node
    NodeType* visit(ContainerBase* node, const std::string_view& name) {
        if (name.compare(node->name) == 0) {
            auto typed = dynamic_cast<NodeType*>(node);
            if (typed != nullptr) return typed;
        }
        for (auto child : node->children) {
            auto result = child->accept<NodeType*>(*this, name);
            if (result != nullptr) return result;
        }
        return nullptr;
    }
    /// @brief The node that was found
    NodeType* found;
};

namespace helpers {
    /// Leave the current result alone when searching for a different node type.
    template<typename NodeType>
    inline bool yieldContainer(ContainerBase* node, NodeType*& current) {
        return false;
    }
    /// Yield the current container as the result of a container search.
    inline bool yieldContainer(ContainerBase* node, ContainerBase*& current) {
        current = node;
        return true;
    }
}

/// @brief Find all nodes of a specific type
/// @tparam NodeType The node type
template <typename NodeType>
class FindAll {
public:
    /// @brief Iterator class
    /// @tparam DerefType Value type
    /// @tparam PointerType Pointer type
    template<typename DerefType, typename PointerType>
    struct Iterator {
        using iterator_category = std::forward_iterator_tag; ///< Iterator category
        using difference_type = std::ptrdiff_t; ///< Difference type
        using value_type = NodeType*;           ///< Value type
        using pointer = NodeType**;             ///< Pointer type
        using reference = NodeType*&;           ///< Reference type

        /// @brief Construct an iterator pointing to a node
        /// @param node The node
        Iterator(SceneNode* node) {
            current = nullptr;
            if (node != nullptr) node->accept(*this);
        }
        /// @brief Visit a node
        void visit(SceneNode*) {}
        /// @brief Visit a container
        void visit(ContainerBase* node) {
            collection.push_front(std::make_pair(node, node->children.begin()));
            if (helpers::yieldContainer(node, current))
                return;
            ++(*this);
        }
        /// @brief Visit a node of the desired type
        void visit(NodeType* node) {
            if constexpr (std::is_base_of_v<ContainerBase, NodeType>)
                collection.push_front(std::make_pair(node, node->children.begin()));
            current = node;
        }
        /// @brief Get the currently indexed node
        DerefType operator *() const { return const_cast<DerefType>(current); }
        /// @brief Get the currently indexed node
        PointerType operator->() { return current; }
        /// @brief Equality comparison
        friend bool operator==(const Iterator& a, const Iterator& b) {
            return a.current == b.current && a.collection == b.collection;
        }
        /// @brief Inequality comparison
        friend bool operator!=(const Iterator& a, const Iterator& b) {
            return !(a == b);
        }
        /// @brief Advance to the next node
        Iterator& operator ++() {
            auto old = current;
            while (collection.size() > 0) {
                auto& col = collection.front();
                if (col.second != col.first->children.end()) {
                    (*col.second++)->accept(*this);
                    if (old != current)
                        return *this;
                } else {
                    collection.pop_front();
                }
            }
            current = nullptr;
            return *this;
        }
        /// @brief Advance to the next node
        Iterator operator++(int) {
            iterator tmp = *this;
            ++(*this);
            return tmp;
        }

    private:
        NodeType* current;
        typedef CollectionView<std::vector<SceneNode*>>::iterator col_iter_t;
        std::list<std::pair<ContainerBase*, col_iter_t>> collection;
    };

    /// @brief Iterator type
    typedef Iterator<NodeType*&, NodeType**> iterator;
    /// @brief Const iterator type
    typedef Iterator<const NodeType*&, const NodeType**> const_iterator;

    /// @brief Find all nodes starting at a root node
    /// @param node Root node to start search at
    FindAll(SceneNode* node) : searchRoot(node) { }
    /// @brief Beginning of the matched range
    iterator begin() noexcept { return iterator(searchRoot); }
    /// @brief End of the matched range
    iterator end() noexcept { return iterator(nullptr); }
    /// @brief Beginning of the matched range
    const_iterator begin() const noexcept { return const_iterator(searchRoot); }
    /// @brief End of the matched range
    const_iterator end() const noexcept { return const_iterator(nullptr); }
    /// @brief Beginning of the matched range
    const_iterator cbegin() const noexcept { return const_iterator(searchRoot); }
    /// @brief End of the matched range
    const_iterator cend() const noexcept { return const_iterator(nullptr); }

private:
    SceneNode* searchRoot;
};

template<typename NodeType>
inline NodeType* SceneNode::find(std::string_view name) {
    return FindByName<NodeType>(this, name);
}

template <typename NodeType>
inline auto SceneNode::find() {
    return FindAll<NodeType>(this);
}

#undef HOTFISH_ACCEPT_IMPL

/**
 * Helper class that represents a sphere. It can calculate great circle rotations given
 * two points, and it can find the intersection point of a ray. Used by `Arcball` to
 * calculate drag rotations.
 */
class Sphere {
public:
    /// @brief Construct with a center and radius
    /// @param x Center x coordinate
    /// @param y Center y coordinate
    /// @param z Center z coordinate
    /// @param radius Sphere radius
    Sphere(float x, float y, float z, float radius) :
        position{x, y, z}, radius(radius), radiusSquare(radius*radius) {
    }
    /// @brief Construct with a position and a radius
    /// @tparam Vec3 Vector type
    /// @param position Position
    /// @param radius Radius
    template <typename Vec3>
    Sphere(Vec3 position, float radius)
        : position{position[0], position[1], position[2]},
          radius(radius),
          radiusSquare(radius * radius) {}

    /// @brief Find the intersection with a ray
    /// @tparam Vec3 Vector type
    /// @param rayOrigin Ray origin
    /// @param rayDirection Ray direction
    /// @param intersection [Output] Intersection point
    /// @return `true` if an intersection occurs
    template <typename Vec3>
    bool intersectedBy(const Vec3& rayOrigin, const Vec3& rayDirection, Vec3& intersection) const {
        float u[3] = { rayOrigin[0] - position[0], rayOrigin[1] - position[1], rayOrigin[2] - position[2] };
        float a = rayDirection[0]*rayDirection[0] + rayDirection[1]*rayDirection[1] + rayDirection[2]*rayDirection[2];
        float b = 2 * (u[0]*rayDirection[0] + u[1]*rayDirection[1] + u[2]*rayDirection[2]);
        float c = (u[0]*u[0] + u[1]*u[1] + u[2]*u[2]) - radiusSquare;
        float D = b * b - 4 * a * c;
        if (D < 0) {
            float ri = std::sqrt(c + radiusSquare - (b * b - D) / (4 * a));
            float s = -b / (2 * a);
            float t = ri / radius;
            intersection = Vec3(
                ((rayOrigin[0] + s*rayDirection[0]) - position[0]) * t + position[0],
                ((rayOrigin[1] + s*rayDirection[1]) - position[1]) * t + position[1],
                ((rayOrigin[2] + s*rayDirection[2]) - position[2]) * t + position[2]
            );
            return false;
        } else {
            float s = (-b - std::sqrt(D)) / (2 * a);
            intersection = Vec3(
                rayOrigin[0] + s*rayDirection[0],
                rayOrigin[1] + s*rayDirection[1],
                rayOrigin[2] + s*rayDirection[2]
            );
            return true;
        }
    }
    /// @brief Get the rotation required to bring the anchor point to the interseciton point
    /// @tparam Vec4 Quaternion type
    /// @tparam Vec3 Vector type
    /// @param anchor Anchor point on the sphere
    /// @param intersection Intersection point of interest
    /// @return A quaternion (w component is the scalar) that will reorient anchor to intersection
    template <typename Vec4, typename Vec3>
    Vec4 rotation(const Vec3& anchor, const Vec3& intersection) const {
        return linalg::quaternion<Vec4>(anchor, intersection, Vec3(position[0], position[1], position[2]));
    }

    /// @brief Get the centroid of the sphere
    /// @tparam Vec3 Vector type
    template <typename Vec3>
    Vec3 centroid() const {
        return Vec3(position[0], position[1], position[2]);
    }

   private:
    float position[3];
    float radius, radiusSquare;
};

/**
 * A "sphereperbola" surface. This is a hemisphere glued to a hyperbola where they
 * intersect with C^1 continuity (with the inner part of the hyperbola cut out). It's
 * a frequently used alternative to spherical geometry for Arcball implementations.
 * Note that this surface implicitly rotates with the direction of the camera. The
 * hyperbolic part can be thought of as "unwrapping" the invisible side of the sphere
 * such that the pole opposite the view direction becomes the point ["circle"] at
 * infinity.
 * 
 * Used by `Arcball` to calculate drag rotations.
 */
class Sphereperbola {
public:
    /// @brief Construct with a center and a radius
    /// @param x X-coordinate of center
    /// @param y Y-coordinate of center
    /// @param z Z-coordinate of center
    /// @param radius Radius
    Sphereperbola(float x, float y, float z, float radius)
        : position{x, y, z}, radius(radius), radiusSquare(radius * radius) {}
    /// @brief Construct with a center and a radius
    /// @tparam Vec3 Vector type
    /// @param position Center
    /// @param radius Radius
    template <typename Vec3>
    Sphereperbola(Vec3 position, float radius)
        : position{position[0], position[1], position[2]},
          radius(radius),
          radiusSquare(radius * radius) {}

    /// @brief Get the intersection with a ray
    /// @tparam Vec3 Vector type
    /// @param rayOrigin Origin of the ray
    /// @param rayDirection Ray direction
    /// @param intersection [Output] Intersection point
    /// @return `true`; all rays intersect this surface
    template <typename Vec3>
    bool intersectedBy(const Vec3& rayOrigin, const Vec3& rayDirection,
                       Vec3& intersection) const {
        float u[3] = {rayOrigin[0] - position[0], rayOrigin[1] - position[1],
                      rayOrigin[2] - position[2]};
        float a = rayDirection[0] * rayDirection[0] +
                  rayDirection[1] * rayDirection[1] +
                  rayDirection[2] * rayDirection[2];
        float b = u[0] * rayDirection[0] + 
                  u[1] * rayDirection[1] +
                  u[2] * rayDirection[2];
        float s = -b / a;
        float x = rayOrigin[0] + s*rayDirection[0] - position[0],
              y = rayOrigin[1] + s*rayDirection[1] - position[1],
              z = rayOrigin[2] + s*rayDirection[2] - position[2];
        float r2 = x*x + y*y + z*z;
        float h = (r2 >= radiusSquare / 2)
                    ? radiusSquare / 2 / std::sqrt(r2)
                    : std::sqrt(radiusSquare - r2);
        float rayN = std::sqrt(a);
        intersection = Vec3(
            x - h*rayDirection[0] / rayN,
            y - h*rayDirection[1] / rayN,
            z - h*rayDirection[2] / rayN
        );
        return true; // every ray intersects this surface
    }

    /// @brief Get the rotation required to bring an anchor point to an intersection
    /// @tparam Vec4 Quaternion type (w is the scalar)
    /// @tparam Vec3 Vector type
    /// @param anchor Anchor point
    /// @param intersection Intersection point
    /// @return A quaternion that will rotate the anchor to the intersection
    template <typename Vec4, typename Vec3>
    Vec4 rotation(const Vec3& anchor, const Vec3& intersection) const {
        return linalg::quaternion<Vec4, Vec3>(anchor, intersection,
                    Vec3(position[0], position[1], position[2]));
    }

    /// @brief Get the centroid
    /// @tparam Vec3 Vector type
    template <typename Vec3>
    Vec3 centroid() const {
        return Vec3(position[0], position[1], position[2]);
    }

private:
    float position[3];
    float radius, radiusSquare;
};

/**
 * A compsci classic - the Arcball by Ken Shoemake. Implements an intuitive
 * draggable UX for rotating objects which mimics a trackball in feel.
 */
template <typename Surface = Sphere>
class Arcball {
   public:
    /// @brief Construct an arcball with a given center and radius
    Arcball(RenderGraph* renderGraph, float x, float y, float z, float r) :
        renderGraph(renderGraph), surface(x, y, z, r), dragging(false) {
        if (!renderGraph || !renderGraph->window())
            throw std::invalid_argument("arcball control requires a window");
    }

    /**
     * Returns true if the cursor is over the surface, and in any event
     * returns the closest point of intersection on the surface.
     */
    template<typename Vec3>
    bool cursorIsHovering(Vec3& intersection) const {
        auto mousePos = renderGraph->window()->mousePosition();
        auto [rayO, ray] = renderGraph->worldRay<Vec3>(mousePos);
        return surface.intersectedBy(rayO, ray, intersection);
    }

    /// @brief Returns `true` if the cursor is over the surface
    bool cursorIsHovering() const {
        linalg::Vec3f intersection;
        return cursorIsHovering(intersection);
    }

    /**
     * Returns true if a drag operation is in progress (this call may
     * initiate a drag process if one isn't already underway). This
     * should be called in conjunction with dragCompleted, typically
     * as follows:
     *
     * \code
     * dragRotation = glm::mat4(1);   // make sure to initialize
     * if (arcball.dragInProgress())
     *      dragRotation = arcball.dragMatrix<glm::mat4>();
     * if (arcball.dragCompleted()) {
     *      // Only apply the rotation once dragging is complete,
     *      // otherwise cumulative numerical errors mean you're
     *      // gonna have a bad time.
     *      sceneRotation = dragRotation * sceneRotation;
     *      dragRotation = glm::mat4(1);
     * }
     * // apply temporary rotation from drag during rendering, if
     * // applicable
     * scene->draw(dc, dragRotation * sceneRotation);
     * \endcode
     */
    bool dragInProgress() {
        if (renderGraph->window()->mouseButtons().leftPressed()) {
            if (!dragging && cursorIsHovering(anchor)) {
                dragging = true;
                prevCursorMode = renderGraph->window()->cursorMode(lockedCursor);
            }
        }
        if (dragging) {
            linalg::Vec3f intersection;
            cursorIsHovering(intersection);
            rotation = surface.template rotation<linalg::Vec4f>(anchor, intersection);
        }
        return dragging;
    }

    /**
     * Indicated whether a drag operation has been completed since the last call,
     * in which case the caller should apply any effects arising from the drag.
     */
    bool dragCompleted() {
        if (!renderGraph->window()->mouseButtons().leftPressed()) {
            if (dragging) {
                dragging = false;
                renderGraph->window()->cursorMode(prevCursorMode);
                return true;
            }
        }
        return false;
    }

    /**
     * Drag rotation in the form of a quaternion.
     */
    template<typename Quaternion>
    Quaternion dragQuaternion() const {
        return Quaternion(rotation[0], rotation[1], rotation[2], rotation[3]);
    }

    /**
     * Drag rotation in the form of a matrix.
     */
    template<typename Mat4>
    Mat4 dragMatrix() const {
        return linalg::rotationFromQuaternion<Mat4>(rotation[0], rotation[1], rotation[2], rotation[3]);
    }

    /**
     * Returns an orientation matrix for the cursor, with both a rotation and
     * a transation to keep the cursor on the surface, oriented such that its
     * tangent vectors remain tangent to the surface with the identity rotation
     * resulting when the cursor is directly over the centroid of the surface.
     * 
     * If you only want the cursor position and don't care about orientation,
     * you should use `cursorIsHovering(Vec3& intersection)` instead.
     */
    template<typename Mat4>
    Mat4 cursorOrientation() const {
        linalg::Vec3f ctr = surface.template centroid<linalg::Vec3f>();
        auto screenCoord = renderGraph->screenCoordinate(ctr[0], ctr[1], ctr[2]);
        linalg::Vec3f origin;
        auto [rayO, ray] = renderGraph->worldRay<linalg::Vec3f>(screenCoord);
        surface.intersectedBy(rayO, ray, origin);
        linalg::Vec3f cursorPos;
        bool hovering = cursorIsHovering(cursorPos);
        auto rotq = surface.template rotation<linalg::Vec4f>(origin, cursorPos);
        auto rotation = linalg::rotationFromQuaternion<Mat4>(rotq);
        return linalg::translate(rotation, cursorPos[0], cursorPos[1], cursorPos[2]);
    }

   private:
    RenderGraph* renderGraph;
    Surface surface;
    linalg::Vec3f anchor;
    linalg::Vec4f rotation;
    bool dragging;
    CursorMode prevCursorMode;
};


/// @brief Implements orbit camera control
///
/// The camera is considered to be `viewDistance` away from a target. Dragging with the middle
/// mouse button will adjust the altitude (angle between the XY plane of the target and the camera)
/// and the azimuth (rotation about the target in the XY plane).
///
class OrbitControl {
    RenderGraph* rg;
    enum { NONE, ROTATE, PAN } dragmode = NONE;
    bool middleWasPressed = false;
    CursorMode prevCursorMode;
    WindowCoordinate dragStart, lastPos;
    linalg::Mat4f initialView;
    float viewDistance;
    linalg::Vec3f focalPoint;
    linalg::Vec3f eye;
    linalg::Vec3f up;
    linalg::Vec3f right;
    float alt0, azi0, azi;
    Timer<> slerpTimer;
    bool slerp = false;

    void getCurrentView() {
        initialView = rg->view<linalg::Mat4f>();
        auto cam = linalg::affineInverse(initialView);
        auto z = cam[2];
        eye = {cam[3][0], cam[3][1], cam[3][2]};
        auto s = viewDistance;
        focalPoint = {eye[0] - z[0] * s, eye[1] - z[1] * s, eye[2] - z[2] * s};
        alt0 = std::asin(z[2]);
        azi = azi0 = std::atan2(z[1], z[0]);
    }

public:
    /// @brief Initialize with current view matrix assuming `viewDistance` from target
    /// @param rg RenderGraph to control
    /// @param viewDistance Distance to the target
    OrbitControl(RenderGraph* rg, float viewDistance)
        : rg(rg), viewDistance(viewDistance) {
        if (!rg || !rg->window())
            throw std::invalid_argument("orbit control requires a window");
        if (!(viewDistance > 0) || !std::isfinite(viewDistance))
            throw std::invalid_argument("orbit distance must be positive and finite");
    }

    /// The point around which the current camera orbits.
    linalg::Vec3f target() const {
        const auto camera = linalg::affineInverse(rg->view<linalg::Mat4f>());
        const auto point = camera[3] - viewDistance * camera[2];
        return {point.x, point.y, point.z};
    }

    /// Set the target and distance while preserving the camera's orientation.
    void frame(const linalg::Vec3f& target, float distance) {
        if (!(distance > 0) || !std::isfinite(distance))
            throw std::invalid_argument("orbit distance must be positive and finite");
        if (!std::isfinite(target.x) || !std::isfinite(target.y) || !std::isfinite(target.z))
            throw std::invalid_argument("orbit target must be finite");
        const auto camera = linalg::affineInverse(rg->view<linalg::Mat4f>());
        const linalg::Vec3f back{camera[2].x, camera[2].y, camera[2].z};
        const linalg::Vec3f up{camera[1].x, camera[1].y, camera[1].z};
        if (dragmode != NONE) {
            rg->window()->cursorMode(prevCursorMode);
            dragmode = NONE;
        }
        slerp = false;
        viewDistance = distance;
        rg->camera(target + distance * back, target, up);
    }

    /// Update the view after polling window events. Passing false blocks new drags and zoom.
    void update(bool allowInput = true) {
        const bool middlePressed = rg->window()->mouseButtons().middlePressed();
        const bool dragStarted = middlePressed && !middleWasPressed;
        middleWasPressed = middlePressed;
        float zoom = allowInput ? float(rg->window()->deltaScroll().y) : 0.0f;
        if (zoom != 0) {
            getCurrentView();
            float targetDistance = viewDistance * std::exp(-0.1f * zoom);
            eye = (eye - focalPoint) * targetDistance / viewDistance + focalPoint;
            viewDistance = targetDistance;
            rg->camera(eye, focalPoint, {0,0,1});
        }
        if (dragmode == NONE) {
            if (slerp) {
                auto t = slerpTimer.toSeconds() / 0.25f;
                if (t > 1) {
                    slerp = false;
                    t = 1;
                }
                t = t * t * (3.0f - 2.0f * t);
                t = (t - 0.5f) * M_PI;
                float c = std::cos(t);
                float s = std::sin(t);
                linalg::Vec3f cup = {
                    right[0] * c + up[0] * s,
                    right[1] * c + up[1] * s,
                    right[2] * c + up[2] * s
                };
                rg->camera(eye, focalPoint, cup);
            }
            if (allowInput && dragStarted) {
                if (rg->window()->keyboardModifiers().shiftPressed())
                    dragmode = PAN;
                else
                    dragmode = ROTATE;
                lastPos = dragStart = rg->window()->mousePosition();
                prevCursorMode = rg->window()->cursorMode(lockedCursor);
                getCurrentView();
            }
        } else {
            auto pos = rg->window()->mousePosition();
            bool inverted = false;
            if (rg->window()->keyboardModifiers().shiftPressed()) {
                if (dragmode == ROTATE) {
                    azi0 = azi;
                    alt0 = alt0 + float(pos.y - dragStart.y) / 360;
                }
                dragmode = PAN;
            } else {
                if (dragmode == PAN)
                    dragStart = pos;
                dragmode = ROTATE;
            }
            if (dragmode == ROTATE) {
                auto alt = alt0 + float(pos.y - dragStart.y) / 360;
                azi = azi0 - float(pos.x - dragStart.x) / 360;
                alt -= 2 * M_PI * int(alt / (2 * M_PI));
                if (alt > M_PI_2) {
                    alt = M_PI - alt;
                    azi += M_PI;
                    inverted = true;
                } else if (alt < -M_PI_2) {
                    alt = -M_PI - alt;
                    azi += M_PI;
                    inverted = true;
                }
                eye = {focalPoint[0] + viewDistance * std::cos(azi) * std::cos(alt),
                    focalPoint[1] + viewDistance * std::sin(azi) * std::cos(alt),
                    focalPoint[2] + viewDistance * std::sin(alt)};
                rg->camera(eye, focalPoint, {0, 0, inverted ? -1.0f : 1.0f});
            } else {
                float d = viewDistance / 1000;
                d = d + std::exp(-100 * viewDistance);
                float dx = float(pos.x - lastPos.x) * d;
                float dy = float(pos.y - lastPos.y) * d;
                const auto camera = linalg::affineInverse(rg->view<linalg::Mat4f>());
                const linalg::Vec3f cameraRight{camera[0].x, camera[0].y, camera[0].z};
                const linalg::Vec3f cameraUp{camera[1].x, camera[1].y, camera[1].z};
                const auto delta = dy * cameraUp - dx * cameraRight;
                eye += delta;
                focalPoint += delta;
                rg->camera(eye, focalPoint, cameraUp);
            }
            if (!middlePressed) {
                dragmode = NONE;
                rg->window()->cursorMode(prevCursorMode);
                if (inverted) {
                    slerpTimer = Timer<>();
                    slerp = true;
                    auto fwd = linalg::Vec3f{
                        focalPoint[0] - eye[0],
                        focalPoint[1] - eye[1],
                        focalPoint[2] - eye[2]
                    };
                    auto L = std::sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1] +
                                       fwd[2] * fwd[2]);
                    fwd[0] /= L;
                    fwd[1] /= L;
                    fwd[2] /= L;
                    right = {fwd[1], -fwd[0], 0};
                    up = {right[1] * fwd[2], -right[0] * fwd[2],
                          right[0] * fwd[1] - right[1] * fwd[0]};
                }
            }
            lastPos = pos;
        }
    }
};

/// Convert pointer motion on a projected world-axis handle to a signed displacement.
class AxisDrag {
public:
    /// The kind of displacement returned for the pointer movement.
    enum class Mode {
        linear, ///< Distance along the axis in world units.
        angular ///< Rotation around the axis in radians.
    };

    /// Start at a window coordinate. The tangent follows the positive direction of the
    /// handle on screen. Sensitivity is in world units or radians per window pixel.
    /// Angular drags follow the projected rotation plane when it can be picked reliably.
    AxisDrag(RenderGraph& graph, Mode mode, linalg::Vec3f pivot, linalg::Vec3f axis,
             WindowCoordinate start, WindowCoordinate tangent, float unitsPerPixel)
        : graph(graph), pivot(pivot), axis(axis), start(start), tangent(tangent),
          unitsPerPixel(unitsPerPixel) {
        const auto tangentLength = std::hypot(tangent.x, tangent.y);
        const auto axisLength = std::hypot(axis.x, axis.y, axis.z);
        if (!(axisLength > 0) || !std::isfinite(axisLength) ||
            !(tangentLength > 0) || !std::isfinite(tangentLength) ||
            !(unitsPerPixel > 0) || !std::isfinite(unitsPerPixel))
            throw std::invalid_argument("axis drag requires a finite nonzero axis and tangent and positive sensitivity");
        this->axis = axis / axisLength;
        this->tangent = {tangent.x / tangentLength, tangent.y / tangentLength};
        if (mode == Mode::angular)
            previous = ringVector(start);
    }

    /// Return the total offset along the axis or angle in radians since the drag started.
    float update(WindowCoordinate pointer) {
        if (!previous) {
            const auto pixels = (pointer.x - start.x) * tangent.x + (pointer.y - start.y) * tangent.y;
            return float(pixels * unitsPerPixel);
        }
        if (const auto current = ringVector(pointer)) {
            angle += std::atan2(linalg::dot(axis, linalg::cross(*previous, *current)),
                                linalg::dot(*previous, *current));
            previous = current;
        }
        return angle;
    }

private:
    std::optional<linalg::Vec3f> ringVector(WindowCoordinate pointer) const {
        const auto [origin, direction] = graph.worldRay<linalg::Vec3f>(pointer);
        const float denominator = linalg::dot(direction, axis);
        if (std::abs(denominator) < 0.06f)
            return std::nullopt;
        const float distance = linalg::dot(pivot - origin, axis) / denominator;
        const auto radial = origin + distance * direction - pivot;
        const float length = std::hypot(radial.x, radial.y, radial.z);
        if (distance > 0 && length > 1e-4f)
            return radial / length;
        return std::nullopt;
    }

    RenderGraph& graph;
    linalg::Vec3f pivot, axis;
    WindowCoordinate start, tangent;
    float unitsPerPixel;
    std::optional<linalg::Vec3f> previous;
    float angle = 0;
};

} // namespace scene
} // namespace hotfish

#endif // INC_HOTFISH_SCENEGRAPH_HPP
