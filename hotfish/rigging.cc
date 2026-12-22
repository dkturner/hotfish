// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "rendergraph_build.hpp"

#include <hotfish/tensor.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

extern "C" {
extern uint8_t rig_pose_comp_spv_data[];
extern unsigned rig_pose_comp_spv_size;
extern uint8_t rig_skin_comp_spv_data[];
extern unsigned rig_skin_comp_spv_size;
}

namespace hotfish::scene {

uint32_t Rig::jointIndex(std::string_view name) const {
    auto list = joints();
    const auto found = std::ranges::find(list, name, &Skin::Joint::name);
    if (found == list.end())
        throw std::out_of_range("unknown joint '" + std::string(name) + "'");
    if (std::find_if(found + 1, list.end(), [&](const auto& item) { return item.name == name; }) != list.end())
        throw std::invalid_argument("ambiguous joint '" + std::string(name) + "'");
    return static_cast<uint32_t>(found - list.begin());
}

namespace {

tensor::Shape poseShape(const Rig& rig) {
    return {static_cast<uint32_t>(rig.joints().size()), 10};
}

void checkPoseView(const Rig& rig, const DrawContext& frame, const tensor::TensorView& pose) {
    pose.requireFrame(&frame);
    if (pose.dtype() != DType::float32 || pose.shape() != poseShape(rig) || !pose.isPacked())
        throw std::invalid_argument("a rig pose must be a packed float32 tensor of shape (joint_count, 10)");
}

void checkPose(const Rig& rig, const Skin::Pose& pose) {
    const auto count = rig.joints().size();
    if (pose.joints.size() != count || pose.animated.size() != count)
        throw std::invalid_argument("pose '" + pose.name + "' does not match the rig's joint count");
}

// Lerp translation and scale, and take the shorter spherical path between rotations.
JointPose interpolate(const JointPose& a, const JointPose& b, float t) {
    JointPose result;
    for (size_t i = 0; i < 3; ++i) {
        result.translation[i] = a.translation[i] + t * (b.translation[i] - a.translation[i]);
        result.scale[i] = a.scale[i] + t * (b.scale[i] - a.scale[i]);
    }
    float cosine = 0;
    for (size_t i = 0; i < 4; ++i) cosine += a.rotation[i] * b.rotation[i];
    const float sign = cosine < 0 ? -1.0f : 1.0f;
    cosine = std::min(std::abs(cosine), 1.0f);
    float from = 1 - t, to = t;
    if (cosine < 0.9995f) {
        const float angle = std::acos(cosine), sine = std::sin(angle);
        from = std::sin(from * angle) / sine;
        to = std::sin(to * angle) / sine;
    }
    float length = 0;
    for (size_t i = 0; i < 4; ++i) {
        result.rotation[i] = from * a.rotation[i] + sign * to * b.rotation[i];
        length += result.rotation[i] * result.rotation[i];
    }
    length = std::sqrt(length);
    for (auto& component : result.rotation) component /= length;
    return result;
}

constexpr std::array<std::string_view, 3> vertexAttributes{"position", "normal", "tangent"};
constexpr std::array<size_t, 3> vertexWidths{3, 3, 4};
using Access = ComputeAccess;

std::vector<char> readAttribute(const Mesh& mesh, std::string_view name) {
    auto stream = mesh.getVertexStream(name);
    std::vector<char> bytes(stream->bytesRemaining());
    for (size_t offset = 0; offset < bytes.size();) {
        auto count = stream->fetchChunk(bytes.data() + offset, bytes.size() - offset);
        if (!count)
            throw std::runtime_error("incomplete skin vertex attribute '" + std::string(name) + "'");
        offset += count;
    }
    return bytes;
}

template <typename T>
T getScalar(const std::vector<char>& bytes, size_t index) {
    T result;
    std::memcpy(&result, bytes.data() + index * sizeof(T), sizeof(T));
    return result;
}

struct JointData {
    Skin::Matrix parentTransform, inverseBind;
    std::array<int32_t, 4> parent;
};
struct RestVertex {
    std::array<float, 4> position, normal, tangent;
};
struct Influence {
    uint32_t index;
    uint32_t weightBits;
};
static_assert(sizeof(JointPose) == 10 * sizeof(float));
static_assert(sizeof(JointData) == 144 && sizeof(RestVertex) == 48 && sizeof(Influence) == 8);

std::array<uint32_t, 3> groups(size_t count) {
    return {static_cast<uint32_t>((count - 1) / 64 + 1), 1, 1};
}

template <typename T>
BufferRegion upload(ResourceGroup& resources, const std::vector<T>& values) {
    auto size = values.size() * sizeof(T);
    auto* buffer = resources.allocateBuffer(size, BufferUsageFlag::Storage | BufferUsageFlag::Writable);
    buffer->setData(values.begin(), values.end());
    return {buffer, 0, size};
}

std::vector<BufferRegion> frameBuffers(ResourceGroup& resources, size_t size,
                                       BufferUsage usage = BufferUsageFlag::Storage) {
    return createBufferStorage(&resources, size, BufferUpdateModel::FrameSync, usage);
}

MeshRestBuffer packRest(ResourceGroup& group, const Mesh& mesh, const std::vector<VertexAttribute>& attributes) {
    auto find = [&](std::string_view name) { return std::ranges::find(attributes, name, &VertexAttribute::name); };
    auto position = readAttribute(mesh, "position");
    const auto positions = find("position");
    if (positions == attributes.end() || positions->type.type != DType::float32 || positions->type.nelems != 3 ||
        position.empty() || position.size() % (3 * sizeof(float)))
        throw std::invalid_argument("skinning requires float32 vertex positions");
    const size_t vertexCount = position.size() / (3 * sizeof(float));
    if (vertexCount > UINT32_MAX / (1 + mesh.morphTargets().size()))
        throw std::invalid_argument("morph targets exceed the shader's vertex index range");
    std::vector<RestVertex> vertices(vertexCount);
    for (size_t v = 0; v < vertexCount; ++v) {
        std::memcpy(vertices[v].position.data(), position.data() + 3 * v * sizeof(float), 3 * sizeof(float));
        vertices[v].position[3] = 1;
    }
    for (size_t channel = 0; channel < vertexAttributes.size(); ++channel) {
        const auto name = vertexAttributes[channel];
        const auto width = vertexWidths[channel];
        const size_t bytes = vertexCount * width * sizeof(float);
        if (channel != 0 && find(name) != attributes.end()) {
            const auto attr = find(name);
            const auto values = readAttribute(mesh, name);
            if (attr->type.type != DType::float32 || attr->type.nelems != width || values.size() != bytes)
                throw std::invalid_argument("invalid skinned vertex attribute '" + std::string(name) + "'");
            for (size_t v = 0; v < vertexCount; ++v) {
                auto& vector = channel == 1 ? vertices[v].normal : vertices[v].tangent;
                std::memcpy(vector.data(), values.data() + v * width * sizeof(float), width * sizeof(float));
            }
        }
    }
    for (const auto& target : mesh.morphTargets()) {
        for (const auto* channel : {&target.positions, &target.normals, &target.tangents})
            if (!channel->empty() && channel->size() != vertexCount)
                throw std::invalid_argument("morph delta count differs from vertex count");
        const auto start = vertices.size();
        vertices.resize(start + vertexCount);
        for (size_t v = 0; v < vertexCount; ++v) {
            auto& delta = vertices[start + v];
            if (!target.positions.empty()) std::copy_n(&target.positions[v].x, 3, delta.position.begin());
            if (!target.normals.empty()) std::copy_n(&target.normals[v].x, 3, delta.normal.begin());
            if (!target.tangents.empty()) std::copy_n(&target.tangents[v].x, 3, delta.tangent.begin());
        }
    }
    return {upload(group, vertices), static_cast<uint32_t>(vertexCount)};
}

struct SkinPrimitive {
    BufferRegion rest, influences;
    uint32_t vertexCount, influenceCount;
    std::array<std::vector<BufferRegion>, 3> output;

    SkinPrimitive(RenderResources& resources, const RenderGraphBuildData::SkinPrimitive& source,
                  const std::vector<BufferRegionRef>& refs, size_t joints, size_t targetCount, MeshRestBuffers& rests) {
        const auto& mesh = *source.mesh;
        const auto attributes = mesh.vertexAttributes();
        auto find = [&](std::string_view name) { return std::ranges::find(attributes, name, &VertexAttribute::name); };
        if (mesh.morphTargets().size() != targetCount)
            throw std::invalid_argument("morph target count differs from its scope");
        auto [entry, inserted] = rests.try_emplace(&mesh);
        if (inserted) entry->second = packRest(*resources.rg, mesh, attributes);
        rest = entry->second.region;
        vertexCount = entry->second.vertexCount;
        for (size_t channel = 0; channel < vertexAttributes.size(); ++channel) {
            const size_t bytes = size_t(vertexCount) * vertexWidths[channel] * sizeof(float);
            if (source.outputs[channel] >= 0) {
                const auto ref = refs.at(source.outputs[channel]);
                for (auto* slot : resources.bufgroups.at(ref.bufgrp).sets)
                    output[channel].push_back(slot[ref.bufidx]);
            } else {
                output[channel] = frameBuffers(*resources.rg, bytes);
            }
        }
        if (joints == 0) {
            influenceCount = 0;
            influences = rest; // Unused read-only binding for morph-only dispatches.
            return;
        }

        const auto sets = std::ranges::count_if(attributes, [](const auto& attribute) {
            return attribute.name.starts_with("joints[");
        });
        if (sets == 0 || sets != std::ranges::count_if(attributes, [](const auto& attribute) {
                return attribute.name.starts_with("weights[");
            }))
            throw std::invalid_argument("skinning requires paired joint and weight streams");
        influenceCount = 4 * sets;
        std::vector<Influence> hostInfluences(size_t(vertexCount) * influenceCount);
        for (size_t set = 0; set < static_cast<size_t>(sets); ++set) {
            const auto suffix = "[" + std::to_string(set) + "]";
            const auto indices = find("joints" + suffix), weights = find("weights" + suffix);
            if (indices == attributes.end() || weights == attributes.end() ||
                indices->type.nelems != 4 || weights->type.nelems != 4)
                throw std::invalid_argument("skin vertex influences must be consecutive four-component sets");
            const auto indexType = indices->type.type, weightType = weights->type.type;
            if ((indexType != DType::uint8 && indexType != DType::uint16 && indexType != DType::uint32) ||
                (weightType != DType::float32 && weightType != DType::uint8 && weightType != DType::uint16))
                throw std::invalid_argument("unsupported skin joint or weight data type");
            const auto indexData = readAttribute(mesh, indices->name);
            const auto weightData = readAttribute(mesh, weights->name);
            if (indexData.size() != size_t(vertexCount) * 4 * dtype_size(indexType) ||
                weightData.size() != size_t(vertexCount) * 4 * dtype_size(weightType))
                throw std::invalid_argument("skin vertex influence count differs from position count");
            for (size_t i = 0; i < size_t(vertexCount) * 4; ++i) {
                const uint32_t joint = indexType == DType::uint8 ? getScalar<uint8_t>(indexData, i)
                    : indexType == DType::uint16 ? getScalar<uint16_t>(indexData, i) : getScalar<uint32_t>(indexData, i);
                const float weight = weightType == DType::uint8 ? getScalar<uint8_t>(weightData, i) / 255.0f
                    : weightType == DType::uint16 ? getScalar<uint16_t>(weightData, i) / 65535.0f
                    : getScalar<float>(weightData, i);
                if (joint >= joints || !std::isfinite(weight) || weight < 0)
                    throw std::invalid_argument("skin vertex contains an invalid joint influence");
                hostInfluences[(i / 4) * influenceCount + 4 * set + i % 4] = {joint, std::bit_cast<uint32_t>(weight)};
            }
        }
        influences = upload(*resources.rg, hostInfluences);
    }
};

class FrameRig final : public Rig, public Morph {
public:
    FrameRig(RenderResources& resources, const RenderGraphBuildData::RigBuild& build,
             const std::vector<BufferRegionRef>& refs, MeshRestBuffers& rests)
        : definition(build.skin), weights(build.morph ? *build.morph : MorphWeights{}),
          device(resources.rg->ownerDevice()),
          poseBuffers(frameBuffers(*resources.rg, definition ? definition->joints.size() * sizeof(JointPose) : weights.weights.size() * sizeof(float),
                                   BufferUsageFlag::Storage | BufferUsageFlag::Shared)),
          animation(device, poseBuffers) {
        if (weights.names.empty()) weights.names.resize(weights.weights.size());
        if (weights.names.size() != weights.weights.size())
            throw std::invalid_argument("morph names and weights must have the same length");
        setWeights(weights.weights);
        if (!definition) weightBuffers = poseBuffers;
        else if (!weights.weights.empty())
            weightBuffers = frameBuffers(*resources.rg, weights.weights.size() * sizeof(float),
                                         BufferUsageFlag::Storage | BufferUsageFlag::Shared);
        if (definition) {
            transforms = frameBuffers(*resources.rg, definition->joints.size() * sizeof(Skin::Matrix));
            palettes = frameBuffers(*resources.rg, definition->joints.size() * sizeof(Skin::Matrix));
            std::vector<JointData> hostJoints;
            for (const auto& joint : definition->joints) {
                hostJoints.push_back({joint.parentTransform, joint.inverseBind, {joint.parent}});
                cpuPose.push_back(joint.restPose);
            }
            skeleton = upload(*resources.rg, hostJoints);
            if (definition->animationBinding) {
                animatedSkeleton = frameBuffers(*resources.rg, hostJoints.size() * sizeof(JointData),
                                                 BufferUsageFlag::Storage | BufferUsageFlag::Shared);
                animatedJoints = std::move(hostJoints);
            }
            constexpr size_t poseBindings = 4;
            posePipeline = resources.rg->addComputePipeline(Shader(rig_pose_comp_spv_data, rig_pose_comp_spv_size),
                                                             poseBindings, sizeof(Skin::Matrix));
        }
        skinPipeline = resources.rg->addComputePipeline(Shader(rig_skin_comp_spv_data, rig_skin_comp_spv_size),
                                                         7, 3 * sizeof(uint32_t));
        for (const auto& primitive : build.primitives)
            primitives.emplace_back(resources, primitive, refs, definition ? definition->joints.size() : 0,
                                    weights.weights.size(), rests);
        for (size_t slot = 0; slot < poseBuffers.size(); ++slot) {
            if (definition) poseBuffers[slot].buffer->setData(poseBuffers[slot].byteOffset, cpuPose.begin(), cpuPose.end());
            dispatch(slot, poseBuffers[slot], [&](const auto& command) { device->dispatch(command); });
        }
    }

    std::span<const Skin::Joint> joints() const override { return definition->joints; }
    JointPose jointPose(uint32_t joint) const override { return cpuPose.at(joint); }
    void setJointPose(uint32_t joint, const JointPose& pose) override { cpuPose.at(joint) = pose; }
    std::span<const Skin::Pose> poses() const override {
        return definition->poses ? std::span<const Skin::Pose>(*definition->poses) : std::span<const Skin::Pose>();
    }
    const Skin& skin() const override { return *definition; }
    const MorphWeights& morphWeights() const override { return weights; }
    void setWeights(std::span<const float> values) override {
        if (values.size() != weights.weights.size() ||
            !std::ranges::all_of(values, [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("expected one finite weight per morph target");
        if (values.data() != weights.weights.data()) std::ranges::copy(values, weights.weights.begin());
    }
    void record(DrawContext& frame) override { record(frame, true); }
    Animation& poseAnimation() override { return animation; }

    void record(DrawContext& frame, bool uploadPose) override {
        const auto pose = animation.region(frame);
        if (uploadPose && definition)
            animation.beginWrite(&frame).write(cpuPose.begin(), cpuPose.end());
        dispatch(frame.frameSlot(), pose, [&](const auto& command) { frame.dispatch(command); });
    }

    void applyAnimation(DrawContext& frame, std::span<const JointPose> pose,
                        std::span<const Skin::Matrix> parentTransforms, const Skin::Matrix& sceneToMesh,
                        const std::optional<glm::mat4>& inverseBindCorrection) {
        const auto input = animation.region(frame);
        const auto slot = frame.frameSlot();
        std::ranges::copy(pose, cpuPose.begin());
        animation.beginWrite(&frame).write(cpuPose.begin(), cpuPose.end());
        for (size_t i = 0; i < animatedJoints.size(); ++i) {
            animatedJoints[i].parentTransform = parentTransforms[i];
            const auto& inverseBind = definition->joints[i].inverseBind;
            animatedJoints[i].inverseBind = inverseBind;
            if (inverseBindCorrection) {
                const auto adjusted = glm::make_mat4(inverseBind.data()) * *inverseBindCorrection;
                std::copy_n(glm::value_ptr(adjusted), inverseBind.size(), animatedJoints[i].inverseBind.begin());
            }
        }
        const auto joints = animatedSkeleton.at(slot);
        joints.buffer->setData(joints.byteOffset, animatedJoints.begin(), animatedJoints.end());
        dispatch(slot, input, joints, sceneToMesh, [&](const auto& command) { frame.dispatch(command); });
    }

    void record(DrawContext& frame, const tensor::TensorView& view) override {
        animation.region(frame);
        checkPoseView(*this, frame, view);
        const auto slot = frame.frameSlot();
        const auto pose = view.region();
        for (auto output : {transforms[slot], palettes[slot]})
            if (pose.buffer == output.buffer && pose.byteOffset < output.byteOffset + output.byteSize &&
                output.byteOffset < pose.byteOffset + pose.byteSize)
                throw std::invalid_argument("rig pose tensor overlaps a skinning output");
        dispatch(slot, pose, [&](const auto& command) { frame.dispatch(command); });
    }

    BufferRegion jointTransforms(DrawContext& frame) const override {
        animation.region(frame);
        return transforms.at(frame.frameSlot());
    }

    BufferRegion deformedVertices(DrawContext& frame, uint32_t primitive, std::string_view attribute) const override {
        animation.region(frame);
        const auto channel = std::ranges::find(vertexAttributes, attribute);
        if (channel == vertexAttributes.end())
            throw std::invalid_argument("unknown skinned vertex attribute");
        return primitives.at(primitive).output[channel - vertexAttributes.begin()].at(frame.frameSlot());
    }

private:
    std::shared_ptr<const Skin> definition;
    MorphWeights weights;
    std::vector<BufferRegion> weightBuffers;
    Device* device;
    std::vector<JointPose> cpuPose;
    std::vector<BufferRegion> poseBuffers;
    FrameAnimation animation;
    std::vector<BufferRegion> transforms, palettes;
    std::vector<SkinPrimitive> primitives;
    BufferRegion skeleton{};
    std::vector<BufferRegion> animatedSkeleton;
    std::vector<JointData> animatedJoints;
    ComputePipeline* posePipeline = nullptr;
    ComputePipeline* skinPipeline;

    void dispatch(size_t slot, BufferRegion pose, auto submit) const {
        dispatch(slot, pose, skeleton, definition ? definition->sceneToMesh : Skin::identity, submit);
    }

    void dispatch(size_t slot, BufferRegion pose, BufferRegion joints, const Skin::Matrix& sceneToMesh, auto submit) const {
        if (definition) {
            const std::array poseBindings{
                ComputeBinding{pose, Access::read}, ComputeBinding{joints, Access::read},
                ComputeBinding{transforms[slot], Access::write}, ComputeBinding{palettes[slot], Access::write}};
            submit(ComputeDispatch{posePipeline, poseBindings, std::as_bytes(std::span(sceneToMesh)),
                                   groups(definition->joints.size())});
        }
        const auto weightRegion = weightBuffers.empty() ? pose : weightBuffers[slot];
        if (!weightBuffers.empty())
            weightRegion.buffer->setData(weightRegion.byteOffset, weights.weights.begin(), weights.weights.end());
        for (const auto& primitive : primitives) {
            const std::array bindings{
                ComputeBinding{primitive.rest, Access::read}, ComputeBinding{primitive.influences, Access::read},
                ComputeBinding{definition ? palettes[slot] : pose, Access::read},
                ComputeBinding{primitive.output[0][slot], Access::write},
                ComputeBinding{primitive.output[1][slot], Access::write},
                ComputeBinding{primitive.output[2][slot], Access::write}, ComputeBinding{weightRegion, Access::read}};
            const std::array params{primitive.influenceCount, primitive.vertexCount, uint32_t(weights.weights.size())};
            submit(ComputeDispatch{skinPipeline, bindings, std::as_bytes(std::span(params)),
                                   groups(primitive.vertexCount)});
        }
    }
};

} // namespace

void applyAnimatedRig(Rig& rig, DrawContext& frame, std::span<const JointPose> pose,
                      std::span<const Skin::Matrix> parentTransforms, const Skin::Matrix& sceneToMesh,
                      const std::optional<glm::mat4>& inverseBindCorrection) {
    static_cast<FrameRig&>(rig).applyAnimation(frame, pose, parentTransforms, sceneToMesh, inverseBindCorrection);
}

void Rig::applyPose(const Skin::Pose& pose, float weight) {
    checkPose(*this, pose);
    if (!(weight > 0)) return;
    for (uint32_t joint = 0; joint < pose.joints.size(); ++joint)
        if (pose.animated[joint])
            setJointPose(joint, weight >= 1 ? pose.joints[joint] :
                         interpolate(jointPose(joint), pose.joints[joint], weight));
}

void Rig::blendPoses(const Skin::Pose& start, const Skin::Pose& end, float t) {
    checkPose(*this, start);
    checkPose(*this, end);
    const auto list = joints();
    for (uint32_t joint = 0; joint < list.size(); ++joint) {
        if (!start.animated[joint] && !end.animated[joint]) continue;
        const auto& a = start.animated[joint] ? start.joints[joint] : list[joint].restPose;
        const auto& b = end.animated[joint] ? end.joints[joint] : list[joint].restPose;
        setJointPose(joint, interpolate(a, b, std::clamp(t, 0.0f, 1.0f)));
    }
}

void Rig::resetPose() {
    const auto list = joints();
    for (uint32_t joint = 0; joint < list.size(); ++joint)
        setJointPose(joint, list[joint].restPose);
}

tensor::TensorView Rig::poseView(DrawContext& frame) {
    const auto write = poseAnimation().beginWrite(&frame);
    return tensor::TensorView::forFrame(frame, write.region, poseShape(*this));
}

void Rig::record(DrawContext& frame, const tensor::TensorView& pose) {
    checkPoseView(*this, frame, pose);
    const auto input = poseView(frame).region();
    const auto source = pose.region();
    if (source.buffer != input.buffer || source.byteOffset != input.byteOffset || source.byteSize != input.byteSize)
        throw std::invalid_argument("this rig requires its own pose tensor");
    record(frame, false);
}

} // namespace hotfish::scene

std::unique_ptr<Rig> createRig(RenderResources& resources, const RenderGraphBuildData::RigBuild& build,
                               const std::vector<BufferRegionRef>& refs, MeshRestBuffers& rests) {
    if (!build.skin && build.morph && !build.morph->weights.empty() && !build.primitives.empty())
        return std::make_unique<hotfish::scene::FrameRig>(resources, build, refs, rests);
    if (!build.skin) throw std::invalid_argument("empty morph scope");
    const auto& joints = build.skin->joints;
    if (joints.empty() || build.primitives.empty())
        throw std::invalid_argument("a rig requires both joints and skinned mesh primitives");
    for (const auto& joint : joints) {
        size_t depth = 0;
        for (auto parent = joint.parent; parent != -1; parent = joints[parent].parent)
            if (parent < 0 || size_t(parent) >= joints.size() || ++depth >= joints.size())
                throw std::invalid_argument("invalid or cyclic skin joint hierarchy");
    }
    return std::make_unique<hotfish::scene::FrameRig>(resources, build, refs, rests);
}
