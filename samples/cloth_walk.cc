// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "cloth_walk.hpp"
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <numbers>

namespace cloth_demo {
using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::geom;

namespace {
void poseTransforms(std::span<const Skin::Joint> joints, std::span<const JointPose> pose,
                    std::span<glm::mat4> globals) {
    // The Blender importer visits parents before children.
    for (size_t i = 0; i < joints.size(); ++i) {
        const auto& joint = joints[i];
        const auto& p = pose[i];
        const auto local =
            glm::make_mat4(joint.parentTransform.data()) *
            glm::translate(glm::mat4(1), glm::make_vec3(p.translation.data())) *
            glm::mat4_cast(glm::normalize(glm::quat(p.rotation[3], p.rotation[0], p.rotation[1], p.rotation[2]))) *
            glm::scale(glm::mat4(1), glm::make_vec3(p.scale.data()));
        globals[i] = joint.parent < 0 ? local : globals[joint.parent] * local;
    }
}

std::vector<glm::mat4> restTransforms(const Rig& rig) {
    std::vector<JointPose> pose;
    for (const auto& joint : rig.joints())
        pose.push_back(joint.restPose);
    std::vector<glm::mat4> transforms(pose.size());
    poseTransforms(rig.joints(), pose, transforms);
    return transforms;
}

}  // namespace

Walk::Walk(ResourceGroup& resources, Rig& rig)
    : shape{static_cast<uint32_t>(rig.joints().size()), 10}, program(makeProgram(resources, shape)) {
    const auto rest = restTransforms(rig);
    constexpr float pi = std::numbers::pi_v<float>;
    for (int beat = 0; beat < 4; ++beat) {
        const float phase = pi * beat / 2;
        const float stride = std::cos(phase);
        const float lift = std::sin(phase);
        std::vector<JointPose> pose;
        for (const auto& joint : rig.joints())
            pose.push_back(joint.restPose);
        auto bend = [&](std::string_view name, float angle) {
            const auto joint = rig.jointIndex(name);
            auto& q = pose[joint].rotation;
            const auto axis = glm::normalize(glm::inverse(glm::mat3(rest[joint])) * glm::vec3(1, 0, 0));
            const auto rotation = glm::normalize(glm::quat(q[3], q[0], q[1], q[2]) * glm::angleAxis(angle, axis));
            q = {rotation.x, rotation.y, rotation.z, rotation.w};
        };
        bend("LeftUpLeg", -0.37f * stride + 0.16f * std::max(lift, 0.0f));
        bend("RightUpLeg", 0.37f * stride + 0.16f * std::max(-lift, 0.0f));
        bend("LeftLeg", 0.10f + 0.70f * std::max(-lift, 0.0f));
        bend("RightLeg", 0.10f + 0.70f * std::max(lift, 0.0f));
        bend("LeftFoot", -0.22f * std::max(-lift, 0.0f));
        bend("RightFoot", -0.22f * std::max(lift, 0.0f));
        bend("LeftArm", 0.27f * stride);
        bend("RightArm", -0.27f * stride);
        bend("LeftForeArm", -0.20f - 0.10f * stride);
        bend("RightForeArm", -0.20f + 0.10f * stride);
        auto& hips = pose[rig.jointIndex("Hips")].translation;
        hips[0] += 0.028f * stride;
        hips[2] += 0.035f * std::abs(lift);
        auto& key = keys.emplace_back(resources, shape);
        key.view().region().buffer->setData(pose.begin(), pose.end());
        hostKeys.push_back(std::move(pose));
    }
}

void Walk::sampleSubsteps(const Rig& rig, double start, double dt, uint32_t substeps,
                          std::vector<glm::mat4>& transforms) const {
    const auto joints = rig.joints();
    std::vector<JointPose> pose(joints.size());
    transforms.resize((substeps + 1) * joints.size());
    const std::span allTransforms(transforms);
    for (uint32_t step = 0; step <= substeps; ++step) {
        const auto [beat, blend] = phase(std::max(0.0, start + step * dt));
        const auto& a = hostKeys[beat];
        const auto& b = hostKeys[(beat + 1) % 4];
        auto interpolate = [blend](auto& result, const auto& lhs, const auto& rhs) {
            for (size_t i = 0; i < result.size(); ++i)
                result[i] = lhs[i] + blend * (rhs[i] - lhs[i]);
        };
        for (size_t i = 0; i < pose.size(); ++i) {
            interpolate(pose[i].translation, a[i].translation, b[i].translation);
            interpolate(pose[i].rotation, a[i].rotation, b[i].rotation);
            interpolate(pose[i].scale, a[i].scale, b[i].scale);
        }
        poseTransforms(joints, pose, allTransforms.subspan(step * joints.size(), joints.size()));
    }
}

void Walk::record(DrawContext& frame, double seconds, std::span<Rig* const> rigs) {
    const auto [beat, blend] = phase(seconds);
    const std::array<tensor::Argument, 3> inputs{keys[beat].view(), keys[(beat + 1) % 4].view(), blend};
    // All six meshes bind to the same Blender skeleton, each in its own mesh space.
    for (auto* rig : rigs) {
        const auto target = rig->poseAnimation().beginWrite(&frame);
        program.record(frame, inputs, std::array{tensor::TensorView(target.region, shape)});
        rig->record(frame, false);
    }
}

std::pair<unsigned, float> Walk::phase(double seconds) {
    const double cycle = std::fmod(seconds * 4.0 / 1.05, 4.0);
    const auto beat = static_cast<unsigned>(cycle);
    return {beat, static_cast<float>(cycle - beat)};
}

tensor::Program Walk::makeProgram(ResourceGroup& resources, const tensor::Shape& shape) {
    const auto a = tensor::input("poseA", shape), b = tensor::input("poseB", shape);
    const auto blend = tensor::parameter("blend");
    return tensor::compile(resources, std::array{a, b, blend}, std::array{a + blend * (b - a)});
}

}  // namespace cloth_demo
