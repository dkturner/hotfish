// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_SCENE_ANIMATION_HPP
#define INC_HOTFISH_SCENE_ANIMATION_HPP

#include <hotfish/scenegraph.hpp>
#include <glm/glm.hpp>

namespace hotfish::scene {

/// Source nodes in the same bind space that the skin's static matrices use.
struct SkinAnimationBinding {
    struct Armature {
        std::vector<const Transform*> path;
        glm::mat4 armatureToBindMesh;
    };

    std::vector<const Transform*> joints;
    std::vector<std::vector<const Transform*>> parents;
    std::vector<const Transform*> mesh;
    std::optional<Armature> armature;
};

struct AnimationSample {
    glm::mat4 matrix{1};
    std::optional<JointPose> pose;
    std::vector<float> weights;
};

using AnimationSamples = std::unordered_map<const SceneNode*, AnimationSample>;

struct AnimationTrack {
    const SceneNode* target;
    std::function<AnimationSample(double)> sample;
};

struct AnimationImport {
    static void add(Scene& scene, const SceneNode& root, std::string name, double duration,
                    std::vector<AnimationTrack> tracks);
};

AnimationSample samplePose(const JointPose& pose);

void applyAnimatedRig(Rig& rig, DrawContext& frame, std::span<const JointPose> pose,
                      std::span<const Skin::Matrix> parentTransforms, const Skin::Matrix& sceneToMesh,
                      const std::optional<glm::mat4>& inverseBindCorrection);

} // namespace hotfish::scene

#endif
