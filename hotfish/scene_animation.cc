// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "rendergraph.hpp"

#include <unordered_set>

namespace hotfish::scene {

struct AnimationClip::Data {
    std::weak_ptr<const SceneRevision> scene;
    const SceneNode* root;
    std::string name;
    double duration;
    std::vector<AnimationTrack> tracks;
};

const std::string& AnimationClip::name() const { return data->name; }
double AnimationClip::duration() const { return data->duration; }

std::span<const std::shared_ptr<AnimationClip>> AnimationLibrary::clips() const { return imported; }

std::shared_ptr<AnimationClip> AnimationLibrary::find(std::string_view name, const SceneNode* root) const {
    std::shared_ptr<AnimationClip> result;
    for (const auto& clip : imported) {
        if (clip->name() != name || (root && clip->data->root != root))
            continue;
        if (result)
            throw std::invalid_argument("ambiguous animation name '" + std::string(name) + "'");
        result = clip;
    }
    if (!result)
        throw std::out_of_range("unknown animation '" + std::string(name) + "'");
    return result;
}

void AnimationImport::add(Scene& scene, const SceneNode& root, std::string name, double duration,
                          std::vector<AnimationTrack> tracks) {
    if (tracks.empty())
        return;
    if (!std::isfinite(duration) || duration < 0)
        throw std::invalid_argument("animation duration must be finite and nonnegative");
    auto clip = std::make_shared<AnimationClip::Data>(AnimationClip::Data{
        scene.m_revision, &root, std::move(name), duration, std::move(tracks)});
    scene.animations.imported.push_back(std::shared_ptr<AnimationClip>(new AnimationClip(std::move(clip))));
}

AnimationSample samplePose(const JointPose& pose) {
    const auto& q = pose.rotation;
    const auto rotation = glm::mat4_cast(glm::quat(q[3], q[0], q[1], q[2]));
    return {glm::translate(glm::mat4(1), glm::make_vec3(pose.translation.data())) *
                rotation * glm::scale(glm::mat4(1), glm::make_vec3(pose.scale.data())), pose};
}

namespace {

template <typename Targets>
bool animatesPath(std::span<const Transform* const> path, const Targets& targets) {
    return std::ranges::any_of(path, [&](auto* node) { return targets.contains(node); });
}

glm::mat4 samplePath(std::span<const Transform* const> path, const AnimationSamples& samples) {
    glm::mat4 matrix(1);
    for (auto* node : path) {
        const auto sample = samples.find(node);
        matrix *= sample == samples.end() ? node->get<glm::mat4>() : sample->second.matrix;
    }
    return matrix;
}

Skin::Matrix matrixArray(const glm::mat4& matrix) {
    Skin::Matrix result;
    std::copy_n(glm::value_ptr(matrix), result.size(), result.begin());
    return result;
}

glm::mat4 inverseTransform(const glm::mat4& matrix) {
    const auto determinant = glm::determinant(matrix);
    if (!std::isfinite(determinant) || determinant == 0)
        throw std::invalid_argument("animated skin transform is singular");
    return glm::inverse(matrix);
}

struct SampledRig {
    Rig* rig;
    std::vector<JointPose> pose;
    std::vector<Skin::Matrix> parents;
    Skin::Matrix sceneToMesh;
    std::optional<glm::mat4> inverseBindCorrection;

    SampledRig(Rig& target, const AnimationSamples& samples)
        : rig(&target), sceneToMesh(target.skin().sceneToMesh) {
        const auto& skin = target.skin();
        const auto& binding = *skin.animationBinding;
        pose.reserve(skin.joints.size());
        parents.reserve(skin.joints.size());
        for (size_t i = 0; i < skin.joints.size(); ++i) {
            const auto& joint = skin.joints[i];
            const auto sample = samples.find(binding.joints[i]);
            pose.push_back(sample != samples.end() && sample->second.pose ? *sample->second.pose : joint.restPose);
            const auto& path = binding.parents[i];
            parents.push_back(animatesPath(path, samples) ? matrixArray(samplePath(path, samples)) : joint.parentTransform);
        }
        const bool meshAnimated = animatesPath(binding.mesh, samples);
        const bool armatureAnimated = binding.armature && animatesPath(binding.armature->path, samples);
        if (meshAnimated || armatureAnimated) {
            const auto meshToScene = samplePath(binding.mesh, samples);
            if (meshAnimated)
                sceneToMesh = matrixArray(inverseTransform(meshToScene));
            // The Blender Armature modifier deforms the current mesh in armature space.
            if (const auto& armature = binding.armature)
                inverseBindCorrection = armature->armatureToBindMesh *
                                        inverseTransform(samplePath(armature->path, samples)) * meshToScene;
        }
        if (!skin.constraints.empty()) {
            auto constrained = skin;
            for (size_t i = 0; i < parents.size(); ++i)
                constrained.joints[i].parentTransform = parents[i];
            pose = constrained.applyConstraints(std::span<const JointPose>(pose));
        }
    }
};

} // namespace

linalg::Mat4f ImportedCamera::view(const AnimationClip* clip, double time) const {
    if (!std::isfinite(time)) throw std::invalid_argument("non-finite camera time");
    AnimationSamples samples;
    if (clip)
        for (const auto& track : clip->data->tracks)
            if (std::ranges::find(path, track.target) != path.end())
                samples.emplace(track.target, track.sample(time));
    // Node transforms are Z-up. The camera's optical axes are still glTF -Z and +Y.
    const auto world = samplePath(path, samples);
    const glm::vec3 eye(world[3]), forward(world[1]), up(world[2]);
    if (!(glm::length(glm::cross(forward, up)) > 0))
        throw std::invalid_argument("singular camera transform");
    const auto view = glm::lookAt(eye, eye + forward, up);
    return helpers::cons<linalg::Mat4f>(view);
}

struct AnimationPlayer::Impl {
    struct Target {
        DrawableImpl* drawable;
        bool transforms;
    };
    std::weak_ptr<RenderResources> resources;
    std::shared_ptr<const AnimationClip::Data> clip;
    std::vector<Target> drawables;
    std::vector<Rig*> rigs;
    struct MorphBinding {
        const Apply* scope;
        Morph* morph;
        bool recordsWithRig;
    };
    std::vector<MorphBinding> morphs;
    std::shared_ptr<const AnimationSamples> samples;
    double time = 0;
};

AnimationPlayer::AnimationPlayer(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
AnimationPlayer::~AnimationPlayer() = default;

void AnimationPlayer::seek(double timeSeconds) {
    if (!std::isfinite(timeSeconds))
        throw std::invalid_argument("animation time must be finite");
    const auto time = std::clamp(timeSeconds, 0.0, impl->clip->duration);
    if (impl->samples && impl->time == time)
        return;
    auto samples = std::make_shared<AnimationSamples>();
    samples->reserve(impl->clip->tracks.size());
    for (const auto& track : impl->clip->tracks)
        samples->emplace(track.target, track.sample(time));
    impl->samples = std::move(samples);
    impl->time = time;
}

double AnimationPlayer::time() const { return impl->time; }

void AnimationPlayer::apply(DrawContext& frame, std::optional<double> timeSeconds) {
    auto resources = impl->resources.lock();
    if (!resources || !resources->sceneRevision->alive)
        throw std::logic_error("the animation's scene or render graph has been released");
    if (frame.ownerDevice() != resources->rg->ownerDevice())
        throw std::invalid_argument("animation frame belongs to another device");
    if (!frame.isActive())
        throw std::logic_error("applying an animation requires an active frame");
    for (const auto& target : impl->drawables) {
        if (target.drawable->lastDraw == frame.timestamp())
            throw std::logic_error("apply an animation before drawing its targets");
        if (target.transforms && target.drawable->lightCount &&
            resources->lightFrameTimes.at(frame.frameSlot()) == frame.timestamp())
            throw std::logic_error("apply animated light transforms before drawing in the render graph");
    }
    if (timeSeconds)
        seek(*timeSeconds);

    std::vector<SampledRig> poses;
    poses.reserve(impl->rigs.size());
    for (auto* rig : impl->rigs)
        poses.emplace_back(*rig, *impl->samples);
    for (const auto& target : impl->drawables)
        resources->sync(*target.drawable);

    for (const auto& target : impl->drawables) {
        auto& drawable = *target.drawable;
        auto animation = target.transforms ? impl->samples : nullptr;
        if (drawable.animation != animation) {
            auto previous = std::exchange(drawable.animation, std::move(animation));
            try {
                resources->refresh(drawable);
            } catch (...) {
                drawable.animation = std::move(previous);
                throw;
            }
            drawable.revision = resources->sceneRevision->value;
        }
    }
    for (const auto& binding : impl->morphs) {
        binding.morph->setWeights(impl->samples->at(binding.scope).weights);
        if (!binding.recordsWithRig) binding.morph->record(frame);
    }
    for (const auto& pose : poses)
        applyAnimatedRig(*pose.rig, frame, pose.pose, pose.parents, pose.sceneToMesh, pose.inverseBindCorrection);
}

std::unique_ptr<AnimationPlayer> RenderGraph::bindAnimation(const AnimationClip& clip,
                                                           std::span<Drawable* const> drawables) {
    auto resources = pImpl->resources;
    if (clip.data->scene.lock() != resources->sceneRevision || !resources->sceneRevision->alive)
        throw std::invalid_argument("animation clip belongs to another scene");

    auto playback = std::make_unique<AnimationPlayer::Impl>();
    playback->resources = resources;
    playback->clip = clip.data;
    std::unordered_set<const SceneNode*> targets;
    for (const auto& track : clip.data->tracks)
        targets.insert(track.target);

    std::unordered_set<DrawableImpl*> seen;
    auto bind = [&](Drawable* drawable) {
        auto* instance = dynamic_cast<DrawableImpl*>(drawable);
        if (!instance || instance->rr != resources.get())
            throw std::invalid_argument("animation drawable belongs to another render graph");
        if (!seen.insert(instance).second)
            return;
        resources->sync(*instance);
        const bool transforms = std::ranges::any_of(instance->dependencies, [&](auto* node) {
            return dynamic_cast<const Transform*>(node) && targets.contains(node);
        });
        const auto first = playback->rigs.size();
        const auto firstMorph = playback->morphs.size();
        for (const auto& use : instance->rigs) {
            auto* rig = resources->rigStore.at(use.rig).get();
            const auto* binding = use.skin ? use.skin->animationBinding.get() : nullptr;
            bool animatedPose = binding && (animatesPath(binding->joints, targets) || animatesPath(binding->mesh, targets) ||
                std::ranges::any_of(binding->parents, [&](const auto& path) { return animatesPath(path, targets); }));
            if (animatedPose)
                playback->rigs.push_back(rig);
            if (use.morph && targets.contains(use.scope))
                playback->morphs.push_back({use.scope, dynamic_cast<Morph*>(rig), animatedPose});
        }
        if (transforms || first != playback->rigs.size() || firstMorph != playback->morphs.size())
            playback->drawables.push_back({instance, transforms});
    };
    if (drawables.empty()) {
        for (auto& drawable : resources->drawableStore)
            bind(drawable.get());
    } else {
        for (auto* drawable : drawables)
            bind(drawable);
    }
    if (playback->drawables.empty())
        throw std::invalid_argument("animation clip has no targets in the selected drawables");

    auto result = std::unique_ptr<AnimationPlayer>(new AnimationPlayer(std::move(playback)));
    result->seek(0);
    return result;
}

} // namespace hotfish::scene
