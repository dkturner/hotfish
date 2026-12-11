// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/kinematics.hpp>
#include <hotfish/linalg.hpp>
#include <hotfish/rig_solver.hpp>
#include <hotfish/tensor.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numbers>
#include <vector>

#include "ut.hpp"

using namespace hotfish;
using namespace hotfish::scene;
using linalg::Mat4f;
using linalg::Vec3f;
using linalg::Vec4f;

namespace {

using namespace boost::ut;
using Space = Skin::CopyRotation::Space;
using Mix = Skin::CopyRotation::Mix;
using Order = std::array<uint8_t, 3>;

constexpr float pi = std::numbers::pi_v<float>;

Vec4f rotation(const JointPose& pose) {
    return {pose.rotation[0], pose.rotation[1], pose.rotation[2], pose.rotation[3]};
}

std::array<float, 4> array(const Vec4f& q) { return {q.x, q.y, q.z, q.w}; }

// The rotation by the angles, indexed by axis, about the axes in order.
Vec4f euler(const Order& order, const std::array<float, 3>& angles) {
    auto about = [&](uint8_t axis) {
        return linalg::quaternion(Vec3f(axis == 0, axis == 1, axis == 2), angles[axis]);
    };
    return about(order[2]) * about(order[1]) * about(order[0]);
}

// Whether two unit quaternions give the same rotation.
bool sameRotation(const Vec4f& a, const Vec4f& b, float tolerance = 1e-5f) {
    return std::abs(dot(a, b)) >= 1 - tolerance;
}

Mat4f matrix(const Skin::Matrix& m) {
    return {m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15]};
}

Skin::Matrix transform(const Mat4f& m) {
    Skin::Matrix result;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
            result[4 * j + i] = m(j, i);
    return result;
}

// Posed joint frames in asset scene coordinates. Parents must precede their children.
std::vector<Mat4f> frames(const Skin& skin, std::span<const JointPose> pose) {
    std::vector<Mat4f> result;
    for (size_t j = 0; j < pose.size(); ++j) {
        auto local = linalg::rotationFromQuaternion(rotation(pose[j]));
        for (int axis = 0; axis < 3; ++axis)
            local[axis] *= pose[j].scale[axis];
        local[3] = Vec4f(pose[j].translation[0], pose[j].translation[1], pose[j].translation[2], 1);
        auto frame = matrix(skin.joints[j].parentTransform) * local;
        const auto parent = skin.joints[j].parent;
        result.push_back(parent >= 0 ? result[parent] * frame : frame);
    }
    return result;
}

Vec3f position(const Mat4f& frame, const Vec3f& point) {
    const auto p = frame * Vec4f(point, 1);
    return {p.x, p.y, p.z};
}

Skin::Joint joint(std::string name, int32_t parent, std::array<float, 3> translation = {},
                  Vec4f rest = {0, 0, 0, 1}) {
    Skin::Joint result;
    result.name = std::move(name);
    result.parent = parent;
    result.restPose.translation = translation;
    result.restPose.rotation = array(rest);
    return result;
}

std::vector<JointPose> restPose(const Skin& skin) {
    std::vector<JointPose> pose;
    for (const auto& j : skin.joints)
        pose.push_back(j.restPose);
    return pose;
}

// A root, a joint that copies, and its target, both with rest rotations.
struct CopyFixture {
    Skin skin;
    std::vector<JointPose> pose;
    Vec4f ownerRest = euler({0, 1, 2}, {0.3f, -0.1f, 0.2f}), targetRest = euler({0, 1, 2}, {-0.2f, 0.4f, 0.1f});

    CopyFixture() {
        skin.joints = {joint("root", -1), joint("owner", 0, {1, 0, 0}, ownerRest),
                       joint("target", 0, {-1, 0, 0}, targetRest)};
        pose = restPose(skin);
    }
    // Pose a joint by a rotation relative to its rest pose.
    void turn(uint32_t j, const Vec4f& relative) {
        pose[j].rotation = array(rotation(skin.joints[j].restPose) * relative);
    }
    // The owner's solved rotation relative to its rest pose.
    Vec4f copy(const Skin::CopyRotation& constraint) {
        skin.constraints = {constraint};
        const auto solved = skin.applyConstraints(pose);
        return conj(ownerRest) * rotation(solved[1]);
    }
};

Skin::CopyRotation localCopy() {
    Skin::CopyRotation copy;
    copy.joint = 1;
    copy.target = 2;
    copy.ownerSpace = Space::local;
    copy.targetSpace = Space::local;
    return copy;
}

// Three joints in a line along y from the origin, whose last bone's tail reaches for a separate target.
struct ChainFixture {
    Skin skin;
    std::vector<JointPose> pose;

    explicit ChainFixture(std::array<float, 3> goal) {
        skin.joints = {joint("base", -1), joint("middle", 0, {0, 1, 0}), joint("end", 1, {0, 1, 0}),
                       joint("target", -1, goal)};
        Skin::InverseKinematics ik;
        ik.root = 0;
        ik.goals = {{.joint = 2, .effector = {0, 1, 0}, .target = 3}};
        skin.constraints = {ik};
        pose = restPose(skin);
    }
    std::vector<JointPose> solve() const { return skin.applyConstraints(pose); }
    Vec3f effector(std::span<const JointPose> solved) const {
        return position(frames(skin, solved)[2], {0, 1, 0});
    }
    Vec3f goal() const {
        const auto& t = skin.joints[3].restPose.translation;
        return {t[0], t[1], t[2]};
    }
};

void testCopyRotation() {
    "copy rotation replaces local angles"_test = [] {
        CopyFixture f;
        const auto target = euler({0, 1, 2}, {0.4f, -0.5f, 0.6f});
        f.turn(1, euler({0, 1, 2}, {0.1f, 0.2f, 0.3f}));
        f.turn(2, target);
        expect(sameRotation(f.copy(localCopy()), target));
    };

    "copy rotation copies chosen axes and inverts them"_test = [] {
        CopyFixture f;
        f.turn(1, euler({0, 1, 2}, {0.1f, 0.2f, 0.3f}));
        f.turn(2, euler({0, 1, 2}, {0.4f, -0.5f, 0.6f}));
        auto copy = localCopy();
        copy.axes = {false, false, true};
        copy.invert = {false, false, true};
        expect(sameRotation(f.copy(copy), euler({0, 1, 2}, {0.1f, 0.2f, -0.6f})));
        copy.axes = {true, false, false};
        copy.invert = {};
        expect(sameRotation(f.copy(copy), euler({0, 1, 2}, {0.4f, 0.2f, 0.3f})));
    };

    "copy rotation adds angles"_test = [] {
        CopyFixture f;
        f.turn(1, euler({0, 1, 2}, {0.1f, 0.2f, 0.3f}));
        f.turn(2, euler({0, 1, 2}, {0.4f, -0.5f, 0.6f}));
        auto copy = localCopy();
        copy.mix = Mix::add;
        expect(sameRotation(f.copy(copy), euler({0, 1, 2}, {0.5f, -0.3f, 0.9f})));
    };

    "copy rotation applies before or after the joint's own"_test = [] {
        CopyFixture f;
        const auto own = euler({0, 1, 2}, {0.1f, 0.2f, 0.3f}), target = euler({0, 1, 2}, {0.4f, -0.5f, 0.6f});
        f.turn(1, own);
        f.turn(2, target);
        auto copy = localCopy();
        copy.mix = Mix::before;
        expect(sameRotation(f.copy(copy), target * own));
        copy.mix = Mix::after;
        expect(sameRotation(f.copy(copy), own * target));
    };

    "copy rotation blends by influence"_test = [] {
        CopyFixture f;
        f.turn(1, euler({0, 1, 2}, {0, 0, 0.2f}));
        f.turn(2, euler({0, 1, 2}, {0, 0, 1.f}));
        auto copy = localCopy();
        copy.influence = 0.5f;
        expect(sameRotation(f.copy(copy), euler({0, 1, 2}, {0, 0, 0.6f})));
        copy.influence = 0;
        expect(sameRotation(f.copy(copy), euler({0, 1, 2}, {0, 0, 0.2f})));
    };

    "copy rotation in world space matches the target's frame"_test = [] {
        CopyFixture f;
        f.skin.joints[0].restPose.rotation = array(euler({0, 1, 2}, {0.5f, 0.1f, -0.7f}));
        f.skin.joints[2].parentTransform = transform(linalg::rotationFromQuaternion(euler({2, 0, 1}, {0.2f, 0.9f, -0.3f})));
        f.pose = restPose(f.skin);
        f.turn(1, euler({1, 2, 0}, {0.3f, 0.2f, -0.4f}));
        f.turn(2, euler({0, 1, 2}, {1.1f, -0.6f, 0.4f}));
        Skin::CopyRotation copy;
        copy.joint = 1;
        copy.target = 2;
        f.skin.constraints = {copy};
        const auto solved = f.skin.applyConstraints(f.pose);
        const auto world = frames(f.skin, solved);
        float error = 0;
        for (int axis = 0; axis < 3; ++axis)
            error = std::max(error, (world[1][axis] - world[2][axis]).norm());
        expect(error < 1e-5f) << "largest axis difference" << error;
    };

    "copy rotation round trips every rotation order"_test = [] {
        const std::array<Order, 6> orders{Order{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        const std::array<std::array<float, 3>, 5> angles{{{0.4f, -0.5f, 0.6f},
                                                         {2.5f, 1.2f, -2.9f},
                                                         {-0.3f, pi / 2, 0.7f},
                                                         {0.8f, -pi / 2, -0.2f},
                                                         {3.f, 0.1f, 3.f}}};
        for (const auto& order : orders) {
            for (const auto& a : angles) {
                CopyFixture f;
                // Each angle names the axis it turns about, so put the middle angle on the middle axis.
                std::array<float, 3> byAxis{};
                for (int k = 0; k < 3; ++k)
                    byAxis[order[k]] = a[k];
                const auto target = euler(order, byAxis);
                f.turn(1, euler({0, 1, 2}, {0.1f, 0.2f, 0.3f}));
                f.turn(2, target);
                auto copy = localCopy();
                copy.order = order;
                expect(sameRotation(f.copy(copy), target, 1e-4f))
                    << "order" << int(order[0]) << int(order[1]) << int(order[2]) << "angles" << a[0] << a[1] << a[2];
            }
        }
    };
}

void testInverseKinematics() {
    "inverse kinematics reaches a goal"_test = [] {
        ChainFixture f({1.2f, 1.0f, 0.3f});
        const auto solved = f.solve();
        expect((f.effector(solved) - f.goal()).norm() < 1e-4f) << "miss" << (f.effector(solved) - f.goal()).norm();
        // The bones keep their lengths.
        const auto world = frames(f.skin, solved);
        expect(std::abs((world[2][3] - world[1][3]).norm() - 1) < 1e-5f);
    };

    "inverse kinematics stretches toward an unreachable goal"_test = [] {
        ChainFixture f({5, 0, 0});
        const auto effector = f.effector(f.solve());
        expect(std::abs(effector.norm() - 3) < 1e-3f) << "reach" << effector.norm();
        expect(effector.normalized().x > 0.999f) << "direction" << effector.x << effector.y << effector.z;
    };

    "inverse kinematics turns only free axes"_test = [] {
        ChainFixture f({1.2f, 1.0f, 0.f});
        for (uint32_t j = 0; j < 3; ++j)
            f.skin.joints[j].ik.stiffness = {1, 1, 0};
        const auto solved = f.solve();
        expect((f.effector(solved) - f.goal()).norm() < 1e-4f);
        for (uint32_t j = 0; j < 3; ++j)
            expect(std::abs(solved[j].rotation[0]) < 1e-6f && std::abs(solved[j].rotation[1]) < 1e-6f);
    };

    "inverse kinematics respects rotation limits"_test = [] {
        ChainFixture f({-1.0f, 0.5f, 0.f});
        for (uint32_t j = 0; j < 3; ++j)
            f.skin.joints[j].ik.stiffness = {1, 1, 0};
        f.skin.joints[1].ik.minimum[2] = -0.2f;
        f.skin.joints[1].ik.maximum[2] = 0.2f;
        const auto solved = f.solve();
        const auto q = rotation(solved[1]);
        const float angle = 2 * std::atan2(q.z, q.w);
        expect(std::abs(angle) <= 0.2f + 1e-5f) << "angle" << angle;
    };

    "inverse kinematics leaves a reached goal alone"_test = [] {
        ChainFixture f({0, 3, 0});
        const auto solved = f.solve();
        for (uint32_t j = 0; j < 3; ++j)
            expect(sameRotation(rotation(solved[j]), {0, 0, 0, 1}, 1e-9f));
    };
}

void testValidation() {
    "malformed or cyclic constraints throw"_test = [] {
        CopyFixture f;
        auto copy = localCopy();
        copy.target = 7;
        f.skin.constraints = {copy};
        expect(throws<std::invalid_argument>([&] { f.skin.applyConstraints(f.pose); }));
        copy = localCopy();
        copy.order = {0, 0, 1};
        f.skin.constraints = {copy};
        expect(throws<std::invalid_argument>([&] { f.skin.applyConstraints(f.pose); }));
        auto back = localCopy();
        std::swap(back.joint, back.target);
        f.skin.constraints = {localCopy(), back};
        expect(throws<std::invalid_argument>([&] { f.skin.applyConstraints(f.pose); }));

        ChainFixture chain({1, 1, 0});
        auto& ik = std::get<Skin::InverseKinematics>(chain.skin.constraints[0]);
        ik.root = 3;
        expect(throws<std::invalid_argument>([&] { chain.solve(); }));
        ik.root = 0;
        ik.goals[0].target = 1;
        expect(throws<std::invalid_argument>([&] { chain.solve(); }));
        ik.goals.clear();
        expect(throws<std::invalid_argument>([&] { chain.solve(); }));
    };

    "constraints move only the joints that respond to an animated pose"_test = [] {
        CopyFixture f;
        f.skin.joints.push_back(joint("other", 0, {0, 0, 1}));
        f.skin.joints.push_back(joint("still", -1));
        auto copy = localCopy();
        auto quiet = localCopy();
        quiet.joint = 3;
        quiet.target = 4;
        f.skin.constraints = {copy, quiet};
        Skin::Pose pose{"pose", 0, restPose(f.skin), std::vector<bool>(5, false)};
        pose.joints[2].rotation = array(f.targetRest * euler({0, 1, 2}, {0, 0.5f, 0}));
        pose.animated[2] = true;
        const auto result = f.skin.applyConstraints(pose);
        expect(result.animated == std::vector<bool>{false, true, true, false, false});
        expect(sameRotation(conj(f.ownerRest) * rotation(result.joints[1]), euler({0, 1, 2}, {0, 0.5f, 0})));
        expect(result.joints[3].rotation == pose.joints[3].rotation);
    };
}

// A skin whose second solve and last copy depend on the first solve, so that it evaluates in two loops.
Skin twoPhaseSkin() {
    Skin skin;
    skin.joints = {joint("pelvis", -1),
                   joint("upper", 0, {0, 1, 0}),
                   joint("lower", 1, {0, 1, 0}, euler({0, 1, 2}, {0, 0, 0.3f})),
                   joint("target", -1, {1.2f, 1.f, 0.3f}),
                   joint("follower", 0, {1, 0, 0}),
                   joint("hand", 4, {0, 1, 0}),
                   joint("grip", -1, {1.5f, 1.2f, -0.4f}),
                   joint("echo", 0, {-1, 0, 0}, euler({0, 1, 2}, {0.2f, 0, 0}))};
    skin.joints[4].parentTransform = transform(linalg::rotationFromQuaternion(euler({0, 1, 2}, {0, 0.4f, 0})));
    skin.joints[1].ik.minimum = {-1, -0.5f, -1};
    skin.joints[1].ik.maximum = {1, 0.5f, 1};
    skin.joints[2].ik.stiffness = {0.5f, 1, 0};
    Skin::InverseKinematics arm;
    arm.root = 1;
    arm.goals = {{.joint = 2, .effector = {0, 1, 0}, .target = 3}};
    arm.iterations = 32;
    Skin::InverseKinematics hand;
    hand.root = 5;
    hand.goals = {{.joint = 5, .effector = {0, 1, 0}, .target = 6, .point = {0, 0.1f, 0}}};
    hand.iterations = 32;
    Skin::CopyRotation follow;
    follow.joint = 4;
    follow.target = 2;
    follow.order = {2, 0, 1};
    Skin::CopyRotation echo;
    echo.joint = 7;
    echo.target = 5;
    echo.ownerSpace = Space::local;
    echo.targetSpace = Space::local;
    echo.mix = Mix::add;
    echo.influence = 0.5f;
    skin.constraints = {arm, hand, follow, echo};
    return skin;
}

void testGpu(Device& device) {
    "the GPU solver matches the CPU"_test = [&] {
        const auto skin = twoPhaseSkin();
        const kinematics::Plan plan(skin);
        expect(plan.phases() == 2_u);

        constexpr uint32_t batch = 5;
        const auto joints = uint32_t(skin.joints.size());
        std::vector<std::vector<JointPose>> poses;
        std::vector<float> packed;
        for (uint32_t b = 0; b < batch; ++b) {
            auto& pose = poses.emplace_back(restPose(skin));
            pose[0].rotation = array(euler({0, 1, 2}, {0.1f * float(b), -0.2f, 0.15f * float(b)}));
            pose[3].translation = {1.2f - 0.3f * float(b), 1.f + 0.1f * float(b), 0.3f};
            pose[6].translation[2] = -0.4f + 0.2f * float(b);
            for (const auto& j : pose) {
                packed.insert(packed.end(), j.translation.begin(), j.translation.end());
                packed.insert(packed.end(), j.rotation.begin(), j.rotation.end());
                packed.insert(packed.end(), j.scale.begin(), j.scale.end());
            }
        }
        const GpuRigSolver solver(device, skin, batch, 32);
        expect(solver.batch() == batch);
        expect(solver.loops() == 2u);
        tensor::Tensor input(device, {batch, joints, 10}, BufferUsageFlag::Shared);
        tensor::Tensor output(device, {batch, joints, 10}, BufferUsageFlag::Shared);
        auto region = input.view().region();
        region.buffer->setData(region.byteOffset, reinterpret_cast<const char*>(packed.data()),
                               packed.size() * sizeof(float));
        solver.run(device, input.view(), output.view());
        std::vector<float> result(packed.size());
        region = output.view().region();
        region.buffer->getData(region.byteOffset, reinterpret_cast<char*>(result.data()), region.byteSize);

        float worst = 0;
        for (uint32_t b = 0; b < batch; ++b) {
            const auto expected = skin.applyConstraints(poses[b]);
            for (uint32_t j = 0; j < joints; ++j) {
                const float* gpu = &result[(b * joints + j) * 10];
                const Vec4f q(gpu[3], gpu[4], gpu[5], gpu[6]);
                worst = std::max(worst, 1 - std::abs(dot(q, rotation(expected[j]))));
                for (int k = 0; k < 3; ++k) {
                    expect(gpu[k] == expected[j].translation[k]);
                    expect(gpu[7 + k] == expected[j].scale[k]);
                }
            }
        }
        expect(worst < 1e-5f) << "largest rotation mismatch" << worst;

        // The solved poses differ from the input, so the comparison is not vacuous.
        expect(!sameRotation(rotation(skin.applyConstraints(poses[0])[4]), rotation(poses[0][4])));
    };
}

} // namespace

int main(int argc, char** argv) {
    // Compare without the test library's operators, which do not short-circuit.
    const bool vulkan = argc == 2 ? std::strcmp(argv[1], "--vulkan") == 0 : false;
    if (argc > 2 || (argc == 2 && !vulkan)) {
        std::cerr << "Usage: " << argv[0] << " [--vulkan]\n";
        return 2;
    }
    if (!vulkan) {
        testCopyRotation();
        testInverseKinematics();
        testValidation();
        return 0;
    }
    std::unique_ptr<Device> device;
    try {
        device = Device::create(true);
    } catch (const feature_not_available& error) {
        std::cerr << error.what() << '\n';
        return 77;
    }
    testGpu(*device);
}
