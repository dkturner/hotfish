// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/kinematics.hpp>

#include <algorithm>
#include <numeric>
#include <queue>

namespace hotfish::scene {

namespace kinematics {

namespace {

using linalg::Mat4f;
using linalg::Vec3f;
using linalg::Vec4f;

// The rotation of a transform's linear part, orthonormalized with its y axis kept, as bones point along y.
Vec4f rotationOf(const Skin::Matrix& m) {
    auto column = [&](size_t c) { return Vec3f{m[4 * c], m[4 * c + 1], m[4 * c + 2]}; };
    const auto y = column(1).normalized();
    auto x = column(0);
    x = (x - dot(x, y) * y).normalized();
    const auto z = cross(x, y);
    // Convert the orthonormal basis to a quaternion, choosing the best conditioned formula.
    const float trace = x.x + y.y + z.z;
    Vec4f q;
    if (trace > 0) {
        const float s = 2 * std::sqrt(trace + 1);
        q = {(y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, s / 4};
    } else if (x.x > y.y && x.x > z.z) {
        const float s = 2 * std::sqrt(1 + x.x - y.y - z.z);
        q = {s / 4, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s};
    } else if (y.y > z.z) {
        const float s = 2 * std::sqrt(1 + y.y - x.x - z.z);
        q = {(y.x + x.y) / s, s / 4, (z.y + y.z) / s, (z.x - x.z) / s};
    } else {
        const float s = 2 * std::sqrt(1 + z.z - x.x - y.y);
        q = {(z.x + x.z) / s, (z.y + y.z) / s, s / 4, (x.y - y.x) / s};
    }
    return q.normalized();
}

Mat4f frameOf(const Skin::Matrix& m) {
    return {m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15]};
}

Mat4f localFrame(const JointPose& pose) {
    const auto local = lift<float>(pose);
    const auto r = normalizeRotation(local.rotation);
    auto axis = [&](uint8_t a) { return Vec4f(local.scale[a] * qrot(r, Vec3<float>(a == 0, a == 1, a == 2)), 0); };
    return {axis(0), axis(1), axis(2), Vec4f(local.translation, 1)};
}

} // namespace

Plan::Plan(const Skin& skin) : source(&skin) {
    const auto& joints = skin.joints;
    const auto n = static_cast<uint32_t>(joints.size());
    std::vector<uint32_t> depth(n);
    descendants.assign(n, {});
    for (uint32_t j = 0; j < n; ++j) {
        uint32_t steps = 0;
        for (auto parent = joints[j].parent; parent != -1; parent = joints[parent].parent)
            if (parent < 0 || uint32_t(parent) >= n || ++steps > n)
                throw std::invalid_argument("invalid or cyclic skin joint hierarchy");
        depth[j] = steps;
        if (joints[j].parent >= 0)
            descendants[joints[j].parent].push_back(j);
    }
    // Rank joints parents first, then by index.
    std::vector<uint32_t> byDepth(n), rank(n);
    std::iota(byDepth.begin(), byDepth.end(), 0u);
    std::ranges::stable_sort(byDepth, {}, [&](uint32_t j) { return depth[j]; });
    for (uint32_t r = 0; r < n; ++r)
        rank[byDepth[r]] = r;
    for (const auto& joint : joints) {
        identityParents.push_back(joint.parentTransform == Skin::identity);
        parentRotations.push_back(identityParents.back() ? identityRotation<float>() : rotationOf(joint.parentTransform));
    }
    auto ancestorOrSelf = [&](uint32_t ancestor, uint32_t joint) {
        for (auto j = int32_t(joint); j != -1; j = joints[j].parent)
            if (uint32_t(j) == ancestor)
                return true;
        return false;
    };

    // Rest frames, to measure chains.
    std::vector<Mat4f> rest(n);
    for (const auto j : byDepth) {
        auto frame = localFrame(joints[j].restPose);
        if (!identityParents[j])
            frame = frameOf(joints[j].parentTransform) * frame;
        rest[j] = joints[j].parent >= 0 ? rest[joints[j].parent] * frame : frame;
    }

    const auto count = static_cast<uint32_t>(skin.constraints.size());
    solves.resize(count);
    written.resize(count);
    localReads.resize(count);
    frameReads.resize(count);
    auto check = [&](uint32_t joint) {
        if (joint >= n)
            throw std::invalid_argument("a skin constraint names a joint that does not exist");
    };
    for (uint32_t c = 0; c < count; ++c) {
        if (const auto* copy = std::get_if<Skin::CopyRotation>(&skin.constraints[c])) {
            check(copy->joint);
            check(copy->target);
            auto order = copy->order;
            std::ranges::sort(order);
            if (order != std::array<uint8_t, 3>{0, 1, 2})
                throw std::invalid_argument("a rotation order must name each axis once");
            if (!std::isfinite(copy->influence))
                throw std::invalid_argument("a constraint's influence must be finite");
            written[c] = {copy->joint};
            using Space = Skin::CopyRotation::Space;
            (copy->ownerSpace == Space::local ? localReads[c] : frameReads[c]).push_back(copy->joint);
            (copy->targetSpace == Space::local ? localReads[c] : frameReads[c]).push_back(copy->target);
            continue;
        }
        const auto& ik = std::get<Skin::InverseKinematics>(skin.constraints[c]);
        check(ik.root);
        if (ik.goals.empty())
            throw std::invalid_argument("inverse kinematics needs at least one goal");
        auto& solve = solves[c].emplace();
        for (const auto& goal : ik.goals) {
            check(goal.joint);
            check(goal.target);
            if (!ancestorOrSelf(ik.root, goal.joint))
                throw std::invalid_argument("an inverse kinematics goal's joint must descend from the chain's root");
            if (!std::isfinite(goal.weight) || goal.weight < 0)
                throw std::invalid_argument("an inverse kinematics goal's weight must be finite and not negative");
            for (auto j = goal.joint;; j = uint32_t(joints[j].parent)) {
                if (std::ranges::find(solve.chain, j) == solve.chain.end())
                    solve.chain.push_back(j);
                if (j == ik.root)
                    break;
            }
        }
        std::ranges::sort(solve.chain, {}, [&](uint32_t j) { return rank[j]; });
        for (const auto& goal : ik.goals)
            for (const auto link : solve.chain)
                if (ancestorOrSelf(link, goal.target))
                    throw std::invalid_argument("an inverse kinematics target cannot move with its own chain");
        float reach = 0;
        for (const auto& goal : ik.goals) {
            solve.goalLinks.push_back(uint32_t(std::ranges::find(solve.chain, goal.joint) - solve.chain.begin()));
            float length = (rest[goal.joint] * Vec4f(lift<float>(goal.effector), 0)).norm();
            for (auto j = goal.joint; j != ik.root; j = uint32_t(joints[j].parent))
                length += (rest[j][3] - rest[joints[j].parent][3]).norm();
            solve.reaches.push_back(length);
            reach = std::max(reach, length);
        }
        if (!(reach > 0))
            reach = 1;
        solve.reach = reach;
        for (uint32_t link = 0; link < solve.chain.size(); ++link) {
            const auto& freedom = joints[solve.chain[link]].ik;
            auto& moves = solve.moves.emplace_back();
            for (const auto& goal : ik.goals)
                moves.push_back(ancestorOrSelf(solve.chain[link], goal.joint));
            for (uint8_t axis = 0; axis < 3; ++axis) {
                const float stiffness = std::clamp(freedom.stiffness[axis], 0.f, 1.f);
                if (stiffness < 1)
                    solve.axes.push_back({link, axis, 1 - stiffness});
            }
            // A joint is limited by finite limits, or by locked axes beside free ones, which hold their
            // part of the rotation at the rest pose.
            const auto finite = [](float value) { return std::isfinite(value); };
            const auto locked = std::ranges::count_if(freedom.stiffness, [](float s) { return s >= 1; });
            if (std::ranges::any_of(freedom.minimum, finite) || std::ranges::any_of(freedom.maximum, finite) ||
                (locked > 0 && locked < 3))
                solve.limited.push_back(link);
        }
        solve.tolerance = 1e-5f * reach;
        solve.damping = 1e-2f * reach;
        solve.maxStep = 0.25f * reach;
        written[c] = solve.chain;
        frameReads[c] = solve.chain;
        for (const auto& goal : ik.goals)
            frameReads[c].push_back(goal.target);
    }

    // Group the solves that share joints with each other, and the copies on their joints, into units that
    // evaluate together: first the copies on the chain joints, parents first, then the solves in list order.
    // Each joint with copies but no solve is a unit of its own.
    std::vector<uint32_t> group(count);
    std::iota(group.begin(), group.end(), 0u);
    auto find = [&](uint32_t c) {
        while (group[c] != c)
            c = group[c] = group[group[c]];
        return c;
    };
    std::vector<int64_t> chainOwner(n, -1);
    for (uint32_t c = 0; c < count; ++c) {
        if (!solves[c])
            continue;
        for (const auto j : solves[c]->chain) {
            if (chainOwner[j] >= 0)
                group[find(c)] = find(uint32_t(chainOwner[j]));
            else
                chainOwner[j] = c;
        }
    }
    struct Unit {
        std::vector<uint32_t> joints, copies, solves;
        uint32_t rank = std::numeric_limits<uint32_t>::max();
    };
    std::vector<Unit> units;
    std::vector<int64_t> unitOfGroup(count, -1), unitOfJoint(n, -1);
    for (uint32_t c = 0; c < count; ++c) {
        if (!solves[c])
            continue;
        auto& index = unitOfGroup[find(c)];
        if (index < 0) {
            index = int64_t(units.size());
            units.emplace_back();
        }
        auto& unit = units[index];
        unit.solves.push_back(c);
        for (const auto j : solves[c]->chain)
            if (unitOfJoint[j] < 0) {
                unitOfJoint[j] = index;
                unit.joints.push_back(j);
            }
    }
    for (uint32_t c = 0; c < count; ++c) {
        const auto* copy = std::get_if<Skin::CopyRotation>(&skin.constraints[c]);
        if (!copy)
            continue;
        auto& index = unitOfJoint[copy->joint];
        if (index < 0) {
            index = int64_t(units.size());
            units.emplace_back().joints.push_back(copy->joint);
        }
        units[index].copies.push_back(c);
    }
    for (auto& unit : units) {
        for (const auto j : unit.joints)
            unit.rank = std::min(unit.rank, rank[j]);
        std::ranges::stable_sort(unit.copies, {}, [&](uint32_t c) {
            return rank[std::get<Skin::CopyRotation>(skin.constraints[c]).joint];
        });
    }

    // A unit follows the units that write a joint its constraints read.
    std::vector<std::vector<uint32_t>> after(units.size());
    std::vector<uint32_t> waiting(units.size(), 0);
    for (uint32_t u = 0; u < units.size(); ++u) {
        std::vector<uint32_t> constraints = units[u].copies;
        constraints.insert(constraints.end(), units[u].solves.begin(), units[u].solves.end());
        for (uint32_t v = 0; v < units.size(); ++v) {
            if (u == v)
                continue;
            const bool depends = std::ranges::any_of(constraints, [&](uint32_t c) {
                return std::ranges::any_of(units[v].joints, [&](uint32_t j) { return reads(c, j); });
            });
            if (depends) {
                after[v].push_back(u);
                ++waiting[u];
            }
        }
    }
    using Ready = std::pair<uint32_t, uint32_t>;
    std::priority_queue<Ready, std::vector<Ready>, std::greater<>> ready;
    for (uint32_t u = 0; u < units.size(); ++u)
        if (!waiting[u])
            ready.push({units[u].rank, u});
    size_t visited = 0;
    while (!ready.empty()) {
        const auto u = ready.top().second;
        ready.pop();
        ++visited;
        for (const auto c : units[u].copies)
            order.push_back({c, 0, false});
        for (const auto c : units[u].solves)
            order.push_back({c, 0, true});
        for (const auto v : after[u])
            if (!--waiting[v])
                ready.push({units[v].rank, v});
    }
    if (visited != units.size())
        throw std::invalid_argument("skin constraints depend on each other in a cycle");

    // Phases: a solve loops after the copies and solves it depends on, and a copy follows the loops whose
    // solves it depends on. Dependencies include reading what an earlier step writes and writing what it reads.
    for (size_t b = 0; b < order.size(); ++b) {
        auto& step = order[b];
        step.phase = step.solve ? 1 : 0;
        for (size_t a = 0; a < b; ++a) {
            const auto& earlier = order[a];
            const bool conflict =
                std::ranges::any_of(written[earlier.constraint], [&](uint32_t j) { return reads(step.constraint, j); }) ||
                std::ranges::any_of(written[step.constraint], [&](uint32_t j) { return reads(earlier.constraint, j); });
            if (conflict)
                step.phase = std::max(step.phase, step.solve ? earlier.phase + 1 : earlier.phase);
        }
        if (step.solve)
            loops = std::max(loops, step.phase);
    }
}

bool Plan::reads(uint32_t constraint, uint32_t joint) const {
    if (std::ranges::find(localReads.at(constraint), joint) != localReads[constraint].end())
        return true;
    const auto& joints = source->joints;
    for (const auto x : frameReads[constraint])
        for (auto j = int32_t(x); j != -1; j = joints[j].parent)
            if (uint32_t(j) == joint)
                return true;
    return false;
}

} // namespace kinematics

std::vector<JointPose> Skin::applyConstraints(std::span<const JointPose> pose) const {
    if (pose.size() != joints.size())
        throw std::invalid_argument("a pose needs one local pose per joint");
    std::vector<JointPose> result(pose.begin(), pose.end());
    if (constraints.empty())
        return result;
    const kinematics::Plan plan(*this);
    std::vector<kinematics::LocalPose<float>> locals;
    for (const auto& joint : pose)
        locals.push_back(kinematics::lift<float>(joint));
    kinematics::Evaluator<float> evaluator(plan, std::move(locals));
    for (const auto& step : plan.steps()) {
        if (!step.solve) {
            evaluator.apply(step.constraint);
            continue;
        }
        float remaining = float(std::get<InverseKinematics>(constraints[step.constraint]).iterations);
        while (remaining > 0)
            remaining = evaluator.iterate(step.constraint, remaining);
    }
    const auto& solved = evaluator.pose();
    for (size_t j = 0; j < result.size(); ++j) {
        const auto& r = solved[j].rotation;
        result[j].rotation = {r.x, r.y, r.z, r.w};
    }
    return result;
}

Skin::Pose Skin::applyConstraints(const Pose& pose) const {
    if (pose.joints.size() != joints.size() || pose.animated.size() != joints.size())
        throw std::invalid_argument("pose '" + pose.name + "' does not match the skin's joint count");
    Pose result = pose;
    if (constraints.empty())
        return result;
    const kinematics::Plan plan(*this);
    // A step responds to the pose when it reads an animated joint or one that an earlier responding step moved.
    auto& moved = result.animated;
    for (const auto& step : plan.steps()) {
        bool responds = false;
        for (uint32_t j = 0; j < joints.size() && !responds; ++j)
            responds = moved[j] && plan.reads(step.constraint, j);
        if (responds)
            for (const auto j : plan.writes(step.constraint))
                moved[j] = true;
    }
    const auto solved = applyConstraints(pose.joints);
    for (size_t j = 0; j < joints.size(); ++j)
        if (moved[j])
            result.joints[j] = solved[j];
    return result;
}

void Rig::applyConstraints() {
    const auto& definition = skin();
    if (definition.constraints.empty())
        return;
    std::vector<JointPose> pose;
    for (uint32_t joint = 0; joint < definition.joints.size(); ++joint)
        pose.push_back(jointPose(joint));
    const auto result = definition.applyConstraints(pose);
    for (uint32_t joint = 0; joint < result.size(); ++joint)
        setJointPose(joint, result[joint]);
}

} // namespace hotfish::scene
