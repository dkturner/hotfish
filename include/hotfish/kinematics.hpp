// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Skin constraint evaluation, written once for any scalar type.
///
/// The evaluator computes with a scalar type S that supplies arithmetic and the functions named by the
/// Scalar concept. With float it poses skins on the CPU (Skin::applyConstraints). With a batched tensor
/// expression it builds the same computation as a tensor program, which rig_solver.hpp compiles for the
/// GPU. Control flow depends only on the skin and never on scalar values: choices between values use
/// where(), so every scalar type computes the same function.

#ifndef INC_HOTFISH_KINEMATICS_HPP
#define INC_HOTFISH_KINEMATICS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>
#include <optional>
#include <variant>
#include <vector>
#include <hotfish/linalg.hpp>
#include <hotfish/scenegraph.hpp>

namespace hotfish::scene::kinematics {

// Float versions of the operations that tensor expressions provide. The evaluator calls them unqualified,
// so ordinary lookup finds these for float, and argument-dependent lookup finds those of other types.
/// Square root.
inline float sqrt(float x) { return std::sqrt(x); }
/// Sine of an angle in radians.
inline float sin(float x) { return std::sin(x); }
/// Cosine of an angle in radians.
inline float cos(float x) { return std::cos(x); }
/// The angle in radians of the point (x, y).
inline float atan2(float y, float x) { return std::atan2(y, x); }
/// The largest whole number not above x.
inline float floor(float x) { return std::floor(x); }
/// Absolute value.
inline float abs(float x) { return std::abs(x); }
/// The larger of two values.
inline float maximum(float a, float b) { return a < b ? b : a; }
/// The smaller of two values.
inline float minimum(float a, float b) { return b < a ? b : a; }
/// One where a < b, otherwise zero.
inline float less(float a, float b) { return a < b ? 1.f : 0.f; }
/// One where a > b, otherwise zero.
inline float greater(float a, float b) { return a > b ? 1.f : 0.f; }
/// Choose whenTrue where the condition is nonzero.
inline float where(float condition, float whenTrue, float whenFalse) { return condition != 0 ? whenTrue : whenFalse; }

/// A scalar type the evaluator can compute with: float, or a type such as a batched tensor expression
/// whose operations are found by argument-dependent lookup. Comparisons return masks of zero and one.
template <typename S>
concept Scalar = std::copy_constructible<S> && std::constructible_from<S, float> &&
    requires(const S& a, const S& b) {
        { a + b } -> std::convertible_to<S>;
        { a - b } -> std::convertible_to<S>;
        { a * b } -> std::convertible_to<S>;
        { a / b } -> std::convertible_to<S>;
        { -a } -> std::convertible_to<S>;
        { a * 2.f } -> std::convertible_to<S>;
        { sqrt(a) } -> std::convertible_to<S>;
        { sin(a) } -> std::convertible_to<S>;
        { cos(a) } -> std::convertible_to<S>;
        { atan2(a, b) } -> std::convertible_to<S>;
        { floor(a) } -> std::convertible_to<S>;
        { abs(a) } -> std::convertible_to<S>;
        { maximum(a, b) } -> std::convertible_to<S>;
        { minimum(a, b) } -> std::convertible_to<S>;
        { less(a, b) } -> std::convertible_to<S>;
        { greater(a, b) } -> std::convertible_to<S>;
        { where(a, a, b) } -> std::convertible_to<S>;
    };

using linalg::Mat3;
using linalg::Vec3;
using linalg::Vec4;

/// Choose between vectors componentwise.
template <typename S> Vec3<S> where(const S& condition, const Vec3<S>& a, const Vec3<S>& b) {
    return {where(condition, a.x, b.x), where(condition, a.y, b.y), where(condition, a.z, b.z)};
}
/// Choose between rotations componentwise.
template <typename S> Vec4<S> where(const S& condition, const Vec4<S>& a, const Vec4<S>& b) {
    return {where(condition, a.x, b.x), where(condition, a.y, b.y), where(condition, a.z, b.z),
            where(condition, a.w, b.w)};
}

// Rotations are quaternions held in a Vec4 as x, y, z, w; their product applies the right one first.

/// The rotation that does not turn.
template <typename S> Vec4<S> identityRotation() { return {S(0.f), S(0.f), S(0.f), S(1.f)}; }
/// Scale a rotation to unit length. One too short to normalize becomes the identity, as in skinning.
template <typename S> Vec4<S> normalizeRotation(const Vec4<S>& q) {
    const S lengthSquared = dot(q, q);
    const S scale = S(1.f) / sqrt(maximum(lengthSquared, S(1e-20f)));
    const S valid = greater(lengthSquared, S(1e-20f));
    return where(valid, scale * q, identityRotation<S>());
}
/// The rotation about a unit axis by an angle.
template <typename S> Vec4<S> axisRotation(uint8_t axis, const S& angle) {
    const S s = sin(angle * 0.5f), c = cos(angle * 0.5f), zero(0.f);
    return {axis == 0 ? s : zero, axis == 1 ? s : zero, axis == 2 ? s : zero, c};
}
/// The rotation by a rotation vector: its direction is the axis and its length the angle.
template <typename S> Vec4<S> exponential(const Vec3<S>& v) {
    const S angleSquared = dot(v, v), angle = sqrt(angleSquared);
    // sin(angle / 2) / angle, by its series near zero.
    const S small = less(angle, S(1e-4f));
    const S scale = where(small, S(0.5f) - angleSquared * (1.f / 48.f), sin(angle * 0.5f) / maximum(angle, S(1e-12f)));
    return {scale * v, cos(angle * 0.5f)};
}
/// Interpolate along the shorter arc between rotations, by a fixed fraction.
template <typename S> Vec4<S> slerp(const Vec4<S>& a, const Vec4<S>& b, float t) {
    const S cosine = dot(a, b), sign = where(less(cosine, S(0.f)), S(-1.f), S(1.f));
    const S c = minimum(abs(cosine), S(1.f));
    const S sine = sqrt(maximum(S(1.f) - c * c, S(0.f))), angle = atan2(sine, c);
    const S near = greater(c, S(0.9995f)), divisor = S(1.f) / maximum(sine, S(1e-12f));
    const S from = where(near, S(1.f - t), sin(angle * (1.f - t)) * divisor);
    const S to = sign * where(near, S(t), sin(angle * t) * divisor);
    return normalizeRotation(from * a + to * b);
}

/// A joint's local pose: translation, rotation and scale, as JointPose.
template <typename S>
struct LocalPose {
    Vec3<S> translation; ///< Translation relative to the parent joint.
    Vec4<S> rotation;    ///< Rotation quaternion in x, y, z, w order.
    Vec3<S> scale;       ///< Scale along the joint's axes.
};

/// Lift a float vector into a scalar type.
template <typename S> Vec3<S> lift(const std::array<float, 3>& v) { return {S(v[0]), S(v[1]), S(v[2])}; }
/// Lift a float rotation into a scalar type.
template <typename S> Vec4<S> lift(const Vec4<float>& q) { return {S(q.x), S(q.y), S(q.z), S(q.w)}; }
/// Lift a joint pose into a scalar type.
template <typename S> LocalPose<S> lift(const JointPose& pose) {
    const auto& r = pose.rotation;
    return {lift<S>(pose.translation), {S(r[0]), S(r[1]), S(r[2]), S(r[3])}, lift<S>(pose.scale)};
}

/// The order in which a skin's constraints evaluate, and the fixed structure of each solve.
/// A plan refers to its skin, which must outlive it and keep its joints and constraints.
class Plan {
public:
    /// One constraint's place in the evaluation.
    struct Step {
        uint32_t constraint; ///< Index into Skin::constraints.
        /// An inverse kinematics solve runs in loop `phase`, counted from 1, after the copies in earlier
        /// segments. Any other constraint runs in segment `phase`, after loop `phase`: segment 0 runs first.
        /// Evaluating loops and segments alternately gives the same result as evaluating the steps in order.
        uint32_t phase;
        bool solve; ///< Whether the constraint is an inverse kinematics solve.
    };
    /// The fixed structure of an inverse kinematics solve.
    struct Solve {
        /// One rotation axis of a chain joint that the solve may turn.
        struct Axis {
            uint32_t link;  ///< Index into chain.
            uint8_t axis;   ///< 0, 1 or 2 for the joint's x, y or z axis.
            float scale;    ///< One minus the axis's stiffness.
        };
        std::vector<uint32_t> chain;              ///< Joints the solve rotates, parents first.
        std::vector<Axis> axes;                   ///< Free rotation axes.
        std::vector<std::vector<bool>> moves;     ///< For each link, whether it moves each goal.
        std::vector<uint32_t> goalLinks;          ///< Index into chain of each goal's joint.
        std::vector<uint32_t> limited;            ///< Links whose joints have rotation limits or locked axes.
        std::vector<float> reaches;               ///< Rest length of each goal's chain, from root to effector.
        float reach;                              ///< The longest reach.
        float tolerance;                          ///< Goal distance at which the solve stops.
        float damping;                            ///< Damping of the least squares step, as a length.
        float maxStep;                            ///< Longest goal correction attempted in one iteration.
    };

    /// Order the skin's constraints. Throws std::invalid_argument if they are malformed or cyclic.
    HOTFISH_PUBLIC explicit Plan(const Skin& skin);

    /// The skin whose constraints the plan orders.
    const Skin& skin() const { return *source; }
    /// Steps in an order that evaluates every constraint after those it depends on.
    const std::vector<Step>& steps() const { return order; }
    /// Number of solving loops: the largest solve phase.
    uint32_t phases() const { return loops; }
    /// The structure of the solve for a constraint that is inverse kinematics.
    const Solve& solve(uint32_t constraint) const { return *solves.at(constraint); }
    /// Children of each joint.
    const std::vector<std::vector<uint32_t>>& children() const { return descendants; }
    /// The rotation part of a joint's parent transform.
    const linalg::Vec4f& parentRotation(uint32_t joint) const { return parentRotations[joint]; }
    /// Whether a joint's parent transform is the identity.
    bool identityParent(uint32_t joint) const { return identityParents[joint]; }
    /// The joints whose local poses a constraint changes.
    const std::vector<uint32_t>& writes(uint32_t constraint) const { return written[constraint]; }
    /// Whether a constraint's result depends on the pose of a joint: on its local pose, or on its frame.
    HOTFISH_PUBLIC bool reads(uint32_t constraint, uint32_t joint) const;

private:
    const Skin* source;
    std::vector<Step> order;
    uint32_t loops = 0;
    std::vector<std::optional<Solve>> solves;
    std::vector<std::vector<uint32_t>> descendants;
    std::vector<linalg::Vec4f> parentRotations;
    std::vector<bool> identityParents;
    std::vector<std::vector<uint32_t>> written, localReads, frameReads;
};

/// Evaluates a plan's constraints on a pose held in scalars of type S.
template <Scalar S>
class Evaluator {
public:
    /// Start from local joint poses in joint order.
    Evaluator(const Plan& plan, std::vector<LocalPose<S>> pose)
        : plan(plan), skin(plan.skin()), locals(std::move(pose)), frames(locals.size()) {
        if (locals.size() != skin.joints.size())
            throw std::invalid_argument("a pose needs one local pose per joint");
    }

    /// The current local joint poses.
    const std::vector<LocalPose<S>>& pose() const { return locals; }

    /// Evaluate a constraint that is not inverse kinematics.
    void apply(uint32_t constraint) {
        const auto& copy = std::get<Skin::CopyRotation>(skin.constraints.at(constraint));
        copyRotation(copy);
    }

    /// Take one iteration of an inverse kinematics solve, given the iterations it has left.
    /// Returns the iterations left after this one: zero once the goals are reached, the solve stops
    /// moving, or no iterations remain. An iteration with none left changes nothing.
    S iterate(uint32_t constraint, const S& remaining) {
        const auto& ik = std::get<Skin::InverseKinematics>(skin.constraints.at(constraint));
        const auto& solve = plan.solve(constraint);
        const size_t goals = ik.goals.size(), rows = 3 * goals;

        std::vector<Vec3<S>> effectors, errors;
        S errorSquared(0.f), excess(0.f);
        const auto root = world(solve.chain[0]).origin;
        for (size_t g = 0; g < goals; ++g) {
            const auto& goal = ik.goals[g];
            const auto target = world(goal.target).apply(lift<S>(goal.point));
            const auto effector = world(goal.joint).apply(lift<S>(goal.effector));
            const auto error = goal.weight * (target - effector);
            const S length = dot(error, error);
            errorSquared = errorSquared + length;
            // How far the goal lies beyond the chain's reach, weighted as the error is.
            const auto offset = target - root;
            excess = excess + (goal.weight * goal.weight) * maximum(sqrt(dot(offset, offset)) - solve.reaches[g], S(0.f));
            // Correct at most maxStep at once, so that each step stays near the linearization.
            const S limit = minimum(S(1.f), solve.maxStep / maximum(sqrt(length), S(1e-30f)));
            effectors.push_back(effector);
            errors.push_back(limit * error);
        }

        // Jacobian columns, scaled by goal weight and axis freedom: turning an axis moves each effector
        // it carries along the axis crossed with the effector's offset from the joint.
        std::vector<std::vector<S>> columns;
        for (const auto& axis : solve.axes) {
            const auto& joint = world(solve.chain[axis.link]);
            const auto direction = qrot(joint.rotation, unit(axis.axis));
            auto& column = columns.emplace_back(rows, S(0.f));
            for (size_t g = 0; g < goals; ++g) {
                if (!solve.moves[axis.link][g])
                    continue;
                const auto motion = (axis.scale * ik.goals[g].weight) * cross(direction, effectors[g] - joint.origin);
                for (int c = 0; c < 3; ++c)
                    column[3 * g + c] = motion[c];
            }
        }

        // Damped least squares: solve (J J^T + damping^2) y = error, then turn by J^T y. A goal out of reach
        // leaves an error that no pose removes, and that error curves the problem in a way J J^T omits: near
        // a straight chain the steps then overshoot or stall. Damping in proportion to the excess distance
        // stands in for that curvature, and leaves goals within reach undamped.
        const S diagonal = S(solve.damping * solve.damping) + (stretchDamping * solve.reach) * excess;
        std::vector<S> system(rows * rows, S(0.f));
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c <= r; ++c) {
                S sum = r == c ? diagonal : S(0.f);
                for (size_t a = 0; a < columns.size(); ++a)
                    if (touches(solve, a, r) && touches(solve, a, c))
                        sum = sum + columns[a][r] * columns[a][c];
                system[r * rows + c] = sum;
            }
        }
        std::vector<S> rhs;
        for (const auto& error : errors)
            rhs.insert(rhs.end(), {error.x, error.y, error.z});
        const auto y = choleskySolve(system, rhs, rows);

        std::vector<S> turns;
        S largest(0.f);
        for (size_t a = 0; a < columns.size(); ++a) {
            S turn(0.f);
            for (size_t r = 0; r < rows; ++r)
                if (touches(solve, a, r))
                    turn = turn + columns[a][r] * y[r];
            turn = solve.axes[a].scale * turn;
            largest = maximum(largest, abs(turn));
            turns.push_back(turn);
        }

        const S moving = greater(remaining, S(0.f)) * greater(errorSquared, S(solve.tolerance * solve.tolerance)) *
                         greater(largest, S(1e-6f));
        for (uint32_t link = 0; link < solve.chain.size(); ++link) {
            Vec3<S> turn{S(0.f), S(0.f), S(0.f)};
            for (size_t a = 0; a < solve.axes.size(); ++a)
                if (solve.axes[a].link == link)
                    turn[solve.axes[a].axis] = turns[a];
            const auto joint = solve.chain[link];
            auto rotation = normalizeRotation(locals[joint].rotation * exponential(turn));
            if (std::ranges::find(solve.limited, link) != solve.limited.end())
                rotation = limit(joint, rotation);
            setRotation(joint, where(moving, rotation, locals[joint].rotation));
        }
        return where(moving, remaining - 1.f, S(0.f));
    }

private:
    // A joint's posed frame: its axes, scaled, and origin in asset scene coordinates, and its rotation.
    struct World {
        Mat3<S> axes;
        Vec3<S> origin;
        Vec4<S> rotation;

        Vec3<S> apply(const Vec3<S>& point) const { return axes * point + origin; }
        // This frame placed in an outer frame.
        World within(const Mat3<S>& outerAxes, const Vec3<S>& outerOrigin, const Vec4<S>& outerRotation) const {
            return {outerAxes * axes, outerAxes * origin + outerOrigin, outerRotation * rotation};
        }
    };

    // Damping per unit of excess goal distance and of reach, chosen by measuring convergence.
    static constexpr float stretchDamping = 0.2f;

    const Plan& plan;
    const Skin& skin;
    std::vector<LocalPose<S>> locals;
    std::vector<std::optional<World>> frames;

    // The posed frame of a joint.
    const World& world(uint32_t joint) {
        if (frames[joint])
            return *frames[joint];
        const auto& local = locals[joint];
        const auto rotation = normalizeRotation(local.rotation);
        World frame{{local.scale.x * qrot(rotation, unit(0)), local.scale.y * qrot(rotation, unit(1)),
                     local.scale.z * qrot(rotation, unit(2))},
                    local.translation, rotation};
        const auto& definition = skin.joints[joint];
        if (!plan.identityParent(joint)) {
            const auto& m = definition.parentTransform;
            auto column = [&](size_t c) { return Vec3<S>{S(m[4 * c]), S(m[4 * c + 1]), S(m[4 * c + 2])}; };
            frame = frame.within({column(0), column(1), column(2)}, column(3), lift<S>(plan.parentRotation(joint)));
        }
        if (definition.parent >= 0) {
            const auto& parent = world(uint32_t(definition.parent));
            frame = frame.within(parent.axes, parent.origin, parent.rotation);
        }
        frames[joint] = frame;
        return *frames[joint];
    }

    static Vec3<S> unit(uint8_t axis) {
        return {S(axis == 0 ? 1.f : 0.f), S(axis == 1 ? 1.f : 0.f), S(axis == 2 ? 1.f : 0.f)};
    }

    void setRotation(uint32_t joint, const Vec4<S>& rotation) {
        locals[joint].rotation = rotation;
        std::vector<uint32_t> pending{joint};
        while (!pending.empty()) {
            const auto next = pending.back();
            pending.pop_back();
            frames[next].reset();
            const auto& children = plan.children()[next];
            pending.insert(pending.end(), children.begin(), children.end());
        }
    }

    // The rotation of the frame a joint's local pose is relative to.
    Vec4<S> parentFrameRotation(uint32_t joint) {
        const auto parent = skin.joints[joint].parent;
        auto rotation = plan.identityParent(joint) ? identityRotation<S>() : lift<S>(plan.parentRotation(joint));
        return parent >= 0 ? world(uint32_t(parent)).rotation * rotation : rotation;
    }

    static Vec4<S> restRotation(const Skin::Joint& joint) {
        const auto& r = joint.restPose.rotation;
        return {S(r[0]), S(r[1]), S(r[2]), S(r[3])};
    }

    Vec4<S> rotationIn(uint32_t joint, Skin::CopyRotation::Space space) {
        if (space == Skin::CopyRotation::Space::local)
            return conj(restRotation(skin.joints[joint])) * normalizeRotation(locals[joint].rotation);
        return world(joint).rotation;
    }

    // Euler angles, indexed by axis, of a rotation that applies the axes in order. Of the two angle sets
    // that give a rotation, choose the one nearer to `reference`, or with the smaller angles if there is none.
    static std::array<S, 3> euler(const Vec4<S>& q, const std::array<uint8_t, 3>& order,
                                  const std::array<S, 3>* reference) {
        const auto i = order[0], j = order[1], k = order[2];
        const bool even = (j == (i + 1) % 3);
        const float parity = even ? 1.f : -1.f;
        // Rotation matrix entries of the unit quaternion, row major.
        std::vector<S> entries;
        const std::array<const S*, 3> v{&q.x, &q.y, &q.z};
        for (uint8_t row = 0; row < 3; ++row) {
            for (uint8_t column = 0; column < 3; ++column) {
                if (row == column) {
                    const S& a = *v[row == 0 ? 1 : 0];
                    const S& b = *v[row == 2 ? 1 : 2];
                    entries.push_back(S(1.f) - S(2.f) * (a * a + b * b));
                    continue;
                }
                // Entry (row, column) is 2 (r c - o w) when column follows row cyclically, else 2 (r c + o w).
                const S& r = *v[row];
                const S& c = *v[column];
                const S& o = *v[3 - row - column];
                entries.push_back(S(2.f) * (column == (row + 1) % 3 ? r * c - o * q.w : r * c + o * q.w));
            }
        }
        auto m = [&](uint8_t row, uint8_t column) -> const S& { return entries[3 * row + column]; };
        const S cosine = sqrt(m(i, i) * m(i, i) + m(j, i) * m(j, i));
        const S sine = -parity * m(k, i);
        const S regular = greater(cosine, S(16 * std::numeric_limits<float>::epsilon()));
        // Away from gimbal lock there are two solutions; at it, the first and last axes combine.
        std::array<S, 3> first{S(0.f), S(0.f), S(0.f)}, second{S(0.f), S(0.f), S(0.f)};
        first[i] = where(regular, atan2(parity * m(k, j), m(k, k)), atan2(-parity * m(j, k), m(j, j)));
        first[j] = atan2(sine, cosine);
        first[k] = where(regular, atan2(parity * m(j, i), m(i, i)), S(0.f));
        second[i] = where(regular, atan2(-parity * m(k, j), -m(k, k)), first[i]);
        second[j] = atan2(sine, -cosine);
        second[k] = where(regular, atan2(-parity * m(j, i), -m(i, i)), first[k]);
        S firstDistance(0.f), secondDistance(0.f);
        for (size_t a = 0; a < 3; ++a) {
            if (reference) {
                first[a] = wrap(first[a], (*reference)[a]);
                second[a] = wrap(second[a], (*reference)[a]);
                firstDistance = firstDistance + abs(first[a] - (*reference)[a]);
                secondDistance = secondDistance + abs(second[a] - (*reference)[a]);
            } else {
                firstDistance = firstDistance + abs(first[a]);
                secondDistance = secondDistance + abs(second[a]);
            }
        }
        const S useSecond = less(secondDistance, firstDistance);
        return {where(useSecond, second[0], first[0]), where(useSecond, second[1], first[1]),
                where(useSecond, second[2], first[2])};
    }

    // The angle equal to `angle` modulo a full turn that is nearest to `reference`.
    static S wrap(const S& angle, const S& reference) {
        constexpr float turn = 2 * std::numbers::pi_v<float>;
        return angle - turn * floor((angle - reference + std::numbers::pi_v<float>) * (1.f / turn));
    }

    static Vec4<S> fromEuler(const std::array<S, 3>& angles, const std::array<uint8_t, 3>& order) {
        return axisRotation(order[2], angles[order[2]]) * axisRotation(order[1], angles[order[1]]) *
               axisRotation(order[0], angles[order[0]]);
    }

    void copyRotation(const Skin::CopyRotation& copy) {
        using Space = Skin::CopyRotation::Space;
        using Mix = Skin::CopyRotation::Mix;
        const auto owner = rotationIn(copy.joint, copy.ownerSpace);
        const auto target = rotationIn(copy.target, copy.targetSpace);
        const auto own = euler(owner, copy.order, nullptr);
        const auto copied = euler(target, copy.order, &own);
        std::array<S, 3> angles{S(0.f), S(0.f), S(0.f)};
        for (size_t a = 0; a < 3; ++a) {
            if (copy.axes[a])
                angles[a] = copy.invert[a] ? -copied[a] : copied[a];
            else if (copy.mix == Mix::replace)
                angles[a] = own[a];
            if (copy.mix == Mix::add)
                angles[a] = angles[a] + own[a];
        }
        auto rotation = fromEuler(angles, copy.order);
        if (copy.mix == Mix::before)
            rotation = rotation * owner;
        else if (copy.mix == Mix::after)
            rotation = owner * rotation;
        rotation = copy.ownerSpace == Space::local ? restRotation(skin.joints[copy.joint]) * rotation
                                                   : conj(parentFrameRotation(copy.joint)) * rotation;
        const auto current = normalizeRotation(locals[copy.joint].rotation);
        setRotation(copy.joint,
                    copy.influence >= 1 ? normalizeRotation(rotation) : slerp(current, rotation, copy.influence));
    }

    // Clamp a rotation to its joint's limits, measured from the rest pose as a twist about y and then a swing.
    // A locked axis of a joint that can turn about another holds its part at zero. Turning by free axes alone
    // would let small twists about a locked axis accumulate, because successive turns do not commute.
    Vec4<S> limit(uint32_t joint, const Vec4<S>& rotation) {
        const auto& definition = skin.joints[joint];
        const auto& freedom = definition.ik;
        auto relative = conj(restRotation(definition)) * rotation;
        const S flip = where(less(relative.w, S(0.f)), S(-1.f), S(1.f));
        relative = flip * relative;
        const S twistLength = sqrt(relative.y * relative.y + relative.w * relative.w);
        const S twisted = greater(twistLength, S(1e-9f));
        const S twistY = where(twisted, relative.y / maximum(twistLength, S(1e-9f)), S(0.f));
        const S twistW = where(twisted, relative.w / maximum(twistLength, S(1e-9f)), S(1.f));
        S twistAngle = S(2.f) * atan2(twistY, twistW);
        // swing = relative * conj(twist), whose y component vanishes.
        const Vec4<S> twist{S(0.f), twistY, S(0.f), twistW};
        const auto swing = relative * conj(twist);
        const S swingSine = sqrt(swing.x * swing.x + swing.z * swing.z);
        const S swingAngle = S(2.f) * atan2(swingSine, swing.w);
        const S swingScale = where(greater(swingSine, S(1e-9f)), swingAngle / maximum(swingSine, S(1e-9f)), S(2.f));
        S swingX = swingScale * swing.x, swingZ = swingScale * swing.z;
        const bool partlyFree = std::ranges::any_of(freedom.stiffness, [](float s) { return s < 1; });
        auto clamp = [&](S& value, size_t axis) {
            if (partlyFree && freedom.stiffness[axis] >= 1) {
                value = S(0.f);
                return;
            }
            if (std::isfinite(freedom.minimum[axis]))
                value = maximum(value, S(freedom.minimum[axis]));
            if (std::isfinite(freedom.maximum[axis]))
                value = minimum(value, S(freedom.maximum[axis]));
        };
        clamp(swingX, 0);
        clamp(twistAngle, 1);
        clamp(swingZ, 2);
        const auto limited = exponential(Vec3<S>{swingX, S(0.f), swingZ}) * axisRotation(1, twistAngle);
        return restRotation(definition) * limited;
    }

    // Whether Jacobian column a has entries in row r: its link moves the row's goal.
    static bool touches(const Plan::Solve& solve, size_t a, size_t r) {
        return solve.moves[solve.axes[a].link][r / 3];
    }

    // Solve a symmetric positive definite system, given as its lower triangle, by Cholesky factorization.
    static std::vector<S> choleskySolve(const std::vector<S>& system, const std::vector<S>& rhs, size_t n) {
        std::vector<S> factor(n * n, S(0.f));
        for (size_t r = 0; r < n; ++r) {
            for (size_t c = 0; c <= r; ++c) {
                S sum = system[r * n + c];
                for (size_t k = 0; k < c; ++k)
                    sum = sum - factor[r * n + k] * factor[c * n + k];
                factor[r * n + c] = r == c ? sqrt(maximum(sum, S(1e-30f))) : sum / factor[c * n + c];
            }
        }
        std::vector<S> z(n, S(0.f)), y(n, S(0.f));
        for (size_t r = 0; r < n; ++r) {
            S sum = rhs[r];
            for (size_t k = 0; k < r; ++k)
                sum = sum - factor[r * n + k] * z[k];
            z[r] = sum / factor[r * n + r];
        }
        for (size_t r = n; r-- > 0;) {
            S sum = z[r];
            for (size_t k = r + 1; k < n; ++k)
                sum = sum - factor[k * n + r] * y[k];
            y[r] = sum / factor[r * n + r];
        }
        return y;
    }
};

} // namespace hotfish::scene::kinematics

#endif
