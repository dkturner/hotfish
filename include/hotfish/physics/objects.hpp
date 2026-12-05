// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Physics object records and their associated GPU buffer views.

#ifndef INC_HOTFISH_PHYSICS_OBJECTS_HPP
#define INC_HOTFISH_PHYSICS_OBJECTS_HPP

#include <hotfish/physics/defs.hpp>
#include <hotfish/linalg.hpp>
#include <hotfish/geometry.hpp>

namespace hotfish {
namespace physics {

/// Three-component vector used for spatial state.
using Vec3 = linalg::Vec3f;
/// Four-component vector used for rotations and other object data.
using Vec4 = linalg::Vec4f;
/// Three-by-three matrix used for linear transforms.
using Mat3 = linalg::Mat3f;

/// @brief Derivative of a rigid body's canonical coordinates
struct RigidBodyDerivative {
    /// @brief Change in orientation (ω, in the tangent space of SO(3))
    Vec3 dR;
    /// @brief Change in angular momentum L
    Vec3 dL;
    /// @brief Change in position
    Vec3 dq;
    /// @brief Change in momentum
    Vec3 dp;

    /// @brief Scalar multiplication of the derivative
    HOTFISH_CUDASHAREDFN RigidBodyDerivative operator * (float dt) const {
        return { dR * dt, dL * dt, dq * dt, dp * dt };
    }

    /// @brief Derivative addition
    HOTFISH_CUDASHAREDFN RigidBodyDerivative operator + (const RigidBodyDerivative& d) const {
        return { dR + d.dR, dL + d.dL, dq + d.dq, dp + d.dp };
    }
};

/// @brief Canonical coordinates for a rigid body
struct RigidBody {
    /// @brief Orientation quaternion
    Vec4 orientation = { 0, 0, 0, 1 };
    /// @brief Angular momentum vector L
    Vec3 angularMomentum = {};
    /// @brief Position vector
    Vec3 position = {};
    /// @brief Momentum vector
    Vec3 momentum = {};
    /// @brief Inverse inertia tensor I^-1
    Mat3 inverseInertiaTensor = Mat3::I();
    /// @brief Mass of the object
    float mass = 1;

    /// @brief Calculate the derivative of the coordinates assuming no external
    /// forces
    ///
    /// The object by itself experiences no forces, so \f[\frac{dp}{dt} = \frac{-dH}{dq} = 0\f].
    /// Other forces will be added by interactors e.g. gravity at a later stage in the physics
    /// pipeline.
    ///
    /// Note that the derivative of orientation is stored as a world-coordinate angular velocity
    /// \f$\omega\f$: \f[\omega = R I_0^{-1} R^T L\f]
    HOTFISH_CUDASHAREDFN RigidBodyDerivative derivative() const {
        auto w = linalg::qrot(
            orientation,
            inverseInertiaTensor *
                linalg::qrot(linalg::conj(orientation), angularMomentum));
        
        return {w, linalg::cross(angularMomentum, w), momentum / mass, Vec3()};
    }
    /// @brief Add a delta (a derivitave pre-multiplied by a timestep dt) to the coordinates
    HOTFISH_CUDASHAREDFN RigidBody operator+(const RigidBodyDerivative& d) const {
        return {
            (orientation + 0.5f * Vec4(d.dR, 0) * orientation).normalized(),
            angularMomentum + d.dL,
            position + d.dq,
            momentum + d.dp,
            inverseInertiaTensor,
            mass
        };
    }
};

/// @brief Calculate the variance between two rigid body states
///
/// This is used by the engine to check error in Runge-Kutta steps
/// @return A @ref hotfish::physics::SampleVariance "SampleVariance" with the sum of squared differences and the sample count.
HOTFISH_CUDASHAREDFN inline auto objectVariance(const RigidBody& a, const RigidBody& b) {
    /// quaternion distance - fast and monotone in the angle
    float qdist = std::sqrt(1 - square(dot(a.orientation, b.orientation)));
    auto Ldist = a.angularMomentum - b.angularMomentum;
    auto xdist = a.position - b.position;
    auto pdist = a.momentum - b.momentum;
    return variance(
        qdist,
        Ldist.x, Ldist.y, Ldist.z,
        xdist.x, xdist.y, xdist.z,
        pdist.x, pdist.y, pdist.z
    );
}

} // namespace physics
} // namespace hotfish

#endif // INC_HOTFISH_PHYSICS_OBJECTS_HPP
