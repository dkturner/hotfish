// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_MARIONETTE_PHYSICS_HPP
#define INC_HOTFISH_MARIONETTE_PHYSICS_HPP

#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/physics.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

using namespace hotfish;
using namespace glm;

#ifdef __CUDACC__
#define CPUGPU __device__ __host__
#else
#define CPUGPU
#endif

// Joint motion is represented here by the Lie algebra (or bivector representation),
// as opposed to more conventional Euler angles or quaternions. The parameters are
// p, y, and r corresponding loosely to pitch, yaw, and roll in radians. The Lie
// algebra is additive, so adding derivatives works naturally. The rotation matrix
// R is given by
//
//         (  0 -r  y )    1  ( p^2 + (y^2 + r^2)cos(s)   py(1-cos(s)) - sz sin(s)   pr(1-cos(s)) + sy sin(s) )
//  R = exp{  r  0 -p } = --- ( py(1-cos(s)) + sz sin(s)  y^2 + (p^2 + r^2)cos(s)    yr(1-cos(s)) - sp sin(s) )
//         ( -y  p  0 )   s^2 ( pr(1-cos(s)) - sy sin(s)  yr(1-cos(s)) + sp sin(s)   r^2 + (p^2 + y^2)cos(s)  )
//
// where s^2 = p^2 + y^2 + r^2.
//
// Note the canonical axis orientation here is with z along the direction of the
// joint (relative to its parent joint), so that rotation about x represents pitch
// (x parallels the "horizon"), and rotation about y represents yaw ("y is up").

CPUGPU inline mat4 rotationFromLieCoordinates(float x, float y, float z) {
    constexpr float eps = 1 / 4096.0f;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    float s2 = x2 + y2 + z2;
    if (s2 < eps) return mat4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    float s = std::sqrt(s2);
    float k = 1 / s2;
    float cos_s = std::cos(s), sin_s = std::sin(s);
    float ccos = 1 - cos_s;
    return mat4(
        k * (x2 + cos_s * (y2 + z2)), k * (x * y * ccos + s * z * sin_s), k * (x * z * ccos - s * y * sin_s), 0,
        k * (x * y * ccos - s * z * sin_s), k * (y2 + cos_s * (x2 + z2)), k * (y * z * ccos + s * x * sin_s), 0,
        k * (x * z * ccos + s * y * sin_s), k * (y * z * ccos - s * x * sin_s), k * (z2 + cos_s * (x2 + y2)), 0,
        0, 0, 0, 1
    );
}

CPUGPU inline vec3 rotX(const vec3& vec, float x) {
    float cos_s = std::cos(x), sin_s = std::sin(x);
    return vec3(vec.x, vec.y*cos_s - vec.z*sin_s, vec.y*sin_s + vec.z*cos_s);
}

CPUGPU inline vec3 rotY(const vec3& vec, float y) {
    float cos_s = std::cos(y), sin_s = std::sin(y);
    return vec3(vec.x*cos_s - vec.z*sin_s, vec.y, vec.x*sin_s + vec.z*cos_s);
}

CPUGPU inline vec3 rotZ(const vec3& vec, float z) {
    float cos_s = std::cos(z), sin_s = std::sin(z);
    return vec3(vec.x*cos_s - vec.y*sin_s, vec.x*sin_s + vec.y*cos_s, vec.z);
}

// Partial derivatives of a joint
struct JointDeriv {
    float dqp, dqy, dqr;
    float dpp, dpy, dpr;
    CPUGPU JointDeriv operator*(float k) const {
        return JointDeriv{dqp * k, dqy * k, dqr * k, dpp * k, dpy * k, dpr * k};
    }
    CPUGPU JointDeriv operator+(const JointDeriv& y) const {
        return JointDeriv {
            .dqp = dqp + y.dqp, .dqy = dqy + y.dqy, .dqr = dqr + y.dqr,
            .dpp = dpp + y.dpp, .dpy = dpy + y.dpy, .dpr = dpr + y.dpr,
        };
    }
};

// Canonical coordinates of a joint, plus additional data needed to compute the
// partial derivatives
struct JointCoords {
    int index;
    float qp, qy, qr;
    float pp, py, pr;
    float wp, wy, wr;
    float length, mass;
    mat4 M, Minv, L;

    CPUGPU JointDeriv derivative() const {
        const float cCr = 0.33;
        const float k = 0.7;
        float I = mass * length * length / 12;
        return JointDeriv {
            .dqp = I * pp, .dqy = I * py, .dqr = I * pr,
            .dpp = -k*qp - cCr*pp, .dpy = -k*qy - cCr*py, .dpr = -k*qr - cCr*pr
        };
    }

    CPUGPU JointCoords operator+(const JointDeriv& d) const {
        auto r =  JointCoords {
            .index = index,
            .qp = qp + d.dqp, .qy = qy + d.dqy, .qr = qr + d.dqr,
            .pp = pp + d.dpp, .py = py + d.dpy, .pr = pr + d.dpr
        };
        r.M = M, r.Minv = Minv, r.L = L;
        return std::move(r);
    }
};

CPUGPU inline auto objectVariance(const JointCoords& a, const JointCoords& b) {
    return physics::variance(
        a.qp - b.qp, a.qy - b.qy, a.qr - b.qr,
        a.pp - b.pp, a.py - b.py, a.pr - b.pr
    );
}

// Calculate the interaction between joints, that is the cross-terms that arise
// because one joint's motion affects the coordinates of another joint.
// We have a kinetic term and a gravity term.
struct JointInteraction {
    float* interactionMap;
    int jointCount;

    CPUGPU JointDeriv operator ()(const JointCoords& ancestor, const JointCoords& joint) {
        // M_j = [ product_{i in ancestry} ( L_i R_i ) ] L_j
        // Remember R is actually a 4x4 matrix which includes translation along
        // the joint axis z. The relative transform between the ancestor and
        // this joint can be found as ancestor.Minv * joint.M. So we have
        //    dM_j = dR_a M_a^{-1} M_j
        // The moment of inertia I = m_j |d|^2
        const float g = 9.98;
        const vec3 zj = vec3(joint.L[2]);
        const vec3 c = vec3(joint.M[3]) - zj * (joint.length / 2);  // centre of mass
        const vec3 d = c - vec3(ancestor.M[3]);
        const float I = joint.mass * joint.length * joint.length / 12;
        const vec3 dx_p = rotX(d, ancestor.pp/I);
        const vec3 dx_y = rotY(d, ancestor.py/I);
        const vec3 dx_r = rotZ(d, ancestor.pr/I);
        return JointDeriv{
            .dpp = -joint.mass * (length(dx_p) + g * dx_p.z),
            .dpy = -joint.mass * (length(dx_y) + g * dx_y.z),
            .dpr = -joint.mass * (length(dx_r) + g * dx_r.z),
        };
    }
};

class MarionetteEngine {

};

#ifndef BUILDING_HOTFISH_CUDA_SUPPORT

inline bool cudaSupported() { return false; }
inline std::unique_ptr<MarionetteEngine> makeCudaEngine() { return nullptr; }

#else

HOTFISH_LOCAL bool cudaSupported();
HOTFISH_LOCAL std::unique_ptr<MarionetteEngine> makeCudaEngine();

#endif

#endif  // INC_HOTFISH_MARIONETTE_PHYSICS_HPP