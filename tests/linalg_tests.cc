// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/linalg.hpp>

#include <cmath>
#include <type_traits>

#include "ut.hpp"

using namespace hotfish::linalg;

// The float types derive from the generic ones without changing their layout or their arithmetic's types.
static_assert(sizeof(Vec3f) == 3 * sizeof(float) && sizeof(Vec4f) == 4 * sizeof(float));
static_assert(sizeof(Mat3f) == 9 * sizeof(float) && sizeof(Mat4f) == 16 * sizeof(float));
static_assert(std::is_standard_layout_v<Mat4f> && std::is_trivially_copyable_v<Mat4f>);
static_assert(std::is_same_v<decltype(Vec3f() + Vec3f()), Vec3f>);
static_assert(std::is_same_v<decltype(2.f * Vec4f()), Vec4f>);
static_assert(std::is_same_v<decltype(Vec4f() * Vec4f()), Vec4f>);
static_assert(std::is_same_v<decltype(Mat4f() * Vec4f()), Vec4f>);
static_assert(std::is_same_v<decltype(Mat3f() * Mat3f()), Mat3f>);
static_assert(std::is_same_v<decltype(Mat4f()[0]), Vec4f&>);
static_assert(std::is_same_v<decltype(cross(Vec3<double>(), Vec3<double>())), Vec3<double>>);
static_assert(std::is_same_v<decltype(Mat3<double>() * Mat3<double>()), Mat3<double>>);

namespace {

bool near(const Mat4f& a, const Mat4f& b, float tolerance = 1e-6f) {
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
            if (std::abs(a(j, i) - b(j, i)) > tolerance)
                return false;
    return true;
}

} // namespace

int main() {
    using namespace boost::ut;
    constexpr auto P = GL2Fp::p;

    "modular_arithmetic"_test = [] {
        auto a = GL2Fp(P - 1, 0, 0, P - 3);
        auto b = GL2Fp(P - 1, 0, 0, 77);
        auto c = a * b;
        expect(c.m[0][0] == 1_i);
        expect(c.m[1][1] == (P - 231)) << "mul overflow";
        c = inverse(b);
        expect(c.m[0][0] == (P - 1)) << "inverse fail";
        expect(P - c.m[1][1] == 29946013106671350ull) << "inverse fail";
        a = GL2Fp(3, 7, 5, 11);
        b = GL2Fp(13, 17, 23, 29);
        expect(a * b != b * a) << "noncommutativity fail";
        c = inverse(a);
        expect(c * a == GL2Fp::I()) << "inverse fail";
        c = inverse(a * b);
        expect(c * a == inverse(b)) << "inverse fail";
    };

    "camera_and_rotation_conversions"_test = [] {
        const auto view = lookAt({3,2,1}, {3,2,0}, {0,1,0});
        const auto p = perspective(1.2f, 1.5f, .25f, 80);
        for (float z : {.25f, 80.f}) {
            auto clip = p * view * Vec4f(3,2,1-z,1);
            expect(std::abs(clip.x)+std::abs(clip.y) < 1e-6f);
            expect(std::abs(clip.z/clip.w - (z==.25f ? -1 : 1)) < 1e-5f);
        }
        expect(near(inverse(p*view)*(p*view), Mat4f::I(), 1e-5f));
        expect(throws<std::invalid_argument>([] { (void)inverse(Mat4f{}); }));
        for (int i=0;i<3;++i) {
            Vec3f axis;
            axis[i]=1;
            auto m=rotationFromAxisAngle(axis.x,axis.y,axis.z,3.14159265f);
            auto q=quaternionFromRotation(m);
            expect(near(rotationFromQuaternion(q),m));
            expect(near(rotationFromQuaternion(slerp(q,-q,.5f)),m));
        }
    };

    "quaternion_product"_test = [] {
        const Vec4f i(1, 0, 0, 0), j(0, 1, 0, 0), k(0, 0, 1, 0);
        const auto ij = i * j, jk = j * k, ki = k * i, ii = i * i;
        auto is = [](const Vec4f& q, float x, float y, float z, float w) {
            return q.x == x && q.y == y && q.z == z && q.w == w;
        };
        expect(is(ij, 0, 0, 1, 0) && is(jk, 1, 0, 0, 0) && is(ki, 0, 1, 0, 0) && is(ii, 0, 0, 0, -1));
        // The product applies the right rotation first, as the matrix product does.
        const auto a = quaternion(Vec3f(1, 2, 3), 0.7f), b = quaternion(Vec3f(-2, 0.5f, 1), 1.3f);
        expect(near(rotationFromQuaternion(a * b), rotationFromQuaternion(a) * rotationFromQuaternion(b)));
        const Vec3f v(0.3f, -1, 2);
        const Vec3f rotated = qrot(a, v);
        const Vec4f expected = rotationFromQuaternion(a) * Vec4f(v, 0);
        expect((rotated - Vec3f(expected.x, expected.y, expected.z)).norm() < 1e-6f);
        expect((qrot(conj(a), rotated) - v).norm() < 1e-6f);
    };

    "generic_fields"_test = [] {
        const Vec3<double> x(1, 2, 3), y(-2, 0.5, 4);
        const auto z = cross(x, y);
        expect(dot(z, x) == 0 && dot(z, y) == 0);
        const Mat3<double> m(Vec3<double>(1, 2, 3), Vec3<double>(0, 1, 4), Vec3<double>(5, 6, 0));
        const auto mx = m * x;
        expect(mx.x == 16 && mx.y == 22 && mx.z == 11);
        const auto mm = m * m;
        for (int c = 0; c < 3; ++c) {
            const auto column = m * m[c];
            expect(mm[c].x == column.x && mm[c].y == column.y && mm[c].z == column.z);
        }
        // Quaternions over doubles agree with those over floats.
        const Vec4f a = quaternion(Vec3f(1, 2, 3), 0.7f), b = quaternion(Vec3f(-2, 0.5f, 1), 1.3f);
        const auto product = Vec4<double>(a.x, a.y, a.z, a.w) * Vec4<double>(b.x, b.y, b.z, b.w);
        const auto single = a * b;
        expect(std::abs(product.x - single.x) + std::abs(product.y - single.y) + std::abs(product.z - single.z) +
                   std::abs(product.w - single.w) < 1e-6);
    };
}