// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Vector, matrix, and coordinate utilities for CPU and GPU code.

#ifndef INC_HOTFISH_LINALG_HPP
#define INC_HOTFISH_LINALG_HPP

#include <cmath>
#include <hotfish/platform.hpp>

namespace hotfish {

/**
 * \namespace linalg
 * \brief Implements basic linear algebra classes compatible with GLM / GLSL
 * 
 * These classes are used internally for the hotfish implementation, but may also be used
 * as a lightweight replacement for GLM or Eigen classes.
 * 
 */
namespace linalg {


/// @brief A 2-vector
struct Vec2f {
    /// Initialize both vector components to zero.
    HOTFISH_CUDASHAREDFN Vec2f() : x(0), y(0) {}
    /// @brief Initialize all coordinates with the same value
    /// @param k Value for x and y
    HOTFISH_CUDASHAREDFN Vec2f(float k) : x(k), y(k) {}
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    HOTFISH_CUDASHAREDFN Vec2f(float x, float y) : x(x), y(y) {}
    /// @brief Index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN float& operator[](int idx) { return (&x)[idx]; }
    /// @brief Read-only index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN const float& operator[](int idx) const { return (&x)[idx]; }

    /// @brief x-coordinate
    float x;
    /// @brief y-coordinate
    float y;

    /// @brief In-place addition
    HOTFISH_CUDASHAREDFN Vec2f& operator+=(const Vec2f& other) {
        x += other.x;
        y += other.y;
        return *this;
    }
    /// @brief In-place subtraction
    HOTFISH_CUDASHAREDFN Vec2f& operator-=(const Vec2f& other) {
        x -= other.x;
        y -= other.y;
        return *this;
    }
    /// @brief In-place scalar multiplication
    HOTFISH_CUDASHAREDFN Vec2f& operator*=(float s) {
        x *= s;
        y *= s;
        return *this;
    }
    /// @brief In-place scalar division
    HOTFISH_CUDASHAREDFN Vec2f& operator/=(float s) {
        x /= s;
        y /= s;
        return *this;
    }
    /// @brief Vector norm
    HOTFISH_CUDASHAREDFN inline float norm() const noexcept { return std::sqrt(x * x + y * y); }
    /// @brief Returns a normalized vector (of length one, unless the vector is
    /// currently of length zero)
    HOTFISH_CUDASHAREDFN inline Vec2f normalized() const noexcept {
        float L = norm();
        if (L > 0) return *this / L;
        return *this;
    }
    /// @brief Vector addition
    HOTFISH_CUDASHAREDFN friend Vec2f operator+(const Vec2f& a, const Vec2f& b) {
        return {a.x + b.x, a.y + b.y};
    }
    /// @brief Vector subtraction
    HOTFISH_CUDASHAREDFN friend Vec2f operator-(const Vec2f& a, const Vec2f& b) {
        return {a.x - b.x, a.y - b.y};
    }
    /// @brief Unary negation
    HOTFISH_CUDASHAREDFN Vec2f operator-() const noexcept { return {-x, -y}; }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec2f operator*(const Vec2f& v, float s) { return {v.x * s, v.y * s}; }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec2f operator*(float s, const Vec2f& v) { return {v.x * s, v.y * s}; }
    /// @brief Scalar division
    HOTFISH_CUDASHAREDFN friend Vec2f operator/(const Vec2f& v, float s) { return {v.x / s, v.y / s}; }
};

/// @brief A 3-vector
struct Vec3f {
    /// Initialize all three vector components to zero.
    HOTFISH_CUDASHAREDFN Vec3f() : x(0), y(0), z(0) {}
    /// @brief Initialize all coordinates with the same value
    /// @param k Value for x, y and z
    HOTFISH_CUDASHAREDFN Vec3f(float k) : x(k), y(k), z(k) {}
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    /// @param z z-coordinate
    HOTFISH_CUDASHAREDFN Vec3f(float x, float y, float z) : x(x), y(y), z(z) {}
    /// @brief Index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN float& operator[](int idx) { return (&x)[idx]; }
    /// @brief Read-only index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN const float& operator[](int idx) const { return (&x)[idx]; }

    /// @brief x-coordinate
    float x;
    /// @brief y-coordinate
    float y;
    /// @brief z-coordinate
    float z;

    /// @brief In-place addition
    HOTFISH_CUDASHAREDFN Vec3f& operator+=(const Vec3f& other) {
        x += other.x;
        y += other.y;
        z += other.z;
        return *this;
    }
    /// @brief In-place subtraction
    HOTFISH_CUDASHAREDFN Vec3f& operator-=(const Vec3f& other) {
        x -= other.x;
        y -= other.y;
        z -= other.z;
        return *this;
    }
    /// @brief In-place scalar multiplication
    HOTFISH_CUDASHAREDFN Vec3f& operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    /// @brief In-place scalar division
    HOTFISH_CUDASHAREDFN Vec3f& operator/=(float s) {
        x /= s;
        y /= s;
        z /= s;
        return *this;
    }
    /// @brief Vector norm
    HOTFISH_CUDASHAREDFN inline float norm() const noexcept {
        return std::sqrt(x * x + y * y + z * z);
    }
    /// @brief Returns a normalized vector (of length one, unless the vector is
    /// currently of length zero)
    HOTFISH_CUDASHAREDFN inline Vec3f normalized() const noexcept {
        float L = norm();
        if (L > 0) return *this / L;
        return *this;
    }
    /// @brief Vector addition
    HOTFISH_CUDASHAREDFN friend Vec3f operator+(const Vec3f& a, const Vec3f& b) {
        return {a.x + b.x, a.y + b.y, a.z + b.z};
    }
    /// @brief Vector subtraction
    HOTFISH_CUDASHAREDFN friend Vec3f operator-(const Vec3f& a, const Vec3f& b) {
        return {a.x - b.x, a.y - b.y, a.z - b.z};
    }
    /// @brief Unary negation
    HOTFISH_CUDASHAREDFN Vec3f operator-() const noexcept { return {-x, -y, -z}; }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec3f operator*(const Vec3f& v, float s) {
        return {v.x * s, v.y * s, v.z * s};
    }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec3f operator*(float s, const Vec3f& v) {
        return {v.x * s, v.y * s, v.z * s};
    }
    /// @brief Scalar division
    HOTFISH_CUDASHAREDFN friend Vec3f operator/(const Vec3f& v, float s) {
        return {v.x / s, v.y / s, v.z / s};
    }
};

/// @brief A 4-vector
struct Vec4f {
    /// Initialize all four vector components to zero.
    HOTFISH_CUDASHAREDFN Vec4f() : x(0), y(0), z(0), w(0) {}
    /// @brief Initialize all coordinates with the same value
    /// @param k Value for x, y and z
    HOTFISH_CUDASHAREDFN Vec4f(float k) : x(k), y(k), z(k), w(k) {}
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    /// @param z z-coordinate
    /// @param w w-coordinate
    HOTFISH_CUDASHAREDFN Vec4f(float x, float y, float z, float w) : x(x), y(y), z(z), w(w) {}
    /// @brief Construct from a 3-vector and a w-coordinate
    /// @param v3 3-vector
    /// @param w w-coordinate
    HOTFISH_CUDASHAREDFN Vec4f(const Vec3f& v3, float w = 1) : x(v3.x), y(v3.y), z(v3.z), w(w) {}
    /// @brief Index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN float& operator[](int idx) { return (&x)[idx]; }
    /// @brief Read-only index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN const float& operator[](int idx) const { return (&x)[idx]; }

    /// @brief x-coordinate
    float x;
    /// @brief y-coordinate
    float y;
    /// @brief z-coordinate
    float z;
    /// @brief w-coordinate
    float w;

    /// @brief In-place addition
    HOTFISH_CUDASHAREDFN Vec4f& operator+=(const Vec4f& other) {
        x += other.x;
        y += other.y;
        z += other.z;
        w += other.w;
        return *this;
    }
    /// @brief In-place subtraction
    HOTFISH_CUDASHAREDFN Vec4f& operator-=(const Vec4f& other) {
        x -= other.x;
        y -= other.y;
        z -= other.z;
        w -= other.w;
        return *this;
    }
    /// @brief In-place scalar multiplication
    HOTFISH_CUDASHAREDFN Vec4f& operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        w *= s;
        return *this;
    }
    /// @brief In-place scalar division
    HOTFISH_CUDASHAREDFN Vec4f& operator/=(float s) {
        x /= s;
        y /= s;
        z /= s;
        w /= s;
        return *this;
    }
    /// @brief Vector norm
    HOTFISH_CUDASHAREDFN inline float norm() const noexcept {
        return std::sqrt(x * x + y * y + z * z + w * w);
    }
    /// @brief Returns a normalized vector (of length one, unless the vector is
    /// currently of length zero)
    HOTFISH_CUDASHAREDFN inline Vec4f normalized() const noexcept {
        float L = norm();
        if (L > 0) return *this / L;
        return *this;
    }
    /// @brief Return the direction component (x, y, z)
    HOTFISH_CUDASHAREDFN inline Vec3f ray() const noexcept { return Vec3f(x, y, z).normalized(); }
    /// @brief Canonicalize the vector so that the w-coordinate is either 0 or 1
    HOTFISH_CUDASHAREDFN inline Vec4f canonical() const noexcept {
        if (std::abs(w) < 1e-7f)
            return Vec4f(ray(), 0);
        return *this / w;
    }
    /// @brief Vector addition
    HOTFISH_CUDASHAREDFN friend Vec4f operator+(const Vec4f& a, const Vec4f& b) {
        return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
    }
    /// @brief Vector subtraction
    HOTFISH_CUDASHAREDFN friend Vec4f operator-(const Vec4f& a, const Vec4f& b) {
        return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
    }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec4f operator*(const Vec4f& v, float s) {
        return {v.x * s, v.y * s, v.z * s, v.w * s};
    }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec4f operator*(float s, const Vec4f& v) {
        return {v.x * s, v.y * s, v.z * s, v.w * s};
    }
    /// @brief Scalar division
    HOTFISH_CUDASHAREDFN friend Vec4f operator/(const Vec4f& v, float s) {
        return {v.x / s, v.y / s, v.z / s, v.w / s};
    }
};

/// @brief Calculates the cross product of two vectors
HOTFISH_CUDASHAREDFN inline Vec3f cross(const Vec3f& a, const Vec3f& b) noexcept {
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}

/// @brief Calculate the distance between two vectors
template <typename Vec>
HOTFISH_CUDASHAREDFN inline float distance(const Vec& a, const Vec& b) noexcept {
    return (a - b).norm();
}

/// @brief Calculates the dot product of two vectors
HOTFISH_CUDASHAREDFN inline float dot(const Vec3f& a, const Vec3f& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

/// @brief Calculates the dot product of two vectors
HOTFISH_CUDASHAREDFN inline float dot(const Vec4f& a, const Vec4f& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

/// @brief Calculate a normalized vector
/// @return A vector with length 0 or 1
HOTFISH_CUDASHAREDFN inline Vec2f normalize(const Vec2f& v) noexcept {
    return v.normalized();
}

/// @brief Calculate a normalized vector
/// @return A vector with length 0 or 1
HOTFISH_CUDASHAREDFN inline Vec3f normalize(const Vec3f& v) noexcept {
    return v.normalized();
}

/// @brief Calculate a normalized vector
/// @return A vector with length 0 or 1
HOTFISH_CUDASHAREDFN inline Vec4f normalize(const Vec4f& v) noexcept {
    return v.normalized();
}

/// @brief A three-by-three real matrix
struct Mat3f {
    /// Initialize the three matrix columns to zero.
    HOTFISH_CUDASHAREDFN Mat3f() : cols{} {}
    /// @brief Construct from column vectors
    HOTFISH_CUDASHAREDFN Mat3f(const Vec3f& col0, const Vec3f& col1, const Vec3f& col2)
        : cols{col0, col1, col2} {}
    /// @brief Construct from matrix elements (column-major indexing)
    HOTFISH_CUDASHAREDFN Mat3f(float m00, float m01, float m02, 
                               float m10, float m11, float m12,
                               float m20, float m21, float m22)
        : cols{Vec3f(m00, m01, m02), Vec3f(m10, m11, m12), Vec3f(m20, m21, m22)} {}
    /// @brief The identity matrix
    HOTFISH_CUDASHAREDFN static inline Mat3f I() noexcept {
        return Mat3f(1, 0, 0, 0, 1, 0, 0, 0, 1);
    }
    /// @brief Gets the column at `j`
    HOTFISH_CUDASHAREDFN const Vec3f& operator[](int j) const {
        return cols[j];
    }
    /// @brief Gets the column at `j`
    HOTFISH_CUDASHAREDFN Vec3f& operator[](int j) { return cols[j]; }
    /// @brief Gets the element at column `j`, row `i`
    HOTFISH_CUDASHAREDFN float& operator()(int j, int i) { return cols[j][i]; }
    /// @brief Gets the element at column `j`, row `i`
    HOTFISH_CUDASHAREDFN float operator()(int j, int i) const { return cols[j][i]; }
    /// @brief Gets the `i`'th row
    HOTFISH_CUDASHAREDFN Vec3f row(int i) const {
        return { cols[0][i], cols[1][i], cols[2][i] };
    }
    /// @brief Returns the transpose of the matrix
    HOTFISH_CUDASHAREDFN Mat3f T() const noexcept { return {row(0), row(1), row(2)}; }
    /// @brief In-place scalar multiplication
    HOTFISH_CUDASHAREDFN Mat3f& operator *= (float s) { cols[0] *= s; cols[1] *= s; cols[2] *= s; return *this; }
    /// @brief In-place scalar division
    HOTFISH_CUDASHAREDFN Mat3f& operator /= (float s) { cols[0] /= s; cols[1] /= s; cols[2] /= s; return *this; }

private:
    Vec3f cols[3];
};

/// @brief 3x3 matrix multiplication
HOTFISH_CUDASHAREDFN inline Mat3f matmul(const Mat3f& L, const Mat3f& R) {
    return Mat3f(
        L[0][0] * R[0][0] + L[1][0] * R[0][1] + L[2][0] * R[0][2], // r1c1
        L[0][1] * R[0][0] + L[1][1] * R[0][1] + L[2][1] * R[0][2], // r2c1
        L[0][2] * R[0][0] + L[1][2] * R[0][1] + L[2][2] * R[0][2], // r3c1
        L[0][0] * R[1][0] + L[1][0] * R[1][1] + L[2][0] * R[1][2], // r1c2
        L[0][1] * R[1][0] + L[1][1] * R[1][1] + L[2][1] * R[1][2], // r2c2
        L[0][2] * R[1][0] + L[1][2] * R[1][1] + L[2][2] * R[1][2], // r3c2
        L[0][0] * R[2][0] + L[1][0] * R[2][1] + L[2][0] * R[2][2], // r1c3
        L[0][1] * R[2][0] + L[1][1] * R[2][1] + L[2][1] * R[2][2], // r2c3
        L[0][2] * R[2][0] + L[1][2] * R[2][1] + L[2][2] * R[2][2]  // r3c3
    );
}

/// @brief Matrix multiplication
HOTFISH_CUDASHAREDFN inline Mat3f operator*(const Mat3f& L, const Mat3f& R) noexcept {
    return matmul(L, R);
}

/// @brief Matrix multiplication by a scalar
HOTFISH_CUDASHAREDFN inline Mat3f operator*(const Mat3f& M, float s) noexcept {
    return {M[0] * s, M[1] * s, M[2] * s};
}

/// @brief Matrix multiplication by a scalar
HOTFISH_CUDASHAREDFN inline Mat3f operator*(float s, const Mat3f& M) noexcept {
    return {M[0] * s, M[1] * s, M[2] * s};
}

/// @brief Matrix division by a scalar
HOTFISH_CUDASHAREDFN inline Mat3f operator/(const Mat3f& M, float s) noexcept {
    return {M[0] / s, M[1] / s, M[2] / s};
}

/// @brief Matrix left-multiplication of a vector
HOTFISH_CUDASHAREDFN inline Vec3f operator*(const Mat3f& M, const Vec3f& v) {
    return { dot(M.row(0), v), dot(M.row(1), v), dot(M.row(2), v) };
}

/// @brief Matrix right-multiplication of a (row-) vector
HOTFISH_CUDASHAREDFN inline Vec3f operator*(const Vec3f& v, const Mat3f& M) {
    return { dot(M[0], v), dot(M[1], v), dot(M[2], v) };
}

/// @brief Calculate the determinant of a 3x3 matrix
HOTFISH_CUDASHAREDFN inline float det(const Mat3f& M) noexcept {
    float c1 =  (M[1][1] * M[2][2] - M[1][2] * M[2][1]);
    float c2 = -(M[0][1] * M[2][2] - M[0][2] * M[2][0]);
    float c3 =  (M[0][1] * M[1][2] - M[0][2] * M[1][1]);
    return M[0][0] * c1 + M[1][0] * c2 + M[2][0] * c3;
}

/// @brief Calculate the 3x3 inverse, if it exists
/// @param M Matrix for which inverse is calculate
/// @param A On output, either the inverse or the adjoint matrix if the determinant is zero
/// @return `true` if the inverse exists
HOTFISH_CUDASHAREDFN inline bool inverse(const Mat3f& M, Mat3f& A) noexcept {
    A[0][0] =  (M[1][1] * M[2][2] - M[1][2] * M[2][1]);
    A[0][1] = -(M[0][1] * M[2][2] - M[0][2] * M[2][0]);
    A[0][2] =  (M[0][1] * M[1][2] - M[0][2] * M[1][1]);
    A[1][0] = -(M[1][0] * M[2][2] - M[1][2] * M[2][0]);
    A[1][1] =  (M[0][0] * M[2][2] - M[0][2] * M[2][0]);
    A[1][2] = -(M[0][0] * M[1][2] - M[0][2] * M[1][0]);
    A[2][0] =  (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
    A[2][1] = -(M[0][0] * M[2][1] - M[0][1] * M[2][0]);
    A[2][2] =  (M[0][0] * M[1][1] - M[0][1] * M[1][0]);
    float det = M[0][0] * A[0][0] + M[1][0] * A[0][1] + M[2][0] * A[0][2];
    if (std::abs(det) < 1e-12f) return false;
    A /= det;
    return true;
}

/// @brief A four-by-four real matrix, used for affine transforms
struct Mat4f {
    /// Initialize the four matrix columns to zero.
    HOTFISH_CUDASHAREDFN Mat4f() : cols{} {}
    /// @brief Construct from column vectors
    HOTFISH_CUDASHAREDFN Mat4f(const Vec4f& col0, const Vec4f& col1, const Vec4f& col2, const Vec4f& col3)
        : cols{col0, col1, col2, col3} {}
    /// @brief Construct from matrix elements (column-major indexing)
    HOTFISH_CUDASHAREDFN Mat4f(float m00, float m01, float m02, float m03,
                               float m10, float m11, float m12, float m13,
                               float m20, float m21, float m22, float m23,
                               float m30, float m31, float m32, float m33)
        : cols{Vec4f(m00, m01, m02, m03), Vec4f(m10, m11, m12, m13),
               Vec4f(m20, m21, m22, m23), Vec4f(m30, m31, m32, m33)} {}

    /// @brief The identity matrix
    HOTFISH_CUDASHAREDFN static inline Mat4f I() noexcept {
        return Mat4f(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1);
    }

    /// @brief Gets the column at `index`
    HOTFISH_CUDASHAREDFN const Vec4f& operator[](int index) const { return cols[index]; }
    /// @brief Gets the column at `index`
    HOTFISH_CUDASHAREDFN Vec4f& operator[](int index) { return cols[index]; }
    /// @brief Gets the element at column `j`, row `i`
    HOTFISH_CUDASHAREDFN float& operator()(int j, int i) { return cols[j][i]; }
    /// @brief Gets the element at column `j`, row `i`
    HOTFISH_CUDASHAREDFN float operator()(int j, int i) const { return cols[j][i]; }
    /// @brief Gets the `i`'th row
    HOTFISH_CUDASHAREDFN Vec4f row(int i) const {
        return {cols[0][i], cols[1][i], cols[2][i], cols[3][i]};
    }
    /// @brief Returns the transpose of the matrix
    HOTFISH_CUDASHAREDFN Mat4f T() const noexcept { return { row(0), row(1), row(2), row(3) }; }
    /// @brief In-place scalar multiplication
    HOTFISH_CUDASHAREDFN Mat4f& operator *= (float s) { cols[0] *= s; cols[1] *= s; cols[2] *= s; cols[3] *= s; return *this; }
    /// @brief In-place scalar division
    HOTFISH_CUDASHAREDFN Mat4f& operator /= (float s) { cols[0] /= s; cols[1] /= s; cols[2] /= s; cols[3] /= s; return *this; }

private:
    Vec4f cols[4];
};

/// @brief 4x4 matrix multiplication
/// @tparam Mat4 matrix type
template <typename Mat4>
HOTFISH_CUDASHAREDFN inline Mat4 matmul(const Mat4& L, const Mat4& R) {
    return Mat4(
        L[0][0] * R[0][0] + L[1][0] * R[0][1] + L[2][0] * R[0][2] + L[3][0] * R[0][3],  // r1c1
        L[0][1] * R[0][0] + L[1][1] * R[0][1] + L[2][1] * R[0][2] + L[3][1] * R[0][3],  // r2c1
        L[0][2] * R[0][0] + L[1][2] * R[0][1] + L[2][2] * R[0][2] + L[3][2] * R[0][3],  // r3c1
        L[0][3] * R[0][0] + L[1][3] * R[0][1] + L[2][3] * R[0][2] + L[3][3] * R[0][3],  // r4c1
        L[0][0] * R[1][0] + L[1][0] * R[1][1] + L[2][0] * R[1][2] + L[3][0] * R[1][3],  // r1c2
        L[0][1] * R[1][0] + L[1][1] * R[1][1] + L[2][1] * R[1][2] + L[3][1] * R[1][3],  // r2c2
        L[0][2] * R[1][0] + L[1][2] * R[1][1] + L[2][2] * R[1][2] + L[3][2] * R[1][3],  // r3c2
        L[0][3] * R[1][0] + L[1][3] * R[1][1] + L[2][3] * R[1][2] + L[3][3] * R[1][3],  // r4c2
        L[0][0] * R[2][0] + L[1][0] * R[2][1] + L[2][0] * R[2][2] + L[3][0] * R[2][3],  // r1c3
        L[0][1] * R[2][0] + L[1][1] * R[2][1] + L[2][1] * R[2][2] + L[3][1] * R[2][3],  // r2c3
        L[0][2] * R[2][0] + L[1][2] * R[2][1] + L[2][2] * R[2][2] + L[3][2] * R[2][3],  // r3c3
        L[0][3] * R[2][0] + L[1][3] * R[2][1] + L[2][3] * R[2][2] + L[3][3] * R[2][3],  // r4c3
        L[0][0] * R[3][0] + L[1][0] * R[3][1] + L[2][0] * R[3][2] + L[3][0] * R[3][3],  // r1c4
        L[0][1] * R[3][0] + L[1][1] * R[3][1] + L[2][1] * R[3][2] + L[3][1] * R[3][3],  // r2c4
        L[0][2] * R[3][0] + L[1][2] * R[3][1] + L[2][2] * R[3][2] + L[3][2] * R[3][3],  // r3c4
        L[0][3] * R[3][0] + L[1][3] * R[3][1] + L[2][3] * R[3][2] + L[3][3] * R[3][3]   // r4c4
    );
}

/// @brief Matrix multiplication
HOTFISH_CUDASHAREDFN inline Mat4f operator * (const Mat4f& L, const Mat4f& R) noexcept { return matmul(L, R); }

/// @brief Matrix multiplication by a scalar
HOTFISH_CUDASHAREDFN inline Mat4f operator * (const Mat4f& M, float s) noexcept {
    return { M[0] * s, M[1] * s, M[2] * s, M[3] * s };
}

/// @brief Matrix multiplication by a scalar
HOTFISH_CUDASHAREDFN inline Mat4f operator*(float s, const Mat4f& M) noexcept {
    return {M[0] * s, M[1] * s, M[2] * s, M[3] * s};
}

/// @brief Matrix left-multiplication of a vector
HOTFISH_CUDASHAREDFN inline Vec4f operator*(const Mat4f& M, const Vec4f& v) {
    return {dot(M.row(0), v), dot(M.row(1), v), dot(M.row(2), v), dot(M.row(3), v)};
}

/// @brief Matrix right-multiplication of a (row-) vector
HOTFISH_CUDASHAREDFN inline Vec4f operator*(const Vec4f& v, const Mat4f& M) {
    return {dot(M[0], v), dot(M[1], v), dot(M[2], v), dot(M[3], v)};
}

/// @brief Matrix division by a scalar
HOTFISH_CUDASHAREDFN inline Mat4f operator/(const Mat4f& M, float s) noexcept {
    return {M[0] / s, M[1] / s, M[2] / s, M[3] / s};
}

/// @brief Calculates the affine inverse (the inverse assuming the matrix is a
/// standard affine matrix)
///
/// The standard form is:
///    ( R x )
///    ( 0 1 )
/// where R is an orthonormal matrix. If the matrix is not in that form, this
/// function will not return the correct inverse.
/// @tparam Mat4 matrix type
template <typename Mat4>
HOTFISH_CUDASHAREDFN inline Mat4 affineInverse(const Mat4& M) {
    Mat4 R{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) R[j][i] = M[i][j];
    R[3][0] = -(R[0][0] * M[3][0] + R[1][0] * M[3][1] + R[2][0] * M[3][2]);
    R[3][1] = -(R[0][1] * M[3][0] + R[1][1] * M[3][1] + R[2][1] * M[3][2]);
    R[3][2] = -(R[0][2] * M[3][0] + R[1][2] * M[3][1] + R[2][2] * M[3][2]);
    R[3][3] = 1;
    return R;
}

/// @brief Build a 4x4 rotation matrix from a quaternion `(x, y, z, w)`
/// @tparam Mat4 matrix type to construct
template <typename Mat4>
HOTFISH_CUDASHAREDFN inline Mat4 rotationFromQuaternion(float x, float y, float z, float w) {
    // Epsilon here seems large, but the difference between the errors
    // in the "normalized" vector and the original error would be less
    // than float32 precision below this threshold.
    constexpr float eps = 1 / 4096.0f;
    float xx = x * x, yy = y * y, zz = z * z, ww = w * w;
    float n2 = xx + yy + zz + ww;
    if (std::abs(n2 - 1) > eps) {
        float n = std::sqrt(n2);
        xx /= n2, yy /= n2, zz /= n2, ww /= n2;
        x /= n, y /= n, z /= n, w /= n;
    }
    const float s = 2;
    return Mat4(1 - s * (yy + zz), s * (x * y + z * w), s * (x * z - y * w), 0,
                s * (x * y - z * w), 1 - s * (xx + zz), s * (y * z + x * w), 0,
                s * (x * z + y * w), s * (y * z - x * w), 1 - s * (xx + yy), 0,
                0, 0, 0, 1);
}

/// @brief Build a 4x4 rotation matrix from a quaternion `q`
/// @tparam Mat4 matrix type to construct
/// @tparam Vec4 quaternion / vector type
/// @param q the quaternion: `q[3]` should be the scalar component
template <typename Mat4, typename Vec4>
HOTFISH_CUDASHAREDFN inline Mat4 rotationFromQuaternion(const Vec4& q) {
    return rotationFromQuaternion<Mat4>(q[0], q[1], q[2], q[3]);
}

/// @brief Build a 4x4 rotation matrix from a quaternion `q`
/// @param q the quaternion: `q[3]` should be the scalar component
HOTFISH_CUDASHAREDFN inline Mat4f rotationFromQuaternion(const Vec4f& q) {
    return rotationFromQuaternion<Mat4f, Vec4f>(q);
}

/// @brief Build a 4x4 rotation matrix from a quaternion `(x, y, z, s)`
HOTFISH_CUDASHAREDFN inline Mat4f rotationFromQuaternion(float x, float y, float z, float s) {
    return rotationFromQuaternion<Mat4f>(x, y, z, s);
}

/// @brief Build a 4x4 rotation matrix from an axis and an angle in radians
HOTFISH_CUDASHAREDFN inline Mat4f rotationFromAxisAngle(float x, float y, float z, float rads) {
    if (std::abs(rads) < 1e-7)
        return Mat4f::I();
    auto st2 = std::sin(rads / 2);
    auto axis = Vec3f(x, y, z).normalized();
    return rotationFromQuaternion(st2 * axis.x, st2 * axis.y, st2 * axis.z, std::cos(rads / 2));
}

/// @brief Build a 4x4 rotation matrix from Lie algebra coordinates
///
/// The 3x3 rotation submatrix R is
///
///          (  0 -z  y )
///   R = exp{  z  0 -x }
///          ( -y  x  0 )
///
template <typename Mat4>
HOTFISH_CUDASHAREDFN inline Mat4 rotationFromLieCoordinates(float x, float y, float z) {
    constexpr float eps = 1 / 4096.0f;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    float s2 = x2 + y2 + z2;
    if (s2 < eps) return Mat4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    float s = std::sqrt(s2);
    float k = 1 / s2;
    float cos_s = std::cos(s), sin_s = std::sin(s);
    float ccos = 1 - cos_s;
    return Mat4(
        k * (x2 + cos_s * (y2 + z2)), k * (x * y * ccos + s * z * sin_s),
        k * (x * z * ccos - s * y * sin_s), 0,
        k * (x * y * ccos - s * z * sin_s), k * (y2 + cos_s * (x2 + z2)),
        k * (y * z * ccos + s * x * sin_s), 0,
        k * (x * z * ccos + s * y * sin_s), k * (y * z * ccos - s * x * sin_s),
        k * (z2 + cos_s * (x2 + y2)), 0, 0, 0, 0, 1);
}

/// @brief Build a 4x4 rotation matrix from Lie algebra coordinates
///
/// \see rotationFromLieCoordinates<Mat4>
HOTFISH_CUDASHAREDFN inline Mat4f rotationFromLieCoordinates(float x, float y, float z) {
    return rotationFromLieCoordinates<Mat4f>(x, y, z);
}

/// @brief Construct a quaternion from a start position, end position, and origin
template <typename Vec4, typename Vec3>
HOTFISH_CUDASHAREDFN inline Vec4 quaternion(const Vec3& start, const Vec3& end, const Vec3& origin) {
    const float eps = 1e-7;
    float Ax = start[0] - origin[0];
    float Ay = start[1] - origin[1];
    float Az = start[2] - origin[2];
    float Hx = Ax + (end[0] - origin[0]);
    float Hy = Ay + (end[1] - origin[1]);
    float Hz = Az + (end[2] - origin[2]);
    float lenA = std::sqrt(Ax * Ax + Ay * Ay + Az * Az);
    if (std::abs(lenA) < eps) {
        // Start is at the origin, no amount of rotation will make the ends
        // meet.
        return Vec4(0, 0, 0, 1);
    }
    Ax /= lenA;
    Ay /= lenA;
    Az /= lenA;
    float len = std::sqrt(Hx * Hx + Hy * Hy + Hz * Hz);
    if (std::abs(len) < eps) {
        // Start and end must be antiparallel, need to find a perpendicular
        // vector. We try to be somewhat consistent in how we do this, but there
        // are infinitely many solutions.
        float aAx = std::abs(Ax), aAy = std::abs(Ay), aAz = std::abs(Az);
        float px, py, pz;
        if (aAx < aAy) {
            if (aAx < aAz)
                px = 1, py = 0, pz = 0;
            else
                px = 0, py = 0, pz = 1;
        } else {
            if (aAy < aAz)
                px = 0, py = 1, pz = 0;
            else
                px = 0, py = 0, pz = 1;
        }
        float dot = px * Ax + py * Ay + pz * Az;
        px -= dot * Ax, py -= dot * Ay, pz -= dot * Az;
        len = px * px + py * py + pz * pz;
        return Vec4(px, py, pz, 0);
    }
    Hx /= len;
    Hy /= len;
    Hz /= len;
    float w = Hx * Ax + Hy * Ay + Hz * Az;
    float Rx = Ay * Hz - Az * Hy;
    float Ry = Az * Hx - Ax * Hz;
    float Rz = Ax * Hy - Ay * Hx;
    return Vec4(Rx, Ry, Rz, w);
}

/// @brief Construct a quaternion from a start position, end position, and origin
HOTFISH_CUDASHAREDFN inline Vec4f quaternion(const Vec3f& start, const Vec3f& end, const Vec3f& origin) {
    return quaternion<Vec4f, Vec3f>(start, end, origin);
}

/// @brief Construct a quaternion from an axis and a rotation angle
template <typename Vec4, typename Vec3>
HOTFISH_CUDASHAREDFN inline Vec4 quaternion(const Vec3& axis, float angle) {
    auto n = float(
        std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]));
    auto c = std::cos(angle / 2);
    auto s = std::sin(angle / 2);
    return Vec4(axis[0] * s / n, axis[1] * s / n, axis[2] * s / n, c);
}

/// @brief Construct a quaternion from an axis and a rotation angle
HOTFISH_CUDASHAREDFN inline Vec4f quaternion(const Vec3f& axis, float angle) noexcept {
    return quaternion<Vec4f, Vec3f>(axis, angle);
}

/// @brief Conjugate a quaternion represented as a `Vec4f`
/// @return A `Vec4f` with the sign of the x, y, and z components flipped
HOTFISH_CUDASHAREDFN inline Vec4f conj(const Vec4f& q) noexcept {
    return { -q.x, -q.y, -q.z, q.w };
}

/// @brief Quaternion multiplication
HOTFISH_CUDASHAREDFN inline Vec4f operator * (const Vec4f& q1, const Vec4f& q2) {
    return {q1.w * q2.w - q1.x * q2.x - q1.y * q2.y - q1.z * q2.z,
            q1.w * q2.x + q1.x * q2.w + q1.y * q2.z - q1.x * q2.y,
            q1.w * q2.y + q1.y * q2.w + q1.z - q2.x - q1.x * q2.z,
            q1.w * q2.z + q1.z * q2.w + q1.x * q2.y - q1.y * q2.x};
}

/// @brief Rotate a `Vec3f` by a quaternion represented as a `Vec4f`
HOTFISH_CUDASHAREDFN inline Vec3f qrot(const Vec4f& q, const Vec3f& x) noexcept {
    auto p = q * Vec4f(x, 0) * conj(q);
    return {p.x, p.y, p.z};
}

/// @brief Translate a 4x4 matrix
template <typename Mat4>
HOTFISH_CUDASHAREDFN inline Mat4 translate(const Mat4& mat, float x, float y, float z) {
    return Mat4(mat[0][0] + mat[0][3] * x, mat[0][1] + mat[0][3] * y,
                mat[0][2] + mat[0][3] * z, mat[0][3], mat[1][0] + mat[1][3] * x,
                mat[1][1] + mat[1][3] * y, mat[1][2] + mat[1][3] * z, mat[1][3],
                mat[2][0] + mat[2][3] * x, mat[2][1] + mat[2][3] * y,
                mat[2][2] + mat[2][3] * z, mat[2][3], mat[3][0] + mat[3][3] * x,
                mat[3][1] + mat[3][3] * y, mat[3][2] + mat[3][3] * z,
                mat[3][3]);
}

/// @brief Integer 2-vector (a pair of indices)
struct Vec2i {
    /// @brief First index
    int32_t i0;
    /// @brief Second index
    int32_t i1;

    /// @brief Access the `idx`th element
    HOTFISH_CUDASHAREDFN int32_t& operator[](int idx) { return (&i0)[idx]; }
    /// @brief Access the `idx`th element
    HOTFISH_CUDASHAREDFN const int32_t& operator[](int idx) const { return (&i0)[idx]; }
};

/// @brief equality comparison
HOTFISH_CUDASHAREDFN inline bool operator == (const Vec2i& a, const Vec2i& b) { return a.i0 == b.i0 && a.i1 == b.i1; }

/// @brief Integer 3-vector (a triple of indices)
struct Vec3i {
    /// @brief First index
    int32_t i0;
    /// @brief Second index
    int32_t i1;
    /// @brief Third index
    int32_t i2;

    /// @brief Access the `idx`th element
    HOTFISH_CUDASHAREDFN int32_t& operator[](int idx) { return (&i0)[idx]; }
    /// @brief Access the `idx`th element
    HOTFISH_CUDASHAREDFN const int32_t& operator[](int idx) const { return (&i0)[idx]; }
};

/// @brief equality comparison
HOTFISH_CUDASHAREDFN inline bool operator==(const Vec3i& a, const Vec3i& b) {
    return a.i0 == b.i0 && a.i1 == b.i1 && a.i2 == b.i2;
}

/// @brief Element of \f$\mathrm{GL}(2, \mathbb F_p)\f$ used for hashing ordered structures
struct GL2Fp {
    static constexpr uint64_t p = (1ull<<61) - 1;  ///< Modulus \f$p\f$
    uint64_t m[2][2] = {};                         ///< Matrix entries

    /// Initialize all coefficients of the planar transform to zero.
    HOTFISH_CUDASHAREDFN GL2Fp() : m{} {}
    HOTFISH_CUDASHAREDFN GL2Fp(const GL2Fp&) = default;                 ///< Copy constructor
    HOTFISH_CUDASHAREDFN GL2Fp(GL2Fp&&) noexcept = default;             ///< Move constructor
    HOTFISH_CUDASHAREDFN GL2Fp& operator =(const GL2Fp&) = default;     ///< Copy assignment
    HOTFISH_CUDASHAREDFN GL2Fp& operator =(GL2Fp&&) noexcept = default; ///< Move assignment

    /// @brief The identity matrix
    HOTFISH_CUDASHAREDFN static inline GL2Fp I() noexcept { return GL2Fp(1,0,0,1); }

    /// @brief Construct with matrix elements
    /// @param m11 
    /// @param m12 
    /// @param m21 
    /// @param m22 
    HOTFISH_CUDASHAREDFN GL2Fp(uint64_t m11, uint64_t m12, uint64_t m21, uint64_t m22) {
        m[0][0] = m11;
        m[0][1] = m12;
        m[1][0] = m21;
        m[1][1] = m22;
    }

    /// @brief Multiply two elements of the group
    friend HOTFISH_CUDASHAREDFN GL2Fp operator * (const GL2Fp& A, const GL2Fp& B) {
        GL2Fp X;
        // col-major for consistency with GL conventions above
        X.m[0][0] = addmod(mulmod(A.m[0][0], B.m[0][0]), mulmod(A.m[1][0], B.m[0][1]));
        X.m[1][0] = addmod(mulmod(A.m[0][0], B.m[1][0]), mulmod(A.m[1][0], B.m[1][1]));
        X.m[0][1] = addmod(mulmod(A.m[0][1], B.m[0][0]), mulmod(A.m[1][1], B.m[0][1]));
        X.m[1][1] = addmod(mulmod(A.m[0][1], B.m[1][0]), mulmod(A.m[1][1], B.m[1][1]));
        return X;
    }

    /// @brief Multiply by a scalar in \f$\mathbb F_p\f$
    friend HOTFISH_CUDASHAREDFN GL2Fp operator*(const GL2Fp& A, uint64_t s) {
        return {mulmod(A.m[0][0], s), mulmod(A.m[0][1], s),
                mulmod(A.m[1][0], s), mulmod(A.m[1][1], s)};
    }

    /// @brief Multiply by a scalar in \f$\mathbb F_p\f$
    friend HOTFISH_CUDASHAREDFN GL2Fp operator*(uint64_t s, const GL2Fp& A) { return A * s; }

    /// @brief Equality comparison
    inline HOTFISH_CUDASHAREDFN bool operator==(const GL2Fp& M) {
        return m[0][0] == M.m[0][0] && m[0][1] == M.m[0][1] &&
               m[1][0] == M.m[1][0] && m[1][1] == M.m[1][1];
    }

    /// @brief Inequality comparison
    inline HOTFISH_CUDASHAREDFN bool operator !=(const GL2Fp& M) { return !(*this == M); }

    /// @brief Compute the inverse matrix
    inline HOTFISH_CUDASHAREDFN GL2Fp inverse() const {
        uint64_t ad = mulmod(m[0][0], m[1][1]);
        uint64_t bc = mulmod(m[1][0], m[0][1]);
        uint64_t det = addmod(ad, p - bc);
        uint64_t invdet = invmod(det);
        return invdet * GL2Fp(m[1][1], p - m[0][1], p - m[1][0], m[0][0]);
    }

private:
    static inline HOTFISH_CUDASHAREDFN uint64_t mulmod(uint64_t a, uint64_t b) {
        uint128 t = mul(a, b);
        uint64_t hi = (t.high << 3) | (t.low >> 61);
        uint64_t x = hi + (t.low & p);
        return (x & p) + (x >> 61); // we can't have a*b = p, so a fold is sufficient
    }

    static inline HOTFISH_CUDASHAREDFN uint64_t addmod(uint64_t a, uint64_t b) {
        uint64_t x = a + b;
        x = (x & p) + (x >> 61);
        return (x == p) ? 0 : x;
    }

    static inline HOTFISH_CUDASHAREDFN uint64_t invmod(uint64_t a) {
        // optimization: all bits are set except the second one
        uint64_t base = a;
        uint64_t res = base;
        base = mulmod(base, base);
        for (int i = 2; i < 61; ++i) {
            base = mulmod(base, base);
            res = mulmod(res, base);
        }
        // now we have a^(p-2), and a * a^(p-2) = a^(p-1) = 1 (mod p) by FLT
        return res;
    }
};

/// @brief Compute the inverse of an element of \f$\mathrm{GL}(2, \mathbb F_p)\f$
inline HOTFISH_CUDASHAREDFN GL2Fp inverse(const GL2Fp& M) { return M.inverse(); }

} // namespace linalg
} // namespace hotfish

namespace std {

/// @brief Hash for Vec2i
template<> struct hash<hotfish::linalg::Vec2i> {
    /// @brief Get a hash code
    std::size_t operator()(const hotfish::linalg::Vec2i& v) const {
        auto h = std::hash<int>();
        std::size_t seed = 0;
        seed ^= h(v.i1) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h(v.i0) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

/// @brief Hash for Vec3i
template <> struct hash<hotfish::linalg::Vec3i> {
    /// @brief Get a hash code
    std::size_t operator()(const hotfish::linalg::Vec3i& v) const {
        auto h = std::hash<int>();
        std::size_t seed = 0;
        seed ^= h(v.i2) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h(v.i1) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h(v.i0) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

/// @brief Hash for GL2Fp
template <> struct hash<hotfish::linalg::GL2Fp> {
    /// @brief Get a hash code
    std::size_t operator()(const hotfish::linalg::GL2Fp& M) const {
        auto h = std::hash<int>();
        std::size_t seed = 0;
        seed ^= h(M.m[1][1]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h(M.m[1][0]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h(M.m[0][1]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h(M.m[0][0]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

}  // namespace std

#endif // INC_HOTFISH_LINALG_HPP
