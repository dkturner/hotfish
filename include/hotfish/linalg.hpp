// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Vector, matrix, and coordinate utilities for CPU and GPU code.

#ifndef INC_HOTFISH_LINALG_HPP
#define INC_HOTFISH_LINALG_HPP

#include <cmath>
#include <limits>
#include <stdexcept>
#include <hotfish/platform.hpp>

namespace hotfish {

/**
 * \namespace hotfish::linalg
 * \brief Implements basic linear algebra classes compatible with GLM / GLSL
 * 
 * These classes are used internally for the hotfish implementation, but may also be used
 * as a lightweight replacement for GLM or Eigen classes.
 * For matrix composition and quaternion rotation, see [Place a point and a direction in world space](transforms.md).
 * 
 */
namespace linalg {


/// @brief A 2-vector over the field `F`
///
/// The coordinates may be any type with field arithmetic: float for Vec2f, which derives from Vec2<float>,
/// or for instance a symbolic expression. Arithmetic on generic vectors gives generic vectors.
/// @tparam F scalar type
template <typename F>
struct Vec2 {
    /// Default-initialize both coordinates.
    Vec2() = default;
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    HOTFISH_CUDASHAREDFN Vec2(const F& x, const F& y) : x(x), y(y) {}
    /// @brief Index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN F& operator[](int idx) { return (&x)[idx]; }
    /// @brief Read-only index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN const F& operator[](int idx) const { return (&x)[idx]; }

    /// @brief x-coordinate
    F x;
    /// @brief y-coordinate
    F y;

    /// @brief Vector addition
    HOTFISH_CUDASHAREDFN friend Vec2 operator+(const Vec2& a, const Vec2& b) { return {a.x + b.x, a.y + b.y}; }
    /// @brief Vector subtraction
    HOTFISH_CUDASHAREDFN friend Vec2 operator-(const Vec2& a, const Vec2& b) { return {a.x - b.x, a.y - b.y}; }
    /// @brief Unary negation
    HOTFISH_CUDASHAREDFN friend Vec2 operator-(const Vec2& v) { return {-v.x, -v.y}; }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec2 operator*(const Vec2& v, const F& s) { return {v.x * s, v.y * s}; }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec2 operator*(const F& s, const Vec2& v) { return {s * v.x, s * v.y}; }
    /// @brief Scalar division
    HOTFISH_CUDASHAREDFN friend Vec2 operator/(const Vec2& v, const F& s) { return {v.x / s, v.y / s}; }
};

/// @brief A 3-vector over the field `F`
///
/// \see Vec2 for the requirements on `F`.
/// @tparam F scalar type
template <typename F>
struct Vec3 {
    /// Default-initialize the three coordinates.
    Vec3() = default;
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    /// @param z z-coordinate
    HOTFISH_CUDASHAREDFN Vec3(const F& x, const F& y, const F& z) : x(x), y(y), z(z) {}
    /// @brief Index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN F& operator[](int idx) { return (&x)[idx]; }
    /// @brief Read-only index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN const F& operator[](int idx) const { return (&x)[idx]; }

    /// @brief x-coordinate
    F x;
    /// @brief y-coordinate
    F y;
    /// @brief z-coordinate
    F z;

    /// @brief Vector addition
    HOTFISH_CUDASHAREDFN friend Vec3 operator+(const Vec3& a, const Vec3& b) {
        return {a.x + b.x, a.y + b.y, a.z + b.z};
    }
    /// @brief Vector subtraction
    HOTFISH_CUDASHAREDFN friend Vec3 operator-(const Vec3& a, const Vec3& b) {
        return {a.x - b.x, a.y - b.y, a.z - b.z};
    }
    /// @brief Unary negation
    HOTFISH_CUDASHAREDFN friend Vec3 operator-(const Vec3& v) { return {-v.x, -v.y, -v.z}; }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec3 operator*(const Vec3& v, const F& s) { return {v.x * s, v.y * s, v.z * s}; }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec3 operator*(const F& s, const Vec3& v) { return {s * v.x, s * v.y, s * v.z}; }
    /// @brief Scalar division
    HOTFISH_CUDASHAREDFN friend Vec3 operator/(const Vec3& v, const F& s) { return {v.x / s, v.y / s, v.z / s}; }
};

/// @brief A 4-vector over the field `F`
///
/// A 4-vector also holds a quaternion as (x, y, z, w), with w the scalar part: the product of two
/// 4-vectors is their quaternion product. \see Vec2 for the requirements on `F`.
/// @tparam F scalar type
template <typename F>
struct Vec4 {
    /// Default-initialize the four coordinates.
    Vec4() = default;
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    /// @param z z-coordinate
    /// @param w w-coordinate
    HOTFISH_CUDASHAREDFN Vec4(const F& x, const F& y, const F& z, const F& w) : x(x), y(y), z(z), w(w) {}
    /// @brief Construct from a 3-vector and a w-coordinate
    /// @param v3 3-vector
    /// @param w w-coordinate
    HOTFISH_CUDASHAREDFN Vec4(const Vec3<F>& v3, const F& w) : x(v3.x), y(v3.y), z(v3.z), w(w) {}
    /// @brief Index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN F& operator[](int idx) { return (&x)[idx]; }
    /// @brief Read-only index-based access to coordinates
    /// @param idx Zero-based index
    /// @return The `idx`'th coordinate
    HOTFISH_CUDASHAREDFN const F& operator[](int idx) const { return (&x)[idx]; }

    /// @brief x-coordinate
    F x;
    /// @brief y-coordinate
    F y;
    /// @brief z-coordinate
    F z;
    /// @brief w-coordinate
    F w;

    /// @brief Vector addition
    HOTFISH_CUDASHAREDFN friend Vec4 operator+(const Vec4& a, const Vec4& b) {
        return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
    }
    /// @brief Vector subtraction
    HOTFISH_CUDASHAREDFN friend Vec4 operator-(const Vec4& a, const Vec4& b) {
        return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
    }
    /// @brief Unary negation
    HOTFISH_CUDASHAREDFN friend Vec4 operator-(const Vec4& v) { return {-v.x, -v.y, -v.z, -v.w}; }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec4 operator*(const Vec4& v, const F& s) {
        return {v.x * s, v.y * s, v.z * s, v.w * s};
    }
    /// @brief Scalar multiplication
    HOTFISH_CUDASHAREDFN friend Vec4 operator*(const F& s, const Vec4& v) {
        return {s * v.x, s * v.y, s * v.z, s * v.w};
    }
    /// @brief Scalar division
    HOTFISH_CUDASHAREDFN friend Vec4 operator/(const Vec4& v, const F& s) {
        return {v.x / s, v.y / s, v.z / s, v.w / s};
    }
    /// @brief Quaternion product: the rotation that applies `b` and then `a`
    HOTFISH_CUDASHAREDFN friend Vec4 operator*(const Vec4& a, const Vec4& b) {
        return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
    }
};

/// @brief Calculates the dot product of two vectors
template <typename F>
HOTFISH_CUDASHAREDFN inline F dot(const Vec2<F>& a, const Vec2<F>& b) {
    return a.x * b.x + a.y * b.y;
}

/// @brief Calculates the dot product of two vectors
template <typename F>
HOTFISH_CUDASHAREDFN inline F dot(const Vec3<F>& a, const Vec3<F>& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

/// @brief Calculates the dot product of two vectors
template <typename F>
HOTFISH_CUDASHAREDFN inline F dot(const Vec4<F>& a, const Vec4<F>& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

/// @brief Calculates the cross product of two vectors
template <typename F>
HOTFISH_CUDASHAREDFN inline Vec3<F> cross(const Vec3<F>& a, const Vec3<F>& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

/// @brief Conjugate a quaternion held in a 4-vector
/// @return The quaternion with the signs of the x, y, and z components flipped
template <typename F>
HOTFISH_CUDASHAREDFN inline Vec4<F> conj(const Vec4<F>& q) {
    return {-q.x, -q.y, -q.z, q.w};
}

/// @brief Rotate a 3-vector by a unit quaternion held in a 4-vector
template <typename F>
HOTFISH_CUDASHAREDFN inline Vec3<F> qrot(const Vec4<F>& q, const Vec3<F>& v) {
    const Vec3<F> axis(q.x, q.y, q.z);
    const Vec3<F> t = cross(axis, v) * F(2);
    return v + q.w * t + cross(axis, t);
}

/// @brief A 2-vector of floats
struct Vec2f : Vec2<float> {
    /// Initialize both vector components to zero.
    HOTFISH_CUDASHAREDFN Vec2f() : Vec2<float>(0, 0) {}
    /// @brief Initialize all coordinates with the same value
    /// @param k Value for x and y
    HOTFISH_CUDASHAREDFN Vec2f(float k) : Vec2<float>(k, k) {}
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    HOTFISH_CUDASHAREDFN Vec2f(float x, float y) : Vec2<float>(x, y) {}
    /// @brief Convert from a generic vector of floats
    HOTFISH_CUDASHAREDFN Vec2f(const Vec2<float>& v) : Vec2<float>(v) {}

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

/// @brief A 3-vector of floats
struct Vec3f : Vec3<float> {
    /// Initialize all three vector components to zero.
    HOTFISH_CUDASHAREDFN Vec3f() : Vec3<float>(0, 0, 0) {}
    /// @brief Initialize all coordinates with the same value
    /// @param k Value for x, y and z
    HOTFISH_CUDASHAREDFN Vec3f(float k) : Vec3<float>(k, k, k) {}
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    /// @param z z-coordinate
    HOTFISH_CUDASHAREDFN Vec3f(float x, float y, float z) : Vec3<float>(x, y, z) {}
    /// @brief Convert from a generic vector of floats
    HOTFISH_CUDASHAREDFN Vec3f(const Vec3<float>& v) : Vec3<float>(v) {}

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

/// @brief A 4-vector of floats
struct Vec4f : Vec4<float> {
    /// Initialize all four vector components to zero.
    HOTFISH_CUDASHAREDFN Vec4f() : Vec4<float>(0, 0, 0, 0) {}
    /// @brief Initialize all coordinates with the same value
    /// @param k Value for x, y, z and w
    HOTFISH_CUDASHAREDFN Vec4f(float k) : Vec4<float>(k, k, k, k) {}
    /// @brief Initialize explicitly
    /// @param x x-coordinate
    /// @param y y-coordinate
    /// @param z z-coordinate
    /// @param w w-coordinate
    HOTFISH_CUDASHAREDFN Vec4f(float x, float y, float z, float w) : Vec4<float>(x, y, z, w) {}
    /// @brief Construct from a 3-vector and a w-coordinate
    /// @param v3 3-vector
    /// @param w w-coordinate
    HOTFISH_CUDASHAREDFN Vec4f(const Vec3f& v3, float w = 1) : Vec4<float>(v3, w) {}
    /// @brief Convert from a generic vector of floats
    HOTFISH_CUDASHAREDFN Vec4f(const Vec4<float>& v) : Vec4<float>(v) {}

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
    /// @brief Unary negation
    HOTFISH_CUDASHAREDFN Vec4f operator-() const noexcept { return {-x, -y, -z, -w}; }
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

/// @brief A three-by-three matrix over the field `F`, stored by columns
///
/// \see Vec2 for the requirements on `F`.
/// @tparam F scalar type
/// @tparam Column column vector type: Vec3<F>, or Vec3f for Mat3f
template <typename F, typename Column = Vec3<F>>
struct Mat3 {
    /// Value-initialize the three matrix columns, which sets float columns to zero.
    HOTFISH_CUDASHAREDFN Mat3() : cols{} {}
    /// @brief Construct from column vectors
    HOTFISH_CUDASHAREDFN Mat3(const Column& col0, const Column& col1, const Column& col2)
        : cols{col0, col1, col2} {}
    /// @brief Gets the column at `j`
    HOTFISH_CUDASHAREDFN const Column& operator[](int j) const { return cols[j]; }
    /// @brief Gets the column at `j`
    HOTFISH_CUDASHAREDFN Column& operator[](int j) { return cols[j]; }
    /// @brief Gets the element at column `j`, row `i`
    HOTFISH_CUDASHAREDFN F& operator()(int j, int i) { return cols[j][i]; }
    /// @brief Gets the element at column `j`, row `i`
    HOTFISH_CUDASHAREDFN const F& operator()(int j, int i) const { return cols[j][i]; }
    /// @brief Gets the `i`'th row
    HOTFISH_CUDASHAREDFN Column row(int i) const { return {cols[0][i], cols[1][i], cols[2][i]}; }

    /// @brief Matrix left-multiplication of a vector
    HOTFISH_CUDASHAREDFN friend Column operator*(const Mat3& M, const Vec3<F>& v) {
        return M.cols[0] * v.x + M.cols[1] * v.y + M.cols[2] * v.z;
    }
    /// @brief Matrix multiplication
    HOTFISH_CUDASHAREDFN friend Mat3 operator*(const Mat3& L, const Mat3& R) {
        // Cast the columns so that Mat3f's column type cannot select a float overload.
        return {L * static_cast<const Vec3<F>&>(R.cols[0]), L * static_cast<const Vec3<F>&>(R.cols[1]),
                L * static_cast<const Vec3<F>&>(R.cols[2])};
    }

protected:
    Column cols[3]; ///< Matrix columns
};

/// @brief A three-by-three real matrix
struct Mat3f : Mat3<float, Vec3f> {
    /// Initialize the three matrix columns to zero.
    HOTFISH_CUDASHAREDFN Mat3f() {}
    /// @brief Construct from column vectors
    HOTFISH_CUDASHAREDFN Mat3f(const Vec3f& col0, const Vec3f& col1, const Vec3f& col2)
        : Mat3<float, Vec3f>(col0, col1, col2) {}
    /// @brief Construct from matrix elements (column-major indexing)
    HOTFISH_CUDASHAREDFN Mat3f(float m00, float m01, float m02,
                               float m10, float m11, float m12,
                               float m20, float m21, float m22)
        : Mat3<float, Vec3f>(Vec3f(m00, m01, m02), Vec3f(m10, m11, m12), Vec3f(m20, m21, m22)) {}
    /// @brief Convert from a generic matrix of floats
    HOTFISH_CUDASHAREDFN Mat3f(const Mat3<float, Vec3f>& m) : Mat3<float, Vec3f>(m) {}
    /// @brief The identity matrix
    HOTFISH_CUDASHAREDFN static inline Mat3f I() noexcept {
        return Mat3f(1, 0, 0, 0, 1, 0, 0, 0, 1);
    }
    /// @brief Returns the transpose of the matrix
    HOTFISH_CUDASHAREDFN Mat3f T() const noexcept { return {row(0), row(1), row(2)}; }
    /// @brief In-place scalar multiplication
    HOTFISH_CUDASHAREDFN Mat3f& operator *= (float s) { cols[0] *= s; cols[1] *= s; cols[2] *= s; return *this; }
    /// @brief In-place scalar division
    HOTFISH_CUDASHAREDFN Mat3f& operator /= (float s) { cols[0] /= s; cols[1] /= s; cols[2] /= s; return *this; }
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

/// @brief A four-by-four matrix over the field `F`, stored by columns
///
/// \see Vec2 for the requirements on `F`.
/// @tparam F scalar type
/// @tparam Column column vector type: Vec4<F>, or Vec4f for Mat4f
template <typename F, typename Column = Vec4<F>>
struct Mat4 {
    /// Value-initialize the four matrix columns, which sets float columns to zero.
    HOTFISH_CUDASHAREDFN Mat4() : cols{} {}
    /// @brief Construct from column vectors
    HOTFISH_CUDASHAREDFN Mat4(const Column& col0, const Column& col1, const Column& col2, const Column& col3)
        : cols{col0, col1, col2, col3} {}
    /// @brief Gets the column at `index`
    HOTFISH_CUDASHAREDFN const Column& operator[](int index) const { return cols[index]; }
    /// @brief Gets the column at `index`
    HOTFISH_CUDASHAREDFN Column& operator[](int index) { return cols[index]; }
    /// @brief Gets the element at column `j`, row `i`
    HOTFISH_CUDASHAREDFN F& operator()(int j, int i) { return cols[j][i]; }
    /// @brief Gets the element at column `j`, row `i`
    HOTFISH_CUDASHAREDFN const F& operator()(int j, int i) const { return cols[j][i]; }
    /// @brief Gets the `i`'th row
    HOTFISH_CUDASHAREDFN Column row(int i) const { return {cols[0][i], cols[1][i], cols[2][i], cols[3][i]}; }

    /// @brief Matrix left-multiplication of a vector
    HOTFISH_CUDASHAREDFN friend Column operator*(const Mat4& M, const Vec4<F>& v) {
        return M.cols[0] * v.x + M.cols[1] * v.y + M.cols[2] * v.z + M.cols[3] * v.w;
    }
    /// @brief Matrix multiplication
    HOTFISH_CUDASHAREDFN friend Mat4 operator*(const Mat4& L, const Mat4& R) {
        // Cast the columns so that Mat4f's column type cannot select a float overload.
        return {L * static_cast<const Vec4<F>&>(R.cols[0]), L * static_cast<const Vec4<F>&>(R.cols[1]),
                L * static_cast<const Vec4<F>&>(R.cols[2]), L * static_cast<const Vec4<F>&>(R.cols[3])};
    }

protected:
    Column cols[4]; ///< Matrix columns
};

/// @brief A four-by-four real matrix, used for affine transforms
struct Mat4f : Mat4<float, Vec4f> {
    /// Initialize the four matrix columns to zero.
    HOTFISH_CUDASHAREDFN Mat4f() {}
    /// @brief Construct from column vectors
    HOTFISH_CUDASHAREDFN Mat4f(const Vec4f& col0, const Vec4f& col1, const Vec4f& col2, const Vec4f& col3)
        : Mat4<float, Vec4f>(col0, col1, col2, col3) {}
    /// @brief Construct from matrix elements (column-major indexing)
    HOTFISH_CUDASHAREDFN Mat4f(float m00, float m01, float m02, float m03,
                               float m10, float m11, float m12, float m13,
                               float m20, float m21, float m22, float m23,
                               float m30, float m31, float m32, float m33)
        : Mat4<float, Vec4f>(Vec4f(m00, m01, m02, m03), Vec4f(m10, m11, m12, m13),
                             Vec4f(m20, m21, m22, m23), Vec4f(m30, m31, m32, m33)) {}
    /// @brief Convert from a generic matrix of floats
    HOTFISH_CUDASHAREDFN Mat4f(const Mat4<float, Vec4f>& m) : Mat4<float, Vec4f>(m) {}

    /// @brief The identity matrix
    HOTFISH_CUDASHAREDFN static inline Mat4f I() noexcept {
        return Mat4f(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1);
    }
    /// @brief Returns the transpose of the matrix
    HOTFISH_CUDASHAREDFN Mat4f T() const noexcept { return { row(0), row(1), row(2), row(3) }; }
    /// @brief In-place scalar multiplication
    HOTFISH_CUDASHAREDFN Mat4f& operator *= (float s) { cols[0] *= s; cols[1] *= s; cols[2] *= s; cols[3] *= s; return *this; }
    /// @brief In-place scalar division
    HOTFISH_CUDASHAREDFN Mat4f& operator /= (float s) { cols[0] /= s; cols[1] /= s; cols[2] /= s; cols[3] /= s; return *this; }
};

/// @brief 4x4 matrix multiplication
/// @tparam Matrix matrix type
template <typename Matrix>
HOTFISH_CUDASHAREDFN inline Matrix matmul(const Matrix& L, const Matrix& R) {
    return Matrix(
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
/// @tparam Matrix matrix type
template <typename Matrix>
HOTFISH_CUDASHAREDFN inline Matrix affineInverse(const Matrix& M) {
    Matrix R{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) R[j][i] = M[i][j];
    R[3][0] = -(R[0][0] * M[3][0] + R[1][0] * M[3][1] + R[2][0] * M[3][2]);
    R[3][1] = -(R[0][1] * M[3][0] + R[1][1] * M[3][1] + R[2][1] * M[3][2]);
    R[3][2] = -(R[0][2] * M[3][0] + R[1][2] * M[3][1] + R[2][2] * M[3][2]);
    R[3][3] = 1;
    return R;
}

/// @brief Build a 4x4 rotation matrix from a quaternion `(x, y, z, w)`
/// Nonzero quaternions are normalized. The all-zero quaternion gives the identity.
/// @tparam Matrix matrix type to construct
template <typename Matrix>
HOTFISH_CUDASHAREDFN inline Matrix rotationFromQuaternion(float x, float y, float z, float w) {
    float n2 = x * x + y * y + z * z + w * w;
    if (n2 < std::numeric_limits<float>::min() || !std::isfinite(n2)) {
        // Rescale if squaring the components underflowed or overflowed.
        const float peak = std::fmax(std::fmax(std::abs(x), std::abs(y)), std::fmax(std::abs(z), std::abs(w)));
        if (peak == 0) {
            w = 1;
        } else {
            x /= peak, y /= peak, z /= peak, w /= peak;
        }
        n2 = x * x + y * y + z * z + w * w;
    }
    // Normalize the quadratic terms even for nearly unit inputs to avoid accumulating scale.
    const float s = 2 / n2;
    const float xx = x * x, yy = y * y, zz = z * z;
    return Matrix(1 - s * (yy + zz), s * (x * y + z * w), s * (x * z - y * w), 0,
                s * (x * y - z * w), 1 - s * (xx + zz), s * (y * z + x * w), 0,
                s * (x * z + y * w), s * (y * z - x * w), 1 - s * (xx + yy), 0,
                0, 0, 0, 1);
}

/// @brief Build a 4x4 rotation matrix from a quaternion `q`
/// @tparam Matrix matrix type to construct
/// @tparam Quaternion quaternion / vector type
/// @param q the quaternion: `q[3]` should be the scalar component
template <typename Matrix, typename Quaternion>
HOTFISH_CUDASHAREDFN inline Matrix rotationFromQuaternion(const Quaternion& q) {
    return rotationFromQuaternion<Matrix>(q[0], q[1], q[2], q[3]);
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
    if (rads == 0)
        return Mat4f::I();
    // Scale before normalizing so very small or large axes give the same rotation.
    const float peak = std::fmax(std::abs(x), std::fmax(std::abs(y), std::abs(z)));
    if (peak == 0)
        return Mat4f::I();
    auto st2 = std::sin(rads / 2);
    auto axis = Vec3f(x / peak, y / peak, z / peak).normalized();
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
template <typename Matrix>
HOTFISH_CUDASHAREDFN inline Matrix rotationFromLieCoordinates(float x, float y, float z) {
    constexpr float eps = 1 / 4096.0f;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    float s2 = x2 + y2 + z2;
    if (s2 < eps) return Matrix(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    float s = std::sqrt(s2);
    float k = 1 / s2;
    float cos_s = std::cos(s), sin_s = std::sin(s);
    float ccos = 1 - cos_s;
    return Matrix(
        k * (x2 + cos_s * (y2 + z2)), k * (x * y * ccos + s * z * sin_s),
        k * (x * z * ccos - s * y * sin_s), 0,
        k * (x * y * ccos - s * z * sin_s), k * (y2 + cos_s * (x2 + z2)),
        k * (y * z * ccos + s * x * sin_s), 0,
        k * (x * z * ccos + s * y * sin_s), k * (y * z * ccos - s * x * sin_s),
        k * (z2 + cos_s * (x2 + y2)), 0, 0, 0, 0, 1);
}

/// @brief Build a 4x4 rotation matrix from Lie algebra coordinates
///
/// \see rotationFromLieCoordinates<Matrix>
HOTFISH_CUDASHAREDFN inline Mat4f rotationFromLieCoordinates(float x, float y, float z) {
    return rotationFromLieCoordinates<Mat4f>(x, y, z);
}

/// @brief Construct a quaternion from a start position, end position, and origin
template <typename Quaternion, typename Vector>
HOTFISH_CUDASHAREDFN inline Quaternion quaternion(const Vector& start, const Vector& end, const Vector& origin) {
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
        return Quaternion(0, 0, 0, 1);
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
        return Quaternion(px, py, pz, 0);
    }
    Hx /= len;
    Hy /= len;
    Hz /= len;
    float w = Hx * Ax + Hy * Ay + Hz * Az;
    float Rx = Ay * Hz - Az * Hy;
    float Ry = Az * Hx - Ax * Hz;
    float Rz = Ax * Hy - Ay * Hx;
    return Quaternion(Rx, Ry, Rz, w);
}

/// @brief Construct a quaternion from a start position, end position, and origin
HOTFISH_CUDASHAREDFN inline Vec4f quaternion(const Vec3f& start, const Vec3f& end, const Vec3f& origin) {
    return quaternion<Vec4f, Vec3f>(start, end, origin);
}

/// @brief Construct a quaternion from an axis and a rotation angle
template <typename Quaternion, typename Vector>
HOTFISH_CUDASHAREDFN inline Quaternion quaternion(const Vector& axis, float angle) {
    auto n = float(
        std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]));
    auto c = std::cos(angle / 2);
    auto s = std::sin(angle / 2);
    return Quaternion(axis[0] * s / n, axis[1] * s / n, axis[2] * s / n, c);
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

/// @brief Quaternion multiplication: the rotation that applies `q2` and then `q1`
HOTFISH_CUDASHAREDFN inline Vec4f operator * (const Vec4f& q1, const Vec4f& q2) {
    return static_cast<const Vec4<float>&>(q1) * static_cast<const Vec4<float>&>(q2);
}

/// @brief Rotate a `Vec3f` by a unit quaternion represented as a `Vec4f`
HOTFISH_CUDASHAREDFN inline Vec3f qrot(const Vec4f& q, const Vec3f& x) noexcept {
    return qrot<float>(q, x);
}

/// @brief Translate a 4x4 matrix
template <typename Matrix>
HOTFISH_CUDASHAREDFN inline Matrix translate(const Matrix& mat, float x, float y, float z) {
    return Matrix(mat[0][0] + mat[0][3] * x, mat[0][1] + mat[0][3] * y,
                mat[0][2] + mat[0][3] * z, mat[0][3], mat[1][0] + mat[1][3] * x,
                mat[1][1] + mat[1][3] * y, mat[1][2] + mat[1][3] * z, mat[1][3],
                mat[2][0] + mat[2][3] * x, mat[2][1] + mat[2][3] * y,
                mat[2][2] + mat[2][3] * z, mat[2][3], mat[3][0] + mat[3][3] * x,
                mat[3][1] + mat[3][3] * y, mat[3][2] + mat[3][3] * z,
                mat[3][3]);
}

/// Right-handed world-to-camera transform. The camera looks along negative Z.
HOTFISH_CUDASHAREDFN inline Mat4f lookAt(const Vec3f& eye, const Vec3f& target, const Vec3f& up) {
    const auto f = normalize(target - eye);
    const auto r = normalize(cross(f, up));
    const auto u = cross(r, f);
    return {
        {r.x, u.x, -f.x, 0}, {r.y, u.y, -f.y, 0}, {r.z, u.z, -f.z, 0}, {-dot(r, eye), -dot(u, eye), dot(f, eye), 1}};
}

/// Right-handed projection with vertical field of view in radians and clip depth in [-1, 1].
HOTFISH_CUDASHAREDFN inline Mat4f perspective(float fovRadians, float aspect, float nearPlane, float farPlane) {
    const float scale = 1 / std::tan(fovRadians * .5f);
    const float dz = nearPlane - farPlane;
    return {{scale / aspect, 0, 0, 0},
            {0, scale, 0, 0},
            {0, 0, (farPlane + nearPlane) / dz, -1},
            {0, 0, 2 * farPlane * nearPlane / dz, 0}};
}

/// Invert an arbitrary 4x4 matrix by pivoted row elimination. Leave result unchanged on failure.
HOTFISH_CUDASHAREDFN inline bool inverse(const Mat4f& matrix, Mat4f& result) noexcept {
    double a[4][8]{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) a[i][j] = matrix[j][i];
        a[i][4 + i] = 1;
    }
    for (int i = 0; i < 4; ++i) {
        int pivot = i;
        for (int r = i + 1; r < 4; ++r)
            if (std::abs(a[r][i]) > std::abs(a[pivot][i])) pivot = r;
        if (a[pivot][i] == 0) return false;
        const double divisor = a[pivot][i];
        for (int j = i; j < 8; ++j) {
            const double v = a[pivot][j];
            a[pivot][j] = a[i][j];
            a[i][j] = v / divisor;
        }
        for (int r = 0; r < 4; ++r)
            if (r != i) {
                const double factor = a[r][i];
                for (int j = i; j < 8; ++j) a[r][j] -= factor * a[i][j];
            }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) result[j][i] = float(a[i][4 + j]);
    return true;
}

/// Return the inverse or throw std::invalid_argument for a singular matrix.
inline Mat4f inverse(const Mat4f& matrix) {
    Mat4f result;
    if (!inverse(matrix, result)) throw std::invalid_argument("singular 4x4 matrix");
    return result;
}

/// Extract an XYZW quaternion from the orthonormal rotation block, ignoring translation.
HOTFISH_CUDASHAREDFN inline Vec4f quaternionFromRotation(const Mat4f& m) {
    // Select the largest component to avoid cancellation at half turns.
    const float trace = m[0][0] + m[1][1] + m[2][2];
    int i = 3;
    float best = trace;
    for (int j = 0; j < 3; ++j) {
        const float score = 2 * m[j][j] - trace;
        if (score > best) {
            best = score;
            i = j;
        }
    }
    Vec4f q;
    q[i] = .5f * std::sqrt(1 + best);
    const float s = .25f / q[i];
    if (i == 3) {
        for (int j = 0; j < 3; ++j) {
            const int k = (j + 1) % 3, l = (j + 2) % 3;
            q[j] = (m[k][l] - m[l][k]) * s;
        }
    } else {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        q[j] = (m[i][j] + m[j][i]) * s;
        q[k] = (m[i][k] + m[k][i]) * s;
        q.w = (m[j][k] - m[k][j]) * s;
    }
    return q;
}

/// Interpolate unit XYZW quaternions along the shorter arc.
HOTFISH_CUDASHAREDFN inline Vec4f slerp(const Vec4f& a, const Vec4f& b, float t) {
    const float d = dot(a, b);
    const Vec4f end = d < 0 ? -b : b;
    const float c = std::abs(d);
    if (c > 1 - std::numeric_limits<float>::epsilon()) return (1 - t) * a + t * end;
    const float angle = std::acos(c);
    return (std::sin((1 - t) * angle) * a + std::sin(t * angle) * end) / std::sin(angle);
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
