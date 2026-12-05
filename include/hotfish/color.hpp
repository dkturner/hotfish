// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Linear RGB and sRGB color values and component conversions.

#ifndef INC_HOTFISH_COLOR_HPP
#define INC_HOTFISH_COLOR_HPP

#include <cmath>

// WinGDI defines a function-like macro with the same name as this color type.
#ifdef RGB
#undef RGB
#endif

namespace hotfish {

struct RGB;
struct RGBA;
struct sRGB;
struct sRGBA;

/// @brief Linear scale RGB color value
struct RGB {
    /// @brief Red component
    float r;
    /// @brief Green component
    float g;
    /// @brief Blue component
    float b;
    /// Initialize linear RGB to black.
    RGB() : r(0), g(0), b(0) {}
    /// @brief Construct with identical components `s`
    RGB(float s) : r(s), g(s), b(s) {}
    /// @brief Construct with (r, g, b) triple
    RGB(float r, float g, float b) : r(r), g(g), b(b) {}
    /// @brief Implicit conversion to sRGB
    inline operator sRGB() const;
};

/// @brief RGBA color value
struct RGBA : public RGB {
    /// @brief Alpha component
    float a;
    /// Initialize linear RGBA to opaque black.
    RGBA() : RGB(), a(1) {}
    /// @brief Construct with identical components `s`
    RGBA(float s) : RGB(s), a(s) {}
    /// @brief Construct with (r, g, b) triple
    RGBA(float r, float g, float b) : RGB(r, g, b), a(1) {}
    /// @brief Construct with an `RGB` and an alpha
    RGBA(const RGB& rgb, float a) : RGB(rgb), a(a) {}
    /// @brief Construct with (r, g, b, a) quadruple
    RGBA(float r, float g, float b, float a) : RGB(r, g, b), a(a) {}
    /// Convert each component, including alpha, with the linear-to-sRGB transfer function.
    inline operator sRGBA() const;
};

/// @brief Nonlinear sRGB color value
struct sRGB {
    /// @brief Red component
    float r;
    /// @brief Green component
    float g;
    /// @brief Blue component
    float b;
    /// Initialize sRGB to black.
    sRGB() : r(0), g(0), b(0) {}
    /// @brief Construct with identical components `s`
    sRGB(float s) : r(s), g(s), b(s) {}
    /// @brief Construct with (r, g, b) triple
    sRGB(float r, float g, float b) : r(r), g(g), b(b) {}
    /// @brief Implicit conversion to linear RGB
    inline operator RGB() const;
};

/// @brief Nonlinear sRGBA color value
struct sRGBA : public sRGB {
    /// @brief Alpha component
    float a;
    /// Initialize sRGBA to opaque black.
    sRGBA() : sRGB(), a(1) {}
    /// @brief Construct with identical components `s`
    sRGBA(float s) : sRGB(s), a(s) {}
    /// @brief Construct with (r, g, b) triple
    sRGBA(float r, float g, float b) : sRGB(r, g, b), a(1) {}
    /// @brief Construct with an `RGB` and an alpha
    sRGBA(const sRGB& rgb, float a) : sRGB(rgb), a(a) {}
    /// @brief Construct with (r, g, b, a) quadruple
    sRGBA(float r, float g, float b, float a) : sRGB(r, g, b), a(a) {}
    /// Convert each component, including alpha, with the sRGB-to-linear transfer function.
    inline operator RGBA() const;
};

/// Decode one sRGB component into linear intensity using the sRGB transfer function.
constexpr float srgbToLinear(float u) noexcept {
    return (u <= 0.04045f) ? (u / 12.92f)
                           : std::pow((u + 0.055f) / 1.055f, 2.4f);
}

/// Encode one linear intensity using the sRGB transfer function.
constexpr float linearToSrgb(float u) noexcept {
    return (u <= 0.0031308f) ? (12.92f * u)
                             : 1.055f * std::pow(u, 1.0f / 2.4f) - 0.055f;
}

/// @brief Raise a color tuple to a power
inline RGB pow(const RGB& rgb, float exp) {
    return { std::pow(rgb.r, exp), std::pow(rgb.g, exp), std::pow(rgb.b, exp) };
}

/// @brief Raise a color tuple to a power
inline RGBA pow(const RGBA& rgb, float exp) {
    return {std::pow(rgb.r, exp), std::pow(rgb.g, exp), std::pow(rgb.b, exp), std::pow(rgb.a, exp)};
}

/// @brief Raise a color tuple to a power
inline sRGB pow(const sRGB& rgb, float exp) {
    return {std::pow(rgb.r, exp), std::pow(rgb.g, exp), std::pow(rgb.b, exp)};
}

/// @brief Raise a color tuple to a power
inline sRGBA pow(const sRGBA& rgb, float exp) {
    return {std::pow(rgb.r, exp), std::pow(rgb.g, exp), std::pow(rgb.b, exp), std::pow(rgb.a, exp)};
}

inline RGB::operator sRGB() const { 
    return {linearToSrgb(r), linearToSrgb(g), linearToSrgb(b)};
}

inline RGBA::operator sRGBA() const {
    return {linearToSrgb(r), linearToSrgb(g), linearToSrgb(b), linearToSrgb(a)};
}

inline sRGB::operator RGB() const {
    return {srgbToLinear(r), srgbToLinear(g), srgbToLinear(b)};
}

inline sRGBA::operator RGBA() const {
    return {srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), srgbToLinear(a)};
}

} // namespace hotfish

#endif // INC_HOTFISH_COLOR_HPP
