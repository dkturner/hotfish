// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hotfish::detail {

// Integrate the source footprint. Integer overlap weights include fractional
// edge pixels for odd extents and also work along an already unit-sized axis.
inline void downsample(const uint8_t* input, uint8_t* output, unsigned w, unsigned h,
                       unsigned channels, bool srgb) {
    const unsigned width = std::max(1u, w/2), height = std::max(1u, h/2);
    auto linear = [](float x) { return x <= .04045f ? x/12.92f : std::pow((x+.055f)/1.055f, 2.4f); };
    auto encode = [](float x) { return x <= .0031308f ? 12.92f*x : 1.055f*std::pow(x, 1.f/2.4f)-.055f; };
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            float sum[4]{};
            for (unsigned j = y*h/height; j*height < (y+1)*h; ++j) {
                auto dy = std::min((j+1)*height, (y+1)*h) - std::max(j*height, y*h);
                for (unsigned i = x*w/width; i*width < (x+1)*w; ++i) {
                    auto dx = std::min((i+1)*width, (x+1)*w) - std::max(i*width, x*w);
                    for (unsigned c = 0; c < channels; ++c) {
                        float v = input[(j*w+i)*channels+c]/255.f;
                        sum[c] += (srgb && c < 3 ? linear(v) : v) * (dx*dy);
                    }
                }
            }
            for (unsigned c = 0; c < channels; ++c) {
                float v = sum[c] / (w*h);
                *output++ = uint8_t(std::lround(255.f * (srgb && c < 3 ? encode(v) : v)));
            }
        }
    }
}

} // namespace hotfish::detail
