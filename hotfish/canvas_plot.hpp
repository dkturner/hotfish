// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_CANVAS_PLOT_HPP
#define INC_HOTFISH_CANVAS_PLOT_HPP

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace hotfish::canvas::detail {

struct PlotDomain {
    double lower = std::numeric_limits<double>::infinity();
    double upper = -std::numeric_limits<double>::infinity();

    void include(double value) {
        if (std::isfinite(value)) {
            lower = std::min(lower, value);
            upper = std::max(upper, value);
        }
    }
};

struct PlotScale {
    struct Tick {
        float position;
        std::string label;
    };

    float position(long double value) const {
        const auto span = upper - lower;
        const auto fraction = std::isfinite(span) ? (value - lower) / span
            : (value / 2 - lower / 2) / (upper / 2 - lower / 2);
        return static_cast<float>(std::clamp(fraction, 0.0L, 1.0L));
    }

    PlotScale(PlotDomain domain, int tickCount)
        : lower(domain.lower), upper(domain.upper) {
        if (lower > upper) {
            lower = 0;
            upper = 1;
        } else if (lower == upper) {
            const auto value = lower;
            const auto padding = value == 0 ? 1.0L : std::abs(value) / 20;
            lower -= padding;
            upper += padding;
            if (lower == value)
                lower = std::nextafter(value, -std::numeric_limits<long double>::infinity());
            if (upper == value)
                upper = std::nextafter(value, std::numeric_limits<long double>::infinity());
            if (!std::isfinite(lower)) lower = value;
            if (!std::isfinite(upper)) upper = value;
        }

        // Round to the nearest 1, 2, or 5 times a power of ten, as in D3's tick selection.
        tickCount = std::clamp(tickCount, 2, 10);
        const auto interval = (upper - lower) / (tickCount - 1);
        if (interval > 0 && std::isfinite(interval)) {
            const auto power = std::pow(10.0L, std::floor(std::log10(interval)));
            const auto size = interval / power;
            const int multiple = size >= std::sqrt(50.0L) ? 10 : size >= std::sqrt(10.0L) ? 5 :
                                 size >= std::sqrt(2.0L) ? 2 : 1;
            const auto step = power * multiple;
            const auto first = std::floor(lower / step);
            const auto last = std::ceil(upper / step);
            const auto count = last - first + 1;
            const auto start = first * step;
            const auto end = last * step;
            if (std::isfinite(start) && std::isfinite(end) && std::isfinite(end - start) &&
                2 <= count && count <= 2 * tickCount + 2) {
                const auto magnitude = std::max(std::abs(first), std::abs(last)) * (multiple == 10 ? 1 : multiple);
                const auto precision = std::clamp(1 + static_cast<int>(std::floor(std::log10(magnitude))),
                                                  1, std::numeric_limits<long double>::max_digits10);
                lower = start;
                upper = end;
                for (int i = 0; i < static_cast<int>(count); ++i) {
                    const auto index = first + i;
                    ticks.push_back({position(index * step), format(index * step, precision)});
                }
                return;
            }
        }
        ticks = {{0, format(lower)}, {1, format(upper)}};
    }

    std::vector<Tick> ticks;

private:
    long double lower, upper;

    static std::string format(long double value, int precision = std::numeric_limits<long double>::max_digits10) {
        char buffer[64];
        const bool plainInteger = std::abs(value) < 1'000'000 && std::trunc(value) == value;
        auto converted = std::to_chars(buffer, buffer + sizeof(buffer), value == 0 ? 0 : value,
                                       plainInteger ? std::chars_format::fixed : std::chars_format::general,
                                       plainInteger ? 0 : precision);
        return {buffer, converted.ptr};
    }
};

} // namespace hotfish::canvas::detail

#endif
