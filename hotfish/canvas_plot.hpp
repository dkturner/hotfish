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
        long double value;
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
            const auto limit = static_cast<long double>(std::numeric_limits<double>::max());
            lower = std::max(lower, -limit);
            upper = std::min(upper, limit);
        }

        tickCount = std::clamp(tickCount, 2, 10);
        const auto interval = (upper - lower) / (tickCount - 1);
        if (interval > 0 && std::isfinite(interval)) {
            const auto decade = std::floor(std::log10(interval));
            const auto span = upper - lower;
            long double bestScore = std::numeric_limits<long double>::infinity();
            long double bestFirst = 0, bestStep = 0;
            int bestCount = 0;
            for (int shift : {-1, 0, 1}) {
                const auto power = std::pow(10.0L, decade + shift);
                for (int multiple : {1, 2, 3, 4, 5, 6, 8}) {
                    const auto step = power * multiple;
                    if (!(step > 0) || !std::isfinite(step)) continue;
                    const auto first = std::floor(lower / step), last = std::ceil(upper / step);
                    const auto count = last - first + 1;
                    if (!(2 <= count && count <= 2 * tickCount + 2)) continue;
                    const auto start = first * step, end = last * step;
                    const auto extent = end - start;
                    if (!(extent > 0) || !std::isfinite(extent) ||
                        std::max(std::abs(start), std::abs(end)) > std::numeric_limits<double>::max()) continue;
                    // Keep the grid density reasonable without leaving large empty bands beyond the data.
                    const auto score = std::abs(count - tickCount) / (tickCount - 1) +
                                       4 * std::max(0.0L, (extent - span) / span);
                    if (score < bestScore) {
                        bestScore = score;
                        bestFirst = first;
                        bestStep = step;
                        bestCount = static_cast<int>(count);
                    }
                }
            }
            if (bestCount > 0) {
                lower = bestFirst * bestStep;
                upper = (bestFirst + bestCount - 1) * bestStep;
                const auto magnitude = std::max(std::abs(lower), std::abs(upper));
                const auto precision = std::clamp(1 + static_cast<int>(std::floor(std::log10(magnitude)) -
                                                                    std::floor(std::log10(bestStep))),
                                                  1, std::numeric_limits<long double>::max_digits10);
                for (int i = 0; i < bestCount; ++i) {
                    const auto value = (bestFirst + i) * bestStep;
                    ticks.push_back({value, position(value), format(value, precision)});
                }
                return;
            }
        }
        ticks = {{lower, 0, format(lower)}, {upper, 1, format(upper)}};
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
