// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_CANVAS_PLOT_HPP
#define INC_HOTFISH_CANVAS_PLOT_HPP

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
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

inline std::vector<std::string_view> mergePlotCategories(const std::vector<std::vector<std::string_view>>& orders,
                                                          const std::vector<std::string_view>& extra = {}) {
    struct Category {
        std::string_view name;
        std::unordered_set<std::size_t> next;
        std::size_t incoming = 0;
        bool emitted = false;
    };
    std::vector<Category> categories;
    std::unordered_map<std::string_view, std::size_t> indices;
    auto indexOf = [&](std::string_view name) {
        auto [entry, added] = indices.try_emplace(name, categories.size());
        if (added) categories.push_back({name});
        return entry->second;
    };
    for (const auto& order : orders) {
        std::unordered_set<std::size_t> seen;
        auto previous = std::numeric_limits<std::size_t>::max();
        for (const auto name : order) {
            const auto index = indexOf(name);
            if (!seen.insert(index).second) continue;
            if (previous != std::numeric_limits<std::size_t>::max() && categories[previous].next.insert(index).second)
                ++categories[index].incoming;
            previous = index;
        }
    }
    for (auto name : extra) indexOf(name);

    std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> ready;
    for (std::size_t i = 0; i < categories.size(); ++i)
        if (categories[i].incoming == 0) ready.push(i);
    std::vector<std::string_view> result;
    std::size_t first = 0;
    while (result.size() < categories.size()) {
        // A cycle means the series disagree. Break it in first-seen order.
        if (ready.empty()) {
            while (categories[first].emitted) ++first;
            ready.push(first);
        }
        const auto index = ready.top();
        ready.pop();
        auto& category = categories[index];
        category.emitted = true;
        result.push_back(category.name);
        for (auto successor : category.next) {
            auto& next = categories[successor];
            if (!next.emitted && --next.incoming == 0) ready.push(successor);
        }
    }
    return result;
}

struct PlotStack {
    double positive = 0, negative = 0;

    std::array<double, 2> add(double value) {
        return add(value, value < 0);
    }

    std::array<double, 2> add(double value, bool belowZero) {
        auto& end = belowZero ? negative : positive;
        const auto start = end;
        const auto limit = std::numeric_limits<double>::max();
        end = std::clamp(start + value, -limit, limit);
        return {start, end};
    }
};

struct PlotAreaPoint {
    double position, value;
};

struct PlotAreaBand {
    double start, end;
    std::array<double, 2> base, top;
    bool negative;
};

inline double plotFraction(double start, double end, double value) {
    const auto span = end - start;
    return std::isfinite(span) ? (value - start) / span : (value / 2 - start / 2) / (end / 2 - start / 2);
}

inline std::vector<std::vector<PlotAreaBand>> stackPlotAreas(const std::vector<std::vector<PlotAreaPoint>>& series) {
    struct Segment {
        PlotAreaPoint first, last;
        bool negative;
    };
    std::vector<std::vector<Segment>> segments(series.size());
    std::vector<double> positions;
    for (std::size_t index = 0; index < series.size(); ++index) {
        auto& layer = segments[index];
        std::vector<PlotAreaPoint> run;
        auto add = [&](PlotAreaPoint first, PlotAreaPoint last, bool negative) {
            if (first.position >= last.position) return;
            layer.push_back({first, last, negative});
            positions.push_back(first.position);
            positions.push_back(last.position);
        };
        auto finish = [&] {
            std::ranges::stable_sort(run, {}, &PlotAreaPoint::position);
            std::size_t count = 0;
            for (const auto point : run) {
                if (count && run[count - 1].position == point.position) run[count - 1] = point;
                else run[count++] = point;
            }
            for (std::size_t i = 1; i < count; ++i) {
                const auto a = run[i - 1], b = run[i];
                const bool negative = a.value < 0;
                if (negative == (b.value < 0)) {
                    add(a, b, negative);
                } else {
                    const auto magnitude = std::max(std::abs(a.value), std::abs(b.value));
                    const auto from = std::abs(a.value) / magnitude, to = std::abs(b.value) / magnitude;
                    const PlotAreaPoint crossing{std::lerp(a.position, b.position, from / (from + to)), 0};
                    add(a, crossing, negative);
                    add(crossing, b, !negative);
                }
            }
            run.clear();
        };
        for (const auto point : series[index]) {
            if (std::isfinite(point.position) && std::isfinite(point.value)) run.push_back(point);
            else finish();
        }
        finish();
        std::ranges::stable_sort(layer, {}, [](const Segment& segment) { return segment.first.position; });
    }

    std::vector<std::vector<PlotAreaBand>> result(series.size());
    if (positions.empty()) return result;
    std::ranges::sort(positions);
    const auto duplicates = std::ranges::unique(positions);
    positions.erase(duplicates.begin(), duplicates.end());
    // A shared interval has linear edges. Keep separate totals at either side of gaps and sign changes.
    std::vector<std::array<PlotStack, 2>> totals(positions.size() - 1);
    for (std::size_t index = 0; index < segments.size(); ++index) {
        const auto& layer = segments[index];
        std::size_t current = 0;
        for (std::size_t i = 0; i < totals.size() && current < layer.size(); ++i) {
            const auto start = positions[i], end = positions[i + 1];
            while (current < layer.size() && layer[current].last.position <= start) ++current;
            if (current == layer.size() || layer[current].first.position > start) continue;
            const auto& segment = layer[current];
            auto valueAt = [&](double position) {
                return std::lerp(segment.first.value, segment.last.value,
                                 plotFraction(segment.first.position, segment.last.position, position));
            };
            const auto [baseA, topA] = totals[i][0].add(valueAt(start), segment.negative);
            const auto [baseB, topB] = totals[i][1].add(valueAt(end), segment.negative);
            result[index].push_back({start, end, {baseA, baseB}, {topA, topB}, segment.negative});
        }
    }
    return result;
}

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

    PlotScale(const std::vector<std::string_view>& categories, bool reverse)
        : categorical(true), lower(0), upper(std::max(std::size_t{1}, categories.size())) {
        for (std::size_t i = 0; i < categories.size(); ++i) {
            const auto index = reverse ? categories.size() - i - 1 : i;
            const auto value = static_cast<long double>(i) + 0.5L;
            ticks.push_back({value, position(value), std::string(categories[index])});
        }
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
    bool categorical = false;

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
