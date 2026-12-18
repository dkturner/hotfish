// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_CANVAS_GRID_HPP
#define INC_HOTFISH_CANVAS_GRID_HPP

#include "canvas_internal.hpp"

#include <cmath>
#include <limits>
#include <numeric>

namespace hotfish::canvas::detail {

constexpr std::size_t maxGridTracks = 65536;

struct GridCell {
    std::array<std::size_t, 2> start{};
    std::array<std::size_t, 2> span{};
};

struct GridArrangement {
    std::vector<GridCell> cells;
    std::array<std::size_t, 2> count;
};

inline GridArrangement arrangeGrid(const Grid& grid, const auto& children) {
    GridArrangement result{std::vector<GridCell>(children.size()), {std::max(std::size_t{1}, grid.columns.size()),
                                                                        grid.rows.size()}};
    for (auto count : result.count)
        if (count > maxGridTracks) fail(grid.source, "too many grid tracks");

    for (std::size_t i = 0; i < children.size(); ++i) {
        const auto& child = children[i];
        const std::array axes{child.gridColumn, child.gridRow};
        auto& cell = result.cells[i];
        for (std::size_t axis = 0; axis < axes.size(); ++axis) {
            const auto& placement = axes[axis];
            const auto start = placement.start.value_or(1);
            if (!start || start > maxGridTracks || !placement.span || placement.span > maxGridTracks - start + 1)
                fail(child.source, "grid placement exceeds the supported track range");
            cell.start[axis] = start - 1;
            cell.span[axis] = placement.span;
        }
        result.count[0] = std::max(result.count[0], cell.start[0] + cell.span[0]);
    }

    struct Interval { std::size_t first, end; };
    std::vector<std::vector<Interval>> occupied;
    auto reserve = [&](const GridCell& cell, const SourceLocation& source) {
        const auto [column, row] = cell.start;
        const auto end = column + cell.span[0], bottom = row + cell.span[1];
        if (end > maxGridTracks || bottom > maxGridTracks)
            fail(source, "too many implicit grid tracks");
        if (bottom > occupied.size()) occupied.resize(bottom);
        for (auto r = row; r < bottom; ++r) {
            auto& intervals = occupied[r];
            auto first = std::ranges::lower_bound(intervals, column, {}, &Interval::end);
            auto last = first;
            Interval combined{column, end};
            for (; last != intervals.end() && last->first <= combined.end; ++last) {
                combined.first = std::min(combined.first, last->first);
                combined.end = std::max(combined.end, last->end);
            }
            intervals.insert(intervals.erase(first, last), combined);
        }
        result.count[0] = std::max(result.count[0], end);
        result.count[1] = std::max(result.count[1], bottom);
    };
    auto nextColumn = [&](const GridCell& cell) {
        const auto [column, row] = cell.start;
        auto next = column;
        const auto bottom = std::min(row + cell.span[1], occupied.size());
        for (auto r = row; r < bottom; ++r) {
            const auto& intervals = occupied[r];
            auto found = std::ranges::upper_bound(intervals, column, {}, &Interval::end);
            if (found != intervals.end() && found->first < column + cell.span[0])
                next = std::max(next, found->end);
        }
        return next;
    };

    // Reserve fixed positions before finding room for partially and fully automatic items.
    for (std::size_t i = 0; i < children.size(); ++i) {
        const auto& child = children[i];
        if (child.gridColumn.start && child.gridRow.start) reserve(result.cells[i], child.source);
    }
    for (std::size_t i = 0; i < children.size(); ++i) {
        const auto& child = children[i];
        auto& cell = result.cells[i];
        if (child.gridRow.start && !child.gridColumn.start) {
            for (auto column = nextColumn(cell); column != cell.start[0]; column = nextColumn(cell))
                cell.start[0] = column;
        } else if (child.gridColumn.start && !child.gridRow.start) {
            while (nextColumn(cell) != cell.start[0]) ++cell.start[1];
        } else {
            continue;
        }
        reserve(cell, child.source);
    }
    std::unordered_map<std::uint64_t, std::array<std::size_t, 2>> firstFit;
    for (std::size_t i = 0; i < children.size(); ++i) {
        const auto& child = children[i];
        if (child.gridColumn.start || child.gridRow.start) continue;
        auto& cell = result.cells[i];
        auto& cursor = firstFit[std::uint64_t(cell.span[0]) * (maxGridTracks + 1) + cell.span[1]];
        cell.start = cursor;
        for (;;) {
            if (cell.start[0] + cell.span[0] > result.count[0]) {
                cell.start[0] = 0;
                ++cell.start[1];
            }
            const auto column = nextColumn(cell);
            if (column == cell.start[0]) break;
            cell.start[0] = column;
        }
        reserve(cell, child.source);
        cursor = cell.start;
    }
    return result;
}

inline GridArrangement arrangeGrid(const Grid& grid) {
    return arrangeGrid(grid, grid.children | std::views::transform([](const auto& child) -> const Node& { return *child; }));
}

struct GridAxisLayout {
    std::vector<float> starts, ends;
    float extent() const { return ends.empty() ? 0 : ends.back(); }
};

// Intrinsic measurement without an available extent treats flexible tracks as content-sized.
inline GridAxisLayout sizeGridAxis(const Grid& grid, const GridArrangement& layout, std::size_t axis,
                                   std::optional<float> available, const auto& measure) {
    const auto& tracks = axis == 0 ? grid.columns : grid.rows;
    const auto gap = grid.gap[axis];
    if (!std::isfinite(gap) || gap < 0) fail(grid.source, "grid gap must be finite and nonnegative");
    using Kind = GridTrack::Kind;
    auto track = [&](std::size_t i) { return i < tracks.size() ? tracks[i] : GridTrack{}; };
    auto intrinsic = [&](GridTrack item) {
        return item.kind == Kind::automatic || (!available && item.kind == Kind::fraction && item.value > 0);
    };
    std::vector<double> sizes(layout.count[axis]);
    double weights = 0;
    bool hasIntrinsic = false;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        const auto item = track(i);
        if (!std::isfinite(item.value) || item.value < 0)
            fail(grid.source, "grid tracks must have finite nonnegative sizes");
        if (item.kind == Kind::fixed) sizes[i] = item.value;
        if (item.kind == Kind::fraction) weights += item.value;
        hasIntrinsic |= intrinsic(item);
    }
    if (hasIntrinsic) {
        std::vector<std::size_t> order(layout.cells.size());
        std::iota(order.begin(), order.end(), 0);
        std::ranges::stable_sort(order, {}, [&](auto i) { return layout.cells[i].span[axis]; });
        for (auto index : order) {
            const auto& cell = layout.cells[index];
            const auto start = cell.start[axis], span = cell.span[axis];
            double allotted = double(gap) * (span - 1);
            std::size_t count = 0;
            bool flexible = false;
            for (auto i = start; i < start + span; ++i) {
                const auto item = track(i);
                count += intrinsic(item);
                flexible |= available.has_value() && item.kind == Kind::fraction && item.value > 0;
                allotted += sizes[i];
            }
            if (count == 0 || flexible) continue;
            const auto extra = (measure(index, axis) - allotted) / count;
            if (extra > 0)
                for (auto i = start; i < start + span; ++i)
                    if (intrinsic(track(i))) sizes[i] += extra;
        }
    }
    const auto gaps = sizes.empty() ? 0 : double(gap) * (sizes.size() - 1);
    if (weights > 0) {
        double unit = 0;
        if (available)
            unit = std::max(0.0, *available - std::accumulate(sizes.begin(), sizes.end(), gaps)) / weights;
        else
            for (std::size_t i = 0; i < sizes.size(); ++i)
                if (const auto item = track(i); item.kind == Kind::fraction && item.value > 0)
                    unit = std::max(unit, sizes[i] / item.value);
        for (std::size_t i = 0; i < sizes.size(); ++i)
            if (const auto item = track(i); item.kind == Kind::fraction) sizes[i] = unit * item.value;
    }
    GridAxisLayout result;
    result.starts.reserve(sizes.size());
    result.ends.reserve(sizes.size());
    double offset = 0;
    for (auto size : sizes) {
        if (offset + size > std::numeric_limits<float>::max()) fail(grid.source, "grid is too large");
        result.starts.push_back(static_cast<float>(offset));
        offset += size;
        result.ends.push_back(static_cast<float>(offset));
        offset += gap;
    }
    return result;
}

} // namespace hotfish::canvas::detail

#endif
