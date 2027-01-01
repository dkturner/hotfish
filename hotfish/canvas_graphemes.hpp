// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_CANVAS_GRAPHEMES_HPP
#define INC_HOTFISH_CANVAS_GRAPHEMES_HPP

#include <algorithm>
#include <cmath>
#include <iterator>
#include <span>
#include <string_view>
#include <vector>

namespace hotfish::canvas::detail {

// Extended grapheme boundaries (UAX #29, revision 47). Indices are still
// UTF-32 offsets, so layout and Markdown can retain their source mappings.
class Graphemes {
    enum class G : unsigned char {
        Other, CR, LF, Control, Extend, ZWJ, Regional_Indicator, Prepend, SpacingMark, L, V, T, LV, LVT
    };
    enum class I : unsigned char { Absent, Consonant, Extend, Linker };
    struct Properties {
        G kind = G::Other;
        I indic = I::Absent;
        bool pictographic = false;
    };

    static Properties lookup(char32_t code) {
        if (code >= 0x20 && code < 0x7f) return {};
        if (code >= 0xac00 && code <= 0xd7a3)
            return {(code - 0xac00) % 28 == 0 ? G::LV : G::LVT};
        struct Range { char32_t first, last; Properties value; };
        static constexpr Range ranges[] = {
#include "canvas_grapheme_data.inc"
        };
        const auto it = std::ranges::lower_bound(ranges, code, {}, &Range::last);
        return it != std::end(ranges) && it->first <= code ? it->value : Properties{};
    }

    struct State {
        G prev = G::Control;
        I conjunct = I::Absent;
        bool pictograph = false, joined = false, oddRegional = false;

        bool boundary(Properties p) const {
            const auto control = [](G g) { return g == G::Control || g == G::CR || g == G::LF; };
            const G next = p.kind;
            if (prev == G::CR && next == G::LF) return false;                    // GB3
            if (control(prev) || control(next)) return true;                     // GB4–5
            if (prev == G::L && (next == G::L || next == G::V ||
                                 next == G::LV || next == G::LVT)) return false; // GB6
            if ((prev == G::LV || prev == G::V) && (next == G::V || next == G::T)) return false;
            if ((prev == G::LVT || prev == G::T) && next == G::T) return false; // GB7–8
            if (next == G::Extend || next == G::ZWJ ||
                next == G::SpacingMark || prev == G::Prepend) return false;     // GB9–9b
            if (conjunct == I::Linker && p.indic == I::Consonant) return false; // GB9c
            if (joined && p.pictographic) return false;                         // GB11
            return !(oddRegional && next == G::Regional_Indicator);             // GB12–13
        }

        void consume(Properties p) {
            // Track the relevant suffix without rescanning long runs of marks.
            if (p.indic == I::Linker) {
                if (conjunct != I::Absent) conjunct = I::Linker;
            } else if (p.indic != I::Extend) conjunct = p.indic;
            joined = pictograph && p.kind == G::ZWJ;
            if (p.kind != G::Extend) pictograph = p.pictographic;
            oddRegional = p.kind == G::Regional_Indicator && !oddRegional;
            prev = p.kind;
        }
    };

    std::vector<unsigned char> stops;

public:
    void reset(std::u32string_view text) {
        stops.resize(text.size() + 1);
        State state;
        for (size_t i = 0; i < text.size(); ++i) {
            const auto p = lookup(text[i]);
            stops[i] = state.boundary(p);
            state.consume(p);
        }
        stops.back() = true;
    }

    size_t snap(size_t pos) const {
        if (stops.empty()) return 0;
        pos = std::min(pos, stops.size() - 1);
        while (!stops[pos]) ++pos;
        return pos;
    }

    size_t next(size_t pos) const { return snap(pos + 1); }

    size_t previous(size_t pos) const {
        if (pos) --pos;
        while (pos && !stops[pos]) --pos;
        return pos;
    }

    // The row retains a column per scalar for glyph placement. Only cluster
    // edges participate in hit testing, even for a wide multi-glyph cluster.
    size_t nearest(std::span<const float> columns, size_t first, float x) const {
        size_t best = 0;
        for (size_t i = 1; i < columns.size(); ++i)
            if (stops[first + i] && std::abs(columns[i] - x) < std::abs(columns[best] - x)) best = i;
        return first + best;
    }
};

} // namespace hotfish::canvas::detail
#endif
