// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_CANVAS_MARKDOWN_HPP
#define INC_HOTFISH_CANVAS_MARKDOWN_HPP

#include "canvas_internal.hpp"
#include <ranges>

namespace hotfish::canvas::detail {

struct MarkdownStyle {
    bool bold = false, italic = false;
};

// Source intervals occupied by syntax on either side of a formatted range.
struct MarkdownSpan {
    size_t begin, contentBegin, contentEnd, end;
};

// Visible character indices are shared by painting, hit testing and editing.
struct MarkdownOffsets {
    std::vector<size_t> characters;
    std::vector<MarkdownSpan> spans;

    size_t display(size_t source) const {
        return std::lower_bound(characters.begin(), characters.end(), source) - characters.begin();
    }

    size_t source(size_t column, bool afterPrevious = false) const {
        if (characters.empty()) return spans.empty() ? 0 : spans.front().contentBegin;
        if (column && (afterPrevious || column >= characters.size()))
            return characters[std::min(column, characters.size()) - 1] + 1;
        return characters[column];
    }

    std::u32string visibleText(std::u32string_view text, size_t first, size_t last) const {
        std::u32string visible;
        visible.reserve(last - first);
        for (size_t i = first; i < last; ++i) visible += text[characters[i]];
        return visible;
    }

    void index(size_t length) {
        std::vector<bool> hidden(length);
        for (const auto& span : spans) {
            std::fill(hidden.begin() + span.begin, hidden.begin() + span.contentBegin, true);
            std::fill(hidden.begin() + span.contentEnd, hidden.begin() + span.end, true);
        }
        for (size_t i = 0; i < length; ++i)
            if (!hidden[i]) characters.push_back(i);
    }

    bool replace(TextEditor& editor, std::u32string& text, std::u32string_view replacement) const {
        const auto [a, b] = editor.selection();
        if (a == b && !replacement.empty()) {
            // A space inside an opening or closing delimiter would turn it into
            // literal text. Type boundary whitespace outside the emphasis.
            const auto space = [](char32_t c) { return c == U' ' || c == U'\t' || c == U'\n'; };
            if (space(replacement.front()) || space(replacement.back())) {
                size_t insertion = a;
                for (const auto& span : spans) {
                    if (span.contentEnd == span.end || span.contentBegin == span.contentEnd) continue;
                    if (insertion == span.contentEnd && space(replacement.front())) insertion = span.end;
                    else if (insertion == span.contentBegin && space(replacement.back())) insertion = span.begin;
                }
                editor.move(insertion);
            }
            return editor.replace(text, replacement);
        }
        if (a == b || (a == 0 && b == text.size())) return editor.replace(text, replacement);
        const size_t first = display(a), last = display(b);
        if (first == last) return editor.replace(text, replacement);
        // Preserve formatting around surviving characters even if a selection
        // crosses a delimiter. Remove pairs whose entire contents are deleted.
        std::vector<bool> remove(text.size());
        for (size_t i = first; i < last; ++i) remove[characters[i]] = true;
        const size_t insertion = characters[first];
        for (const auto& span : spans) {
            const size_t start = display(span.contentBegin), end = display(span.contentEnd);
            // Joining a heading onto a previous line also consumes its prefix.
            if (text[span.begin] == U'#' && span.begin && remove[span.begin - 1] &&
                (replacement.empty() || replacement.back() != U'\n')) {
                std::fill(remove.begin() + span.begin, remove.begin() + span.contentBegin, true);
            }
            if (start < first || end > last) continue;
            if (!replacement.empty() && insertion >= span.contentBegin && insertion < span.contentEnd) continue;
            std::fill(remove.begin() + span.begin, remove.begin() + span.contentBegin, true);
            std::fill(remove.begin() + span.contentEnd, remove.begin() + span.end, true);
        }
        std::u32string result;
        for (size_t i = 0; i < text.size(); ++i) {
            if (i == insertion) {
                result += replacement;
                editor.move(result.size());
            }
            if (!remove[i]) result += text[i];
        }
        text.swap(result);
        return true;
    }
};

// Keep all offsets in the original Unicode text, including the editable delimiters.
inline std::vector<MarkdownStyle> markdownStyles(std::u32string_view text, MarkdownOffsets* offsets = nullptr,
                                                 size_t pendingCaret = 0, size_t pendingWidth = 0) {
    struct Delimiter { char32_t marker; size_t start, count; };
    std::vector<Delimiter> open;
    std::vector<std::array<int, 2>> changes(text.size() + 1);
    const auto space = [](char32_t c) { return c == U' ' || c == U'\t' || c == U'\n'; };
    for (size_t i = 0; i < text.size();) {
        if (i == 0 || text[i - 1] == U'\n') {
            size_t end = i;
            while (end < text.size() && text[end] == U'#') ++end;
            if (end > i && end - i <= 6 && end < text.size() && text[end] == U' ') {
                const size_t lineEnd = std::min(text.find(U'\n', end), text.size());
                if (offsets) offsets->spans.push_back({i, end + 1, lineEnd, lineEnd});
                ++changes[i][0];
                --changes[lineEnd][0];
            }
            if (text[i] == U'\n') open.clear();
        }
        const char32_t marker = text[i];
        if (marker == U'\\' && i + 1 < text.size() && text[i + 1] != U'\n') {
            if (offsets && std::u32string_view(U"*_#\\").find(text[i + 1]) != std::u32string_view::npos)
                offsets->spans.push_back({i, i + 1, i + 2, i + 2});
            i += 2;
            continue;
        }
        if (marker != U'*' && marker != U'_') { ++i; continue; }
        if (offsets && pendingWidth && i + pendingWidth == pendingCaret &&
            pendingWidth <= text.size() - pendingCaret &&
            text.substr(i, 2 * pendingWidth).find_first_not_of(U'*') == std::u32string_view::npos) {
            offsets->spans.push_back({i, pendingCaret, pendingCaret, pendingCaret + pendingWidth});
            i += 2 * pendingWidth;
            continue;
        }
        const auto start = i;
        while (i < text.size() && text[i] == marker) ++i;
        const bool before = start && !space(text[start - 1]);
        const bool after = i < text.size() && !space(text[i]);
        if (marker == U'_' && before && after) continue;
        size_t remaining = i - start;
        while (before && remaining && !open.empty() && open.back().marker == marker) {
            auto& last = open.back();
            const size_t n = std::min({size_t{2}, last.count, remaining});
            const int axis = n == 2 ? 0 : 1;
            ++changes[last.start + last.count][axis];
            --changes[i - remaining][axis];
            if (offsets) offsets->spans.push_back({last.start + last.count - n, last.start + last.count,
                                                  i - remaining, i - remaining + n});
            last.count -= n;
            remaining -= n;
            if (!last.count) open.pop_back();
        }
        if (after && remaining) open.push_back({marker, i - remaining, remaining});
    }
    std::vector<MarkdownStyle> result;
    result.reserve(text.size());
    int bold = 0, italic = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        bold += changes[i][0];
        italic += changes[i][1];
        result.push_back({bold > 0, italic > 0});
    }
    if (offsets) offsets->index(text.size());
    return result;
}

// Wrap each selected line separately so paragraph breaks remain valid Markdown.
// Retain the selected content (or put an empty caret between the new markers).
inline void toggleEmphasis(TextEditor& editor, std::u32string& text, Emphasis format) {
    editor.clamp(text.size());
    const auto [first, last] = editor.selection();
    const bool reversed = editor.caret < editor.anchor;
    const std::u32string marker(format == Emphasis::bold ? 2 : 1, U'*');
    const size_t n = marker.size();
    struct Range { size_t begin, end; bool wrapped; };
    std::vector<Range> ranges;
    for (size_t begin = first; begin <= last;) {
        const size_t end = std::min(last, text.find(U'\n', begin));
        size_t a = begin, b = end;
        while (a < b && text[a] == U' ') ++a;
        while (a < b && text[b - 1] == U' ') --b;
        if (a < b || first == last) {
            bool wrapped = false;
            for (char32_t delimiter : {U'*', U'_'}) {
                // A selection can include one or both delimiters, especially across lines.
                size_t left = a, right = b;
                while (left < b && text[left] == delimiter) ++left;
                while (right > left && text[right - 1] == delimiter) --right;
                if (left == right) { left = a; right = b; }
                size_t open = left, close = right;
                while (open && text[open - 1] == delimiter) --open;
                while (close < text.size() && text[close] == delimiter) ++close;
                const size_t count = std::min(left - open, close - right);
                if (!count) continue;
                a = left;
                b = right;
                wrapped = n == 2 ? count >= 2 : count % 2 != 0;
                break;
            }
            ranges.push_back({a, b, wrapped});
        }
        if (end == last) break;
        begin = end + 1;
    }
    if (ranges.empty()) return;
    const bool remove = std::ranges::all_of(ranges, &Range::wrapped);
    size_t from = first, to = last;
    for (const auto& range : std::views::reverse(ranges)) {
        const auto [a, b, wrapped] = range;
        if (remove) {
            text.erase(b, n);
            text.erase(a - n, n);
            auto adjusted = [&](size_t pos) {
                return pos - std::min(n, pos > b ? pos - b : 0) - std::min(n, pos > a - n ? pos - (a - n) : 0);
            };
            from = adjusted(from);
            to = adjusted(to);
        } else if (!wrapped) {
            text.insert(b, marker);
            text.insert(a, marker);
            if (from >= a) from += n;
            if (to > b) to += n;
            if (to >= a) to += n;
        }
    }
    editor.move(reversed ? to : from);
    editor.move(reversed ? from : to, true);
    if (first == last && !remove) editor.pendingMarkerWidth = n;
}

inline bool markdownShortcut(TextEditor& editor, std::u32string& text, const KeyEvent& event) {
    if (event.action != KeyAction::press || !shortcutModifier(event.modifiers)) return false;
    switch (event.key) {
    case Key::b: toggleEmphasis(editor, text, Emphasis::bold); return true;
    case Key::i: toggleEmphasis(editor, text, Emphasis::italic); return true;
    default: return false;
    }
}

} // namespace hotfish::canvas::detail
#endif
