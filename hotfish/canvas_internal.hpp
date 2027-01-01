// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_CANVAS_INTERNAL_HPP
#define INC_HOTFISH_CANVAS_INTERNAL_HPP

#include <hotfish/canvas.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace hotfish::canvas::detail {

constexpr float edgePosition(float start, float end, float position) {
    return (position < 0 ? end : start) + position;
}

constexpr std::array<float, 2> layoutSpan(float start, float end, float position, std::optional<float> size) {
    const bool fromEnd = position < 0;
    const float anchor = edgePosition(start, end, position);
    const float opposite = fromEnd ? start : end;
    float other = opposite;
    if (size) {
        const float direction = fromEnd ? -1.0f : 1.0f;
        other = (*size < 0 ? opposite : anchor) + direction * *size;
    }
    return fromEnd ? std::array{other, anchor} : std::array{anchor, other};
}

struct SliderRange {
    float zero, one;

    float position(float value) const { return std::lerp(zero, one, value); }
    float value(float position) const {
        return zero == one ? 0.0f : std::clamp((position - zero) / (one - zero), 0.0f, 1.0f);
    }
};

inline void overlayStyle(Style& base, const Style& rule) {
    if (rule.hasBackground()) {
        base.background = rule.background;
        base.backgroundGradient = rule.backgroundGradient;
        base.radialGradient = rule.radialGradient;
    }
    if (rule.color) base.color = rule.color;
    if (rule.border) base.border = rule.border;
    if (rule.cornerShape) base.cornerShape = rule.cornerShape;
    if (rule.cornerRadius) base.cornerRadius = rule.cornerRadius;
    if (rule.fontSize) base.fontSize = rule.fontSize;
    if (rule.letterSpacing) base.letterSpacing = rule.letterSpacing;
    if (!rule.fontFamilies.empty()) base.fontFamilies = rule.fontFamilies;
    if (rule.pointerEvents) base.pointerEvents = rule.pointerEvents;
    if (rule.textWrap) base.textWrap = rule.textWrap;
    if (rule.verticalAlignment) base.verticalAlignment = rule.verticalAlignment;
    if (rule.textAlign) base.textAlign = rule.textAlign;
    if (rule.boxShadows) base.boxShadows = rule.boxShadows;
    if (rule.strokeWidth) base.strokeWidth = rule.strokeWidth;
    if (rule.opacity) base.opacity = rule.opacity;
    if (rule.translation) base.translation = rule.translation;
    if (rule.transitionDuration) base.transitionDuration = rule.transitionDuration;
    if (rule.visibility) base.visibility = rule.visibility;
}

inline Style inheritedStyle(const Style& inherited) {
    Style result;
    result.color = inherited.color;
    result.fontSize = inherited.fontSize;
    result.letterSpacing = inherited.letterSpacing;
    result.fontFamilies = inherited.fontFamilies;
    result.pointerEvents = inherited.pointerEvents;
    result.textWrap = inherited.textWrap;
    result.textAlign = inherited.textAlign;
    return result;
}

inline std::string_view trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == text.npos)
        return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

inline std::string_view nextWord(std::string_view& text) {
    text = trim(text);
    auto end = text.find_first_of(" \t\r\n");
    const auto word = text.substr(0, end);
    text.remove_prefix(word.size());
    return word;
}

inline std::optional<bool> parseBoolean(std::string_view value) {
    value = trim(value);
    if (value == "true") return true;
    if (value == "false") return false;
    return {};
}

inline std::optional<bool> parseVisibility(std::string_view value) {
    value = trim(value);
    if (value == "visible") return true;
    if (value == "hidden") return false;
    return parseBoolean(value);
}

struct ControlState {
    bool checked = false;
    bool disabled = false;
};

struct Appearance {
    float opacity = 1;
    std::array<float, 2> translation{};
    bool operator==(const Appearance&) const = default;
};

struct VisibilityTransition {
    using Time = std::chrono::steady_clock::time_point;
    bool visible;
    Appearance from, target;
    Time start{};
    float duration = 0;

    float progress(Time now) const {
        return duration > 0 ? std::clamp(std::chrono::duration<float>(now - start).count() / duration, 0.0f, 1.0f) : 1;
    }

    Appearance sample(Time now) const {
        const auto t = progress(now);
        return {std::lerp(from.opacity, target.opacity, t),
                {std::lerp(from.translation[0], target.translation[0], t),
                 std::lerp(from.translation[1], target.translation[1], t)}};
    }

    bool painting(Time now) const { return visible || progress(now) < 1; }

    void retarget(bool show, Appearance next, float seconds, Time now) {
        if (show == visible && next == target)
            return;
        from = sample(now);
        duration = (show || painting(now)) && from != next ? seconds : 0;
        visible = show;
        target = next;
        start = now;
    }
};

[[noreturn]] inline void fail(const SourceLocation& source, std::string message) {
    if (!source.file.empty())
        message = source.file.string() + ":" + std::to_string(source.line) + ":" +
                  std::to_string(source.column) + ": " + message;
    throw std::runtime_error(std::move(message));
}

inline bool identifier(std::string_view value) {
    auto letter = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; };
    if (value.empty() || !letter(value.front()))
        return false;
    for (char c : value)
        if (!letter(c) && (c < '0' || c > '9'))
            return false;
    return true;
}

inline void validatePath(std::string_view path, const SourceLocation& source) {
    for (;;) {
        const auto dot = path.find('.');
        if (!identifier(path.substr(0, dot)))
            fail(source, "invalid binding path '" + std::string(path) + "'");
        if (dot == path.npos)
            return;
        path.remove_prefix(dot + 1);
    }
}

inline std::string_view bindingPath(std::string_view expression, const SourceLocation& source) {
    if (!expression.starts_with("${") || !expression.ends_with('}'))
        fail(source, "expected a binding of the form ${name}");
    auto path = expression.substr(2, expression.size() - 3);
    validatePath(path, source);
    return path;
}

template <typename Visitor>
void visitTextParts(std::string_view text, const SourceLocation& source, Visitor&& visit) {
    for (auto start = text.find("${"); start != text.npos; start = text.find("${")) {
        if (start != 0)
            visit(text.substr(0, start), false);
        auto end = text.find('}', start + 2);
        if (end == text.npos)
            fail(source, "unterminated text binding");
        visit(bindingPath(text.substr(start, end - start + 1), source), true);
        text.remove_prefix(end + 1);
    }
    if (!text.empty())
        visit(text, false);
}

template <typename Visitor>
void visitTextColors(const Text& text, Visitor&& visit) {
    const std::string_view content = text.content;
    std::size_t offset = 0;
    auto boundary = [&](std::size_t index) {
        return index == content.size() || (static_cast<unsigned char>(content[index]) & 0xc0) != 0x80;
    };
    for (const auto& span : text.spans) {
        if (span.start < offset || span.start >= span.end || span.end > content.size() ||
            !boundary(span.start) || !boundary(span.end))
            fail(text.source, "text spans must be ordered, non-overlapping UTF-8 ranges within the text");
        if (span.start > offset) visit(content.substr(offset, span.start - offset), nullptr);
        visit(content.substr(span.start, span.end - span.start), &span);
        offset = span.end;
    }
    if (offset < content.size()) visit(content.substr(offset), nullptr);
}

// Walk the same inline template for binding discovery, grid measurement and painting.
template <typename Scope, typename Repeat, typename Emit>
void visitTextTemplate(const Text& text, const Scope& scope, Repeat repeat, Emit emit) {
    if (text.repeats.empty()) {
        visitTextColors(text, [&](auto part, auto color) { emit(part, color, scope); });
        return;
    }
    struct Run { std::size_t start, end; const TextSpan* color; };
    std::vector<Run> runs;
    visitTextColors(text, [&](std::string_view part, const TextSpan* color) {
        const auto start = static_cast<std::size_t>(part.data() - text.content.data());
        runs.push_back({start, start + part.size(), color});
    });
    auto walk = [&](auto& self, const auto& ranges, std::size_t start, std::size_t end, const Scope& local) -> void {
        auto literal = [&](std::size_t until) {
            for (auto run = std::ranges::upper_bound(runs, start, {}, &Run::end); start < until; ++run) {
                const auto stop = std::min(until, run->end);
                emit(std::string_view(text.content).substr(start, stop - start), run->color, local);
                start = stop;
            }
        };
        for (const auto& range : ranges) {
            if (range.start < start || range.end < range.start || range.end > end)
                fail(text.source, "invalid repeated span range");
            literal(range.start);
            repeat(local, range.listBinding, [&](const Scope& item) {
                self(self, range.children, range.start, range.end, item);
            });
            start = range.end;
        }
        literal(end);
    };
    walk(walk, text.repeats, 0, text.content.size(), scope);
}

template <typename Callback>
decltype(auto) resolve(const PropertyValue& scope, std::string_view path, Callback& callback) {
    auto dot = path.find('.');
    auto result = property(scope, path.substr(0, dot));
    if (dot == path.npos)
        return callback(result);
    return resolve(result, path.substr(dot + 1), callback);
}

template <typename Callback>
auto evaluate(const PropertyValue& scope, std::string_view name,
              const SourceLocation& source, Callback&& callback) {
    try {
        return resolve(scope, name, callback);
    } catch (const std::exception& error) {
        fail(source, "binding '" + std::string(name) + "': " + error.what());
    }
}

inline std::vector<PropertyValue> listItems(const PropertyValue& scope, std::string_view path,
                                            const SourceLocation& source) {
    return evaluate(scope, path, source, [](const auto& value) { return value.elements(); });
}

inline std::string interpolateText(std::string_view text, const PropertyValue& scope, const SourceLocation& source) {
    std::string content;
    visitTextParts(text, source, [&](std::string_view part, bool bound) {
        if (bound)
            content += evaluate(scope, part, source, [](const auto& value) { return toString(value); });
        else
            content += part;
    });
    return content;
}

Color templateColor(const TextSpan& span, const PropertyValue& scope, const SourceLocation& source);

inline void visitBoundText(const Text& text, const PropertyValue& scope, const auto& emit) {
    visitTextTemplate(text, scope, [&](const PropertyValue& parent, const auto& path, const auto& visit) {
        for (const auto& item : listItems(parent, path, text.source)) visit(item);
    }, [&](std::string_view part, const TextSpan* span, const PropertyValue& local) {
        if (span) {
            const auto color = templateColor(*span, local, text.source);
            emit(part, &color, local);
        } else emit(part, nullptr, local);
    });
}

inline bool inActiveGroup(const Node& node, const PropertyValue& scope) {
    if (node.activeGroup.empty() || node.activeKey.empty()) return false;
    return evaluate(scope, node.activeGroup, node.source, [&](const auto& value) {
        return value && toString(value) == node.activeKey;
    });
}

inline std::span<const std::string> resolvedClasses(const Node& node, const PropertyValue& scope,
                                                    std::vector<std::string>& expanded) {
    const bool selected = inActiveGroup(node, scope);
    if (std::ranges::any_of(node.classes, [](const auto& name) { return name.find("${") != name.npos; })) {
        for (const auto& name : node.classes) {
            if (name.find("${") == name.npos) {
                expanded.push_back(name);
                continue;
            }
            const auto value = interpolateText(name, scope, node.source);
            auto words = std::string_view(value);
            for (auto word = nextWord(words); !word.empty(); word = nextWord(words))
                expanded.emplace_back(word);
        }
    } else if (selected) {
        expanded = node.classes;
    } else {
        return node.classes;
    }
    if (selected && std::ranges::find(expanded, "active") == expanded.end()) expanded.emplace_back("active");
    return expanded;
}

inline bool hasSelectorState(const StyleRule& rule) {
    return rule.hover || rule.active || rule.focus || rule.visibility || rule.negative || rule.checked || rule.disabled;
}

inline std::optional<bool> styledVisibility(const Node& node, std::string_view tag,
                                             std::span<const StyleRule> rules, const PropertyValue& scope) {
    if (node.style.visibility) return node.style.visibility;
    std::vector<std::string> expanded;
    std::optional<std::span<const std::string>> classes;
    std::optional<bool> result;
    bool matchedClass = false;
    for (const auto& rule : rules) {
        if (!rule.style.visibility || hasSelectorState(rule) || rule.seriesName) continue;
        if (rule.className.empty()) {
            if (!matchedClass && rule.tagName == tag) result = rule.style.visibility;
        } else {
            if (!classes) classes = resolvedClasses(node, scope, expanded);
            if (std::ranges::find(*classes, rule.className) != classes->end()) {
                result = rule.style.visibility;
                matchedClass = true;
            }
        }
    }
    return result;
}

inline Style resolveStyle(const Node& node, std::string_view tag, const Style& inherited,
                          std::span<const StyleRule> rules, bool hovered, bool active, bool focused = false,
                          bool visible = true, const PropertyValue& scope = {}, std::string_view seriesName = {},
                          bool negative = false, ControlState control = {}) {
    std::vector<std::string> expanded;
    const auto classes = resolvedClasses(node, scope, expanded);
    auto result = inheritedStyle(inherited);
    // Apply rules in specificity order. Source order breaks ties.
    for (int specificity = 0; specificity < 8; ++specificity) {
        for (const auto& rule : rules) {
            const bool hasClass = !rule.className.empty();
            const bool stateRule = hasSelectorState(rule);
            if (specificity != 4 * stateRule + 2 * rule.seriesName.has_value() + hasClass ||
                (rule.hover && !hovered) || (rule.active && !active) || (rule.focus && !focused) ||
                (rule.visibility && *rule.visibility != visible) || (rule.negative && !negative) ||
                (rule.checked && !control.checked) || (rule.disabled && !control.disabled) ||
                (rule.seriesName && (seriesName.empty() || *rule.seriesName != seriesName)))
                continue;
            const bool matches = hasClass ? std::ranges::find(classes, rule.className) != classes.end()
                : rule.tagName == tag || (rule.tagName.empty() && (rule.seriesName || rule.negative));
            if (matches)
                overlayStyle(result, rule.style);
        }
    }
    overlayStyle(result, node.style);
    return result;
}

inline bool isBar(PlotSeries::Kind kind) {
    return kind == PlotSeries::Kind::bar || kind == PlotSeries::Kind::column;
}

struct PlotCoordinates {
    std::optional<std::size_t> categoryAxis;
    bool pie = false;
};

inline PlotCoordinates plotCoordinates(const Plot& plot, const auto& children) {
    PlotCoordinates result;
    std::size_t pies = 0;
    for (const Node& child : children) {
        const auto* series = dynamic_cast<const PlotSeries*>(&child);
        if (!series) continue;
        if (series->kind == PlotSeries::Kind::pie) {
            ++pies;
            if (!series->attributeBindings.contains("inner-radius") && !series->attributeBindings.contains("outer-radius") &&
                !(series->innerRadius >= 0 && series->innerRadius < series->outerRadius && series->outerRadius <= 1))
                fail(series->source, "pie radii must satisfy 0 <= inner-radius < outer-radius <= 1");
            if (const auto* offset = std::get_if<float>(&series->outset); offset && !(*offset >= 0 && std::isfinite(*offset)))
                fail(series->source, "pie outset must be finite and nonnegative");
        } else if (isBar(series->kind)) {
            const std::size_t axis = series->kind == PlotSeries::Kind::bar ? 1 : 0;
            if (result.categoryAxis && *result.categoryAxis != axis)
                fail(series->source, "a plot cannot mix horizontal bars and vertical columns");
            result.categoryAxis = axis;
        }
    }
    if (pies && pies != children.size()) fail(plot.source, "a pie plot only accepts pie series");
    if (pies) return {0, true};
    return result;
}

inline PlotCoordinates plotCoordinates(const Plot& plot) {
    return plotCoordinates(plot, plot.children | std::views::transform([](const auto& child) -> const Node& { return *child; }));
}

constexpr bool shortcutModifier(KeyboardModifierState mods) {
    return (mods.controlPressed() || mods.SuperPressed()) && !mods.altPressed();
}

struct TextEditor {
    std::uint64_t field = 0;
    std::size_t caret = 0, anchor = 0;
    float scroll = 0;
    bool revealCaret = true, upstream = false;
    std::optional<float> preferredX;
    size_t pendingMarkerWidth = 0;
    std::chrono::steady_clock::time_point blinkStart{};

    bool caretVisible(std::chrono::steady_clock::time_point now) const {
        using namespace std::chrono_literals;
        return now <= blinkStart || ((now - blinkStart) / 500ms) % 2 == 0;
    }

    void clamp(std::size_t length) {
        caret = std::min(caret, length);
        anchor = std::min(anchor, length);
    }

    std::pair<std::size_t, std::size_t> selection() const { return std::minmax(caret, anchor); }

    void move(std::size_t to, bool extend = false) {
        blinkStart = std::chrono::steady_clock::now();
        revealCaret = true;
        upstream = false;
        preferredX.reset();
        pendingMarkerWidth = 0;
        caret = to;
        if (!extend)
            anchor = to;
    }

    bool replace(std::u32string& text, std::u32string_view replacement) {
        auto [first, last] = selection();
        const bool changed = std::u32string_view(text).substr(first, last - first) != replacement;
        if (changed)
            text.replace(first, last - first, replacement);
        move(first + replacement.size());
        return changed;
    }
};

} // namespace hotfish::canvas::detail

#endif
