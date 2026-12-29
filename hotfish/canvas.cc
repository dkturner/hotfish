// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "canvas_grid.hpp"
#include "canvas_instances.hpp"

#include HOTFISH_EXPAT_HEADER

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iterator>
#include <type_traits>
#include <unordered_map>

namespace hotfish::canvas {
namespace {

using detail::bindingPath;
using detail::fail;
using detail::nextWord;
using detail::trim;

std::string read(const std::filesystem::path& file) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream)
        fail({file}, "cannot open file");
    return {std::istreambuf_iterator<char>(stream), {}};
}

float number(std::string_view value, const SourceLocation& source) {
    if (value.empty())
        fail(source, "expected a number");
    float result;
    auto end = std::from_chars(value.data(), value.data() + value.size(), result);
    if (end.ec != std::errc{} || end.ptr != value.data() + value.size() || !std::isfinite(result))
        fail(source, "invalid number '" + std::string(value) + "'");
    return result;
}

float pixels(std::string_view value, const SourceLocation& source, bool allowNegative = false) {
    if (value.ends_with("px"))
        value.remove_suffix(2);
    else if (value != "0")
        fail(source, "expected a length in px");
    const float result = number(value, source);
    if (result < 0 && !allowNegative)
        fail(source, "length cannot be negative");
    return result;
}

float gridLength(std::string_view value, const SourceLocation& source) {
    if (value.ends_with("px")) value.remove_suffix(2);
    const auto length = number(value, source);
    if (length < 0) fail(source, "grid lengths must be nonnegative");
    return length;
}

std::vector<GridTrack> gridTracks(std::string_view value, const SourceLocation& source) {
    using Kind = GridTrack::Kind;
    std::vector<GridTrack> tracks;
    for (auto word = nextWord(value); !word.empty(); word = nextWord(value)) {
        if (word == "auto") {
            tracks.push_back({});
        } else if (word.ends_with("fr")) {
            const auto fraction = number(word.substr(0, word.size() - 2), source);
            if (fraction < 0) fail(source, "grid fractions must be nonnegative");
            tracks.push_back({Kind::fraction, fraction});
        } else {
            tracks.push_back({Kind::fixed, gridLength(word, source)});
        }
    }
    if (tracks.empty()) fail(source, "expected at least one grid track");
    if (tracks.size() > detail::maxGridTracks) fail(source, "too many grid tracks");
    return tracks;
}

std::array<float, 2> gridGap(std::string_view value, const SourceLocation& source) {
    const auto row = gridLength(nextWord(value), source);
    const auto column = nextWord(value);
    if (!trim(value).empty()) fail(source, "grid gap requires one or two lengths");
    return {column.empty() ? row : gridLength(column, source), row};
}

std::size_t gridIndex(std::string_view value, const SourceLocation& source) {
    value = trim(value);
    if (value.empty()) fail(source, "expected a grid index or span");
    std::size_t index = 0;
    const auto end = std::from_chars(value.data(), value.data() + value.size(), index);
    if (end.ec != std::errc{} || end.ptr != value.data() + value.size() ||
        !index || index > detail::maxGridTracks)
        fail(source, "expected a positive grid index or span within the supported track range");
    return index;
}

GridPlacement gridPlacement(std::optional<std::string_view> value, std::optional<std::string_view> alias,
                            const SourceLocation& source) {
    GridPlacement result;
    std::optional<std::size_t> span;
    if (value) {
        const auto slash = value->find('/');
        const auto start = trim(value->substr(0, slash));
        auto rest = start;
        if (slash == value->npos && nextWord(rest) == "span")
            span = gridIndex(rest, source);
        else {
            if (start != "auto") result.start = gridIndex(start, source);
            if (slash != value->npos) {
                const auto end = trim(value->substr(slash + 1));
                rest = end;
                if (nextWord(rest) == "span") {
                    span = gridIndex(rest, source);
                } else {
                    const auto line = gridIndex(end, source);
                    if (!result.start || line <= *result.start)
                        fail(source, "grid end must follow its explicit start");
                    span = line - *result.start;
                }
            }
        }
    }
    if (alias) {
        const auto count = gridIndex(*alias, source);
        if (span && *span != count) fail(source, "conflicting grid spans");
        span = count;
    }
    result.span = span.value_or(1);
    if (result.span > detail::maxGridTracks - result.start.value_or(1) + 1)
        fail(source, "grid placement exceeds the supported track range");
    return result;
}

Number numberBinding(std::string_view value, const SourceLocation& source) {
    value = trim(value);
    if (value.starts_with("${")) return std::string(bindingPath(value, source));
    return number(value, source);
}

Coordinates coordinates(std::string_view value, const SourceLocation& source) {
    const auto comma = value.find(',');
    if (comma == value.npos)
        fail(source, "expected two comma-separated coordinates");
    return {numberBinding(value.substr(0, comma), source), numberBinding(value.substr(comma + 1), source)};
}

Visibility visibility(std::string_view value, const SourceLocation& source) {
    value = trim(value);
    if (value.starts_with("${"))
        return std::string(bindingPath(value, source));
    if (auto visible = detail::parseVisibility(value))
        return *visible;
    fail(source, "expected visible, hidden, true, false, or a visibility binding");
}

Boolean booleanBinding(std::string_view value, const SourceLocation& source) {
    value = trim(value);
    if (value.starts_with("${"))
        return std::string(bindingPath(value, source));
    if (auto parsed = detail::parseBoolean(value))
        return *parsed;
    fail(source, "expected true, false, or a Boolean binding");
}

Color color(std::string_view value, const SourceLocation& source) {
    if (value == "black") return {0, 0, 0, 1};
    if (value == "white") return {1, 1, 1, 1};
    if (value == "red") return {1, 0, 0, 1};
    if (value == "blue") return {0, 0, 1, 1};
    if (value == "transparent") return {0, 0, 0, 0};
    if (!value.starts_with('#'))
        fail(source, "unsupported color '" + std::string(value) + "'");
    value.remove_prefix(1);
    const bool shortForm = value.size() == 3 || value.size() == 4;
    const auto digits = shortForm ? 1u : 2u;
    if (!shortForm && value.size() != 6 && value.size() != 8)
        fail(source, "expected an RGB or RGBA hex color");
    Color result{0, 0, 0, 1};
    for (std::size_t i = 0; i < value.size(); i += digits) {
        unsigned channel;
        auto parsed = std::from_chars(value.data() + i, value.data() + i + digits, channel, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + i + digits)
            fail(source, "invalid hex color");
        result[i / digits] = channel / (shortForm ? 15.0f : 255.0f);
    }
    return result;
}

std::vector<std::string_view> commaSeparated(std::string_view value) {
    std::vector<std::string_view> parts;
    for (;;) {
        auto comma = value.find(',');
        parts.push_back(trim(value.substr(0, comma)));
        if (comma == value.npos)
            return parts;
        value.remove_prefix(comma + 1);
    }
}

LinearGradient gradient(std::string_view value, const SourceLocation& source) {
    if (!value.ends_with(')'))
        fail(source, "expected ')' after linear-gradient");
    constexpr std::string_view prefix = "linear-gradient(";
    auto parts = commaSeparated(value.substr(prefix.size(), value.size() - prefix.size() - 1));
    float angle = 180;
    if (parts.size() == 3) {
        auto direction = parts.front();
        if (direction.ends_with("deg"))
            angle = number(direction.substr(0, direction.size() - 3), source);
        else if (direction == "to top") angle = 0;
        else if (direction == "to right") angle = 90;
        else if (direction == "to bottom") angle = 180;
        else if (direction == "to left") angle = 270;
        else
            fail(source, "expected a gradient angle in degrees or a side");
    } else if (parts.size() != 2)
        fail(source, "linear-gradient requires two colors");
    return {color(parts[parts.size() - 2], source), color(parts.back(), source), angle};
}

float percentage(std::string_view value, const SourceLocation& source) {
    if (!value.ends_with('%')) fail(source, "expected a percentage");
    return number(value.substr(0, value.size() - 1), source) / 100;
}

RadialGradient radialGradient(std::string_view value, const SourceLocation& source) {
    constexpr std::string_view prefix = "radial-gradient(";
    if (!value.ends_with(')')) fail(source, "expected ')' after radial-gradient");
    auto parts = commaSeparated(value.substr(prefix.size(), value.size() - prefix.size() - 1));
    if (parts.size() != 2 && parts.size() != 3) fail(source, "radial-gradient requires two colors");
    RadialGradient result{color(parts[parts.size() - 2], source), color(parts.back(), source)};
    if (parts.size() == 3) {
        auto prelude = parts.front();
        auto word = nextWord(prelude);
        if (word == "circle") word = nextWord(prelude);
        if (word == "closest-side" || word == "farthest-corner") {
            result.closestSide = word == "closest-side";
            word = nextWord(prelude);
        }
        if (word == "at") {
            auto x = nextWord(prelude), y = nextWord(prelude);
            if (x.empty()) fail(source, "expected a gradient center after 'at'");
            if (x == "top" || x == "bottom" || y == "left" || y == "right") std::swap(x, y);
            auto coordinate = [&](std::string_view token, std::string_view first, std::string_view last) {
                if (token.empty() || token == "center") return 0.5f;
                if (token == first) return 0.0f;
                if (token == last) return 1.0f;
                return percentage(token, source);
            };
            result.center = {coordinate(x, "left", "right"), coordinate(y, "top", "bottom")};
            word = nextWord(prelude);
        }
        if (!word.empty() || parts.front().empty()) fail(source, "invalid circular gradient geometry");
    }
    return result;
}

std::vector<BoxShadow> shadows(std::string_view value, const SourceLocation& source) {
    std::vector<BoxShadow> result;
    if (value == "none")
        return result;
    for (auto entry : commaSeparated(value)) {
        auto first = nextWord(entry);
        const bool inset = first == "inset";
        if (inset)
            first = nextWord(entry);
        auto x = pixels(first, source, true);
        auto y = pixels(nextWord(entry), source, true);
        auto last = nextWord(entry);
        float blur = 0, spread = 0;
        if (!trim(entry).empty()) {
            blur = pixels(last, source);
            last = nextWord(entry);
        }
        if (!trim(entry).empty()) {
            spread = pixels(last, source, true);
            last = nextWord(entry);
        }
        if (!trim(entry).empty())
            fail(source, "unexpected value after box-shadow color");
        result.push_back({{x, y}, blur, spread, color(last, source), inset});
    }
    return result;
}

void declaration(Style& style, std::string_view name, std::string_view value,
                 const SourceLocation& source) {
    if (name == "background") {
        style.radialGradient.reset();
        if (value.starts_with("radial-gradient(")) {
            style.radialGradient = radialGradient(value, source);
            style.background.reset();
            style.backgroundGradient.reset();
        } else if (value.starts_with("linear-gradient(")) {
            style.backgroundGradient = gradient(value, source);
            style.background.reset();
        } else {
            style.background = color(value, source);
            style.backgroundGradient.reset();
        }
    } else if (name == "visibility") {
        if (value == "visible") style.visibility = true;
        else if (value == "hidden") style.visibility = false;
        else fail(source, "visibility must be visible or hidden");
    } else if (name == "opacity")
        style.opacity = std::clamp(number(value, source), 0.0f, 1.0f);
    else if (name == "translate") {
        std::array<float, 2> offset{};
        if (value != "none") {
            offset[0] = pixels(nextWord(value), source, true);
            if (auto y = nextWord(value); !y.empty())
                offset[1] = pixels(y, source, true);
            if (!trim(value).empty())
                fail(source, "expected one or two lengths for translate");
        }
        style.translation = offset;
    } else if (name == "transition-duration") {
        float units = 1;
        if (value.ends_with("ms")) {
            units = 0.001f;
            value.remove_suffix(2);
        } else if (value.ends_with('s')) {
            value.remove_suffix(1);
        } else if (value != "0")
            fail(source, "expected a duration in ms or s");
        const auto seconds = number(value, source) * units;
        if (seconds < 0)
            fail(source, "duration cannot be negative");
        style.transitionDuration = seconds;
    } else if (name == "box-shadow")
        style.boxShadows = shadows(value, source);
    else if (name == "stroke-width")
        style.strokeWidth = pixels(value, source);
    else if (name == "color")
        style.color = color(value, source);
    else if (name == "corner-radius" || name == "border-radius")
        style.cornerRadius = pixels(value, source);
    else if (name == "corner-shape") {
        if (value == "round") style.cornerShape = CornerShape::round;
        else if (value == "bevel") style.cornerShape = CornerShape::bevel;
        else fail(source, "corner-shape must be round or bevel");
    } else if (name == "font-size")
        style.fontSize = pixels(value, source);
    else if (name == "letter-spacing")
        style.letterSpacing = value == "normal" ? 0.0f : pixels(value, source, true);
    else if (name == "border") {
        auto width = pixels(nextWord(value), source);
        if (nextWord(value) != "solid")
            fail(source, "only solid borders are supported");
        style.border = Border{width, color(trim(value), source)};
    } else if (name == "pointer-events") {
        if (value == "auto") style.pointerEvents = true;
        else if (value == "none") style.pointerEvents = false;
        else fail(source, "pointer-events must be auto or none");
    } else if (name == "text-wrap") {
        if (value == "wrap") style.textWrap = TextWrap::wrap;
        else if (value == "nowrap") style.textWrap = TextWrap::nowrap;
        else fail(source, "text-wrap must be wrap or nowrap");
    } else if (name == "vertical-alignment" || name == "vertical-align") {
        if (value == "top") style.verticalAlignment = VerticalAlignment::top;
        else if (value == "middle" || value == "center") style.verticalAlignment = VerticalAlignment::center;
        else if (value == "bottom") style.verticalAlignment = VerticalAlignment::bottom;
        else fail(source, "vertical-alignment must be top, center, middle or bottom");
    } else if (name == "text-align") {
        if (value == "left") style.textAlign = TextAlign::left;
        else if (value == "center") style.textAlign = TextAlign::center;
        else if (value == "right") style.textAlign = TextAlign::right;
        else fail(source, "unsupported text alignment");
    } else if (name == "font-family") {
        style.fontFamilies.clear();
        for (;;) {
            auto comma = value.find(',');
            auto family = trim(value.substr(0, comma));
            if (family.size() >= 2 && (family.front() == '\'' || family.front() == '"') &&
                family.front() == family.back())
                family = family.substr(1, family.size() - 2);
            if (family.empty())
                fail(source, "empty font family");
            style.fontFamilies.emplace_back(family);
            if (comma == value.npos)
                break;
            value.remove_prefix(comma + 1);
        }
    } else
        fail(source, "unsupported CSS property '" + std::string(name) + "'");
}

constexpr std::string_view cssNameCharacters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

bool constantName(std::string_view name) {
    return name.starts_with("--") && name.size() > 2 && name.find_first_not_of(cssNameCharacters) == name.npos;
}

std::size_t quotedEnd(std::string_view text, std::size_t start, const SourceLocation& source) {
    const char quote = text[start];
    for (auto end = start + 1; end < text.size(); ++end) {
        if (text[end] == quote)
            return end;
        if (text[end] == '\\')
            ++end;
    }
    fail(source, "unterminated CSS string");
}

using CssConstants = std::unordered_map<std::string_view, std::string_view>;

std::string expandConstants(std::string_view text, const CssConstants& constants, const SourceLocation& source,
                            std::vector<std::string_view>& resolving) {
    std::string result;
    for (std::size_t pos = 0; pos < text.size();) {
        if (text[pos] == '\'' || text[pos] == '"') {
            auto end = quotedEnd(text, pos, source) + 1;
            result += text.substr(pos, end - pos);
            pos = end;
            continue;
        }
        if (!text.substr(pos).starts_with("var(") ||
            (pos > 0 && cssNameCharacters.find(text[pos - 1]) != text.npos)) {
            result += text[pos++];
            continue;
        }

        const auto start = pos + 4;
        auto end = start, comma = text.npos;
        std::size_t depth = 0;
        for (; end < text.size(); ++end) {
            const char c = text[end];
            if (c == '\'' || c == '"')
                end = quotedEnd(text, end, source);
            else if (c == '(')
                ++depth;
            else if (c == ')') {
                if (depth == 0)
                    break;
                --depth;
            } else if (c == ',' && depth == 0 && comma == text.npos)
                comma = end;
        }
        if (end == text.size())
            fail(source, "expected ')' after var(");
        const auto name = trim(text.substr(start, std::min(comma, end) - start));
        if (!constantName(name))
            fail(source, "var() requires a CSS constant name beginning with --");
        if (auto found = constants.find(name); found != constants.end()) {
            if (std::ranges::find(resolving, name) != resolving.end())
                fail(source, "cyclic CSS constant '" + std::string(name) + "'");
            resolving.push_back(name);
            result += expandConstants(found->second, constants, source, resolving);
            resolving.pop_back();
        } else if (comma != text.npos) {
            result += expandConstants(trim(text.substr(comma + 1, end - comma - 1)), constants, source, resolving);
        } else {
            fail(source, "undefined CSS constant '" + std::string(name) + "'");
        }
        pos = end + 1;
    }
    return result;
}

void stripCssComments(std::string& contents, const std::filesystem::path& file) {
    for (auto start = contents.find("/*"); start != contents.npos; start = contents.find("/*", start)) {
        const auto end = contents.find("*/", start + 2);
        if (end == contents.npos)
            fail({file}, "unterminated CSS comment");
        for (; start < end + 2; ++start)
            if (contents[start] != '\n')
                contents[start] = ' ';
    }
}

template <typename Handler>
void forEachDeclaration(std::string_view css, const SourceLocation& source, Handler&& handler) {
    while (!(css = trim(css)).empty()) {
        const auto end = css.find(';');
        const auto item = trim(css.substr(0, end));
        css.remove_prefix(end == css.npos ? css.size() : end + 1);
        if (item.empty())
            continue;
        const auto colon = item.find(':');
        if (colon == item.npos)
            fail(source, "expected a CSS declaration");
        handler(trim(item.substr(0, colon)), trim(item.substr(colon + 1)));
    }
}

std::string_view resolveCssValue(std::string_view value, const CssConstants& constants, const SourceLocation& source,
                                std::string& expanded) {
    if (value.find("var(") == value.npos)
        return value;
    std::vector<std::string_view> resolving;
    expanded = expandConstants(value, constants, source, resolving);
    return trim(expanded);
}

void parseStylesheet(Canvas& canvas, std::string contents, const std::filesystem::path& file) {
    stripCssComments(contents, file);
    struct Rule {
        StyleRule styleRule;
        SourceLocation source;
        bool root;
        std::vector<std::pair<std::string_view, std::string_view>> declarations;
    };
    CssConstants constants;
    std::vector<Rule> rules;
    std::string_view css(contents);
    while (!(css = trim(css)).empty()) {
        const auto line = std::count(contents.c_str(), css.data(), '\n') + 1;
        const SourceLocation source{file, static_cast<std::size_t>(line), 1};
        auto open = css.find('{');
        auto close = css.find('}');
        if (open == css.npos || close == css.npos || close < open)
            fail(source, "expected a CSS rule");
        auto selector = trim(css.substr(0, open));
        auto declarations = css.substr(open + 1, close - open - 1);
        css.remove_prefix(close + 1);
        StyleRule rule;
        if (selector.ends_with(":hover")) {
            selector.remove_suffix(6);
            rule.hover = true;
        } else if (selector.ends_with(":active")) {
            selector.remove_suffix(7);
            rule.active = true;
        } else if (selector.ends_with(":focus")) {
            selector.remove_suffix(6);
            rule.focus = true;
        } else if (selector.ends_with(":visible")) {
            selector.remove_suffix(8);
            rule.visibility = true;
        } else if (selector.ends_with(":hidden")) {
            selector.remove_suffix(7);
            rule.visibility = false;
        } else if (selector.ends_with(":negative")) {
            selector.remove_suffix(9);
            rule.negative = true;
        } else if (selector.ends_with(":checked")) {
            selector.remove_suffix(8);
            rule.checked = true;
        } else if (selector.ends_with(":disabled")) {
            selector.remove_suffix(9);
            rule.disabled = true;
        }
        if (auto attribute = selector.find("[series="); attribute != selector.npos) {
            auto value = selector.substr(attribute + 8);
            if (value.size() < 4 || (value.front() != '\'' && value.front() != '"') ||
                quotedEnd(value, 0, source) != value.size() - 2 || !value.ends_with(']'))
                fail(source, "expected a quoted series name in [series=...]");
            rule.seriesName = value.substr(1, value.size() - 3);
            selector = selector.substr(0, attribute);
        }
        const bool root = selector == "canvas";
        if (root && (rule.hover || rule.active || rule.focus || rule.checked || rule.disabled))
            fail(source, "the canvas selector does not support input states");
        if (root && (rule.negative || rule.seriesName))
            fail(source, "the canvas selector does not support plot states");
        const bool classSelector = selector.starts_with('.');
        if (classSelector)
            selector.remove_prefix(1);
        if ((selector.empty() && (classSelector || (!rule.seriesName && !rule.negative))) ||
            selector.find_first_not_of(cssNameCharacters) != selector.npos)
            fail(source, "expected a tag or class selector");
        (classSelector ? rule.className : rule.tagName) = selector;
        auto& parsed = rules.emplace_back(Rule{std::move(rule), source, root, {}});
        forEachDeclaration(declarations, source, [&](std::string_view name, std::string_view value) {
            if (name.starts_with("--")) {
                if (!root || parsed.styleRule.visibility)
                    fail(source, "CSS constants can only be declared in a canvas rule");
                if (!constantName(name))
                    fail(source, "invalid CSS constant name '" + std::string(name) + "'");
                constants.insert_or_assign(name, value);
            } else {
                parsed.declarations.emplace_back(name, value);
            }
        });
    }

    for (auto& [rule, source, root, declarations] : rules) {
        for (const auto& [name, rawValue] : declarations) {
            std::string expanded;
            const auto value = resolveCssValue(rawValue, constants, source, expanded);
            const bool plainCanvas = root && !rule.visibility;
            if (name == "visibility") {
                if (detail::hasSelectorState(rule) || rule.seriesName)
                    fail(source, "visibility requires a plain tag or class selector");
                declaration(rule.style, name, value, source);
            } else if (plainCanvas && name == "canvas-opacity") {
                canvas.opacity = std::clamp(number(value, source), 0.0f, 1.0f);
            } else if (plainCanvas && (name == "font-family" || name == "font-size" || name == "letter-spacing" || name == "text-wrap"))
                declaration(canvas.style, name, value, source);
            else if (root && name != "background" && name != "opacity" && name != "translate" && name != "transition-duration")
                fail(source, "unsupported CSS property '" + std::string(name) + "' for this canvas selector");
            else
                declaration(rule.style, name, value, source);
        }
        if (!root || rule.style.hasBackground() || rule.style.opacity || rule.style.translation || rule.style.transitionDuration || rule.style.visibility)
            canvas.stylesheet.push_back(std::move(rule));
    }
}

static Scale parseScale(std::string_view value, const SourceLocation& source) {
    if (value == "none") return Scale::none;
    if (value == "bestfit") return Scale::bestfit;
    if (value == "maxfit") return Scale::maxfit;
    fail(source, "unsupported canvas scale");
}

// These attributes use the same literal grammar at load time and after interpolation.
bool literalAttribute(Node& node, std::string_view key, std::string_view value,
                      const std::filesystem::path& directory, bool parseBindings = true) {
    const auto& source = node.source;
    const bool bound = parseBindings && value.find("${") != value.npos;
    auto assign = [&](const auto& setter) {
        if (bound) node.attributeBindings.emplace(key, value);
        else setter();
        return true;
    };
    if (key == "active-key") return assign([&] {
        if (trim(value).empty()) fail(source, "active-key must be nonempty");
        node.activeKey = value;
    });
    if (auto* canvas = dynamic_cast<Canvas*>(&node)) {
        if (key == "vsize") return assign([&] {
            auto size = coordinates(value, source);
            for (std::size_t i = 0; i < 2; ++i) {
                const auto* n = std::get_if<float>(&size[i]);
                if (!n || *n <= 0) fail(source, "canvas vsize must contain two positive constants");
                canvas->virtualSize[i] = *n;
            }
        });
        if (key == "scale") return assign([&] { canvas->scale = parseScale(value, source); });
    }
    if (auto* image = dynamic_cast<Image*>(&node)) {
        if (key == "src") return assign([&] {
            if (trim(value).empty()) fail(source, "an image requires a src path");
            image->src = std::filesystem::absolute(directory / value);
        });
        if (key == "scale") return assign([&] { image->scale = parseScale(value, source); });
        if (key == "src-bb") return assign([&] {
            const auto parts = commaSeparated(value);
            std::array<uint32_t, 4> box;
            if (parts.size() != box.size()) fail(source, "src-bb requires x,y,width,height in pixels");
            for (std::size_t i = 0; i < box.size(); ++i) {
                const auto part = parts[i];
                const auto end = part.data() + part.size();
                const auto parsed = std::from_chars(part.data(), end, box[i]);
                if (parsed.ec != std::errc{} || parsed.ptr != end)
                    fail(source, "src-bb requires nonnegative integer pixel coordinates and dimensions");
            }
            if (!box[2] || !box[3]) fail(source, "src-bb requires positive width and height");
            image->srcBB = box;
        });
    }
    if (auto* input = dynamic_cast<TextInput*>(&node)) {
        if (key == "placeholder") return assign([&] { input->placeholder = value; });
        if (input->mode != TextInput::Mode::singleLine && key == "format") return assign([&] {
            if (value == "markdown") input->mode = TextInput::Mode::markdown;
            else if (value == "plain") input->mode = TextInput::Mode::multiline;
            else fail(source, "textarea format must be plain or markdown");
        });
    }
    if (auto* button = dynamic_cast<Button*>(&node); button && key == "format") return assign([&] {
        if (value == "bold") button->format = Emphasis::bold;
        else if (value == "italic") button->format = Emphasis::italic;
        else fail(source, "button format must be bold or italic");
    });
    if (auto* slider = dynamic_cast<Slider*>(&node); slider && key == "orientation") return assign([&] {
        if (value == "horizontal") slider->orientation = Slider::Orientation::horizontal;
        else if (value == "vertical") slider->orientation = Slider::Orientation::vertical;
        else fail(source, "a slider orientation must be horizontal or vertical");
    });
    if (auto* grid = dynamic_cast<Grid*>(&node)) {
        if (key == "columns") return assign([&] { grid->columns = gridTracks(value, source); });
        if (key == "rows") return assign([&] { grid->rows = gridTracks(value, source); });
        if (key == "gap") return assign([&] { grid->gap = gridGap(value, source); });
    }
    if (auto* axis = dynamic_cast<PlotAxis*>(&node)) {
        if (key == "label") return assign([&] { axis->label = value; });
        if (key == "name") return assign([&] {
            if (value == "X" || value == "x") axis->dimension = PlotAxis::Dimension::x;
            else if (value == "Y" || value == "y") axis->dimension = PlotAxis::Dimension::y;
            else fail(source, "an axis name must be X or Y");
        });
    }
    if (auto* series = dynamic_cast<PlotSeries*>(&node)) {
        if ((detail::isBar(series->kind) || series->kind == PlotSeries::Kind::area) && key == "stack")
            return assign([&] { series->stack = trim(value); });
        if (series->kind == PlotSeries::Kind::pie && (key == "inner-radius" || key == "outer-radius"))
            return assign([&] {
                value = trim(value);
                (key == "inner-radius" ? series->innerRadius : series->outerRadius) =
                    value.ends_with('%') ? percentage(value, source) : number(value, source);
            });
    }
    return false;
}

class XmlReader {
public:
    explicit XmlReader(const std::filesystem::path& path) : path(path), parser(XML_ParserCreate("UTF-8")) {
        if (!parser)
            throw std::bad_alloc();
        XML_SetUserData(parser, this);
        XML_SetElementHandler(parser, startElement, endElement);
        XML_SetCharacterDataHandler(parser, characters);
        XML_SetStartDoctypeDeclHandler(parser, doctype);
    }

    ~XmlReader() { XML_ParserFree(parser); }

    std::unique_ptr<Canvas> parse(std::string_view xml, std::optional<std::string_view> css,
                                  const std::filesystem::path& cssFile = "<stylesheet>") {
        if (xml.size() > std::numeric_limits<int>::max())
            fail({path}, "canvas document is too large");
        if (XML_Parse(parser, xml.data(), static_cast<int>(xml.size()), XML_TRUE) == XML_STATUS_ERROR) {
            if (error)
                std::rethrow_exception(error);
            fail(source(), XML_ErrorString(XML_GetErrorCode(parser)));
        }
        if (css) {
            canvas->attributeBindings.erase("stylesheet");
            parseStylesheet(*canvas, std::string(*css), cssFile);
        } else if (!stylesheet.empty()) {
            const auto file = path.parent_path() / stylesheet;
            parseStylesheet(*canvas, read(file), file);
        }
        canvas->bindingRequirements();
        return std::move(canvas);
    }

private:
    static bool activeAttribute(Node& node, std::string_view key, std::string_view value, const SourceLocation& source) {
        if (key == "active-group") {
            node.activeGroup = bindingPath(trim(value), source);
            return true;
        }
        return false;
    }

    struct Element {
        Node* node;
        Container* container = nullptr;
        Text* text = nullptr;
        std::optional<Color> textColor;
        std::string* caption = nullptr;
        TextRepeat* repeatedSpan = nullptr;
        std::string colorTemplate;
    };

    const std::filesystem::path& path;
    XML_Parser parser;
    std::exception_ptr error;
    std::unique_ptr<Canvas> canvas;
    std::vector<Element> stack;
    std::filesystem::path stylesheet;

    SourceLocation source() const {
#if XML_MAJOR_VERSION > 2 || (XML_MAJOR_VERSION == 2 && XML_MINOR_VERSION >= 9)
        const auto line = XML_GetCurrentLineNumber64(parser);
        const auto column = XML_GetCurrentColumnNumber64(parser);
#else
        const auto line = XML_GetCurrentLineNumber(parser);
        const auto column = XML_GetCurrentColumnNumber(parser);
#endif
        return {path, std::size_t(line), std::size_t(column) + 1};
    }

    template <typename Callback>
    void dispatch(Callback&& callback) noexcept {
        if (error)
            return;
        try {
            callback();
        } catch (...) {
            error = std::current_exception();
            XML_StopParser(parser, XML_FALSE);
        }
    }

    static void XMLCALL startElement(void* data, const char* name, const char** attributes) {
        auto& reader = *static_cast<XmlReader*>(data);
        reader.dispatch([&] { reader.start(name, attributes); });
    }

    static void XMLCALL endElement(void* data, const char*) {
        auto& reader = *static_cast<XmlReader*>(data);
        if (!reader.error) reader.dispatch([&] {
            if (auto* caption = reader.stack.back().caption)
                *caption = std::string(trim(*caption));
            if (const auto& element = reader.stack.back(); element.repeatedSpan)
                element.repeatedSpan->end = element.text->content.size();
            reader.stack.pop_back();
        });
    }

    static void XMLCALL characters(void* data, const char* characters, int length) {
        auto& reader = *static_cast<XmlReader*>(data);
        reader.dispatch([&] {
            std::string_view text(characters, length);
            if (!reader.stack.empty() && reader.stack.back().text) {
                const auto& element = reader.stack.back();
                auto& label = *element.text;
                const auto start = label.content.size();
                label.content.append(text);
                if (element.textColor && !text.empty()) {
                    if (!label.spans.empty() && label.spans.back().end == start &&
                        label.spans.back().color == *element.textColor && label.spans.back().colorTemplate == element.colorTemplate)
                        label.spans.back().end = label.content.size();
                    else
                        label.spans.push_back({start, label.content.size(), *element.textColor, element.colorTemplate});
                }
            } else if (!reader.stack.empty() && reader.stack.back().caption)
                reader.stack.back().caption->append(text);
            else if (!trim(text).empty())
                fail(reader.source(), "character data is only allowed inside text, button, or checkbox");
        });
    }

    static void XMLCALL doctype(void* data, const char*, const char*, const char*, int) {
        auto& reader = *static_cast<XmlReader*>(data);
        reader.dispatch([&] { fail(reader.source(), "DOCTYPE is unsupported in Canvas XML"); });
    }

    void start(std::string_view name, const char** attrs) {
        const auto location = source();
        if (stack.empty()) {
            if (name != "canvas")
                fail(location, "expected a canvas root element");
            canvas = std::make_unique<Canvas>();
            canvas->source = location;
            for (; *attrs; attrs += 2) {
                std::string_view key(attrs[0]), value(attrs[1]);
                if (literalAttribute(*canvas, key, value, path.parent_path())) continue;
                if (key == "visibility")
                    canvas->visibility = visibility(value, location);
                else if (key == "class")
                    for (auto word = nextWord(value); !word.empty(); word = nextWord(value))
                        canvas->classes.emplace_back(word);
                else if (key == "stylesheet") {
                    if (value.find("${") != value.npos) {
                        canvas->attributeBindings.emplace(key, value);
                        canvas->assetDirectory = std::filesystem::absolute(path).parent_path();
                    } else stylesheet = value;
                }
                else if (!activeAttribute(*canvas, key, value, location))
                    fail(location, "unsupported canvas attribute '" + std::string(key) + "'");
            }
            stack.push_back({canvas.get(), canvas.get()});
            return;
        }

        if (name == "span") {
            auto* text = stack.back().text;
            if (!text) fail(location, "a span must be inside text");
            std::optional<Color> foreground;
            std::string list, colorTemplate;
            for (; *attrs; attrs += 2) {
                const std::string_view key(attrs[0]);
                if (key == "color") {
                    const std::string_view value(attrs[1]);
                    if (value.find("${") == value.npos) foreground = color(trim(value), location);
                    else { foreground = Color{}; colorTemplate = value; }
                }
                else if (key == "list-binding") list = bindingPath(attrs[1], location);
                else fail(location, "unsupported span attribute '" + std::string(key) + "'");
            }
            if (!foreground) fail(location, "a span requires a color attribute");
            TextRepeat* repeat = nullptr;
            if (!list.empty()) {
                auto* ranges = &text->repeats;
                for (const auto& ancestor : stack)
                    if (ancestor.repeatedSpan) ranges = &ancestor.repeatedSpan->children;
                repeat = &ranges->emplace_back(TextRepeat{text->content.size(), text->content.size(), std::move(list)});
            }
            stack.push_back({nullptr, nullptr, text, foreground, nullptr, repeat, std::move(colorTemplate)});
            return;
        }

        auto* parent = stack.back().container;
        const bool plotChild = name == "axis" || name == "line" || name == "area" || name == "scatter" ||
                               name == "bar" || name == "column" || name == "pie";
        if (!parent || (name == "point") != (dynamic_cast<Polyline*>(parent) != nullptr) ||
            plotChild != (dynamic_cast<Plot*>(parent) != nullptr))
            fail(location, "invalid parent for " + std::string(name));
        Element element{};
        Image* image = nullptr;
        Point* point = nullptr;
        TextInput* input = nullptr;
        Slider* slider = nullptr;
        Button* button = nullptr;
        Checkbox* checkbox = nullptr;
        ScrollPanel* scrollPanel = nullptr;
        Grid* grid = nullptr;
        Plot* plot = nullptr;
        PlotAxis* axis = nullptr;
        PlotSeries* series = nullptr;
        if (name == "rectangle")
            element.node = element.container = &parent->add<Rectangle>();
        else if (name == "image")
            element.node = image = &parent->add<Image>();
        else if (name == "polyline")
            element.node = element.container = &parent->add<Polyline>();
        else if (name == "text")
            element.node = element.text = &parent->add<Text>();
        else if (name == "input" || name == "textarea") {
            element.node = input = &parent->add<TextInput>();
            if (name == "textarea") input->mode = TextInput::Mode::multiline;
        } else if (name == "slider")
            element.node = slider = &parent->add<Slider>();
        else if (name == "scroll-panel")
            element.node = element.container = scrollPanel = &parent->add<ScrollPanel>();
        else if (name == "grid")
            element.node = element.container = grid = &parent->add<Grid>();
        else if (name == "button") {
            element.node = button = &parent->add<Button>();
            element.caption = &button->label;
        } else if (name == "checkbox") {
            element.node = checkbox = &parent->add<Checkbox>();
            element.caption = &checkbox->label;
        } else if (name == "point")
            element.node = point = &parent->add<Point>();
        else if (name == "plot") {
            plot = &parent->add<Plot>();
            element.node = element.container = plot;
        } else if (name == "axis") {
            element.node = axis = &parent->add<PlotAxis>();
        } else if (plotChild) {
            element.node = series = &parent->add<PlotSeries>();
            if (name == "area") series->kind = PlotSeries::Kind::area;
            if (name == "scatter") series->kind = PlotSeries::Kind::scatter;
            if (name == "bar") series->kind = PlotSeries::Kind::bar;
            if (name == "pie") series->kind = PlotSeries::Kind::pie;
            if (name == "column") series->kind = PlotSeries::Kind::column;
        } else
            fail(location, "unsupported element '" + std::string(name) + "'");
        auto& node = *element.node;
        node.source = location;
        const bool gridChild = dynamic_cast<const Grid*>(parent) != nullptr;
        std::optional<std::string_view> gridColumn, gridRow, columnSpan, rowSpan;
        bool axisNamed = false;
        for (; *attrs; attrs += 2) {
            std::string_view key(attrs[0]), value(attrs[1]);
            if (literalAttribute(node, key, value, path.parent_path())) {
                if (axis && key == "name") axisNamed = true;
                if (image && key == "src") node.assetDirectory = std::filesystem::absolute(path).parent_path();
                continue;
            }
            const bool coordinatePair = (!plotChild && key == "position") ||
                (point && (key == "handle-in" || key == "handle-out")) ||
                (!point && !plotChild && key == "size") || (scrollPanel && key == "content-size");
            if (coordinatePair && value.find(',') == value.npos && trim(value).starts_with("${")) {
                node.attributeBindings.emplace(key, value);
                continue;
            }
            if (!plotChild && key == "position")
                node.position = coordinates(value, location);
            else if (point && key == "handle-in")
                point->handleIn = coordinates(value, location);
            else if (point && key == "handle-out")
                point->handleOut = coordinates(value, location);
            else if (key == "visibility")
                node.visibility = visibility(value, location);
            else if (!point && !plotChild && key == "size")
                node.size = coordinates(value, location);
            else if (key == "class")
                for (auto word = nextWord(value); !word.empty(); word = nextWord(value))
                    node.classes.emplace_back(word);
            else if (!point && !plotChild && key == "onclick")
                node.onClick = bindingPath(value, location);
            else if (key == "record-key")
                node.recordKey = bindingPath(value, location);
            else if (key == "list-binding")
                node.listBinding = bindingPath(value, location);
            else if (input && key == "value")
                input->valueBinding = bindingPath(value, location);
            else if (name == "textarea" && key == "hide-marks")
                input->hideMarks = booleanBinding(value, location);
            else if (button && key == "target")
                button->targetBinding = bindingPath(value, location);
            else if ((button || checkbox) && key == "disabled")
                (button ? button->disabled : checkbox->disabled) = booleanBinding(value, location);
            else if (checkbox && key == "checked")
                checkbox->checked = booleanBinding(value, location);
            else if (checkbox && key == "onchange")
                checkbox->onChange = bindingPath(trim(value), location);
            else if (scrollPanel && key == "content-size")
                scrollPanel->contentSize = coordinates(value, location);
            else if (gridChild && key == "grid-column")
                gridColumn = value;
            else if (gridChild && key == "grid-row")
                gridRow = value;
            else if (gridChild && key == "column-span")
                columnSpan = value;
            else if (gridChild && key == "row-span")
                rowSpan = value;
            else if (slider && key == "value")
                slider->value = numberBinding(value, location);
            else if (slider && key == "onchange")
                slider->onChange = bindingPath(trim(value), location);
            else if (plot && key == "data")
                plot->dataBinding = bindingPath(trim(value), location);
            else if (axis && key == "source")
                axis->sourceBinding = bindingPath(trim(value), location);
            else if (axis && key == "formatter")
                axis->formatterBinding = bindingPath(trim(value), location);
            else if (series && key == "points") {
                const auto comma = value.find(',');
                if (comma == value.npos)
                    fail(location, "plot points require two comma-separated bindings");
                series->fields = {std::string(bindingPath(trim(value.substr(0, comma)), location)),
                                  std::string(bindingPath(trim(value.substr(comma + 1)), location))};
            } else if (name == "pie" && key == "outset") {
                series->outset = numberBinding(value, location);
            } else if (series && key == "label")
                series->label = value;
            else if (series && key == "series") {
                value = trim(value);
                series->seriesBinding = value.starts_with("${") ? bindingPath(value, location) : value;
                detail::validatePath(series->seriesBinding, location);
            } else if (!activeAttribute(node, key, value, location))
                fail(location, "unsupported " + std::string(name) + " attribute '" + std::string(key) + "'");
        }
        if (image && image->src.empty() && !node.attributeBindings.contains("src"))
            fail(location, "an image requires a src path");
        if (point && !point->position && !node.attributeBindings.contains("position"))
            fail(location, "a point requires a position");
        if (button && (button->format == Emphasis::none && !node.attributeBindings.contains("format")) != button->targetBinding.empty())
            fail(location, "a formatting button requires both format and target");
        if (input && input->valueBinding.empty())
            fail(location, "an input requires a value binding");
        if (scrollPanel && scrollPanel->contentSize)
            for (const auto& dimension : *scrollPanel->contentSize)
                if (const auto* extent = std::get_if<float>(&dimension); extent && *extent < 0)
                    fail(location, "content-size cannot be negative");
        if (plot && plot->dataBinding.empty())
            fail(location, "a plot requires a data binding");
        if (axis && (!axisNamed || axis->sourceBinding.empty()))
            fail(location, "an axis requires a name and a source binding");
        if (series && series->fields[0].empty())
            fail(location, "a plot series requires a points attribute");
        if (gridChild) {
            auto placement = [&](auto start, auto span, auto startName, auto spanName) {
                if (start.value_or("").find("${") == std::string_view::npos &&
                    span.value_or("").find("${") == std::string_view::npos)
                    return gridPlacement(start, span, location);
                if (start) node.attributeBindings.emplace(startName, *start);
                if (span) node.attributeBindings.emplace(spanName, *span);
                return GridPlacement{};
            };
            node.gridColumn = placement(gridColumn, columnSpan, "grid-column", "column-span");
            node.gridRow = placement(gridRow, rowSpan, "grid-row", "row-span");
        }
        stack.push_back(element);
    }
};

class Requirements : public NodeVisitor {
public:
    std::vector<BindingRequirement> items;

    void visit(const Canvas& canvas) override {
        if (!canvas.listBinding.empty()) fail(canvas.source, "list-binding is unsupported on canvas");
        attributes(canvas);
        visibility(canvas);
        classBindings(canvas);
        children(canvas);
    }
    void visit(const Rectangle& rect) override { node(rect); children(rect); }
    void visit(const Image& image) override { node(image); }
    void visit(const Polyline& line) override { node(line); children(line); }
    void visit(const Text& text) override {
        node(text);
        detail::visitTextTemplate(text, std::string{}, [&](const auto& parent, const auto& path, const auto& visit) {
            add(path, BindingType::list, text.source, parent);
            visit(parent + path + "[].");
        }, [&](std::string_view content, const TextSpan* span, const auto& prefix) {
            if (span) textBindings(span->colorTemplate, text.source, prefix);
            textBindings(content, text.source, prefix);
        });
    }
    void visit(const TextInput& input) override {
        node(input);
        add(input.valueBinding, BindingType::text, input.source, {}, true);
        if (input.mode == TextInput::Mode::markdown || input.attributeBindings.contains("format")) boolean(input.hideMarks, input.source);
    }
    void visit(const Slider& slider) override {
        node(slider);
        if (const auto* path = std::get_if<std::string>(&slider.value))
            add(*path, BindingType::number, slider.source, {}, true);
        if (!slider.onChange.empty())
            add(slider.onChange, BindingType::changeEvent, slider.source);
    }
    void visit(const Button& button) override {
        node(button);
        boolean(button.disabled, button.source);
        textBindings(button.label, button.source);
    }
    void visit(const Checkbox& checkbox) override {
        node(checkbox);
        boolean(checkbox.disabled, checkbox.source);
        boolean(checkbox.checked, checkbox.source, true);
        textBindings(checkbox.label, checkbox.source);
        if (!checkbox.onChange.empty())
            add(checkbox.onChange, BindingType::checkEvent, checkbox.source);
    }
    void visit(const ScrollPanel& panel) override {
        node(panel);
        numbers(panel.contentSize, panel.source);
        children(panel);
    }
    void visit(const Grid& grid) override { node(grid); children(grid); }
    void visit(const Point& point) override {
        node(point);
        numbers(point.handleIn, point.source);
        numbers(point.handleOut, point.source);
    }
    void visit(const Plot& plot) override {
        node(plot);
        add(plot.dataBinding, BindingType::list, plot.source);
        const auto prefix = plot.dataBinding + "[].";
        const auto [categoryAxis, pie] = detail::plotCoordinates(plot);
        auto fieldType = [&](std::size_t axis) { return categoryAxis == axis ? BindingType::text : BindingType::number; };
        std::array<bool, 2> axes{};
        for (const auto& child : plot.children) {
            inScope(*child, [&] {
                const auto recordPrefix = child->listBinding.empty() ? prefix : std::string{};
                attributes(*child);
                visibility(*child);
                classBindings(*child);
                if (const auto* axis = dynamic_cast<const PlotAxis*>(child.get())) {
                    auto& declared = axes[axis->dimension == PlotAxis::Dimension::y];
                    if (!axis->attributeBindings.contains("name") && std::exchange(declared, true))
                        fail(axis->source, "a plot can declare each axis only once");
                    const auto dimension = axis->dimension == PlotAxis::Dimension::y ? 1u : 0u;
                    add(axis->sourceBinding, fieldType(dimension), axis->source, recordPrefix);
                    if (categoryAxis != dimension && !axis->formatter && !axis->formatterBinding.empty())
                        add(axis->formatterBinding, BindingType::formatter, axis->source);
                } else if (const auto* series = dynamic_cast<const PlotSeries*>(child.get())) {
                    if (pie) {
                        if (const auto* path = std::get_if<std::string>(&series->outset))
                            add(*path, BindingType::number, series->source, recordPrefix);
                    }
                    for (std::size_t i = 0; i < series->fields.size(); ++i)
                        add(series->fields[i], fieldType(i), series->source, recordPrefix);
                    if (!series->seriesBinding.empty())
                        add(series->seriesBinding, BindingType::text, series->source, recordPrefix);
                    textBindings(series->label, series->source, recordPrefix);
                } else {
                    fail(child->source, "a plot only accepts axis, line, area, scatter, bar, column, and pie children");
                }
            });
        }
    }

private:
    std::string scopePrefix;

    void add(std::string_view path, BindingType type, const SourceLocation& source,
             std::string_view prefix = {}, bool writable = false) {
        detail::validatePath(path, source);
        auto name = scopePrefix + std::string(prefix) + std::string(path);
        auto same = [&](const auto& item) { return item.path == name && item.type == type; };
        if (auto found = std::ranges::find_if(items, same); found != items.end())
            found->writable |= writable;
        else
            items.push_back({std::move(name), type, source, writable});
    }

    void numbers(const std::optional<Coordinates>& coords, const SourceLocation& source,
                 std::string_view prefix = {}) {
        if (coords)
            for (const auto& coord : *coords)
                if (const auto* path = std::get_if<std::string>(&coord))
                    add(*path, BindingType::number, source, prefix);
    }

    void attributes(const Node& node) {
        for (const auto& [key, expression] : node.attributeBindings) textBindings(expression, node.source);
    }

    void node(const Node& node) {
        attributes(node);
        visibility(node);
        classBindings(node);
        numbers(node.position, node.source);
        numbers(node.size, node.source);
        if (!node.onClick.empty())
            add(node.onClick, BindingType::event, node.source);
    }

    void visibility(const Node& node, std::string_view prefix = {}) {
        if (const auto* path = std::get_if<std::string>(&node.visibility))
            add(*path, BindingType::boolean, node.source, prefix);
    }

    void boolean(const Boolean& binding, const SourceLocation& source, bool writable = false) {
        if (const auto* path = std::get_if<std::string>(&binding))
            add(*path, BindingType::boolean, source, {}, writable);
    }

    void textBindings(std::string_view text, const SourceLocation& source, std::string_view prefix = {}) {
        detail::visitTextParts(text, source, [&](std::string_view part, bool bound) {
            if (bound)
                add(part, BindingType::text, source, prefix);
        });
    }

    void classBindings(const Node& node, std::string_view prefix = {}) {
        if (node.activeGroup.empty() != (node.activeKey.empty() && !node.attributeBindings.contains("active-key")))
            fail(node.source, "active-group and active-key must be specified together");
        if (!node.activeGroup.empty())
            add(node.activeGroup, BindingType::text, node.source, prefix);
        for (const auto& name : node.classes)
            textBindings(name, node.source, prefix);
    }

    void inScope(const Node& child, const auto& visit) {
        const auto length = scopePrefix.size();
        if (!child.listBinding.empty()) {
            add(child.listBinding, BindingType::list, child.source);
            scopePrefix += child.listBinding + "[].";
            if (!child.recordKey.empty()) add(child.recordKey, BindingType::text, child.source);
        } else if (!child.recordKey.empty()) {
            fail(child.source, "record-key requires list-binding");
        }
        visit();
        scopePrefix.resize(length);
    }

    void children(const Container& node) {
        for (const auto& child : node.children)
            inScope(*child, [&] { child->accept(*this); });
    }
};

} // namespace

namespace detail {

Color templateColor(const TextSpan& span, const PropertyValue& scope, const SourceLocation& source) {
    return span.colorTemplate.empty() ? span.color : color(trim(interpolateText(span.colorTemplate, scope, source)), source);
}

// Copy the current programmatic values, leaving ownership of children and GPU resources
// with the authored document. Only nodes with deferred attributes need an overlay.
class AttributeCopy final : public NodeVisitor {
public:
    std::unique_ptr<Node> result;
    template <typename T, typename... Fields>
    void copy(const T& source, Fields... fields) {
        auto node = std::make_unique<T>();
        ((node.get()->*fields = source.*fields), ...);
        node->source = source.source;
        node->style = source.style;
        node->position = source.position;
        node->size = source.size;
        node->classes = source.classes;
        node->onClick = source.onClick;
        node->visibility = source.visibility;
        node->activeGroup = source.activeGroup;
        node->activeKey = source.activeKey;
        node->listBinding = source.listBinding;
        node->recordKey = source.recordKey;
        node->gridColumn = source.gridColumn;
        node->gridRow = source.gridRow;
        result = std::move(node);
    }
    void visit(const Canvas& n) override { copy(n, &Canvas::virtualSize, &Canvas::scale, &Canvas::opacity, &Canvas::stylesheet); }
    void visit(const Rectangle& n) override { copy(n); }
    void visit(const Grid& n) override { copy(n, &Grid::rows, &Grid::columns, &Grid::gap); }
    void visit(const Image& n) override { copy(n, &Image::src, &Image::srcBB, &Image::scale); }
    void visit(const ScrollPanel& n) override { copy(n, &ScrollPanel::contentSize); }
    void visit(const Polyline& n) override { copy(n); }
    void visit(const Point& n) override { copy(n, &Point::handleIn, &Point::handleOut); }
    void visit(const Text& n) override { copy(n, &Text::content, &Text::spans, &Text::repeats); }
    void visit(const TextInput& n) override { copy(n, &TextInput::valueBinding, &TextInput::placeholder, &TextInput::mode, &TextInput::hideMarks); }
    void visit(const Slider& n) override { copy(n, &Slider::orientation, &Slider::value, &Slider::onChange); }
    void visit(const Button& n) override { copy(n, &Button::label, &Button::disabled, &Button::format, &Button::targetBinding); }
    void visit(const Checkbox& n) override { copy(n, &Checkbox::label, &Checkbox::disabled, &Checkbox::checked, &Checkbox::onChange); }
    void visit(const Plot& n) override { copy(n, &Plot::dataBinding); }
    void visit(const PlotAxis& n) override { copy(n, &PlotAxis::dimension, &PlotAxis::sourceBinding, &PlotAxis::label, &PlotAxis::formatterBinding, &PlotAxis::formatter); }
    void visit(const PlotSeries& n) override {
        copy(n, &PlotSeries::kind, &PlotSeries::fields, &PlotSeries::label, &PlotSeries::seriesBinding,
             &PlotSeries::stack, &PlotSeries::innerRadius, &PlotSeries::outerRadius, &PlotSeries::outset);
    }
};

std::string attributeValue(std::string_view key, std::string_view expression, const PropertyValue& scope,
                           const SourceLocation& source) {
    const bool coordinates = key == "vsize" || key == "position" || key == "size" || key == "content-size" ||
                             key == "src-bb" || key == "handle-in" || key == "handle-out";
    const bool tracks = key == "columns" || key == "rows" || key == "gap";
    if ((coordinates || tracks) && expression.starts_with("${") && expression.find('}') == expression.size() - 1) {
        return evaluate(scope, bindingPath(expression, source), source, [&](const PropertyValue& value) {
            try { return toString(value); }
            catch (const std::invalid_argument&) {
                std::string result;
                for (const auto& item : value.elements()) {
                    if (!result.empty()) result += coordinates ? ',' : ' ';
                    result += toString(item);
                }
                return result;
            }
        });
    }
    return interpolateText(expression, scope, source);
}

std::unique_ptr<Node> resolveAttributes(const Node& authored, const PropertyValue& scope, StylesheetCache& cache) {
    if (authored.attributeBindings.empty()) return {};
    AttributeCopy copy;
    authored.accept(copy);
    auto& node = *copy.result;
    std::optional<std::string> col, row, colSpan, rowSpan;
    for (const auto& [key, expression] : authored.attributeBindings) {
        auto value = attributeValue(key, expression, scope, node.source);
        if (key == "grid-column") col = value;
        else if (key == "grid-row") row = value;
        else if (key == "column-span") colSpan = value;
        else if (key == "row-span") rowSpan = value;
        else if (key == "position") node.position = coordinates(value, node.source);
        else if (key == "handle-in" && dynamic_cast<Point*>(&node))
            static_cast<Point&>(node).handleIn = coordinates(value, node.source);
        else if (key == "handle-out" && dynamic_cast<Point*>(&node))
            static_cast<Point&>(node).handleOut = coordinates(value, node.source);
        else if (key == "size") node.size = coordinates(value, node.source);
        else if (key == "content-size" && dynamic_cast<ScrollPanel*>(&node))
            static_cast<ScrollPanel&>(node).contentSize = coordinates(value, node.source);
        else if (key == "stylesheet" && dynamic_cast<Canvas*>(&node)) {
            auto& canvas = static_cast<Canvas&>(node);
            if (value.empty()) continue;
            const auto file = authored.assetDirectory / value;
            if (!cache.document || file != cache.path) {
                auto sheet = std::make_unique<Canvas>();
                parseStylesheet(*sheet, read(file), file);
                cache.document = std::move(sheet);
                cache.path = file;
            }
            canvas.stylesheet.insert(canvas.stylesheet.begin(), cache.document->stylesheet.begin(), cache.document->stylesheet.end());
            auto style = cache.document->style;
            overlayStyle(style, canvas.style);
            canvas.style = std::move(style);
            canvas.opacity *= cache.document->opacity;
        } else if (!literalAttribute(node, key, value, authored.assetDirectory, false))
            fail(node.source, "unsupported attribute binding '" + key + "'");
    }
    if (col || colSpan) node.gridColumn = gridPlacement(col, colSpan, node.source);
    if (row || rowSpan) node.gridRow = gridPlacement(row, rowSpan, node.source);
    return std::move(copy.result);
}

} // namespace detail

Node::Node() {
    static std::atomic<std::uint64_t> next{1};
    nodeId = next.fetch_add(1, std::memory_order_relaxed);
}

Style Style::parse(std::string_view css, const std::filesystem::path& source) {
    const SourceLocation location{source.empty() ? std::filesystem::path("<style>") : source, 1, 1};
    std::string contents(css);
    stripCssComments(contents, location.file);
    Style style;
    const CssConstants constants;
    forEachDeclaration(contents, location, [&](std::string_view name, std::string_view rawValue) {
        std::string expanded;
        declaration(style, name, resolveCssValue(rawValue, constants, location, expanded), location);
    });
    return style;
}

Style Style::load(const std::filesystem::path& css) {
    return parse(read(css), css);
}

std::unique_ptr<Canvas> Canvas::load(const std::filesystem::path& xml) {
    return parse(read(xml), xml);
}

std::unique_ptr<Canvas> Canvas::load(const std::filesystem::path& xml, const std::filesystem::path& css) {
    const auto xmlText = read(xml);
    const auto cssText = read(css);
    return XmlReader(xml).parse(xmlText, cssText, css);
}

std::unique_ptr<Canvas> Canvas::parse(std::string_view xml, const std::filesystem::path& source,
                                     std::optional<std::string_view> stylesheet) {
    const auto file = source.empty() ? std::filesystem::path("<canvas>") : source;
    return XmlReader(file).parse(xml, stylesheet);
}

std::vector<BindingRequirement> Canvas::bindingRequirements() const {
    Requirements visitor;
    accept(visitor);
    return std::move(visitor.items);
}

} // namespace hotfish::canvas
