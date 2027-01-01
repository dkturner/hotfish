// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "canvas_graphemes.hpp"
#include "canvas_grid.hpp"
#include "canvas_instances.hpp"
#include <deque>
#include "canvas_markdown.hpp"
#include "canvas_plot.hpp"
#include "common.hpp"

#include <hotfish/color.hpp>
#include <hotfish/scenegraph.hpp>
#include <glm/geometric.hpp>
#include <glm/vec2.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <numbers>
#include <numeric>
#include <ranges>
#include <unordered_map>

extern "C" {
extern uint8_t canvas_vert_spv_data[];
extern unsigned canvas_vert_spv_size;
extern uint8_t canvas_frag_spv_data[];
extern unsigned canvas_frag_spv_size;
extern uint8_t canvas_composite_frag_spv_data[];
extern unsigned canvas_composite_frag_spv_size;
extern uint8_t canvas_composite_msaa_frag_spv_data[];
extern unsigned canvas_composite_msaa_frag_spv_size;
extern uint8_t canvas_composite_vert_spv_data[];
extern unsigned canvas_composite_vert_spv_size;
extern uint8_t OpenSans_Regular_png_data[];
extern unsigned OpenSans_Regular_png_size;
extern uint8_t OpenSans_Regular_json_data[];
extern unsigned OpenSans_Regular_json_size;
}

namespace hotfish::canvas {
namespace {

using detail::NodeInstance;
using json = nlohmann::json;
using detail::evaluate;
using detail::fail;
using detail::interpolateText;
using detail::TextEditor;
using detail::Appearance;
using detail::PlotDomain;
using detail::PlotScale;
using detail::VisibilityTransition;
using Transitions = std::unordered_map<std::uint64_t, VisibilityTransition>;

struct Vec {
    float x, y;
    Vec operator+(Vec rhs) const { return {x + rhs.x, y + rhs.y}; }
    Vec operator-(Vec rhs) const { return {x - rhs.x, y - rhs.y}; }
    Vec operator*(float scale) const { return {x * scale, y * scale}; }
    bool operator==(const Vec&) const = default;
    float& operator[](std::size_t axis) { return axis == 0 ? x : y; }
    float operator[](std::size_t axis) const { return axis == 0 ? x : y; }
};

float cross(Vec a, Vec b) { return a.x * b.y - a.y * b.x; }
float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y; }

// Subdivide in virtual units, testing flatness in framebuffer pixels. The
// curve lies in the convex hull of its controls; measuring against the finite
// chord also catches loops and handles that extend beyond either endpoint.
void appendBezier(std::vector<Vec>& points, glm::dvec2 a, glm::dvec2 b, glm::dvec2 c, glm::dvec2 d,
                  glm::dvec2 scale, unsigned depth = 0) {
    const auto chord = (d - a) * scale;
    const double lengthSquared = glm::dot(chord, chord);
    const auto nearChord = [&](glm::dvec2 control) {
        const auto offset = (control - a) * scale;
        const auto t = lengthSquared > 0 ? std::clamp(glm::dot(offset, chord) / lengthSquared, 0.0, 1.0) : 0.0;
        const auto delta = offset - t * chord;
        return glm::dot(delta, delta) <= 0.25 * 0.25;
    };
    if (depth == 12 || (nearChord(b) && nearChord(c))) {
        points.push_back({float(d.x), float(d.y)});
        return;
    }
    const auto ab = (a + b) * 0.5, bc = (b + c) * 0.5, cd = (c + d) * 0.5;
    const auto abc = (ab + bc) * 0.5, bcd = (bc + cd) * 0.5, middle = (abc + bcd) * 0.5;
    appendBezier(points, a, ab, abc, middle, scale, depth + 1);
    appendBezier(points, middle, bcd, cd, d, scale, depth + 1);
}

struct Box {
    Vec start, end;
    bool contains(Vec p) const {
        return p.x >= start.x && p.y >= start.y && p.x < end.x && p.y < end.y;
    }
    bool empty() const { return start.x >= end.x || start.y >= end.y; }
    Box intersect(Box rhs) const {
        return {{std::max(start.x, rhs.start.x), std::max(start.y, rhs.start.y)},
                {std::min(end.x, rhs.end.x), std::min(end.y, rhs.end.y)}};
    }
};

float radiusInBox(float radius, Box box) {
    return std::clamp(radius, 0.0f, 0.5f * std::min(box.end.x - box.start.x, box.end.y - box.start.y));
}

float fitScale(Scale mode, Vec source, Vec extent) {
    if (mode == Scale::none) return 1;
    const float x = extent.x / source.x, y = extent.y / source.y;
    return mode == Scale::bestfit ? std::min(x, y) : std::max(x, y);
}

std::string_view inputTag(const TextInput& field) {
    return field.mode == TextInput::Mode::singleLine ? "input" : "textarea";
}

struct Transform {
    Size2D window, framebuffer;
    Vec scale{}, offset{};
    Box visible{};

    Transform(const Canvas& canvas, Size2D window, Size2D framebuffer)
        : window(window), framebuffer(framebuffer) {
        if (window.width <= 0 || window.height <= 0 || framebuffer.width <= 0 || framebuffer.height <= 0)
            return;
        auto [width, height] = canvas.virtualSize;
        if (!(width > 0 && height > 0 && std::isfinite(width) && std::isfinite(height)))
            fail(canvas.source, "canvas size must be finite and positive");
        if (canvas.scale == Scale::none) {
            scale = {float(framebuffer.width) / window.width, float(framebuffer.height) / window.height};
            offset = {};
        } else {
            const float uniform = fitScale(canvas.scale, {width, height}, {float(framebuffer.width), float(framebuffer.height)});
            scale = {uniform, uniform};
            offset = {(framebuffer.width - width * uniform) / 2, (framebuffer.height - height * uniform) / 2};
        }
        visible = Box{{0, 0}, {width, height}}.intersect(
            {toCanvas({0, 0}), toCanvas({float(framebuffer.width), float(framebuffer.height)})});
    }

    Vec fromWindow(WindowCoordinate position) const {
        return toCanvas({float(position.x * framebuffer.width / window.width),
                         float(position.y * framebuffer.height / window.height)});
    }

private:
    Vec toCanvas(Vec point) const {
        return {(point.x - offset.x) / scale.x, (point.y - offset.y) / scale.y};
    }
};

std::string_view seriesTag(PlotSeries::Kind kind) {
    constexpr std::array<std::string_view, 6> tags{"line", "area", "scatter", "bar", "column", "pie"};
    return tags[static_cast<std::size_t>(kind)];
}

std::string_view nodeTag(const Node& node) {
    struct TagVisitor final : NodeVisitor {
        std::string_view tag;
        void visit(const Canvas&) override { tag = "canvas"; }
        void visit(const Rectangle&) override { tag = "rectangle"; }
        void visit(const Image&) override { tag = "image"; }
        void visit(const Text&) override { tag = "text"; }
        void visit(const TextInput& input) override { tag = inputTag(input); }
        void visit(const Slider&) override { tag = "slider"; }
        void visit(const Button&) override { tag = "button"; }
        void visit(const Checkbox&) override { tag = "checkbox"; }
        void visit(const ScrollPanel&) override { tag = "scroll-panel"; }
        void visit(const Grid&) override { tag = "grid"; }
        void visit(const Polyline&) override { tag = "polyline"; }
        void visit(const Point&) override { tag = "point"; }
        void visit(const Plot&) override { tag = "plot"; }
        void visit(const PlotAxis&) override { tag = "axis"; }
        void visit(const PlotSeries& series) override { tag = seriesTag(series.kind); }
    } visitor;
    node.accept(visitor);
    return visitor.tag;
}

bool isVisible(const Node& node, const PropertyValue& scope, std::span<const StyleRule> rules,
               std::string_view tag = {}) {
    if (const auto styled = detail::styledVisibility(node, tag.empty() ? nodeTag(node) : tag, rules, scope))
        return *styled;
    if (const auto* literal = std::get_if<bool>(&node.visibility))
        return *literal;
    return evaluate(scope, std::get<std::string>(node.visibility), node.source, [](const auto& value) {
        if (auto visible = detail::parseVisibility(toString(value)))
            return *visible;
        throw std::invalid_argument("expected a boolean or a visible/hidden string");
    });
}

bool boundBoolean(const Boolean& binding, const PropertyValue& scope, const SourceLocation& source) {
    if (const auto* value = std::get_if<bool>(&binding))
        return *value;
    return evaluate(scope, std::get<std::string>(binding), source, [](const auto& value) {
        if (!value) return false;
        if (auto result = detail::parseBoolean(toString(value))) return *result;
        throw std::invalid_argument("expected a Boolean value");
    });
}

struct PlotData {
    std::vector<PropertyValue> rows;
    std::unordered_map<std::string_view, std::vector<double>> columns;
    std::unordered_map<std::string_view, std::vector<std::string>> labels;

    const std::vector<double>& values(std::string_view field, const SourceLocation& source) {
        auto [column, inserted] = columns.try_emplace(field);
        if (inserted) {
            auto& values = column->second;
            values.reserve(rows.size());
            for (const auto& row : rows)
                values.push_back(evaluate(row, field, source, [](const auto& value) {
                    return value ? toFloat(value) : std::numeric_limits<double>::quiet_NaN();
                }));
        }
        return column->second;
    }

    const std::vector<std::string>& names(std::string_view field, const SourceLocation& source) {
        auto [column, inserted] = labels.try_emplace(field);
        if (inserted) {
            column->second.reserve(rows.size());
            for (const auto& row : rows)
                column->second.push_back(evaluate(row, field, source, [](const auto& value) {
                    return value ? toString(value) : std::string{};
                }));
        }
        return column->second;
    }
};

struct PlotSample {
    std::size_t row;
    std::array<double, 2> coordinate{};
    std::string_view category;
    double baseline = 0;
    double value = 0;
    bool negative = false;
    float outset = 0;

    bool valid() const { return std::isfinite(coordinate[0]) && std::isfinite(coordinate[1]); }
};

struct PlotLayer {
    const PlotSeries* source;
    std::string_view name;
    const NodeInstance& instance;
    const PlotData& data;
    std::vector<PlotSample> samples;
    std::size_t lane = 0;
    std::size_t paletteIndex = 0;
    std::vector<detail::PlotAreaBand> areaBands;
    float innerRadius = 0, outerRadius = 1;
};

struct PlotContent {
    bool pie = false;
    std::array<std::vector<const NodeInstance*>, 2> axes;
    std::deque<PlotData> repeatedData;
    std::array<PlotDomain, 2> domain;
    std::vector<PlotLayer> layers;
    std::vector<std::string_view> categories;
    std::optional<std::size_t> categoryAxis;
    std::size_t lanes = 0;
};

PlotContent collectPlot(const Plot& plot, PlotData& records, const NodeInstance& instance,
                        std::span<const StyleRule> rules) {
    PlotContent result;
    const auto coordinates = detail::plotCoordinates(plot, instance.children() | std::views::transform(
        [](const NodeInstance& child) -> const Node& { return child.node; }));
    result.pie = coordinates.pie;
    result.categoryAxis = coordinates.categoryAxis;
    std::unordered_map<std::string_view, std::size_t> palette;
    std::vector<std::string_view> extraCategories;
    for (const auto& child : instance.children()) {
        auto& data = child.node.listBinding.empty() ? records : result.repeatedData.emplace_back(PlotData{{child.scope}});
        if (const auto* axis = dynamic_cast<const PlotAxis*>(&child.node)) {
            const auto dimension = axis->dimension == PlotAxis::Dimension::y ? 1u : 0u;
            auto& copies = result.axes[dimension];
            if (!copies.empty() && &copies.front()->authored != &child.authored)
                fail(axis->source, "a plot can declare each axis only once");
            copies.push_back(&child);
            if (dimension == result.categoryAxis) {
                for (const auto& name : data.names(axis->sourceBinding, axis->source))
                    if (!name.empty()) extraCategories.push_back(name);
            } else {
                for (auto value : data.values(axis->sourceBinding, axis->source))
                    result.domain[dimension].include(value);
            }
            continue;
        }
        const auto* series = dynamic_cast<const PlotSeries*>(&child.node);
        if (!series || !isVisible(*series, child.scope, rules, seriesTag(series->kind))) continue;
        std::array<const std::vector<double>*, 2> fields{};
        const std::vector<std::string>* categories = nullptr;
        for (std::size_t dimension = 0; dimension < fields.size(); ++dimension) {
            if (dimension == result.categoryAxis)
                categories = &data.names(series->fields[dimension], series->source);
            else
                fields[dimension] = &data.values(series->fields[dimension], series->source);
        }
        const auto* names = series->seriesBinding.empty() ? nullptr : &data.names(series->seriesBinding, series->source);
        const auto* outsetPath = result.pie ? std::get_if<std::string>(&series->outset) : nullptr;
        const auto* outsets = outsetPath ? &data.values(*outsetPath, series->source) : nullptr;
        const auto firstLayer = result.layers.size();
        std::unordered_map<std::string_view, std::size_t> groups;
        for (std::size_t row = 0; row < data.rows.size(); ++row) {
            const auto name = names ? std::string_view((*names)[row]) : std::string_view{};
            PlotSample sample{row};
            if (categories) sample.category = (*categories)[row];
            for (std::size_t dimension = 0; dimension < fields.size(); ++dimension)
                if (fields[dimension]) sample.coordinate[dimension] = (*fields[dimension])[row];
            if (result.pie) {
                sample.value = sample.coordinate[1];
                if (!std::isfinite(sample.value) || sample.value <= 0) continue;
                const auto offset = outsets ? (*outsets)[row] : std::get<float>(series->outset);
                if (std::isfinite(offset) && offset > 0 && offset <= std::numeric_limits<float>::max())
                    sample.outset = static_cast<float>(offset);
            }
            auto [group, added] = groups.try_emplace(name, result.layers.size());
            if (added) {
                auto& layer = result.layers.emplace_back(PlotLayer{series, name, child, data});
                if (!name.empty()) layer.paletteIndex = palette.try_emplace(name, palette.size()).first->second;
            }
            result.layers[group->second].samples.push_back(sample);
        }
        if (result.pie) {
            auto boundary = [&](std::size_t index) {
                return std::lerp(series->innerRadius, series->outerRadius, float(index - firstLayer) / groups.size());
            };
            for (auto i = firstLayer; i < result.layers.size(); ++i) {
                result.layers[i].innerRadius = boundary(i);
                result.layers[i].outerRadius = boundary(i + 1);
            }
        }
    }
    if (result.pie) return result;

    if (result.categoryAxis) {
        std::vector<std::vector<std::string_view>> orders;
        for (const auto& layer : result.layers) {
            auto& order = orders.emplace_back();
            for (const auto& sample : layer.samples)
                if (sample.valid() && !sample.category.empty()) order.push_back(sample.category);
        }
        result.categories = detail::mergePlotCategories(orders, extraCategories);
    }

    std::unordered_map<std::string_view, std::size_t> categoryIndices, stackLanes;
    for (std::size_t i = 0; i < result.categories.size(); ++i)
        categoryIndices.emplace(result.categories[i], i);
    std::vector<std::vector<detail::PlotStack>> stacks;
    const auto measure = result.categoryAxis == 1 ? 0u : 1u;
    for (auto& layer : result.layers) {
        const bool bar = detail::isBar(layer.source->kind);
        std::vector<detail::PlotStack>* stack = nullptr;
        if (bar) {
            std::unordered_map<std::string_view, std::size_t> latest;
            std::vector<PlotSample> unique;
            for (const auto& sample : layer.samples) {
                if (!sample.valid() || sample.category.empty()) continue;
                auto [index, added] = latest.try_emplace(sample.category, unique.size());
                if (added) unique.push_back(sample);
                else unique[index->second] = sample;
            }
            layer.samples = std::move(unique);
            if (layer.samples.empty()) continue;
            if (layer.source->stack.empty()) {
                layer.lane = result.lanes++;
            } else {
                auto [entry, added] = stackLanes.try_emplace(layer.source->stack, result.lanes);
                if (added) ++result.lanes;
                layer.lane = entry->second;
                if (stacks.size() <= layer.lane) stacks.resize(layer.lane + 1);
                stack = &stacks[layer.lane];
                stack->resize(result.categories.size());
            }
        }
        for (auto& sample : layer.samples) {
            if (!sample.valid()) continue;
            sample.value = sample.coordinate[measure];
            if (result.categoryAxis) {
                const auto index = categoryIndices.find(sample.category);
                if (index == categoryIndices.end()) {
                    sample.coordinate[*result.categoryAxis] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                const auto ordinal = *result.categoryAxis == 1 ? result.categories.size() - index->second - 1 : index->second;
                sample.coordinate[*result.categoryAxis] = ordinal + 0.5;
                if (stack) {
                    const auto [start, end] = (*stack)[index->second].add(sample.coordinate[measure]);
                    sample.baseline = start;
                    sample.coordinate[measure] = end;
                }
            }
            sample.negative = sample.value < 0;
            for (std::size_t dimension = 0; dimension < sample.coordinate.size(); ++dimension)
                if (dimension != result.categoryAxis) result.domain[dimension].include(sample.coordinate[dimension]);
            if (bar || layer.source->kind == PlotSeries::Kind::area) result.domain[measure].include(0);
        }
    }

    std::unordered_map<std::string_view, std::vector<PlotLayer*>> areaStacks;
    for (auto& layer : result.layers)
        if (layer.source->kind == PlotSeries::Kind::area && !layer.source->stack.empty())
            areaStacks[layer.source->stack].push_back(&layer);
    for (const auto& entry : areaStacks) {
        const auto& layers = entry.second;
        std::vector<std::vector<detail::PlotAreaPoint>> points;
        for (const auto* layer : layers) {
            auto& series = points.emplace_back();
            for (const auto& sample : layer->samples)
                series.push_back({sample.coordinate[1 - measure], sample.coordinate[measure]});
        }
        auto bands = detail::stackPlotAreas(points);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            for (const auto& band : bands[i]) {
                for (auto value : band.base) result.domain[measure].include(value);
                for (auto value : band.top) result.domain[measure].include(value);
            }
            layers[i]->areaBands = std::move(bands[i]);
        }
    }
    return result;
}

Vec resolveCoordinates(const Coordinates& coordinates, const PropertyValue& scope,
                       const SourceLocation& source) {
    auto get = [&](const Number& coordinate) {
        if (const auto* literal = std::get_if<float>(&coordinate)) {
            if (!std::isfinite(*literal))
                fail(source, "expected a finite coordinate");
            return *literal;
        }
        return evaluate(scope, std::get<std::string>(coordinate), source, [](const auto& value) {
            double number = toFloat(value);
            if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max())
                throw std::invalid_argument("expected a finite coordinate");
            return static_cast<float>(number);
        });
    };
    return {get(coordinates[0]), get(coordinates[1])};
}

std::u32string decodeUtf8(std::string_view string) {
    std::u32string chars;
    for (std::size_t i = 0; i < string.size();) {
        auto first = static_cast<unsigned char>(string[i++]);
        if (first < 0x80) {
            chars.push_back(first);
            continue;
        }
        int extra = first >= 0xf0 ? 3 : first >= 0xe0 ? 2 : first >= 0xc2 ? 1 : 0;
        char32_t code = first & (0x7f >> (extra + 1));
        auto end = i;
        for (int j = 0; j < extra && end < string.size(); ++j, ++end) {
            auto continuation = static_cast<unsigned char>(string[end]);
            if ((continuation & 0xc0) != 0x80)
                break;
            code = (code << 6) | (continuation & 0x3f);
        }
        constexpr char32_t minimum[] = {0, 0x80, 0x800, 0x10000};
        if (extra == 0 || first > 0xf4 || end - i != static_cast<unsigned>(extra) ||
            code < minimum[extra] || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff))
            chars.push_back(0xfffd);
        else {
            chars.push_back(code);
            i = end;
        }
    }
    return chars;
}

std::string encodeUtf8(std::u32string_view text) {
    std::string bytes;
    auto continuation = [&](char32_t code) { bytes += static_cast<char>(0x80 | (code & 0x3f)); };
    for (auto code : text) {
        if (code <= 0x7f) {
            bytes += static_cast<char>(code);
        } else if (code <= 0x7ff) {
            bytes += static_cast<char>(0xc0 | (code >> 6));
            continuation(code);
        } else if (code <= 0xffff) {
            bytes += static_cast<char>(0xe0 | (code >> 12));
            continuation(code >> 6);
            continuation(code);
        } else {
            bytes += static_cast<char>(0xf0 | (code >> 18));
            continuation(code >> 12);
            continuation(code >> 6);
            continuation(code);
        }
    }
    return bytes;
}

bool printable(char32_t code) {
    return code >= 0x20 && !(code >= 0x7f && code <= 0x9f) &&
           !(code >= 0xd800 && code <= 0xdfff) && code <= 0x10ffff &&
           code != 0x2028 && code != 0x2029;
}

std::u32string editorText(std::string_view utf8, bool multiline) {
    auto text = decodeUtf8(utf8);
    std::u32string line;
    line.reserve(text.size());
    char32_t previous = 0;
    for (auto code : text) {
        if (printable(code))
            line += code;
        else if (code == U'\t')
            line += multiline ? U'\t' : U' ';
        else if (code == U'\r' || (code == U'\n' && previous != U'\r') ||
                 code == 0x2028 || code == 0x2029)
            line += multiline ? U'\n' : U' ';
        previous = code;
    }
    return line;
}

std::u32string singleLine(std::string_view utf8) { return editorText(utf8, false); }

std::u32string boundText(const PropertyValue& scope, const TextInput& input) {
    detail::validatePath(input.valueBinding, input.source);
    return editorText(evaluate(scope, input.valueBinding, input.source, [](const auto& value) {
        return value ? toString(value) : std::string{};
    }), input.mode != TextInput::Mode::singleLine);
}

template <typename T>
struct EditedValue { T initial, value; };

struct ControlValues {
    std::unordered_map<std::uint64_t, EditedValue<float>> sliders;
    std::unordered_map<std::uint64_t, EditedValue<bool>> checkboxes;
    std::unordered_map<std::uint64_t, Vec> scrollOffsets;
};

float sliderValue(const PropertyValue& scope, const Slider& slider, const ControlValues& controls, std::uint64_t id) {
    double value;
    if (const auto* initial = std::get_if<float>(&slider.value)) {
        const auto found = controls.sliders.find(id);
        if (found != controls.sliders.end() && found->second.initial == *initial)
            return found->second.value;
        value = *initial;
    } else {
        const auto& path = std::get<std::string>(slider.value);
        detail::validatePath(path, slider.source);
        value = evaluate(scope, path, slider.source, [](const auto& property) { return property ? toFloat(property) : 0.0; });
    }
    if (!std::isfinite(value)) fail(slider.source, "expected a finite slider value");
    return static_cast<float>(std::clamp(value, 0.0, 1.0));
}

bool canMove(const Slider& slider, bool writable) {
    return std::holds_alternative<float>(slider.value) || writable || !slider.onChange.empty();
}

bool checkedValue(const PropertyValue& scope, const Checkbox& checkbox, const ControlValues& controls, std::uint64_t id) {
    const auto found = controls.checkboxes.find(id);
    const auto* initial = std::get_if<bool>(&checkbox.checked);
    if (initial && found != controls.checkboxes.end() && found->second.initial == *initial)
        return found->second.value;
    return boundBoolean(checkbox.checked, scope, checkbox.source);
}

bool canCheck(const Checkbox& checkbox, bool writable) {
    return std::holds_alternative<bool>(checkbox.checked) || writable || !checkbox.onChange.empty();
}

std::uint64_t kernKey(char32_t left, char32_t right) {
    return (std::uint64_t(left) << 32) | right;
}

std::string familyKey(std::string_view name) {
    std::string key(detail::trim(name));
    for (auto& c : key)
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
    return key;
}

} // namespace

namespace detail {

struct FontData {
    struct Glyph {
        char32_t codepoint = 0;
        float advance = 0;
        Box plane{}, uv{};
    };

    ImageReader pixels;
    Vec unitRange;
    float ascender, descender;
    std::unordered_map<char32_t, Glyph> glyphs;
    std::unordered_map<std::uint64_t, float> kerning;

    FontData(std::string_view image, const json& data, const SourceLocation& source)
        : pixels(image.data(), image.size()) {
        const auto& atlas = data.at("atlas");
        if (atlas.at("type") != "msdf")
            fail(source, "Canvas font atlases require MSDF");
        if (atlas.at("width") != pixels.width || atlas.at("height") != pixels.height)
            fail(source, "MSDF metadata does not match the image dimensions");
        const auto origin = atlas.at("yOrigin");
        if (origin != "top" && origin != "bottom")
            fail(source, "expected an MSDF yOrigin of top or bottom");
        const bool top = origin == "top";
        const auto range = atlas.at("distanceRange").get<float>();
        if (!std::isfinite(range) || range <= 0 || atlas.value("distanceRangeMiddle", 0.0f) != 0)
            fail(source, "Canvas font atlases require a positive, symmetric MSDF distance range");
        unitRange = {range / pixels.width, range / pixels.height};
        const float sign = top ? 1 : -1;
        ascender = sign * data.at("metrics").at("ascender").get<float>();
        descender = sign * data.at("metrics").at("descender").get<float>();
        for (const auto& item : data.at("glyphs")) {
            Glyph glyph{item.at("unicode").get<char32_t>(), item.at("advance").get<float>()};
            if (item.contains("planeBounds")) {
                const auto& plane = item.at("planeBounds");
                glyph.plane = {{plane.at("left"), sign * plane.at("top").get<float>()},
                               {plane.at("right"), sign * plane.at("bottom").get<float>()}};
                const auto& texture = item.at("atlasBounds");
                auto y = [&](float coordinate) {
                    return (top ? coordinate : pixels.height - coordinate) / pixels.height;
                };
                glyph.uv = {{texture.at("left").get<float>() / pixels.width, y(texture.at("top"))},
                            {texture.at("right").get<float>() / pixels.width, y(texture.at("bottom"))}};
            }
            glyphs.emplace(glyph.codepoint, glyph);
        }
        if (auto pairs = data.find("kerning"); pairs != data.end())
            for (const auto& item : *pairs)
                kerning.emplace(kernKey(item.at("unicode1"), item.at("unicode2")), item.at("advance"));
    }

    const Glyph* glyph(char32_t c) const {
        auto found = glyphs.find(c);
        return found == glyphs.end() ? nullptr : &found->second;
    }

    float kern(char32_t left, char32_t right) const {
        auto found = kerning.find(kernKey(left, right));
        return found == kerning.end() ? 0 : found->second;
    }
};

} // namespace detail

namespace {

using detail::FontData;

std::shared_ptr<const FontData> openSansData() {
    static const auto data = std::make_shared<const FontData>(
        std::string_view(reinterpret_cast<const char*>(OpenSans_Regular_png_data), OpenSans_Regular_png_size),
        json::parse(OpenSans_Regular_json_data, OpenSans_Regular_json_data + OpenSans_Regular_json_size),
        SourceLocation{"built-in Open Sans Regular"});
    return data;
}

std::shared_ptr<const FontData> loadFont(std::istream& image, std::istream& metrics,
                                         const SourceLocation& source = {}) {
    if (!image || !metrics)
        fail(source, "cannot read font atlas or metrics stream");
    std::string bitmap(std::istreambuf_iterator<char>(image), {});
    return std::make_shared<const FontData>(bitmap, json::parse(metrics), source);
}

std::shared_ptr<const FontData> loadFont(const std::filesystem::path& image, const std::filesystem::path& metrics) {
    std::ifstream imageStream(image, std::ios::binary);
    if (!imageStream)
        fail({image}, "cannot open font atlas");
    std::ifstream metricsStream(metrics, std::ios::binary);
    if (!metricsStream)
        fail({metrics}, "cannot open font metrics");
    return loadFont(imageStream, metricsStream, {metrics});
}

struct SampledTexture {
    std::unique_ptr<ResourceGroup> resources;
    DescriptorSet* descriptor;
    Vec size, unitRange;

    SampledTexture(ResourceGroup& owner, const ImageReader& pixels, ImageFormat format, Vec unitRange = {})
        : resources(owner.addResourceGroup()), size{float(pixels.width), float(pixels.height)}, unitRange(unitRange) {
        auto* image = resources->loadImage(
            {format, static_cast<uint32_t>(pixels.width), static_cast<uint32_t>(pixels.height), 1, 1, 1, false},
            pixels.pixels);
        auto descriptors = resources->addDescriptorSet();
        descriptors->addTexture(image);
        descriptor = descriptors->create();
    }
};

using TexturePtr = std::shared_ptr<const SampledTexture>;

Box sourceBox(const Image& image, Vec textureSize) {
    if (!image.srcBB) return {{0, 0}, textureSize};
    const auto [x, y, width, height] = *image.srcBB;
    if (!width || !height || double(x) + width > textureSize.x || double(y) + height > textureSize.y)
        fail(image.source, "src-bb must cover pixels inside image '" + image.src.string() + "'");
    return {{float(x), float(y)}, {float(x + width), float(y + height)}};
}

struct Font : SampledTexture {
    std::shared_ptr<const FontData> data;

    Font(ResourceGroup& owner, std::shared_ptr<const FontData> data)
        : SampledTexture(owner, data->pixels, ImageFormat::RGBA32, data->unitRange), data(std::move(data)) {}
};

struct ImageCache {
    ResourceGroup& resources;
    struct Entry {
        TexturePtr texture;
        std::uint64_t lastUsed;
    };
    std::unordered_map<std::filesystem::path, Entry> textures;
    std::uint64_t generation = 0;

    void finishLayout() {
        std::erase_if(textures, [&](const auto& item) { return item.second.lastUsed != generation; });
        ++generation;
    }

    const TexturePtr& get(const Image& image) {
        if (auto it = textures.find(image.src); it != textures.end()) {
            it->second.lastUsed = generation;
            return it->second.texture;
        }
        std::ifstream stream(image.src, std::ios::binary);
        if (!stream) fail(image.source, "cannot open image '" + image.src.string() + "'");
        try {
            ImageReader pixels(stream);
            auto texture = std::make_shared<SampledTexture>(resources, pixels, ImageFormat::RGBA32_sRGB);
            return textures.emplace(image.src, Entry{std::move(texture), generation}).first->second.texture;
        } catch (const std::runtime_error& error) {
            fail(image.source, "loading image '" + image.src.string() + "': " + error.what());
        }
    }
};

using FontPtr = std::shared_ptr<const Font>;

struct Fonts {
    FontPtr openSans, defaultFont;
    std::unordered_map<std::string, FontPtr> named;

    Fonts(ResourceGroup& resources, const std::shared_ptr<const FontData>& defaultData)
        : openSans(std::make_shared<const Font>(resources, openSansData())),
          defaultFont(defaultData ? std::make_shared<const Font>(resources, defaultData) : openSans) {}

    std::vector<FontPtr> resolve(const std::vector<std::string>& families) const {
        std::vector<FontPtr> result;
        auto append = [&](const FontPtr& font) {
            if (std::ranges::find(result, font) == result.end())
                result.push_back(font);
        };
        for (const auto& family : families) {
            auto key = familyKey(family);
            if (auto custom = named.find(key); custom != named.end())
                append(custom->second);
            else if (key == "open sans" || key == "open sans regular")
                append(openSans);
            else if (key == "sans-serif")
                append(defaultFont);
        }
        append(defaultFont);
        return result;
    }
};

struct SelectedGlyph {
    const FontData::Glyph* glyph = nullptr;
    std::size_t fontIndex = 0;
    float x = 0;
    std::size_t textIndex = 0;
};

SelectedGlyph resolveGlyph(char32_t code, const std::vector<FontPtr>& fonts) {
    for (auto character : {code, U'\ufffd', U'?'})
        for (std::size_t i = 0; i < fonts.size(); ++i)
            if (auto* glyph = fonts[i]->data->glyph(character))
                return {glyph, i};
    return {};
}

float layoutGlyphs(std::u32string_view content, const std::vector<FontPtr>& chain, float size, float spacing,
                   std::vector<SelectedGlyph>& glyphs, std::vector<float>* columns = nullptr, std::size_t textOffset = 0) {
    const auto first = glyphs.size();
    glyphs.reserve(first + content.size());
    if (columns) {
        columns->reserve(content.size() + 1);
        columns->push_back(0);
    }
    float width = 0;
    SelectedGlyph previous;
    for (std::size_t index = 0; index < content.size(); ++index) {
        auto code = content[index];
        if (code == U'\r' || code == U'\n' || code == U'\t')
            code = U' ';
        auto selected = resolveGlyph(code, chain);
        if (selected.glyph) {
            if (glyphs.size() > first) {
                width += spacing;
                // Place the caret halfway across the added space.
                if (columns)
                    columns->back() += spacing * 0.5f;
            }
            selected.x = width;
            selected.textIndex = textOffset + index;
            if (previous.glyph && selected.fontIndex == previous.fontIndex)
                selected.x += size * chain[selected.fontIndex]->data->kern(previous.glyph->codepoint,
                                                                          selected.glyph->codepoint);
            width = selected.x + size * selected.glyph->advance;
            glyphs.push_back(selected);
        }
        if (columns)
            columns->push_back(width);
        previous = selected;
    }
    return width;
}

struct TextLayout {
    struct Line {
        std::size_t first, end;
        float width;
    };
    std::vector<SelectedGlyph> glyphs;
    std::vector<Line> lines;
    Vec size{};
    float lineHeight;
};

TextLayout layoutText(std::u32string_view content, const std::vector<FontPtr>& chain, const Style& style,
                      std::optional<float> available) {
    TextLayout layout;
    const float size = std::max(0.0f, style.fontSize.value_or(12));
    const auto& face = *chain.front()->data;
    layout.lineHeight = size * std::max(1.25f, face.descender - face.ascender);
    auto& glyphs = layout.glyphs;
    glyphs.reserve(content.size());
    const auto space = [&](std::size_t i) {
        const auto code = content[glyphs[i].textIndex];
        return code == U' ' || code == U'\t';
    };
    const auto width = [&](std::size_t first, std::size_t end) {
        if (first == end) return 0.0f;
        const auto& last = glyphs[end - 1];
        return last.x - glyphs[first].x + size * last.glyph->advance;
    };
    for (std::size_t offset = 0;;) {
        const auto newline = content.find_first_of(U"\r\n", offset);
        const auto first = glyphs.size();
        layoutGlyphs(content.substr(offset, newline - offset), chain, size, style.letterSpacing.value_or(0),
                     glyphs, nullptr, offset);
        auto start = first;
        do {
            auto end = glyphs.size(), next = end;
            if (style.textWrap == TextWrap::wrap && available) {
                auto lastBreak = start;
                for (auto i = start + 1; i < glyphs.size(); ++i) {
                    if (space(i) && !space(i - 1)) lastBreak = i;
                    if (width(start, i + 1) <= *available) continue;
                    end = lastBreak > start ? lastBreak : i;
                    next = end;
                    while (next < glyphs.size() && space(next)) ++next;
                    break;
                }
            }
            const auto advance = width(start, end);
            layout.lines.push_back({start, end, advance});
            layout.size.x = std::max(layout.size.x, advance);
            start = next;
        } while (start < glyphs.size());
        if (newline == content.npos) break;
        offset = newline + 1;
        if (content[newline] == U'\r' && offset < content.size() && content[offset] == U'\n') ++offset;
    }
    layout.size.y = layout.lines.size() * layout.lineHeight;
    return layout;
}

Color linear(Color color) {
    return {srgbToLinear(color[0]), srgbToLinear(color[1]), srgbToLinear(color[2]), color[3]};
}

struct Paint {
    Color first, last;
    std::array<float, 4> effect{};

    explicit Paint(Color color) : first(linear(color)), last(first) {}
    Paint(Color first, Color last, std::array<float, 4> effect)
        : first(linear(first)), last(linear(last)), effect(effect) {}

    bool visible() const { return first[3] > 0 || last[3] > 0; }
};

Paint backgroundPaint(const Style& style, Box box) {
    if (style.radialGradient && !box.empty()) {
        const auto& gradient = *style.radialGradient;
        const auto size = box.end - box.start;
        const Vec offset{size.x * gradient.center[0], size.y * gradient.center[1]};
        const auto center = box.start + offset;
        const auto opposite = size - offset;
        const auto radius = gradient.closestSide
            ? std::min({std::abs(offset.x), std::abs(offset.y), std::abs(opposite.x), std::abs(opposite.y)})
            : std::hypot(std::max(std::abs(offset.x), std::abs(opposite.x)),
                         std::max(std::abs(offset.y), std::abs(opposite.y)));
        if (radius == 0) return Paint(gradient.end);
        return {gradient.start, gradient.end, {center.x, center.y, 1 / radius, 1}};
    }
    if (style.backgroundGradient && !box.empty()) {
        const auto& gradient = *style.backgroundGradient;
        const float angle = std::remainder(gradient.angle, 360.0f) * std::numbers::pi_v<float> / 180;
        Vec direction{std::sin(angle), -std::cos(angle)};
        Vec size = box.end - box.start;
        const float length = std::abs(direction.x) * size.x + std::abs(direction.y) * size.y;
        Vec rate = direction * (1 / length);
        float origin = 0.5f - dot((box.start + box.end) * 0.5f, rate);
        return {gradient.start, gradient.end, {rate.x, rate.y, origin, 0}};
    }
    return Paint(style.background.value_or(Color{}));
}

enum class Shape { solid, rectangle, glyph, outerShadow, insetShadow, image };

struct Vertex {
    Vec position, uv;
    Color color, border, parameters, clip;
    float shape;
    Color endColor;
    std::array<float, 4> effect;
};

struct Mesh {
    struct Batch {
        std::size_t first, count;
        TexturePtr texture;
    };
    std::vector<Vertex> vertices;
    std::vector<Batch> batches;
    float opacity = 1;

    void append(std::size_t count, const TexturePtr& texture) {
        if (!batches.empty() && batches.back().texture == texture)
            batches.back().count += count;
        else
            batches.push_back({vertices.size(), count, texture});
    }

    Vertex vertex(Vec position, Vec uv, const Paint& paint, Box clip, Shape shape,
                  Color border = {}, Color parameters = {}) const {
        auto first = paint.first, last = paint.last;
        first[3] *= opacity;
        last[3] *= opacity;
        border[3] *= opacity;
        return {position, uv, first, border, parameters,
                {clip.start.x, clip.start.y, clip.end.x, clip.end.y}, static_cast<float>(shape),
                last, paint.effect};
    }

    void solidTriangle(Vec a, Vec b, Vec c, const Paint& paint, Box clip) {
        append(3, {});
        for (auto position : {a, b, c})
            vertices.push_back(vertex(position, {}, paint, clip, Shape::solid));
    }

    void quad(Box position, Box uv, const Paint& paint, Box clip, Shape shape,
              Color border = {}, Color parameters = {}, const TexturePtr& texture = {}) {
        const std::array<Vec, 4> points{
            position.start, Vec{position.end.x, position.start.y},
            position.end, Vec{position.start.x, position.end.y}};
        const std::array<Vec, 4> texcoords{
            uv.start, Vec{uv.end.x, uv.start.y}, uv.end, Vec{uv.start.x, uv.end.y}};
        append(6, texture);
        for (auto i : {0, 1, 2, 0, 2, 3})
            vertices.push_back(vertex(points[i], texcoords[i], paint, clip, shape, border, parameters));
    }

    void fill(std::vector<Vec> points, const Paint& paint, Box clip, const SourceLocation& source) {
        if (points.size() > 1 && points.front() == points.back())
            points.pop_back();
        if (points.size() < 3)
            return;
        float area = 0;
        for (std::size_t i = 0; i < points.size(); ++i)
            area += cross(points[i], points[(i + 1) % points.size()]);
        if (area == 0)
            return;

        std::vector<std::size_t> remaining(points.size());
        std::iota(remaining.begin(), remaining.end(), 0);
        if (area < 0)
            std::reverse(remaining.begin(), remaining.end());
        while (remaining.size() >= 3) {
            auto ear = remaining.begin();
            for (; ear != remaining.end(); ++ear) {
                auto first = ear == remaining.begin() ? remaining.back() : *(ear - 1);
                auto last = ear + 1 == remaining.end() ? remaining.front() : *(ear + 1);
                Vec a = points[first], b = points[*ear], c = points[last];
                auto turn = cross(b - a, c - b);
                if (turn < 0)
                    continue;
                if (turn == 0)
                    break;
                auto inside = [&](auto index) {
                    Vec p = points[index];
                    return index != *ear && index != first && index != last &&
                           cross(b - a, p - a) >= 0 && cross(c - b, p - b) >= 0 &&
                           cross(a - c, p - c) >= 0;
                };
                if (std::ranges::any_of(remaining, inside))
                    continue;
                solidTriangle(a, b, c, paint, clip);
                break;
            }
            if (ear == remaining.end())
                fail(source, "polyline fill requires a simple contour");
            remaining.erase(ear);
        }
    }

    void stroke(const std::vector<Vec>& points, Color color, float width, Box clip) {
        stroke(points, Paint(color), width, clip);
    }

    void stroke(const std::vector<Vec>& points, const Paint& paint, float width, Box clip) {
        if (points.size() < 2 || width <= 0 || !paint.visible()) return;
        const float halfWidth = width * 0.5f;
        auto normal = [](Vec a, Vec b) {
            auto direction = b - a;
            return Vec{-direction.y, direction.x} * (1 / std::hypot(direction.x, direction.y));
        };
        Vec previousNormal = normal(points[0], points[1]);
        Vec previousEdge = previousNormal * halfWidth;
        for (std::size_t i = 1; i < points.size(); ++i) {
            Vec next = previousNormal;
            if (i + 1 < points.size())
                next = normal(points[i], points[i + 1]);
            Vec edge = (previousNormal + next) * (halfWidth / std::max(0.5f, 1 + dot(previousNormal, next)));
            auto p = points[i - 1], q = points[i];
            solidTriangle(p - previousEdge, p + previousEdge, q + edge, paint, clip);
            solidTriangle(p - previousEdge, q + edge, q - edge, paint, clip);
            previousNormal = next;
            previousEdge = edge;
        }
    }
};

struct SliderHit {
    detail::SliderRange range;
    Vec thumb;
    float radius;
    bool vertical;

    float coordinate(Vec point) const { return vertical ? point.y : point.x; }
};

struct ScrollBar {
    Box track{}, thumb{};
};

struct ScrollHit {
    Vec offset, limit;
    std::array<ScrollBar, 2> bars;
};

ScrollHit scrollGeometry(Box viewport, Vec contentSize, Vec offset) {
    const auto size = viewport.end - viewport.start;
    ScrollHit scroll{offset, contentSize - size, {}};
    const float thickness = std::min({8.0f, size.x * 0.5f, size.y * 0.5f});
    for (std::size_t axis = 0; axis < scroll.bars.size(); ++axis) {
        if (scroll.limit[axis] <= 0) continue;
        const auto cross = 1 - axis;
        auto& bar = scroll.bars[axis];
        bar.track = viewport;
        bar.track.start[cross] = viewport.end[cross] - thickness;
        if (scroll.limit[cross] > 0)
            bar.track.end[axis] -= thickness;
        const auto length = bar.track.end[axis] - bar.track.start[axis];
        const auto thumbSize = std::clamp(length * (size[axis] / contentSize[axis]), std::min(16.0f, length * 0.75f), length);
        const auto travel = length - thumbSize;
        bar.thumb = bar.track;
        bar.thumb.start[axis] += travel * (offset[axis] / scroll.limit[axis]);
        bar.thumb.end[axis] = bar.thumb.start[axis] + thumbSize;
    }
    return scroll;
}

struct CaretRow {
    size_t start;
    float centerY;
    std::vector<float> columns;
    size_t end() const { return start + columns.size() - 1; }
};

struct Hit {
    std::uint64_t id;
    std::size_t parent;
    Box box, clip;
    float radius;
    CornerShape cornerShape;
    bool pointerEvents;
    std::vector<float> caretColumns;
    std::vector<CaretRow> rows;
    detail::Graphemes clusters;
    std::optional<detail::MarkdownOffsets> markdown;
    std::optional<SliderHit> slider;
    std::optional<ScrollHit> scroll;
    bool action = false;

    bool hasText() const { return !caretColumns.empty() || !rows.empty(); }

    size_t displayCaret(size_t pos) const {
        return markdown ? markdown->display(pos) : pos;
    }

    size_t sourceCaret(size_t column, bool afterPrevious = false) const {
        return markdown ? markdown->source(column, afterPrevious) : column;
    }

    // A binding change or insertion can join the characters on either side of
    // a caret. Preserve its side of a hidden delimiter if already at a stop.
    void alignEditor(TextEditor& editor, size_t length) const {
        editor.clamp(length);
        auto align = [&](size_t& pos) {
            const auto column = displayCaret(pos);
            const auto stop = clusters.snap(column);
            if (stop != column) pos = sourceCaret(stop, true);
        };
        align(editor.caret);
        align(editor.anchor);
    }

    bool canFocus(bool textWritable) const {
        return action || slider || (scroll && rows.empty()) || (textWritable && hasText());
    }

    bool contains(Vec at) const {
        if (!clip.contains(at) || !box.contains(at))
            return false;
        auto nearestX = std::clamp(at.x, box.start.x + radius, box.end.x - radius);
        auto nearestY = std::clamp(at.y, box.start.y + radius, box.end.y - radius);
        const float dx = at.x - nearestX, dy = at.y - nearestY;
        return (cornerShape == CornerShape::bevel ? std::abs(dx) + std::abs(dy) : std::hypot(dx, dy)) <= radius;
    }
};

constexpr std::size_t noParent = std::numeric_limits<std::size_t>::max();
using HoverPath = std::vector<std::uint64_t>;

const Hit* findHit(const std::vector<Hit>& hits, Vec point, auto accepts) {
    auto hit = std::find_if(hits.rbegin(), hits.rend(), [&](const Hit& hit) {
        return hit.pointerEvents && hit.contains(point) && accepts(hit);
    });
    return hit == hits.rend() ? nullptr : &*hit;
}

bool containsHit(const std::vector<Hit>& hits, std::uint64_t id, Vec point) {
    if (!id)
        return false;
    auto hit = std::ranges::find(hits, id, &Hit::id);
    return hit != hits.end() && hit->contains(point);
}

const Hit* parentOf(const std::vector<Hit>& hits, const Hit& hit) {
    return hit.parent == noParent ? nullptr : &hits[hit.parent];
}

HoverPath hoverPath(const std::vector<Hit>& hits, Vec point) {
    HoverPath result;
    for (auto* hit = findHit(hits, point, [](const Hit&) { return true; }); hit; hit = parentOf(hits, *hit))
        if (hit->contains(point))
            result.push_back(hit->id);
    return result;
}

class Layout : public NodeVisitor {
public:
    Mesh mesh;
    std::vector<Hit> hits;
    Transitions transitions;
    float canvasOpacity = 1;
    bool needsFreshInputLayout = false;

    Layout(const Fonts& fonts, ImageCache& images, const NodeInstance& root, const Transform& transform,
           const Transitions& previous, VisibilityTransition::Time now, const HoverPath& hover,
           Vec pointer, std::uint64_t pressed, TextEditor& editor, ControlValues& controls,
           bool writable, bool sliderWritable, bool checkboxWritable, bool buildMesh = true)
        : fonts(fonts), images(images), current(&root), transform(transform), hover(hover), pointer(pointer), pressed(pressed),
          editor(editor), controls(controls), writable(writable), sliderWritable(sliderWritable),
          checkboxWritable(checkboxWritable), buildMesh(buildMesh),
          previous(previous), now(now) {}

    void visit(const Canvas& canvas) override {
        stylesheet = &canvas.stylesheet;
        interactive = isVisible(canvas, current->scope, *stylesheet, "canvas");
        auto style = styleFor(canvas, "canvas", interactive);
        auto value = appearance(style, interactive);
        if (!value)
            return;
        canvasOpacity = value->opacity;
        auto [x, y] = value->translation;
        state = {{{x, y}, {x + canvas.virtualSize[0], y + canvas.virtualSize[1]}},
                 transform.visible, std::move(style), noParent};
        if (buildMesh && state.style.hasBackground())
            paintRectangle(state.bounds, 0, state.style);
        children();
    }

    void visit(const Rectangle& rect) override { element(rect, "rectangle"); }
    void visit(const Image& image) override { element(image, "image"); }
    void visit(const Text& text) override { element(text, "text"); }
    void visit(const TextInput& input) override { element(input, inputTag(input)); }
    void visit(const Slider& slider) override { element(slider, "slider"); }
    void visit(const Button& button) override { element(button, "button"); }
    void visit(const Checkbox& checkbox) override { element(checkbox, "checkbox"); }
    void visit(const ScrollPanel& panel) override { element(panel, "scroll-panel"); }
    void visit(const Grid& grid) override { needsFreshInputLayout = true; element(grid, "grid"); }
    void visit(const Polyline& line) override { element(line, "polyline"); }
    void visit(const Plot& plot) override { element(plot, "plot"); }

private:
    void paint(const Rectangle& rect, Box box, Style style) {
        if (box.empty())
            return;
        auto radius = radiusInBox(style.cornerRadius.value_or(0), box);
        const auto id = hit(box, radius, style.cornerShape);
        if (buildMesh)
            paintRectangle(box, radius, style);
        auto previous = std::exchange(state, {box, state.clip.intersect(box), std::move(style), id});
        children();
        state = std::move(previous);
    }

    void paint(const Grid& grid, Box box, Style style) {
        const auto clip = state.clip.intersect(box);
        if (clip.empty()) return;
        const auto radius = radiusInBox(style.cornerRadius.value_or(0), box);
        const auto id = hit(box, radius, style.cornerShape);
        if (buildMesh) paintRectangle(box, radius, style);
        const auto arrangement = arrangeGrid(*current, grid);
        const auto extent = box.end - box.start;
        const auto columns = measureGridAxis(*current, grid, arrangement, style, 0, extent.x);
        const auto rows = measureGridAxis(*current, grid, arrangement, style, 1, extent.y, &columns);
        auto previous = std::exchange(state, {box, clip, std::move(style), id});
        for (std::size_t i = 0; i < current->children().size(); ++i) {
            const auto& [start, span] = arrangement.cells[i];
            const Vec topLeft{columns.starts[start[0]], rows.starts[start[1]]};
            const Vec bottomRight{columns.ends[start[0] + span[0] - 1], rows.ends[start[1] + span[1] - 1]};
            state.bounds = {box.start + topLeft, box.start + bottomRight};
            state.clip = clip.intersect(state.bounds);
            if (!state.clip.empty()) visitChild(current->children()[i]);
        }
        state = std::move(previous);
    }

    static detail::GridArrangement arrangeGrid(const NodeInstance& instance, const Grid& grid) {
        return detail::arrangeGrid(grid, instance.children() | std::views::transform(
            [](const NodeInstance& child) -> const Node& { return child.node; }));
    }

    detail::GridAxisLayout measureGridAxis(const NodeInstance& instance, const Grid& grid,
                                           const detail::GridArrangement& arrangement, const Style& inherited,
                                           std::size_t axis, std::optional<float> extent,
                                           const detail::GridAxisLayout* columns = nullptr) const {
        return detail::sizeGridAxis(grid, arrangement, axis, extent, [&](std::size_t i, std::size_t) {
            std::optional<float> width;
            if (columns) {
                const auto& cell = arrangement.cells[i];
                width = columns->ends[cell.start[0] + cell.span[0] - 1] - columns->starts[cell.start[0]];
            }
            return gridItemSize(instance.children()[i], inherited, axis, width);
        });
    }

    float gridItemSize(const NodeInstance& instance, const Style& inherited, std::size_t axis,
                       std::optional<float> parentWidth) const {
        const auto& node = instance.node;
        const auto position = node.position ? resolveCoordinates(*node.position, instance.scope, node.source) : Vec{};
        const auto size = node.size ? std::optional{resolveCoordinates(*node.size, instance.scope, node.source)} : std::nullopt;
        const auto margin = std::abs(position[axis]);
        if (size && (*size)[axis] >= 0) return margin + (*size)[axis];
        std::optional<float> width;
        if (size && size->x >= 0) width = size->x;
        else if (parentWidth) width = std::max(0.0f, *parentWidth - std::abs(position.x) + (size ? size->x : 0));
        return margin + intrinsicSize(instance, inherited, axis, width) - (size ? (*size)[axis] : 0);
    }

    float intrinsicSize(const NodeInstance& instance, const Style& inherited, std::size_t axis,
                        std::optional<float> width) const {
        const auto& node = instance.node;
        if (const auto* image = dynamic_cast<const Image*>(&node)) {
            const auto source = sourceBox(*image, images.get(*image)->size);
            return (source.end - source.start)[axis];
        }
        if (const auto* slider = dynamic_cast<const Slider*>(&node))
            return (slider->orientation == Slider::Orientation::vertical ? Vec{24, 100} : Vec{100, 24})[axis];
        const auto tag = nodeTag(node);
        const auto visible = isVisible(node, instance.scope, *stylesheet, tag);
        detail::ControlState control;
        if (const auto* checkbox = dynamic_cast<const Checkbox*>(&node)) {
            control.checked = checkedValue(instance.scope, *checkbox, controls, instance.id);
            control.disabled = boundBoolean(checkbox->disabled, instance.scope, node.source) || !canCheck(*checkbox, checkboxWritable);
        } else if (const auto* button = dynamic_cast<const Button*>(&node)) {
            control.disabled = boundBoolean(button->disabled, instance.scope, node.source) || (button->format != Emphasis::none && !writable);
        }
        const auto style = detail::resolveStyle(node, tag, inherited, *stylesheet, false, false, false,
                                                visible, instance.scope, {}, false, control);
        if (const auto* grid = dynamic_cast<const Grid*>(&node)) {
            const auto arrangement = arrangeGrid(instance, *grid);
            const auto columns = measureGridAxis(instance, *grid, arrangement, style, 0, width);
            if (axis == 0) return columns.extent();
            return measureGridAxis(instance, *grid, arrangement, style, 1, {}, &columns).extent();
        }
        if (dynamic_cast<const Container*>(&node)) {
            if (dynamic_cast<const Plot*>(&node) || dynamic_cast<const Polyline*>(&node)) return 0;
            float content = 0;
            for (const auto& child : instance.children())
                content = std::max(content, gridItemSize(child, style, axis, width));
            return content;
        }

        auto measure = [&](std::u32string_view content) {
            const auto size = std::max(0.0f, style.fontSize.value_or(12));
            const auto chain = fonts.resolve(style.fontFamilies);
            const auto& face = *chain.front()->data;
            std::vector<SelectedGlyph> glyphs;
            return Vec{std::max(0.0f, layoutGlyphs(content, chain, size, style.letterSpacing.value_or(0), glyphs)),
                       size * (face.ascender - face.descender)};
        };
        auto interpolate = [&](std::string_view content, const PropertyValue& scope) {
            std::string label;
            detail::visitTextParts(content, node.source, [&](std::string_view part, bool bound) {
                if (!bound) label += part;
                else label += evaluate(scope, part, node.source, [](const auto& value) {
                    return value ? toString(value) : std::string{};
                });
            });
            return label;
        };
        if (const auto* text = dynamic_cast<const Text*>(&node)) {
            std::string content;
            detail::visitBoundText(*text, instance.scope, [&](auto part, const Color*, const auto& scope) {
                content += interpolate(part, scope);
            });
            return layoutText(decodeUtf8(content), fonts.resolve(style.fontFamilies), style, width).size[axis];
        }
        if (const auto* button = dynamic_cast<const Button*>(&node)) {
            const auto label = measure(singleLine(interpolate(button->label, instance.scope)));
            return Vec{label.x + 12, std::max(24.0f, label.y)}[axis];
        }
        if (const auto* checkbox = dynamic_cast<const Checkbox*>(&node)) {
            const auto label = measure(singleLine(interpolate(checkbox->label, instance.scope)));
            return Vec{label.x + 24, std::max(24.0f, label.y)}[axis];
        }
        if (const auto* input = dynamic_cast<const TextInput*>(&node)) {
            if (input->mode != TextInput::Mode::singleLine) return Vec{160, 80}[axis];
            const auto text = boundText(instance.scope, *input);
            const auto label = measure(text.empty() ? singleLine(input->placeholder) : text);
            return Vec{std::max(40.0f, label.x + 10), std::max(24.0f, label.y)}[axis];
        }
        return {};
    }

    void paint(const Image& image, Box box, const Style& style) {
        const Box clip = state.clip.intersect(box);
        if (clip.empty()) return;
        hit(box);
        if (!buildMesh) return;
        if (style.hasBackground()) paintRectangle(box, radiusInBox(style.cornerRadius.value_or(0), box), style);
        const auto& texture = images.get(image);
        const Box source = sourceBox(image, texture->size);
        const Vec sourceSize = source.end - source.start;
        const Vec extent = box.end - box.start;
        const Vec size = sourceSize * fitScale(image.scale, sourceSize, extent);
        const Vec start = image.scale == Scale::none ? box.start : box.start + (extent - size) * 0.5f;
        mesh.quad({start, start + size}, source, Paint(Color{1, 1, 1, 1}), clip, Shape::image, {},
                  {source.start.x, source.start.y, source.end.x, source.end.y}, texture);
    }

    void paint(const Text& text, Box box, const Style& style) {
        if (box.empty())
            return;
        hit(box);
        auto clip = state.clip.intersect(box);
        if (!buildMesh || clip.empty())
            return;
        if (style.hasBackground()) paintRectangle(box, radiusInBox(style.cornerRadius.value_or(0), box), style);
        if (style.fontSize.value_or(12) <= 0)
            return;
        std::u32string content;
        std::vector<TextPaintSpan> spans;
        detail::visitBoundText(text, current->scope, [&](std::string_view part, const Color* color, const PropertyValue& local) {
            const auto start = content.size();
            content += decodeUtf8(interpolateText(part, local, text.source));
            if (color && content.size() > start)
                spans.push_back({start, content.size(), Paint(*color)});
        });
        const auto chain = fonts.resolve(style.fontFamilies);
        const auto extent = box.end - box.start;
        const auto layout = layoutText(content, chain, style, extent.x);
        const auto& face = *chain.front()->data;
        const float size = style.fontSize.value_or(12);
        const float spare = extent.y - layout.size.y;
        float top = box.start.y;
        switch (style.verticalAlignment.value_or(VerticalAlignment::center)) {
        case VerticalAlignment::top: break;
        case VerticalAlignment::center: top += spare * 0.5f; break;
        case VerticalAlignment::bottom: top += spare; break;
        }
        float baseline = top + (layout.lineHeight - size * (face.ascender + face.descender)) * 0.5f;
        const Paint ink(style.color.value_or(Color{0, 0, 0, 1}));
        auto span = spans.begin();
        for (const auto& line : layout.lines) {
            float x = box.start.x + textOffsetX(style, extent.x - line.width);
            if (line.first < line.end) x -= layout.glyphs[line.first].x;
            for (auto i = line.first; i < line.end; ++i) {
                const auto& glyph = layout.glyphs[i];
                while (span != spans.end() && glyph.textIndex >= span->end) ++span;
                const auto& paint = span != spans.end() && glyph.textIndex >= span->start ? span->paint : ink;
                paintGlyph(glyph, chain[glyph.fontIndex], {x, baseline}, size, paint, clip, {});
            }
            baseline += layout.lineHeight;
        }
    }

    void paint(const TextInput& input, Box box, Style style) {
        if (box.empty())
            return;
        auto clip = state.clip.intersect(box);
        if (clip.empty())
            return;
        auto radius = radiusInBox(style.cornerRadius.value_or(4), box);
        auto id = hit(box, radius, style.cornerShape);
        auto* field = id == noParent ? nullptr : &hits[id];
        const bool focused = field && current->id == editor.field;
        if (buildMesh) {
            if (!style.hasBackground())
                style.background = Color{1, 1, 1, 1};
            if (!style.border)
                style.border = Border{1, focused ? Color{0.15f, 0.43f, 0.90f, 1} : Color{0.56f, 0.58f, 0.63f, 1}};
            paintRectangle(box, radius, style);
        }
        const auto inset = std::min(5.0f, (box.end.x - box.start.x) / 4);
        box.start.x += inset;
        box.end.x -= inset;
        clip = clip.intersect(box);
        // Bindings can change cluster boundaries between input frames.
        needsFreshInputLayout |= writable;
        auto content = boundText(current->scope, input);
        if (input.mode != TextInput::Mode::singleLine) {
            const float verticalInset = std::min(4.0f, (box.end.y - box.start.y) / 4);
            box.start.y += verticalInset;
            box.end.y -= verticalInset;
            clip = clip.intersect(box);
            paintTextArea(input, content, style, box, clip, field);
            return;
        }
        if (buildMesh && content.empty() && !input.placeholder.empty()) {
            auto hint = style;
            auto color = hint.color.value_or(Color{0, 0, 0, 1});
            color[3] *= 0.55f;
            hint.color = color;
            paintText(singleLine(input.placeholder), hint, box, clip);
        }
        paintText(content, style, box, clip, field);
    }

    void paintTextArea(const TextInput& input, std::u32string_view content, const Style& style,
                       Box box, Box clip, Hit* field) {
        const float size = style.fontSize.value_or(12);
        if (!(size > 0) || clip.empty()) return;
        const bool focused = field && writable && editor.field == current->id;
        const bool markdown = input.mode == TextInput::Mode::markdown;
        const bool hideMarks = markdown && boundBoolean(input.hideMarks, current->scope, input.source);
        detail::MarkdownOffsets localOffsets;
        auto& offsets = hideMarks && field ? field->markdown.emplace() : localOffsets;
        const auto emphasis = markdown && (buildMesh || hideMarks)
            ? detail::markdownStyles(content, hideMarks ? &offsets : nullptr, editor.caret,
                                     focused ? editor.pendingMarkerWidth : 0)
            : std::vector<detail::MarkdownStyle>{};
        std::u32string visible;
        if (hideMarks) visible = offsets.visibleText(content, 0, offsets.characters.size());
        const auto displayed = hideMarks ? std::u32string_view(visible) : content;
        detail::Graphemes localClusters;
        auto& clusters = field ? field->clusters : localClusters;
        clusters.reset(displayed);
        if (focused) field->alignEditor(editor, content.size());
        const size_t caret = hideMarks ? offsets.display(editor.caret) : editor.caret;
        const size_t anchor = hideMarks ? offsets.display(editor.anchor) : editor.anchor;
        const auto chain = fonts.resolve(style.fontFamilies);
        const auto& face = *chain.front()->data;
        const float lineHeight = std::max(1.25f, face.descender - face.ascender) * size;
        const float spacing = style.letterSpacing.value_or(0);
        const Vec extent = box.end - box.start;
        std::vector<std::pair<size_t, size_t>> lines;
        std::vector<SelectedGlyph> glyphs;
        std::vector<float> columns;
        for (size_t first = 0;;) {
            const size_t end = std::min(displayed.size(), displayed.find(U'\n', first));
            const auto paragraph = displayed.substr(first, end - first);
            glyphs.clear();
            columns.clear();
            layoutGlyphs(paragraph, chain, size, spacing, glyphs, &columns);
            size_t start = 0;
            do {
                size_t stop = start, wordBreak = start;
                while (stop < paragraph.size()) {
                    const auto next = clusters.next(first + stop) - first;
                    if (stop != start && columns[next] - columns[start] > extent.x) break;
                    if (paragraph[stop] == U' ' || paragraph[stop] == U'\t') wordBreak = next;
                    stop = next;
                }
                if (stop < paragraph.size() && wordBreak > start) stop = wordBreak;
                lines.emplace_back(first + start, first + stop);
                start = stop;
            } while (start < paragraph.size());
            if (end == displayed.size()) break;
            first = end + 1;
        }

        const size_t caretRow = focused ? static_cast<size_t>(std::ranges::upper_bound(
            lines, caret - size_t(editor.upstream && caret > 0), {}, &decltype(lines)::value_type::first)
            - lines.begin() - 1) : 0;
        const float limit = std::max(0.0f, lines.size() * lineHeight - extent.y);
        float& scroll = controls.scrollOffsets[current->id].y;
        if (focused && editor.revealCaret) {
            const float top = caretRow * lineHeight;
            scroll = std::clamp(scroll, std::min(top, top + lineHeight - extent.y), top);
            editor.revealCaret = false;
        }
        scroll = std::clamp(scroll, 0.0f, limit);
        if (field) field->scroll = ScrollHit{{0, scroll}, {0, limit}, {}};
        const Paint ink(style.color.value_or(Color{0, 0, 0, 1}));
        for (size_t i = 0; i < lines.size(); ++i) {
            const auto [first, end] = lines[i];
            const float top = box.start.y + i * lineHeight - scroll;
            const Box rowBox{{box.start.x, top}, {box.end.x, top + lineHeight}};
            const bool draw = buildMesh && !clip.intersect(rowBox).empty();
            if (!draw && !field) continue;
            glyphs.clear();
            columns.clear();
            const float width = layoutGlyphs(displayed.substr(first, end - first), chain, size, spacing, glyphs, &columns);
            float x = box.start.x + textOffsetX(style, extent.x - width);
            for (auto& column : columns) column += x;
            if (draw) {
                const float baseline = top + (lineHeight - size * (face.ascender + face.descender)) * 0.5f;
                const auto [left, right] = std::minmax(anchor, caret);
                if (focused && left < right && left <= end && right > first) {
                    const float x1 = columns[std::max(first, left) - first];
                    const float x2 = right > end ? box.end.x : columns[right - first];
                    mesh.quad({{x1, top}, {x2, top + lineHeight}}, {}, Paint(Color{0.19f, 0.48f, 0.94f, 0.48f}),
                              clip, Shape::solid);
                }
                for (const auto& glyph : glyphs) {
                    const size_t index = first + glyph.textIndex;
                    paintGlyph(glyph, chain[glyph.fontIndex], {x, baseline}, size, ink, clip,
                               emphasis.empty() ? detail::MarkdownStyle{} : emphasis[hideMarks ? offsets.characters[index] : index]);
                }
                if (content.empty() && !input.placeholder.empty()) {
                    auto hint = style;
                    auto color = style.color.value_or(Color{0, 0, 0, 1});
                    color[3] *= 0.55f;
                    hint.color = color;
                    paintText(singleLine(input.placeholder), hint, rowBox, clip);
                }
                if (focused && i == caretRow && editor.caretVisible(now)) {
                    const float w = std::min(extent.x, 1 / transform.scale.x);
                    const float caretX = std::clamp(columns[std::clamp(caret, first, end) - first],
                                                  box.start.x, box.end.x - w);
                    mesh.quad({{caretX, top}, {caretX + w, top + lineHeight}}, {}, ink, clip, Shape::solid);
                }
            }
            if (field) field->rows.push_back({first, top + 0.5f * lineHeight, std::move(columns)});
        }
    }

    void paint(const Slider& slider, Box box, Style style) {
        if (box.empty() || state.clip.intersect(box).empty()) return;
        const auto size = box.end - box.start;
        const auto center = (box.start + box.end) * 0.5f;
        const auto radius = std::min({size.x, size.y, 20.0f}) / 2;
        const auto halfTrack = std::min(3.0f, radius * 0.4f);
        const bool vertical = slider.orientation == Slider::Orientation::vertical;
        const auto range = vertical ? detail::SliderRange{box.end.y - radius, box.start.y + radius}
                                    : detail::SliderRange{box.start.x + radius, box.end.x - radius};
        const auto position = range.position(sliderValue(current->scope, slider, controls, current->id));
        const auto thumb = vertical ? Vec{center.x, position} : Vec{position, center.y};
        const auto id = hit(box);
        if (id != noParent && canMove(slider, sliderWritable))
            hits[id].slider = SliderHit{range, thumb, radius, vertical};
        if (!buildMesh) return;

        const auto track = vertical ? Box{{center.x - halfTrack, range.one}, {center.x + halfTrack, range.zero}}
                                    : Box{{range.zero, center.y - halfTrack}, {range.one, center.y + halfTrack}};
        if (!style.hasBackground())
            style.background = Color{0.21f, 0.26f, 0.33f, 1};
        auto fill = track;
        if (vertical) fill.start.y = position;
        else fill.end.x = position;
        Style accent;
        accent.background = style.color.value_or(Color{0.39f, 0.65f, 0.93f, 1});
        if (!track.empty()) paintRectangle(track, radiusInBox(style.cornerRadius.value_or(halfTrack), track), style);
        if (!fill.empty()) {
            accent.cornerShape = style.cornerShape;
            paintRectangle(fill, radiusInBox(style.cornerRadius.value_or(halfTrack), fill), accent);
            accent.cornerShape.reset();
        }
        if (editor.field == current->id) accent.border = Border{1, {1, 1, 1, 0.9f}};
        const Vec extent{radius, radius};
        paintRectangle({thumb - extent, thumb + extent}, radius, accent);
    }

    void paint(const Button& button, Box box, Style style, detail::ControlState control) {
        const auto clip = state.clip.intersect(box);
        if (clip.empty()) return;
        const auto radius = radiusInBox(style.cornerRadius.value_or(4), box);
        const auto id = hit(box, radius, style.cornerShape);
        if (id != noParent) hits[id].action = !control.disabled;
        if (!buildMesh) return;
        if (!style.hasBackground())
            style.background = control.disabled ? Color{0.34f, 0.38f, 0.44f, 1}
                : hovered() && pressed == current->id ? Color{0.13f, 0.32f, 0.53f, 1}
                : hovered() ? Color{0.25f, 0.47f, 0.72f, 1} : Color{0.19f, 0.38f, 0.63f, 1};
        if (!style.color) style.color = Color{1, 1, 1, 1};
        if (!style.textAlign) style.textAlign = TextAlign::center;
        focusBorder(style);
        paintRectangle(box, radius, style);
        box.start.x += 6;
        box.end.x -= 6;
        paintCaption(button.label, button.source, style, box, clip, button.format);
    }

    void paint(const Checkbox& checkbox, Box box, Style style, detail::ControlState control) {
        const auto clip = state.clip.intersect(box);
        if (clip.empty()) return;
        const auto id = hit(box);
        if (id != noParent) hits[id].action = !control.disabled;
        if (!buildMesh) return;
        const auto size = box.end - box.start;
        const float side = std::min({size.x, size.y, 18.0f});
        const auto top = box.start.y + (size.y - side) / 2;
        const Box square{{box.start.x, top}, {box.start.x + side, top + side}};
        if (!style.hasBackground())
            style.background = control.disabled ? Color{0.34f, 0.38f, 0.44f, 1}
                : control.checked ? Color{0.19f, 0.38f, 0.63f, 1} : Color{0.21f, 0.26f, 0.33f, 1};
        focusBorder(style);
        if (!style.border && !control.checked) style.border = Border{1, {0.47f, 0.52f, 0.59f, 1}};
        paintRectangle(square, radiusInBox(style.cornerRadius.value_or(3), square), style);
        if (control.checked) {
            const auto mark = style.color.value_or(Color{1, 1, 1, 1});
            mesh.stroke({square.start + Vec{0.23f, 0.52f} * side,
                         square.start + Vec{0.43f, 0.71f} * side,
                         square.start + Vec{0.78f, 0.29f} * side}, mark, side * 0.11f, clip);
        }
        box.start.x = square.end.x + 6;
        paintCaption(checkbox.label, checkbox.source, style, box, clip);
    }

    void paint(const ScrollPanel& panel, Box box, Style style) {
        const auto clip = state.clip.intersect(box);
        if (clip.empty()) return;
        const auto size = box.end - box.start;
        auto contentSize = size;
        if (panel.contentSize) {
            const auto extent = resolveCoordinates(*panel.contentSize, current->scope, panel.source);
            if (extent.x < 0 || extent.y < 0) fail(panel.source, "content-size cannot be negative");
            contentSize = {std::max(size.x, extent.x), std::max(size.y, extent.y)};
        } else {
            for (const auto& child : current->children()) {
                if (!isVisible(child.node, child.scope, *stylesheet)) continue;
                const auto childBox = bounds(child, box);
                if (childBox.empty()) continue;
                const auto extent = childBox.end - box.start;
                contentSize = {std::max(contentSize.x, extent.x), std::max(contentSize.y, extent.y)};
            }
        }
        Vec offset{};
        if (auto found = controls.scrollOffsets.find(current->id); found != controls.scrollOffsets.end()) {
            const auto limit = contentSize - size;
            offset = found->second = {std::clamp(found->second.x, 0.0f, limit.x), std::clamp(found->second.y, 0.0f, limit.y)};
        }
        const auto scroll = scrollGeometry(box, contentSize, offset);
        const auto radius = radiusInBox(style.cornerRadius.value_or(0), box);
        const auto id = hit(box);
        if (id != noParent && (scroll.limit.x > 0 || scroll.limit.y > 0)) hits[id].scroll = scroll;
        if (buildMesh) {
            focusBorder(style);
            paintRectangle(box, radius, style);
        }
        auto previous = std::exchange(state, {{box.start - offset, box.start + contentSize - offset}, clip, style, id});
        children();
        if (buildMesh) {
            Style track, thumb;
            track.background = Color{0.14f, 0.18f, 0.23f, 0.8f};
            thumb.background = style.color.value_or(Color{0.55f, 0.64f, 0.74f, 1});
            for (const auto& bar : scroll.bars) {
                if (bar.track.empty()) continue;
                paintRectangle(bar.track, 0, track);
                paintRectangle(bar.thumb, radiusInBox(4, bar.thumb), thumb);
            }
        }
        state = std::move(previous);
    }

    void focusBorder(Style& style) const {
        if (editor.field == current->id && !style.border)
            style.border = Border{1, {0.63f, 0.81f, 1, 1}};
    }

    void paintCaption(std::string_view label, const SourceLocation& source, const Style& style, Box box, Box clip,
                      Emphasis emphasis = Emphasis::none) {
        if (!label.empty() && !box.empty())
            paintText(singleLine(interpolateText(label, current->scope, source)), style, box, clip.intersect(box), nullptr, emphasis);
    }

    void paint(const Polyline& line, Box box, const Style& style) {
        hit(box);
        if (!buildMesh)
            return;
        std::vector<Vec> points;
        std::optional<glm::dvec2> outgoing;
        const glm::dvec2 scale{transform.scale.x, transform.scale.y};
        for (const auto& child : current->children()) {
            const auto* point = dynamic_cast<const Point*>(&child.node);
            if (!point || !point->position)
                fail(child.node.source, "a polyline requires points with positions");
            if (!isVisible(*point, child.scope, *stylesheet, "point")) continue;
            const auto [x, y] = resolveCoordinates(*point->position, child.scope, point->source);
            const Vec anchor{detail::edgePosition(box.start.x, box.end.x, x),
                             detail::edgePosition(box.start.y, box.end.y, y)};
            const glm::dvec2 end{anchor.x, anchor.y};
            const auto control = [&](const Coordinates& handle) {
                const auto offset = resolveCoordinates(handle, child.scope, point->source);
                return end + glm::dvec2(offset.x, offset.y);
            };
            if (points.empty() || (!outgoing && !point->handleIn)) {
                points.push_back(anchor);
            } else {
                const glm::dvec2 start{points.back().x, points.back().y};
                if (outgoing && point->handleIn) {
                    appendBezier(points, start, *outgoing, control(*point->handleIn), end, scale);
                } else {
                    // Degree-elevate the quadratic so both curves share the same flattening.
                    const auto q = outgoing ? *outgoing : control(*point->handleIn);
                    appendBezier(points, start, (start + 2.0 * q) / 3.0, (end + 2.0 * q) / 3.0, end, scale);
                }
            }
            outgoing = point->handleOut ? std::optional{control(*point->handleOut)} : std::nullopt;
        }
        points.erase(std::unique(points.begin(), points.end()), points.end());
        auto fill = backgroundPaint(style, box);
        if (fill.visible())
            mesh.fill(points, fill, state.clip, line.source);
        mesh.stroke(points, style.color.value_or(Color{0, 0, 0, 1}), style.strokeWidth.value_or(1), state.clip);
    }

    struct PlotAxisStyle {
        Style style;
        std::string_view title;
        float fontSize;
        bool visible;
    };

    struct PlotLabel {
        std::u32string text;
        Vec size{};
    };

    struct PlotAxisLayout {
        PlotScale scale;
        std::vector<PlotLabel> ticks;
        PlotLabel title;
        Vec largestTick{};
    };

    static constexpr float plotPadding = 6, tickLength = 3, labelGap = 4;

    struct PlotTooltip {
        const PlotLayer* layer = nullptr;
        const PlotSample* sample = nullptr;
        Vec point{};
        float distance = std::numeric_limits<float>::infinity();
    };

    PlotAxisStyle plotAxisStyle(const NodeInstance* instance, const Style& inherited, std::string_view title) const {
        const auto* axis = instance ? static_cast<const PlotAxis*>(&instance->node) : nullptr;
        const bool shown = !axis || isVisible(*axis, instance->scope, *stylesheet, "axis");
        auto style = axis ? detail::resolveStyle(*axis, "axis", inherited, *stylesheet, false, false, false, shown, instance->scope)
                          : detail::inheritedStyle(inherited);
        if (axis && axis->label)
            title = *axis->label;
        const auto fontSize = shown ? std::max(0.0f, style.fontSize.value_or(12)) : 0.0f;
        return {std::move(style), title, fontSize, shown};
    }

    PlotAxisLayout layoutPlotAxis(PlotScale scale, const PlotAxisStyle& axis,
                                  const NodeInstance* instance) const {
        const auto* declaration = instance ? static_cast<const PlotAxis*>(&instance->node) : nullptr;
        PlotAxisLayout result{std::move(scale)};
        if (axis.fontSize <= 0)
            return result;
        const auto chain = fonts.resolve(axis.style.fontFamilies);
        const auto fontSize = axis.fontSize;
        const auto spacing = axis.style.letterSpacing.value_or(0);
        const auto& font = *chain.front()->data;
        const auto centerY = (font.ascender + font.descender) * fontSize / 2;
        const auto lineHalf = (font.descender - font.ascender) * fontSize / 2;
        auto measure = [&](std::string_view text) -> PlotLabel {
            auto content = decodeUtf8(text);
            if (content.empty()) return {};
            std::vector<SelectedGlyph> glyphs;
            const auto advance = layoutGlyphs(content, chain, fontSize, spacing, glyphs);
            const auto centerX = advance / 2;
            auto half = Vec{std::abs(centerX), lineHalf};
            for (const auto& glyph : glyphs) {
                const auto plane = glyph.glyph->plane;
                if (plane.empty()) continue;
                half.x = std::max({half.x, centerX - glyph.x - plane.start.x * fontSize,
                                   glyph.x + plane.end.x * fontSize - centerX});
                half.y = std::max({half.y, centerY - plane.start.y * fontSize,
                                   plane.end.y * fontSize - centerY});
            }
            return {std::move(content), half * 2};
        };
        auto format = [&](const PlotScale::Tick& tick) -> std::string {
            if (result.scale.categorical) return tick.label;
            if (declaration && declaration->formatter)
                return declaration->formatter(static_cast<double>(tick.value));
            if (declaration && !declaration->formatterBinding.empty())
                return evaluate(instance->scope, declaration->formatterBinding, declaration->source, [&](const auto& value) {
                    return value.formatNumber(static_cast<double>(tick.value));
                });
            return tick.label;
        };
        result.title = measure(axis.title);
        for (const auto& tick : result.scale.ticks) {
            auto label = measure(format(tick));
            result.largestTick.x = std::max(result.largestTick.x, label.size.x);
            result.largestTick.y = std::max(result.largestTick.y, label.size.y);
            result.ticks.push_back(std::move(label));
        }
        return result;
    }

    static constexpr std::array<Color, 6> palette{{
        {0.17f, 0.43f, 0.81f, 1}, {0.83f, 0.40f, 0.23f, 1}, {0.17f, 0.60f, 0.44f, 1},
        {0.58f, 0.42f, 0.78f, 1}, {0.76f, 0.57f, 0.15f, 1}, {0.20f, 0.62f, 0.68f, 1}
    }};

    void paintPie(const PlotContent& content, Box box, Box clip, Style inherited, bool hovered) {
        const auto size = box.end - box.start;
        const auto radius = std::min(size.x, size.y) * 0.5f;
        if (radius <= 0) return;
        const auto origin = box.start + size * 0.5f;
        const auto parentOpacity = mesh.opacity;
        constexpr double turn = 2 * std::numbers::pi;
        auto direction = [](double angle) -> Vec {
            return {static_cast<float>(std::sin(angle)), -static_cast<float>(std::cos(angle))};
        };
        PlotTooltip tooltip;
        std::unordered_map<std::string_view, std::size_t> colors;
        for (const auto& layer : content.layers) {
            const auto& series = *layer.source;
            const auto largest = std::ranges::max_element(layer.samples, {}, &PlotSample::value)->value;
            double total = 0;
            for (const auto& sample : layer.samples) total += sample.value / largest;
            const float inner = radius * layer.innerRadius, outer = radius * layer.outerRadius;
            // Keep chords within a fraction of a framebuffer pixel of the circle.
            const auto screenRadius = outer * std::max(transform.scale.x, transform.scale.y);
            const auto fullSegments = std::clamp(std::ceil(std::numbers::pi * std::sqrt(2.0 * screenRadius)), 12.0, 65536.0);
            double cumulative = 0, start = 0;
            for (const auto& sample : layer.samples) {
                cumulative += sample.value / largest;
                const double end = turn * (cumulative / total);
                const auto midline = direction((start + end) / 2);
                const auto center = origin + midline * sample.outset;
                const auto index = colors.try_emplace(sample.category, colors.size()).first->second;
                inherited.color = palette[index % palette.size()];
                const auto selector = layer.name.empty() ? sample.category : layer.name;
                auto style = detail::resolveStyle(series, "pie", inherited, *stylesheet, false, false, false,
                                                  true, layer.instance.scope, selector);
                if (!style.hasBackground()) style.background = style.color;
                const Vec extent{outer, outer};
                const auto fill = backgroundPaint(style, {center - extent, center + extent});
                mesh.opacity = parentOpacity * std::clamp(style.opacity.value_or(1), 0.0f, 1.0f);
                const int segments = static_cast<int>(std::ceil(fullSegments * ((end - start) / turn)));
                auto previous = direction(start);
                for (int i = 1; i <= segments; ++i) {
                    const auto next = direction(std::lerp(start, end, double(i) / segments));
                    mesh.solidTriangle(center + previous * inner, center + previous * outer, center + next * outer, fill, clip);
                    if (inner > 0)
                        mesh.solidTriangle(center + previous * inner, center + next * outer, center + next * inner, fill, clip);
                    previous = next;
                }
                if (hovered) {
                    const auto delta = pointer - center;
                    const auto distance = std::hypot(delta.x, delta.y);
                    auto angle = std::atan2(double(delta.x), -double(delta.y));
                    if (angle < 0) angle += turn;
                    if (distance >= inner && distance <= outer && angle >= start && angle < end)
                        tooltip = {&layer, &sample, pointer, 0};
                }
                start = end;
            }
        }
        mesh.opacity = parentOpacity;
        if (tooltip.layer) paintPlotTooltip(tooltip, tooltip.layer->data.rows[tooltip.sample->row], box, clip, inherited);
    }

    void paint(const Plot& plot, Box box, const Style& style) {
        auto clip = state.clip.intersect(box);
        if (clip.empty())
            return;
        hit(box);
        if (!buildMesh)
            return;
        paintRectangle(box, radiusInBox(style.cornerRadius.value_or(0), box), style);

        PlotData data{evaluate(current->scope, plot.dataBinding, plot.source, [](const auto& value) {
            return value ? value.elements() : std::vector<PropertyValue>{};
        }), {}};
        const auto content = collectPlot(plot, data, *current, *stylesheet);
        const bool hovered = interactive && clip.contains(pointer) &&
                             std::ranges::find(hover, current->id) != hover.end();
        if (content.pie) {
            paintPie(content, box, clip, style, hovered);
            return;
        }
        struct AxisCopy { PlotAxisStyle style; PlotAxisLayout layout; };
        struct AxisGroup {
            std::vector<AxisCopy> copies;
            bool visible = false;
            Vec largestTick{};
            float titleHeight = 0, firstHalf = 0, lastHalf = 0;
        };
        auto axes = [&](std::size_t dimension, float length) {
            AxisGroup group;
            auto declarations = content.axes[dimension];
            if (declarations.empty()) declarations.push_back(nullptr);
            std::vector<PlotAxisStyle> styles;
            float fontSize = 0;
            for (const auto* declaration : declarations) {
                auto& axis = styles.emplace_back(plotAxisStyle(declaration, style, dimension ? "Y" : "X"));
                fontSize = std::max(fontSize, axis.fontSize);
            }
            const auto spacing = dimension ? std::max(32.0f, fontSize * 2.5f) : std::max(52.0f, fontSize * 3.5f);
            const auto scale = content.categoryAxis == dimension ? PlotScale(content.categories, dimension == 1)
                : PlotScale(content.domain[dimension], static_cast<int>(std::clamp(length / spacing, 2.0f, 8.0f)));
            for (std::size_t i = 0; i < declarations.size(); ++i) {
                auto& axis = styles[i];
                auto layout = layoutPlotAxis(scale, axis, declarations[i]);
                group.visible |= axis.visible;
                group.largestTick.x = std::max(group.largestTick.x, layout.largestTick.x);
                group.largestTick.y = std::max(group.largestTick.y, layout.largestTick.y);
                group.titleHeight = std::max(group.titleHeight, layout.title.size.y);
                if (!layout.ticks.empty()) {
                    group.firstHalf = std::max(group.firstHalf, layout.ticks.front().size.x / 2);
                    group.lastHalf = std::max(group.lastHalf, layout.ticks.back().size.x / 2);
                }
                group.copies.push_back({std::move(axis), std::move(layout)});
            }
            return group;
        };
        const auto size = box.end - box.start;
        const auto y = axes(1, size.y);
        const auto x = axes(0, size.x - y.largestTick.x);
        const auto yHalf = y.largestTick.y / 2;
        const auto yGutter = y.visible ? tickLength + (y.largestTick.x > 0 ? y.largestTick.x + labelGap : 0) : 0;
        const auto xLabelOffset = std::max(tickLength, yHalf) + labelGap;
        const auto xTitleOffset = xLabelOffset + (x.largestTick.y > 0 ? x.largestTick.y + labelGap : 0);
        const auto bottomInset = x.titleHeight > 0 ? xTitleOffset + x.titleHeight
            : x.largestTick.y > 0 ? xLabelOffset + x.largestTick.y
            : std::max(yHalf, x.visible ? tickLength : 0.0f);
        const Box graph{{box.start.x + plotPadding + std::max(yGutter, x.firstHalf),
                         box.start.y + plotPadding + yHalf + (y.titleHeight > 0 ? y.titleHeight + labelGap : 0)},
                        {box.end.x - plotPadding - x.lastHalf, box.end.y - plotPadding - bottomInset}};
        if (graph.empty())
            return;

        auto graphClip = clip.intersect(graph);
        for (const auto& axis : x.copies) paintPlotAxis(box, graph, clip, axis.layout, axis.style, xLabelOffset, xTitleOffset, false);
        for (const auto& axis : y.copies) paintPlotAxis(box, graph, clip, axis.layout, axis.style, 0, 0, true);
        if (graphClip.empty())
            return;

        PlotTooltip tooltip;
        const auto measure = content.categoryAxis == 1 ? 0u : 1u;
        const auto span = measure == 0 ? graph.end.y - graph.start.y : graph.end.x - graph.start.x;
        const auto laneWidth = content.lanes && !content.categories.empty()
            ? 0.8f * span / content.categories.size() / content.lanes : 0.0f;
        for (const auto& layer : content.layers)
            paintPlotSeries(layer, style, {x.copies.front().layout.scale, y.copies.front().layout.scale, graph, graphClip, clip, measure, laneWidth, content.lanes},
                            hovered, tooltip);
        if (tooltip.layer)
            paintPlotTooltip(tooltip, tooltip.layer->data.rows[tooltip.sample->row], box, clip, style);
    }

    void paintPlotAxis(Box plot, Box graph, Box clip, const PlotAxisLayout& layout, const PlotAxisStyle& axis,
                       float xLabelOffset, float xTitleOffset, bool vertical) {
        if (!axis.visible)
            return;
        auto style = axis.style;
        const auto [left, top] = graph.start;
        const auto [right, bottom] = graph.end;
        const auto width = style.strokeWidth.value_or(1);
        const auto opacity = std::clamp(style.opacity.value_or(1), 0.0f, 1.0f);
        auto foreground = style.color.value_or(Color{0.15f, 0.20f, 0.27f, 1});
        auto ink = style.hasBackground() ? backgroundPaint(style, plot) : Paint(foreground);
        ink.first[3] *= opacity;
        ink.last[3] *= opacity;
        foreground[3] *= opacity;
        style.color = foreground;
        auto grid = ink;
        grid.first[3] *= 0.18f;
        grid.last[3] *= 0.18f;
        style.fontSize = axis.fontSize;
        style.textAlign = TextAlign::center;
        auto paintLabel = [&](const PlotLabel& label, Vec center) {
            const auto half = label.size * 0.5f;
            paintText(label.text, style, {center - half, center + half}, clip);
        };

        const auto length = vertical ? bottom - top : right - left;
        auto halfExtent = [&](const PlotLabel& label) { return (vertical ? label.size.y : label.size.x) / 2; };
        const auto lastStart = layout.ticks.empty() ? length
            : length * layout.scale.ticks.back().position - halfExtent(layout.ticks.back());
        float occupied = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < layout.scale.ticks.size(); ++i) {
            const auto fraction = layout.scale.ticks[i].position;
            const auto x = std::lerp(left, right, fraction), y = std::lerp(bottom, top, fraction);
            if (vertical) {
                mesh.stroke({{left, y}, {right, y}}, grid, width, clip);
                mesh.stroke({{left - tickLength, y}, {left, y}}, ink, width, clip);
            } else {
                mesh.stroke({{x, top}, {x, bottom}}, grid, width, clip);
                mesh.stroke({{x, bottom}, {x, bottom + tickLength}}, ink, width, clip);
            }
            if (layout.ticks.empty()) continue;
            const auto& label = layout.ticks[i];
            if (label.text.empty()) continue;
            const auto along = length * fraction;
            const auto half = halfExtent(label);
            if (along - half < occupied || (i + 1 < layout.ticks.size() && along + half + labelGap > lastStart))
                continue;
            if (!vertical && (x - half < plot.start.x || x + half > plot.end.x))
                continue;
            paintLabel(label, vertical ? Vec{left - tickLength - labelGap - label.size.x / 2, y}
                                       : Vec{x, bottom + xLabelOffset + layout.largestTick.y / 2});
            occupied = along + half + labelGap;
        }

        if (vertical)
            mesh.stroke({{left, top}, {left, bottom}}, ink, width, clip);
        else
            mesh.stroke({{left, bottom}, {right, bottom}}, ink, width, clip);
        const auto& title = layout.title;
        const auto minX = plot.start.x + plotPadding + title.size.x / 2;
        const auto maxX = plot.end.x - plotPadding - title.size.x / 2;
        if (!title.text.empty() && minX <= maxX) {
            const auto desired = vertical ? left + title.size.x / 2 : (left + right) / 2;
            const auto centerY = vertical ? top - layout.largestTick.y / 2 - labelGap - title.size.y / 2
                                          : bottom + xTitleOffset + title.size.y / 2;
            paintLabel(title, {std::clamp(desired, minX, maxX), centerY});
        }
    }

    struct PlotGeometry {
        const PlotScale& x;
        const PlotScale& y;
        Box graph, clip, markerClip;
        std::size_t measure;
        float laneWidth;
        std::size_t lanes;

        Vec point(std::array<double, 2> value) const {
            return {std::lerp(graph.start.x, graph.end.x, x.position(value[0])),
                    std::lerp(graph.end.y, graph.start.y, y.position(value[1]))};
        }

        Vec baseline(Vec reference, double value) const {
            if (measure == 0)
                reference.x = std::lerp(graph.start.x, graph.end.x, x.position(value));
            else
                reference.y = std::lerp(graph.end.y, graph.start.y, y.position(value));
            return reference;
        }
    };

    void paintPlotSeries(const PlotLayer& layer, Style inherited, const PlotGeometry& geometry,
                         bool hovered, PlotTooltip& tooltip) {
        using Kind = PlotSeries::Kind;
        const auto& series = *layer.source;
        const auto kind = series.kind;
        inherited.color = palette[layer.paletteIndex % palette.size()];
        const auto tag = seriesTag(kind);
        auto resolve = [&](bool negative) {
            auto style = detail::resolveStyle(series, tag, inherited, *stylesheet, false, false, false, true,
                                              layer.instance.scope, layer.name, negative);
            if (!style.hasBackground()) {
                if (kind != Kind::area) style.background = style.color;
                else {
                    auto color = *style.color;
                    color[3] *= 0.22f;
                    style.background = color;
                }
            }
            return style;
        };
        const std::array styles{resolve(false), resolve(true)};
        const std::array fills{backgroundPaint(styles[0], geometry.graph), backgroundPaint(styles[1], geometry.graph)};
        const auto parentOpacity = mesh.opacity;
        auto opacity = [&](const Style& style) {
            mesh.opacity = parentOpacity * std::clamp(style.opacity.value_or(1), 0.0f, 1.0f);
        };
        auto hover = [&](const PlotSample& sample, Vec point, float distance, float radius) {
            if (hovered && distance <= radius * radius && distance <= tooltip.distance &&
                (!series.label.empty() || !layer.name.empty() || detail::isBar(kind)))
                tooltip = {&layer, &sample, point, distance};
        };

        if (kind == Kind::area && !series.stack.empty()) {
            auto pointAt = [&](double position, double value) {
                return geometry.point(geometry.measure == 0 ? std::array{value, position} : std::array{position, value});
            };
            for (const auto& band : layer.areaBands) {
                const auto& fill = fills[band.negative];
                if (!fill.visible()) continue;
                opacity(styles[band.negative]);
                const auto topA = pointAt(band.start, band.top[0]), topB = pointAt(band.end, band.top[1]);
                const auto baseA = pointAt(band.start, band.base[0]), baseB = pointAt(band.end, band.base[1]);
                mesh.solidTriangle(topA, baseA, baseB, fill, geometry.clip);
                mesh.solidTriangle(topA, baseB, topB, fill, geometry.clip);
            }
            if (hovered) {
                for (const auto& sample : layer.samples) {
                    if (!sample.valid()) continue;
                    const auto position = sample.coordinate[1 - geometry.measure];
                    auto band = std::ranges::lower_bound(layer.areaBands, position, {}, &detail::PlotAreaBand::end);
                    if (band != layer.areaBands.end() && band->end == position && band->negative != sample.negative)
                        ++band;
                    if (band == layer.areaBands.end() || band->start > position) continue;
                    const auto value = std::lerp(band->top[0], band->top[1], detail::plotFraction(band->start, band->end, position));
                    const auto point = pointAt(position, value);
                    hover(sample, point, dot(pointer - point, pointer - point), 6);
                }
            }
            mesh.opacity = parentOpacity;
            return;
        }

        std::vector<Vec> run;
        const PlotSample* previous = nullptr;
        Vec last{};
        auto finish = [&] {
            if (kind == Kind::line && previous) {
                const auto& style = styles[previous->negative];
                opacity(style);
                mesh.stroke(run, fills[previous->negative], style.strokeWidth.value_or(2), geometry.clip);
            }
            run.clear();
        };
        auto area = [&](Vec a, Vec b, bool negative) {
            if (kind != Kind::area || !fills[negative].visible()) return;
            opacity(styles[negative]);
            const auto baseA = geometry.baseline(a, 0), baseB = geometry.baseline(b, 0);
            mesh.solidTriangle(a, baseA, baseB, fills[negative], geometry.clip);
            mesh.solidTriangle(a, baseB, b, fills[negative], geometry.clip);
        };

        for (const auto& sample : layer.samples) {
            if (!sample.valid()) {
                finish();
                previous = nullptr;
                continue;
            }
            const auto point = geometry.point(sample.coordinate);
            const auto& style = styles[sample.negative];
            if (detail::isBar(kind)) {
                opacity(style);
                const auto offset = (layer.lane + 0.5f - geometry.lanes * 0.5f) * geometry.laneWidth;
                const auto half = geometry.laneWidth * 0.46f;
                const auto base = geometry.baseline(point, sample.baseline);
                const Box bar = geometry.measure == 0
                    ? Box{{std::min(base.x, point.x), point.y + offset - half},
                          {std::max(base.x, point.x), point.y + offset + half}}
                    : Box{{point.x + offset - half, std::min(base.y, point.y)},
                          {point.x + offset + half, std::max(base.y, point.y)}};
                if (!bar.empty()) {
                    const auto previousClip = std::exchange(state.clip, geometry.clip);
                    paintRectangle(bar, radiusInBox(style.cornerRadius.value_or(0), bar), style);
                    state.clip = previousClip;
                    if (bar.intersect(geometry.clip).contains(pointer))
                        hover(sample, (bar.start + bar.end) * 0.5f, 0, 0);
                }
            } else if (kind == Kind::scatter) {
                opacity(style);
                const auto radius = style.strokeWidth.value_or(3);
                if (radius <= 0 || mesh.opacity <= 0) continue;
                const Vec extent{radius, radius};
                const auto fill = backgroundPaint(style, {point - extent, point + extent});
                if (!fill.visible()) continue;
                const Vec padded = extent + Vec{1 / transform.scale.x, 1 / transform.scale.y};
                mesh.quad({point - padded, point + padded}, {{-padded.x, -padded.y}, padded},
                          fill, geometry.markerClip, Shape::rectangle, {}, {radius, radius, radius, 0});
                hover(sample, point, dot(pointer - point, pointer - point), radius + 4);
            } else {
                if (previous && previous->negative != sample.negative) {
                    const auto magnitude = std::max(std::abs(previous->value), std::abs(sample.value));
                    const auto from = std::abs(previous->value) / magnitude;
                    const auto to = std::abs(sample.value) / magnitude;
                    const auto crossing = geometry.baseline(last + (point - last) * static_cast<float>(from / (from + to)), 0);
                    area(last, crossing, previous->negative);
                    if (kind == Kind::line) run.push_back(crossing);
                    finish();
                    if (kind == Kind::line) run.push_back(crossing);
                    area(crossing, point, sample.negative);
                } else if (previous) {
                    area(last, point, sample.negative);
                }
                if (kind == Kind::line && (run.empty() || run.back() != point)) run.push_back(point);
                hover(sample, point, dot(pointer - point, pointer - point), 6);
                last = point;
                previous = &sample;
            }
        }
        finish();
        mesh.opacity = parentOpacity;
    }

    void paintPlotTooltip(const PlotTooltip& tooltip, const PropertyValue& row, Box box, Box clip, Style style) {
        const auto& series = *tooltip.layer->source;
        std::string label(tooltip.layer->name);
        if (!label.empty()) label += ": ";
        if (!series.label.empty()) {
            label += interpolateText(series.label, row, series.source);
        } else {
            if (!tooltip.sample->category.empty()) {
                label += tooltip.sample->category;
                label += " ";
            }
            char value[64];
            auto converted = std::to_chars(value, value + sizeof(value), tooltip.sample->value);
            label.append(value, converted.ptr);
        }
        const auto text = singleLine(label);
        if (text.empty())
            return;
        style.fontSize = std::max(10.0f, style.fontSize.value_or(12));
        style.textAlign = TextAlign::left;
        style.color = Color{1, 1, 1, 1};
        const auto width = std::min(box.end.x - box.start.x, text.size() * *style.fontSize * 0.68f + 12);
        const auto height = *style.fontSize + 8;
        if (box.end.y - box.start.y < height)
            return;
        const auto left = std::clamp(tooltip.point.x + 8, box.start.x, box.end.x - width);
        const auto above = tooltip.point.y - height - 8;
        const auto top = above >= box.start.y ? above : std::min(tooltip.point.y + 8, box.end.y - height);
        mesh.quad({{left, top}, {left + width, top + height}}, {}, Paint(Color{0.09f, 0.12f, 0.18f, 0.96f}), clip, Shape::solid);
        const Box labelBox{{left + 6, top}, {left + width - 6, top + height}};
        paintText(text, style, labelBox, clip.intersect(labelBox));
    }

    struct State {
        Box bounds, clip;
        Style style;
        std::size_t parent;
    };
    const Fonts& fonts;
    ImageCache& images;
    const NodeInstance* current;
    const Transform& transform;
    const HoverPath& hover;
    Vec pointer;
    std::uint64_t pressed;
    TextEditor& editor;
    ControlValues& controls;
    bool writable;
    bool sliderWritable;
    bool checkboxWritable;
    bool buildMesh;
    const Transitions& previous;
    VisibilityTransition::Time now;
    bool interactive = true;
    bool pointerEvents = true;
    const std::vector<StyleRule>* stylesheet;
    State state{};

    std::optional<Appearance> appearance(const Style& style, bool visible) {
        const Appearance target{std::clamp(style.opacity.value_or(1), 0.0f, 1.0f),
                                style.translation.value_or(std::array<float, 2>{})};
        const auto duration = std::max(0.0f, style.transitionDuration.value_or(0));
        auto found = previous.find(current->id);
        auto transition = found == previous.end() ? VisibilityTransition{visible, target, target} : found->second;
        transition.retarget(visible, target, duration, now);
        transitions.insert_or_assign(current->id, transition);
        if (transition.painting(now))
            return transition.sample(now);
        return {};
    }

    template <typename T>
    void element(const T& node, std::string_view tag) {
        const bool visible = isVisible(node, current->scope, *stylesheet, tag);
        detail::ControlState control;
        if constexpr (std::same_as<T, Button>)
            control.disabled = boundBoolean(node.disabled, current->scope, node.source) || (node.format != Emphasis::none && !writable);
        if constexpr (std::same_as<T, Checkbox>) {
            control.checked = checkedValue(current->scope, node, controls, current->id);
            control.disabled = boundBoolean(node.disabled, current->scope, node.source) || !canCheck(node, checkboxWritable);
        }
        auto style = styleFor(node, tag, visible, control);
        auto value = appearance(style, visible);
        if (!value)
            return;
        auto box = bounds(*current, state.bounds);
        if (box.start.x > box.end.x || box.start.y > box.end.y)
            return;
        const auto [x, y] = value->translation;
        const Vec offset{x, y};
        const auto parentOpacity = std::exchange(mesh.opacity, mesh.opacity * value->opacity);
        const auto parentInteractive = std::exchange(interactive, interactive && visible);
        const bool parentPointerEvents = std::exchange(pointerEvents, style.pointerEvents.value_or(true));
        const Box area{box.start + offset, box.end + offset};
        if constexpr (std::same_as<T, Button> || std::same_as<T, Checkbox>)
            paint(node, area, std::move(style), control);
        else
            paint(node, area, std::move(style));
        pointerEvents = parentPointerEvents;
        interactive = parentInteractive;
        mesh.opacity = parentOpacity;
    }

    struct TextPaintSpan {
        std::size_t start, end;
        Paint paint;
    };

    static float textOffsetX(const Style& style, float spare) {
        if (style.textAlign == TextAlign::right) return spare;
        if (style.textAlign == TextAlign::center) return spare * 0.5f;
        return 0;
    }

    void paintText(std::u32string_view content, const Style& style, Box box, Box clip, Hit* field = nullptr,
                   Emphasis emphasis = Emphasis::none) {
        const auto size = style.fontSize.value_or(12);
        if (size <= 0 || clip.empty())
            return;
        const auto spacing = style.letterSpacing.value_or(0);
        const auto chain = fonts.resolve(style.fontFamilies);
        std::vector<SelectedGlyph> glyphs;
        auto* columns = field && writable ? &field->caretColumns : nullptr;
        if (columns) field->clusters.reset(content);
        const auto width = layoutGlyphs(content, chain, size, spacing, glyphs, columns);
        float cursor = box.start.x;
        const float available = box.end.x - box.start.x;
        const float caretWidth = std::min(available, 1 / transform.scale.x);
        if (!field || width <= available) cursor += textOffsetX(style, available - width);
        const bool focused = columns && field->id == editor.field;
        if (focused) {
            field->alignEditor(editor, content.size());
            const float visibleWidth = available - caretWidth;
            const float caret = (*columns)[editor.caret];
            editor.scroll = std::clamp(std::clamp(editor.scroll, caret - visibleWidth, caret),
                                       0.0f, std::max(0.0f, width - visibleWidth));
            cursor -= editor.scroll;
        }
        if (columns)
            for (auto& column : *columns)
                column += cursor;
        if (!buildMesh)
            return;

        const auto& primary = *chain.front()->data;
        const float baseline = (box.start.y + box.end.y - size * (primary.ascender + primary.descender)) * 0.5f;
        const Paint paint(style.color.value_or(Color{0, 0, 0, 1}));
        const float top = baseline + size * primary.ascender;
        const float bottom = baseline + size * primary.descender;
        if (focused) {
            const auto [first, last] = editor.selection();
            if (first != last) {
                auto [left, right] = std::minmax((*columns)[first], (*columns)[last]);
                mesh.quad({{left, top}, {right, bottom}}, {}, Paint(Color{0.19f, 0.48f, 0.94f, 0.48f}),
                          clip, Shape::solid);
            }
        }
        for (const auto& selected : glyphs) {
            paintGlyph(selected, chain[selected.fontIndex], {cursor, baseline}, size, paint, clip,
                       {emphasis == Emphasis::bold, emphasis == Emphasis::italic});
        }
        if (focused && editor.caretVisible(now)) {
            const auto x = std::clamp((*columns)[editor.caret], box.start.x, box.end.x - caretWidth);
            mesh.quad({{x, top}, {x + caretWidth, bottom}}, {}, paint, clip, Shape::solid);
        }
    }

    void paintGlyph(const SelectedGlyph& selected, const FontPtr& font, Vec origin, float size,
                    const Paint& paint, Box clip, detail::MarkdownStyle style) {
        const auto& glyph = *selected.glyph;
        if (glyph.plane.empty()) return;
        origin.x += selected.x;
        const Color parameters{style.bold ? 0.10f : 0.0f, style.italic ? 0.20f : 0.0f, origin.y, 0};
        mesh.quad({origin + glyph.plane.start * size, origin + glyph.plane.end * size},
                  glyph.uv, paint, clip, Shape::glyph, {}, parameters, font == fonts.defaultFont ? FontPtr{} : font);
    }

    void paintRectangle(Box box, float radius, const Style& style) {
        auto half = (box.end - box.start) * 0.5f;
        auto center = box.start + half;
        const Vec pad{1 / transform.scale.x, 1 / transform.scale.y};
        const Box antialiased{box.start - pad, box.end + pad};
        auto border = style.border.value_or(Border{});
        // The radius sign selects the corner shape for the fill, border and shadow passes.
        const Color parameters{half.x, half.y, style.cornerShape == CornerShape::bevel ? -radius : radius, border.width};

        auto draw = [&](Box area, const Paint& paint, Shape shape, Color edge = {}) {
            if (!area.intersect(state.clip).empty())
                mesh.quad(area, {area.start - center, area.end - center}, paint,
                          state.clip, shape, edge, parameters);
        };
        auto drawShadows = [&](bool inset) {
            if (!style.boxShadows)
                return;
            for (const auto& shadow : std::views::reverse(*style.boxShadows)) {
                if (shadow.inset != inset || shadow.color[3] <= 0)
                    continue;
                const auto [x, y] = shadow.offset;
                const float blur = std::max(0.0f, shadow.blur);
                Paint paint(shadow.color, shadow.color, {x, y, blur, shadow.spread});
                if (inset) {
                    draw(antialiased, paint, Shape::insetShadow);
                } else if (half.x + shadow.spread > 0 && half.y + shadow.spread > 0) {
                    const Vec shift{x, y};
                    const float extent = shadow.spread + blur * 1.25f;
                    const auto padding = pad + Vec{extent, extent};
                    draw({box.start + shift - padding, box.end + shift + padding}, paint, Shape::outerShadow);
                }
            }
        };
        drawShadows(false);
        const auto fill = backgroundPaint(style, box);
        if (fill.visible() || border.width > 0)
            draw(antialiased, fill, Shape::rectangle, linear(border.color));
        drawShadows(true);
    }

    void visitChild(const NodeInstance& child) {
        const auto previous = std::exchange(current, &child);
        child.node.accept(*this);
        current = previous;
    }

    void children() {
        if (!state.clip.empty())
            for (const auto& child : current->children())
                visitChild(child);
    }

    static Box bounds(const NodeInstance& instance, Box parent) {
        const Node& node = instance.node;
        const auto [x, y] = node.position ? resolveCoordinates(*node.position, instance.scope, node.source) : Vec{};
        const auto size = node.size ? std::optional{resolveCoordinates(*node.size, instance.scope, node.source)} : std::nullopt;
        const auto [start, end] = parent;
        const auto [left, right] = detail::layoutSpan(start.x, end.x, x, size ? std::optional{size->x} : std::nullopt);
        const auto [top, bottom] = detail::layoutSpan(start.y, end.y, y, size ? std::optional{size->y} : std::nullopt);
        return {{left, top}, {right, bottom}};
    }

    bool hovered() const {
        return std::ranges::find(hover, current->id) != hover.end();
    }

    Style styleFor(const Node& node, std::string_view tag, bool visible, detail::ControlState control = {}) const {
        const bool enabled = interactive && visible;
        return detail::resolveStyle(node, tag, state.style, *stylesheet, enabled && hovered(),
                                    enabled && current->id == pressed && !control.disabled,
                                    enabled && current->id == editor.field && !control.disabled,
                                    visible, current->scope, {}, false, control);
    }

    std::size_t hit(Box bounds, float radius = 0, std::optional<CornerShape> cornerShape = {}) {
        if (!interactive)
            return noParent;
        hits.push_back({current->id, state.parent, bounds, state.clip, radius, cornerShape.value_or(CornerShape::round), pointerEvents});
        return hits.size() - 1;
    }
};

} // namespace

void Canvas::addFont(std::string_view family, const std::filesystem::path& atlasImage,
                     const std::filesystem::path& atlasMetrics) {
    auto key = familyKey(family);
    if (key.empty())
        throw std::invalid_argument("Canvas font family must have a name");
    fonts.insert_or_assign(std::move(key), loadFont(atlasImage, atlasMetrics));
}

void Canvas::addFont(std::string_view family, std::istream& atlasImage, std::istream& atlasMetrics) {
    auto key = familyKey(family);
    if (key.empty())
        throw std::invalid_argument("Canvas font family must have a name");
    fonts.insert_or_assign(std::move(key), loadFont(atlasImage, atlasMetrics));
}

struct CanvasRenderer::Impl {
    struct Subpasses {
        Subpass& scene;
        Subpass& layer;
        Subpass& output;
    };
    struct Slot {
        std::unique_ptr<ResourceGroup> resources;
        Buffer* vertices = nullptr;
    };
    struct GeometryPush {
        Vec scale, offset, unitRange;
    };
    struct CompositePush {
        float opacity;
        int samples;
    };

    const Canvas& canvas;
    detail::CanvasInstances instances;

    const Node* visibleNode(std::uint64_t id) const {
        const auto* instance = instances.find(id);
        for (auto* item = instance; item; item = item->parent)
            if (!isVisible(item->node, item->scope, instances.canvas().stylesheet)) return nullptr;
        return instance ? &instance->node : nullptr;
    }

    std::unique_ptr<ResourceGroup> resources;
    Fonts fonts;
    ImageCache images{*resources};
    Window* window;
    Subpass* sceneSubpass;
    int samples;
    std::vector<Slot> slots;
    Pipeline *layerPipeline, *compositePipeline;
    DescriptorSet* compositeSet;
    GeometryPush geometry{};
    std::vector<Hit> hits;
    Mesh mesh;
    Transitions transitions;
    float canvasOpacity = 1;
    std::uint64_t captured = 0;
    std::uint64_t lastInput = 0;
    TextEditor editor, lastTextArea;
    ControlValues controls;
    float sliderGrab = 0;
    std::optional<float> dragPosition;
    std::optional<float> lastSliderMove;
    struct ScrollDrag { std::size_t axis; float grab; };
    std::optional<ScrollDrag> scrollDrag;
    bool inputLayoutChanged = false;
    bool haveLayout = false;
    bool needsFreshInputLayout = false;

    static Subpasses makeSubpasses(ResourceGroup& group, int multisampleLevel) {
        auto* pass = group.addRenderPass(multisampleLevel);
        return {*pass->addSubpass(), *pass->addSubpass(), *pass->addSubpass()};
    }

    static Subpasses makeSubpasses(ResourceGroup&, Subpass* scene) {
        auto* pass = scene->renderPass();
        if (pass->finalized())
            throw std::invalid_argument("create CanvasRenderer before drawing or finalizing the render graph's pass");
        if (pass->getSubpass(-1) != scene)
            throw std::invalid_argument("the render graph's last scene subpass must end the pass before adding Canvas");
        return {*scene, *pass->addSubpass(), *pass->addSubpass()};
    }

    static Subpasses makeSubpasses(ResourceGroup&, Subpasses subpasses) { return subpasses; }

    template <typename Target>
    Impl(const Canvas& canvas, ResourceGroup& owner, Target target,
         const std::shared_ptr<const FontData>& defaultData = {})
        : canvas(canvas), resources(owner.addResourceGroup()), fonts(*resources, defaultData),
          window(owner.window()), slots(owner.ownerDevice()->frameSlotCount()) {
        auto [scene, layer, output] = makeSubpasses(*resources, target);
        sceneSubpass = &scene;
        auto* pass = scene.renderPass();
        samples = pass->sampleCount();
        if (pass != layer.renderPass() || pass != output.renderPass() ||
            scene.index() + 1 != layer.index() || layer.index() + 1 != output.index())
            throw std::invalid_argument("Canvas needs consecutive scene, layer and composite subpasses");
        if (pass->finalized())
            throw std::invalid_argument("Canvas subpasses must be attached before render pass finalization");

        auto builder = resources->addPipeline();
        builder->vertexShader(Shader(canvas_vert_spv_data, canvas_vert_spv_size));
        builder->fragmentShader(Shader(canvas_frag_spv_data, canvas_frag_spv_size));
        builder->addDescriptorSet(fonts.defaultFont->descriptor);
        builder->addPushConstants<GeometryPush>();
        builder->addVertexBinding(sizeof(Vertex), {
            {0, offsetof(Vertex, position), 2, DType::float32},
            {1, offsetof(Vertex, uv), 2, DType::float32},
            {2, offsetof(Vertex, color), 4, DType::float32},
            {3, offsetof(Vertex, border), 4, DType::float32},
            {4, offsetof(Vertex, parameters), 4, DType::float32},
            {5, offsetof(Vertex, clip), 4, DType::float32},
            {6, offsetof(Vertex, shape), 1, DType::float32},
            {7, offsetof(Vertex, endColor), 4, DType::float32},
            {8, offsetof(Vertex, effect), 4, DType::float32}});
        builder->depthTest(false);
        builder->backfaceCull(false);
        builder->colorBlend(BlendOp::add, BlendFactor::one, BlendFactor::oneMinusSourceAlpha,
                            BlendOp::add, BlendFactor::one, BlendFactor::oneMinusSourceAlpha);
        layerPipeline = builder->attach(&layer);

        auto descriptors = resources->addDescriptorSet();
        descriptors->addInputAttachment(colorAttachment, 0);
        descriptors->addInputAttachment(colorAttachment, 1);
        compositeSet = descriptors->create();
        builder = resources->addPipeline();
        builder->vertexShader(Shader(canvas_composite_vert_spv_data, canvas_composite_vert_spv_size));
        builder->fragmentShader(samples > 1
            ? Shader(canvas_composite_msaa_frag_spv_data, canvas_composite_msaa_frag_spv_size)
            : Shader(canvas_composite_frag_spv_data, canvas_composite_frag_spv_size));
        builder->addDescriptorSet(compositeSet);
        builder->addPushConstants<CompositePush>();
        builder->depthTest(false);
        builder->backfaceCull(false);
        compositePipeline = builder->attach(&output);

        layer.clearColor({0, 0, 0, 0});
        output.waitFor(&scene);
        output.waitFor(&layer);
    }

    void syncFonts() {
        for (const auto& [name, data] : canvas.fonts) {
            auto found = fonts.named.find(name);
            if (found == fonts.named.end() || found->second->data != data)
                fonts.named.insert_or_assign(name, std::make_shared<const Font>(*resources, data));
        }
    }

    void focus(const Hit& hit, std::size_t caret) {
        if (editor.field != hit.id) {
            const auto previous = std::ranges::find(hits, editor.field, &Hit::id);
            if (previous != hits.end() && !previous->rows.empty()) lastTextArea = editor;
            editor = TextEditor{.field = hit.id};
        }
        editor.move(caret);
    }

    void clearClippedFocus(bool writable) {
        if (editor.field && std::ranges::none_of(hits, [&](const Hit& hit) {
                return hit.id == editor.field && hit.canFocus(writable);
            }))
            editor = {};
    }

    void moveSlider(const Slider& slider, float value, const NodeInstance& instance,
                    const InputBindings& bindings, bool dragging = false) {
        const auto previous = dragging && lastSliderMove
            ? *lastSliderMove : sliderValue(instance.scope, slider, controls, instance.id);
        if (value == previous) return;
        const auto id = instance.id;
        const auto source = slider.source;
        const auto setting = slider.value;
        const auto name = slider.onChange;
        ValueHandler callback;
        if (!name.empty()) {
            if (bindings.change) callback = bindings.change(instance.prefix + name);
            if (!callback && !instance.prefix.empty()) callback = instance.scope.valueHandler(name);
            if (!callback) fail(source, "missing move event handler '" + name + "'");
        }
        if (const auto* initial = std::get_if<float>(&setting)) {
            controls.sliders.insert_or_assign(id, EditedValue{*initial, value});
        } else if (bindings.number) {
            const auto& path = std::get<std::string>(setting);
            try {
                bindings.number(instance.prefix + path, value);
            } catch (const std::exception& error) {
                fail(source, "writing binding '" + path + "': " + error.what());
            }
        }
        if (dragging) lastSliderMove = value;
        if (bindings.number && std::holds_alternative<std::string>(setting)) inputLayoutChanged = true;
        if (callback) {
            callback(value);
            inputLayoutChanged = true;
        }
    }

    void dragSlider(Vec at, const InputBindings& bindings) {
        const auto hit = std::ranges::find(hits, captured, &Hit::id);
        if (hit == hits.end() || !hit->slider) return;
        const auto* slider = dynamic_cast<const Slider*>(visibleNode(captured));
        const auto& control = *hit->slider;
        const auto position = control.coordinate(at);
        if (slider && canMove(*slider, bool(bindings.number)) && control.range.zero != control.range.one &&
            position != dragPosition) {
            dragPosition = position;
            moveSlider(*slider, control.range.value(position - sliderGrab), *instances.find(captured), bindings, true);
        }
    }

    bool actionEnabled(const Node& node, const PropertyValue& scope, const InputBindings& bindings) const {
        if (const auto* checkbox = dynamic_cast<const Checkbox*>(&node))
            return !boundBoolean(checkbox->disabled, scope, checkbox->source) && canCheck(*checkbox, bool(bindings.boolean));
        if (const auto* button = dynamic_cast<const Button*>(&node))
            return !boundBoolean(button->disabled, scope, button->source) && (button->format == Emphasis::none || bindings.text);
        return false;
    }

    void activate(const Node& node, const NodeInstance& instance, const InputBindings& bindings) {
        const auto* checkbox = dynamic_cast<const Checkbox*>(&node);
        if ((checkbox || dynamic_cast<const Button*>(&node)) && !actionEnabled(node, instance.scope, bindings))
            return;
        const auto source = node.source;
        const auto name = node.onClick.empty() ? std::string{} : instance.prefix + node.onClick;
        const auto clickName = node.onClick;
        if (const auto* button = dynamic_cast<const Button*>(&node); button && button->format != Emphasis::none) {
            for (const auto& target : hits) {
                if (target.rows.empty()) continue;
                const auto* input = dynamic_cast<const TextInput*>(visibleNode(target.id));
                if (!input || input->mode != TextInput::Mode::markdown || instances.find(target.id)->prefix + input->valueBinding != instance.prefix + button->targetBinding)
                    continue;
                auto value = boundText(instances.find(target.id)->scope, *input);
                editor = lastTextArea.field == target.id ? lastTextArea : TextEditor{.field = target.id};
                target.alignEditor(editor, value.size());
                detail::toggleEmphasis(editor, value, button->format);
                writeText(*input, *instances.find(target.id), value, bindings);
                break;
            }
        }
        if (checkbox) {
            const auto value = !checkedValue(instance.scope, *checkbox, controls, instance.id);
            const auto checked = checkbox->checked;
            CheckHandler callback;
            if (!checkbox->onChange.empty()) {
                if (bindings.check) callback = bindings.check(instance.prefix + checkbox->onChange);
                if (!callback && !instance.prefix.empty()) callback = instance.scope.booleanHandler(checkbox->onChange);
                if (!callback) fail(source, "missing checkbox change handler '" + checkbox->onChange + "'");
            }
            if (const auto* initial = std::get_if<bool>(&checked))
                controls.checkboxes.insert_or_assign(instance.id, EditedValue{*initial, value});
            else if (bindings.boolean) {
                const auto& path = std::get<std::string>(checked);
                try {
                    bindings.boolean(instance.prefix + path, value);
                } catch (const std::exception& error) {
                    fail(source, "writing binding '" + path + "': " + error.what());
                }
            }
            inputLayoutChanged = true;
            if (callback) callback(value);
        }
        if (!name.empty()) {
            auto callback = bindings.click ? bindings.click(name) : EventHandler{};
            if (!callback && !instance.prefix.empty()) callback = instance.scope.clickHandler(clickName);
            if (!callback) fail(source, "missing event handler '" + name + "'");
            callback();
            inputLayoutChanged = true;
        }
    }

    Vec scrollTo(const Hit& hit, Vec next) {
        const auto& scroll = *hit.scroll;
        const Vec offset{std::clamp(next.x, 0.0f, scroll.limit.x), std::clamp(next.y, 0.0f, scroll.limit.y)};
        if (offset != scroll.offset) {
            controls.scrollOffsets.insert_or_assign(hit.id, offset);
            inputLayoutChanged = true;
        }
        return offset - scroll.offset;
    }

    void wheel(const ScrollEvent& event, const Transform& transform) {
        constexpr float step = 36;
        Vec delta{static_cast<float>(event.delta.x) * -step, static_cast<float>(event.delta.y) * -step};
        const auto at = transform.fromWindow(event.position);
        auto* hit = findHit(hits, at, [&](const Hit& candidate) {
            return visibleNode(candidate.id) != nullptr;
        });
        for (; hit && delta != Vec{}; hit = parentOf(hits, *hit)) {
            if (hit->scroll && hit->contains(at))
                delta = delta - scrollTo(*hit, hit->scroll->offset + delta);
        }
    }

    bool startScrollDrag(const Hit* target, Vec at) {
        const Hit* owner = nullptr;
        std::size_t axis = 0;
        // Ancestor scrollbars are painted over their descendants.
        for (auto* hit = target; hit; hit = parentOf(hits, *hit)) {
            if (!hit->scroll || !hit->contains(at)) continue;
            for (std::size_t i = 0; i < hit->scroll->bars.size(); ++i) {
                if (hit->scroll->bars[i].track.contains(at)) {
                    owner = hit;
                    axis = i;
                }
            }
        }
        if (!owner) return false;
        focus(*owner, 0);
        captured = owner->id;
        const auto& thumb = owner->scroll->bars[axis].thumb;
        const auto grab = thumb.contains(at) ? at[axis] - thumb.start[axis] : (thumb.end[axis] - thumb.start[axis]) / 2;
        scrollDrag = ScrollDrag{axis, grab};
        dragScroll(at);
        return true;
    }

    void dragScroll(Vec at) {
        const auto hit = std::ranges::find(hits, captured, &Hit::id);
        if (hit == hits.end() || !hit->scroll) return;
        const auto [axis, grab] = *scrollDrag;
        const auto& bar = hit->scroll->bars[axis];
        const auto travel = (bar.track.end[axis] - bar.track.start[axis]) - (bar.thumb.end[axis] - bar.thumb.start[axis]);
        if (travel <= 0) return;
        auto next = hit->scroll->offset;
        const auto fraction = std::clamp((at[axis] - grab - bar.track.start[axis]) / travel, 0.0f, 1.0f);
        next[axis] = fraction * hit->scroll->limit[axis];
        scrollTo(*hit, next);
    }

    void placeTextCaret(const Hit& hit, Vec at, bool extend) {
        const auto row = std::ranges::min_element(hit.rows, {}, [at](const CaretRow& r) {
            return std::abs(at.y - r.centerY);
        });
        const size_t column = row == hit.rows.end() ? hit.clusters.nearest(hit.caretColumns, 0, at.x)
                                                    : hit.clusters.nearest(row->columns, row->start, at.x);
        const bool atEnd = row != hit.rows.end() && column == row->end() && column > row->start;
        const size_t pos = hit.sourceCaret(column, atEnd);
        if (extend && editor.field == hit.id) editor.move(pos, true);
        else focus(hit, pos);
        editor.upstream = atEnd;
    }

    void pointer(PointerEvent event, const Transform& transform,
                 const InputBindings& bindings, const auto& updateHits) {
        using Type = PointerEvent::Type;
        if (event.type == Type::cancel) {
            captured = 0;
            lastSliderMove.reset();
            scrollDrag.reset();
            editor = {};
            return;
        }
        const auto at = transform.fromWindow(event.position);
        if (event.type == Type::move) {
            if (scrollDrag) dragScroll(at);
            else if (const auto hit = std::ranges::find(hits, captured, &Hit::id);
                     hit != hits.end() && hit->hasText() && editor.field == captured) {
                placeTextCaret(*hit, at, true);
                inputLayoutChanged = true;
            } else dragSlider(at, bindings);
            return;
        }
        if (event.type == Type::press) {
            captured = 0;
            sliderGrab = 0;
            dragPosition.reset();
            lastSliderMove.reset();
            scrollDrag.reset();
            const auto* target = transform.visible.contains(at) ? findHit(hits, at, [&](const Hit& hit) {
                return visibleNode(hit.id) != nullptr;
            }) : nullptr;
            if (startScrollDrag(target, at)) return;
            if (target && target->slider) {
                const auto& control = *target->slider;
                focus(*target, 0);
                captured = target->id;
                const auto delta = at - control.thumb;
                if (dot(delta, delta) <= control.radius * control.radius) {
                    sliderGrab = control.coordinate(delta);
                    dragPosition = control.coordinate(at);
                } else {
                    dragSlider(at, bindings);
                }
                return;
            }
            if (bindings.text && target && target->hasText()) {
                placeTextCaret(*target, at, window->keyboardModifiers().shiftPressed());
                captured = target->id;
                inputLayoutChanged = true;
                return;
            }
            if (target && target->action) {
                const auto* node = visibleNode(target->id);
                if (node && actionEnabled(*node, instances.find(target->id)->scope, bindings)) {
                    focus(*target, 0);
                    captured = target->id;
                } else {
                    editor = {};
                }
                return;
            }
            editor = {};
            for (auto* hit = target; hit; hit = parentOf(hits, *hit)) {
                auto* node = visibleNode(hit->id);
                if (dynamic_cast<const Button*>(node) || dynamic_cast<const Checkbox*>(node))
                    return;
                if (hit->scroll && !editor.field) focus(*hit, 0);
                if (node && !node->onClick.empty() && hit->contains(at)) {
                    captured = hit->id;
                    break;
                }
            }
            return;
        }

        if (scrollDrag) {
            dragScroll(at);
            scrollDrag.reset();
            captured = 0;
            return;
        }
        dragSlider(at, bindings);
        updateHits();
        lastSliderMove.reset();
        const auto id = std::exchange(captured, 0);
        if (!transform.visible.contains(at) || !containsHit(hits, id, at))
            return;
        const auto* node = visibleNode(id);
        if (node) activate(*node, *instances.find(id), bindings);
    }

    void tab(bool reverse, const InputBindings& bindings) {
        std::vector<const Hit*> fields;
        for (const auto& hit : hits) {
            if (!hit.canFocus(bool(bindings.text))) continue;
            const auto* node = visibleNode(hit.id);
            if (node && (!hit.action || actionEnabled(*node, instances.find(hit.id)->scope, bindings)))
                fields.push_back(&hit);
        }
        if (fields.empty())
            return;
        auto current = std::ranges::find(fields, editor.field, &Hit::id);
        const auto count = fields.size();
        const std::size_t index = current == fields.end() ? (reverse ? count - 1 : 0)
            : (static_cast<std::size_t>(current - fields.begin()) + (reverse ? count - 1 : 1)) % count;
        const auto& field = *fields[index];
        focus(field, !field.rows.empty() ? field.sourceCaret(field.rows.back().end(), true)
                                        : field.caretColumns.empty() ? 0 : field.caretColumns.size() - 1);
    }

    void moveByRow(Key key, size_t length, bool shortcut, bool extend) {
        const auto hit = std::ranges::find(hits, editor.field, &Hit::id);
        if (hit == hits.end() || hit->rows.empty()) return;
        const auto& rows = hit->rows;
        const auto caret = hit->displayCaret(editor.caret);
        const auto index = caret - size_t(editor.upstream && caret > 0);
        const auto row = std::prev(std::ranges::upper_bound(rows, index, {}, &CaretRow::start));
        if (key == Key::home) editor.move(shortcut ? 0 : hit->sourceCaret(row->start), extend);
        else if (key == Key::end) {
            editor.move(shortcut ? length : hit->sourceCaret(row->end(), row->end() > row->start), extend);
            editor.upstream = !shortcut && row->end() > row->start;
        } else {
            const size_t column = std::clamp(caret, row->start, row->end()) - row->start;
            const float x = editor.preferredX.value_or(row->columns[column]);
            const bool up = key == Key::up || key == Key::pageUp;
            int step = 1;
            if ((key == Key::pageUp || key == Key::pageDown) && rows.size() > 1)
                step = std::max(1, int((hit->clip.end.y - hit->clip.start.y) / (rows[1].centerY - rows[0].centerY)));
            const auto nextIndex = (row - rows.begin()) + (up ? -step : step);
            const auto& next = rows[std::clamp<std::ptrdiff_t>(nextIndex, 0, rows.size() - 1)];
            const auto target = hit->clusters.nearest(next.columns, next.start, x);
            const bool atEnd = target == next.end() && target > next.start;
            editor.move(hit->sourceCaret(target, atEnd), extend);
            editor.upstream = atEnd;
            editor.preferredX = x;
        }
    }

    bool editKey(KeyEvent event, std::u32string& text, const TextInput& input, const Hit& hit) {
        const auto& offsets = hit.markdown;
        const bool extend = event.modifiers.shiftPressed();
        const bool shortcut = detail::shortcutModifier(event.modifiers);
        const bool multiline = input.mode != TextInput::Mode::singleLine;
        const auto [first, last] = editor.selection();
        const size_t caret = hit.displayCaret(editor.caret);
        const size_t length = offsets ? offsets->characters.size() : text.size();
        const auto replace = [&](std::u32string_view value) {
            return offsets ? offsets->replace(editor, text, value) : editor.replace(text, value);
        };
        if (input.mode == TextInput::Mode::markdown && detail::markdownShortcut(editor, text, event))
            return true;
        switch (event.key) {
        case Key::left:
        case Key::right: {
            const bool right = event.key == Key::right;
            size_t target;
            if (!extend && first != last) target = right ? last : first;
            else if (right && caret == length) target = text.size();
            else if (!right && caret == 0) target = 0;
            else {
                const size_t next = right ? hit.clusters.next(caret) : hit.clusters.previous(caret);
                target = hit.sourceCaret(next, right);
            }
            editor.move(target, extend);
            break;
        }
        case Key::home:
        case Key::end:
            if (multiline) moveByRow(event.key, text.size(), shortcut, extend);
            else editor.move(event.key == Key::home ? 0 : text.size(), extend);
            break;
        case Key::backspace:
            if (first == last) {
                if (!caret) return false;
                editor.anchor = hit.sourceCaret(hit.clusters.previous(caret));
            }
            return replace({});
        case Key::deleteKey:
            if (first == last) {
                if (caret >= length) return false;
                editor.anchor = hit.sourceCaret(hit.clusters.next(caret), true);
            }
            return replace({});
        case Key::a:
            if (shortcut) {
                editor.move(0);
                editor.move(text.size(), true);
            }
            break;
        case Key::x:
        case Key::c:
            if (shortcut && first != last) {
                if (offsets)
                    window->setClipboardText(encodeUtf8(offsets->visibleText(text, offsets->display(first), offsets->display(last))));
                else
                    window->setClipboardText(encodeUtf8(std::u32string_view(text).substr(first, last - first)));
                return event.key == Key::x && replace({});
            }
            break;
        case Key::v:
            if (shortcut) {
                const auto pasted = editorText(window->clipboardText(), multiline);
                if (!pasted.empty())
                    return replace(pasted);
            }
            break;
        case Key::enter:
        case Key::keypadEnter:
            if (event.action == KeyAction::repeat) break;
            if (multiline) return replace(U"\n");
            [[fallthrough]];
        case Key::escape: editor = {}; break;
        case Key::up:
        case Key::down:
        case Key::pageUp:
        case Key::pageDown:
            if (multiline) moveByRow(event.key, text.size(), shortcut, extend);
            break;
        default: break;
        }
        return false;
    }

    void edit(const WindowInputEvent::Data& event, const InputBindings& bindings) {
        const auto* key = std::get_if<KeyEvent>(&event);
        if (key && key->action == KeyAction::release) return;
        const bool navigation = key && !key->modifiers.controlPressed() && !key->modifiers.altPressed() &&
                                !key->modifiers.SuperPressed();
        if (key && key->key == Key::tab) {
            if (navigation) tab(key->modifiers.shiftPressed(), bindings);
            return;
        }
        if (!editor.field) return;
        const auto* focused = visibleNode(editor.field);
        if (const auto* slider = dynamic_cast<const Slider*>(focused)) {
            if (!navigation || !canMove(*slider, bool(bindings.number))) return;
            if (key->key == Key::escape) {
                editor = {};
                return;
            }
            const auto current = sliderValue(instances.find(editor.field)->scope, *slider, controls, editor.field);
            float value;
            switch (key->key) {
            case Key::left:
            case Key::down: value = std::max(0.0f, current - 0.01f); break;
            case Key::right:
            case Key::up: value = std::min(1.0f, current + 0.01f); break;
            case Key::home: value = 0; break;
            case Key::end: value = 1; break;
            default: return;
            }
            moveSlider(*slider, value, *instances.find(editor.field), bindings);
            return;
        }
        if (dynamic_cast<const Button*>(focused) || dynamic_cast<const Checkbox*>(focused)) {
            if (!navigation) return;
            if (key->key == Key::escape) editor = {};
            else if (key->action == KeyAction::press &&
                     (key->key == Key::space || key->key == Key::enter || key->key == Key::keypadEnter))
                activate(*focused, *instances.find(editor.field), bindings);
            return;
        }
        if (dynamic_cast<const ScrollPanel*>(focused)) {
            if (!navigation) return;
            if (key->key == Key::escape) {
                editor = {};
                return;
            }
            const auto hit = std::ranges::find(hits, editor.field, &Hit::id);
            if (hit == hits.end() || !hit->scroll) return;
            auto next = hit->scroll->offset;
            constexpr float step = 36;
            const auto page = hit->box.end.y - hit->box.start.y;
            switch (key->key) {
            case Key::left: next.x -= step; break;
            case Key::right: next.x += step; break;
            case Key::up: next.y -= step; break;
            case Key::down: next.y += step; break;
            case Key::pageUp: next.y -= page; break;
            case Key::pageDown: next.y += page; break;
            case Key::home: next = {}; break;
            case Key::end: next = hit->scroll->limit; break;
            default: return;
            }
            scrollTo(*hit, next);
            return;
        }
        const auto* field = dynamic_cast<const TextInput*>(focused);
        if (!field || !bindings.text)
            return;
        auto value = boundText(instances.find(editor.field)->scope, *field);
        const auto* letter = std::get_if<char32_t>(&event);
        const auto hit = std::ranges::find(hits, editor.field, &Hit::id);
        if (hit == hits.end() || !hit->hasText()) return;
        hit->alignEditor(editor, value.size());
        const auto& offsets = hit->markdown;
        const bool changed = key ? editKey(*key, value, *field, *hit)
            : letter && printable(*letter) && (offsets ? offsets->replace(editor, value, {letter, 1})
                                                      : editor.replace(value, {letter, 1}));
        if (field->mode != TextInput::Mode::singleLine && editor.revealCaret) inputLayoutChanged = true;
        if (changed) writeText(*field, *instances.find(editor.field), value, bindings);
    }

    void writeText(const TextInput& field, const NodeInstance& instance, const std::u32string& value, const InputBindings& bindings) {
        const auto path = instance.prefix + field.valueBinding;
        const auto source = field.source;
        try {
            bindings.text(path, encodeUtf8(value));
        } catch (const std::exception& error) {
            fail(source, "writing binding '" + path + "': " + error.what());
        }
        inputLayoutChanged = true;
    }

    void input(const Transform& transform, const InputBindings& bindings,
               const auto& refreshHits) {
        auto updateHits = [&] {
            if (std::exchange(inputLayoutChanged, false)) {
                refreshHits();
                clearClippedFocus(bool(bindings.text));
            }
        };
        const auto pending = window->inputEvents();
        if (pending.empty()) {
            const auto pointers = window->pointerEvents();
            const std::vector<PointerEvent> events(pointers.begin(), pointers.end());
            for (auto event : events) {
                pointer(event, transform, bindings, updateHits);
                updateHits();
            }
            if (captured) {
                const auto at = transform.fromWindow(window->mousePosition());
                if (scrollDrag) dragScroll(at);
                else dragSlider(at, bindings);
                updateHits();
            }
            return;
        }
        const std::vector<WindowInputEvent> events(pending.begin(), pending.end());
        for (const auto& event : events) {
            if (event.sequence <= lastInput)
                continue;
            lastInput = event.sequence;
            if (auto* mouse = std::get_if<PointerEvent>(&event.data))
                pointer(*mouse, transform, bindings, updateHits);
            else if (auto* scroll = std::get_if<ScrollEvent>(&event.data))
                wheel(*scroll, transform);
            else if (std::holds_alternative<KeyEvent>(event.data) || std::holds_alternative<char32_t>(event.data))
                edit(event.data, bindings);
            updateHits();
        }
    }

    void update(DrawContext& frame, const PropertyValue& scope, const InputBindings& bindings) {
        const auto targetSize = frame.renderTargetSize(*compositePipeline->renderPass());
        struct FrameInstances {
            detail::CanvasInstances& instances;
            ~FrameInstances() { instances.clear(); }
        } frameInstances{instances};
        instances.rebuild(canvas, scope);
        Transform transform(instances.canvas(), window ? window->windowSize() : targetSize, targetSize);
        if (transform.visible.empty()) {
            captured = 0;
            scrollDrag.reset();
            editor = {};
            mesh = {};
            hits.clear();
            haveLayout = false;
            return;
        }

        auto mouse = window ? transform.fromWindow(window->mousePosition()) : Vec{-1, -1};
        const auto now = std::chrono::steady_clock::now();
        const bool writable = bool(bindings.text);
        const bool sliderWritable = bool(bindings.number);
        const bool checkboxWritable = bool(bindings.boolean);
        syncFonts();
        auto refreshHits = [&](bool keepTransitions = false) {
            const auto hover = hoverPath(hits, mouse);
            Layout initial(fonts, images, *instances.root, transform, transitions, now, hover, mouse, captured,
                           editor, controls, writable, sliderWritable, checkboxWritable, false);
            instances.canvas().accept(initial);
            hits = std::move(initial.hits);
            needsFreshInputLayout = initial.needsFreshInputLayout;
            if (keepTransitions) transitions = std::move(initial.transitions);
        };
        if (!haveLayout) {
            refreshHits(true);
        } else if (window && (!window->inputEvents().empty() || !window->pointerEvents().empty()) &&
                   (instances.hasDynamicLayout() || needsFreshInputLayout || std::ranges::any_of(instances.canvas().stylesheet, [](const StyleRule& rule) { return rule.style.visibility.has_value(); }))) {
            refreshHits();
        }
        if (captured) {
            const auto* target = visibleNode(captured);
            const auto* slider = dynamic_cast<const Slider*>(target);
            if (!target || (target->onClick.empty() && !(writable && dynamic_cast<const TextInput*>(target)) &&
                            !(slider && canMove(*slider, sliderWritable)) && !actionEnabled(*target, instances.find(captured)->scope, bindings) &&
                            !scrollDrag)) {
                captured = 0;
                scrollDrag.reset();
            }
        }
        if (editor.field) {
            const auto* focused = visibleNode(editor.field);
            const auto* slider = dynamic_cast<const Slider*>(focused);
            if (!focused || (slider && !canMove(*slider, sliderWritable)) ||
                (dynamic_cast<const TextInput*>(focused) && !writable) ||
                ((dynamic_cast<const Button*>(focused) || dynamic_cast<const Checkbox*>(focused)) &&
                 !actionEnabled(*focused, instances.find(editor.field)->scope, bindings)))
                editor = {};
        }
        if (window)
            input(transform, bindings, [&] {
                instances.rebuild(canvas, scope);
                transform = Transform(instances.canvas(), transform.window, targetSize);
                mouse = transform.fromWindow(window->mousePosition());
                refreshHits();
            });
        std::erase_if(controls.sliders, [&](const auto& entry) {
            const auto* instance = instances.find(entry.first);
            if (!instance) return true;
            const auto* slider = static_cast<const Slider*>(&instance->node);
            const auto* initial = std::get_if<float>(&slider->value);
            return !initial || *initial != entry.second.initial;
        });
        std::erase_if(controls.checkboxes, [&](const auto& entry) {
            const auto* instance = instances.find(entry.first);
            if (!instance) return true;
            const auto* checkbox = static_cast<const Checkbox*>(&instance->node);
            const auto* initial = std::get_if<bool>(&checkbox->checked);
            return !initial || *initial != entry.second.initial;
        });
        std::erase_if(controls.scrollOffsets, [&](const auto& entry) {
            return !instances.find(entry.first);
        });
        auto pressedAt = [&](const std::vector<Hit>& targets) {
            const auto hit = std::ranges::find(targets, captured, &Hit::id);
            if (hit == targets.end()) return std::uint64_t{0};
            return hit->slider || scrollDrag || (transform.visible.contains(mouse) && hit->contains(mouse)) ? captured : 0;
        };
        auto hover = hoverPath(hits, mouse);
        auto pressed = pressedAt(hits);
        auto acceptLayout = [&](Layout& latest) {
            hits = std::move(latest.hits);
            needsFreshInputLayout = latest.needsFreshInputLayout;
            mesh = std::move(latest.mesh);
            transitions = std::move(latest.transitions);
            canvasOpacity = latest.canvasOpacity * std::clamp(instances.canvas().opacity, 0.0f, 1.0f);
        };
        Layout layout(fonts, images, *instances.root, transform, transitions, now, hover, mouse, pressed, editor, controls,
                      writable, sliderWritable, checkboxWritable);
        instances.canvas().accept(layout);
        auto current = hoverPath(layout.hits, mouse);
        auto currentPressed = pressedAt(layout.hits);
        if (current != hover || currentPressed != pressed) {
            Layout resized(fonts, images, *instances.root, transform, transitions, now, current, mouse, currentPressed, editor, controls,
                           writable, sliderWritable, checkboxWritable);
            instances.canvas().accept(resized);
            acceptLayout(resized);
        } else {
            acceptLayout(layout);
        }
        if (captured && !visibleNode(captured)) {
            captured = 0;
            scrollDrag.reset();
        }
        images.finishLayout();
        clearClippedFocus(writable);
        haveLayout = true;
        auto fb = transform.framebuffer;
        geometry = {
            {2 * transform.scale.x / fb.width, 2 * transform.scale.y / fb.height},
            {2 * transform.offset.x / fb.width - 1, 2 * transform.offset.y / fb.height - 1}};
    }

    void draw(DrawContext& frame) {
        if (!mesh.vertices.empty()) {
            auto& slot = slots.at(frame.frameSlot());
            auto bytes = mesh.vertices.size() * sizeof(Vertex);
            if (mesh.vertices.size() > std::numeric_limits<uint32_t>::max())
                throw std::length_error("too many Canvas vertices");
            if (!slot.vertices || slot.vertices->size() < bytes) {
                auto group = resources->addResourceGroup();
                const auto capacity = slot.vertices ? std::max(bytes, 2 * slot.vertices->size()) : bytes;
                auto* buffer = group->allocateBuffer(capacity, BufferUsageFlag::Vertices | BufferUsageFlag::Shared);
                slot.resources = std::move(group);
                slot.vertices = buffer;
            }
            slot.vertices->setData(0, reinterpret_cast<const char*>(mesh.vertices.data()), bytes);
            frame.pipeline(layerPipeline);
            frame.vertexBuffer(slot.vertices);
            for (const auto& batch : mesh.batches) {
                const auto& texture = batch.texture ? batch.texture : fonts.defaultFont;
                frame.descriptorSet(0, texture->descriptor);
                auto push = geometry;
                push.unitRange = texture->unitRange;
                frame.pushConstants(push);
                frame.drawVertices(static_cast<uint32_t>(batch.count), 1, static_cast<uint32_t>(batch.first));
            }
        }
        frame.pipeline(compositePipeline);
        frame.descriptorSet(0, compositeSet);
        frame.pushConstants(CompositePush{canvasOpacity, samples});
        frame.drawVertices(3);
    }
};

CanvasRenderer::CanvasRenderer(const Canvas& canvas, scene::RenderGraph& graph)
    : impl(std::make_unique<Impl>(canvas, graph.resourceGroup(), &graph.lastSceneSubpass())) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, scene::RenderGraph& graph, const std::filesystem::path& atlasImage,
                               const std::filesystem::path& atlasMetrics)
    : impl(std::make_unique<Impl>(canvas, graph.resourceGroup(), &graph.lastSceneSubpass(),
                                 loadFont(atlasImage, atlasMetrics))) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, scene::RenderGraph& graph, std::istream& atlasImage,
                               std::istream& atlasMetrics)
    : impl(std::make_unique<Impl>(canvas, graph.resourceGroup(), &graph.lastSceneSubpass(),
                                 loadFont(atlasImage, atlasMetrics))) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, Window& window, int multisampleLevel)
    : impl(std::make_unique<Impl>(canvas, window, multisampleLevel)) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, Window& window, const std::filesystem::path& atlasImage,
                               const std::filesystem::path& atlasMetrics, int multisampleLevel)
    : impl(std::make_unique<Impl>(canvas, window, multisampleLevel, loadFont(atlasImage, atlasMetrics))) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, Window& window, std::istream& atlasImage,
                               std::istream& atlasMetrics, int multisampleLevel)
    : impl(std::make_unique<Impl>(canvas, window, multisampleLevel, loadFont(atlasImage, atlasMetrics))) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, ResourceGroup& resources, Subpass& scene,
                               Subpass& layer, Subpass& destination)
    : impl(std::make_unique<Impl>(canvas, resources, Impl::Subpasses{scene, layer, destination})) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, ResourceGroup& resources, Subpass& scene,
                               Subpass& layer, Subpass& destination, const std::filesystem::path& atlasImage,
                               const std::filesystem::path& atlasMetrics)
    : impl(std::make_unique<Impl>(canvas, resources, Impl::Subpasses{scene, layer, destination},
                                 loadFont(atlasImage, atlasMetrics))) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, ResourceGroup& resources, Subpass& scene,
                               Subpass& layer, Subpass& destination, std::istream& atlasImage,
                               std::istream& atlasMetrics)
    : impl(std::make_unique<Impl>(canvas, resources, Impl::Subpasses{scene, layer, destination},
                                 loadFont(atlasImage, atlasMetrics))) {}

CanvasRenderer::~CanvasRenderer() = default;

RenderPass* CanvasRenderer::renderPass() const { return sceneSubpass()->renderPass(); }

Subpass* CanvasRenderer::sceneSubpass() const { return impl->sceneSubpass; }

void CanvasRenderer::update(DrawContext& frame, const PropertyValue& object, const InputBindings& bindings) {
    impl->update(frame, object, bindings);
}

void CanvasRenderer::update(DrawContext& frame, const PropertyValue& object, const HandlerLookup& handler,
                            const TextWriter& write) {
    update(frame, object, InputBindings{.click = handler, .text = write});
}

void CanvasRenderer::draw(DrawContext& frame) { impl->draw(frame); }

} // namespace hotfish::canvas
