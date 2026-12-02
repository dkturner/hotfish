#define HOTFISH_SAUCE
#include "canvas_internal.hpp"
#include "common.hpp"

#include <hotfish/color.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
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

using json = nlohmann::json;
using detail::fail;

struct Vec {
    float x, y;
    Vec operator+(Vec rhs) const { return {x + rhs.x, y + rhs.y}; }
    Vec operator-(Vec rhs) const { return {x - rhs.x, y - rhs.y}; }
    Vec operator*(float scale) const { return {x * scale, y * scale}; }
    bool operator==(const Vec&) const = default;
};

float cross(Vec a, Vec b) { return a.x * b.y - a.y * b.x; }
float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y; }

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
            float sx = framebuffer.width / width, sy = framebuffer.height / height;
            auto uniform = canvas.scale == Scale::bestfit ? std::min(sx, sy) : std::max(sx, sy);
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

template <typename Callback>
auto evaluate(const PropertyValue& scope, std::string_view name,
              const SourceLocation& source, Callback&& callback) {
    try {
        return detail::resolve(scope, name, callback);
    } catch (const std::exception& error) {
        fail(source, "binding '" + std::string(name) + "': " + error.what());
    }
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

std::uint64_t kernKey(char32_t left, char32_t right) {
    return (std::uint64_t(left) << 32) | right;
}

struct Font {
    struct Glyph {
        char32_t codepoint = 0;
        float advance = 0;
        Box plane{}, uv{};
    };

    Image* image;
    Vec unitRange;
    float ascender, descender;
    std::unordered_map<char32_t, Glyph> glyphs;
    std::unordered_map<std::uint64_t, float> kerning;

    explicit Font(ResourceGroup& resources) {
        ImageReader pixels(reinterpret_cast<const char*>(OpenSans_Regular_png_data),
                           OpenSans_Regular_png_size);
        auto data = json::parse(OpenSans_Regular_json_data,
                                OpenSans_Regular_json_data + OpenSans_Regular_json_size);
        load(resources, pixels, data, "built-in Open Sans Regular");
    }

    Font(ResourceGroup& resources, const std::filesystem::path& bitmap,
         const std::filesystem::path& metrics) {
        std::ifstream jsonStream(metrics);
        if (!jsonStream)
            fail({metrics}, "cannot open font metrics");
        std::ifstream imageStream(bitmap, std::ios::binary);
        if (!imageStream)
            fail({bitmap}, "cannot open font atlas");
        ImageReader pixels(imageStream);
        load(resources, pixels, json::parse(jsonStream), metrics);
    }

private:
    void load(ResourceGroup& resources, const ImageReader& pixels, const json& data,
              const std::filesystem::path& metrics) {
        const auto& atlas = data.at("atlas");
        if (atlas.at("type") != "msdf" || atlas.at("width") != pixels.width ||
            atlas.at("height") != pixels.height)
            fail({metrics}, "MSDF metadata does not match the image");
        const bool top = atlas.at("yOrigin") == "top";
        const auto range = atlas.at("distanceRange").get<float>();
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

        image = resources.loadImage(
            {ImageFormat::RGBA32, static_cast<uint32_t>(pixels.width), static_cast<uint32_t>(pixels.height),
             1, 1, 1, false}, pixels.pixels);
    }

public:
    Glyph glyph(char32_t c) const {
        for (auto code : {c, U'\ufffd', U'?'})
            if (auto found = glyphs.find(code); found != glyphs.end())
                return found->second;
        return {};
    }

    float kern(char32_t left, char32_t right) const {
        auto found = kerning.find(kernKey(left, right));
        return found == kerning.end() ? 0 : found->second;
    }
};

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

enum class Shape { solid, rectangle, glyph, outerShadow, insetShadow };

struct Vertex {
    Vec position, uv;
    Color color, border, parameters, clip;
    float shape;
    Color endColor;
    std::array<float, 4> effect;
};

struct Mesh {
    std::vector<Vertex> vertices;

    static Vertex vertex(Vec position, Vec uv, const Paint& paint, Box clip, Shape shape,
                         Color border = {}, Color parameters = {}) {
        return {position, uv, paint.first, border, parameters,
                {clip.start.x, clip.start.y, clip.end.x, clip.end.y}, static_cast<float>(shape),
                paint.last, paint.effect};
    }

    void solidTriangle(Vec a, Vec b, Vec c, const Paint& paint, Box clip) {
        for (auto position : {a, b, c})
            vertices.push_back(vertex(position, {}, paint, clip, Shape::solid));
    }

    void quad(Box position, Box uv, const Paint& paint, Box clip, Shape shape,
              Color border = {}, Color parameters = {}) {
        const std::array<Vec, 4> points{
            position.start, Vec{position.end.x, position.start.y},
            position.end, Vec{position.start.x, position.end.y}};
        const std::array<Vec, 4> texcoords{
            uv.start, Vec{uv.end.x, uv.start.y}, uv.end, Vec{uv.start.x, uv.end.y}};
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
        if (points.size() < 2 || width <= 0 || color[3] <= 0)
            return;
        const Paint paint(color);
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

struct Hit {
    std::uint64_t id;
    std::size_t parent;
    Box box, clip;
    float radius;

    bool contains(Vec at) const {
        if (!clip.contains(at) || !box.contains(at))
            return false;
        auto nearestX = std::clamp(at.x, box.start.x + radius, box.end.x - radius);
        auto nearestY = std::clamp(at.y, box.start.y + radius, box.end.y - radius);
        return std::hypot(at.x - nearestX, at.y - nearestY) <= radius;
    }
};

constexpr std::size_t noParent = std::numeric_limits<std::size_t>::max();
using HoverPath = std::vector<std::uint64_t>;

const Hit* findHit(const std::vector<Hit>& hits, Vec point) {
    auto hit = std::find_if(hits.rbegin(), hits.rend(), [&](const Hit& hit) { return hit.contains(point); });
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
    for (auto* hit = findHit(hits, point); hit; hit = parentOf(hits, *hit))
        if (hit->contains(point))
            result.push_back(hit->id);
    return result;
}

const Node* findNode(const Node& node, std::uint64_t id) {
    if (node.id() == id)
        return &node;
    if (auto* container = dynamic_cast<const Container*>(&node))
        for (const auto& child : container->children)
            if (const auto* found = findNode(*child, id))
                return found;
    return nullptr;
}

void overlay(Style& base, const Style& rule) {
    if (rule.background || rule.backgroundGradient) {
        base.background = rule.background;
        base.backgroundGradient = rule.backgroundGradient;
    }
    if (rule.color) base.color = rule.color;
    if (rule.border) base.border = rule.border;
    if (rule.cornerRadius) base.cornerRadius = rule.cornerRadius;
    if (rule.fontSize) base.fontSize = rule.fontSize;
    if (rule.textAlign) base.textAlign = rule.textAlign;
    if (rule.boxShadows) base.boxShadows = rule.boxShadows;
    if (rule.strokeWidth) base.strokeWidth = rule.strokeWidth;
}

class Layout : public NodeVisitor {
public:
    Mesh mesh;
    std::vector<Hit> hits;

    Layout(const Font& font, const PropertyValue& scope, const Transform& transform,
           const HoverPath& hover, std::uint64_t pressed, bool buildMesh = true)
        : font(font), scope(scope), transform(transform), hover(hover), pressed(pressed),
          buildMesh(buildMesh) {}

    void visit(const Canvas& canvas) override {
        stylesheet = &canvas.stylesheet;
        state = {{0, 0}, {{0, 0}, {canvas.virtualSize[0], canvas.virtualSize[1]}},
                 transform.visible, {}, noParent};
        children(canvas);
    }

    void visit(const Rectangle& rect) override {
        Box box = bounds(rect);
        if (box.empty())
            return;
        auto style = styleFor(rect);
        auto radius = radiusInBox(style.cornerRadius.value_or(0), box);
        const auto id = hit(rect, box, radius);
        if (buildMesh)
            paintRectangle(box, radius, style);
        auto previous = std::exchange(state, {box.start, box, state.clip.intersect(box), std::move(style), id});
        children(rect);
        state = std::move(previous);
    }

    void visit(const Text& text) override {
        Box box = bounds(text);
        if (box.empty())
            return;
        hit(text, box);
        auto clip = state.clip.intersect(box);
        if (!buildMesh || clip.empty())
            return;
        auto style = styleFor(text);
        auto size = style.fontSize.value_or(12);
        if (size <= 0)
            return;

        std::string content;
        detail::visitTextParts(text.content, text.source, [&](std::string_view part, bool bound) {
            if (bound)
                content += evaluate(scope, part, text.source, [](const auto& value) { return toString(value); });
            else
                content += part;
        });
        std::vector<Font::Glyph> glyphs;
        float width = 0;
        char32_t previous = 0;
        for (auto code : decodeUtf8(content)) {
            if (code == U'\r' || code == U'\n' || code == U'\t')
                code = U' ';
            auto glyph = font.glyph(code);
            width += font.kern(previous, glyph.codepoint) + glyph.advance;
            previous = glyph.codepoint;
            glyphs.push_back(glyph);
        }
        float cursor = box.start.x;
        float available = box.end.x - box.start.x;
        switch (style.textAlign.value_or(TextAlign::left)) {
        case TextAlign::left: break;
        case TextAlign::center: cursor += (available - width * size) * 0.5f; break;
        case TextAlign::right: cursor += available - width * size; break;
        }
        const float baseline = (box.start.y + box.end.y - size * (font.ascender + font.descender)) * 0.5f;
        const Paint paint(style.color.value_or(Color{0, 0, 0, 1}));
        previous = 0;
        for (const auto& glyph : glyphs) {
            cursor += size * font.kern(previous, glyph.codepoint);
            Vec origin{cursor, baseline};
            if (!glyph.plane.empty())
                mesh.quad({origin + glyph.plane.start * size, origin + glyph.plane.end * size},
                          glyph.uv, paint, clip, Shape::glyph);
            cursor += size * glyph.advance;
            previous = glyph.codepoint;
        }
    }

    void visit(const Polyline& line) override {
        auto box = bounds(line);
        hit(line, box);
        if (!buildMesh)
            return;
        std::vector<Vec> points;
        for (const auto& child : line.children) {
            const auto* point = dynamic_cast<const Point*>(child.get());
            if (!point || !point->position)
                fail(child->source, "a polyline requires points with positions");
            auto emit = [&](const PropertyValue& item) {
                points.push_back(box.start + resolveCoordinates(*point->position, item, point->source));
            };
            if (point->listBinding.empty())
                emit(scope);
            else
                evaluate(scope, point->listBinding, point->source, [&](const auto& list) {
                    for (const auto& item : list.elements())
                        emit(item);
                });
        }
        points.erase(std::unique(points.begin(), points.end()), points.end());
        auto style = styleFor(line);
        auto fill = backgroundPaint(style, box);
        if (fill.visible())
            mesh.fill(points, fill, state.clip, line.source);
        mesh.stroke(points, style.color.value_or(Color{0, 0, 0, 1}), style.strokeWidth.value_or(1), state.clip);
    }

private:
    struct State {
        Vec origin;
        Box bounds, clip;
        Style style;
        std::size_t parent;
    };
    const Font& font;
    const PropertyValue& scope;
    const Transform& transform;
    const HoverPath& hover;
    std::uint64_t pressed;
    bool buildMesh;
    const std::vector<StyleRule>* stylesheet;
    State state{};

    void paintRectangle(Box box, float radius, const Style& style) {
        auto half = (box.end - box.start) * 0.5f;
        auto center = box.start + half;
        const Vec pad{1 / transform.scale.x, 1 / transform.scale.y};
        const Box antialiased{box.start - pad, box.end + pad};
        auto border = style.border.value_or(Border{});
        const Color parameters{half.x, half.y, radius, border.width};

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

    void children(const Container& container) {
        if (!state.clip.empty())
            for (const auto& child : container.children)
                child->accept(*this);
    }

    Box bounds(const Node& node) const {
        auto origin = state.origin;
        if (node.position)
            origin = origin + resolveCoordinates(*node.position, scope, node.source);
        auto end = state.bounds.end;
        if (node.size)
            end = origin + resolveCoordinates(*node.size, scope, node.source);
        return {origin, end};
    }

    Style styleFor(const Node& node) const {
        Style result;
        result.color = state.style.color;
        result.fontSize = state.style.fontSize;
        result.textAlign = state.style.textAlign;
        bool hovered = std::ranges::find(hover, node.id()) != hover.end();
        const bool active = node.id() == pressed;
        for (bool stateRule : {false, true}) {
            if (stateRule && !hovered && !active)
                break;
            for (const auto& rule : *stylesheet)
                if ((rule.hover || rule.active) == stateRule && (!rule.hover || hovered) &&
                    (!rule.active || active) &&
                    std::ranges::find(node.classes, rule.className) != node.classes.end())
                    overlay(result, rule.style);
        }
        overlay(result, node.style);
        return result;
    }

    std::size_t hit(const Node& node, Box bounds, float radius = 0) {
        hits.push_back({node.id(), state.parent, bounds, state.clip, radius});
        return hits.size() - 1;
    }
};

} // namespace

struct CanvasRenderer::Impl {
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
    std::unique_ptr<ResourceGroup> resources;
    Font font;
    Window* window;
    int samples;
    std::vector<Slot> slots;
    Pipeline *layerPipeline, *compositePipeline;
    DescriptorSet *atlasSet, *compositeSet;
    GeometryPush geometry{};
    std::vector<Hit> hits;
    Mesh mesh;
    std::uint64_t captured = 0;
    bool haveLayout = false;

    template <typename... FontArgs>
    Impl(const Canvas& canvas, ResourceGroup& owner, Subpass& scene, Subpass& layer, Subpass& output,
         const FontArgs&... fontArgs)
        : canvas(canvas), resources(owner.addResourceGroup()), font(*resources, fontArgs...),
          window(owner.window()), samples(scene.renderPass()->sampleCount()), slots(window->frameSlotCount()) {
        auto* pass = scene.renderPass();
        if (pass != layer.renderPass() || pass != output.renderPass() ||
            scene.index() + 1 != layer.index() || layer.index() + 1 != output.index())
            throw std::invalid_argument("Canvas needs consecutive scene, layer and composite subpasses");
        if (pass->finalized())
            throw std::invalid_argument("Canvas subpasses must be attached before render pass finalization");

        auto descriptors = resources->addDescriptorSet();
        descriptors->addTexture(font.image);
        atlasSet = descriptors->create();

        auto builder = resources->addPipeline();
        builder->vertexShader(Shader(canvas_vert_spv_data, canvas_vert_spv_size));
        builder->fragmentShader(Shader(canvas_frag_spv_data, canvas_frag_spv_size));
        builder->addDescriptorSet(atlasSet);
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

        descriptors = resources->addDescriptorSet();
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

    void input(const Transform& transform, const HandlerLookup& handler) {
        if (captured) {
            const auto* target = findNode(canvas, captured);
            if (!target || target->onClick.empty())
                captured = 0;
        }
        const auto pending = window->pointerEvents();
        const std::vector<PointerEvent> events(pending.begin(), pending.end());
        for (auto event : events) {
            using Type = PointerEvent::Type;
            if (event.type == Type::cancel) {
                captured = 0;
                continue;
            }
            const auto at = transform.fromWindow(event.position);
            if (event.type == Type::press) {
                captured = 0;
                if (!transform.visible.contains(at))
                    continue;
                for (auto* hit = findHit(hits, at); hit; hit = parentOf(hits, *hit)) {
                    auto* node = findNode(canvas, hit->id);
                    if (node && !node->onClick.empty() && hit->contains(at)) {
                        captured = hit->id;
                        break;
                    }
                }
                continue;
            }

            const auto id = std::exchange(captured, 0);
            if (!transform.visible.contains(at) || !containsHit(hits, id, at))
                continue;
            auto* node = findNode(canvas, id);
            if (!node || node->onClick.empty())
                continue;
            auto name = node->onClick;
            auto callback = handler(name);
            if (!callback)
                fail(node->source, "missing event handler '" + name + "'");
            callback();
        }
    }

    void update(DrawContext& frame, const PropertyValue& scope, const HandlerLookup& handler) {
        const Transform transform(canvas, window->windowSize(), frame.framebufferSize());
        if (transform.visible.empty()) {
            captured = 0;
            mesh.vertices.clear();
            hits.clear();
            haveLayout = false;
            return;
        }

        const auto mouse = transform.fromWindow(window->mousePosition());
        if (!haveLayout) {
            const HoverPath empty;
            Layout initial(font, scope, transform, empty, 0, false);
            canvas.accept(initial);
            hits = std::move(initial.hits);
        }
        input(transform, handler);
        auto pressedAt = [&](const std::vector<Hit>& targets) {
            return transform.visible.contains(mouse) && containsHit(targets, captured, mouse) ? captured : 0;
        };
        auto hover = hoverPath(hits, mouse);
        auto pressed = pressedAt(hits);
        Layout layout(font, scope, transform, hover, pressed);
        canvas.accept(layout);
        auto current = hoverPath(layout.hits, mouse);
        auto currentPressed = pressedAt(layout.hits);
        if (current != hover || currentPressed != pressed) {
            Layout resized(font, scope, transform, current, currentPressed);
            canvas.accept(resized);
            hits = std::move(resized.hits);
            mesh = std::move(resized.mesh);
        } else {
            hits = std::move(layout.hits);
            mesh = std::move(layout.mesh);
        }
        haveLayout = true;
        auto fb = transform.framebuffer;
        geometry = {
            {2 * transform.scale.x / fb.width, 2 * transform.scale.y / fb.height},
            {2 * transform.offset.x / fb.width - 1, 2 * transform.offset.y / fb.height - 1},
            font.unitRange};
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
            frame.descriptorSet(0, atlasSet);
            frame.pushConstants(geometry);
            frame.vertexBuffer(slot.vertices);
            frame.drawVertices(static_cast<uint32_t>(mesh.vertices.size()));
        }
        frame.pipeline(compositePipeline);
        frame.descriptorSet(0, compositeSet);
        frame.pushConstants(CompositePush{std::clamp(canvas.opacity, 0.0f, 1.0f), samples});
        frame.drawVertices(3);
    }
};

CanvasRenderer::CanvasRenderer(const Canvas& canvas, ResourceGroup& resources, Subpass& scene,
                               Subpass& layer, Subpass& destination)
    : impl(std::make_unique<Impl>(canvas, resources, scene, layer, destination)) {}

CanvasRenderer::CanvasRenderer(const Canvas& canvas, ResourceGroup& resources, Subpass& scene,
                               Subpass& layer, Subpass& destination, const std::filesystem::path& atlasImage,
                               const std::filesystem::path& atlasMetrics)
    : impl(std::make_unique<Impl>(canvas, resources, scene, layer, destination, atlasImage, atlasMetrics)) {}

CanvasRenderer::~CanvasRenderer() = default;

void CanvasRenderer::update(DrawContext& frame, const PropertyValue& object, const HandlerLookup& handler) {
    impl->update(frame, object, handler);
}

void CanvasRenderer::draw(DrawContext& frame) { impl->draw(frame); }

} // namespace hotfish::canvas
