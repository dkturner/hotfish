#define HOTFISH_SAUCE
#include "canvas_internal.hpp"

#include <expat.h>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iterator>
#include <type_traits>

namespace hotfish::canvas {
namespace {

using detail::bindingPath;
using detail::fail;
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

Coordinates coordinates(std::string_view value, const SourceLocation& source) {
    const auto comma = value.find(',');
    if (comma == value.npos)
        fail(source, "expected two comma-separated coordinates");
    auto coordinate = [&](std::string_view part) -> Number {
        part = trim(part);
        if (part.starts_with("${"))
            return std::string(bindingPath(part, source));
        return number(part, source);
    };
    return {coordinate(value.substr(0, comma)), coordinate(value.substr(comma + 1))};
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

std::string_view nextWord(std::string_view& text) {
    text = trim(text);
    auto end = text.find_first_of(" \t\r\n");
    const auto word = text.substr(0, end);
    text.remove_prefix(word.size());
    return word;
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
        if (value.starts_with("linear-gradient(")) {
            style.backgroundGradient = gradient(value, source);
            style.background.reset();
        } else {
            style.background = color(value, source);
            style.backgroundGradient.reset();
        }
    } else if (name == "box-shadow")
        style.boxShadows = shadows(value, source);
    else if (name == "stroke-width")
        style.strokeWidth = pixels(value, source);
    else if (name == "color")
        style.color = color(value, source);
    else if (name == "corner-radius" || name == "border-radius")
        style.cornerRadius = pixels(value, source);
    else if (name == "font-size")
        style.fontSize = pixels(value, source);
    else if (name == "border") {
        auto width = pixels(nextWord(value), source);
        if (nextWord(value) != "solid")
            fail(source, "only solid borders are supported");
        style.border = Border{width, color(trim(value), source)};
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

void loadStyle(Canvas& canvas, const std::filesystem::path& file) {
    auto contents = read(file);
    for (auto start = contents.find("/*"); start != contents.npos; start = contents.find("/*", start)) {
        const auto end = contents.find("*/", start + 2);
        if (end == contents.npos)
            fail({file}, "unterminated CSS comment");
        for (; start < end + 2; ++start)
            if (contents[start] != '\n')
                contents[start] = ' ';
    }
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
        }
        const bool root = selector == "canvas";
        if (root && (rule.hover || rule.active || rule.focus))
            fail(source, "the canvas selector does not support input states");
        if (!root) {
            const bool classSelector = selector.starts_with('.');
            if (classSelector)
                selector.remove_prefix(1);
            if (selector.empty() || selector.find_first_not_of(
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_") != selector.npos)
                fail(source, "expected a tag or class selector");
            (classSelector ? rule.className : rule.tagName) = selector;
        }
        while (!(declarations = trim(declarations)).empty()) {
            auto end = declarations.find(';');
            auto item = trim(declarations.substr(0, end));
            if (end == declarations.npos)
                declarations = {};
            else
                declarations.remove_prefix(end + 1);
            if (item.empty())
                continue;
            auto colon = item.find(':');
            if (colon == item.npos)
                fail(source, "expected a CSS declaration");
            auto name = trim(item.substr(0, colon));
            auto value = trim(item.substr(colon + 1));
            if (root && name == "canvas-opacity") {
                canvas.opacity = std::clamp(number(value, source), 0.0f, 1.0f);
            } else if (root && (name == "font-family" || name == "font-size"))
                declaration(canvas.style, name, value, source);
            else if (root)
                fail(source, "the canvas selector supports canvas-opacity, font-family and font-size");
            else
                declaration(rule.style, name, value, source);
        }
        if (!root)
            canvas.stylesheet.push_back(std::move(rule));
    }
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

    std::unique_ptr<Canvas> load() {
        auto xml = read(path);
        if (xml.size() > std::numeric_limits<int>::max())
            fail({path}, "canvas document is too large");
        if (XML_Parse(parser, xml.data(), static_cast<int>(xml.size()), XML_TRUE) == XML_STATUS_ERROR) {
            if (error)
                std::rethrow_exception(error);
            fail(source(), XML_ErrorString(XML_GetErrorCode(parser)));
        }
        if (!stylesheet.empty())
            loadStyle(*canvas, path.parent_path() / stylesheet);
        canvas->bindingRequirements();
        return std::move(canvas);
    }

private:
    struct Element {
        Node* node;
        Container* container = nullptr;
        Text* text = nullptr;
    };

    const std::filesystem::path& path;
    XML_Parser parser;
    std::exception_ptr error;
    std::unique_ptr<Canvas> canvas;
    std::vector<Element> stack;
    std::filesystem::path stylesheet;

    SourceLocation source() const {
        return {path, XML_GetCurrentLineNumber(parser), XML_GetCurrentColumnNumber(parser) + 1};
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
        if (!reader.error)
            reader.stack.pop_back();
    }

    static void XMLCALL characters(void* data, const char* characters, int length) {
        auto& reader = *static_cast<XmlReader*>(data);
        reader.dispatch([&] {
            std::string_view text(characters, length);
            if (!reader.stack.empty() && reader.stack.back().text)
                reader.stack.back().text->content.append(text);
            else if (!trim(text).empty())
                fail(reader.source(), "character data is only allowed inside text");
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
                if (key == "vsize") {
                    auto size = coordinates(value, location);
                    for (std::size_t i = 0; i < size.size(); ++i) {
                        auto part = std::get_if<float>(&size[i]);
                        if (!part || *part <= 0)
                            fail(location, "canvas vsize must contain two positive constants");
                        canvas->virtualSize[i] = *part;
                    }
                } else if (key == "scale") {
                    if (value == "none") canvas->scale = Scale::none;
                    else if (value == "bestfit") canvas->scale = Scale::bestfit;
                    else if (value == "maxfit") canvas->scale = Scale::maxfit;
                    else fail(location, "unsupported canvas scale");
                } else if (key == "stylesheet")
                    stylesheet = value;
                else
                    fail(location, "unsupported canvas attribute '" + std::string(key) + "'");
            }
            stack.push_back({canvas.get(), canvas.get()});
            return;
        }

        auto* parent = stack.back().container;
        if (!parent || (name == "point") != (dynamic_cast<Polyline*>(parent) != nullptr))
            fail(location, "invalid parent for " + std::string(name));
        Element element{};
        Point* point = nullptr;
        TextInput* input = nullptr;
        if (name == "rectangle")
            element.node = element.container = &parent->add<Rectangle>();
        else if (name == "polyline")
            element.node = element.container = &parent->add<Polyline>();
        else if (name == "text")
            element.node = element.text = &parent->add<Text>();
        else if (name == "input")
            element.node = input = &parent->add<TextInput>();
        else if (name == "point")
            element.node = point = &parent->add<Point>();
        else
            fail(location, "unsupported element '" + std::string(name) + "'");
        auto& node = *element.node;
        node.source = location;
        for (; *attrs; attrs += 2) {
            std::string_view key(attrs[0]), value(attrs[1]);
            if (key == "position")
                node.position = coordinates(value, location);
            else if (!point && key == "size")
                node.size = coordinates(value, location);
            else if (!point && key == "class")
                for (auto word = nextWord(value); !word.empty(); word = nextWord(value))
                    node.classes.emplace_back(word);
            else if (!point && key == "onclick")
                node.onClick = bindingPath(value, location);
            else if (point && key == "list-binding")
                point->listBinding = bindingPath(value, location);
            else if (input && key == "value")
                input->valueBinding = bindingPath(value, location);
            else if (input && key == "placeholder")
                input->placeholder = value;
            else
                fail(location, "unsupported " + std::string(name) + " attribute '" + std::string(key) + "'");
        }
        if (point && !point->position)
            fail(location, "a point requires a position");
        if (input && input->valueBinding.empty())
            fail(location, "an input requires a value binding");
        stack.push_back(element);
    }
};

class Requirements : public NodeVisitor {
public:
    std::vector<BindingRequirement> items;

    void visit(const Canvas& canvas) override { children(canvas); }
    void visit(const Rectangle& rect) override { node(rect); children(rect); }
    void visit(const Polyline& line) override { node(line); children(line); }
    void visit(const Text& text) override {
        node(text);
        detail::visitTextParts(text.content, text.source, [&](std::string_view part, bool bound) {
            if (bound)
                add(part, BindingType::text, text.source);
        });
    }
    void visit(const TextInput& input) override {
        node(input);
        add(input.valueBinding, BindingType::text, input.source, {}, true);
    }
    void visit(const Point& point) override {
        std::string prefix;
        if (!point.listBinding.empty()) {
            add(point.listBinding, BindingType::list, point.source);
            prefix = point.listBinding + "[].";
        }
        numbers(point.position, point.source, prefix);
    }

private:
    void add(std::string_view path, BindingType type, const SourceLocation& source,
             std::string_view prefix = {}, bool writable = false) {
        detail::validatePath(path, source);
        auto name = std::string(prefix) + std::string(path);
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

    void node(const Node& node) {
        numbers(node.position, node.source);
        numbers(node.size, node.source);
        if (!node.onClick.empty())
            add(node.onClick, BindingType::event, node.source);
    }

    void children(const Container& node) {
        for (const auto& child : node.children)
            child->accept(*this);
    }
};

} // namespace

Node::Node() {
    static std::atomic<std::uint64_t> next{1};
    nodeId = next.fetch_add(1, std::memory_order_relaxed);
}

std::unique_ptr<Canvas> Canvas::load(const std::filesystem::path& xml) {
    return XmlReader(xml).load();
}

std::vector<BindingRequirement> Canvas::bindingRequirements() const {
    Requirements visitor;
    accept(visitor);
    return std::move(visitor.items);
}

} // namespace hotfish::canvas
