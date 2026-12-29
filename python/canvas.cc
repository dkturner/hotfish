// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "bindings.hpp"

#include <hotfish/canvas.hpp>
#include <hotfish/scenegraph.hpp>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include <sstream>

namespace hotfish::python {
namespace {

using namespace canvas;

struct PythonBindings {
    py::object values;
    py::object events = py::none();

    std::string operator()(double number) const {
        if (!PyCallable_Check(values.ptr()))
            throw std::invalid_argument("expected a formatter function returning text");
        auto result = values(number);
        if (!py::isinstance<py::str>(result))
            throw std::invalid_argument("expected a formatter function returning text");
        return result.cast<std::string>();
    }
};

py::object lookup(const py::object& object, std::string_view name) {
    if (object.is_none())
        return py::none();
    const auto key = py::str(name);
    if (PyMapping_Check(object.ptr()) && py::hasattr(object, "get"))
        return object.attr("get")(key, py::none());
    return py::getattr(object, key, py::none());
}

PropertyValue property(const PythonBindings& bindings, std::string_view name);

PropertyValue toProperty(py::object value) {
    if (value.is_none())
        return {};
    if (py::hasattr(value, "__fspath__")) value = value.attr("__fspath__")();
    if (py::isinstance<py::str>(value))
        return PropertyValue(value.cast<std::string>());
    if (py::isinstance<py::bool_>(value))
        return PropertyValue(value.cast<bool>());
    if (py::isinstance<py::int_>(value))
        return PropertyValue(value.cast<std::int64_t>());
    if (py::isinstance<py::float_>(value))
        return PropertyValue(value.cast<double>());
    if (py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value)) {
        std::vector<PropertyValue> elements;
        for (const auto& item : value)
            elements.push_back(toProperty(py::reinterpret_borrow<py::object>(item)));
        return PropertyValue(std::move(elements));
    }
    if (PyNumber_Check(value.ptr()))
        return PropertyValue(value.cast<double>());
    return PropertyValue(PythonBindings{std::move(value)});
}

PropertyValue property(const PythonBindings& bindings, std::string_view name) {
    return toProperty(lookup(bindings.values, name));
}

void writeProperty(PythonBindings& bindings, std::string_view path, const py::object& value) {
    auto parent = bindings.values;
    while (true) {
        if (parent.is_none())
            throw std::invalid_argument("missing writable binding object");
        const auto dot = path.find('.');
        const auto name = path.substr(0, dot);
        if (dot == path.npos) {
            const auto key = py::str(name);
            if (PyMapping_Check(parent.ptr()) && py::hasattr(parent, "get")) {
                if (PyObject_SetItem(parent.ptr(), key.ptr(), value.ptr()) < 0)
                    throw py::error_already_set();
            } else {
                py::setattr(parent, key, value);
            }
            return;
        }
        const auto part = canvas::detail::indexedProperty(name);
        parent = lookup(parent, part.name);
        if (part.index) parent = parent[py::int_(*part.index)];
        path.remove_prefix(dot + 1);
    }
}

void setProperty(PythonBindings& bindings, std::string_view path, std::string_view text) {
    writeProperty(bindings, path, py::str(text));
}

void setProperty(PythonBindings& bindings, std::string_view path, float number) {
    writeProperty(bindings, path, py::float_(number));
}

void setBooleanProperty(PythonBindings& bindings, std::string_view path, bool value) {
    writeProperty(bindings, path, py::bool_(value));
}

py::object eventCallback(const PythonBindings& bindings, std::string_view name) {
    py::object callback;
    if (!bindings.events.is_none())
        callback = lookup(bindings.events, name);
    else if (py::hasattr(bindings.values, "event_handler"))
        callback = bindings.values.attr("event_handler")(py::str(name));
    else
        callback = lookup(bindings.values, name);
    if (!callback.is_none() && !PyCallable_Check(callback.ptr()))
        throw py::type_error("Canvas event handler '" + std::string(name) + "' is not callable");
    return callback;
}

EventHandler eventHandler(const PythonBindings& bindings, std::string_view name) {
    auto callback = eventCallback(bindings, name);
    if (callback.is_none()) return {};
    return [callback = std::move(callback)] { callback(); };
}

ValueHandler changeHandler(const PythonBindings& bindings, std::string_view name) {
    auto callback = eventCallback(bindings, name);
    if (callback.is_none()) return {};
    return [callback = std::move(callback)](float value) { callback(value); };
}

CheckHandler checkHandler(const PythonBindings& bindings, std::string_view name) {
    auto callback = eventCallback(bindings, name);
    if (callback.is_none()) return {};
    return [callback = std::move(callback)](bool value) { callback(value); };
}

void setImageSource(canvas::Image& image, std::filesystem::path src) {
    auto expression = src.generic_string();
    if (expression.find("${") != expression.npos)
        image.attributeBindings.insert_or_assign("src", std::move(expression));
    else
        image.attributeBindings.erase("src");
    image.src = std::move(src);
}

template <typename T>
T& addElement(Container& parent, std::optional<Coordinates> position,
              std::optional<Coordinates> size, std::vector<std::string> classes) {
    if (dynamic_cast<Polyline*>(&parent))
        throw py::type_error("polylines only accept point children");
    if (dynamic_cast<Plot*>(&parent))
        throw py::type_error("plots only accept axes and series");
    auto& child = parent.add<T>();
    child.position = std::move(position);
    child.size = std::move(size);
    child.classes = std::move(classes);
    return child;
}

std::string readTextSource(const py::object& source) {
    if (py::isinstance<py::str>(source) || py::isinstance<py::bytes>(source))
        return source.cast<std::string>();
    auto read = py::getattr(source, "read", py::none());
    if (!PyCallable_Check(read.ptr()))
        throw py::type_error("expected text, bytes, or a readable stream");
    auto contents = read();
    if (py::isinstance<py::str>(contents) || py::isinstance<py::bytes>(contents))
        return contents.cast<std::string>();
    throw py::type_error("the stream's read() must return text or bytes");
}

std::filesystem::path sourceName(const py::object& source) {
    auto name = py::getattr(source, "name", py::none());
    if (py::isinstance<py::str>(name) || py::isinstance<py::bytes>(name) || py::hasattr(name, "__fspath__"))
        return name.cast<std::filesystem::path>();
    return {};
}

Style parseCss(const py::object& css) {
    return Style::parse(readTextSource(css), sourceName(css));
}

std::unique_ptr<Canvas> parseXml(const py::object& xml, const py::object& css) {
    const auto xmlText = readTextSource(xml);
    const auto path = sourceName(xml);
    if (css.is_none())
        return Canvas::parse(xmlText, path);
    const auto cssText = readTextSource(css);
    return Canvas::parse(xmlText, path, cssText);
}

std::string readFontStream(const py::object& read, bool allowText) {
    auto contents = read();
    if (py::isinstance<py::bytes>(contents) || (allowText && py::isinstance<py::str>(contents)))
        return contents.cast<std::string>();
    throw py::type_error(allowText ? "the font metrics stream must return bytes or text"
                                   : "the font atlas stream must return bytes");
}

template <typename Load>
void withFontSources(const py::object& image, const py::object& metrics, Load&& load) {
    auto readImage = py::getattr(image, "read", py::none());
    auto readMetrics = py::getattr(metrics, "read", py::none());
    if (readImage.is_none() && readMetrics.is_none()) {
        load(image.cast<std::filesystem::path>(), metrics.cast<std::filesystem::path>());
        return;
    }
    if (!PyCallable_Check(readImage.ptr()) || !PyCallable_Check(readMetrics.ptr()))
        throw py::type_error("font sources must both be paths or both be readable streams");
    std::istringstream imageStream(readFontStream(readImage, false));
    std::istringstream metricsStream(readFontStream(readMetrics, true));
    load(imageStream, metricsStream);
}

class PythonCanvasRenderer {
public:
    PythonCanvasRenderer(const Canvas& canvas, scene::RenderGraph& graph,
                         const py::object& atlasImage, const py::object& atlasMetrics)
        : device(graph.ownerDevice()), renderer(withDefaultFont(atlasImage, atlasMetrics, [&](auto&&... sources) {
            return std::make_unique<CanvasRenderer>(canvas, graph, sources...);
        })) {}

    PythonCanvasRenderer(const Canvas& canvas, Window& window, int multisampleLevel,
                         const py::object& atlasImage, const py::object& atlasMetrics)
        : device(&window), renderer(withDefaultFont(atlasImage, atlasMetrics, [&](auto&&... sources) {
            return std::make_unique<CanvasRenderer>(canvas, window, sources..., multisampleLevel);
        })) {}

    PythonCanvasRenderer(const Canvas& canvas, ResourceGroup& resources, Subpass& scene,
                         Subpass& layer, Subpass& destination,
                         const py::object& atlasImage, const py::object& atlasMetrics)
        : device(resources.ownerDevice()), renderer(withDefaultFont(atlasImage, atlasMetrics, [&](auto&&... sources) {
            return std::make_unique<CanvasRenderer>(canvas, resources, scene, layer, destination, sources...);
        })) {}

    RenderPass* renderPass() const { return renderer->renderPass(); }
    Subpass* sceneSubpass() const { return renderer->sceneSubpass(); }

    void update(PythonDrawContext& frame, py::object values, py::object events) {
        PythonBindings bindings{std::move(values), std::move(events)};
        if (bindings.values.is_none())
            renderer->update(frame.get(device), std::as_const(bindings));
        else
            renderer->update(frame.get(device), bindings);
    }

    void draw(PythonDrawContext& frame) { renderer->draw(frame.get(device)); }

private:
    template <typename Factory>
    static std::unique_ptr<CanvasRenderer> withDefaultFont(const py::object& atlasImage,
                                                           const py::object& atlasMetrics, Factory&& create) {
        if (atlasImage.is_none() != atlasMetrics.is_none())
            throw py::value_error("a custom font requires both an atlas image and its metrics");
        if (atlasImage.is_none())
            return create();
        std::unique_ptr<CanvasRenderer> result;
        withFontSources(atlasImage, atlasMetrics, [&](auto&& image, auto&& metrics) {
            result = create(image, metrics);
        });
        return result;
    }

    Device* device;
    std::unique_ptr<CanvasRenderer> renderer;
};

} // namespace

void bindCanvas(py::module_& root) {
    using namespace canvas;
    using Policy = py::return_value_policy;
    auto module = root.def_submodule("canvas", "Declarative 2D Canvas overlays.");
    py::enum_<Scale>(module, "Scale", HF_DOC(hotfish::canvas::Scale))
        .value("NONE", Scale::none, HF_DOC(hotfish::canvas::Scale::none))
        .value("BESTFIT", Scale::bestfit, HF_DOC(hotfish::canvas::Scale::bestfit))
        .value("MAXFIT", Scale::maxfit, HF_DOC(hotfish::canvas::Scale::maxfit));
    py::enum_<CornerShape>(module, "CornerShape", HF_DOC(hotfish::canvas::CornerShape))
        .value("ROUND", CornerShape::round).value("BEVEL", CornerShape::bevel);
    py::enum_<TextWrap>(module, "TextWrap", HF_DOC(hotfish::canvas::TextWrap))
        .value("NOWRAP", TextWrap::nowrap).value("WRAP", TextWrap::wrap);
    py::enum_<VerticalAlignment>(module, "VerticalAlignment", HF_DOC(hotfish::canvas::VerticalAlignment))
        .value("TOP", VerticalAlignment::top).value("CENTER", VerticalAlignment::center).value("BOTTOM", VerticalAlignment::bottom);
    py::enum_<TextAlign>(module, "TextAlign", HF_DOC(hotfish::canvas::TextAlign))
        .value("LEFT", TextAlign::left).value("CENTER", TextAlign::center).value("RIGHT", TextAlign::right);
    py::enum_<BindingType>(module, "BindingType", HF_DOC(hotfish::canvas::BindingType))
        .value("TEXT", BindingType::text).value("NUMBER", BindingType::number)
        .value("LIST", BindingType::list).value("EVENT", BindingType::event)
        .value("BOOLEAN", BindingType::boolean).value("FORMATTER", BindingType::formatter)
        .value("CHANGE_EVENT", BindingType::changeEvent).value("CHECK_EVENT", BindingType::checkEvent);
    py::class_<Border>(module, "Border", HF_DOC(hotfish::canvas::Border))
        .def(py::init<float, Color>(), py::arg("width"), py::arg("color"))
        .def_readwrite("width", &Border::width, HF_DOC(hotfish::canvas::Border::width))
        .def_readwrite("color", &Border::color, HF_DOC(hotfish::canvas::Border::color));
    py::class_<LinearGradient>(module, "LinearGradient", HF_DOC(hotfish::canvas::LinearGradient))
        .def(py::init<Color, Color, float>(), py::arg("start"), py::arg("end"), py::arg("angle") = 180)
        .def_readwrite("start", &LinearGradient::start, HF_DOC(hotfish::canvas::LinearGradient::start))
        .def_readwrite("end", &LinearGradient::end, HF_DOC(hotfish::canvas::LinearGradient::end))
        .def_readwrite("angle", &LinearGradient::angle, HF_DOC(hotfish::canvas::LinearGradient::angle));
    py::class_<RadialGradient>(module, "RadialGradient", "A two-stop circular background gradient.")
        .def(py::init<Color, Color, std::array<float, 2>, bool>(), py::arg("start"), py::arg("end"),
             py::arg("center") = std::array{0.5f, 0.5f}, py::arg("closest_side") = false)
        .def_readwrite("start", &RadialGradient::start)
        .def_readwrite("end", &RadialGradient::end)
        .def_readwrite("center", &RadialGradient::center)
        .def_readwrite("closest_side", &RadialGradient::closestSide);
    py::class_<BoxShadow>(module, "BoxShadow", HF_DOC(hotfish::canvas::BoxShadow))
        .def(py::init<std::array<float, 2>, float, float, Color, bool>(), py::arg("offset"), py::arg("blur"),
             py::arg("spread"), py::arg("color"), py::arg("inset") = false)
        .def_readwrite("offset", &BoxShadow::offset, HF_DOC(hotfish::canvas::BoxShadow::offset))
        .def_readwrite("blur", &BoxShadow::blur, HF_DOC(hotfish::canvas::BoxShadow::blur))
        .def_readwrite("spread", &BoxShadow::spread, HF_DOC(hotfish::canvas::BoxShadow::spread))
        .def_readwrite("color", &BoxShadow::color, HF_DOC(hotfish::canvas::BoxShadow::color))
        .def_readwrite("inset", &BoxShadow::inset, HF_DOC(hotfish::canvas::BoxShadow::inset));
    py::class_<Style>(module, "Style", HF_DOC(hotfish::canvas::Style))
        .def(py::init<>())
        .def(py::init(&parseCss), "Parse CSS declarations from text, UTF-8 bytes, or a readable stream.", py::arg("css"))
        .def_readwrite("background", &Style::background, HF_DOC(hotfish::canvas::Style::background))
        .def_readwrite("color", &Style::color, HF_DOC(hotfish::canvas::Style::color))
        .def_readwrite("border", &Style::border, HF_DOC(hotfish::canvas::Style::border))
        .def_readwrite("corner_shape", &Style::cornerShape, HF_DOC(hotfish::canvas::Style::cornerShape))
        .def_readwrite("corner_radius", &Style::cornerRadius, HF_DOC(hotfish::canvas::Style::cornerRadius))
        .def_readwrite("font_size", &Style::fontSize, HF_DOC(hotfish::canvas::Style::fontSize))
        .def_readwrite("letter_spacing", &Style::letterSpacing, HF_DOC(hotfish::canvas::Style::letterSpacing))
        .def_readwrite("text_wrap", &Style::textWrap, HF_DOC(hotfish::canvas::Style::textWrap))
        .def_readwrite("vertical_alignment", &Style::verticalAlignment, HF_DOC(hotfish::canvas::Style::verticalAlignment))
        .def_readwrite("text_align", &Style::textAlign, HF_DOC(hotfish::canvas::Style::textAlign))
        .def_readwrite("font_families", &Style::fontFamilies, HF_DOC(hotfish::canvas::Style::fontFamilies))
        .def_readwrite("background_gradient", &Style::backgroundGradient,
             HF_DOC(hotfish::canvas::Style::backgroundGradient))
        .def_readwrite("radial_gradient", &Style::radialGradient)
        .def_readwrite("box_shadows", &Style::boxShadows, HF_DOC(hotfish::canvas::Style::boxShadows))
        .def_readwrite("stroke_width", &Style::strokeWidth, HF_DOC(hotfish::canvas::Style::strokeWidth))
        .def_readwrite("opacity", &Style::opacity, HF_DOC(hotfish::canvas::Style::opacity))
        .def_readwrite("translation", &Style::translation, HF_DOC(hotfish::canvas::Style::translation))
        .def_readwrite("transition_duration", &Style::transitionDuration, HF_DOC(hotfish::canvas::Style::transitionDuration))
        .def_readwrite("visibility", &Style::visibility, HF_DOC(hotfish::canvas::Style::visibility));
    py::class_<StyleRule>(module, "StyleRule", HF_DOC(hotfish::canvas::StyleRule))
        .def(py::init([](std::string name, Style style, bool hover, bool active, std::string tag, bool focus,
                         std::optional<bool> visibility, std::optional<std::string> seriesName, bool negative) {
            return StyleRule{std::move(name), hover, std::move(style), active, std::move(tag), focus, visibility,
                             std::move(seriesName), negative};
        }), py::arg("class_name"), py::arg("style"), py::kw_only(),
            py::arg("hover") = false, py::arg("active") = false, py::arg("tag_name") = "",
            py::arg("focus") = false, py::arg("visibility") = py::none(),
            py::arg("series_name") = py::none(), py::arg("negative") = false)
        .def_readwrite("class_name", &StyleRule::className, HF_DOC(hotfish::canvas::StyleRule::className))
        .def_readwrite("tag_name", &StyleRule::tagName, HF_DOC(hotfish::canvas::StyleRule::tagName))
        .def_readwrite("style", &StyleRule::style, HF_DOC(hotfish::canvas::StyleRule::style))
        .def_readwrite("hover", &StyleRule::hover, HF_DOC(hotfish::canvas::StyleRule::hover))
        .def_readwrite("active", &StyleRule::active, HF_DOC(hotfish::canvas::StyleRule::active))
        .def_readwrite("focus", &StyleRule::focus, HF_DOC(hotfish::canvas::StyleRule::focus))
        .def_readwrite("visibility", &StyleRule::visibility, HF_DOC(hotfish::canvas::StyleRule::visibility))
        .def_readwrite("series_name", &StyleRule::seriesName)
        .def_readwrite("negative", &StyleRule::negative)
        .def_readwrite("checked", &StyleRule::checked, HF_DOC(hotfish::canvas::StyleRule::checked))
        .def_readwrite("disabled", &StyleRule::disabled, HF_DOC(hotfish::canvas::StyleRule::disabled));
    py::class_<SourceLocation>(module, "SourceLocation", HF_DOC(hotfish::canvas::SourceLocation))
        .def_readonly("file", &SourceLocation::file, HF_DOC(hotfish::canvas::SourceLocation::file))
        .def_readonly("line", &SourceLocation::line, HF_DOC(hotfish::canvas::SourceLocation::line))
        .def_readonly("column", &SourceLocation::column, HF_DOC(hotfish::canvas::SourceLocation::column));
    py::class_<BindingRequirement>(module, "BindingRequirement", HF_DOC(hotfish::canvas::BindingRequirement))
        .def_readonly("path", &BindingRequirement::path, HF_DOC(hotfish::canvas::BindingRequirement::path))
        .def_readonly("type", &BindingRequirement::type, HF_DOC(hotfish::canvas::BindingRequirement::type))
        .def_readonly("source", &BindingRequirement::source, HF_DOC(hotfish::canvas::BindingRequirement::source))
        .def_readonly("writable", &BindingRequirement::writable, HF_DOC(hotfish::canvas::BindingRequirement::writable));
    py::class_<Node> node(module, "Node", HF_DOC(hotfish::canvas::Node));
    py::class_<Container, Node> container(module, "Container", HF_DOC(hotfish::canvas::Container));
    py::class_<Canvas, Container> rootCanvas(module, "Canvas", HF_DOC(hotfish::canvas::Canvas));
    py::class_<canvas::Image, Node>(module, "Image", HF_DOC(hotfish::canvas::Image))
        .def_property("src", [](const canvas::Image& image) {
            auto bound = image.attributeBindings.find("src");
            return bound == image.attributeBindings.end() ? image.src : std::filesystem::path(bound->second);
        }, &setImageSource, HF_DOC(hotfish::canvas::Image::src))
        .def_readwrite("src_bb", &canvas::Image::srcBB, HF_DOC(hotfish::canvas::Image::srcBB))
        .def_readwrite("scale", &canvas::Image::scale, HF_DOC(hotfish::canvas::Image::scale));
    py::class_<Rectangle, Container>(module, "Rectangle", HF_DOC(hotfish::canvas::Rectangle));
    py::class_<Text, Node> text(module, "Text", HF_DOC(hotfish::canvas::Text));
    py::class_<TextInput, Node> input(module, "TextInput", HF_DOC(hotfish::canvas::TextInput));
    py::enum_<TextInput::Mode>(module, "TextMode")
        .value("SINGLE_LINE", TextInput::Mode::singleLine).value("MULTILINE", TextInput::Mode::multiline)
        .value("MARKDOWN", TextInput::Mode::markdown);
    py::enum_<Emphasis>(module, "Emphasis")
        .value("NONE", Emphasis::none).value("BOLD", Emphasis::bold).value("ITALIC", Emphasis::italic);
    py::enum_<Slider::Orientation>(module, "SliderOrientation")
        .value("HORIZONTAL", Slider::Orientation::horizontal).value("VERTICAL", Slider::Orientation::vertical);
    py::class_<Slider, Node>(module, "Slider", HF_DOC(hotfish::canvas::Slider))
        .def_readwrite("value", &Slider::value, HF_DOC(hotfish::canvas::Slider::value))
        .def_readwrite("orientation", &Slider::orientation, HF_DOC(hotfish::canvas::Slider::orientation))
        .def_readwrite("on_change", &Slider::onChange, HF_DOC(hotfish::canvas::Slider::onChange));
    py::class_<Button, Node>(module, "Button", HF_DOC(hotfish::canvas::Button))
        .def_readwrite("format", &Button::format, HF_DOC(hotfish::canvas::Button::format))
        .def_readwrite("target_binding", &Button::targetBinding, HF_DOC(hotfish::canvas::Button::targetBinding))
        .def_readwrite("label", &Button::label, HF_DOC(hotfish::canvas::Button::label))
        .def_readwrite("disabled", &Button::disabled, HF_DOC(hotfish::canvas::Button::disabled));
    py::class_<Checkbox, Node>(module, "Checkbox", HF_DOC(hotfish::canvas::Checkbox))
        .def_readwrite("label", &Checkbox::label, HF_DOC(hotfish::canvas::Checkbox::label))
        .def_readwrite("checked", &Checkbox::checked, HF_DOC(hotfish::canvas::Checkbox::checked))
        .def_readwrite("disabled", &Checkbox::disabled, HF_DOC(hotfish::canvas::Checkbox::disabled))
        .def_readwrite("on_change", &Checkbox::onChange, HF_DOC(hotfish::canvas::Checkbox::onChange));
    py::class_<ScrollPanel, Container>(module, "ScrollPanel", HF_DOC(hotfish::canvas::ScrollPanel))
        .def_readwrite("content_size", &ScrollPanel::contentSize, HF_DOC(hotfish::canvas::ScrollPanel::contentSize));
    py::enum_<GridTrack::Kind>(module, "GridTrackKind")
        .value("FIXED", GridTrack::Kind::fixed).value("AUTO", GridTrack::Kind::automatic)
        .value("FRACTION", GridTrack::Kind::fraction);
    py::class_<GridTrack>(module, "GridTrack", HF_DOC(hotfish::canvas::GridTrack))
        .def(py::init<GridTrack::Kind, float>(), py::arg("kind") = GridTrack::Kind::automatic, py::arg("value") = 0.0f)
        .def_readwrite("kind", &GridTrack::kind, HF_DOC(hotfish::canvas::GridTrack::kind))
        .def_readwrite("value", &GridTrack::value, HF_DOC(hotfish::canvas::GridTrack::value));
    py::class_<GridPlacement>(module, "GridPlacement", HF_DOC(hotfish::canvas::GridPlacement))
        .def(py::init<std::optional<std::size_t>, std::size_t>(), py::arg("start") = py::none(), py::arg("span") = 1)
        .def_readwrite("start", &GridPlacement::start, HF_DOC(hotfish::canvas::GridPlacement::start))
        .def_readwrite("span", &GridPlacement::span, HF_DOC(hotfish::canvas::GridPlacement::span));
    py::class_<Grid, Container>(module, "Grid", HF_DOC(hotfish::canvas::Grid))
        .def_readwrite("columns", &Grid::columns, HF_DOC(hotfish::canvas::Grid::columns))
        .def_readwrite("rows", &Grid::rows, HF_DOC(hotfish::canvas::Grid::rows))
        .def_readwrite("gap", &Grid::gap, HF_DOC(hotfish::canvas::Grid::gap));
    py::class_<Polyline, Container> polyline(module, "Polyline", HF_DOC(hotfish::canvas::Polyline));
    py::class_<Point, Node>(module, "Point", HF_DOC(hotfish::canvas::Point))
        .def_readwrite("handle_in", &Point::handleIn, HF_DOC(hotfish::canvas::Point::handleIn))
        .def_readwrite("handle_out", &Point::handleOut, HF_DOC(hotfish::canvas::Point::handleOut));
    py::enum_<PlotAxis::Dimension>(module, "PlotDimension")
        .value("X", PlotAxis::Dimension::x).value("Y", PlotAxis::Dimension::y);
    py::enum_<PlotSeries::Kind>(module, "PlotMark")
        .value("LINE", PlotSeries::Kind::line).value("AREA", PlotSeries::Kind::area)
        .value("SCATTER", PlotSeries::Kind::scatter).value("BAR", PlotSeries::Kind::bar)
        .value("COLUMN", PlotSeries::Kind::column).value("PIE", PlotSeries::Kind::pie);
    py::class_<Plot, Container> plot(module, "Plot", "A chart bound to an ordered list of records.");
    plot.def_readonly("data_binding", &Plot::dataBinding);
    py::class_<PlotAxis, Node>(module, "PlotAxis", "A plot axis with automatic scaling and tick labels.")
        .def_readonly("dimension", &PlotAxis::dimension)
        .def_readonly("source_binding", &PlotAxis::sourceBinding)
        .def_readonly("label", &PlotAxis::label)
        .def_readwrite("formatter_binding", &PlotAxis::formatterBinding)
        .def_readwrite("formatter", &PlotAxis::formatter);
    py::class_<PlotSeries, Node>(module, "PlotSeries", "A layer of line, area, scatter, bar, column, or pie marks.")
        .def_readonly("kind", &PlotSeries::kind)
        .def_readonly("fields", &PlotSeries::fields)
        .def_readonly("label", &PlotSeries::label)
        .def_readwrite("series_binding", &PlotSeries::seriesBinding)
        .def_readwrite("stack", &PlotSeries::stack)
        .def_readwrite("inner_radius", &PlotSeries::innerRadius)
        .def_readwrite("outer_radius", &PlotSeries::outerRadius)
        .def_readwrite("outset", &PlotSeries::outset);

    node.def_property_readonly("id", &Node::id, HF_DOC(hotfish::canvas::Node::id))
        .def_readwrite("position", &Node::position, HF_DOC(hotfish::canvas::Node::position))
        .def_readwrite("size", &Node::size, HF_DOC(hotfish::canvas::Node::size))
        .def_readwrite("attribute_bindings", &Node::attributeBindings, HF_DOC(hotfish::canvas::Node::attributeBindings))
        .def_readwrite("record_key", &Node::recordKey)
        .def_readwrite("list_binding", &Node::listBinding, HF_DOC(hotfish::canvas::Node::listBinding))
        .def_readwrite("classes", &Node::classes, HF_DOC(hotfish::canvas::Node::classes))
        .def_readwrite("style", &Node::style, HF_DOC(hotfish::canvas::Node::style))
        .def_readwrite("on_click", &Node::onClick, HF_DOC(hotfish::canvas::Node::onClick))
        .def_readwrite("visibility", &Node::visibility, HF_DOC(hotfish::canvas::Node::visibility))
        .def_readwrite("active_group", &Node::activeGroup, HF_DOC(hotfish::canvas::Node::activeGroup))
        .def_readwrite("active_key", &Node::activeKey, HF_DOC(hotfish::canvas::Node::activeKey))
        .def_readwrite("grid_column", &Node::gridColumn, HF_DOC(hotfish::canvas::Node::gridColumn))
        .def_readwrite("grid_row", &Node::gridRow, HF_DOC(hotfish::canvas::Node::gridRow))
        .def_readonly("source", &Node::source, HF_DOC(hotfish::canvas::Node::source));
    container.def_property_readonly("children", [](py::object self) {
        const auto& children = self.cast<const Container&>().children;
        py::tuple result(children.size());
        for (std::size_t i = 0; i < children.size(); ++i)
            result[i] = py::cast(children[i].get(), Policy::reference_internal, self);
        return result;
    }, HF_DOC(hotfish::canvas::Container::children))
      .def("add_rectangle", &addElement<Rectangle>,
           "Append a rectangle with optional position, size and stylesheet classes.",
           py::arg("position") = py::none(), py::arg("size") = py::none(),
           py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("add_image", [](Container& parent, std::filesystem::path src, std::optional<Coordinates> position,
                           std::optional<Coordinates> size, Scale scale, std::vector<std::string> classes,
                           std::optional<std::array<uint32_t, 4>> srcBB) -> canvas::Image& {
          auto& image = addElement<canvas::Image>(parent, std::move(position), std::move(size), std::move(classes));
          setImageSource(image, std::move(src));
          image.scale = scale;
          image.srcBB = srcBB;
          return image;
      }, "Append a bitmap image.", py::arg("src"), py::arg("position") = py::none(), py::arg("size") = py::none(),
         py::kw_only(), py::arg("scale") = Scale::bestfit, py::arg("classes") = std::vector<std::string>{},
         py::arg("src_bb") = py::none(), Policy::reference_internal)
      .def("add_plot", [](Container& parent, std::string binding, std::optional<Coordinates> position,
                          std::optional<Coordinates> size, std::vector<std::string> classes) -> Plot& {
          auto& child = addElement<Plot>(parent, std::move(position), std::move(size), std::move(classes));
          child.dataBinding = std::move(binding);
          return child;
      }, "Append a plot bound to an ordered list of records.", py::arg("data_binding"),
         py::arg("position") = py::none(), py::arg("size") = py::none(),
         py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("add_polyline", &addElement<Polyline>,
           "Append a polyline with optional position, size and stylesheet classes.",
           py::arg("position") = py::none(), py::arg("size") = py::none(),
           py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("add_text", [](Container& parent, std::string content, std::optional<Coordinates> position,
                        std::optional<Coordinates> size, std::vector<std::string> classes) -> Text& {
          auto& child = addElement<Text>(parent, std::move(position), std::move(size), std::move(classes));
          child.content = std::move(content);
          return child;
      }, "Append a text element with optional position, size and stylesheet classes.",
         py::arg("content"), py::arg("position") = py::none(), py::arg("size") = py::none(),
         py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("add_text_input", [](Container& parent, std::string valueBinding, std::optional<Coordinates> position,
                             std::optional<Coordinates> size, std::string placeholder,
                             std::vector<std::string> classes) -> TextInput& {
          auto& child = addElement<TextInput>(parent, std::move(position), std::move(size), std::move(classes));
          child.valueBinding = std::move(valueBinding);
          child.placeholder = std::move(placeholder);
          return child;
      }, "Append a single-line text input bound to a dotted property path.", py::arg("value_binding"),
         py::arg("position") = py::none(), py::arg("size") = py::none(), py::kw_only(), py::arg("placeholder") = "",
         py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("add_text_area", [](Container& parent, std::string valueBinding, std::optional<Coordinates> position,
                               std::optional<Coordinates> size, bool markdown, Boolean hideMarks, std::string placeholder,
                               std::vector<std::string> classes) -> TextInput& {
          auto& child = addElement<TextInput>(parent, std::move(position), std::move(size), std::move(classes));
          child.hideMarks = std::move(hideMarks);
          child.mode = markdown ? TextInput::Mode::markdown : TextInput::Mode::multiline;
          child.valueBinding = std::move(valueBinding);
          child.placeholder = std::move(placeholder);
          return child;
      }, "Append a multiline text editor.", py::arg("value_binding"), py::arg("position") = py::none(),
         py::arg("size") = py::none(), py::kw_only(), py::arg("markdown") = false, py::arg("hide_marks") = false,
         py::arg("placeholder") = "",
         py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("add_slider", [](Container& parent, Number value, std::optional<Coordinates> position,
                            std::optional<Coordinates> size, Slider::Orientation orientation, std::string onChange,
                            std::vector<std::string> classes) -> Slider& {
          auto& child = addElement<Slider>(parent, std::move(position), std::move(size), std::move(classes));
          child.value = std::move(value);
          child.orientation = orientation;
          child.onChange = std::move(onChange);
          return child;
      }, "Append a slider with a literal value or dotted numeric binding path.", py::arg("value") = 0.0f,
         py::arg("position") = py::none(), py::arg("size") = py::none(), py::kw_only(),
         py::arg("orientation") = Slider::Orientation::horizontal, py::arg("on_change") = "",
         py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("add_button", [](Container& parent, std::string label, std::optional<Coordinates> position,
                            std::optional<Coordinates> size, std::string onClick, Boolean disabled,
                            std::vector<std::string> classes, Emphasis format, std::string targetBinding) -> Button& {
          if ((format == Emphasis::none) != targetBinding.empty())
              throw py::value_error("a formatting button requires both format and target_binding");
          auto& child = addElement<Button>(parent, std::move(position), std::move(size), std::move(classes));
          child.label = std::move(label);
          child.format = format;
          child.targetBinding = std::move(targetBinding);
          child.onClick = std::move(onClick);
          child.disabled = std::move(disabled);
          return child;
      }, "Append a button with a caption and an optional click handler.", py::arg("label") = "",
         py::arg("position") = py::none(), py::arg("size") = py::none(), py::kw_only(),
         py::arg("on_click") = "", py::arg("disabled") = false,
         py::arg("classes") = std::vector<std::string>{}, py::arg("format") = Emphasis::none,
         py::arg("target_binding") = "", Policy::reference_internal)
      .def("add_checkbox", [](Container& parent, std::string label, std::optional<Coordinates> position,
                              std::optional<Coordinates> size, Boolean checked, std::string onChange,
                              Boolean disabled, std::vector<std::string> classes) -> Checkbox& {
          auto& child = addElement<Checkbox>(parent, std::move(position), std::move(size), std::move(classes));
          child.label = std::move(label);
          child.checked = std::move(checked);
          child.onChange = std::move(onChange);
          child.disabled = std::move(disabled);
          return child;
      }, "Append a checkbox with a literal or bound checked state.", py::arg("label") = "",
         py::arg("position") = py::none(), py::arg("size") = py::none(), py::kw_only(),
         py::arg("checked") = false, py::arg("on_change") = "", py::arg("disabled") = false,
         py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("add_scroll_panel", [](Container& parent, std::optional<Coordinates> position,
                                  std::optional<Coordinates> size, std::optional<Coordinates> contentSize,
                                  std::vector<std::string> classes) -> ScrollPanel& {
          auto& child = addElement<ScrollPanel>(parent, std::move(position), std::move(size), std::move(classes));
          child.contentSize = std::move(contentSize);
          return child;
      }, "Append a clipped container with optionally explicit scrollable dimensions.",
         py::arg("position") = py::none(), py::arg("size") = py::none(), py::kw_only(),
         py::arg("content_size") = py::none(), py::arg("classes") = std::vector<std::string>{},
         Policy::reference_internal)
      .def("add_grid", [](Container& parent, std::optional<Coordinates> position, std::optional<Coordinates> size,
                          std::vector<GridTrack> columns, std::vector<GridTrack> rows, std::array<float, 2> gap,
                          std::vector<std::string> classes) -> Grid& {
          auto& child = addElement<Grid>(parent, std::move(position), std::move(size), std::move(classes));
          child.columns = std::move(columns);
          child.rows = std::move(rows);
          child.gap = gap;
          return child;
      }, "Append a grid container.", py::arg("position") = py::none(), py::arg("size") = py::none(), py::kw_only(),
         py::arg("columns") = std::vector<GridTrack>{{GridTrack::Kind::fraction, 1}},
         py::arg("rows") = std::vector<GridTrack>{}, py::arg("gap") = std::array<float, 2>{},
         py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal);
    rootCanvas.def(py::init<>())
        .def(py::init([](const py::object& xml, const py::object& stylesheet) {
            if (xml.is_none())
                return parseXml(py::str("<canvas/>"), stylesheet);
            return parseXml(xml, stylesheet);
        }), "Parse Canvas XML and an optional CSS stylesheet from text, UTF-8 bytes, or readable streams. "
            "Supply only stylesheet to create a styled empty Canvas.",
            py::arg("xml") = py::none(), py::kw_only(), py::arg("stylesheet") = py::none())
        .def_static("load", py::overload_cast<const std::filesystem::path&>(&Canvas::load),
                    HF_DOC(hotfish::canvas::Canvas::load, "(const std::filesystem::path&)"), py::arg("filename"))
        .def("add_font", [](Canvas& canvas, std::string_view family,
                           const py::object& atlasImage, const py::object& atlasMetrics) {
            withFontSources(atlasImage, atlasMetrics, [&](auto&& image, auto&& metrics) {
                canvas.addFont(family, image, metrics);
            });
        }, HF_DOC(hotfish::canvas::Canvas::addFont, "(std::string_view,const std::filesystem::path&,const std::filesystem::path&)"),
           py::arg("family"), py::arg("atlas_image"), py::arg("atlas_metrics"))
        .def_readwrite("virtual_size", &Canvas::virtualSize, HF_DOC(hotfish::canvas::Canvas::virtualSize))
        .def_readwrite("scale", &Canvas::scale, HF_DOC(hotfish::canvas::Canvas::scale))
        .def_readwrite("opacity", &Canvas::opacity, HF_DOC(hotfish::canvas::Canvas::opacity))
        .def_readwrite("stylesheet", &Canvas::stylesheet, HF_DOC(hotfish::canvas::Canvas::stylesheet))
        .def("binding_requirements", &Canvas::bindingRequirements,
             HF_DOC(hotfish::canvas::Canvas::bindingRequirements));
    module.def("parse_css", &parseCss,
               "Parse CSS declarations for one element from text, UTF-8 bytes, or a readable stream.",
               py::arg("css_text"));
    module.def("load_css", &Style::load, HF_DOC(hotfish::canvas::Style::load), py::arg("filename"));
    module.def("parse_xml", &parseXml,
               "Parse Canvas XML and an optional overriding CSS stylesheet from text, UTF-8 bytes, or readable streams.",
               py::arg("xml_text"), py::arg("css_text") = py::none());
    module.def("load_xml", [](const std::filesystem::path& filename,
                              const std::optional<std::filesystem::path>& cssFilename) {
        return cssFilename ? Canvas::load(filename, *cssFilename) : Canvas::load(filename);
    }, "Load Canvas XML and an optional overriding CSS stylesheet from filenames.",
       py::arg("filename"), py::arg("css_filename") = py::none());
    py::class_<TextSpan>(module, "TextSpan", HF_DOC(hotfish::canvas::TextSpan))
        .def(py::init<std::size_t, std::size_t, Color>(), py::arg("start"), py::arg("end"), py::arg("color"))
        .def_readwrite("start", &TextSpan::start)
        .def_readwrite("end", &TextSpan::end)
        .def_readwrite("color", &TextSpan::color)
        .def_readwrite("color_template", &TextSpan::colorTemplate);
    text.def_property("content", [](const Text& label) { return label.content; }, [](Text& label, std::string value) {
        label.content = std::move(value);
        label.spans.clear();
        label.repeats.clear();
    }, HF_DOC(hotfish::canvas::Text::content))
        .def_readwrite("spans", &Text::spans, HF_DOC(hotfish::canvas::Text::spans));
    input.def_readwrite("mode", &TextInput::mode, HF_DOC(hotfish::canvas::TextInput::mode))
        .def_readwrite("hide_marks", &TextInput::hideMarks, HF_DOC(hotfish::canvas::TextInput::hideMarks))
        .def_readwrite("value_binding", &TextInput::valueBinding, HF_DOC(hotfish::canvas::TextInput::valueBinding))
        .def_readwrite("placeholder", &TextInput::placeholder, HF_DOC(hotfish::canvas::TextInput::placeholder));
    plot.def("add_pie", [](Plot& parent, std::array<std::string, 2> fields, float inner, float outer,
                           Number outset, std::string group, std::string label) -> PlotSeries& {
        auto& pie = parent.add<PlotSeries>();
        pie.kind = PlotSeries::Kind::pie;
        pie.fields = std::move(fields);
        pie.innerRadius = inner;
        pie.outerRadius = outer;
        pie.outset = std::move(outset);
        pie.seriesBinding = std::move(group);
        pie.label = std::move(label);
        return pie;
    }, "Append a pie series with category and weight fields relative to a record.",
       py::arg("fields"), py::kw_only(), py::arg("inner_radius") = 0, py::arg("outer_radius") = 1,
       py::arg("outset") = 0.0f, py::arg("series_binding") = "", py::arg("label") = "", Policy::reference_internal);
    polyline.def("add_point", [](Polyline& parent, Coordinates position, std::string listBinding,
                                 std::optional<Coordinates> handleIn, std::optional<Coordinates> handleOut) -> Point& {
        auto& child = parent.add<Point>();
        child.position = std::move(position);
        child.listBinding = std::move(listBinding);
        child.handleIn = std::move(handleIn);
        child.handleOut = std::move(handleOut);
        return child;
    }, "Append a point, optionally repeated for each item in a bound list.",
       py::arg("position"), py::arg("list_binding") = "", py::kw_only(),
       py::arg("handle_in") = py::none(), py::arg("handle_out") = py::none(), Policy::reference_internal);

    py::class_<PythonCanvasRenderer>(module, "CanvasRenderer", HF_DOC(hotfish::canvas::CanvasRenderer))
        .def(py::init<const Canvas&, scene::RenderGraph&, const py::object&, const py::object&>(),
             "Append Canvas to the render graph's last scene subpass. Construct before drawing the graph.",
             py::arg("canvas"), py::arg("graph"), py::kw_only(),
             py::arg("atlas_image") = py::none(), py::arg("atlas_metrics") = py::none(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def(py::init<const Canvas&, Window&, int, const py::object&, const py::object&>(),
             "Create the scene, Canvas layer, and composite subpasses for a window. "
             "Attach a graphics pipeline to render_pass to draw into the scene subpass.",
             py::arg("canvas"), py::arg("window"), py::kw_only(),
             py::arg("multisample_level") = int(MSAA_NONE),
             py::arg("atlas_image") = py::none(), py::arg("atlas_metrics") = py::none(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def(py::init<const Canvas&, ResourceGroup&, Subpass&, Subpass&, Subpass&,
                      const py::object&, const py::object&>(),
             "Use the built-in Open Sans atlas by default. Supply a pair of paths or readable streams "
             "as atlasImage and atlasMetrics to override the default font.",
             py::arg("canvas"), py::arg("resources"), py::arg("scene"), py::arg("layer"), py::arg("destination"),
             py::arg("atlas_image") = py::none(), py::arg("atlas_metrics") = py::none(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             py::keep_alive<1, 5>(), py::keep_alive<1, 6>())
        .def_property_readonly("render_pass", &PythonCanvasRenderer::renderPass,
             HF_DOC(hotfish::canvas::CanvasRenderer::renderPass), Policy::reference_internal)
        .def_property_readonly("scene_subpass", &PythonCanvasRenderer::sceneSubpass,
             HF_DOC(hotfish::canvas::CanvasRenderer::sceneSubpass), Policy::reference_internal)
        .def("update", &PythonCanvasRenderer::update, py::arg("frame"), py::arg("bindings") = py::none(),
             py::arg("events") = py::none(),
             "Process pointer and keyboard input and evaluate bindings for this frame.\n\n"
             "Omit bindings or pass None for a canvas without bound values. "
             "Bindings can be a dictionary, a PropertyBag, or an object with attributes. "
             "Text inputs, sliders, and checkboxes update writable mapping entries or attributes. Supply an events dictionary "
             "to provide named callbacks separately.")
        .def("draw", &PythonCanvasRenderer::draw, HF_DOC(hotfish::canvas::CanvasRenderer::draw), py::arg("frame"));
}

} // namespace hotfish::python
