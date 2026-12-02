#define HOTFISH_SAUCE
#include "bindings.hpp"

#include <hotfish/canvas.hpp>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

namespace hotfish::python {
namespace {

using namespace canvas;

struct PythonBindings {
    py::object values;
    py::object events = py::none();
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

EventHandler eventHandler(PythonBindings& bindings, std::string_view name) {
    py::object callback;
    if (!bindings.events.is_none())
        callback = lookup(bindings.events, name);
    else if (py::hasattr(bindings.values, "eventHandler"))
        callback = bindings.values.attr("eventHandler")(py::str(name));
    else
        callback = lookup(bindings.values, name);
    if (callback.is_none())
        return {};
    if (!PyCallable_Check(callback.ptr()))
        throw py::type_error("Canvas event handler '" + std::string(name) + "' is not callable");
    return [callback = std::move(callback)] { callback(); };
}

template <typename T>
T& addElement(Container& parent, std::optional<Coordinates> position,
              std::optional<Coordinates> size, std::vector<std::string> classes) {
    if (dynamic_cast<Polyline*>(&parent))
        throw py::type_error("polylines only accept point children");
    auto& child = parent.add<T>();
    child.position = std::move(position);
    child.size = std::move(size);
    child.classes = std::move(classes);
    return child;
}

class PythonCanvasRenderer {
public:
    PythonCanvasRenderer(const Canvas& canvas, ResourceGroup& resources, Subpass& scene,
                         Subpass& layer, Subpass& destination,
                         const std::optional<std::filesystem::path>& atlasImage,
                         const std::optional<std::filesystem::path>& atlasMetrics)
        : window(resources.window()) {
        if (atlasImage.has_value() != atlasMetrics.has_value())
            throw py::value_error("a custom font requires both an atlas image and its metrics");
        if (atlasImage)
            renderer = std::make_unique<CanvasRenderer>(canvas, resources, scene, layer, destination,
                                                       *atlasImage, *atlasMetrics);
        else
            renderer = std::make_unique<CanvasRenderer>(canvas, resources, scene, layer, destination);
    }

    void update(PythonDrawContext& frame, py::object values, py::object events) {
        PythonBindings bindings{std::move(values), std::move(events)};
        renderer->update(frame.get(window), bindings);
    }

    void draw(PythonDrawContext& frame) { renderer->draw(frame.get(window)); }

private:
    Window* window;
    std::unique_ptr<CanvasRenderer> renderer;
};

} // namespace

void bindCanvas(py::module_& root) {
    using namespace canvas;
    using Policy = py::return_value_policy;
    auto module = root.def_submodule("canvas", "Declarative 2D Canvas overlays.");
    py::enum_<Scale>(module, "Scale")
        .value("NONE", Scale::none).value("BESTFIT", Scale::bestfit).value("MAXFIT", Scale::maxfit);
    py::enum_<TextAlign>(module, "TextAlign")
        .value("LEFT", TextAlign::left).value("CENTER", TextAlign::center).value("RIGHT", TextAlign::right);
    py::enum_<BindingType>(module, "BindingType")
        .value("TEXT", BindingType::text).value("NUMBER", BindingType::number)
        .value("LIST", BindingType::list).value("EVENT", BindingType::event);
    py::class_<Border>(module, "Border")
        .def(py::init<float, Color>(), py::arg("width"), py::arg("color"))
        .def_readwrite("width", &Border::width).def_readwrite("color", &Border::color);
    py::class_<LinearGradient>(module, "LinearGradient")
        .def(py::init<Color, Color, float>(), py::arg("start"), py::arg("end"), py::arg("angle") = 180)
        .def_readwrite("start", &LinearGradient::start).def_readwrite("end", &LinearGradient::end)
        .def_readwrite("angle", &LinearGradient::angle);
    py::class_<BoxShadow>(module, "BoxShadow")
        .def(py::init<std::array<float, 2>, float, float, Color, bool>(), py::arg("offset"), py::arg("blur"),
             py::arg("spread"), py::arg("color"), py::arg("inset") = false)
        .def_readwrite("offset", &BoxShadow::offset).def_readwrite("blur", &BoxShadow::blur)
        .def_readwrite("spread", &BoxShadow::spread).def_readwrite("color", &BoxShadow::color)
        .def_readwrite("inset", &BoxShadow::inset);
    py::class_<Style>(module, "Style")
        .def(py::init<>())
        .def_readwrite("background", &Style::background)
        .def_readwrite("color", &Style::color)
        .def_readwrite("border", &Style::border)
        .def_readwrite("cornerRadius", &Style::cornerRadius)
        .def_readwrite("fontSize", &Style::fontSize)
        .def_readwrite("textAlign", &Style::textAlign)
        .def_readwrite("fontFamilies", &Style::fontFamilies)
        .def_readwrite("backgroundGradient", &Style::backgroundGradient)
        .def_readwrite("boxShadows", &Style::boxShadows)
        .def_readwrite("strokeWidth", &Style::strokeWidth);
    py::class_<StyleRule>(module, "StyleRule")
        .def(py::init([](std::string name, Style style, bool hover, bool active) {
            return StyleRule{std::move(name), hover, std::move(style), active};
        }), py::arg("className"), py::arg("style"), py::kw_only(),
            py::arg("hover") = false, py::arg("active") = false)
        .def_readwrite("className", &StyleRule::className).def_readwrite("style", &StyleRule::style)
        .def_readwrite("hover", &StyleRule::hover).def_readwrite("active", &StyleRule::active);
    py::class_<SourceLocation>(module, "SourceLocation")
        .def_readonly("file", &SourceLocation::file).def_readonly("line", &SourceLocation::line)
        .def_readonly("column", &SourceLocation::column);
    py::class_<BindingRequirement>(module, "BindingRequirement")
        .def_readonly("path", &BindingRequirement::path).def_readonly("type", &BindingRequirement::type)
        .def_readonly("source", &BindingRequirement::source);
    py::class_<Node> node(module, "Node");
    py::class_<Container, Node> container(module, "Container");
    py::class_<Canvas, Container> rootCanvas(module, "Canvas");
    py::class_<Rectangle, Container>(module, "Rectangle");
    py::class_<Text, Node> text(module, "Text");
    py::class_<Polyline, Container> polyline(module, "Polyline");
    py::class_<Point, Node> point(module, "Point");

    node.def_property_readonly("id", &Node::id)
        .def_readwrite("position", &Node::position)
        .def_readwrite("size", &Node::size)
        .def_readwrite("classes", &Node::classes)
        .def_readwrite("style", &Node::style)
        .def_readwrite("onClick", &Node::onClick)
        .def_readonly("source", &Node::source);
    container.def_property_readonly("children", [](py::object self) {
        const auto& children = self.cast<const Container&>().children;
        py::tuple result(children.size());
        for (std::size_t i = 0; i < children.size(); ++i)
            result[i] = py::cast(children[i].get(), Policy::reference_internal, self);
        return result;
    }).def("addRectangle", &addElement<Rectangle>, py::arg("position") = py::none(),
           py::arg("size") = py::none(), py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("addPolyline", &addElement<Polyline>, py::arg("position") = py::none(),
           py::arg("size") = py::none(), py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal)
      .def("addText", [](Container& parent, std::string content, std::optional<Coordinates> position,
                        std::optional<Coordinates> size, std::vector<std::string> classes) -> Text& {
          auto& child = addElement<Text>(parent, std::move(position), std::move(size), std::move(classes));
          child.content = std::move(content);
          return child;
      }, py::arg("content"), py::arg("position") = py::none(), py::arg("size") = py::none(),
         py::arg("classes") = std::vector<std::string>{}, Policy::reference_internal);
    rootCanvas.def(py::init<>())
        .def_static("load", &Canvas::load, py::arg("filename"))
        .def_readwrite("virtualSize", &Canvas::virtualSize)
        .def_readwrite("scale", &Canvas::scale)
        .def_readwrite("opacity", &Canvas::opacity)
        .def_readwrite("stylesheet", &Canvas::stylesheet)
        .def("bindingRequirements", &Canvas::bindingRequirements);
    text.def_readwrite("content", &Text::content);
    point.def_readwrite("listBinding", &Point::listBinding);
    polyline.def("addPoint", [](Polyline& parent, Coordinates position, std::string listBinding) -> Point& {
        auto& child = parent.add<Point>();
        child.position = std::move(position);
        child.listBinding = std::move(listBinding);
        return child;
    }, py::arg("position"), py::arg("listBinding") = "", Policy::reference_internal);

    py::class_<PythonCanvasRenderer>(module, "CanvasRenderer")
        .def(py::init<const Canvas&, ResourceGroup&, Subpass&, Subpass&, Subpass&,
                      const std::optional<std::filesystem::path>&, const std::optional<std::filesystem::path>&>(),
             py::arg("canvas"), py::arg("resources"), py::arg("scene"), py::arg("layer"), py::arg("destination"),
             py::arg("atlasImage") = py::none(), py::arg("atlasMetrics") = py::none(),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             py::keep_alive<1, 5>(), py::keep_alive<1, 6>())
        .def("update", &PythonCanvasRenderer::update, py::arg("frame"), py::arg("bindings") = py::none(),
             py::arg("events") = py::none(), "Update from a dictionary or Python object's attributes.")
        .def("draw", &PythonCanvasRenderer::draw, py::arg("frame"));
}

} // namespace hotfish::python
