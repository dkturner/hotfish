#include <hotfish/canvas.hpp>
#include <hotfish/dynstruct.hpp>

#include "ut.hpp"

namespace {

struct PointModel {
    int coordinate;
};

int toInt(const PointModel& point) { return point.coordinate; }
std::string toString(const PointModel& point) { return "point " + std::to_string(point.coordinate); }

struct AppModel {
    PointModel point;
};

PointModel property(const AppModel& app, std::string_view) { return app.point; }

struct Counter : hotfish::canvas::NodeVisitor {
    int rectangles = 0, lines = 0, points = 0;

    void visit(const hotfish::canvas::Canvas& canvas) override { children(canvas); }
    void visit(const hotfish::canvas::Rectangle& rectangle) override { ++rectangles; children(rectangle); }
    void visit(const hotfish::canvas::Polyline& line) override { ++lines; children(line); }
    void visit(const hotfish::canvas::Point&) override { ++points; }

    void children(const hotfish::canvas::Container& container) {
        for (const auto& child : container.children)
            child->accept(*this);
    }
};

int testCanvasSubpasses() {
    using namespace hotfish;
    using namespace hotfish::canvas;
    std::unique_ptr<Window> window;
    try {
        window = Window::create(validationEnabled, "Hotfish Canvas test", 320, 180);
    } catch (const std::runtime_error& error) {
        std::string_view message(error.what());
        if (message == "failed to initialize GLFW" || message == "failed to create GLFW window" ||
            message == "no suitable devices found" || message == "failed to find GPUs with Vulkan support!") {
            std::cout << "Skipping the Canvas Vulkan test because " << message << '\n';
            return 77;
        }
        throw;
    }
    const auto assets = std::filesystem::path(HOTFISH_CANVAS_TEST_ASSETS) / "fonts";
    Canvas canvas;
    canvas.virtualSize = {320, 180};
    canvas.opacity = 0.5f;
    auto& rectangle = canvas.add<Rectangle>();
    rectangle.size = Coordinates{200.0f, 30.0f};
    rectangle.style.background = Color{1, 1, 1, 1};
    rectangle.add<Text>().content = "${name}";
    PropertyBag root;
    root.set("name", "Canvas");

    for (int level : {0, static_cast<int>(MSAA_8X)}) {
        auto* pass = window->addRenderPass(level);
        auto& scene = *pass->addSubpass();
        auto& layer = *pass->addSubpass();
        auto& composite = *pass->addSubpass();
        CanvasRenderer renderer(canvas, *window, scene, layer, composite,
                                assets / "OpenSans-Regular.png", assets / "OpenSans-Regular.json");
        window->pollEvents();
        DrawScope scope(window.get());
        auto& frame = *static_cast<DrawContext*>(scope);
        renderer.update(frame, root);
        frame.renderPass(pass);
        renderer.draw(frame);
        scope.present();
        window->waitIdle();
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--vulkan")
        return testCanvasSubpasses();

    using namespace boost::ut;
    using namespace hotfish::canvas;

    "loads the Canvas sample with typed binding requirements"_test = [] {
        auto canvas = Canvas::load(std::filesystem::path(HOTFISH_CANVAS_TEST_ASSETS) / "canvas-ui.xml");
        expect(canvas->scale == Scale::bestfit);
        expect(canvas->opacity == 0.5f);
        expect(eq(canvas->stylesheet.size(), std::size_t{6}));
        Counter counter;
        canvas->accept(counter);
        expect(eq(counter.rectangles, 3));
        expect(eq(counter.lines, 2));
        expect(eq(counter.points, 4));

        auto bindings = canvas->bindingRequirements();
        expect(eq(bindings.size(), std::size_t{5})) << fatal;
        expect(bindings[0].path == "teapot.name" && bindings[0].type == BindingType::text);
        expect(bindings[1].path == "renamePlanet" && bindings[1].type == BindingType::event);
        expect(bindings[2].path == "teapot.price" && bindings[2].type == BindingType::list);
        expect(bindings[3].path == "teapot.price[].x" && bindings[3].type == BindingType::number);
        expect(bindings[4].path == "teapot.price[].y" && bindings[4].type == BindingType::number);
        expect(eq(bindings[4].source.line, std::size_t{17}));
    };

    "constructs visitable Canvas nodes in C++"_test = [] {
        Canvas canvas;
        auto& rect = canvas.add<Rectangle>();
        auto& label = rect.add<Text>();
        label.content = "Hello ${model.name}";
        auto& line = rect.add<Polyline>();
        auto& point = line.add<Point>();
        point.listBinding = "model.points";
        point.position = Coordinates{std::string("x"), 2.0f};

        Counter counter;
        canvas.accept(counter);
        expect(eq(counter.rectangles, 1));
        expect(eq(counter.lines, 1));
        expect(eq(counter.points, 1));
        auto bindings = canvas.bindingRequirements();
        expect(eq(bindings.size(), std::size_t{3})) << fatal;
        expect(bindings[2].path == "model.points[].x");
    };

    "reads current properties, lists and handlers from PropertyBag"_test = [] {
        PropertyBag app;
        auto update = [&] { app.set("name", "new"); };
        app.set("name", "old").set("points", std::vector{PointModel{2}, PointModel{7}})
           .setEventHandler("rename", update);

        expect(toString(property(app, "name")) == "old");
        auto points = property(app, "points").elements();
        expect(eq(points.size(), std::size_t{2})) << fatal;
        expect(eq(toInt(points[0]), std::int64_t{2}));
        expect(eq(toFloat(points[1]), 7.0));
        expect(toString(points[1]) == "point 7");
        eventHandler(app, "rename")();
        expect(toString(property(app, "name")) == "new");
        expect(!property(app, "missing"));
        expect(throws<std::invalid_argument>([&] { toFloat(property(app, "name")); }));
    };

    "adapts application types with free functions"_test = [] {
        AppModel app{{3}};
        auto root = PropertyValue::borrow(app);
        expect(eq(toInt(property(root, "point")), std::int64_t{3}));
        app.point.coordinate = 4;
        expect(toString(property(root, "point")) == "point 4");

        static_assert(std::same_as<hotfish::DynamicStruct, hotfish::DynamicGLSLStruct>);
    };
}
