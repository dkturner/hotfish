// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/canvas.hpp>
#include <hotfish/dynstruct.hpp>

#include "../hotfish/canvas_graphemes.hpp"
#include "../hotfish/canvas_grid.hpp"
#include "../hotfish/canvas_markdown.hpp"
#include "../hotfish/canvas_plot.hpp"
#include "ut.hpp"

#include <fstream>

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

struct EditableModel {
    std::string name;
};

std::string_view property(const EditableModel& model, std::string_view name) {
    if (name != "name")
        throw std::invalid_argument("unknown property");
    return model.name;
}

void setProperty(EditableModel& model, std::string_view name, std::string_view text) {
    if (name != "name")
        throw std::invalid_argument("unknown property");
    model.name = text;
}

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
    Canvas canvas;
    canvas.virtualSize = {320, 180};
    canvas.opacity = 0.5f;
    auto& rectangle = canvas.add<Rectangle>();
    rectangle.position = Coordinates{-100.0f, 20.0f};
    rectangle.size = Coordinates{-20.0f, 30.0f};
    rectangle.style.cornerRadius = 6;
    rectangle.style.backgroundGradient = LinearGradient{{0, 1, 1, 1}, {0, 0, 1, 1}, 135};
    rectangle.style.boxShadows = std::vector<BoxShadow>{
        {{0, 4}, 8, -1, {0, 0, 0, 0.6f}},
        {{0, 1}, 2, 0, {1, 1, 1, 0.5f}, true},
    };
    auto& label = rectangle.add<Text>();
    label.content = "${name}";
    label.style.fontFamilies = {"Missing", "Sample Face", "Open Sans"};
    auto& plain = canvas.add<Text>();
    plain.content = "Default atlas";
    plain.position = Coordinates{20.0f, 60.0f};
    plain.size = Coordinates{200.0f, 30.0f};
    PropertyBag root;
    root.set("name", "Canvas").set("inputBottom", -50).set("inputRight", -100);
    auto& input = canvas.add<TextInput>();
    input.position = Coordinates{20.0f, std::string("inputBottom")};
    input.size = Coordinates{std::string("inputRight"), 30.0f};
    input.valueBinding = "name";
    auto& slider = canvas.add<Slider>();
    slider.position = Coordinates{240.0f, 70.0f};
    slider.size = Coordinates{24.0f, 96.0f};
    slider.orientation = Slider::Orientation::vertical;
    slider.value = 0.5f;
    auto& panel = canvas.add<ScrollPanel>();
    panel.position = Coordinates{20.0f, 100.0f};
    panel.size = Coordinates{195.0f, 50.0f};
    panel.contentSize = Coordinates{195.0f, 120.0f};
    auto& button = panel.add<Button>();
    button.size = Coordinates{90.0f, 30.0f};
    button.label = "Reset";
    auto& checkbox = panel.add<Checkbox>();
    checkbox.position = Coordinates{10.0f, 35.0f};
    checkbox.size = Coordinates{115.0f, 30.0f};
    checkbox.label = "Checked";
    checkbox.checked = true;
    auto& grid = canvas.add<Grid>();
    grid.position = Coordinates{78.0f, 66.0f};
    grid.size = Coordinates{136.0f, 30.0f};
    grid.columns = {{GridTrack::Kind::automatic, 0}, {GridTrack::Kind::fraction, 1}};
    grid.rows = {{GridTrack::Kind::fixed, 30}};
    grid.gap = {4, 0};
    grid.add<Text>().content = "${name}";
    grid.add<Button>().label = "Reset";

    const std::filesystem::path assets(HOTFISH_CANVAS_TEST_FONTS);
    const auto image = assets / "OpenSans-Regular.png", metrics = assets / "OpenSans-Regular.json";
    canvas.addFont("Sample Face", image, metrics);
    auto render = [&](int level, auto&&... fontSources) {
        auto* pass = window->addRenderPass(level);
        auto& scene = *pass->addSubpass();
        auto& layer = *pass->addSubpass();
        auto& composite = *pass->addSubpass();
        CanvasRenderer renderer(canvas, *window, scene, layer, composite, fontSources...);
        window->pollEvents();
        DrawScope scope(window.get());
        DrawContext& frame = *scope;
        renderer.update(frame, root);
        frame.renderPass(pass);
        renderer.draw(frame);
        scope.present();
        window->waitIdle();
    };
    render(0);
    render(MSAA_8X);
    render(0, image, metrics);
    std::ifstream atlasStream(image, std::ios::binary), metricsStream(metrics);
    render(0, atlasStream, metricsStream);

    CanvasRenderer automatic(canvas, *window, MSAA_4X);
    auto* pass = automatic.renderPass();
    if (pass->subpassCount() != 3 || pass->getSubpass(0) != automatic.sceneSubpass())
        throw std::logic_error("automatic Canvas pass must start with its scene subpass");
    auto pipeline = window->addPipeline();
    pipeline->vertexShader(R"(#version 450
        void main() {
            const vec2 corners[3] = vec2[3](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
            gl_Position = vec4(corners[gl_VertexIndex], 0, 1);
        })");
    pipeline->fragmentShader(R"(#version 450
        layout(location=0) out vec4 color;
        void main() { color = vec4(0.25, 0.5, 0.75, 1); }
        )");
    auto* background = pipeline->attach(pass);
    window->pollEvents();
    DrawScope scope(window.get());
    DrawContext& frame = *scope;
    automatic.update(frame, root);
    frame.pipeline(background);
    frame.drawVertices(3);
    automatic.draw(frame);
    scope.present();
    window->waitIdle();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--vulkan")
        return testCanvasSubpasses();

    using namespace boost::ut;
    using namespace hotfish::canvas;
    using hotfish::canvas::detail::PlotDomain;
    using hotfish::canvas::detail::PlotScale;

    "lays out each Canvas axis from the selected container edge"_test = [] {
        using hotfish::canvas::detail::edgePosition;
        using hotfish::canvas::detail::layoutSpan;
        expect(layoutSpan(0, 320, -10, 100) == std::array{210.0f, 310.0f});
        expect(layoutSpan(0, 180, -10, 50) == std::array{120.0f, 170.0f});
        expect(layoutSpan(0, 320, 10, -10) == std::array{10.0f, 310.0f});
        expect(layoutSpan(0, 180, -10, 20) == std::array{150.0f, 170.0f});
        expect(layoutSpan(40, 240, -20, -15) == std::array{55.0f, 220.0f});
        expect(layoutSpan(40, 240, -20, std::nullopt) == std::array{40.0f, 220.0f});
        expect(layoutSpan(40, 240, 15, std::nullopt) == std::array{55.0f, 240.0f});
        expect(layoutSpan(40, 240, 15, 30) == std::array{55.0f, 85.0f});
        expect(layoutSpan(40, 240, 0, 0) == std::array{40.0f, 40.0f});
        expect(layoutSpan(40, 60, 15, -10) == std::array{55.0f, 50.0f});
        expect(edgePosition(40, 240, -15) == 225.0f);
        expect(edgePosition(40, 240, 15) == 55.0f);
    };

    "reserves explicit grid placements and sizes fixed, auto, and fraction tracks"_test = [] {
        using hotfish::canvas::detail::arrangeGrid;
        using hotfish::canvas::detail::sizeGridAxis;
        using Kind = GridTrack::Kind;
        Grid grid;
        grid.columns = {{Kind::fixed, 40}, {Kind::automatic, 0}, {Kind::fraction, 1}, {Kind::fraction, 2}};
        grid.gap = {5, 3};
        grid.add<Text>();
        grid.add<Text>().gridColumn.span = 2;
        auto& reserved = grid.add<Text>();
        reserved.gridColumn = {1, 2};
        reserved.gridRow = {1, 1};
        grid.add<Text>().gridRow.start = 2;
        grid.add<Text>().gridColumn.start = 4;
        const auto arrangement = arrangeGrid(grid);
        expect(arrangement.count == std::array<std::size_t, 2>{4, 2});
        expect(arrangement.cells[0].start == std::array<std::size_t, 2>{2, 0});
        expect(arrangement.cells[1].start == std::array<std::size_t, 2>{1, 1});
        expect(arrangement.cells[2].start == std::array<std::size_t, 2>{0, 0});
        expect(arrangement.cells[3].start == std::array<std::size_t, 2>{0, 1});
        expect(arrangement.cells[4].start == std::array<std::size_t, 2>{3, 0});
        const auto axis = sizeGridAxis(grid, arrangement, 0, 220.0f, [](auto item, auto) {
            return item == 2 ? 90.0f : 0.0f;
        });
        expect(axis.starts == std::vector{0.0f, 45.0f, 95.0f, 140.0f});
        expect(axis.ends == std::vector{40.0f, 90.0f, 135.0f, 220.0f});
    };

    "maps slider positions to normalized values in both orientations"_test = [] {
        using hotfish::canvas::detail::SliderRange;
        const SliderRange horizontal{10, 110}, vertical{110, 10};
        expect(horizontal.value(-5) == 0.0f && horizontal.value(140) == 1.0f);
        expect(vertical.value(-5) == 1.0f && vertical.value(140) == 0.0f);
        expect(horizontal.value(35) == 0.25f && vertical.value(85) == 0.25f);
        expect(horizontal.position(0.25f) == 35.0f && vertical.position(0.25f) == 85.0f);
    };

    "scales fractional and signed plot ticks without noisy labels"_test = [] {
        const PlotScale fractional({0, 2.5}, 6);
        expect(eq(fractional.ticks.size(), std::size_t{6})) << fatal;
        expect(fractional.ticks[1].label == "0.5");
        expect(fractional.ticks.back().label == "2.5");
        const PlotScale signedScale({-3, 3}, 7);
        expect(signedScale.position(0) == 0.5f);
        expect(std::ranges::any_of(signedScale.ticks, [](const auto& tick) { return tick.label == "0"; }));
        const PlotScale steps({0, 196}, 8);
        expect(std::ranges::any_of(steps.ticks, [](const auto& tick) { return tick.label == "120"; }));
    };

    "provides finite plot axes for empty and constant series"_test = [] {
        PlotDomain domain;
        domain.include(std::numeric_limits<double>::quiet_NaN());
        const PlotScale empty(domain, 5);
        expect(empty.ticks.front().label == "0" && empty.ticks.back().label == "1");
        domain.include(42);
        const PlotScale constant(domain, 5);
        expect(constant.position(42) > 0 && constant.position(42) < 1);
    };

    "rounds population and year axes to useful endpoint ticks"_test = [] {
        const PlotScale years({2026, 2031}, 8);
        expect(years.ticks.front().label == "2026");
        expect(years.ticks.back().label == "2031");
        for (int count : {5, 6, 8}) {
            const PlotScale population({0, 17823}, count);
            expect(population.ticks.back().value == 18000);
            expect(population.ticks.back().label == "18000");
            expect(population.position(17823) < 1);
        }
    };

    "merges sparse category orders and keeps conflicting orders deterministic"_test = [] {
        using hotfish::canvas::detail::mergePlotCategories;
        expect(mergePlotCategories({{"Young", "Older"}, {"Adult", "Older"}, {"Young", "Adult"}},
                                   {"Unknown"}) == std::vector<std::string_view>{"Young", "Adult", "Older", "Unknown"});
        expect(mergePlotCategories({{"A", "B", "A"}, {"B", "A"}}) == std::vector<std::string_view>{"A", "B"});
        const PlotScale ages({"Young", "Adult", "Older"}, true);
        expect(ages.ticks.front().label == "Older" && ages.ticks.back().label == "Young");
        expect(ages.ticks.front().position > 0 && ages.ticks.back().position < 1);
    };

    "stacks positive and negative bars independently"_test = [] {
        hotfish::canvas::detail::PlotStack stack;
        expect(stack.add(6) == std::array{0.0, 6.0});
        expect(stack.add(-7) == std::array{0.0, -7.0});
        expect(stack.add(2) == std::array{6.0, 8.0});
        expect(stack.add(-4) == std::array{-7.0, -11.0});
    };

    "stacks area bands at shared positions using separate signed baselines"_test = [] {
        const auto bands = hotfish::canvas::detail::stackPlotAreas({
            {{0, 4}, {2, 8}}, {{1, 2}, {2, 2}}, {{0, -3}, {2, -7}}, {{1, -2}, {2, -2}}
        });
        expect(eq(bands[1].size(), std::size_t{1})) << fatal;
        expect(eq(bands[3].size(), std::size_t{1})) << fatal;
        expect(bands[1][0].base == std::array{6.0, 8.0});
        expect(bands[1][0].top == std::array{8.0, 10.0});
        expect(bands[3][0].base == std::array{-5.0, -7.0});
        expect(bands[3][0].top == std::array{-7.0, -9.0});
        expect(bands[3][0].negative);
    };

    "splits stacked areas at zero crossings and explicit data gaps"_test = [] {
        const auto missing = std::numeric_limits<double>::quiet_NaN();
        const auto bands = hotfish::canvas::detail::stackPlotAreas({
            {{0, -2}, {2, 2}, {3, missing}, {4, 4}, {5, 4}}, {{0, 1}, {5, 1}}
        });
        expect(eq(bands[0].size(), std::size_t{3})) << fatal;
        expect(eq(bands[1].size(), std::size_t{4})) << fatal;
        expect(bands[0][0].negative && !bands[0][1].negative);
        expect(bands[0][0].end == 1 && bands[0][1].start == 1);
        expect(bands[1][1].base == std::array{0.0, 2.0});
        expect(bands[1][2].start == 2 && bands[1][2].end == 4);
        expect(bands[1][2].base == std::array{0.0, 0.0});
        expect(bands[1][3].top == std::array{5.0, 5.0});
    };

    "applies CSS by series name and sign"_test = [] {
        PlotSeries bar;
        bar.classes = {"population"};
        const Color red{1, 0, 0, 1}, green{0, 1, 0, 1}, blue{0, 0, 1, 1};
        const std::array rules{
            StyleRule{.style = {.background = green}, .tagName = "bar", .seriesName = "Group A"},
            StyleRule{.className = "population", .style = {.background = blue}},
            StyleRule{.style = {.background = red}, .negative = true},
        };
        auto style = [&](std::string_view name, bool negative) {
            return hotfish::canvas::detail::resolveStyle(bar, "bar", {}, rules, false, false, false, true, {}, name, negative);
        };
        expect(style("Group A", false).background == green);
        expect(style("Group B", false).background == blue);
        expect(style("Group A", true).background == red);
    };

    "loads the Canvas sample with typed binding requirements"_test = [] {
        auto canvas = Canvas::load(std::filesystem::path(HOTFISH_CANVAS_TEST_ASSETS) / "canvas-ui.xml");
        expect(canvas->scale == Scale::bestfit);
        expect(canvas->opacity > 0 && canvas->opacity < 1);
        Counter counter;
        canvas->accept(counter);
        expect(counter.rectangles >= 3);
        expect(counter.lines >= 2);

        auto bindings = canvas->bindingRequirements();
        expect(eq(bindings.size(), std::size_t{5})) << fatal;
        expect(bindings[0].path == "teapot.name" && bindings[0].type == BindingType::text);
        expect(bindings[1].path == "renamePlanet" && bindings[1].type == BindingType::event);
        expect(bindings[2].path == "teapot.price" && bindings[2].type == BindingType::list);
        expect(bindings[3].path == "teapot.price[].x" && bindings[3].type == BindingType::number);
        expect(bindings[4].path == "teapot.price[].y" && bindings[4].type == BindingType::number);
        expect(bindings[4].source.line > 0);
    };

    "parses gradient fills and ordered outer and inset shadows"_test = [] {
        auto canvas = Canvas::load(std::filesystem::path(HOTFISH_CANVAS_TEST_ASSETS) / "canvas-ui.xml");
        const auto& rules = canvas->stylesheet;
        auto style = [&](std::string_view className, bool hover = false, bool active = false) -> const Style& {
            for (const auto& rule : rules)
                if (rule.className == className && rule.hover == hover && rule.active == active)
                    return rule.style;
            throw std::runtime_error("missing sample style");
        };
        const auto& header = style("header");
        expect(header.backgroundGradient.has_value()) << fatal;
        expect(eq(header.backgroundGradient->angle, 150.0f));
        expect(header.boxShadows.has_value()) << fatal;
        expect(eq(header.boxShadows->size(), std::size_t{2})) << fatal;
        expect(!header.boxShadows->front().inset);
        expect(eq(header.boxShadows->front().spread, -3.0f));
        expect(header.boxShadows->back().inset);
        expect(style("button", true).backgroundGradient.has_value());
        expect(style("button", false, true).backgroundGradient.has_value());
        const auto& area = style("area");
        expect(area.backgroundGradient.has_value()) << fatal;
        expect(eq(area.backgroundGradient->end[3], 0.0f));
        expect(area.strokeWidth.value_or(1) == 0);
        expect(style("series").strokeWidth.value_or(1) > 1);
    };

    "applies tag rules by type, pointer state and specificity"_test = [] {
        Text label;
        Rectangle rectangle;
        const Color red{1, 0, 0, 1}, blue{0, 0, 1, 1}, white{1, 1, 1, 1}, black{0, 0, 0, 1};
        const std::array rules{
            StyleRule{.className = "label", .style = {.color = black}},
            StyleRule{.className = "label", .hover = true, .style = {.color = white}},
            StyleRule{.hover = true, .style = {.color = blue}, .tagName = "text"},
            StyleRule{.style = {.color = red}, .tagName = "text"},
            StyleRule{.style = {.color = white}, .active = true, .tagName = "text"},
        };
        auto style = [&](const Node& node, std::string_view tag, bool hover, bool active = false) {
            return hotfish::canvas::detail::resolveStyle(node, tag, {}, rules, hover, active);
        };
        expect(style(label, "text", false).color == red);
        expect(style(label, "text", true).color == blue);
        expect(style(label, "text", true, true).color == white);
        expect(!style(rectangle, "rectangle", true).color);
        label.classes.push_back("label");
        expect(style(label, "text", false).color == black);
        expect(style(label, "text", true).color == white);
        label.style.color = red;
        expect(style(label, "text", true).color == red);
    };

    "applies static and bound classes using the current property values"_test = [] {
        Rectangle button;
        button.classes = {"button", "${panelActive}", "tone-${theme.mode}"};
        const Color blue{0, 0, 1, 1};
        const std::array rules{
            StyleRule{.className = "button", .style = {.opacity = 0.6f, .transitionDuration = 0.18f}},
            StyleRule{.className = "active", .style = {.opacity = 1.0f}},
            StyleRule{.className = "strong", .style = {.fontSize = 20.0f}},
            StyleRule{.className = "tone-dark", .style = {.color = blue}},
        };
        PropertyBag data, theme;
        theme.set("mode", "dark");
        data.set("panelActive", " active\tstrong ").set("theme", theme);
        auto style = [&] {
            return hotfish::canvas::detail::resolveStyle(button, "rectangle", {}, rules, false, false, false, true,
                                                        PropertyValue::borrow(data));
        };

        const auto active = style();
        expect(active.opacity == 1.0f);
        expect(active.fontSize == 20.0f);
        expect(active.color == blue);
        data.set("panelActive", "");
        const auto inactive = style();
        expect(inactive.opacity == 0.6f);
        expect(inactive.transitionDuration == 0.18f);
        expect(!inactive.fontSize);
        expect(inactive.color == blue);
    };

    "shares the active class and resolves CSS visibility before transition states"_test = [] {
        using hotfish::canvas::detail::resolveStyle;
        using hotfish::canvas::detail::styledVisibility;
        Button button;
        Rectangle panel;
        button.activeGroup = panel.activeGroup = "view";
        button.activeKey = panel.activeKey = "logs";
        panel.classes = {"panel"};
        const std::array rules{
            StyleRule{.className = "panel", .style = {.visibility = false}},
            StyleRule{.className = "active", .style = {.opacity = 1, .visibility = true}},
            StyleRule{.style = {.visibility = false}, .tagName = "rectangle"},
            StyleRule{.className = "panel", .style = {.opacity = 0}, .visibility = false},
        };
        PropertyBag scope;
        auto model = PropertyValue::borrow(scope);
        expect(styledVisibility(panel, "rectangle", rules, model) == false);
        scope.set("view", "Logs");
        expect(!styledVisibility(button, "button", rules, model).has_value());
        scope.set("view", "logs");
        expect(styledVisibility(panel, "rectangle", rules, model) == true);
        expect(resolveStyle(button, "button", {}, rules, false, false, false, true, model).opacity == 1.0f);
        expect(panel.classes == std::vector<std::string>{"panel"});
        scope.set("view", "settings");
        const auto visible = styledVisibility(panel, "rectangle", rules, model);
        expect(visible == false);
        expect(resolveStyle(panel, "rectangle", {}, rules, false, false, false, visible.value_or(true), model).opacity == 0.0f);
        panel.style.visibility = true;
        expect(styledVisibility(panel, "rectangle", rules, model) == true);
    };

    "selects visibility styles and reverses an in-flight transition"_test = [] {
        using namespace hotfish::canvas::detail;
        using namespace std::chrono_literals;
        const std::array rules{
            StyleRule{.style = {.transitionDuration = 1.0f}, .tagName = "rectangle"},
            StyleRule{.style = {.opacity = 0.0f}, .tagName = "rectangle", .visibility = false},
            StyleRule{.className = "panel", .style = {.translation = std::array{0.0f, -20.0f}},
                      .visibility = false},
        };
        Rectangle panel;
        panel.classes = {"panel"};
        const auto hidden = resolveStyle(panel, "rectangle", {}, rules, false, false, false, false);
        const auto shown = resolveStyle(panel, "rectangle", {}, rules, false, false);
        expect(hidden.opacity == 0);
        expect(hidden.translation == std::array{0.0f, -20.0f});
        expect(shown.transitionDuration == 1);
        expect(!shown.translation && !shown.opacity);

        const Appearance on{}, off{0, {0, -20}};
        const VisibilityTransition::Time start{};
        VisibilityTransition transition{false, off, off};
        expect(!transition.painting(start));
        transition.retarget(true, on, 1, start);
        expect(transition.painting(start));
        const auto half = start + 500ms;
        const Appearance middle{0.5f, {0, -10}};
        expect(transition.sample(half) == middle);
        transition.retarget(false, off, 1, half);
        expect(!transition.visible && transition.painting(half));
        expect(transition.sample(half) == middle);
        expect(transition.painting(half + 999ms));
        expect(!transition.painting(half + 1s));
        expect(transition.sample(half + 1s) == off);
        transition.retarget(true, on, 0, half + 1s);
        expect(transition.sample(half + 1s) == on);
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

    "inherits typography and applies CSS overrides"_test = [] {
        using hotfish::canvas::detail::resolveStyle;
        Style inherited;
        inherited.fontFamilies = {"Interface Serif", "sans-serif"};
        inherited.fontSize = 20;
        inherited.letterSpacing = 1.25f;
        Rectangle panel;
        auto parent = resolveStyle(panel, "rectangle", inherited, {}, false, false);
        Text label;
        label.classes = {"code"};
        const std::array rules{
            StyleRule{.className = "code", .style = {.fontFamilies = {"Interface Mono"}}},
            StyleRule{.hover = true, .style = {.fontSize = 24, .letterSpacing = 0}, .tagName = "text"},
        };
        auto normal = resolveStyle(label, "text", parent, rules, false, false);
        auto hovered = resolveStyle(label, "text", parent, rules, true, false);
        expect(parent.fontFamilies == inherited.fontFamilies);
        expect(normal.fontFamilies == std::vector<std::string>{"Interface Mono"});
        expect(normal.fontSize == 20);
        expect(hovered.fontSize == 24);
        expect(normal.letterSpacing == 1.25f);
        expect(hovered.letterSpacing == 0);
        label.style.fontFamilies = {"Inline"};
        label.style.letterSpacing = -0.75f;
        auto inlineStyle = resolveStyle(label, "text", parent, rules, true, false);
        expect(inlineStyle.fontFamilies == label.style.fontFamilies);
        expect(inlineStyle.letterSpacing == -0.75f);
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

    "writes and dispatches to the selected list item"_test = [] {
        int calls = 0;
        PropertyBag item;
        item.set("name", "old").setEventHandler("select", [&] { ++calls; });
        PropertyBag group, root;
        group.set("people", std::vector{item, item});
        root.set("groups", std::vector{group});
        setProperty(root, "groups[0].people[1].name", "new");
        setProperty(root, "groups[0].people[1].volume", 0.5f);
        setBooleanProperty(root, "groups[0].people[1].enabled", true);
        const auto people = property(property(root, "groups").elements().at(0), "people").elements();
        expect(toString(property(people[0], "name")) == "old");
        expect(toString(property(people[1], "name")) == "new");
        expect(toFloat(property(people[1], "volume")) == 0.5);
        expect(toInt(property(people[1], "enabled")) == 1);
        people[1].clickHandler("select")();
        expect(calls == 1);
        expect(throws<std::out_of_range>([&] { setProperty(root, "groups[9].name", "x"); }));
    };

    "edits nested bindings and preserves independent copies of a bag"_test = [] {
        PropertyBag root;
        PropertyBag user;
        user.set("details", EditableModel{"Before"});
        user.set("volume", 0.25f);
        root.set("user", user);
        auto copy = root;
        setProperty(copy, "user.details.name", "Après");
        const auto read = [](const PropertyBag& bag) {
            return toString(property(property(property(bag, "user"), "details"), "name"));
        };
        expect(read(copy) == "Après");
        expect(read(root) == "Before");
        expect(throws<std::invalid_argument>([&] { setProperty(copy, "user.missing.name", "x"); }));
        expect(read(copy) == "Après");
        float received = 0;
        copy.setEventHandler("changeVolume", [&](float value) { received = value; });
        setProperty(copy, "user.volume", 0.75f);
        changeHandler(copy, "changeVolume")(0.75f);
        expect(received == 0.75f);
        expect(toFloat(property(property(copy, "user"), "volume")) == 0.75);
        expect(toFloat(property(property(root, "user"), "volume")) == 0.25);
    };

    "Canvas stops at extended grapheme boundaries in both directions"_test = [] {
        hotfish::canvas::detail::Graphemes stops;
        stops.reset(U"");
        expect(stops.next(0) == 0_u && stops.previous(0) == 0_u);
        for (std::u32string_view cluster : {U"e\u0301", U"👩🏾\u200d💻", U"🏳️\u200d🌈", U"1\ufe0f\u20e3",
                                            U"🇦🇺", U"\r\n", U"\u1100\u1161\u11a8", U"\u0915\u094d\u0937"}) {
            const auto text = U"a" + std::u32string(cluster) + U"z";
            stops.reset(text);
            const auto end = 1 + cluster.size();
            expect(stops.next(1) == end && stops.previous(end) == 1_u);
            for (size_t i = 2; i < end; ++i) expect(stops.snap(i) == end);
        }
        stops.reset(U"🇦🇺🇳🇿🇫");
        expect(stops.next(0) == 2_u && stops.next(2) == 4_u && stops.next(4) == 5_u);
        stops.reset(U"a\u200db\n\u0301");
        expect(stops.next(0) == 2_u && stops.next(3) == 4_u);
    };

    "hit testing and vertical movement ignore columns inside a cluster"_test = [] {
        hotfish::canvas::detail::Graphemes stops;
        stops.reset(U"x\n👩🏾\u200d💻!");
        const std::array row{0.f, 10.f, 20.f, 30.f, 40.f, 50.f};
        expect(stops.nearest(row, 2, 18) == 2_u);
        expect(stops.nearest(row, 2, 22) == 6_u);
        expect(stops.nearest(row, 2, 49) == 7_u);
    };

    "the caret blinks every half second and restarts after movement or editing"_test = [] {
        using namespace std::chrono_literals;
        hotfish::canvas::detail::TextEditor editor;
        editor.move(0);
        const auto start = editor.blinkStart;
        expect(editor.caretVisible(start + 499ms));
        expect(!editor.caretVisible(start + 500ms));
        expect(editor.caretVisible(start + 1s));
        editor.blinkStart = start - 500ms;
        editor.move(1);
        expect(editor.caretVisible(start));
        editor.blinkStart = start - 500ms;
        std::u32string text = U"a";
        editor.replace(text, U"b");
        expect(editor.caretVisible(start));
    };

    "replaces Unicode selections and clamps after external changes"_test = [] {
        hotfish::canvas::detail::TextEditor editor;
        std::u32string text = U"aé😀z";
        editor.move(3);
        editor.move(1, true);
        expect(editor.replace(text, U"中"));
        expect(text == U"a中z");
        expect(eq(editor.caret, std::size_t{2}));
        editor.clamp(1);
        expect(eq(editor.anchor, std::size_t{1}));
        expect(!editor.replace(text, {}));
    };

    "Markdown toolbar preserves Unicode selections, blank lines and caret positions"_test = [] {
        using hotfish::canvas::detail::TextEditor;
        using hotfish::canvas::detail::toggleEmphasis;
        TextEditor editor;
        std::u32string text = U"abc\n\n東京";
        editor.move(text.size());
        editor.move(0, true);
        toggleEmphasis(editor, text, Emphasis::bold);
        expect(text == U"**abc**\n\n**東京**");
        expect(editor.caret == 2_u && editor.anchor == text.size() - 2);
        toggleEmphasis(editor, text, Emphasis::italic);
        expect(text == U"***abc***\n\n***東京***");
        toggleEmphasis(editor, text, Emphasis::bold);
        expect(text == U"*abc*\n\n*東京*");
        toggleEmphasis(editor, text, Emphasis::italic);
        expect(text == U"abc\n\n東京");
        editor.move(1);
        toggleEmphasis(editor, text, Emphasis::bold);
        expect(editor.caret == 3_u && editor.anchor == 3_u);
        editor.replace(text, U"é");
        expect(text == U"a**é**bc\n\n東京");
        text = U"__été__";
        editor.move(0);
        editor.move(text.size(), true);
        toggleEmphasis(editor, text, Emphasis::bold);
        expect(text == U"été");
    };

    "Markdown emphasis shortcuts act once per modified press"_test = [] {
        using namespace hotfish;
        using namespace hotfish::canvas::detail;
        std::u32string text = U"note";
        TextEditor editor;
        editor.move(text.size(), true);
        KeyEvent event{Key::b, 0, KeyAction::press, {}};
        expect(!markdownShortcut(editor, text, event));
        event.modifiers |= KeyboardModifierState::CONTROL_PRESSED;
        expect(markdownShortcut(editor, text, event));
        for (auto action : {KeyAction::repeat, KeyAction::release}) {
            event.action = action;
            expect(!markdownShortcut(editor, text, event));
        }
        expect(text == U"**note**");
        event = {Key::i, 0, KeyAction::press, KeyboardModifierState(KeyboardModifierState::SUPER_PRESSED)};
        expect(markdownShortcut(editor, text, event));
        event.modifiers |= KeyboardModifierState::ALT_PRESSED;
        expect(!markdownShortcut(editor, text, event));
        expect(text == U"***note***");
    };

    "Markdown styles paired emphasis and headings while retaining source offsets"_test = [] {
        using hotfish::canvas::detail::markdownStyles;
        const std::u32string text = U"# Heading\n**bold and *both*** _italic_ \\*literal*";
        const auto styles = markdownStyles(text);
        expect(styles.size() == text.size());
        expect(styles[text.find(U"Heading")].bold);
        expect(styles[text.find(U"bold")].bold && !styles[text.find(U"bold")].italic);
        expect(styles[text.find(U"both")].bold && styles[text.find(U"both")].italic);
        expect(styles[text.find(U"italic")].italic);
        expect(!styles[text.find(U"literal")].italic);
        expect(!markdownStyles(U"**unfinished")[3].bold);
    };

    "hidden Markdown maps visible characters and edits back to source"_test = [] {
        using namespace hotfish::canvas::detail;
        std::u32string text = U"# été\n**ab** *cd* snake_case \\* **unfinished";
        MarkdownOffsets offsets;
        markdownStyles(text, &offsets);
        std::u32string visible;
        for (auto index : offsets.characters) visible += text[index];
        expect(visible == U"été\nab cd snake_case * **unfinished");
        expect(offsets.source(0) == 2_u);
        expect(offsets.display(text.find(U"ab")) == 4_u);
        TextEditor editor;
        editor.move(text.find(U"ab") + 1);
        editor.move(text.find(U"cd") + 1, true);
        offsets.replace(editor, text, U"x");
        expect(text == U"# été\n**ax***d* snake_case \\* **unfinished");
        text = U"**é**";
        offsets = {};
        markdownStyles(text, &offsets);
        editor.move(3);
        offsets.replace(editor, text, U"\n");
        expect(text == U"**é**\n");
        offsets = {};
        markdownStyles(text, &offsets);
        editor.move(2);
        editor.move(3, true);
        offsets.replace(editor, text, {});
        expect(text == U"\n");
        text.clear();
        editor.move(0);
        toggleEmphasis(editor, text, Emphasis::bold);
        offsets = {};
        markdownStyles(text, &offsets, editor.caret, editor.pendingMarkerWidth);
        expect(offsets.characters.empty());
        expect(offsets.source(0) == 2_u);
    };

    "writes a nested checkbox binding before delivering a Boolean handler"_test = [] {
        PropertyBag root, panel;
        panel.set("enabled", false);
        root.set("panel", panel);
        bool received = false;
        root.setCheckHandler("toggle", [&](bool checked) {
            received = checked;
            expect(toString(property(property(root, "panel"), "enabled")) == "true");
        });
        setBooleanProperty(root, "panel.enabled", true);
        checkHandler(root, "toggle")(true);
        expect(received);
        expect(toString(property(panel, "enabled")) == "false");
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
