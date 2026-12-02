#ifndef INC_HOTFISH_CANVAS_HPP
#define INC_HOTFISH_CANVAS_HPP

#include <hotfish/hotfish.hpp>
#include <hotfish/propertybag.hpp>

#include <array>
#include <filesystem>
#include <optional>
#include <variant>

namespace hotfish::canvas {

enum class Scale { none, bestfit, maxfit };
enum class TextAlign { left, center, right };

using Color = std::array<float, 4>;
using Number = std::variant<float, std::string>; // A constant or a dotted binding path.
using Coordinates = std::array<Number, 2>;

struct Border {
    float width;
    Color color;
};

/// A two-stop gradient. Angles run clockwise from bottom-to-top.
struct LinearGradient {
    Color start, end;
    float angle = 180;
};

struct BoxShadow {
    std::array<float, 2> offset;
    float blur;
    float spread;
    Color color;
    bool inset = false;
};

/// Colors are specified in sRGB. Lengths are in virtual canvas units.
struct Style {
    std::optional<Color> background;
    std::optional<Color> color;
    std::optional<Border> border;
    std::optional<float> cornerRadius;
    std::optional<float> fontSize;
    std::optional<TextAlign> textAlign;
    std::vector<std::string> fontFamilies;
    /// Takes precedence over a solid background when both are set.
    std::optional<LinearGradient> backgroundGradient;
    /// Rectangle shadows listed front to back within the outer and inset groups.
    std::optional<std::vector<BoxShadow>> boxShadows;
    std::optional<float> strokeWidth;
};

struct SourceLocation {
    std::filesystem::path file;
    std::size_t line = 0;
    std::size_t column = 0;
};

enum class BindingType { text, number, list, event };

struct BindingRequirement {
    std::string path;
    BindingType type;
    SourceLocation source;
};

struct Canvas;
struct Rectangle;
struct Text;
struct Polyline;
struct Point;

class NodeVisitor {
public:
    virtual ~NodeVisitor() = default;
    virtual void visit(const Canvas&) {}
    virtual void visit(const Rectangle&) {}
    virtual void visit(const Text&) {}
    virtual void visit(const Polyline&) {}
    virtual void visit(const Point&) {}
};

class Node {
public:
    HOTFISH_PUBLIC Node();
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;
    virtual ~Node() = default;

    std::optional<Coordinates> position;
    std::optional<Coordinates> size;
    std::vector<std::string> classes;
    Style style;
    std::string onClick;
    SourceLocation source;

    std::uint64_t id() const { return nodeId; }
    virtual void accept(NodeVisitor&) const = 0;

private:
    std::uint64_t nodeId;
};

class Container : public Node {
public:
    std::vector<std::unique_ptr<Node>> children;

    template <typename T, typename... Args>
    T& add(Args&&... args) {
        auto node = std::make_unique<T>(std::forward<Args>(args)...);
        auto& result = *node;
        children.push_back(std::move(node));
        return result;
    }
};

struct StyleRule {
    std::string className;
    bool hover = false;
    Style style;
    bool active = false;  ///< The node has pointer capture and the pointer is inside its bounds.
};

struct Canvas final : Container {
    std::array<float, 2> virtualSize{1600, 900};
    Scale scale = Scale::bestfit;
    float opacity = 1;
    std::vector<StyleRule> stylesheet;

    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }

    static HOTFISH_PUBLIC std::unique_ptr<Canvas> load(const std::filesystem::path& xml);
    HOTFISH_PUBLIC std::vector<BindingRequirement> bindingRequirements() const;
};

struct Rectangle final : Container {
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

struct Text final : Node {
    std::string content;
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

struct Polyline final : Container {
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

struct Point final : Node {
    std::string listBinding;
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// GPU renderer for a Canvas. Subpasses are declared before rendering starts.
class CanvasRenderer {
public:
    /// The layer is cleared to transparent black. The destination composites
    /// the layer over the scene. All three subpasses belong to the same pass.
    /// Uses the built-in Open Sans Regular atlas.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, ResourceGroup& resources,
                                  Subpass& scene, Subpass& layer, Subpass& destination);
    /// Uses the supplied MSDF atlas and metrics.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, ResourceGroup& resources,
                                  Subpass& scene, Subpass& layer, Subpass& destination,
                                  const std::filesystem::path& atlasImage,
                                  const std::filesystem::path& atlasMetrics);
    HOTFISH_PUBLIC ~CanvasRenderer();

    /// Process pointer input and evaluate bindings for this frame. Custom
    /// objects may define eventHandler(T&, string_view) returning EventHandler.
    template <typename T>
    void update(DrawContext& frame, T& object) {
        update(frame, PropertyValue::borrow(object), [&object](std::string_view name) -> EventHandler {
            if constexpr (requires { eventHandler(object, name); })
                return eventHandler(object, name);
            return {};
        });
    }

    HOTFISH_PUBLIC void draw(DrawContext& frame);

private:
    using HandlerLookup = std::function<EventHandler(std::string_view)>;
    HOTFISH_PUBLIC void update(DrawContext&, const PropertyValue&, const HandlerLookup&);
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace hotfish::canvas

#endif
