// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Declarative Canvas nodes, styles, and subpass-based 2D rendering.

#ifndef INC_HOTFISH_CANVAS_HPP
#define INC_HOTFISH_CANVAS_HPP

#include <hotfish/hotfish.hpp>
#include <hotfish/propertybag.hpp>

#include <array>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <unordered_map>
#include <variant>

namespace hotfish::scene { class RenderGraph; }

namespace hotfish::canvas {

/// How virtual coordinates are fitted to the window.
enum class Scale {
    none,     ///< Use window content coordinates at the top-left.
    bestfit,  ///< Center and scale uniformly so the entire canvas fits.
    maxfit,   ///< Center and scale uniformly to fill the window, cropping the excess.
};
/// Shape of a rectangle corner within its corner radius.
enum class CornerShape { round, bevel };

/// Horizontal alignment of text within its node.
enum class TextAlign {
    left,   ///< Align text to the left edge of the node.
    center, ///< Center text horizontally within the node.
    right   ///< Align text to the right edge of the node.
};

/// Soft wrapping of text to its element width.
enum class TextWrap { nowrap, wrap };

/// Vertical placement of a text block within its element.
enum class VerticalAlignment { top, center, bottom };

/// Red, green, blue, and alpha components in the range zero to one, with sRGB color channels.
using Color = std::array<float, 4>;
/// Scalar literal or dotted path to a number in the binding source.
using Number = std::variant<float, std::string>;
/// Horizontal and vertical values in virtual canvas coordinates.
using Coordinates = std::array<Number, 2>;
using Boolean = std::variant<bool, std::string>; ///< A Boolean literal or dotted binding path.
using Visibility = Boolean; ///< A literal or a dotted visibility binding path.

/// A solid rectangle border.
struct Border {
    float width;  ///< Border width in virtual canvas units.
    Color color;  ///< Border color in sRGB.
};

/// A two-stop gradient. Angles run clockwise from bottom-to-top.
struct LinearGradient {
    Color start;        ///< Start color in sRGB.
    Color end;          ///< End color in sRGB.
    float angle = 180;  ///< Gradient direction in degrees.
};

/// A two-stop circular gradient measured in virtual canvas units.
struct RadialGradient {
    Color start, end; ///< Colors at the center and ending circle, in sRGB.
    std::array<float, 2> center{0.5f, 0.5f}; ///< Center as fractions of the background box.
    bool closestSide = false; ///< End at the closest side instead of the farthest corner.
};

/// A shadow painted inside or outside a rectangle.
struct BoxShadow {
    std::array<float, 2> offset;  ///< Horizontal and vertical shadow offset.
    float blur;                 ///< Shadow blur radius.
    float spread;               ///< Expansion or contraction of the shadow.
    Color color;                ///< Shadow color in sRGB.
    bool inset = false;          ///< Paint the shadow inside the rectangle.
};

/// Colors are specified in sRGB. Lengths are in virtual canvas units.
struct Style {
    std::optional<Color> background;      ///< Solid background or polyline fill.
    std::optional<Color> color;           ///< Text or polyline stroke color.
    std::optional<Border> border;         ///< Rectangle border.
    std::optional<float> cornerRadius;    ///< Rectangle corner radius.
    std::optional<float> fontSize;        ///< Text size. Defaults to 12 virtual canvas units.
    std::optional<TextAlign> textAlign;   ///< Horizontal text alignment.
    std::vector<std::string> fontFamilies; ///< Inherited list of font family names in glyph fallback order.
    /// Takes precedence over a solid background when both are set.
    std::optional<LinearGradient> backgroundGradient;
    /// Rectangle shadows listed front to back within the outer and inset groups.
    std::optional<std::vector<BoxShadow>> boxShadows;
    std::optional<float> strokeWidth;     ///< Polyline stroke width.
    std::optional<float> letterSpacing;   ///< Inherited extra space between glyphs in virtual canvas units. Defaults to zero.
    std::optional<float> opacity;         ///< Alpha multiplier for this element and its children, from zero to one.
    std::optional<std::array<float, 2>> translation; ///< Horizontal and vertical offsets in virtual canvas units.
    std::optional<float> transitionDuration; ///< Time in seconds to animate opacity and translation changes.
    std::optional<bool> visibility; ///< Override the element's visibility, including whether it receives input.

    std::optional<RadialGradient> radialGradient; ///< Circular fill, taking precedence over other backgrounds.
    std::optional<CornerShape> cornerShape; ///< Rectangle corner shape. Defaults to round.
    std::optional<TextWrap> textWrap; ///< Inherited soft wrapping mode for text. Defaults to nowrap.
    std::optional<VerticalAlignment> verticalAlignment; ///< Vertical placement of text. Defaults to center.
    std::optional<bool> pointerEvents; ///< Inherited pointer targeting (auto or none). Defaults to auto.
    bool hasBackground() const { return background || backgroundGradient || radialGradient; }

    /// Parse a list of CSS declarations for one element. Use source for diagnostics.
    static HOTFISH_PUBLIC Style parse(std::string_view css, const std::filesystem::path& source = {});
    /// Load a list of CSS declarations for one element from a file.
    static HOTFISH_PUBLIC Style load(const std::filesystem::path& css);
};

/// Location of a declaration in a Canvas source file.
struct SourceLocation {
    std::filesystem::path file;  ///< Path to the source file.
    std::size_t line = 0;        ///< One-based line number when known.
    std::size_t column = 0;      ///< One-based column number when known.
};

/// Kind of value or handler required by a Canvas binding.
enum class BindingType {
    text,    ///< Text interpolation or the value of an editable field.
    number,  ///< Numeric coordinate, size component, or slider value.
    list,    ///< Ordered items used by a plot or to repeat a polyline point.
    event,   ///< Callback associated with a named event.
    boolean, ///< A Boolean value such as visibility or a checkbox state.
    formatter, ///< A function mapping a numeric axis tick to text.
    changeEvent, ///< Slider movement callback receiving a float in the range zero to one.
    checkEvent ///< Checkbox change callback receiving the new Boolean state.
};

/// A binding required by a Canvas and where it was declared.
struct BindingRequirement {
    std::string path;       ///< Dotted binding path or event name.
    BindingType type;       ///< Expected binding type.
    SourceLocation source; ///< Location of the declaration.
    bool writable = false; ///< The Canvas can write the edited value back to this binding.
};

struct Canvas;
struct Image;
struct Rectangle;
struct Text;
struct TextInput;
struct Slider;
struct Button;
struct Checkbox;
struct ScrollPanel;
struct Grid;
struct Polyline;
struct Point;
struct Plot;
struct PlotAxis;
struct PlotSeries;
namespace detail { struct FontData; }

/// Dispatches Canvas node types to optional callbacks. Callbacks choose whether to visit children.
class NodeVisitor {
public:
    virtual ~NodeVisitor() = default;
    /// Visit the root of the Canvas tree.
    virtual void visit(const Canvas&) {}
    /// Visit a rectangular container.
    virtual void visit(const Rectangle&) {}
    /// Visit a text label.
    virtual void visit(const Text&) {}
    /// Visit a polyline and access its point children.
    virtual void visit(const Polyline&) {}
    /// Visit a polyline vertex.
    virtual void visit(const Point&) {}
    /// Visit an editable text field.
    virtual void visit(const TextInput&) {}
    /// Visit a plot and access its axes and series.
    virtual void visit(const Plot&) {}
    /// Visit a numeric plot axis.
    virtual void visit(const PlotAxis&) {}
    /// Visit one layer of plot marks.
    virtual void visit(const PlotSeries&) {}
    /// Visit a slider control.
    virtual void visit(const Slider&) {}
    /// Visit a push button.
    virtual void visit(const Button&) {}
    /// Visit a checkbox.
    virtual void visit(const Checkbox&) {}
    /// Visit a scrollable container.
    virtual void visit(const ScrollPanel&) {}
    /// Visit a grid container.
    virtual void visit(const Grid&) {}
    /// Visit a bitmap image.
    virtual void visit(const Image&) {}
};

/// The placement of a grid child along one axis.
struct GridPlacement {
    std::optional<std::size_t> start; ///< One-based track index. Omit for automatic placement.
    std::size_t span = 1;             ///< Number of consecutive tracks to occupy.
};

/// Base class for an element in a Canvas tree.
class Node {
public:
    /// Create a node with a unique identity within the process.
    HOTFISH_PUBLIC Node();
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;
    virtual ~Node() = default;

    /// Position relative to the parent's left or top edge, or to its right or bottom edge for negative coordinates.
    std::optional<Coordinates> position;
    /// Extent from each position anchor. A negative value is an inset from the opposite parent edge.
    /// Omit the size to extend to the opposite edges.
    std::optional<Coordinates> size;
    /// XML value templates for attributes resolved separately for each instance.
    std::map<std::string, std::string, std::less<>> attributeBindings;
    std::filesystem::path assetDirectory; ///< Base directory for bound XML asset paths.
    std::string recordKey; ///< Optional item-relative path to a unique, stable key within the list.
    std::string listBinding; ///< Repeat this subtree for each item at this binding path (except the root).
    std::vector<std::string> classes;   ///< Stylesheet classes, with optional `${path}` text bindings.
    Style style;                        ///< Inline style for the element.
    std::string onClick;                 ///< Named event fired if the pointer is released inside after pressing here.
    SourceLocation source;              ///< Location of the element declaration, when loaded from XML.
    Visibility visibility = true;       ///< Show or hide this element using a literal or a binding path.
    std::string activeGroup;             ///< Dotted path to the shared selection value, without the `${}` delimiters.
    std::string activeKey;               ///< Literal key that gives this element the active class when selected.
    GridPlacement gridColumn;            ///< Horizontal placement when this node is a direct child of a grid.
    GridPlacement gridRow;               ///< Vertical placement when this node is a direct child of a grid.

    /// Get the identifier assigned to this node when it was created.
    std::uint64_t id() const { return nodeId; }
    /// Dispatch this element to the matching overload on the visitor.
    virtual void accept(NodeVisitor&) const = 0;

private:
    std::uint64_t nodeId;
};

/// A Canvas element that owns an ordered collection of child nodes.
class Container : public Node {
public:
    /// Child nodes in tree order.
    std::vector<std::unique_ptr<Node>> children;

    /// Construct and append a child node.
    template <typename T, typename... Args>
    T& add(Args&&... args) {
        auto node = std::make_unique<T>(std::forward<Args>(args)...);
        auto& result = *node;
        children.push_back(std::move(node));
        return result;
    }
};

/// A stylesheet rule for a tag or class, with an optional input or visibility state.
struct StyleRule {
    std::string className;  ///< Class name matched by the rule.
    bool hover = false;     ///< Restrict the rule to elements under the pointer.
    Style style;            ///< Style applied when the rule matches.
    bool active = false;  ///< The node has pointer capture and the pointer is inside its bounds.
    std::string tagName;    ///< Element tag matched when the class name is empty.
    bool focus = false;    ///< Restrict the rule to the node with keyboard focus.
    std::optional<bool> visibility; ///< Restrict the rule to visible or hidden elements.
    std::optional<std::string> seriesName; ///< Restrict the rule to a named plot series.
    bool negative = false; ///< Restrict the rule to negative plot values.
    bool checked = false;  ///< Restrict the rule to checked checkboxes.
    bool disabled = false; ///< Restrict the rule to disabled buttons or checkboxes.
};

/// The root of a declarative 2D overlay tree.
struct Canvas final : Container {
    std::array<float, 2> virtualSize{1600, 900};  ///< Width and height in virtual canvas units.
    Scale scale = Scale::bestfit;                ///< How the virtual canvas fits the window.
    float opacity = 1;                           ///< Opacity of the whole overlay when composited, from zero to one.
    std::vector<StyleRule> stylesheet;           ///< Rules in stylesheet order.

    /// Dispatch the root Canvas to the visitor.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }

    /// Load a Canvas tree from XML, including any referenced stylesheet.
    static HOTFISH_PUBLIC std::unique_ptr<Canvas> load(const std::filesystem::path& xml);
    /// Load a Canvas tree from XML and use the given CSS file in place of any XML stylesheet reference.
    static HOTFISH_PUBLIC std::unique_ptr<Canvas> load(
        const std::filesystem::path& xml, const std::filesystem::path& css);
    /// Parse XML in memory. Resolve referenced stylesheets relative to source, the XML filename.
    /// When supplied, stylesheet gives the CSS text and takes precedence over the XML reference.
    static HOTFISH_PUBLIC std::unique_ptr<Canvas> parse(
        std::string_view xml, const std::filesystem::path& source = {},
        std::optional<std::string_view> stylesheet = std::nullopt);
    /// Register or replace a font family from an MSDF image and matching JSON metrics file.
    /// Family names are matched without regard to ASCII case. The stream overload accepts the same data.
    HOTFISH_PUBLIC void addFont(std::string_view family, const std::filesystem::path& atlasImage,
                               const std::filesystem::path& atlasMetrics);
    /// Register or replace a font family by reading its MSDF image and JSON metrics from streams.
    /// The streams are consumed during the call.
    HOTFISH_PUBLIC void addFont(std::string_view family, std::istream& atlasImage, std::istream& atlasMetrics);
    /// List the values and events required by bindings in the tree.
    HOTFISH_PUBLIC std::vector<BindingRequirement> bindingRequirements() const;

private:
    std::unordered_map<std::string, std::shared_ptr<const detail::FontData>> fonts;
    friend class CanvasRenderer;
};

/// A rectangle that can be painted and contain other elements.
struct Rectangle final : Container {
    /// Dispatch this rectangle to the visitor.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A bitmap displayed within its layout bounds.
struct Image final : Node {
    std::filesystem::path src;      ///< Path to the image file. XML paths resolve relative to the document.
    std::optional<std::array<uint32_t, 4>> srcBB; ///< Source x, y, width and height in pixels from the top left. Defaults to the full bitmap.
    Scale scale = Scale::bestfit;   ///< How the image fits its bounds.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A color override for a range of UTF-8 bytes in a text element's content.
struct TextSpan {
    std::size_t start, end; ///< Inclusive start and exclusive end in the source text.
    Color color; ///< Foreground color in sRGB.
    std::string colorTemplate; ///< Optional foreground color with text bindings.
};

/// A repeated inline span, in UTF-8 byte offsets into the label content.
struct TextRepeat {
    std::size_t start, end;
    std::string listBinding;
    std::vector<TextRepeat> children;
};

/// A text element that can interpolate binding values and paint inline colors.
struct Text final : Node {
    std::string content;  ///< Literal text with optional `${path}` binding expressions.
    std::vector<TextRepeat> repeats; ///< Nested repeated ranges from XML spans.
    std::vector<TextSpan> spans; ///< Ordered, non-overlapping color overrides in content.
    /// Dispatch this text label to the visitor.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// An editable text field backed by a writable UTF-8 binding.
struct TextInput final : Node {
    enum class Mode { singleLine, multiline, markdown };
    std::string valueBinding; ///< Dotted path to the text property, without the `${}` delimiters.
    std::string placeholder;  ///< Text shown while the bound value is empty.
    Mode mode = Mode::singleLine; ///< Multiline modes wrap text. Markdown styles the source in place.
    Boolean hideMarks = false; ///< Hide recognized Markdown delimiters, optionally following a Boolean binding.
    /// Dispatch this text field to the visitor.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A control for choosing a value in the range zero to one.
struct Slider final : Node {
    enum class Orientation { horizontal, vertical };
    Orientation orientation = Orientation::horizontal; ///< Values increase to the right or upward.
    Number value = 0.0f; ///< Initial literal value or dotted path to a numeric binding.
    std::string onChange; ///< Named callback invoked when the user changes the value.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// Inline emphasis applied by a Markdown toolbar button.
enum class Emphasis { none, bold, italic };

/// A button activated by a click or the keyboard.
struct Button final : Node {
    std::string label; ///< Caption with optional text bindings.
    Boolean disabled = false; ///< Disable activation and keyboard focus.
    Emphasis format = Emphasis::none; ///< Markdown formatting applied by this button.
    std::string targetBinding; ///< Text binding of the Markdown editor controlled by a formatting button.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A checkbox that edits a Boolean value.
struct Checkbox final : Node {
    std::string label; ///< Caption with optional text bindings.
    Boolean checked = false; ///< Initial literal or dotted path to a Boolean binding.
    Boolean disabled = false; ///< Disable activation and keyboard focus.
    std::string onChange; ///< Named callback invoked with the new checked state.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A clipped viewport whose children scroll in either direction.
struct ScrollPanel final : Container {
    std::optional<Coordinates> contentSize; ///< Scrollable width and height. Omit to infer from child bounds.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A fixed, content-sized, or flexible grid track.
struct GridTrack {
    enum class Kind { fixed, automatic, fraction };
    Kind kind = Kind::automatic; ///< Sizing method for this track.
    float value = 0;             ///< Length in virtual units for fixed tracks or weight for fraction tracks.
};

/// A container that assigns its children row-and-column coordinate spaces.
struct Grid final : Container {
    std::vector<GridTrack> columns{{GridTrack::Kind::fraction, 1}}; ///< Columns from left to right.
    std::vector<GridTrack> rows; ///< Rows from top to bottom. Implicit tracks are content-sized.
    std::array<float, 2> gap{}; ///< Horizontal and vertical space between tracks, in virtual units.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// An ordered sequence of straight or Bézier segments with an optional fill.
struct Polyline final : Container {
    /// Dispatch this polyline to the visitor.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A polyline vertex, optionally evaluated for each item in a list.
struct Point final : Node {
    std::optional<Coordinates> handleIn;  ///< Incoming Bézier control point offset from this anchor in virtual units.
    std::optional<Coordinates> handleOut; ///< Outgoing Bézier control point offset from this anchor in virtual units.
    /// Dispatch this point to the visitor.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A chart whose axes and marks refer to fields in an ordered list of records.
struct Plot final : Container {
    std::string dataBinding; ///< Dotted path to the list, without the `${}` delimiters.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// A numeric axis whose extent and tick spacing are computed from the data.
struct PlotAxis final : Node {
    enum class Dimension { x, y };
    Dimension dimension = Dimension::x;
    std::string sourceBinding; ///< Dotted path relative to a record used to extend the axis domain.
    std::optional<std::string> label; ///< Axis title. Defaults to X or Y.
    std::string formatterBinding; ///< Dotted path to a tick formatter in the renderer's binding data.
    std::function<std::string(double)> formatter; ///< Direct tick formatter. Takes precedence over the binding.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// One layer of marks, rendered in the order in which it appears in the plot.
struct PlotSeries final : Node {
    enum class Kind { line, area, scatter, bar, column, pie };
    Kind kind = Kind::line;
    std::array<std::string, 2> fields; ///< X and Y fields, or category and weight for a pie, relative to each record.
    std::string label; ///< Tooltip with optional `${path}` expressions evaluated per record.
    std::string seriesBinding; ///< Record field that names and groups the series.
    std::string stack; ///< Shared stack name for bars, columns, or areas. Empty keeps the series separate.
    float innerRadius = 0, outerRadius = 1; ///< Pie radii as fractions of half the shorter plot dimension.
    Number outset = 0.0f; ///< Pie slice displacement in virtual units, literal or per-record path.
    void accept(NodeVisitor& visitor) const override { visitor.visit(*this); }
};

/// GPU renderer for a Canvas. It can create a window pass or use application-supplied subpasses.
class CanvasRenderer {
public:
    /// Append Canvas layer and composite subpasses after the graph's final scene subpass.
    /// Keep the graph alive and create the renderer before drawing the pass.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, scene::RenderGraph& graph);
    /// Append Canvas to a render graph and load the default font from files.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, scene::RenderGraph& graph,
                                  const std::filesystem::path& atlasImage,
                                  const std::filesystem::path& atlasMetrics);
    /// Append Canvas to a render graph and read the default font from streams.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, scene::RenderGraph& graph,
                                  std::istream& atlasImage, std::istream& atlasMetrics);
    /// Create a window pass with scene, Canvas layer, and composite subpasses.
    /// Attach scene pipelines to renderPass() to use the first subpass.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, Window& window, int multisampleLevel = MSAA_NONE);
    /// Create a window pass and use a font atlas and metrics from files.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, Window& window,
                                  const std::filesystem::path& atlasImage,
                                  const std::filesystem::path& atlasMetrics, int multisampleLevel = MSAA_NONE);
    /// Create a window pass and read the default font's atlas and metrics from streams.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, Window& window,
                                  std::istream& atlasImage, std::istream& atlasMetrics, int multisampleLevel = MSAA_NONE);
    /// The layer is cleared to transparent black. The destination composites
    /// the layer over the scene. All three subpasses belong to the same pass.
    /// Uses the built-in Open Sans Regular atlas.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, ResourceGroup& resources,
                                  Subpass& scene, Subpass& layer, Subpass& destination);
    /// Uses the supplied MSDF atlas image and JSON metrics files as the default font.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, ResourceGroup& resources,
                                  Subpass& scene, Subpass& layer, Subpass& destination,
                                  const std::filesystem::path& atlasImage,
                                  const std::filesystem::path& atlasMetrics);
    /// Reads the default font's MSDF atlas image and JSON metrics from streams during construction.
    HOTFISH_PUBLIC CanvasRenderer(const Canvas& canvas, ResourceGroup& resources,
                                  Subpass& scene, Subpass& layer, Subpass& destination,
                                  std::istream& atlasImage, std::istream& atlasMetrics);
    /// Release the renderer's GPU resources when outstanding draws no longer need them.
    HOTFISH_PUBLIC ~CanvasRenderer();

    /// Get the render pass shared by the scene and Canvas. For an automatic window pass,
    /// a pipeline attached to this pass draws into the scene subpass.
    HOTFISH_PUBLIC RenderPass* renderPass() const;
    /// Get the scene subpass that Canvas composites over.
    HOTFISH_PUBLIC Subpass* sceneSubpass() const;

    /// Process pointer and keyboard input and evaluate bindings for this frame.
    /// @param frame Drawing context for the frame to update.
    /// @param object Binding source. Custom objects may define
    /// eventHandler(T&, string_view), changeHandler(T&, string_view), and checkHandler(T&, string_view).
    /// Provide setProperty(T&, string_view path, string_view or float value) for text inputs and sliders,
    /// or setBooleanProperty(T&, string_view path, bool value) for writable checkboxes.
    template <typename T>
    void update(DrawContext& frame, T& object) {
        InputBindings input;
        if constexpr (requires(std::string_view path, std::string_view value) { setProperty(object, path, value); })
            input.text = [&object](std::string_view path, std::string_view value) { setProperty(object, path, value); };
        if constexpr (requires(std::string_view path, float value) { setProperty(object, path, value); })
            input.number = [&object](std::string_view path, float value) { setProperty(object, path, value); };
        if constexpr (requires(std::string_view name) { eventHandler(object, name); })
            input.click = [&object](std::string_view name) { return eventHandler(object, name); };
        if constexpr (requires(std::string_view name) { changeHandler(object, name); })
            input.change = [&object](std::string_view name) { return changeHandler(object, name); };
        if constexpr (requires(std::string_view name) { checkHandler(object, name); })
            input.check = [&object](std::string_view name) { return checkHandler(object, name); };
        if constexpr (requires(std::string_view path, bool value) { setBooleanProperty(object, path, value); })
            input.boolean = [&object](std::string_view path, bool value) { setBooleanProperty(object, path, value); };
        update(frame, PropertyValue::borrow(object), input);
    }

    /// Draw the updated Canvas into the layer subpass and composite it over the scene.
    HOTFISH_PUBLIC void draw(DrawContext& frame);

private:
    using HandlerLookup = std::function<EventHandler(std::string_view)>;
    using TextWriter = std::function<void(std::string_view, std::string_view)>;
    struct InputBindings {
        HandlerLookup click;
        std::function<ValueHandler(std::string_view)> change;
        TextWriter text;
        std::function<void(std::string_view, float)> number;
        std::function<CheckHandler(std::string_view)> check;
        std::function<void(std::string_view, bool)> boolean;
    };
    HOTFISH_PUBLIC void update(DrawContext&, const PropertyValue&, const InputBindings&);
    HOTFISH_PUBLIC void update(DrawContext&, const PropertyValue&, const HandlerLookup&, const TextWriter&);
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace hotfish::canvas

#endif
