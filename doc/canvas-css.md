# Canvas CSS

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

The [Canvas overlay tutorial](https://dkturner.github.io/hotfish/tutorial/#canvas) walks through
adding a styled panel to a window. The [Canvas XML](canvas.md) describes which controls exist
and where they sit. Canvas CSS changes their appearance and how it responds
to input. Positions and sizes in the XML are measured in the Canvas design
area, which Hotfish scales to fit the window.

Reference a stylesheet with `<canvas stylesheet="ui.css">`. The path is relative to the Canvas XML file.

```css
canvas {
    --field-bg: #f2f5ff;
    --tracking: 0.5px;
    canvas-opacity: 0.96;
    font-size: 16px;
    letter-spacing: var(--tracking);
}
text { font-family: "Open Sans", sans-serif; color: #e6edf7; }
.title { font-size: 28px; letter-spacing: 2px; }
input { background: var(--field-bg); color: #182038; letter-spacing: normal; }
input:focus { border: 1px solid #506fff; }
```

## From Python

Use `parse_xml` for XML text or a readable stream and `load_xml` for a filename.
The optional second argument supplies a full stylesheet. Use `parse_css` and `load_css`
to create a `Style` from CSS declarations for a single element.

```python
from hotfish import canvas

ui = canvas.parse_xml(
    '<canvas><rectangle class="panel"/></canvas>',
    css_text=".panel { background: #1f2937; }",
)
ui.children[0].style = canvas.parse_css("corner-radius: 8px;")

ui = canvas.load_xml("ui.xml", css_filename="theme.css")
ui.children[0].style = canvas.load_css("panel-declarations.css")
```

The `parse_*` functions accept strings, UTF-8 bytes, and file-like objects whose `read()`
returns either. They read from the stream's current position and leave it open.
The `load_*` functions accept strings and path-like objects such as `pathlib.Path`.
An explicit CSS argument takes precedence over an XML stylesheet reference.
Explicit relative filenames resolve from the working directory. A stylesheet reference
inside a named XML file resolves beside that file.

The `Canvas` and `Style` constructors also accept text and streams.
Use `Canvas(stylesheet=css)` to load a stylesheet before adding elements in Python.

## Position and size

Canvas resolves each axis relative to the immediate container. A nonnegative position is measured
from the left or top edge. A negative position measures back from the right or bottom edge.
Nonnegative sizes give a fixed extent from the position anchor toward the opposite edge. A negative
size sets an inset from that opposite edge. Omitting `size` extends the node to the opposite edges.

```xml
<rectangle position="-10,-10" size="100,50"/>
<rectangle position="10,-10" size="-10,20"/>
```

The first rectangle is 100 × 50 with 10 units of clearance at the right and bottom. The second is
20 units tall and has 10-unit insets on the left, right, and bottom. If the edges cross, the node is
empty. The same positioning rules apply to numeric bindings and to points inside a polyline.

## Selectors and precedence

Use one tag or one class per rule. Styled tags include `canvas`, `rectangle`, `image`, `text`, `input`, `textarea`, `slider`, `button`, `checkbox`, `scroll-panel`, `grid`, `polyline`, `plot`, `axis`, `line`, `area`, `scatter`, `bar`, `column`, and `pie`. Classes come from the XML `class` attribute and selection bindings. Tags and classes can take one state suffix. `:hover` matches nodes under the pointer. `:active` matches sliders and scroll panels during a drag and other pressed controls while the pointer is inside them. `:focus` matches the control with keyboard focus. `:visible` and `:hidden` match the element's own resolved visibility. The root `canvas` tag accepts the two visibility states. Plot marks also support `:negative` and named series selectors.

The precedence from weakest to strongest is tag, class, tag with a state, and class with a state. Later rules win within each group. Styles set directly on a node in C++ or Python override matching rules. `color`, `font-family`, `font-size`, `letter-spacing`, `text-align`, and `text-wrap` inherit from the parent.

## Bound classes

Use a `${path}` text binding in a `class` attribute to select styles using application data.
The renderer expands class bindings on each update. A value can contribute one class, several
whitespace-separated classes, or an empty string to contribute none.

```xml
<rectangle class="button ${panelActive}" position="20,20" size="120,40"/>
```

```css
.button { opacity: 0.6; transition-duration: 180ms; }
.active { opacity: 1; }
```

Set `panelActive` to `"active"` to apply `.active`, or to `""` to clear it. The button fades
between the two opacity values when `panelActive` changes. Static and bound classes follow
the same selector precedence. The same bindings work in the C++ and Python `classes` lists.

## Active groups

Give Canvas elements an `active-group="${path}"` and a literal or bound `active-key`. Each element whose key exactly matches the bound value as text gets the `active` class in addition to its authored classes. Several elements can share a key. An absent binding or a value that matches no key leaves all members unselected.

```xml
<canvas stylesheet="tabs.css" vsize="320,200">
  <button position="12,12" size="100,28" active-group="${selectedGroup}"
          active-key="logs" onclick="${showLogs}">Logs</button>
  <button position="124,12" size="100,28" active-group="${selectedGroup}"
          active-key="settings" onclick="${showSettings}">Settings</button>
  <rectangle class="tab-panel" position="12,52" size="296,136"
             active-group="${selectedGroup}" active-key="logs"><text>Log view</text></rectangle>
  <rectangle class="tab-panel" position="12,52" size="296,136"
             active-group="${selectedGroup}" active-key="settings"><text>Settings view</text></rectangle>
</canvas>
```

```css
.tab-panel { visibility: hidden; transition-duration: 180ms; }
.active { visibility: visible; }
.tab-panel:visible { opacity: 1; }
.tab-panel:hidden { opacity: 0; }
```

Set `selectedGroup` to `"logs"` in the `showLogs` callback and to `"settings"` in `showSettings`. Selection is a read-only binding on each element. In C++, assign the dotted path to `activeGroup` and the literal to `activeKey`. In Python, use `active_group` and `active_key`. In the editor preview, set the selected key in the Preview Data panel.

`.active` represents selection. Canvas uses `:active` for a pointer press.

## Inline text colors

Put a `<span color="…">` inside `<text>` to override the foreground color for part of a label.
The span accepts the same sRGB colors as the CSS `color` property. Text outside the span uses
the surrounding color, and a nested span can override its parent's color.

```xml
<text><span color="#ff0000">red</span>, white, and <span color="#0000ff">blue</span>.</text>
```

Set `color: white` on the text node or an ancestor for the uncolored words in this example.
Bindings such as `${name}` work inside spans. The entire label keeps its shared font, alignment,
and letter spacing.

For programmatic labels, `Text.spans` uses ordered UTF-8 byte ranges into `Text.content`.
Set the content before setting the ranges. Replacing `content` in Python clears the spans.
In C++, clear `spans` when replacing a colored label with plain text.

## Constants

Declare `--name: value;` in a `canvas` rule. Use `var(--name)` anywhere in a property value, including inside gradients and shadows. Constants can reference other constants, and definitions can come after their uses. Names are case-sensitive, and the last definition of a name wins. Use `var(--name, fallback)` to provide a value for an undefined name.

## Properties

Lengths use `px` in virtual canvas coordinates. Zero can be written as `0`. Colors are sRGB hex values (`#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA`) or `black`, `white`, `red`, `blue`, and `transparent`.

| Property | Values and effect |
| --- | --- |
| `canvas-opacity` | A number clamped to 0–1. Applies to the entire composited Canvas. |
| `opacity` | A number clamped to 0–1, with a default of 1. Multiplies the alpha of each painted primitive in the subtree. On the root `canvas`, it multiplies `canvas-opacity` when the layer is composited. |
| `visibility` | `visible` or `hidden`. A matching tag or class rule overrides the element's XML visibility. A hidden element and its descendants stop receiving input. |
| `translate` | An x offset and optional y offset, such as `12px -4px`. `none` resets both offsets to zero. Moves the element and its children in virtual canvas coordinates. |
| `transition-duration` | A duration such as `180ms` or `0.18s`. Interpolates changes in `opacity` and `translate` linearly. Defaults to zero. |
| `background` | A color, two-stop `linear-gradient(...)`, or two-stop circular `radial-gradient(...)`. Paints element backgrounds, polyline fills, and plot marks. |
| `border` | Width, `solid`, and color. Applies to rectangles and inputs. |
| `border-radius`, `corner-radius` | Corner radius in virtual canvas units. |
| `corner-shape` | `round` (default) or `bevel`. For example, `border-radius: 12px; corner-shape: bevel;` cuts a straight diagonal between points 12 units along each adjoining edge. A zero radius leaves square corners. |
| `box-shadow` | `none` or a comma-separated list of shadows for rectangles and inputs. Each shadow has optional `inset`, x and y offsets, optional blur and spread, and a color. Offsets and spread may be negative. |
| `color` | Text and input foreground, or polyline stroke color. |
| `stroke-width` | Polyline stroke width. Zero hides the stroke. |
| `font-family` | Comma-separated preference list of font names, optionally quoted. Canvas tries them per glyph and falls back to its default atlas. |
| `font-size` | Text and input size. Defaults to `12px`. |
| `letter-spacing` | Extra space between glyphs, including spaces. Use `normal` (the default), `0`, or a positive or negative length such as `2px` or `-0.5px`. |
| `text-align` | `left` (the default), `center`, or `right`. Aligns each line horizontally. |
| `text-wrap` | `nowrap` (default) or `wrap`. In a `<text>` element, `wrap` breaks at spaces and tabs, splitting a word across lines if it exceeds the box width. Both modes honor explicit line breaks. |
| `vertical-alignment`, `vertical-align` | Positions the whole text block within its element. Accepts `top`, `center` (default, also `middle`), or `bottom`. |

For example, a caption can wrap within its box and stay against the bottom edge as the bound text changes.

```css
.caption {
  text-wrap: wrap;
  vertical-alignment: bottom;
}
```

Alongside constant declarations, the `canvas` selector accepts `canvas-opacity`, `font-family`, `font-size`, `letter-spacing`, and `text-wrap`. The `canvas`, `canvas:visible`, and `canvas:hidden` selectors also accept `background`, `opacity`, `translate`, and `transition-duration`.

Linear gradients run top to bottom by default. For another direction, put an angle in degrees or `to top`, `to right`, `to bottom`, or `to left` before the colors. For example, `linear-gradient(135deg, #223a4c, #0b1a28)`.

Circular gradients start at the center and reach the end color at the farthest corner by default.
Use `circle closest-side` to reach the end color at the nearest side, and `at X% Y%` to move
the center. Position keywords such as `at top left` also work. Distances use canvas units, so the gradient stays circular in a rectangular box.
For example, `background: radial-gradient(circle closest-side at 40% 50%, white, blue)` works
on a canvas, a control, a text or image background, a filled polyline, or a plot mark.

## Slider styling

`background` paints the track, `color` paints the filled portion and thumb, and `border` outlines the track. `border-radius` and `corner-shape` shape the ends of the track and filled portion.

```css
slider { background: #263341; color: #63a6ed; }
slider:focus { border: 1px solid #dbeaff; }
```

## Button, checkbox, and scroll panel styling

Buttons and scroll panels accept backgrounds, borders, corner radii and shapes, and shadows. These properties paint the square on a checkbox. `color` styles the caption and check mark on a checkbox, the caption on a button, and the scrollbar thumb on a scroll panel.

```css
button:hover { background: #3157a8; }
button:disabled { opacity: 0.55; }
checkbox:checked { background: #274b96; }
scroll-panel { background: #121a25; color: #a5c7ef; }
```

## Plot styling

`plot`, `bar`, and `column` accept the rectangle background, border, corner radius, corner shape, and shadow properties.
On an explicitly declared `axis`, `color`, `font-size`, and `stroke-width` style the labels and grid.
`color` sets the line stroke, scatter marker, and default area, bar, or column fill. `background`
sets an explicit fill for pie slices, scatter markers, bars, columns, and areas. It can also paint line and axis strokes. `stroke-width` sets line width or scatter marker radius.

```css
plot { background: #f2f5ff; border-radius: 8px; }
axis { color: #354354; font-size: 12px; }
line { color: #3157a8; stroke-width: 2px; }
area { background: #3157a830; }
scatter { color: #3157a8; stroke-width: 3px; }
pie[series="Travel"] { background: radial-gradient(circle closest-side, #c5e4ff, #3157a8); }
bar[series="Women"] { background: #3157a8; }
bar[series="Men"]:negative { background: #c45b49; }
line:negative { color: #c45b49; }
area:negative { background: #c45b4960; }
```

`[series="name"]` matches the label supplied by the XML `series` binding and can qualify a tag or
class. On a pie without a `series` binding, the selector matches the slice category.
Selectors with a series name take precedence over ordinary tag and class selectors within
the same state. `:negative` uses the value axis, which is X for horizontal bars and Y for columns
and ordinary numeric plots. Lines and areas switch styles at zero, including between data points.

## Visibility transitions

An element is visible by default. Use `visibility="hidden"` or `visibility="visible"` in XML, or bind visibility to a Boolean in the application's update data. CSS visibility declarations use plain tag or class selectors. Canvas resolves them before matching `:visible` or `:hidden` for transition styles.

```xml
<canvas stylesheet="ui.css">
    <rectangle class="panel" position="20,20" size="240,100" visibility="${ui.showPanel}">
        <text>Settings</text>
    </rectangle>
</canvas>
```

```css
.panel { background: #223a4c; color: white; transition-duration: 180ms; }
.panel:visible { opacity: 1; translate: none; }
.panel:hidden { opacity: 0; translate: 0 -12px; }
```

For example, Python can set `values["ui"]["showPanel"] = False` before calling `renderer.update(frame, values)`. To change the tree directly, assign `panel.visibility = false` in C++ or `panel.visibility = False` in Python. Assign a bare dotted path such as `"ui.showPanel"` to restore the binding programmatically.

The first update uses the initial visibility immediately. A node stops receiving pointer and keyboard input as soon as it hides, while the exit animation can continue to paint it. Its descendants move and fade with it. Reversing a transition starts from the current position and opacity. For a slide alone, set `translate` in the visibility rules. For a fade alone, set `opacity`.

Visibility on a polyline `point` adds or omits the vertex immediately. When a point uses `list-binding`, its visibility binding is evaluated for each item.

See the [Canvas fonts guide](https://github.com/dkturner/hotfish/blob/main/README.md#canvas-fonts) for registering MSDF fonts and [the sample stylesheet](https://github.com/dkturner/hotfish/blob/main/samples/canvas-ui.css) for more examples.
