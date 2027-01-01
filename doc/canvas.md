# Canvas XML elements and attributes

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

A Hotfish Canvas document has one `<canvas>` root. Its children describe the overlay in drawing order. For example, this panel edits a name and displays the current value in a greeting.

```xml
<canvas vsize="320,100">
  <input position="12,12" size="-12,30" value="${user.name}" placeholder="Name"/>
  <text position="12,56" size="-12,28">Hello, <span color="#547ced">${user.name}</span>!</text>
</canvas>
```

Save this as `panel.xml` and load it with `canvas.load_xml("panel.xml")` in Python or `Canvas::load("panel.xml")` in C++. In Python, passing `{"user": {"name": "Ada"}}` to `renderer.update(frame, values)` displays “Hello, Ada!” and gives the input a writable string. For styling and a complete rendering example, see the [Canvas CSS reference](canvas-css.md) and [overlay tutorial](https://dkturner.github.io/hotfish/tutorial/#canvas).

## Root and shared attributes

`<canvas>`, `<rectangle>`, `<scroll-panel>`, and `<grid>` can contain any layout element listed below, including another rectangle, scroll panel, or grid. A `<polyline>` contains only points, a `<plot>` contains axes and series, and a `<text>` label can contain spans. Only text, spans, and the captions of buttons and checkboxes take character content.

| Root attribute | Values and effect |
| --- | --- |
| `vsize` | Two positive dimensions, `width,height`, in virtual canvas units. Default `1600,900`. |
| `scale` | `bestfit` (default) centers the entire design area in the window at a uniform scale. `maxfit` centers it and fills the window, cropping excess. `none` uses window content coordinates from the top left. |
| `stylesheet` | Path to a Canvas CSS file, relative to the XML file. An explicit stylesheet passed to the loader takes precedence. |

The root also accepts `class`, `visibility`, `active-group`, and `active-key`. The following table gives the scope of each shared attribute.

| Attribute | Applies to | Values and effect |
| --- | --- | --- |
| `list-binding` | Every element except `<canvas>` | Repeats the element and its descendants once per item in the bound list. |
| `record-key` | A repeated node | Item-relative binding for a unique, stable key, such as `record-key="${id}"`. |
| `class` | Every element except `<span>` | Whitespace-separated CSS class names. A binding can supply zero or more names, as in `class="panel ${ui.state}"`. |
| `visibility` | Every element except `<span>` | `visible` or `true` (default), `hidden` or `false`, or a Boolean binding. Hiding a container hides its subtree and removes it from input handling. CSS can override XML visibility. |
| `active-group`, `active-key` | Every element except `<span>` | Supply both together. `active-group="${ui.tab}"` reads the selection as text. `active-key="logs"` adds the CSS class `active` to this element when its nonempty key matches the selection. |
| `position` | Layout elements and `<point>` | Comma-separated `x,y` in the parent coordinate space. Defaults to `0,0` for layout elements. Required on points. |
| `size` | Layout elements | Comma-separated `width,height`. Omitting it extends the element from its position to the opposite edges of its container. |
| `onclick` | Layout elements | Named event binding such as `${reset}`. A click invokes the handler with no arguments. |

Here **layout elements** are `<rectangle>`, `<image>`, `<text>`, `<input>`, `<textarea>`, `<slider>`, `<button>`, `<checkbox>`, `<scroll-panel>`, `<grid>`, `<polyline>`, and `<plot>`. Direct children of a grid also accept the [grid placement attributes](#canvas-grid).

For `position` and `size`, each component is a number in virtual units or a numeric binding, such as `position="12,${ui.top}"`. On each axis, a nonnegative position starts at the left or top edge. A negative position anchors from the right or bottom edge. A nonnegative size extends from that anchor toward the opposite edge. A negative size sets an inset from that opposite edge. For example, `position="-12,8" size="80,24"` places an 80-unit-wide box 12 units from the right, while `position="12,8" size="-12,24"` leaves 12 units on **both** sides.

Use `${path}` for a binding. A path consists of dot-separated names such as `user.name`. Each name starts with an ASCII letter or underscore and can also contain digits after its first character. Text and captions can mix literals and bindings. Most paths start at the data supplied to `update`. Repeated elements and plot records have local bindings as described below. In Python, pass named event handlers in the `events` argument to `update`.

### Binding attribute values

Use `${path}` wherever an attribute takes a value. Canvas evaluates it on each update and applies the same value rules as for a literal. For example, `orientation="${direction}"` expects `horizontal` or `vertical`, and `<span color="${ink}">` expects a Canvas color. Paths and labels can interpolate parts of a string, as in `src="portraits/${filename}"`. A relative asset path resolves beside the XML file after substitution. An explicit stylesheet passed to the loader still overrides a bound `stylesheet` attribute.

For coordinate pairs you can bind components separately (`size="${width},24"`) or bind the whole pair (`size="${dimensions}"`, where `dimensions` is `[120, 24]` or `"120,24"`). Grid tracks and gaps also accept a bound list or their usual space-separated text. Attributes that identify a writable value, callback, or record field use the binding as a reference. For example, `onclick="${save}"` dispatches to the named handler, and `points="${x},${y}"` reads two fields from each record.

## Repeating elements

Use `list-binding="${people}"` to draw one copy of an element and its subtree per list item, in order. The list path is relative to the enclosing scope. Within each copy the item becomes the root for bindings, including on the repeated element itself. After the subtree ends, siblings use the enclosing scope again. An empty list produces zero copies.

```xml
<grid columns="1fr">
  <rectangle list-binding="${people}">
    <text>${name}</text>
  </rectangle>
</grid>
```

For `{"people": [{"name": "Ada"}, {"name": "Lin"}]}`, the grid places Ada and Lin on successive rows. In an absolutely positioned container the copies share the authored bounds unless you bind their positions or sizes. Nest a second `list-binding="${teams}"` inside the rectangle to iterate over each person's teams. A repeated inline `<span>` inserts its contents at that position in the label for each item.

An image can read its source directly from the list item.

```xml
<grid columns="48 48" rows="48">
  <image list-binding="${people}" src="${portrait}" scale="bestfit"/>
</grid>
```

With `{"people": [{"portrait": "img/ada.png"}, {"portrait": "img/lin.png"}]}`, Canvas loads each portrait relative to the XML file. An image inside a repeated rectangle inherits the same item scope.

An `<input value="${name}"/>` inside the rectangle edits that person's name. Each copy has independent focus, scroll position, and control state. By default the element and list index identify each copy. Add `record-key="${id}"` to the element with `list-binding` to keep the selection, focus and edits with a record across insertions and reordering. Keys must be unique as text among siblings in that list. Removing the focused record clears focus. In Python set `element.record_key = "id"`, or use `node.recordKey = "id"` in C++.

The current indices still determine the paths used for edits. C++ custom writers and named handler lookups receive concrete paths such as `people[1].name` and `people[1].select`. You can also supply the handler on the item. Binding requirements describe all copies with paths such as `people[].name`. In Python use `element.list_binding = "people"` to set a node's repeat path programmatically.

## Rectangle, image, and text

| Element | Attributes and content |
| --- | --- |
| `<rectangle>` | A box that can paint a background and border and position child elements. Uses the shared attributes. |
| `<image>` | **Required** `src` supplies a nonempty bitmap path, literal or bound. Relative paths resolve beside the XML document. Optional `src-bb="x,y,width,height"` selects a rectangle in whole pixels from the bitmap's top left. It must lie inside the bitmap and have positive dimensions. Omitting it selects the full bitmap. `scale="bestfit"` (default) centers the selection in the layout box. `maxfit` centers and crops it to fill the box. `none` places one source pixel per virtual unit from the top left. All three clip to the layout box. |
| `<text>` | The element body supplies the label, including `${path}` substitutions and optional `<span>` children. |
| `<span>` | Inside `<text>` or another `<span>`. Its **required** `color` attribute overrides the foreground for its contents. Use an sRGB hex color (`#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA`) or `black`, `white`, `red`, `blue`, or `transparent`. After a span ends, text resumes the enclosing color. |

These two icons share one uploaded texture. Each icon contributes its selected size when a grid track is sized automatically.

```xml
<grid columns="auto auto" rows="auto">
  <image src="icons.png" src-bb="0,0,24,24"/>
  <image src="icons.png" src-bb="24,0,24,24"/>
</grid>
```

## Controls

| Element | Attributes and behavior |
| --- | --- |
| `<input>` | Single-line editor. **Required** `value="${path}"` reads and writes a UTF-8 string. Optional `placeholder` supplies the text shown while the value is empty. |
| `<textarea>` | Wrapping multiline editor with the same `value` requirement and `placeholder` as `<input>`. `format` accepts `plain` (default) or `markdown`. In Markdown mode `hide-marks` accepts `true`, `false` (default), or a Boolean binding. Hiding the delimiters preserves them in the bound source. |
| `<button>` | The body is the caption. Click, Enter, or Space activates it. Use `onclick` for a named action. `disabled` accepts `true`, `false` (default), or a Boolean binding. A formatting button requires both `format` (`bold` or `italic`) and `target` (the same value binding as its Markdown textarea). |
| `<checkbox>` | The body is the caption. `checked` accepts `true`, `false` (default), or a writable Boolean binding. `disabled` has the same values as on a button. When toggled, the control updates `checked` before calling the optional `onchange="${handler}"` with the new Boolean. |
| `<slider>` | `value` is a number from 0 to 1 (default `0`) or a writable numeric binding. `orientation` is `horizontal` (default, increasing rightward) or `vertical` (increasing upward). A user adjustment updates the value before calling the optional `onchange="${handler}"` with the new float. |

Both editors use Unicode 17 extended grapheme clusters. Left and Right, Shift-selection, mouse selection, Backspace and Delete keep combining accents, flags and joined emoji intact. Text areas wrap between clusters. With Markdown marks hidden, selection and copying operate on the displayed text.

The focused caret blinks every half second. Moving the caret or editing text makes it visible immediately. Keep calling `CanvasRenderer::update` and drawing frames while idle to animate the caret.

These controls all operate on the same Markdown document. The button toggles bold at the selection or caret. The checkbox controls whether the textarea displays the formatting marks.

```xml
<grid columns="48 1fr" rows="32 1fr" gap="6">
  <button format="bold" target="${notes}">Bold</button>
  <checkbox checked="${hideMarks}">Hide marks</checkbox>
  <textarea column-span="2" value="${notes}" format="markdown" hide-marks="${hideMarks}"/>
</grid>
```

## Scroll panel

`<scroll-panel>` clips its children to its viewport and scrolls on each axis where the content overflows. `position` and `size` place the viewport. Optional `content-size="width,height"` defines the scrollable area in virtual units. Each extent can be a nonnegative number or a numeric binding. Omit `content-size` to infer it from visible children. With an explicit content size, a negative child position anchors to the far edge of the scrollable area.

<a id="canvas-grid"></a>

## Grid

`<grid>` assigns each child a cell or span. The child's `position` and `size` resolve inside that area, which also clips its drawing and input.

| Attribute | Where | Values and defaults |
| --- | --- | --- |
| `columns`, `rows` | Grid | Space-separated tracks. A fixed length such as `32` or `32px` reserves that space, `auto` uses the content size, and `1fr`, `2fr`, etc. share the remainder by weight. Lengths and weights are nonnegative. The default is one `1fr` column with content-sized rows. Implicit tracks are content-sized. |
| `gap` | Grid | One nonnegative length for both directions or two lengths in **row gap, then column gap** order, e.g. `gap="4 12"`. Default `0`. |
| `grid-column`, `grid-row` | Direct child | A one-based start index, or `auto` (default). `2 / 5` occupies tracks 2 through 4. `2 / span 3` is equivalent. `span 3` or `auto / span 3` requests three tracks with automatic placement. |
| `column-span`, `row-span` | Direct child | Positive track count (default `1`). Works with either an explicit or automatic start. If the corresponding placement also specifies a span, the counts must agree. |

The grid reserves fully specified positions first, then places children with one explicit axis. It fills the remaining cells in document order, left to right and top to bottom. Hidden children keep their cells.

## Polyline and point

`<polyline>` connects its `<point>` children in document order. Use CSS `color` and `stroke-width` for the line and `background` for a fill. Each `<point>` requires `position="x,y"` in the polyline's coordinate space. A negative coordinate measures from its right or bottom edge.

```xml
<polyline position="12,12" size="160,60">
  <point position="0,30"/>
  <point list-binding="${wave.samples}" position="${x},${y}" visibility="${enabled}"/>
</polyline>
```

`list-binding` repeats that point once per list item. In this example `wave.samples` comes from the update data, while `x`, `y`, and `enabled` come from each sample. A hidden point contributes no vertex, so the line connects the remaining points in order.

### Bézier handles

Give a point an optional `handle-in` to shape the segment arriving at it, or a `handle-out` to shape the segment leaving it. Both are signed `dx,dy` offsets in virtual units from the resolved anchor. For example, `handle-in="-30,0"` places the control point 30 units to the left of its anchor, including when the anchor is positioned relative to the right edge.

| Handles on a pair of consecutive visible anchors A and B | Segment |
| --- | --- |
| Neither A's outgoing nor B's incoming | Straight line from A to B |
| Only A's outgoing or only B's incoming | Quadratic Bézier through A and B with the supplied control point |
| Both | Cubic Bézier from A to B, using A's outgoing control first and B's incoming control second |

```xml
<polyline size="200,100">
  <point position="10,80" handle-out="30,0"/>
  <point position="100,30" handle-in="-30,0" handle-out="30,0"/>
  <point position="160,80"/>
  <point position="190,80"/>
</polyline>
```

This draws a cubic, a quadratic, then a straight segment. The horizontal handles at the second anchor give the joining curves a common tangent. An explicit `0,0` supplies a control at the anchor. Omitting the attribute leaves that handle absent.

Handles accept component bindings such as `handle-out="${dx},0"` and whole-pair bindings such as `handle-in="${incoming}"`. Repeated points read both handles from their own list item. Hiding a point removes its handles along with its anchor. The first visible point's incoming handle and the last visible point's outgoing handle have no segment to shape. A fill closes the contour with a straight edge from the last anchor to the first. To stroke a curved closing segment, repeat the first position as the last point and give the closing segment its handles. Fills require a simple contour.

In Python, supply handles by keyword, for example `line.add_point((x, y), handle_out=(30, 0))`, or set `handle_in` and `handle_out` on the returned point. Assign `None` to remove a handle. In C++, set `Point::handleIn` and `Point::handleOut` to `Coordinates` or clear them with `reset()`.

## Plot, axes, and series

`<plot>` requires `data="${path}"` bound to an ordered list of records. It draws series in XML order. For example, with `samples` containing records like `{"step": 2, "loss": 0.8}`, both series below use `step` and `loss` from each record.

```xml
<plot size="480,220" data="${samples}">
  <axis name="X" source="${step}" label="Training step"/>
  <axis name="Y" source="${loss}" label="Loss"/>
  <line points="${step},${loss}"/>
  <scatter points="${step},${loss}" label="Step ${step}, loss ${loss}"/>
</plot>
```

Cartesian plots scale their axes from the visible series. An optional `<axis>` declaration adds its source field to the axis range. Each dimension can be declared once in the XML. Repeating that declaration draws each copy on the same dimension.

| Axis attribute | Values and effect |
| --- | --- |
| `name` | **Required.** `X` or `Y`. Lowercase `x` and `y` are also accepted. |
| `source` | **Required.** Binding to the record field for this dimension. Use a numeric field on a numeric axis and a category on a categorical axis. |
| `label` | Literal axis title. Defaults to `X` or `Y`. Use `label=""` to hide the title. |
| `formatter` | Binding to a callable in the axis's enclosing or repeated scope. Receives a numeric tick and returns its display string. |

Every series requires `points`, a pair of comma-separated record bindings. Optional `series="${group}"` groups records by a text field. The bare field path `series="group"` also works. Optional `label` supplies tooltip text and can include record bindings. The element determines what the two fields mean. When a series or axis has its own `list-binding`, each copy reads its record fields from that item. Repeating the whole plot instead reads a separate `data` list from each plot item.

| Series | `points` field order | Behavior and additional attributes |
| --- | --- | --- |
| `<line>` | X, Y | Connects samples in record order within each named series. |
| `<area>` | X, Y | Fills to zero by default. Use a `stack` name to fill bands cumulatively with other areas in the same stack. |
| `<scatter>` | X, Y | Draws an independent marker for each sample. |
| `<bar>` | Numeric value, category | Draws horizontal bars. Use `stack` to stack named series or layers. The default groups them side by side. |
| `<column>` | Category, numeric value | Draws vertical columns with the same `stack` behavior as bars. Use one bar orientation per plot. |
| `<pie>` | Category, numeric weight | Draws slices clockwise from twelve o'clock in record order, using positive finite weights. A pie plot contains only `<pie>` children. |

On numeric plots a missing or non-finite coordinate breaks a line or area and omits a scatter marker. In bar, column, and area stacks, positive and negative values accumulate separately from zero.

Each `<pie>` has its own total and accepts three additional attributes. `inner-radius` (default `0`) and `outer-radius` (default `1`) are fractions or percentages of half the plot's shorter dimension. They must satisfy `0 <= inner-radius < outer-radius <= 1`. `outset` (default `0`) moves a slice outward along its midpoint by a nonnegative distance in virtual units. It accepts a literal or a per-record numeric binding. Multiple `<pie>` elements can use different radii to draw concentric rings. Within one `<pie>`, a `series` binding divides its radial range into one ring per group.

```xml
<plot size="200,200" data="${budget}">
  <pie points="${category},${amount}" inner-radius="50%" outer-radius="90%" outset="${offset}"/>
</plot>
```
