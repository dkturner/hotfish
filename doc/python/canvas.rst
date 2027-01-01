.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Canvas
======

Canvas draws 2D controls over a rendered scene. An XML document defines the
elements and their layout. The stylesheet controls appearance and interaction
states. Positions are measured in the document’s coordinate system and are
relative to each element’s parent.

Create the scene graph first, then construct `CanvasRenderer(document, graph)`
to append the overlay to its render pass. For direct drawing, construct
`CanvasRenderer(document, window)` and attach graphics pipelines to
`renderer.render_pass`. The explicit constructor accepts scene, layer, and
composite subpasses for custom passes.

Use `CanvasRenderer.update()` before drawing to deliver input and fill in
values from a mapping or `PropertyBag`. For a canvas without bound values,
call `renderer.update(frame)` or `renderer.update(frame, None)`. Draw the scene, then call
`CanvasRenderer.draw()` to record the overlay and blend it over the scene.
The `overlay lesson`_ includes working XML, CSS, and Python files.

An `<image>` displays a bitmap from a file relative to the XML document.

.. code-block:: xml

   <image src="images/portrait.png" position="16,16" size="120,80" scale="bestfit"/>

The default, `bestfit`, centers the entire image inside its box and preserves its
aspect ratio. `maxfit` centers the image and fills the box, cropping the excess.
`none` places the image at the top left with one source pixel per virtual canvas
unit. All three modes clip to the box. In Python, use
`document.add_image(path, size=(120, 80), scale=canvas.Scale.BESTFIT)`.

To draw one icon from a bitmap, set ``src-bb="24,0,24,24"`` in XML or pass
``src_bb=(24, 0, 24, 24)`` to ``add_image``. The four integers give the left
offset, top offset, width and height in source pixels. Scaling applies to the
selected region, and icons using the same source path share a texture.

In ``<input>`` and ``<textarea>``, moving the caret, selecting text and deleting
work on whole Unicode grapheme clusters. For example, Backspace removes a
letter and its combining accent together. The caret blinks every half second
and becomes visible as soon as you move it or type. Continue calling
`CanvasRenderer.update()` and drawing frames while idle to see it blink.

Use ``<textarea value="${notes}" format="markdown"/>`` for a wrapping, multiline
editor backed by a writable UTF-8 string. Omit ``format`` for plain text. Markdown
source is visible by default. Set ``hide-marks="true"`` to edit the formatted text
while keeping the original Markdown in the binding. To switch views at runtime,
bind ``hide-marks`` to a Boolean property. Python callers can pass ``hide_marks=True``
to ``add_text_area``. Copying a selection with marks hidden copies its visible text.
The editor styles asterisk and underscore
emphasis, strong emphasis, and ATX headings (one to six leading hash marks).
Other Markdown syntax is preserved as text.

.. code-block:: xml

   <button position="0,0" size="36,32" format="bold" target="${notes}">B</button>
   <button position="40,0" size="36,32" format="italic" target="${notes}">I</button>
   <checkbox position="84,0" size="240,32" checked="${hideMarks}">Hide formatting marks</checkbox>
   <textarea position="0,40" size="360,160" format="markdown" value="${notes}" hide-marks="${hideMarks}"/>

A formatting button targets the editor with the same binding. Drag or use
Shift with the arrow keys to select text. The buttons and Ctrl+B / Ctrl+I
(Command on macOS) toggle emphasis and return focus to the editor. With an
empty selection, typing starts inside the inserted markers. Enter inserts a
newline, Tab moves focus, and the wheel scrolls through longer documents.

Run ``python samples/markdown_editor.py`` from the repository root for the demo.

.. _overlay lesson: ../tutorial/#canvas

.. automodule:: hotfish.canvas
