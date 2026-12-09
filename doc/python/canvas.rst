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
values from a mapping or `PropertyBag`. Draw the scene, then call
`CanvasRenderer.draw()` to record the overlay and blend it over the scene.
The `overlay lesson`_ includes working XML, CSS, and Python files.

.. _overlay lesson: ../tutorial/#canvas

.. automodule:: hotfish.canvas
