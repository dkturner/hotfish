.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Direct rendering
================

Use `Device` for calculations without a window. Use `Window` when you also
want to present images. Both can allocate `Buffer` objects for arrays of
values and `Image` objects for pixels.

In a windowed application, call `poll_events()`, then record the current frame’s
work inside `with direct.DrawScope(window) as frame:`. Leave the scope to
submit and present the frame. Call `wait_idle()` before releasing resources
that the GPU may still be using.

A render pass describes the images a draw uses. Use a window pass to present
the result, or pass a target image to `add_render_pass()` to draw into a texture
that a later pass can sample. The `Canvas lesson`_ walks through a pass with
three stages.

.. _Canvas lesson: ../tutorial/#canvas

.. automodule:: hotfish.direct
