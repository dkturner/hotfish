.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Direct rendering
================

Use `Device()` for compute, `Device(graphics=True)` for rendering without a
display, and `Window(...)` to render and present with a single constructor.
Use `device.add_resource_group()` to group resources on either kind of device.

`Device.adapters()` lists the visible physical Vulkan devices. Pass a listed
UUID as `adapter=` to either constructor. Read `device.adapter` for the current
selection and `device.cuda_sharing` for the matching CUDA ordinal or the reason
tensor sharing is unavailable.

In a windowed application, call `poll_events()`, then record the current frame’s
work inside `with direct.DrawScope(window) as frame:`. Leave the scope to
submit and present the frame. Call `wait_idle()` before releasing resources
that the GPU may still be using.

After polling, ``window.input_events()`` returns events in delivery order.
A ``direct.KeyEvent`` carries the physical key, platform scancode, modifiers,
and a ``direct.KeyAction`` of ``PRESS``, ``REPEAT``, or ``RELEASE``. For a
shortcut that should fire once, match both the key and ``PRESS``. Text input
arrives separately as Unicode characters in the same event stream.

Dropping files or directories onto a window produces one
``direct.FileDropEvent`` per drop. Its ``paths`` list contains all the paths
from that drop, in the order supplied by the desktop.

.. code-block:: python

   window.poll_events()
   for event in window.input_events():
       if isinstance(event.data, direct.FileDropEvent):
           for path in event.data.paths:
               print(path)

To drag files out, call ``window.begin_file_drag(paths)`` on the window thread
while the primary mouse button is held. Pass a nonempty sequence of existing
file or directory paths as strings or ``pathlib.Path`` objects. For example,
a file browser can remember the selection on press and start a drag after
the pointer moves a few pixels.

.. code-block:: python

   # Set press = None before the render loop. Run this after each poll_events().
   for event in window.input_events():
       pointer = event.data
       if not isinstance(pointer, direct.PointerEvent):
           continue
       x, y = pointer.position.x, pointer.position.y
       if pointer.type == direct.PointerEventType.PRESS:
           press = (x, y, selected_paths_at(x, y))  # Hit-test your file list.
       elif pointer.type == direct.PointerEventType.MOVE and press:
           px, py, paths = press
           if paths and (x - px) ** 2 + (y - py) ** 2 >= 16:
               window.begin_file_drag(paths)
               press = None
       else:
           press = None

The desktop offers a copy. The method returns ``True`` when a drag starts,
including a drag the user later cancels. On Windows the call returns after
the native drag loop ends. Keep polling the source window to service X11
drop requests. The C++ equivalent is ``Window::beginFileDrag(paths)``.

A headless frame starts with `with direct.DrawScope(device) as frame:` and
submits when the scope exits. Call `frame.submit()` inside the scope if you
need a completion handle. Call `wait()` on that handle before reading the
results on the CPU.

A render pass describes the images a draw uses. Use a window pass to present
the result. For offscreen rendering, pass an image from `allocate_image()` to
`add_render_pass()`. A later pass can sample that image. In a headless scene,
pass this render pass to `create_drawables()` as `render_pass`. The
`Canvas lesson`_ walks through a pass with three stages.

.. _Canvas lesson: ../tutorial/#canvas

.. automodule:: hotfish.direct
