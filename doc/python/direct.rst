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

Request a new content size with ``window.resize(width, height)``.
``window.minimize()`` and ``window.restore()`` send requests to the window
manager. On Wayland the compositor controls restoration. Read the current
drawing extent from ``frame.framebuffer_size()`` during resizing.

Decoded sampled images get a full mip chain on upload. Read its size
with ``image.mip_levels``. Downsampling weights partial pixels at odd edges,
averages sRGB components in linear light and keeps alpha linear. Render
targets use one level. For C++ raw R8, RGBA32 and BGRA32 uploads, including
their sRGB variants, set ``ImageDescriptor::mipLevels`` to zero for a full
chain or specify a positive level count. Supply only the base pixels.

Call ``window.set_icon("app.png")`` on the main thread to set the window icon
on Windows and X11 or the application's Dock icon on macOS. Call
``window.set_icon()`` to restore the default. Both calls return ``True`` on
success and ``False`` on the bundled Wayland backend. The C++ equivalents
are ``window->setIcon("app.png")`` and ``window->setIcon()``.

On Wayland, give each window a stable application ID when creating it so the
desktop can associate it with the application's launcher and icon.

.. code-block:: python

   window = direct.Window(title="Viewer", app_id="org.example.Viewer")

In C++, pass the ID after the adapter UUID, for example
``Window::create(defaultWindowStyle, "Viewer", 800, 600, "", "org.example.Viewer")``.
Ship a matching ``applications/org.example.Viewer.desktop`` under the install
data directory (by default ``~/.local/share`` for a per-user installation).
For an application with a ``viewer`` executable on the user's PATH, its entry
can contain the following.

.. code-block:: ini

   [Desktop Entry]
   Type=Application
   Name=Viewer
   Exec=viewer
   Icon=org.example.Viewer

Install a 128×128 PNG as ``icons/hicolor/128x128/apps/org.example.Viewer.png``
under the same data directory. The ``Icon`` key can also hold an absolute path
to an installed image.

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

For offscreen MSAA, use
``group.add_render_pass(image, direct.MultisampleLevel.X4)``. The pass
resolves colour into the single-sample image so subsequent shaders and
tensor copies can read it normally. Check ``render_pass.sample_count()``
for the actual count, which depends on device and format support.
The C++ equivalent is ``group.addRenderPass(image, hotfish::MSAA_4X)``.

.. _Canvas lesson: ../tutorial/#canvas

For several outputs from one fragment shader, attach the pipeline to a
:ref:`sensor target <sensor-outputs>`. It can expose colour, depth, normals
and integer labels as both sampled images and batched GPU tensors.

Storage images in compute shaders
---------------------------------

Allocate a two-dimensional image with ``storage=True`` on a graphics-capable
device. You can render to it, use ``imageLoad`` and ``imageStore`` in compute
shaders, then sample the result or copy it to a tensor. Hotfish tracks the
layout and access for each image across passes and submissions.

For example, this kernel doubles the values in a rendered single-channel
image. The dispatch covers the exact image extent with one thread per group.

.. code-block:: python

   from hotfish import direct

   image = group.allocate_image(width, height, direct.ImageFormat.R32_FLOAT,
                                 storage=True)
   shader = direct.Shader.compile("""#version 450
       layout(local_size_x=1) in;
       layout(r32f, binding=0) uniform image2D values;
       void main() {
           ivec2 p = ivec2(gl_GlobalInvocationID.xy);
           imageStore(values, p, 2.0 * imageLoad(values, p));
       }
   """, direct.ShaderType.COMPUTE)
   kernel = group.add_compute_pipeline(shader, 1, storage_image_count=1)
   binding = direct.ComputeBinding(image, direct.ComputeAccess.READ_WRITE)
   source = group.add_render_pass(image)
   source.add_subpass().clear_color((1, 0, 0, 0))
   with direct.DrawScope(device) as frame:
       frame.render_pass(source)
       frame.dispatch(kernel, [binding], groups=(width, height, 1))

``binding_count`` includes buffers and images. In set zero, list the
buffers first and use the final ``storage_image_count`` bindings for images.
Match the shader layout to the image format.

.. list-table::
   :header-rows: 1

   * - ImageFormat
     - GLSL storage declaration
   * - ``RGBA32``
     - ``rgba8`` with ``image2D``
   * - ``RGBA_FLOAT16``
     - ``rgba16f`` with ``image2D``
   * - ``RGBA_FLOAT32``
     - ``rgba32f`` with ``image2D``
   * - ``R32_FLOAT``
     - ``r32f`` with ``image2D``
   * - ``R32_SINT``
     - ``r32i`` with ``iimage2D``

The device must support the format for storage, rendering and sampling.
Declare ``READ``, ``WRITE`` or ``READ_WRITE`` according to the actual
shader accesses. Use separate source and destination images for filters
that read neighbouring pixels. Synchronization between dispatches cannot
order invocations within one dispatch.

``tensor.copy_from_image`` accepts a storage image written earlier in
the frame or in a previous submission, in the three 32-bit component
formats above. Download the `image operations ZIP`_ and run
``python image_operations.py`` for a complete example with two images,
a gain buffer and a second compute submission.

.. _image operations ZIP: ../tutorial/hotfish-sensors.zip

Postprocessing Direct images
----------------------------

Use :ref:`custom-postprocessing` to apply temporal AA, bloom, lens flare
and a view transform to resolved scene-linear images from custom passes.
The processor writes into a destination subpass of your choice.

Recording video
---------------

Wrap the part of the window loop you want to save. Hotfish records the
final colour image after rendering and postprocessing, before presentation.
The MP4 contains H.264 video without audio. Both encoders run in process.

.. code-block:: python

   from hotfish import direct

   with window.record_video("simulation.mp4", fps=60, bitrate=12_000_000) as video:
       while not window.should_close():
           window.poll_events()
           with direct.DrawScope(window) as frame:
               draw_scene(frame)  # Your usual rendering commands.
   print(video.encoder, video.frame_count)

For offscreen rendering, create a graphics device and capture an image
rendered in the current frame. Call ``capture`` once per frame after drawing
to the target and before submitting. Here ``draw_scene`` uses the supplied
render pass.

.. code-block:: python

   device = direct.Device(graphics=True)
   image = device.allocate_image(1920, 1080, format=direct.ImageFormat.RGBA_FLOAT32)
   target = device.add_render_pass(image)
   with direct.VideoRecorder(device, "animation.mp4", fps=30) as video:
       for step in range(120):
           with direct.DrawScope(device) as frame:
               draw_scene(frame, target, step)
               video.capture(frame, image)

In C++, use ``window.recordVideo(path, settings)`` or construct
``hotfish::VideoRecorder recorder(device, path, settings)`` with a
``hotfish::VideoSettings`` value. Keep the device alive through
``recorder.close()``. Closing flushes pending frames and writes the MP4
index. Close explicitly in C++ to receive encoding and file errors.
Python context managers close automatically.

* ``encoder=direct.VideoEncoder.AUTO`` tries Vulkan Video H.264 Main
  first and uses the bundled minih264 encoder if the queue, profile,
  size or session setup is unavailable. Check ``video.encoder`` and
  ``video.fallback_reason`` after the first capture. The adapter flag
  ``video_encode_h264`` only describes queue support. Select ``VULKAN``
  to require hardware or ``SOFTWARE`` to force CPU encoding. Encoding
  errors after recording starts are reported without switching streams.
* ``timing=direct.VideoTiming.FIXED`` preserves each submitted frame.
  At 30 fps the 120 frames above play for four seconds, regardless of
  rendering speed. If three frames are pending the producer waits.
  ``REALTIME`` samples the clock, skips early frames or a full queue
  and holds the last accepted frame until the next one.
* ``fps`` is an integer from 1 to 120. ``bitrate`` is a target in bits
  per second from 100,000 to 50,000,000. Defaults are 60 and 12,000,000.
  The first capture opens the file and sets its dimensions, rounded up to
  even pixels. Later frames scale to that size. Sources are limited to
  4096 pixels per axis, device buffer limits and H.264 level 5.2 throughput.
* RGBA8 and BGRA8 targets supply display values. Linear RGBA float32
  targets are clamped to the SDR range and converted to BT.709. Alpha is
  discarded. Conversion to limited-range 4:2:0 runs on the GPU in both
  modes. Window capture requires a transfer-capable presentation surface.
  Use an offscreen target on other surfaces.

Instancing and indirect draws
-----------------------------

Use a separate binding for attributes that change once per instance.
Here the shader reads a position at location 0, then a translation and
colour at locations 1 and 2. All attributes in a binding share its rate.

.. code-block:: python

   from hotfish import direct, float32

   builder.add_vertex_binding(0, float32, [3])
   builder.add_vertex_binding(1, float32, [3, 4], rate=direct.VertexInputRate.INSTANCE)
   pipeline = builder.attach(subpass)

   with direct.DrawScope(device) as frame:
       frame.pipeline(pipeline)
       frame.vertex_buffer(0, vertices)
       frame.vertex_buffer(1, instances)
       frame.index_buffer(indices)
       frame.draw_indices(36, instance_count=8, first_index=0,
                          vertex_offset=0, first_instance=2)

This draws eight copies starting with instance record 2. The index buffer
binding offset is in bytes. ``first_index`` counts index elements from that
offset. The signed ``vertex_offset`` is added to each index before fetching
a vertex. The C++ equivalents are ``VertexInputRate::instance`` and
``frame->drawIndices(36, 8, 0, 0, 2)``.

A compute shader can supply the draw arguments. Allocate the command
buffer with ``INDIRECT`` usage and add ``STORAGE`` for compute access.
The simplest path uses one command and lets the shader write its
instance count, including zero.

.. code-block:: python

   usage = direct.BufferUsageFlag
   arguments = group.allocate_buffer(20, usage.STORAGE | usage.INDIRECT | usage.WRITABLE)
   output = direct.ComputeBinding(arguments, direct.ComputeAccess.WRITE)
   with direct.DrawScope(device) as frame:
       frame.dispatch(generate, [output])
       frame.pipeline(pipeline)
       frame.vertex_buffer(0, vertices)
       frame.vertex_buffer(1, instances)
       frame.index_buffer(indices)
       frame.draw_indices_indirect(arguments)

Use these packed layouts. Every field occupies one unsigned 32-bit word
except the signed ``vertex_offset``.

* ``draw_vertices_indirect`` takes 16 bytes per record in the order
  ``vertex_count, instance_count, first_vertex, first_instance``.
* ``draw_indices_indirect`` takes 20 bytes per record in the order
  ``index_count, instance_count, first_index, vertex_offset, first_instance``.

In C++, use ``DrawIndirectCommand`` or ``DrawIndexedIndirectCommand`` and pass
a ``BufferRegion`` to ``drawVerticesIndirect`` or ``drawIndicesIndirect``.
The frame tracks compute writes to command, count, index and instance
buffers and inserts the required barriers. It keeps those resources alive
through submission. The producer must keep generated indices and instance
ranges within the bound buffers.

For multiple commands, ``draw_count`` specifies the number of records.
When ``device.adapter.draw_indirect_count`` is true, you can also supply a
``count_buffer`` with ``INDIRECT`` usage. The GPU reads one uint32 at
``count_offset`` and executes at most ``draw_count`` records. Reserve space
for that maximum. Both offsets and the record stride are byte counts
aligned to four. The stride defaults to the packed size.

.. code-block:: python

   frame.draw_indices_indirect(commands, draw_count=capacity, offset=4, stride=24,
                               count_buffer=counts, count_offset=0)

Keep counts within ``device.adapter.max_draw_indirect_count``. A limit of
one still allows many instances in one draw. If
``device.adapter.draw_indirect_first_instance`` is false, write zero to
``first_instance`` and use the instance binding's byte offset to select
the first record. Without GPU count support, use a fixed number of commands
and write an instance count of zero for unused records.

Run ``python samples/indirect_draws.py --validation`` to compare zero, one
and three instances with a direct indexed draw. The sample reads back
only the rendered pixels.

GPU instance culling
--------------------

Use ``direct.InstanceCuller`` for a batch of instances of one mesh. It
tests bounding spheres against the view frustum, packs the surviving
records in input order and writes one indirect command. The GPU can
draw the result immediately, even when the visible count is zero.

Create the culler once at the maximum batch size. Here the pipeline takes
a 16-byte instance record at binding 1 and a ``linalg.Mat4f`` camera
matrix in its push constants. Supply the same projection times view
matrix to the culler and the vertex shader.

.. code-block:: python

   from hotfish import direct

   culler = direct.InstanceCuller(group, capacity, instance_stride=16)
   with direct.DrawScope(device) as frame:
       culler.record_indexed(frame, clip_from_world, bounds, records, count, 36)
       frame.pipeline(pipeline)
       frame.push_constants(bytes(clip_from_world))
       frame.vertex_buffer(0, vertices)
       frame.vertex_buffer(1, culler.instances)
       frame.index_buffer(indices)
       frame.draw_indices_indirect(culler.arguments)

``count`` is the number of candidates. For a mesh without indices, use
``record`` with the vertex count and ``draw_vertices_indirect``.
Both paths use a single draw with ``first_instance`` zero and work
without the optional indirect count feature.

* Supply storage buffers for both inputs. They can come from an earlier
  compute dispatch. Record culling before binding the graphics pipeline,
  since a compute dispatch ends the current render pass.
* Pack each world-space sphere as four float32 values
  ``(x, y, z, radius)``. Enclose the mesh after applying its instance
  transform. The six planes use Vulkan clip depth from zero to w.
  Spheres touching a plane survive that test. Non-finite spheres and
  negative radii are skipped. Geometry hidden by other objects can survive.
* To interleave bounds with instance data, pass the same buffer twice
  and set ``bounds_offset``, ``bounds_stride`` and ``instance_offset``.
  All offsets and strides are byte counts aligned to four. The instance
  stride must be positive and the bounds stride must be at least 16.
* ``source_indices`` maps each packed record back to its zero-based
  uint32 index in the input slice. Only the first visible count entries
  of either output stream are valid. For diagnostics, construct with
  ``host_visible=True`` and wait for submission to complete before
  reading the uint32 count at byte offset four in ``arguments``.

Each recording overwrites the outputs. Draw one view before recording
the next or use separate cullers to keep both results.

Download the `GPU visibility ZIP`_ and run
``python visibility.py --validation --output columns.ppm``. The example
compares both draw paths with CPU culling in full, empty and partial
views, then saves the partial view.

.. _GPU visibility ZIP: ../tutorial/hotfish-visibility.zip

Profiling a frame
-----------------

Call ``enable_profiling()`` once on a frame to time all of its work,
including commands recorded before the call. Submit explicitly to keep
the completion handle. The same calls work on a window or a headless
graphics device.

.. code-block:: python

   with direct.DrawScope(device) as frame:
       frame.enable_profiling()
       drawable.draw(frame)
       submission = frame.submit()

   report = submission.profile()
   print("CPU submit (ms)", report.cpu_submit_milliseconds)
   if report.gpu_milliseconds is not None:
       print("GPU frame (ms)", report.gpu_milliseconds)
       for part in report.passes:
           print(part.label, part.gpu_milliseconds)

``profile()`` waits for this submission and returns a snapshot. In an
interactive loop keep a queue of submissions and call ``ready()`` before
reading an older profile to avoid waiting on the current frame. Results
survive frame slot reuse. Unprofiled submissions return ``None`` immediately.
If the graphics queue lacks timestamps, ``enable_profiling()`` returns
``False`` and the report still gives CPU time with an empty pass list.

CPU submission time starts inside ``submit()`` and ends when the graphics
queue accepts the work. It includes final command recording and excludes
earlier application calls, presentation and the wait for results. GPU time
runs from the first marker through the last recorded operation. CPU and
GPU work can overlap. Do not add their durations.

The list follows GPU execution order, including shadow passes inserted
before scene rendering, each render subpass, individual compute dispatches,
compute batches and copies to tensors. Set ``subpass.profile_label`` to
name a custom subpass. Each GPU duration is the interval between consecutive
timestamps. Dependencies, render target transitions and pipeline overlap can
affect the intervals. Profiling adds query and recording overhead. Leave it
disabled on frames you do not need to measure.

Run ``python samples/render_profile.py --frames 100 --size 512`` for a
headless comparison. Add ``--draw-only`` to omit the image copy during
measurement, or ``--validation`` to check the recording under Vulkan
validation. Both modes check linear pixels before timing.

Background loading
------------------

Workers can call `add_resource_group()` on the same device or parent. Give
each worker exclusive access to its child group while it loads. Hand the
finished group and its resources back together through a future.

.. code-block:: python

   from concurrent.futures import ThreadPoolExecutor

   def load(device, path, vertices):
       group = device.add_resource_group()
       with group.upload_batch():
           texture = group.load_image(path)
           buffer = group.allocate_buffer(len(vertices))
           buffer.set_data(0, vertices)
       return group, texture, buffer

   workers = ThreadPoolExecutor(max_workers=2)
   pending = workers.submit(load, device, "diffuse.png", vertex_bytes)

In the render loop, check `pending.done()` before calling `pending.result()`.
A successful result can be drawn immediately. Hotfish orders the GPU reads
after the transfers. An exception is re-raised by `result()`. Join workers
with `workers.shutdown(wait=True)` before closing the window or releasing
the device or parent group.

Batching is optional. A batch covers staged writes to one group. Full pages
submit automatically, and normal context exit submits the rest. An exception
discards the unfinished page. Earlier submissions and direct writes to
host-visible buffers remain in effect. Discard incomplete assets after
cancellation. Finish the batch before drawing or dispatching with that group.

The bindings release the GIL for native file loads, decoding and transfers.
Python file-like callbacks run with the GIL held. Keep frame submission,
presentation, changes to live render passes, and external buffer handoffs
on the render thread. Synchronize any changes to shared resources yourself.

`device.upload_stats` reports cumulative staged bytes and submissions,
current staging capacity in bytes and whether the device has a separate
upload queue.

Extract the `background loading ZIP`_ and run `python background_loading.py`
with Hotfish 1.4.1 or later. Keep `dragon.png` beside the script. Drag to
orbit the ring while each worker builds a mesh and calls `builder.prepare(group)`.
The render thread attaches at most one completed model per frame.

To compare worker counts, run these commands in the extracted folder.

.. code-block:: shell

   python background_loading.py --headless --workers 1 --loads 24
   python background_loading.py --headless --workers 4 --loads 24

The benchmark excludes the initial model. It reports submitted MiB/s,
the largest staging capacity sampled at a frame boundary and the 50th,
95th and 99th percentiles of wall-clock frame intervals during loading.
These include CPU work and waits. A shared queue is supported. Add
`--require-separate-queue` to fail if uploads share the rendering queue.
Use `--adapter UUID` to select another device.

.. _background loading ZIP: ../tutorial/hotfish-background-loading.zip

Inline ray queries
------------------

Create a ray scene with `device.ray_scene()` or `resources.ray_scene()`.
Hotfish uses Vulkan acceleration structures and inline queries when the
adapter and queue support them. Otherwise the shader traverses a two-level
bounding volume hierarchy (BVH) on the GPU. `device.adapter.ray_query`
reports adapter support and `rays.native` reports the selected backend.
Pass `software=True` to force the BVH shader on any adapter.

.. code-block:: python

   rays = device.ray_scene()
   shape = device.ray_geometry(mesh)  # geom.TriangleMesh
   instance = rays.add_instance(shape, material=12, mask=1)
   rays.add_instance(direct.RayGeometry.sphere((0, 0, 1), .5), material=3)
   rays.build()

Each instance has an invertible, affine local-to-world transform (identity by
default), a 24-bit material ID and an 8-bit visibility mask (default 255).
Instances can share geometry. Add all instances before the first build.
Use `rays.set_transform(instance, matrix)` to move an instance or
`shape.update(mesh)` to replace triangles with the same triangle count.
Call `rays.build()` outside a frame after edits. This is synchronous and
preserves existing shader bindings. Moving instances reuses the geometry
trees. Create a new scene to change instance counts or primitive counts.

`RayGeometry.box(lower, upper)` creates a solid box. For a custom surface
use `RayGeometry.procedural(lower, upper, intersection)`. The last argument
is a GLSL function body that returns the nearest distance in the interval
`[tMin, tMax]` or `-1.` for a miss. On a hit, assign an outward object-space
`vec3 normal`. The local ray is `o + t*d`. Keep `d` unnormalized to preserve
world-space distances. The local bounds `lower` and `upper` must enclose the
surface. Both backends use this same function.

ShaderGraph binds the scene automatically. For a custom compute shader,
insert `rays.glsl(set=0, binding=0)` after the GLSL 460 version directive
and bind `rays.buffer` as read-only storage at that location on the same
device. Call `hfTrace(origin, direction, tMin, tMax, mask)` for an `HfHit`
or `hfVisible(origin, target, epsilon, mask)` for a float. Use a GLSL
`uint` mask. The fields match ShaderGraph with `frontFacing` in GLSL.

.. automodule:: hotfish.direct
