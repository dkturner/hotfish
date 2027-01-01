.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Scene graphs
============

Load an OBJ, glTF, or Blender file into a `Scene`. To build a model from
Python data, use `Scene.add_triangle_mesh()` with an XYZ position per vertex
and a triple of zero-based vertex indices per triangle. Supply normals for
lighting and UV coordinates when the material uses a texture.

A glTF camera stays on its named node, including when its parent is
animated. Loading a scene leaves your renderer's view unchanged. To select
the imported view and projection, use the same clip and time as the model.

.. code-block:: python

   camera = root.find("Lens").camera
   graph.set_projection(camera)
   graph.camera(camera.view(clip, time=.5))

Omit the arguments to ``camera.view()`` for the rest pose. Perspective
cameras expose ``yfov`` in radians and optional ``aspect_ratio``. An absent
aspect uses the render target. Orthographic cameras expose ``xmag`` and
``ymag`` as half extents. Both expose ``znear``, ``zfar`` and ``orthographic``.
A missing perspective far plane means infinity. To override the view,
call ``graph.camera(eye, target, up)``. Call ``graph.set_projection()``
to restore the default lens.

For an imported Blender polygon mesh, `mesh.geometry().to_triangle_mesh()`
retains the original 3D corners of nonplanar quads. Rendering, CPU ray
picking and solid operations use the same split along the shorter valid
diagonal. Conversion still requires planar faces for polygons with more
than four corners or with holes. Call `validate_solid()` before using a
converted surface as a closed volume.

When the Blender material output connects directly to a Principled BSDF,
unlinked Base Color and Roughness inputs are available as
`material.param("baseColor")` (linear RGB) and `material.param("roughness")`
(a float). Each material keeps its own values even when it shares a
technique. Linked sockets still evaluate their shader graphs.

For tangent-space normal maps, set the image to **Non-Color** in Blender.
The Image Texture node chooses where to sample the image. The Normal Map
node's UV Map field chooses the directions of the red and green channels
on the surface. Set both to the UV layer used for baking. An empty name
selects the mesh's render UV layer, which can differ from the active layer
in the UV editor. Hotfish reads the OpenGL or DirectX convention and
evaluates the Strength socket, including linked values.

The importer stores the tangent direction in XYZ and the orientation of
the UV island in W. Mirrored panels keep separate frames at their seam.
Each material slot can select its own layer. If a single material needs
several frames, tangent-space vector displacement takes priority for the
mesh tangent stream, followed by the first normal map. Other normal maps
use position and UV derivatives on the deformed surface. These estimates
can differ from the frame used for baking. A missing or collapsed map
leaves the surface normal unchanged. Principled materials shade both
sides unless Backface Culling is enabled in Blender.

`add_apply()` associates a transform or material with the node it draws.
`Scene.add_transform()` accepts a `linalg.Mat4f` or four columns of four
numbers. It copies the matrix. Omitting the matrix gives the identity.

.. code-block:: python

   from hotfish import geom, linalg, pyscene

   scene = pyscene.Scene()
   box = scene.add_mesh(geom.PolygonMesh.cuboid(2, 3, 1))
   offset = linalg.translation(linalg.Vec3f(0, 0, 0.5))
   transform = scene.add_transform(offset, name="offset")
   scene["root"] = scene.add_apply().set(transform).then(box)

`scale()`, `rotate()`, and `translate()` modify the same transform and apply
to points in call order. Use `scale(s)` for uniform scaling or `scale(x, y, z)`
for separate factors along the parent axes. Call `translate()` last to keep
the offset independent of the rotation and scale.

`rotate(x, y, z, angle)` and `rotate(axis, angle)` take an axis and an
angle in radians. The axis is normalized automatically. Positive angles
follow the right-hand rule. For example, `rotate((0, 0, 1), pi / 2)`
turns the positive X axis toward positive Y.

.. versionchanged:: 1.4.1
   If you previously passed a quaternion to `rotate()`, change the call
   to `rotate_quaternion(x, y, z, w)`. Four positional arguments to
   `rotate()` now describe an axis and an angle.

This example doubles the width, rotates 90 degrees about the Z axis, then
moves the result one unit along X.

.. code-block:: python

   from math import pi

   transform = (scene.add_transform()
                .scale(x=2, y=1, z=1)
                .rotate(x=0, y=0, z=1, angle=pi / 2)
                .translate(x=1, y=0, z=0))
   scene["root"] = scene.add_apply().set(transform).then(box)

For background loading, configure a builder on a worker and call
`prepare(group)` once. This stages textures and geometry and prepares
descriptors and shaders that are independent of the presentation pass.

.. code-block:: python

   def load_model(device, filename):
       group = device.add_resource_group()
       scene = pyscene.Scene()
       root = scene.load_gltf(filename)
       builder = scene.add_renderer()
       model = builder.add_drawable(root)
       builder.prepare(group)
       return group, builder, model

On the render thread, retrieve the result from the completed future.
Keep the same group, scene and shadow settings through `create()`.

.. code-block:: python

   group, builder, model = pending.result()
   graph = builder.create(group, render_pass)
   drawable = graph.drawable(model)

The render thread attaches the pipelines, resolves pass-dependent lighting
and initializes any rig compute work. Calling `create()` directly performs
both phases. The builder consumes its mesh streams during preparation.

`create_drawables()` produces a render graph and one drawable for each input
node. To supply GPU-computed positions or normals, pass a packed `TensorView`
to `bind_vertex_buffer()` before `create()`. Use one row per vertex with the
attribute's component count and dtype.

For an imported skeletal model, `graph.rig()` exposes joint names, poses,
parent indices, and parent transforms. `rig.record(frame, pose=view)` accepts
a packed float32 tensor view with shape `(joint_count, 10)`. Each row holds
local translation, quaternion in x, y, z, w order, and local scale. Use
`rig.pose_view(frame)` as a Tensor program output to write directly to the
rig's pose storage for that frame.

For CPU spatial queries on a skinned primitive, build its triangle BVH once
with `mesh.bounding_volume_hierarchy()`. Use the same vertex order and triangle
indices as the rendered primitive. After recording skinning, obtain the current
frame's packed mesh-space positions with `rig.deformed_vertices(frame, primitive, "position")`.
Copy that buffer region to host-visible storage and wait for the submission.
Then call `tree.refit(memoryview(readback.view.buffer.get_data()).cast("f"))`
with the packed XYZ data. Ray and overlap queries now use the new pose in mesh space.

`OrbitControl` uses middle mouse dragging to orbit, Shift+middle dragging to
pan, and scrolling to zoom. Call its `update()` after polling input. Pass
`allow_input=False` while another control owns the pointer. Call `frame()`
to set a new orbit target and camera distance. The `cloth tutorial`_ uses
the orbit control with a scene graph.

`AxisDrag` converts pointer movement into a signed offset along a world axis
or an angle in radians. Create it when the pointer presses a handle, then call
`update()` with each new pointer position. When picking before drawing, call
`RenderGraph.prepare_projection()` with the current frame to update the
projection used by `world_ray()` and `screen_coordinate()`. The projection
can also be used for direct draw commands.

Imported animation clips
------------------------

`Scene.animations` contains the clips imported from glTF and the Actions
imported from Blender. Each clip has a `name` and a `duration` in seconds.
A clip can drive local translation, rotation, and scale for multiple objects
and skin joints on one timeline. Blender Actions use the file's frame rate and
start at the first supported key. glTF clips use the asset's timestamps.

.. code-block:: python

   model = scene.load_gltf("character.glb")
   clip = scene.animations.find("Walk", root=model)
   graph, character = scene.create_drawables(window, [model])
   player = graph.bind_animation(clip)

   with direct.DrawScope(window) as frame:
       player.apply(frame, time_seconds=0.75)
       character.draw(frame)

`player.seek(t)` samples the clip and sets `player.time`. Call
`player.apply(frame)` to use that sample, or pass a time to `apply()` to seek
and apply together. Times are clamped to the clip's duration. Apply the
animation each frame before drawing its targets so the player can queue
skinning for the current frame. Apply animated light transforms before the
first draw in the graph. Bone channels use the rig's rest values for unkeyed
joints.

Use `root` to resolve a clip name shared by multiple imports. Pass
`drawables=[character]` to `bind_animation()` to limit playback to one
rendered instance. Separate players can apply the same clip to different
instances at different times. The imported pose snapshots are also available
through `rig.poses` and `rig.apply_pose()`.

Mesh morph targets
------------------

Both `Scene.load_blender()` and `Scene.load_gltf()` accept the keyword
`morph_mode`. The default, `pyscene.MorphMode.BAKE`, applies the file's saved
weights to the geometry and discards the targets and their weight tracks.
Other channels in the same clip remain available. For glTF, a node's weights
override the mesh defaults. Omitted defaults are zero.

Use `pyscene.MorphMode.RETAIN` to keep the basis geometry and its target
deltas. The first draw uses the saved weights. A clip bound with
`graph.bind_animation()` drives the weights of its selected drawables.
You can also supply weights directly, in the order given by `morph.names`.

.. code-block:: python

   model = scene.load_blender("face.blend", morph_mode=pyscene.MorphMode.RETAIN)
   graph, face = scene.create_drawables(window, [model])
   morph = graph.morph(0)
   weights = morph.weights
   weights[morph.names.index("Smile")] = 0.6
   morph.weights = weights

   with direct.DrawScope(window) as frame:
       morph.record(frame)
       face.draw(frame)

All material primitives of a logical mesh share its weights. Separate
drawable instances can use different weights. On a skinned mesh,
`rig.record(frame)` applies the current morph weights before skinning, so one
recording suffices. Use `graph.morph_count(drawable_id)` to enumerate morph
instances and `mesh.morph_targets` to inspect their mesh-space deltas.

The Blender loader supports relative shape keys, including per-key references
and vertex-group masks. Muted keys start at zero. Retained shapes blend
per-target shading directions, so lighting on a mixture can differ from
Blender's normals calculated on the final shape. The glTF loader supports
position, normal and tangent XYZ deltas, sparse accessors, and step, linear
and cubic-spline weight tracks.

glTF materials
--------------

`Scene.load_gltf()` imports metallic-roughness materials. The default
``baseColorFactor`` is white with full opacity. Both ``metallicFactor``
and ``roughnessFactor`` default to 1. A primitive that omits its material
uses these defaults through `Mesh.fallback_material`. Applying a material
to an enclosing node overrides that fallback.

Use `Material.texture()` to inspect an imported texture and
`Texture.uses_srgb` to check how the renderer reads it. Each texture
selects its own UV set, starting at zero. For example,
``material.param("baseColorTextureUV")`` gives the UV set for a bound
base colour texture. The same image can supply colour and linear data.

* ``baseColorTexture`` supplies sRGB colour and linear alpha. Its decoded
  values multiply the base colour factor and the linear ``COLOR_0`` vertex
  colours. RGB vertices have an implicit alpha of 1.
* ``metallicRoughnessTexture`` supplies linear roughness in green and
  metalness in blue. Each multiplies its corresponding factor.
* ``normalTexture`` supplies a linear tangent-space normal. ``normalScale``
  scales X and Y before normalization. Export tangents to preserve the
  handedness of mirrored UV islands. When tangents are missing, the
  renderer estimates them from screen-space position and UV derivatives.
  This can differ from the tangent frame used to bake the texture.
* ``occlusionTexture`` uses linear red. ``occlusionStrength`` blends from
  full visibility at 0 to the sampled value at 1. Like the ``occlusion``
  input to `ShaderGraph.pbr()`, this affects indirect diffuse lighting
  only. This includes diffuse light from the environment or the built-in
  sky when using fallback lighting.
* ``emissiveTexture`` supplies sRGB colour. The renderer multiplies the
  decoded colour by ``emissiveFactor``, which defaults to black.

``OPAQUE`` ignores alpha. ``MASK`` keeps fragments whose alpha is greater
than or equal to ``alphaCutoff`` (default 0.5). ``BLEND`` uses the
translucent pass. The shadow pass applies the same cutoff to masked casters.
Single-sided materials discard back faces. A ``doubleSided`` material
reverses the shading normal on back faces, accounting for reflected
node transforms.

Run ``python samples/gltf_materials.py --validation`` to compare imported
panels with matching ShaderGraph surfaces in forward and deferred modes.
The sample checks four interior pixels per case in linear floating-point
RGBA before the view transform. The absolute tolerance is 0.003 per channel.

Scene lights
------------

Meshes without a material or an imported fallback use the built-in ``pbr`` shader with a white
base colour, metallic factor 0 and roughness 0.5. To match the same
appearance with an explicit material, set all three factors. Built-in
PBR, glTF and ShaderGraph PBR materials use the same lighting equations
in the forward and deferred passes. The built-in technique uses an
index of refraction of 1.4. Pass ``ior=1.4`` to ``ShaderGraph.pbr()``
to match it.

.. code-block:: python

   white = (scene.add_material("pbr")
            .set_param("baseColorFactor", (1, 1, 1, 1))
            .set_param("metallicFactor", 0.0)
            .set_param("roughnessFactor", 0.5))

`Scene.add_light()` creates a directional, point, spot, or area light. Pass
the light as a scene root or place it under a node included in the render
graph. Every collected light illuminates the graph's PBR surfaces.
An HDR environment contributes indirect light alongside these lights.
When both the environment and scene lights are absent, a built-in sun
and sky light illuminate the scene.

.. code-block:: python

   sun = scene.add_light("Sun", type=pyscene.LightType.DIRECTIONAL,
                         direction=(1, -1, -2), intensity=1.5)
   bulb = scene.add_light("Bulb", type=pyscene.LightType.POINT,
                          position=(0, 0, 2), color=(1, .65, .4), intensity=8, range=6)
   spot = scene.add_light("Spot", type=pyscene.LightType.SPOT,
                          position=(2, 0, 3), direction=(-1, 0, -2), intensity=12,
                          inner_angle=.2, outer_angle=.45)
   panel = scene.add_light("Panel", type=pyscene.LightType.AREA,
                           position=(0, 0, 4), intensity=20, radius=1.5)
   graph, draw_model, *_ = scene.create_drawables(window, [model, sun, bulb, spot, panel])

   # Update a light before drawing the next frame.
   bulb.position = (1, 0, 2)

Positions and directions are local to the light node. An `Apply` with a
`Transform` places a light in its parent coordinate system when the graph is
built. Light properties can be edited between frames. A directional light's
`intensity` is the irradiance it delivers. Point and spot lights have
inverse-square falloff. Their optional `range` is in world units, with zero for
an unbounded light, and their `radius` softens the falloff to
1 / (d² + radius²) near the light. Spot angles are half-angles in radians. Use
`set_cone(inner_angle, outer_angle)` to change both together.

An area light is a one-sided disk of the given `radius` that faces along its
`direction` and lights only what is in front of it. Its `intensity` is
measured along that direction and falls off with the cosine of the angle from
it. Lighting is exact for surfaces that face the disk, and approximate for
other surfaces close to it.

The Blender loader imports sun, point, spot, and area lights. It converts
Blender's watts to these units and draws square and rectangular area lights
as disks of the same area. It ignores the spread of area lights and blackbody
light colors.

Shadows and lighting strategies
-------------------------------

Set `scene.shadow_mode` before creating a graph or set `builder.shadow_mode`
on an individual renderer. `ShadowMode.AUTO` selects `DEFERRED` at ten scene
lights when the device and render pass support it. `PER_LIGHT` evaluates
lighting and shadows in the material's fragment shader. `DEFERRED` first writes
opaque PBR materials to a G-buffer and then lights them in a fullscreen
subpass. `NONE` uses per-light shading with all shadow maps disabled, including
for lights with `casts_shadows=True`. Other materials draw forward, and blended
draws follow in the translucent subpass. The graph's read-only `shadow_mode`
reports its selected strategy.

Deferred lighting uses a single-sampled pass. Pass a fresh single-sampled
`RenderPass` or let Hotfish create one. Auto mode uses `PER_LIGHT` for existing
subpass layouts, multisampled passes, and devices without G-buffer support.

Enable shadow maps on directional or spot lights before building the graph.
By default, each light with `casts_shadows=True` gets one sampled 32-bit depth map.
Opaque triangle meshes cast solid shadows. Generated alpha-tested materials
evaluate their cutout in the depth pass, including glTF base colour textures,
vertex alpha and the material cutoff. Blended surfaces do not cast shadows.
You can toggle `casts_shadows` between frames on a light with an allocated
map. Rebuild the graph to allocate additional maps or change their resolution.

.. code-block:: python

   scene.shadow_mode = pyscene.ShadowMode.AUTO
   scene.shadow_settings = pyscene.ShadowSettings(
       resolution=1024, depth_bias=.00025, slope_bias=3, filter_radius=2)
   sun = scene.add_light("Sun", direction=(1, -1, -2), casts_shadows=True)
   graph, model, *_ = scene.create_drawables(window, [root, sun])

   # Switch to hard shadows between frames.
   graph.shadow_settings = pyscene.ShadowSettings(resolution=1024, filter_radius=0)

The default resolution is 512 × 512. A filter radius of 0 compares one texel.
The default radius of 1 averages a 3 × 3 square of depth comparisons
(percentage-closer filtering). The maximum radius of 4 uses 81 comparisons.
`depth_bias` defaults to 0.00025 in normalized depth. `slope_bias` defaults
to 1.5 and scales with surface slope and the reciprocal of the resolution.
Increase it if wider filters cause speckling on sloped surfaces. Excessive
bias can separate the shadow from its caster. Both biases must be finite
and nonnegative.

The graph fits a single directional map to the submitted geometry. Spotlights also
use their cone and range. Static meshes use cached bounds. For skinning,
animated positions and tensor streams, the GPU computes bounds from the
current vertices after deformation and before the shadow passes. Record
the deformation before drawing. No vertex readback is required.

If you know the full motion range, call
`builder.set_mesh_bounds(mesh, minimum, maximum)` after adding the drawable.
Supply two local-space XYZ corners enclosing all poses. This skips the GPU
reduction for that mesh and lets the renderer reject casters outside a
spotlight or directional cascade. External position buffers without storage
usage require this box when shadow maps are enabled. Automatic fitting sees
the vertex buffer before any custom vertex shader displacement.

Directional cascades and ambient occlusion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a large outdoor scene, distribute shadow detail across camera depth.
This setup allocates three maps per directional light that casts shadows,
one per shadow-casting spotlight and one camera depth image for screen-space
ambient occlusion (SSAO).

.. code-block:: python

   quality = dict(resolution=1024, cascade_count=3, cascade_distance=40,
                  cascade_lambda=.65, ssao_radius=.4)
   scene.shadow_settings = pyscene.ShadowSettings(**quality, ssao_strength=1)
   sun = scene.add_light(direction=(1, -1, -2), casts_shadows=True)
   graph, model, *_ = scene.create_drawables(window, [root, sun])

   # Disable the camera depth pass while retaining the cascades.
   graph.shadow_settings = pyscene.ShadowSettings(**quality, ssao_strength=0)

Set `cascade_count` to 2, 3 or 4 for camera-relative maps. Each slice uses
a fixed scale for a given lens and snaps to whole light-space texels as the
camera moves. The renderer blends shadows over the final 10% of each slice.
The last slice fades to full light at `cascade_distance` (default 50 world
units along the view axis) or the camera far plane, whichever comes first.
Choose a distance that covers the receivers that matter in your shot.
`cascade_lambda` interpolates between equal spacing at 0 and logarithmic
spacing at 1. Larger values put more detail near the camera. A near plane
at zero uses equal spacing. The default count of 1 ignores both parameters.

SSAO samples a separate camera depth image at the configured map resolution.
`ssao_radius` sets the neighbourhood in world units (default 0.5). Start
near the size of the local details you want to shade. `ssao_strength`
defaults to zero. At positive strength the effect multiplies material
occlusion on the indirect diffuse term of opaque and cutout PBR surfaces.
Environment reflections, direct lights and emission are unchanged. For
scenes with explicit lights, use an HDR environment to supply indirect
diffuse light. Scenes without lights or an environment use the built-in
diffuse fallback. SSAO can only see the nearest surface at each on-screen
sample and misses hidden and offscreen occluders.

You can adjust distance, split distribution, radius and strength between
frames. Set a positive strength at graph construction to allocate the
camera depth pass, then toggle it independently of shadow maps, even in
`ShadowMode.NONE`. Changing resolution or cascade count requires a new graph.

Run ``python samples/shadows.py`` to see a moving cutout cast a patterned shadow
across a rippling sheet. Drag with the middle mouse button to orbit and scroll
to zoom. Press **Space** to pause the animation, **S** to toggle shadows and
**F** to switch between hard and filtered shadows. Add ``--deferred`` to use
deferred lighting.

Run ``python tests/shadow_quality.py`` from the source tree to check moving
cameras, cascade transitions, batched views and the lighting terms affected
by SSAO. Run ``python samples/shadows.py --check --validation`` for a headless comparison
of a skinned cutout and a moving tensor-driven sheet in both lighting modes.
Run ``python samples/spline_cloth.py`` for the interactive curtain, or add
``--skirt`` to see a garment casting a shadow as it moves.

.. image:: cloth-shadow.png
   :alt: Pleated curtain casting a shadow with a rippled edge on a grey floor.

HDR environments
----------------

Run ``python samples/hdr_environment.py`` for a studio with roughness
increasing from left to right. The top row is metallic and the lower row
is dielectric. Supply an equirectangular Radiance ``.hdr`` file as the
first argument to change the lighting.

.. image:: hdr-studio.png
   :alt: Five gold and five blue spheres reflecting warm and cool studio lights at increasing roughness.

.. code-block:: python

   from pathlib import Path
   from hotfish import pyscene

   scene.environment = pyscene.Environment(Path("studio.hdr"), resolution=128)
   scene.environment_settings = pyscene.EnvironmentSettings(intensity=1.2)
   scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.AGX)
   graph, model = scene.create_drawables(window, [root])

   # Rotate the illumination by a quarter turn and hide the sky.
   graph.environment_settings = pyscene.EnvironmentSettings(
       rotation=1.5707963, intensity=1.2, background=False)

For procedural skies, ``Environment.from_rgb(width, height, rgb)`` accepts
a flat sequence of interleaved linear RGB floats. Values can exceed 1.
The top row points towards +Z and the centre faces +X. Rotation is in
radians about +Z. Intensity scales the sky, diffuse irradiance and
reflections. Hiding the sky preserves lighting.

The CPU filters the panorama when you construct the environment. The
resolution is the edge length of the sharpest cubemap face, a power of
two from 8 to 512. Reuse the environment across scenes to share the
baked diffuse and GGX cubemaps. Each graph uploads the maps and a
precomputed BRDF lookup. Assign a new environment or ``None`` on the
scene before building a new graph. Changing the graph's controls takes
effect on the next draw without rebaking.

Antialiasing and optical effects
--------------------------------

Set ``scene.post_processing`` before building the graph. The graph can
target a window or a fresh 2D render pass. MSAA and temporal AA determine
the pass structure. You can animate bloom, flare and threshold between
frames on the same graph.

.. code-block:: python

   scene.post_processing = pyscene.PostProcessing(
       samples=4, temporal_aa=True, bloom=0.14, lens_flare=0.045,
       threshold=1.0)
   graph, model = scene.create_drawables(window, [root])
   print(graph.sample_count)
   graph.set_optics(bloom=0.25, threshold=1.5)
   print(graph.post_processing.lens_flare)  # Still 0.045

``set_optics`` changes only the supplied values. They must be finite
and nonnegative. With both strengths at zero the renderer skips highlight
extraction and blur. It retains the filters for subsequent use. To start
with all effects off and enable them later, use
``pyscene.PostProcessing(dynamic_optics=True)``. This reserves the HDR
path on graphs that would otherwise draw straight to their target.

* ``samples=0`` inherits the pass setting. The default forward window
  pass requests four samples. Use 1 to disable MSAA or a power of two
  up to 64. Hotfish selects a supported count at or below the request.
  Deferred lighting requires one sample and can use temporal AA.
* ``temporal_aa`` jitters the projection on a 16-frame cycle. Hotfish
  reprojects previous colour using the camera and depth, rejects depth
  mismatches and clips colour to the current neighbourhood. The resolve
  outputs opaque alpha. For generated scene shaders, a motion pass
  accounts for animated model transforms, transforms passed to
  ``drawable.draw`` and vertex motion from skinning and retained morphs.
  Record rig and morph updates before drawing. The GPU saves the deformed
  positions once per drawn primitive after all instances read the previous
  positions. When drawing one drawable multiple times, keep the instances
  in the same order across frames. Supply explicit motion vectors through
  :ref:`custom-postprocessing` for translucent geometry, external vertex
  streams or custom shader displacement. Call ``graph.reset_history()``
  after a cut, teleport or other sudden change.
  Resizing and changing environment settings reset history automatically.
* ``threshold`` selects the linear luminance above which highlights
  contribute to both optical effects. ``bloom`` scales their blurred glow.
  ``lens_flare`` scales screen-space ghosts and a halo around the optical
  centre. Each strength defaults to zero.

With temporal AA or optical effects enabled, Hotfish resolves MSAA in
linear HDR, accumulates temporal samples, adds the glow and flare, then
applies the view transform. Canvas overlays are composited last. With
the default ``ViewTransform.NONE``, float targets keep HDR values. Use
``AGX`` or ``KHRONOS_PBR_NEUTRAL`` to compress highlights for display.

The C++ equivalents are ``Scene::environment``, ``Scene::environmentSettings``,
``Scene::postProcessing`` and ``RenderGraph::resetHistory()``. Run
``python samples/hdr_environment.py --check --validation`` for a headless
forward and deferred comparison before tone mapping.

.. _sensor-outputs:

Sensor outputs
--------------

A ``pyscene.SensorTarget`` captures several measurements of the same visible
surface in one pass. Pass its ``subpass`` to a scene renderer or attach a
Direct pipeline. Choose the channels when creating the target. The default
order is shown below. All channels use zero for background and row zero
is at the top. B is the batch size, H the height and W the width.

.. list-table::
   :header-rows: 1

   * - SensorChannel
     - GLSL output
     - Tensor
     - Meaning
   * - COLOR
     - vec4
     - float32 (B,H,W,4)
     - Scene-linear RGBA, including HDR values
   * - DEPTH
     - float
     - float32 (B,H,W)
     - Negative view-space Z in scene units, metres for metre-scale models
   * - NORMALS
     - vec4
     - float32 (B,H,W,4)
     - Camera-facing world-space geometric unit normal and validity (1)
   * - OBJECT_ID
     - int
     - int32 (B,H,W)
     - Positive drawable label, defaulting to drawable index plus one

For example, use a single graph to measure a model from two positions.
This example requests only depth and labels.

.. code-block:: python

   from hotfish import direct, pyscene

   channel = pyscene.SensorChannel
   target = pyscene.SensorTarget(device, 320, 240, batch=2,
                                 channels=[channel.DEPTH, channel.OBJECT_ID])
   graph, draw = scene.create_drawables(device, [model], target.subpass)
   draw.object_id = 17
   depth = target.tensor(channel.DEPTH).view
   labels = target.tensor(channel.OBJECT_ID).view
   with direct.DrawScope(device) as frame:
       for i, eye in enumerate([(0, -3, 1), (3, 0, 1)]):
           graph.camera(eye, (0, 0, 0))
           target.begin(frame)
           draw.draw(frame)
           target.record(frame, i)
       # Record a tensor program here with depth and labels as inputs.

Each ``begin`` starts a cleared view. A draw can also start the pass
automatically. Use ``begin`` explicitly for an empty view. Call ``record``
before switching passes. It ends the pass and copies the enabled
attachments on the GPU to the selected batch slice. Only read slices
you have recorded. A slice is reused when you write to its index again.
``target.image(channel)`` is the shared attachment for the latest view,
so sample it before the next view draws. Keep the target alive with
its graph and tensor views. For CPU readback, pass ``host_visible=True``
and wait for the submission before reading the buffer.

Sensors default to one sample per pixel. Request MSAA on the target
independently of the scene's postprocessing settings.

.. code-block:: python

   target = pyscene.SensorTarget(group, 640, 480, multisample_level=direct.MultisampleLevel.X4,
                                 storage=True)
   print(target.sample_count)

The sample count can fall back to a lower supported value for the selected
attachments. With MSAA, ``record`` resolves all channels before copying.

* Colour averages the linear RGBA samples, including zero-valued background.
* Depth, normal and integer ID all come from the sample with the smallest
  hardware depth. The lowest sample index wins ties. This preserves exact
  labels and keeps normals on the same surface as the depth measurement.
  A partly covered pixel can have a valid label and fractional colour coverage.
* Selection uses the raster depth buffer even when the requested channels
  omit linear depth. Direct pipelines must write hardware depth with near
  objects closer to zero. Keep depth testing and depth writes enabled.

Enable ``storage=True`` to use the resolved images with compute shaders.
A dispatch after ``record`` can update the image without changing the
tensor slice already copied. Consume the image before the next view.

Scene graphs use a forward pass with the generated material shaders. Opaque and alpha-tested surfaces participate. Blended surfaces,
sky, horizons, display transforms and postprocessing are excluded. A
drawable supplies one ID for all of its meshes. Use separate drawables for
parts that need distinct labels. Normals come from rasterised geometry
after vertex deformation and exclude shading details such as normal maps.
Depth is the distance along the optical axis. A point outside the centre
of the image can have a longer distance along its viewing ray.

For Direct, write every requested output in ``target.channels`` order at
consecutive locations starting at zero. Disable blending. For the subset
above declare ``layout(location=0) out float depth;`` and
``layout(location=1) out int label;``. Your shader supplies the values
in the spaces listed above. Use an integer sampler for the ID image.

The `camera sensors ZIP`_ includes a same-frame GPU tensor program.
Run ``python sensors.py --samples 4 --output sensors.ppm`` to check two distances
and save a four-panel preview. Existing ``physics.PoseCamera`` and
``RobotCamera`` retain their packed observations.

.. _camera sensors ZIP: ../tutorial/hotfish-sensors.zip

.. _custom-postprocessing:

Postprocessing custom shaders
-----------------------------

``pyscene.PostProcessor`` runs the same filters on Direct images, including
images produced by custom shaders. Create it once with a destination
subpass. It can share the destination pass with other subpasses such
as a canvas overlay. Keep all inputs separate from the destination.

.. code-block:: python

   from hotfish import direct, pyscene

   group = device.add_resource_group()
   hdr = group.allocate_image(width, height, direct.ImageFormat.RGBA_FLOAT16)
   depth = group.allocate_image(width, height, direct.ImageFormat.D32_FLOAT)
   velocity = group.allocate_image(width, height, direct.ImageFormat.RGBA_FLOAT16)
   post = pyscene.PostProcessor(
       group, destination.add_subpass(), hdr, depth, velocity,
       view_settings=pyscene.ViewSettings(pyscene.ViewTransform.AGX))
   post.set_optics(bloom=0.1, lens_flare=0.03, threshold=1.2)

   # In the render loop, use the same jitter for all three inputs.
   jitter = post.jitter()
   with direct.DrawScope(device) as frame:
       draw_inputs(frame, hdr, depth, velocity, jitter)
       post.draw(frame, current=clip_from_world, previous=previous_clip_from_world,
                 jitter=jitter)

``draw_inputs`` stands for your own draw calls. Use single-sample or resolved
2D images with the same dimensions as the destination. Supply scene-linear
RGBA float16 or float32 colour. The optional depth input enables temporal
AA. Use a D32 depth pass or the red channel of an RGBA float image.
Depth must be the Vulkan window depth in [0, 1] produced by the matching
projection. Resolve colour and depth before invoking the processor.

Pass unjittered world-to-clip matrices as ``linalg.Mat4f`` values.
Omitting ``previous`` uses the last submitted camera. Jitter is the
projected displacement in pixels, positive right and down. To apply
the recommended jitter in a vertex shader, add
``2.0 * jitter / extent * gl_Position.w`` to ``gl_Position.xy``.
Pass zero jitter if the input was rendered without a projection offset.

Motion is optional. Without it the camera and depth determine the history
lookup. With it, write **previous UV minus current UV** into RG of an
RGBA float image for every pixel. Use normalized, top-left-origin UVs
including camera motion and excluding projection jitter. A surface
moving right by eight pixels has horizontal motion ``-8 / width``.
The camera transform still supplies the expected previous depth for
visibility checks. Use the two matrices corresponding to the supplied depth.

Draw once per submitted temporal frame. Call ``post.reset_history()``
before taking the next jitter sample after a cut. If the target size
changes, recreate the inputs and the processor. The C++ equivalent is
``hotfish::scene::PostProcessor`` in ``<hotfish/scenegraph.hpp>``, with
``draw``, ``jitter``, ``setOptics`` and ``resetHistory``. Both the processor and
``RenderGraph`` expose their current settings through ``postProcessing()``.

View transforms
---------------

A render graph can map the light it draws to display colors, as Blender's
color management does. Set `scene.view_settings` before creating the graph,
and change the graph's `view_settings` between frames:

.. code-block:: python

   scene.view_settings = pyscene.ViewSettings(pyscene.ViewTransform.AGX)
   graph, model = scene.create_drawables(window, [bridge])

   # Darken the whole view by one stop from the next frame.
   graph.view_settings = graph.view_settings.replace(exposure=-1)

`ViewTransform.NONE`, the default, draws straight into the render target: an
8-bit target clips light at 1, and a float target keeps it. `STANDARD` clips
light at 1 after exposure. `AGX` compresses highlights and fades bright colors
to white, as Blender's default AgX does, and matches Blender's sRGB display to
within a few 8-bit levels. `KHRONOS_PBR_NEUTRAL` keeps base colors exact and
compresses highlights only. `exposure` scales light by 2 to its power, in
stops, before the transform. `gamma` raises the sRGB-encoded result to
1/gamma, as Blender's gamma does. `ViewSettings` values cannot be changed in
place: assign a new one, or a copy from `replace()`.

With a transform, the graph draws its scene into a 16-bit float attachment,
so translucent surfaces blend light brighter than 1. A view subpass after the
scene subpasses then maps it to the target. Without a separate
postprocessing pass it transforms each MSAA sample before averaging. A graph created with a `Subpass` needs it
to end its pass, as for translucent surfaces. Because the transform decides
whether the graph has a view subpass, a graph cannot change between `NONE` and
another transform. Everything the graph draws passes through the transform,
including emissive surfaces and textures from other render passes, as in
Blender. `CanvasRenderer(document, graph)` draws the canvas over the
transformed scene.

`load_blender()` sets the scene's view settings from the file's color
management. It draws Filmic as AgX, and other transforms that it does not
support as Standard. It ignores looks and curves.

Shader graphs
-------------

Use `ShaderGraph` to build a vertex and fragment shader for a scene technique.
Graph values support arithmetic with other values or numeric literals.
`split()` and indexing return scalar components. `param()` infers a `float`
or a two-, three-, or four-component float vector from its default value.
Materials can override those defaults through `Material.set_param()`.

.. code-block:: python

   shader = pyscene.ShaderGraph()
   tint = shader.param("tint", (0.8, 0.55, 0.3))
   roughness = shader.param("roughness", 0.45)
   shader.fragment(shader.pbr(tint, roughness=roughness))

   program = shader.compile()
   technique = scene.add_technique(program, name="Tinted surface")
   material = technique.create_material().set_param("roughness", 0.3)
   model = scene.add_apply().set(material).then(mesh)

The default vertex output uses the mesh's `position` stream. `pbr()` uses
the `normal` stream by default, and `texture()` uses `texcoord`. Use
`texture("albedo")` to declare and sample a slot, then bind an image with
`material.bind_texture("albedo", filename)`. Normal and bump maps also use
the mesh's `tangent` stream by default. Supply matching vertex streams or
provide graph values for those inputs explicitly. Set material parameters
and bind textures before building the render graph.

Fragment materials
~~~~~~~~~~~~~~~~~~

Metallic-roughness PBR is built from ordinary ShaderGraph expressions.
Use ``modifiers`` to customise it. Each callable runs once during graph
construction and receives a ``PbrBuilder``. Its inputs and outputs are
shader values. Textures, procedural expressions and material parameters
can drive the same modifier.

.. code-block:: python

   g = pyscene.ShaderGraph()
   n = g.normalize(g.attribute("normal"))
   uv = g.attribute("texcoord")
   warp = g.uv_tangent(n, uv)

   def edge(p):
       p.add_emission((1 - p.nv)**4 * (.14, .23, .48))

   g.fragment(g.pbr(g.texture("cloth", uv), normal=n, metallic=0, roughness=.58,
                    modifiers=[g.anisotropy(.72, tangent=warp),
                               g.sheen(color=(.9, .73, .54), weight=g.param("nap", .5)),
                               edge]))
   program = g.compile()
   material = scene.add_technique(program).create_material()
   material.bind_texture("cloth", "cloth.png")

``anisotropy`` changes the base GGX distribution, visibility and environment
reflection. The axis defaults to world X. Pass a mesh tangent or derive
one along increasing U, as above. Rotation is in radians. Apply it once
before adding layers. Each ``sheen`` or ``clearcoat`` wraps the previous
response, so the last layer is outermost. Sheen uses Charlie with
Ashikhmin visibility and approximate directional albedo. Environment
lighting uses diffuse irradiance for sheen and a bent reflection direction
for anisotropic specular.

A modifier may replace ``p.diffuse`` or ``p.specular`` with a direct BRDF.
The graph applies radiance, shadow visibility and the incident cosine once.
``p.indirect_diffuse``, ``p.indirect_specular`` and ``p.emission`` hold RGB
radiance evaluated outside the loop. ``p.replace_specular(direct, indirect)``
sets both base specular terms. ``p.layer(reflection, attenuation, environment,
environment_attenuation)`` multiplies the previous direct and indirect
responses by the corresponding RGB attenuation and adds the new terms.
``p.nv``, ``p.nh`` and ``p.vh`` are clamped dot products of the unit
normal, view and half vectors. ``p.light.cosine`` is the incident cosine.
Keep light-dependent expressions inside direct terms.

``g.transmission(weight=1)`` replaces dielectric diffuse reflection with
light from the refracted environment direction. Set ``ior`` on ``pbr``.
``g.absorption(color, distance, path_length)`` multiplies transmitted light
by the specified linear colour raised to ``path_length / distance``. Use
the same units for both lengths. This single-interface approximation
leaves alpha and depth coverage unchanged. It does not trace a second
surface or capture the opaque scene. Without an environment, supply the
incident light explicitly. For example, sample a completed earlier pass
using a projected offset in world space.

.. code-block:: python

   n = g.normalize(g.attribute("normal"))
   ray = g.refract(-g.view_direction(), n, 1 / 1.52)
   uv = g.screen_uv(g.world_position() + .04 * ray)
   background = g.texture("opaque", uv)
   glass = g.pbr(normal=n, metallic=0, roughness=.08, ior=1.52,
                 modifiers=[g.transmission(incident=background),
                            g.absorption((.25, .92, .75), distance=.1, path_length=.04)])

Bind a scene-linear image with matching camera matrices to ``opaque``.
For a custom transmission model, ``p.transmit(weight, radiance)`` accepts
the already weighted optical response before applying the diffuse
replacement fraction. ``p.attenuate(filter)`` applies an RGB filter.

Custom lighting
^^^^^^^^^^^^^^^

Use ``sum_lights`` on its own for a complete custom shader. Its callback
builds an RGB expression per light. Positions and directions use world
space. Light radiance includes colour, intensity, distance and cone
attenuation. The sample exposes shadow visibility separately. The loop
skips lights behind the normal and uses the default sun only when both
scene lights and the HDR environment are absent.

.. code-block:: python

   g = pyscene.ShaderGraph()
   n = g.normalize(g.attribute("normal"))
   base = g.param("tint", (.93, .32, .086))

   def illuminate(light):
       return g.lambert(base) * light.radiance * light.visibility * light.cosine

   color = g.sum_lights(illuminate, normal=n) + g.irradiance(n) * base
   g.fragment(g.rgba(*g.split(color)))

Only expressions depending on a light execute inside its loop. Sample
textures with light-independent UVs. A light sample cannot escape its
own sum or be combined with a sample from another loop.

* Diffuse functions include ``lambert``, ``burley`` and ``oren_nayar``.
* Microfacet functions include ``ggx``, ``smith_ggx``, ``anisotropic_ggx``,
  ``anisotropic_smith``, ``gtr1``, ``charlie`` and ``ashikhmin``. GGX takes
  positive squared roughness. Charlie takes perceptual roughness.
* Optics include ``schlick``, ``dielectric``, ``conductor``, ``refract`` and
  ``beer_lambert``. Use ``half_vector`` and ``tangent`` for direction inputs.
* ``irradiance``, ``radiance``, ``brdf_lookup`` and ``environment_specular``
  sample the scene environment or return zero without one.
  ``ambient_visibility`` provides the screen-space diffuse visibility factor.

Inspect the expanded graph with ``program.dot_graph()``. The default
opaque PBR path remains eligible for deferred lighting. Customised
materials use the forward pass in a deferred scene. Run
``python samples/fragment_materials.py`` for six examples or add
``--output gallery.ppm --validation`` to render without a window.

Translucent surfaces
~~~~~~~~~~~~~~~~~~~~

`fragment(color, coverage="blended")` blends the surface over what is behind
it by the color's alpha. With `coverage="clip"`, fragments with alpha at or
below `alpha_cutoff` are discarded instead, and with `"dithered"` they are
discarded in a pattern as dense as alpha. A render graph draws blended
techniques after every solid draw, in a translucent subpass that it adds after
the scene subpass. They composite over everything solid, whatever order the
drawables draw in. Hotfish sorts blended meshes across drawables in that
subpass, from back to front by the camera depth of the centers of their
bounds. It records the queued draws before ending the current render pass.
Binding a Direct pipeline in that subpass records its queued draws first.
Blended draws test depth without writing it. The Blender loader draws
materials with Blender's Blended render method this way.

A graph created with a `Subpass` adds its translucent subpass after that one,
which must be the last subpass of its pass. Otherwise, pass a later subpass:
`builder.create(resources, subpass, translucent)`. A graph without blended
techniques adds no translucent subpass. `CanvasRenderer(document, graph)`
layers the canvas after the graph's last subpass, which is its view subpass if
it has a view transform.

Textures from other render passes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A texture can sample a GPU image, such as the target of another render pass,
rather than an image file. `scene.add_texture(image)` and
`material.bind_texture(slot, image)` create such a texture. Setting
`texture.image` redirects an existing texture, such as a placeholder image
imported from Blender. Imported materials and image textures keep their
Blender names, so a program can find them in `scene.all`:

.. code-block:: python

   display = resources.allocate_image(512, 256)
   display_pass = resources.add_render_pass(display)
   # Attach the pipelines that draw the display to display_pass.add_subpass().

   bridge = scene.load_blender("bridge.blend")
   for node in scene.all:
       if isinstance(node, pyscene.Texture) and node.name == "RT | navigation.01":
           node.image = display
   graph, model = scene.create_drawables(window, [bridge])

   with direct.DrawScope(window) as frame:
       ...  # Draw the display with its pipelines first.
       model.draw(frame)

Set the image before creating the render graph, which reads it once. In each
frame, record the other pass before the graph's draws, so the scene samples
what that pass drew in the same frame. A pass cannot sample its own target.
The scene keeps the image alive. Rows run from the top of the image, as in an
image file. Scenes sample an `ImageFormat.RGBA32` image's values as stored. To
store sRGB-encoded colors, as image files do, allocate the image with
`ImageFormat.RGBA32_SRGB`.

`Scene.add_technique()` also accepts a graph directly. Use
`program.glsl(stage)`, `program.spirv(stage)`, or `program.shader(stage)`
with `direct.ShaderType.VERTEX` or `direct.ShaderType.FRAGMENT` to inspect or
reuse a stage. `program.dot_graph()` returns Graphviz DOT. The
`barycentric()` node requires fragment shader barycentrics on the device.

Ray tracing in fragment shaders
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a built ray scene from :doc:`direct` for closest-hit and visibility
queries. The ray scene is explicit, so the rasterized geometry and the
objects seen by rays can differ. All queries in one graph share a ray
scene on the rendering device.

.. code-block:: python

   rays = device.ray_scene()
   rays.add_instance(direct.RayGeometry.sphere((0, 0, 0), 1), material=3)
   rays.build()

   g = pyscene.ShaderGraph()
   ray = g.ray(g.camera_position(), g.camera_ray())
   hit = g.trace(rays, ray, t_min=.001, t_max=100.)
   light = g.constant((2, -3, 4))
   visible = g.visible(rays, hit.position, light)
   diffuse = g.max(0, g.dot(hit.normal, g.normalize(light - hit.position)))
   value = hit.hit * (.15 + .85 * visible * diffuse)
   g.fragment(g.rgba(value, value, value))

`trace()` normalizes the direction. Its distance bounds, hit position and
geometric normal use world space. The result exposes `hit`, `distance`,
`position`, `normal`, `shading_normal`, `front_facing`, `barycentric`,
`instance`, `primitive` and `material` as shader values. Triangle barycentrics
follow vertex order. Use `normal` for ray offsets and `shading_normal` for
lighting. The latter interpolates the mesh's `normal` vertex attribute
and applies the inverse transpose of the instance transform. It falls
back to the geometric normal for meshes without normals and procedural
primitives.
Flags are floats (0 or 1). A miss gives zero vectors and flags, IDs of -1
and a distance of `t_max`.

`visible()` returns 1 for an unobstructed segment. It skips `epsilon` at
both ends, defaulting to 0.0001 world units. Both methods accept an 8-bit
`mask` and include instances with any matching bit. For a reflection,
trace a second ray from `hit.position` with direction
`g.reflect(ray.direction, hit.normal)`. See `samples/ray_query.py` for a
complete example with a reflected view and shadows.

Tensor fields and structured control flow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`ShaderGraph.field(tensor, bounds)` reads a float32 tensor directly from its
GPU buffer. Use shape `(z, y, x)` for a scalar or `(z, y, x, channels)` for
one to four channels. The two corners of `bounds` and the sample positions
are in x, y, z order. The corners identify the centers of the first and
last voxels. Sampling clamps to the bounds, interpolates eight neighbors
and respects the offsets and strides of a `TensorView`. A four-channel
field can store a density gradient in `xyz` and density in `w`.

A material can integrate a column of density along a camera ray. Here
`density` is a scalar field covering the unit cube centered at the origin
and the shaded mesh gives the starting surface.

.. code-block:: python

   g = pyscene.ShaderGraph()
   field = g.field(density, ((-.5, -.5, -.5), (.5, .5, .5)))
   direction = g.camera_ray()
   ds = 1 / 128

   def advance(state):
       p, mass = state
       return p + ds * direction, mass + ds * field.sample(p)

   def inside(state):
       p = g.abs(state[0])
       return g.max(g.max(p.x, p.y), p.z) <= .5

   _, mass = g.iterate((g.world_position(), 0.), advance, inside, max_iterations=224)
   transmission = g.exp(-mass)
   g.fragment(g.rgba(transmission, transmission, transmission))

`iterate(initial, body, condition=None, *, max_iterations)` emits a GPU
loop. Python calls each callback once to construct the subgraph. The GPU
tests the condition before each iteration and stops at the limit even if
the condition stays true. The state can be a single value or a tuple.
Return the same types from the body. All state updates take effect together.

Use `g.branch(test, yes, no)` with two zero-argument callbacks to run only
the selected branch. Use `g.select(test, a, b)` when both inputs are safe
to evaluate. Shader conditions use comparisons, `&`, `|` and `~`.
Return local values from a branch or loop to use them outside its scope.
`g.subgraph(body)` passes a `ShaderKernel` to the callback and returns
its scalar float or vector results to the surrounding material graph.

`refract(direction, normal, eta)` takes a unit incident direction, a unit
normal facing the incident medium and the ratio of incident to transmitted
indices of refraction. It returns zero for total internal reflection.
`fresnel(cos_theta, ior_from, ior_to)` uses Schlick's approximation.
Use `reflect()` for the reflected direction. Inline ray queries work inside
these subgraphs, including on the software traversal path.

Compute and full-screen shaders
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`ShaderGraph.compute(domain, local_size=64)` creates a standalone
`ShaderKernel`. Give the invocation count and workgroup size in x, y, z
order. Omitted dimensions default to one. The compiler rounds up the
workgroup counts and skips excess threads. `x`, `y` and `z` are signed
integer invocation indices. This example makes a histogram of densities.

.. code-block:: python

   import hotfish
   from hotfish import pyscene, tensor

   bins = tensor.Tensor(device, (64,), dtype=hotfish.uint32, host_visible=True)
   sequence = tensor.Sequence()
   clear = pyscene.ShaderGraph.compute(64)
   clear.storage(bins, "write")[clear.x] = 0
   clear.compile(device).append(sequence)

   g = pyscene.ShaderGraph.compute(particle_count)
   rho = g.storage(particle_density)
   histogram = g.storage(bins, "update")
   i = g.int(g.clamp(63 * rho[g.x], 0, 63))
   histogram.atomic_add(i, 1)
   g.compile(device).append(sequence)
   sequence.run(device)

`storage()` uses flat, zero-based indices into a contiguous float32, int32
or uint32 tensor or view. Use `"read"` (default), `"write"` or `"update"`
for read/write access. Keep indices inside the view. Integer additions
with `atomic_add()` require update access. Use `with g.when(test):` to
guard writes, and `g.for_range(first, stop, body)` for an integer loop
with an exclusive upper bound.

`ShaderGraph.fullscreen()` exposes `pixel` at fragment centers. Set
`fragment()` to a four-component color and call `compile(window)`, or
`compile(device, render_pass)` for an offscreen target. Use `draw(frame)`
on the result. A compute program can instead `run(device)` or
`append(sequence)`. Both entry points accept packed bytes as the second
argument of these calls for push constants. Declare the floats in order
with `g.uniform(width)`, with width between one and four.

See `samples/sph_bowl.py` for particle splatting, field reconstruction
and a shared optical transport loop used for caustics, interactive rendering
and headless image capture. The sample compiles each pass once and records
the compute sequence after the particle simulation in the same frame.
With `--duck` the sample builds a ray scene in body coordinates once.
Both the camera and caustic passes read the current orientation and
origin from the physics tensor and transform each ray segment into
that frame. The GPU can move the duck without rebuilding the ray scene.

Procedural math and coordinates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`floor()`, `fract()`, `mod()`, `clamp()`, `step()`, and `smoothstep()` work
componentwise on floats and vectors. Scalar arguments broadcast across vector
components. `fwidth()` measures screen-space variation in fragment shaders.
`normalize()` and `reflect()` take vectors, and `cross()` takes two 3-vectors.

`object_position()` reads the original mesh position in either shader stage.
`world_position()` and `view_position()` read the shaded surface in the
fragment stage, including any displacement from `vertex_position()`.
`transform_point()`, `transform_direction()`, and `transform_normal()` work
in either stage. They take `ShaderSpace.OBJECT`, `ShaderSpace.WORLD`, or
`ShaderSpace.VIEW` for their `source` and `target` arguments. The default is
object to world. Point transforms include translation. Direction transforms
use the linear matrix. Normal transforms use its inverse transpose. Use
`attribute("normal", raw=True)` to get an object-space normal for an explicit
transform. Built-in spatial attributes otherwise convert to world space when
interpolated into the fragment shader.

This world-space checker uses the screen-space footprint to soften tile edges
and works on meshes with positions and normals.

.. code-block:: python

   shader = pyscene.ShaderGraph()
   world = shader.world_position()
   xy = shader.vec2(world[0], world[1]) * 4
   cell = shader.floor(xy)
   parity = shader.mod(cell[0] + cell[1], 2)
   fraction = shader.fract(xy)
   edge = shader.min(fraction, 1 - fraction)
   width = shader.max(shader.fwidth(xy), 0.0001)
   coverage = shader.smoothstep(0, width, edge)
   checker = 0.5 + (parity - 0.5) * coverage[0] * coverage[1]
   color = shader.mix((0.12, 0.18, 0.23), (0.8, 0.65, 0.35), checker)
   shader.fragment(shader.pbr(color, roughness=0.5))
   material = scene.add_technique(shader, name="World checker").create_material()

Procedural textures
~~~~~~~~~~~~~~~~~~~

`noise()`, `wave()`, `color_ramp()`, and `map_range()` evaluate as Blender's
Noise Texture, Wave Texture, Color Ramp, and Map Range nodes do, so materials
built from those nodes look the same in both. The Blender loader uses them.
`noise()` is fractal Perlin noise, Blender's 3D fBM mode. It returns a factor
and a color of three decorrelated noise values. `wave()` returns a factor for
bands or rings. Both take a 3-vector of coordinates and default to the mesh
position. `color_ramp()` takes `(position, color)` stops with RGB or RGBA
colors, and returns the color and its alpha. `map_range()` remaps a value
linearly, in steps, or along a smoothstep or smootherstep curve.

This veined stone takes its colors from wave bands, and its roughness from
noise:

.. code-block:: python

   shader = pyscene.ShaderGraph()
   veins = shader.wave(scale=0.65, distortion=13, detail=5, detail_scale=2.2,
                       direction="diagonal")
   color, _ = shader.color_ramp(veins, [(0, (0.02, 0.02, 0.02)),
                                        (0.4, (0.06, 0.06, 0.06)),
                                        (1, (0.8, 0.8, 0.78))])
   grain, _ = shader.noise(scale=3, detail=2)
   roughness = shader.map_range(grain, to_min=0.2, to_max=0.4)
   shader.fragment(shader.pbr(color, roughness=roughness))

`pbr()` also takes an `emission` color, which it adds to the lit surface.

.. _cloth tutorial: ../tutorial/#cloth

.. automodule:: hotfish.pyscene
