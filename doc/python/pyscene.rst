.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Scene graphs
============

Load an OBJ, glTF, or Blender file into a `Scene`. To build a model from
Python data, use `Scene.add_triangle_mesh()` with an XYZ position per vertex
and a triple of zero-based vertex indices per triangle. Supply normals for
lighting and UV coordinates when the material uses a texture.

`add_apply()` associates a transform or material with the node it draws.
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

.. _cloth tutorial: ../tutorial/#cloth

.. automodule:: hotfish.pyscene
