.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Scene graphs
============

Load an OBJ, glTF, or Blender file into a `Scene`. To build a model from
Python data, use `Scene.addTriangleMesh()` with an XYZ position per vertex
and a triple of zero-based vertex indices per triangle. Supply normals for
lighting and UV coordinates when the material uses a texture.

`addApply()` associates a transform or material with the node it draws.
`createDrawables()` produces a render graph and one drawable for each input
node. To supply a GPU-computed position or normal buffer, use a builder and
call `bindVertexBuffer()` before `create()`.

For an imported skeletal model, `graph.rig()` exposes joint names, poses,
parent indices, and parent transforms. `OrbitControl` uses middle mouse
dragging to orbit the camera and scrolling to zoom. Call its `update()` after
polling input. The `cloth tutorial`_ uses these APIs together.

.. _cloth tutorial: ../tutorial/#cloth

.. automodule:: hotfish.pyscene
