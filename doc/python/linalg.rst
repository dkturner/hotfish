.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Linear algebra
==============

Vectors store coordinates or directions. A four-component vector can
represent a point with `w = 1` or a direction with `w = 0`. Multiplying by
a translation moves a point and leaves a direction pointing the same way.

`Mat4f` is indexed by column and then row. The first three columns encode
the transformed axes and the fourth encodes the translation for an affine
transform. Quaternions use `x, y, z, w` order. Rotation angles are in radians.
The `independent motion lesson`_ shows how to use these conventions to rotate
and position two copies of the same model.

.. _independent motion lesson: ../tutorial/#scene-motion

.. automodule:: hotfish.linalg
