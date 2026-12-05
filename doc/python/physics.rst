.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Physics tensors
===============

`physics.Tensor` wraps the tensor data used by Hotfish’s physics library.
Use `zeros()` to allocate a tensor, `from_dlpack()` to import an array, and
`__dlpack__()` to export it to another framework.

For symbolic expressions compiled into Vulkan compute programs, see
:doc:`tensor`. The `cloth tutorial`_ builds a simulation with that API and
sends the resulting vertex data directly to the renderer.

.. _cloth tutorial: ../tutorial/#cloth

.. automodule:: hotfish.physics
