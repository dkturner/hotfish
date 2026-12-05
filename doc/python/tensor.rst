.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Vulkan tensors
==============

A `Tensor` owns a GPU allocation and its array layout. A `TensorView`
describes the shape, type, and byte offset of data already in a buffer.

Use `input()` and `parameter()` to define a calculation, then `compile()`
to turn it into a reusable program. `run()` completes the work before the
caller continues. `record()` schedules the work inside a frame so later
draws can read its results. A `Sequence` runs multiple programs in order.

Use `external_access()` when a DLPack consumer needs access to a shared
allocation. Keep the consumer’s work inside the access scope and return
access before scheduling Vulkan work that uses the allocation. Start with the
`Tensor lesson`_ for a small example or `PyTorch sharing`_ for CUDA interchange.

.. _Tensor lesson: ../tutorial/#tensor
.. _PyTorch sharing: ../tutorial/#torch

.. automodule:: hotfish.tensor
