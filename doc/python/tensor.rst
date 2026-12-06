.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Vulkan tensors
==============

A `Tensor` owns a GPU allocation and its array layout. A `TensorView`
describes the shape, type, and byte offset of data already in a buffer.

Use `input()` and `parameter()` to define a calculation, then `compile()`
to turn it into a reusable program. `run()` completes the work before the
caller continues. `submit()` returns a `ComputeSubmission` with `ready()`
and `wait()` methods. Wait before accessing its results on the host. Later
GPU work on the same device uses the declared buffer accesses to resolve
dependencies automatically. `record()` closes the active render pass and
records compute inside the frame. A `Sequence` runs multiple programs in order.

Use `copy_from_image(frame, image, destination)` to copy a 2D `RGBA_FLOAT32`
target rendered earlier in the same graphics frame into a packed float32
`TensorView` of shape `(height, width, 4)`. Pixels are in RGBA order and rows
start at the top. The copy ends the active render pass and keeps the pixels
on the GPU. A tensor program can consume the result later in the same frame.

Use `external_access()` when a DLPack consumer needs access to a shared
allocation. Keep the consumer’s work inside the access scope and return
access before scheduling Vulkan work that uses the allocation. Start with the
`Tensor lesson`_ for a small example or `PyTorch sharing`_ for CUDA interchange.

Pass `stream=stream.cuda_stream` to `external_access()` to queue both handoffs
on a single CUDA stream. Import the DLPack view and enqueue all uses of the
allocation on that same stream while the scope is active. Subsequent Vulkan
work waits on the CUDA handoff through an external semaphore.

.. _Tensor lesson: ../tutorial/#tensor
.. _PyTorch sharing: ../tutorial/#torch

.. automodule:: hotfish.tensor
