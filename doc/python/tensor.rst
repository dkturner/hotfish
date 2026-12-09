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

Automatic differentiation
-------------------------

`grad(loss, wrt)` returns a symbolic gradient of a scalar loss.
`vjp(outputs, wrt, cotangents)` computes a vector–Jacobian product for one
or more outputs. Give each output a cotangent with exactly the same shape.
The results follow the order of the float32 inputs and scalar parameters in
`wrt`. Compile these gradients with `compile()` and run or record them like
any other tensor expressions.

.. code-block:: python

   x = tensor.input("x", (3,))
   loss = tensor.sum(x * x, 0)
   program = tensor.compile(device, [x], [loss, tensor.grad(loss, x)])

Arithmetic, broadcasting, indexing, axis insertion, reductions, gathers,
and scatter-sums propagate gradients. An unused input receives zero. Integer
indices are discrete. At a tie, `maximum()` sends the gradient to its first
argument. A norm of a zero vector has a zero gradient.

PyTorch and TensorFlow
~~~~~~~~~~~~~~~~~~~~~~

`as_torch()` and `as_tensorflow()` compile the same forward and backward
expressions into callables for PyTorch autograd and TensorFlow `GradientTape`.
Inputs have the declared shapes and types. Pass a scalar parameter as a
float32 scalar tensor. A callable returns one tensor for a single output and
a tuple for multiple outputs. Vulkan does the computation and the bridge
copies values through host-visible storage. Both adapters expose first-order
gradients. TensorFlow supports eager execution and process-local `tf.function`
execution with its Python runtime.

.. code-block:: python

   import torch

   fn = tensor.as_torch(device, [x], [loss])
   value = torch.tensor([1., 2., 3.], requires_grad=True)
   fn(value).backward()

.. code-block:: python

   import tensorflow as tf

   fn = tensor.as_tensorflow(device, [x], [loss])
   value = tf.Variable([1., 2., 3.])
   with tf.GradientTape() as tape:
       result = fn(value)
   gradient = tape.gradient(result, value)

Sharing GPU data
----------------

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
