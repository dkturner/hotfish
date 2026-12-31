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

Recording the same bound multi-dispatch sequence repeatedly with the
same repetition count in a frame reuses its prepared Vulkan descriptors.
Inputs are read on each execution. Appending a stage creates a new plan
and leaves earlier recordings intact. Each frame owns its descriptor sets.

Elements are uint8, int32, uint32, float16, bfloat16, or float32. Use
`cast()` to combine operands of different integer types or to mix
integers and floats. Besides arithmetic, programs support `exp()`,
`log()`, `sin()`, `cos()`, `tanh()`, `abs()`, `pow()`, `where()`, and
comparisons; `sum()`, `mean()`, `amax()`, `amin()`, and `norm()` reductions;
`reshape()`, `permute()`, and `transpose()`; and `matmul()` and `einsum()`
contractions.

The compiler can split a reduction along a long, statically known axis into
parallel blocks. Other axes can have named extents. Floating-point sums,
means and norms can round differently from a sequential accumulation.

For padded rows, `tensor.sum(values, axis=1, lengths=counts)` sums only
the first `counts[i]` entries of each row. With values of shape
`(N, K, 3)`, supply uint32 counts of shape `(N,)` to get an `(N, 3)`
result. Empty rows give zero, counts above `K` use the whole row, and
padding receives zero gradient. In general the reduction axis must have
a static size and the lengths must match all axes preceding it.

`Tensor.concat(parts, axis=0)` joins along an existing axis. With owned
tensors on one device it returns a fresh packed tensor, inheriting the
first input's buffer usage. With expressions it builds a differentiable
operation that can be compiled and recorded in a frame. The module-level
`tensor.concat` has the same behavior. Parts must agree in rank, dtype,
and all extents outside the joined axis. Negative axes count from the end.

.. code-block:: python

   position = tensor.input("position", ("batch", 3))
   velocity = tensor.input("velocity", ("batch", 3))
   observation = tensor.concat([position, velocity], axis=-1)  # (batch, 6)

When joining multiple expressions, the joined axis must have a known width
in each part. Other axes can use named extents.

A string in a shape names an extent that is read from the bound views on
each run, so `input("points", ("n", 3))` accepts any number of rows. Every
extent with the same name must agree within one run.

.. code-block:: python

   points = tensor.input("points", ("n", 3))
   program = tensor.compile(device, [points], [tensor.mean(points, axis=0)])

Byte and reduced-precision tensors
----------------------------------

Each `uint8` element occupies one byte. Byte arithmetic and sums wrap
modulo 256. Casting from a floating type to `uint8` truncates toward zero,
clamps to the range 0–255, and maps NaN to zero. Casting from another
integer type keeps the low eight bits. Cast pixels to float32 before
normalizing or computing an average.

.. code-block:: python

   import hotfish
   from hotfish import tensor

   pixels = tensor.input("pixels", (240, 320, 3), dtype=hotfish.uint8)
   rgb = tensor.cast(pixels, hotfish.float32) / 255.0
   preprocess = tensor.compile(device, [pixels], [rgb])

Float16 and bfloat16 each occupy two bytes. Calculations use float32.
Bfloat16 rounds to nearest with ties to even when stored or cast from
another type. Mixing bfloat16 with another floating-point tensor dtype
produces float32. Narrow buffers require Vulkan 8-bit or 16-bit storage
buffer access for their respective widths.

Deferred tensor streams
-----------------------

A `StreamGraph` connects GPU producers and consumers through bounded FIFO
streams. `write()` publishes one chunk and `read()` consumes the next one.
Both calls record work. A chunk is an ordinary tensor expression in subsequent
calculations, so several consumers can use the same read.

.. code-block:: python

   # positions and velocities are existing (64, 3) tensors on device.
   predicted = tensor.Tensor(device, (64, 3))
   speeds_squared = tensor.Tensor(device, (64,))
   graph = tensor.StreamGraph(device)
   observations = graph.stream((64, 3), slots=2)
   observations.write(graph.input(velocities))
   batch = observations.read()
   graph.output(graph.input(positions) + 0.01 * batch, predicted)
   graph.output(tensor.sum(batch * batch, axis=1), speeds_squared)
   sequence = graph.compile()
   submission = sequence.submit(device)

The chunk shape is fixed. For a partially filled chunk, pass `count=` to
`write()`. The count can be a Python integer or a scalar uint32 tensor
expression computed by earlier GPU work. `batch.count` gives the number of
valid leading rows, capped at the first extent. Expressions using `batch` see
the full shape, so consumers processing partial chunks should use the count to
select valid rows. Forwarding a chunk with `other_stream.write(batch)`
preserves its count. Writing a plain expression defaults to every row.

`slots` limits the number of chunks a stream can hold at once. Compilation
orders each write before its readers and holds the slot through the last use
of either the payload or the count. It can schedule a consumer ahead of a
later write to free a slot. If an operation needs two generations of a
one-slot stream simultaneously, compilation reports the dependency cycle.
Increasing the slot count allows those chunks to coexist.

Compile a window with one read for each write. The resulting `Sequence` can
be submitted, recorded in a frame, repeated, or appended as a conditional
body. Every replay starts with the first chunk of that window and reads the
current contents of its external inputs. Writes to overlapping external
buffers retain their ordering relative to other uses. The GPU handles the
buffer dependencies once the window has been submitted.

State and ordered stages
------------------------

`graph.state(storage)` binds a persistent tensor. Its `value` reads the buffer
when the consuming operation runs. Capture a value with `snapshot()` to keep
it across writes. An update that reads its own destination uses temporary
storage. For example, this graph advances positions and measures displacement.

.. code-block:: python

   graph = tensor.StreamGraph(device)
   x = graph.state(positions)
   start = x.snapshot()
   with graph.repeat(3) as step:
       current = step.state(positions)
       current.update(current.value + 0.01 * step.input(velocities))
   displacement = tensor.Tensor(device, positions.view.shape)
   graph.output(x.value - start, displacement)
   graph.compile().run(device)

The loop builds its body once. Bind inputs on the body graph. A bound
`Sequence` can also be inserted with `graph.stage(sequence, repetitions=3)`.
The graph takes a copy of the commands. Earlier operations finish before
the stage and later operations see its writes. FIFO capacity must permit
that ordering. Keep frame-local buffers out of replayable stages.

`graph.colored(state, coloring, update)` calls `update(values, row_ids)` at
construction for each disjoint group of a `tensor.Coloring(groups, size)`.
Return replacement rows in group order. A group reads the results from
earlier colors and updates all of its own rows simultaneously.

`graph.sample_sdf(sampler, points)` takes a `SignedDistanceSampler` and
float32 points of shape `(N, 3)`. It produces distance and gradient rows
of shape `(N, 4)`. The sampler has no backward rule.

`scatter_min` and `scatter_max` take the same indices, values and row count
as `scatter_sum`. Empty floating-point bins contain positive or negative
infinity respectively. Integer bins use the corresponding type limits.
The reverse pass divides a tied extremum's cotangent equally among winners.

Conditional and iterative sequences
-----------------------------------

`Sequence.append_if(condition, body)` runs a copy of another sequence when
the first element of `condition` is nonzero. `Sequence.append_while(condition,
body, max_iterations)` repeats it while the condition holds, testing before
each pass. The GPU reads the condition when the step is reached, so earlier
steps and the body can rewrite it, for example with `greater(error, tolerance)`.
Each pass up to `max_iterations` is recorded, and passes after the condition
clears cost a few empty dispatches.

Automatic differentiation
-------------------------

`grad(loss, wrt)` returns a symbolic gradient of a scalar loss.
`vjp(outputs, wrt, cotangents)` computes a vector–Jacobian product for one
or more outputs. Give each output a cotangent with exactly the same shape.
The results follow the order of the floating-point inputs and scalar
parameters in `wrt`, and have their dtypes. Compile these gradients with `compile()` and run or record them like
any other tensor expressions.

.. code-block:: python

   x = tensor.input("x", (3,))
   loss = tensor.sum(x * x, 0)
   program = tensor.compile(device, [x], [loss, tensor.grad(loss, x)])

Arithmetic, elementwise functions, broadcasting, indexing, axis insertion,
reshapes, reductions, contractions, gathers, and scatter-sums propagate
gradients. An unused input receives zero. Integer values, indices, and
comparison masks are discrete. At a tie, `maximum()` and `minimum()` send the
gradient to their first argument, and `amax()` and `amin()` share it equally.
`where()` sends it only to the chosen value. A norm of a zero vector has a
zero gradient.

PyTorch and TensorFlow
~~~~~~~~~~~~~~~~~~~~~~

`as_torch()` and `as_tensorflow()` compile the same forward and backward
expressions into callables for PyTorch autograd and TensorFlow `GradientTape`.
Inputs have the declared shapes and types. A named extent accepts any size,
and TensorFlow sees it as `None`. Floating tensors of type float16,
bfloat16, or float32 participate in differentiation. Integer tensor inputs
and results can be passed through the same callable. Pass a scalar parameter
as a float32 scalar tensor. The callable returns a tensor for a single output
and a tuple for multiple outputs. Vulkan does the computation. The default bridge
copies through host-visible storage. Both adapters expose first-order gradients.
TensorFlow supports eager execution and process-local `tf.function` execution.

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

Differentiating a StreamGraph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use `compile_vjp` for a sequence of ordered writes and fixed-trip loops. It
returns a normal `Sequence`. Each execution computes the forward result and
one reverse pass. The caller supplies four lists of tensors or packed views.
The cotangents correspond to the final outputs. The gradient destinations
correspond to the initial values of the inputs named in `wrt`.

.. code-block:: python

   from array import array
   from hotfish import tensor

   def scalar(value):
       x = tensor.Tensor(device, (), host_visible=True)
       x.view.buffer.set_data(0, array("f", [value]))
       return x

   x, gain = scalar(2), scalar(3)
   seed, dx, dg = scalar(1), scalar(0), scalar(0)
   graph = tensor.StreamGraph(device)
   with graph.repeat(4) as step:
       step.output(step.input(x) * step.input(gain), x)

   evaluate = graph.compile_vjp([x], [x, gain], [seed], [dx, dg],
                                checkpoint_interval=2)
   evaluate.run(device)
   # x = 162, dx = 81, dg = 216

A seed of one gives the gradient of a scalar output. A vector seed computes
the gradient of the dot product with that output. Several outputs sum their
contributions. The reverse pass preserves the final forward state. Reset
the initial state before evaluating a second time at the same point.

By default, the sequence saves the values it overwrites. With a positive
`checkpoint_interval`, it saves the inputs needed at block boundaries and
replays each block during the reverse pass. The interval counts operations
after expanding loops. Smaller intervals save more boundaries, larger ones
use more temporary storage during replay. Replay assumes deterministic
stages unless `replay=False` is specified on the stage.

Custom backward rules
^^^^^^^^^^^^^^^^^^^^^

A bound compute sequence can supply a vector–Jacobian product (VJP).
For example, suppose a kernel squares the entries of `x` in place.

.. code-block:: python

   def square_vjp(back, before, after, seeds):
       return [2 * back.input(before[0]) * back.input(seeds[0])]

   graph.stage(square_sequence, inputs=[x], outputs=[x], vjp=square_vjp)

List all external reads in `inputs` and writes in `outputs`, including
both for an in-place update. The compiler calls the rule once to build a
reverse graph. The three tuples contain input views before the operation,
output views afterwards and incoming cotangent views. A rule may append
custom GPU dispatches to `back`. Return one tensor expression per input.
Discrete inputs receive `None` and discrete output seeds are `None`.
Treat all supplied views as read-only. A reusable kernel can build a
`tensor.DifferentiableStage(inputs, outputs, vjp)` and append dispatches
to it just like a `Sequence`.

Stream VJPs support packed float32 state and discrete auxiliary tensors.
Use separate gradient destinations and seeds that the graph leaves intact.
Exact aliases share an adjoint. Partial overlaps, FIFO streams, and bound
sequences without a rule are rejected during gradient compilation.
`repeat` retains the body's derivative information. Compiling a graph
separately and inserting the resulting opaque sequence requires a rule.

Implicit gradients
^^^^^^^^^^^^^^^^^^

For a converged iteration `x = F(x, p)`, `graph.fixed_point` differentiates
the equilibrium. Declare the state tensors, all other floating-point inputs,
and the forward and backward iteration counts.

.. code-block:: python

   with graph.fixed_point([x], [p], iterations=32, adjoint_iterations=24) as step:
       step.output(.5 * step.input(x) + step.input(p), x)

The backward pass evaluates the one-step VJP at the final state and iterates
:math:`\lambda \leftarrow g + (\partial F/\partial x)^T \lambda`. It returns
:math:`(\partial F/\partial p)^T \lambda` and zero for the initial guess.
The forward body must write only the declared state. Use this for a locally
contractive map with a unique, stable solution. Both iterations must converge
for accurate equilibrium gradients. The caller selects the counts and checks
convergence. Use `repeat` for the derivative of a finite number of steps,
including transient simulations and unconverged solves.

Checkpointed rollouts
---------------------

`compile_rollout()` compiles one functional step into a reusable rollout.
State, actions, and parameters are float32 tensor declarations with fixed
extents. Enable a
batch dimension in the step expressions to simulate independent environments.
The action sequence adds a leading time axis to the declared action shape.
Each optional observation expression evaluates inside the step and returns
a trajectory with leading time. The callable returns `(final_state, observations)`
with each part a tuple. A rollout accepts one or more timesteps.

.. code-block:: python

   state = tensor.input("state", (8, 3))
   action = tensor.input("action", (8, 3))
   gain = tensor.input("gain", ())
   next_state = state + gain * action
   program = tensor.compile_rollout(
       device, (state,), action, (next_state,), parameters=(gain,),
       observations=(next_state,),
   )
   rollout = program.as_torch()
   final_state, (trajectory,) = rollout((initial_state,), actions, (gain_value,))
   trajectory.square().mean().backward()

The same program can be used with `program.as_tensorflow()`. Reverse mode
propagates cotangents from the final state and any observations into the
initial state, actions, and parameters. Intermediate states are rebuilt in
blocks from saved checkpoints using the forward program. The default interval
is approximately the square root of the number of steps. Set
`checkpoint_interval` to trade saved states for recomputation. Action sequences
and returned observations occupy storage proportional to the number of steps.
PyTorch retains the checkpoints from the forward pass. TensorFlow reconstructs
them from the original inputs in its backward callback.

CUDA-resident framework integration
-----------------------------------

Pass `cuda_shared=True` to `as_torch()`, `as_tensorflow()`, or
`compile_rollout()` to keep inputs, outputs, and gradients on a CUDA GPU.
The framework tensors and the Vulkan device must use the same NVIDIA adapter.
Check `device.cuda_sharing` for its CUDA device index. Declare scalars as
`input(name, ())` so the bridge can pass them in GPU buffers.

Vulkan works on shared allocations. Device-to-device copies at the framework
boundary keep returned tensors independent from scratch storage. PyTorch orders
the handoffs on its current CUDA stream. TensorFlow uses blocking DLPack
handoffs and supports eager or process-local `tf.function` execution. A rollout
reuses Vulkan buffers for the state between timesteps and transfers data across
the framework boundary at the beginning and end of each pass.

Sharing GPU data
----------------

Use `copy_from_image(frame, image, destination)` to copy a 2D `RGBA_FLOAT32`
target rendered earlier in the same graphics frame into a packed float32
`TensorView` of shape `(height, width, 4)`. Pixels are in RGBA order and rows
start at the top. Single-channel ``R32_FLOAT`` and ``R32_SINT`` targets use
packed ``(height, width)`` views with float32 and int32 elements respectively.
Align the destination offset to the pixel size in bytes. See
:ref:`sensor-outputs` for recording several channels and viewpoints.
The copy ends the active render pass and keeps the pixels
on the GPU. A tensor program can consume the result later in the same frame.

Use `external_access()` when a DLPack consumer needs access to a shared
allocation. Keep the consumer’s work inside the access scope and return
access before scheduling Vulkan work that uses the allocation. Start with the
`Tensor lesson`_ for a small example or `PyTorch sharing`_ for CUDA interchange.

Pass `stream=stream.cuda_stream` to `external_access()` to queue both handoffs
on a single CUDA stream. Import the DLPack view and enqueue all uses of the
allocation on that same stream while the scope is active. Subsequent Vulkan
work waits on the CUDA handoff through an external semaphore.

To use PyTorch tensors in place, allocate them inside
``with torch.cuda.use_mem_pool(cuda_memory_pool(), device=gpu):`` and pass
each one to `from_torch(device, tensor)`. The returned `TensorView` aliases
the tensor's memory with its shape and strides and keeps it alive. Enqueue
PyTorch writes inside the input view's `external_access(stream=...)` scope,
submit the Vulkan program, then read the output in the output view's scope
on the consumer stream. Use the specified stream for all CUDA work in each
scope and retain the views through their last asynchronous use.

.. _Tensor lesson: ../tutorial/#tensor
.. _PyTorch sharing: ../tutorial/#torch

.. automodule:: hotfish.tensor
