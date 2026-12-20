# Compile a tensor update and run it on Vulkan

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

Advance three positions using a common velocity and time step. A
@ref hotfish::tensor::Program describes the arithmetic and shapes. The
buffers and scalar values are supplied each time it runs. Include
`<hotfish/tensor.hpp>`, `<array>` and `<iostream>`, and put these blocks in
`main()`. This example uses a compute device and needs no window.

## Describe one step

```cpp
using namespace hotfish;
using namespace hotfish::tensor;
auto device = Device::create();
auto x = input("position", {dim("n")});
auto dt = parameter("dt");
auto advance = compile(*device, std::array{x, dt}, std::array{x + 2.0f * dt});
```

`x` represents an input array. Its length comes from the bound view, so the
program can handle a different number of positions on its next run. The
scalar parameter broadcasts over that array. Keep the input order when
binding arguments.

## Bind storage and check the result

```cpp
auto shared = BufferUsage{} | BufferUsageFlag::Shared;
Tensor positions(*device, {3}, shared);
Tensor next(*device, {3}, shared);
std::array<float, 3> initial{1, 2, 3};
auto source = positions.view().region();
source.buffer->setData(source.byteOffset,
                       reinterpret_cast<const char*>(initial.data()), sizeof(initial));

std::array<Argument, 2> args{positions.view(), 0.25f};
advance.run(*device, args, std::array{next.view()});
auto result = next.view().region();
std::array<float, 3> values;
result.buffer->getData(result.byteOffset,
                       reinterpret_cast<char*>(values.data()), sizeof(values));
for (float value : values)
    std::cout << value << '\n';
```

The output is 1.5, 2.5 and 3.5. A `Tensor` owns storage, and a `TensorView`
describes a typed region with a shape and strides measured in elements. Use
packed output views and keep each output disjoint from the inputs and the
other outputs of the same invocation. Here both allocations use host-visible
storage so you can initialize one and inspect the other. `run` waits for GPU
completion before returning.

## Repeat the update on the GPU

```cpp
auto publish = compile(*device, std::array{x}, std::array{x});
Sequence steps;
steps.append(advance, args, std::array{next.view()});
steps.append(publish, std::array<Argument, 1>{next.view()}, std::array{positions.view()});
steps.run(*device, 4);
source.buffer->getData(source.byteOffset,
                       reinterpret_cast<char*>(values.data()), sizeof(values));
std::cout << values[0] << '\n';
```

The first stage writes the next positions, and the second copies them back
for the next repetition. The original standalone run left `positions`
untouched, so after four repetitions its first value is 3. A sequence retains
its programs. Keep the bound buffers alive for its executions.

Use `submit` when the CPU has other work to do and wait on the returned
submission before host access. To draw the result, record the program or
sequence inside a `DrawScope` before binding a graphics pipeline. GPU buffer
access declarations order overlapping writes and reads on the device queue.
Sharing with an external CUDA stream needs a separate handoff through
`Tensor::beginExternalAccess` and `endExternalAccess` on a compatible
allocation. The [rigid-body rendering sample](https://github.com/dkturner/hotfish/blob/main/samples/rigidbody.cc)
shows a custom force dispatch, tensor integration and a draw in one frame.
