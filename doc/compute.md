# Process a buffer with a custom compute shader

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

Suppose a CPU producer supplies a row of measurements and you want Vulkan to
convert them to a new scale in place. This example prepares 100 values on the
CPU, doubles them in a GLSL kernel, and reads the two endpoints back. Include
`<hotfish/hotfish.hpp>`, `<hotfish/threading.hpp>`, `<array>` and `<iostream>`.
Use the blocks in order in `main()`.

## Prepare the data before uploading it

```cpp
using namespace hotfish;
std::array<float, 100> samples{};
WorkerPool workers(2);
for (size_t start = 0; start < samples.size(); start += 50) {
    workers.run([&samples, start] {
        for (size_t i = start; i < start + 50; ++i)
            samples[i] = static_cast<float>(i);
    });
}
workers.sync();

auto device = Device::create();
auto usage = BufferUsage{} | BufferUsageFlag::Shared;
auto* buffer = device->allocateBuffer(sizeof(samples), usage);
buffer->setData(samples.begin(), samples.end());
```

Each task writes a separate half of the array. The dispatching thread calls
`sync` before uploading, so every value is ready regardless of which task
finishes first. The storage is host-visible for the final readback.

## Match the shader to its buffer binding

```cpp
auto shader = Shader::compile(R"(
    #version 450
    layout(local_size_x = 64) in;
    layout(std430, binding = 0) buffer Measurements { float value[]; } data;
    void main() {
        uint i = gl_GlobalInvocationID.x;
        if (i < data.value.length())
            data.value[i] *= 2.0;
    }
)", ShaderType::compute);
auto* pipeline = device->addComputePipeline(shader, 1);
std::array bindings{ComputeBinding{{buffer, 0, sizeof(samples)}, ComputeAccess::readWrite}};
```

The pipeline expects one storage buffer at binding zero. The bound range is
in bytes and determines the length of the shader's runtime array. Declare
`readWrite` because each invocation loads the old value and stores the new
one. Hotfish uses that declaration to order later accesses to the same range.

## Submit the work and read the result

```cpp
const uint32_t groups = (samples.size() + 63) / 64;
std::array commands{ComputeDispatch{pipeline, bindings, {}, {groups, 1, 1}}};
auto done = device->submitCompute(commands);
done->wait();
buffer->getData(0, reinterpret_cast<char*>(samples.data()), sizeof(samples));
std::cout << samples.front() << ' ' << samples.back() << '\n';
```

The two groups launch 128 invocations. The bounds check skips the last 28,
and the endpoints print as 0 and 198. The host can do other work between
submission and the wait. For a [rendering frame](direct.md), record the same
dispatch with `frame->dispatch` before the draw that reads the results.

If a producer runs ahead of rendering, @ref hotfish::TripleBuffer divides a
single buffer into three fixed-size pages. Calling `next()` selects the next
page cyclically. Wait for that page's last timeline semaphore value before
reusing its bytes, then signal a new value after the consuming work. For
timestamped output, @ref hotfish::TimedBuffer lets the renderer request the
page closest to a desired time.
