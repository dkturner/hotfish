# Profiling Direct frames

Enable profiling on selected frames. Retain the returned submission and
read it later, for example after `ready()` returns true. An explicit
`submit()` also presents the image when drawing to a window.

```cpp
hotfish::DrawScope frame(device);
frame->enableProfiling();
drawable->draw(frame);
auto submission = frame.submit();

// This call waits if necessary.
auto profile = submission->profile().value();
std::cout << "CPU submit " << profile.cpuSubmitMilliseconds << " ms\n";
if (profile.gpuMilliseconds) {
    std::cout << "GPU frame " << *profile.gpuMilliseconds << " ms\n";
    for (const auto& pass : profile.passes)
        std::cout << pass.label << " " << pass.gpuMilliseconds << " ms\n";
}
```

The [Python guide](../doc/python/direct.rst#profiling-a-frame) covers the
equivalent calls. Unprofiled submissions return an empty optional. On a
queue with zero valid timestamp bits, profiling yields CPU time alone.
Submitting standalone compute work outside a drawing frame does not
create a profile.

CPU time spans the start of frame submission through the return of
`vkQueueSubmit`. It includes deferred command recording, dependency
resolution, query setup and queue lock contention. It excludes application
recording, presentation and the subsequent fence wait.

A profiled submission owns a timestamp query pool. After shadow preparation
has finalised command order, the primary command buffer resets the pool
and writes an initial top-of-pipe marker. Each dispatch, compute batch,
subpass and image copy ends with a bottom-of-pipe marker. Intermediate
subpasses use secondary command buffers for markers. The last subpass
includes the render pass end. Custom subpasses default to `render` and
can set `Subpass::profileLabel`. Markers time intervals on one queue.
Overlapping stages, waits and barriers affect attribution. The last marker
precedes host-read barriers and presentation.

With active shadow maps, `shadow bounds` labels the initialization and each
reduction over dynamic vertex positions. Static meshes and meshes with
explicit bounds skip those reductions. Each active light has a `shadow fit`
dispatch followed by its numbered depth pass, such as `shadow 0`.

Reading a completed profile or retiring the submission saves the results
and releases the pool. Tick differences use the queue family's valid-bit
mask and the physical device's timestamp period. Each interval must be
shorter than one full wrap of the hardware counter.

## Regression checks

Run `ctest --test-dir build -R 'direct_tests|render_profile_tests|resource_lifetime_tests'`
and the Python binding tests. The [sample](../samples/render_profile.py)
checks a red directional light, a shadow caster, a textured tile whose
positions come from a tensor program and a translucent red overlay. Both
lighting modes render to linear RGBA float32 with the view transform off.

- At the opaque tile and blended centre, each channel must be within
  0.003 of the expected sRGB decode and straight-alpha composite. The
  tolerance allows texture sampling precision differences.
- The fully shadowed floor must match opaque black to 0.002 per channel.
  Halving the tile and disabling shadows must expose red light above 0.1
  at two probes with green and blue zero and alpha one.
- The [lighting parity test](../tests/python_bindings.py) compares full
  linear frames across five material paths with absolute differences below
  0.00001 forward and 0.002 deferred, allowing for half-float attachments.
- Timing tests check ordering, nonnegative finite intervals, the sum,
  disabled and empty frames, custom labels, view transforms, slot reuse
  and retirement. No hardware-specific speed threshold gates correctness.

## Linux measurements

```sh
python samples/render_profile.py --validation --frames 3 --size 128
python samples/render_profile.py --frames 100 --size 512 --draw-only
python samples/render_profile.py --frames 100 --size 512
```

On an NVIDIA GeForce RTX 4090, one Debug build gave these medians in
milliseconds for 100 warm frames at 512 × 512 with validation disabled.
The sample waits for each frame. These timings include profiler overhead
and describe this small scene. Sustained throughput depends on the workload and the number of frames in flight.

| Path | Copy to host-visible tensor | CPU submission | GPU frame | GPU copy |
| --- | --- | ---: | ---: | ---: |
| Forward | No | 0.5299 | 0.0212 | — |
| Deferred | No | 0.5382 | 0.0336 | — |
| Forward | Yes | 0.5700 | 0.2035 | 0.1812 |
| Deferred | Yes | 0.5305 | 0.2098 | 0.1756 |

The headless profile and lighting checks passed with Vulkan validation on
the RTX 4090 and Mesa llvmpipe. Windowed lifetime and presentation tests
passed with llvmpipe under Xvfb. Windows, macOS and the CPU-only fallback
on a graphics queue without timestamps remain unverified.
