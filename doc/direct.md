# Draw a triangle with the Direct API

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

This triangle uses three positions embedded in a vertex shader. With no mesh to
upload, you can see exactly which work happens at startup and which work belongs
in a frame. Include `<hotfish/hotfish.hpp>` and put the following blocks in
`main()` in order.

## Define the two shader stages

The vertex shader runs once per vertex. The draw command supplies the three
indices, and the shader looks up their positions in clip space. The fragment
shader writes the same orange color at every covered pixel.

```cpp
using namespace hotfish;
auto window = Window::create(defaultWindowStyle, "First triangle", 640, 480);
auto builder = window->addPipeline();
builder->vertexShader(R"(
    #version 450
    const vec2 corners[3] = vec2[](vec2(0, -0.6), vec2(-0.6, 0.6), vec2(0.6, 0.6));
    void main() { gl_Position = vec4(corners[gl_VertexIndex], 0, 1); }
)");
builder->fragmentShader(R"(
    #version 450
    layout(location = 0) out vec4 color;
    void main() { color = vec4(1.0, 0.35, 0.05, 1.0); }
)");
builder->depthTest(false);
auto* pipeline = builder->attach(window.get());
```

Attaching the pipeline fixes its render target and shader configuration. Keep
the window alive while using the pipeline it owns. For objects that share a
shorter lifetime, allocate them through a child @ref hotfish::ResourceGroup.

## Record and present

```cpp
while (!window->shouldClose()) {
    window->pollEvents();
    DrawScope frame(window.get());
    frame->pipeline(pipeline);
    frame->drawVertices(3);
}
window->waitIdle();
```

You should see an orange triangle until you close the window. Each scope acquires
one frame, records a pipeline bind and a draw, then submits and presents on
scope exit. The wait belongs after the loop so successive frames can overlap.
The [triangle sample](https://github.com/dkturner/hotfish/blob/main/samples/hello_triangle.cc)
also shows how to pass a different color from each vertex to the fragment stage.

## Supply mesh data or change the render target

For a mesh, declare each vertex binding on the pipeline builder and upload
the attributes to a buffer supplied by the same device. During the frame,
bind the attribute regions with `vertexBuffers`, bind the index buffer, and
call `drawIndices` with the number of indices. A @ref hotfish::BufferRegion
describes a byte offset and byte count, so several attributes can share one
allocation. The [Direct teapot sample](https://github.com/dkturner/hotfish/blob/main/samples/teapot.cc)
shows the matching shader locations, bindings and draw calls together.

For an offscreen pass, allocate an image with `allocateImage`, pass that image
to `addRenderPass`, and attach the producer pipeline to that pass. Record the
producer draw before a later pass samples the image. A graphics-capable headless
device can do the same work with `Device::create(false, true)`. To consume the
pixels in a [tensor program](tensor.md), use an `RGBA_FLOAT32` 2D image and
record `copyToTensor` into a packed float32 view shaped `{height, width, 4}`.

Single-channel `R32_Float` and `R32_SInt` targets use packed float32 and
int32 views shaped `{height, width}`. Align the buffer offset to a whole pixel.

## Cull instances on the GPU

Use @ref hotfish::InstanceCuller to draw many copies of one mesh. Include
`<hotfish/linalg.hpp>` for the projection times view matrix. Allocate a
culler once and reuse it across frames. This example assumes an indexed
mesh with 36 indices, a 16-byte instance binding and a vertex shader that
takes the same camera matrix as a push constant.

```cpp
using namespace hotfish;
InstanceCuller culler(device, capacity, 16);
{
    DrawScope frame(&device);
    culler.recordIndexed(*frame, clipFromWorld, bounds, records, {36, count, 0, 0, 0});
    frame->pipeline(pipeline);
    frame->pushConstants(clipFromWorld);
    frame->vertexBuffer(0, vertices);
    frame->vertexBuffer(1, &culler.instances());
    frame->indexBuffer(indices);
    frame->drawIndicesIndirect({&culler.arguments(), 0, sizeof(DrawIndexedIndirectCommand)});
}
```

Supply `bounds` and `records` as storage buffer regions with four-byte
aligned offsets. Each bound is a world-space float32 sphere `(x, y, z, radius)`
enclosing the transformed mesh. For interleaved data, pass the distance
in bytes between successive spheres as the last argument to `recordIndexed`.
The frustum uses Vulkan clip depth from zero to w. The test keeps spheres
that touch a plane and skips non-finite spheres and negative radii.

Set the input `instanceCount` to the candidate count and `firstInstance`
to zero. For a mesh without indices, pair `record` with `drawVerticesIndirect`
and use `sizeof(DrawIndirectCommand)`. Both paths write the visible count
directly into the command. The packed records preserve input order and
`sourceIndices()` gives the original uint32 indices relative to the input
slice. Draw before reusing the culler for another view. For diagnostics,
enable `hostVisible` at construction and wait for submission before reading
the uint32 count at byte offset four in `arguments()`.

## Use storage images in compute shaders

On a graphics device, pass `storage = true` as the final argument of
`allocateImage` for a linear 2D colour image. Include every binding in
the pipeline count, with buffers first and storage images last. For a
compute shader with one `r32f` image at binding zero, use the following
setup with a graphics device named `device` and compiled `shader`.

```cpp
using namespace hotfish;
auto* image = device.allocateImage(320, 240, ImageFormat::R32_Float, false, true);
auto* kernel = device.addComputePipeline(shader, 1, 0, 1);
const std::array bindings{ComputeBinding::storageImage(*image, ComputeAccess::write)};
DrawScope frame(&device);
frame->dispatch({kernel, bindings, {}, {40, 30, 1}});
```

Here each group covers 8 × 8 pixels. Declare `ComputeAccess::read`,
`write` or `readWrite` to match each shader binding. Passes can render
to an image, run compute, sample the result and copy it to a tensor in
the same frame. Direct tracks dependencies across submissions too.

## Capture a sensor view

Include `<hotfish/scenegraph.hpp>` and `<hotfish/tensor.hpp>`. Attach a
Direct pipeline or a scene renderer to @ref hotfish::scene::SensorTarget.
For example, with a scene node named `model` and a graphics device named
`device`, the following captures one view using the graph's default camera.

```cpp
using namespace hotfish;
using scene::SensorChannel;
scene::SensorTarget target(device, 320, 240, 1,
                           {SensorChannel::depth, SensorChannel::objectId});
auto builder = scene.addRenderer();
auto id = builder->addDrawable(model);
auto graph = builder->create(&device, target.subpass());
auto* draw = graph->drawable(id);
draw->objectId = 17;
DrawScope frame(&device);
target.begin(*frame);
draw->draw(frame);
target.record(*frame);
const auto& depth = target.tensor(SensorChannel::depth).view();
// Record tensor operations using depth before submitting the frame.
frame.submit()->wait();
```

Direct shaders write the requested channels at consecutive locations in
the supplied order. For this example, output the positive camera-axis
depth as a float at location zero and the positive object ID as an int
at location one. The pass clears background to zero. To request multisampling,
pass `MSAA_4X` after the buffer usage argument and check `target.sampleCount()`.
The default is one sample. The resolve averages linear colour and takes
depth, normals and IDs together from the nearest hardware depth sample.
Equal depths select the lowest sample index. Pass `true` after the sample
level to allow compute access to the resolved images.
Call `record(frame, index)` once per view. Packed tensors retain each batch
slice until overwritten. The images are reused for the next view.
Keep the target alive while using any of these resources.

## Load a resource group on a worker

A worker may create a child of a live device or group and populate it while
the render thread uses other groups. Give each group one writer and pass it
between threads using a synchronized handoff. For example, include
`<future>` and launch this job before entering the frame loop.

```cpp
struct Assets {
    std::unique_ptr<hotfish::ResourceGroup> group;
    hotfish::Image* albedo;
    hotfish::Image* normal;
};

auto loading = std::async(std::launch::async, [&window] {
    auto group = window->addResourceGroup();
    auto batch = group->uploadBatch();
    auto* albedo = group->loadImageFromFile("albedo.png");
    auto* normal = group->loadImageFromFile("normal.png");
    batch.submit();
    return Assets{std::move(group), albedo, normal};
});
```

Check `loading.wait_for(std::chrono::seconds(0))` for
`std::future_status::ready` before calling `loading.get()` once. Keep the
returned group alive while using its handles. Join workers before destroying
the parent group, closing a window or releasing a device. Keep frame and
compute submissions, presentation, CUDA interop and changes to live passes
on the render thread. Concurrent updates of the same resource require
application synchronization.

Individual uploads submit automatically. The optional batch combines
staged writes in one group. Call `submit()` before using those resources.
Dropping a batch cancels the unfinished page. Pages submitted when full
and direct host-visible writes remain in effect. Discard incomplete assets
after cancellation. Hotfish retains submitted destinations and staging
pages through GPU completion, even if the group is released meanwhile.

For a scene, call `RenderGraphBuilder::prepare(group.get())` after adding
drawables on the worker. Pass the configured builder, its scene and the group
back to the renderer. Call `create(group.get(), pass)` there with unchanged
scene and shadow settings. Pass-dependent pipeline attachment and rig
initialization run during creation.

Use `device.uploadStats()` to inspect submitted bytes, submission count and
staging capacity without waiting. Initial loads use a second queue in the
same family when one is available. GPU submissions automatically wait for
the latest upload needed by their retained groups. Later writes to groups
already in use follow their prior accesses on the primary queue.
