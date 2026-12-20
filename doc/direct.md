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
