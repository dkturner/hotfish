# Load a model and draw it with a render graph

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

Use a @ref hotfish::scene::Scene to describe what to draw. It holds the imported
meshes, materials and transform hierarchy. A @ref hotfish::scene::RenderGraph
prepares those resources for a particular device and gives you drawables you can
place independently in each frame.

## Import the teapot

Include `<hotfish/scenegraph.hpp>` and put these blocks in `main()`. Run from
the repository's `samples` directory so the relative OBJ path resolves.

```cpp
using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::linalg;
auto window = Window::create();
Scene scene;
auto* model = scene.loadWavefrontObj("teapot.obj");
auto [graph, teapot] = scene.createDrawables(window.get(), model);
graph->camera(Vec3f{0, -49, 24}, Vec3f{0, 0, 0}, Vec3f{0, 0, 1});
```

The importer returns a node you can compose with other scene nodes before
creating the graph. Here the whole imported subtree becomes one drawable. The
camera looks at the origin from above, with positive Z pointing up.

## Rotate the drawable

```cpp
Timer timer;
while (!window->shouldClose()) {
    window->pollEvents();
    DrawScope frame(window.get());
    auto turn = rotationFromAxisAngle(0, 0, 1, 0.8f * timer.toSeconds());
    teapot->draw(frame, turn);
}
window->waitIdle();
```

The teapot turns around the world Z axis at 0.8 radians per second. Passing the
matrix to `draw` places this instance for one draw. To place a second model
independently, pass both root nodes to `createDrawables`, unpack the second
drawable, and draw it in the same frame with its own transform.

## Change the scene after compilation

Keep the scene alive to edit its hierarchy. A drawable rebuilds its draw list
on the next draw after a transform changes, a container gains or loses a child,
or a mesh switches to another material already in the graph. Build a new graph
when the edit introduces a new mesh, material, technique, light or skin.
Set material parameters and textures before graph creation.

Use an `Apply` node when a transform or material should apply to a whole subtree.
The [scene sample](https://github.com/dkturner/hotfish/blob/main/samples/scene.cc)
combines a textured teapot and a separately positioned glTF hand. For an
authored material or a model with joints, see [shader graphs](materials.md)
and [skeletal animation](rigs.md).
