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

## Configure shadows and ambient occlusion

For a sunlit scene with an HDR environment, configure @ref hotfish::scene::ShadowSettings
before creating the graph. For example, replace the `createDrawables` call
above with this setup.

```cpp
scene.shadowSettings = {.resolution = 1024, .cascadeCount = 3, .cascadeDistance = 100,
                        .ssaoStrength = 1, .ssaoRadius = 2};
auto* sun = scene.add<Light>(LightParameters{.direction = {1, -1, -2}, .castsShadows = true});
auto [graph, teapot, sunlight] = scene.createDrawables(window.get(), model, sun);
```

A directional light uses a single scene-wide depth map by default. Choose
two to four cascades to give nearby objects finer shadow detail. The maps
follow the camera in whole texel steps, overlap at transitions and fade out
at `cascadeDistance` in world units. A spotlight always uses one map.

Positive `ssaoStrength` allocates a separate camera depth pass. Screen-space
ambient occlusion samples visible neighbours within `ssaoRadius` world units
and scales indirect diffuse light from the environment or the built-in
fallback. With explicit lights and no environment, only direct light and
emission remain, so SSAO has no visible effect.

Between frames, copy `graph->shadowSettings()`, change the desired fields
and call `graph->setShadowSettings(settings)`. You can disable an allocated
SSAO pass by setting its strength to zero. Rebuild the graph to allocate
the pass, resize maps or change the number of cascades.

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
