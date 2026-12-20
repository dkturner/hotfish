# Pose and draw a skinned model

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

Raise or lower a figure's forearm by changing one joint in its local frame.
The imported skin defines the joint hierarchy, rest pose and inverse bind
transforms. A @ref hotfish::scene::Rig holds the editable pose and GPU
skinning buffers for one instance of that skin.

## Find the joint on a drawable

Use `<hotfish/scenegraph.hpp>` and `<stdexcept>`. Put the blocks in `main()`
and run from the repository's `samples` directory, which contains the GLB.

```cpp
using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::linalg;
auto window = Window::create();
Scene scene;
auto* figure = scene.loadglTF("low_poly_rigged_human.glb");
auto builder = scene.addRenderer();
auto id = builder->addDrawable(figure);
auto graph = builder->create(window.get());
auto* drawable = graph->drawable(id);
if (graph->rigCount(id) == 0)
    throw std::runtime_error("The figure has no skin");
auto* rig = graph->rig(id);
auto elbow = rig->jointIndex("LowerArm_L");
const auto rest = rig->jointPose(elbow);
graph->camera(Vec3f{0, -5, 2}, Vec3f{0, 0, 1}, Vec3f{0, 0, 1});
```

The builder gives you the drawable ID needed to retrieve its rigs. When an
asset has several skins, use the index argument to `rig(id, index)` to select
one. Inspect `rig->joints()` to find the names in a different asset.

## Apply a local bend before drawing

```cpp
const auto& r = rest.rotation;
Vec4f base{r[0], r[1], r[2], r[3]};
Timer timer;
while (!window->shouldClose()) {
    window->pollEvents();
    float angle = 0.6f * std::sin(timer.toSeconds());
    auto rotation = base * quaternion(Vec3f{1, 0, 0}, angle);
    auto pose = rest;
    pose.rotation = {rotation.x, rotation.y, rotation.z, rotation.w};
    rig->setJointPose(elbow, pose);

    DrawScope frame(window.get());
    rig->record(*frame);
    drawable->draw(frame);
}
window->waitIdle();
```

Composing the bend with the saved rotation preserves the joint's authored
orientation at zero angle. Each frame starts from that same pose, so the bend
oscillates without accumulating. Recording uploads the pose, computes the
joint transforms, and skins the vertices the drawable will read.

## Choose the source of the pose

For an imported clip, select it from `scene.animations`, bind it with
`graph->bindAnimation(*clip)`, and call `player->apply(*frame, seconds)`
before drawing. The player samples the clip and queues the skinning work.

For a procedural pose on the GPU, write to `rig->poseView(*frame)` with a
[tensor program](tensor.md), then call `rig->record(*frame, false)` in that
same frame. Each joint row is ten float32 values in translation (3),
quaternion XYZW (4), and scale (3) order. Reacquire the view each frame.

For a skin with constraints, call `rig->applyConstraints()` on the CPU pose
before recording. To evaluate the constraints on the GPU, construct a
@ref hotfish::scene::GpuRigSolver from the resource group and `rig->skin()`
once. Its single-rig `record(*frame, *rig)` performs the upload, solve and
skinning in one call. Read the resulting joint transforms or deformed vertices
from the rig in that frame.
