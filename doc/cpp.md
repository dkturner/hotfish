<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

# Hotfish C++ reference

Hotfish uses Vulkan to draw scenes and run calculations that can feed the
same renderer. Choose an entry point based on the work your application needs
to do.

| Walkthrough | API reference |
|---|---|
| [Draw a triangle with the Direct API](direct.md) | @ref hotfish::Window and @ref hotfish::DrawScope |
| [Process a buffer with a custom compute shader](compute.md) | @ref hotfish::Device and @ref hotfish::ComputeDispatch |
| [Load a model and draw it with a render graph](scene.md) | @ref hotfish::scene::Scene and @ref hotfish::scene::RenderGraph |
| [Give a mesh a parameterized shader](materials.md) | @ref hotfish::shader::ShaderGraph and @ref hotfish::scene::Material |
| [Place a point and a direction in world space](transforms.md) | @ref hotfish::linalg::Vec3f and @ref hotfish::linalg::Mat4f |
| [Cut a solid and sample its surface](geometry.md) | @ref hotfish::geom::PolygonMesh and @ref hotfish::geom::SignedDistanceField |
| [Pose and draw a skinned model](rigs.md) | @ref hotfish::scene::Skin and @ref hotfish::scene::Rig |
| [Compile a tensor update and run it on Vulkan](tensor.md) | @ref hotfish::tensor::Program and @ref hotfish::tensor::Sequence |
| [Drop a sphere onto a plane](physics.md) | @ref hotfish::physics::Model and @ref hotfish::physics::World |
| [Canvas XML elements and attributes](canvas.md) and [Canvas CSS](canvas-css.md) | @ref hotfish::canvas::Canvas and @ref hotfish::canvas::CanvasRenderer |

The walkthroughs use C++20. In a CMake project using the installed SDK, call
`find_package(hotfish CONFIG REQUIRED)` and link your executable to
`hotfish::hotfish` with `target_link_libraries`.

In a windowed application, poll events before each frame. Record work in a
@ref hotfish::DrawScope and let the scope submit and present the frame. Keep
the buffers, pipelines, and scene resources alive for the work that uses
them, and call @ref hotfish::Window::waitIdle before shutting down.

The [Python tutorial](../tutorial/) introduces the same concepts with
short runnable examples. The [project README](https://github.com/dkturner/hotfish)
covers source builds and using the C++ SDK in a separate project.
