<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

# Hotfish C++ reference

Hotfish uses Vulkan to draw scenes and run calculations that can feed the
same renderer. Choose an entry point based on the work your application needs
to do.

| To do this | Start here |
|---|---|
| Open a window, handle input, and draw a frame | @ref hotfish::Window and @ref hotfish::DrawScope |
| Calculate with Vulkan without creating a window | @ref hotfish::Device and @ref hotfish::tensor::Program |
| Import or build a scene, then draw its models | @ref hotfish::scene::Scene and @ref hotfish::scene::RenderGraph |
| Put text and controls over a scene | @ref hotfish::canvas::Canvas and @ref hotfish::canvas::CanvasRenderer |
| Define a Canvas overlay and style its controls | [Canvas XML elements and attributes](canvas.md) and [Canvas CSS](canvas-css.md) |
| Work with points, vectors, and transforms | @ref hotfish::linalg::Vec3f and @ref hotfish::linalg::Mat4f |

In a windowed application, poll events before each frame. Record work in a
@ref hotfish::DrawScope and let the scope submit and present the frame. Keep
the buffers, pipelines, and scene resources alive for the work that uses
them, and call @ref hotfish::Window::waitIdle before shutting down.

The [Python tutorial](../tutorial/) introduces the same concepts with
short runnable examples. The [project README](https://github.com/dkturner/hotfish)
covers source builds and using the C++ SDK in a separate project.
